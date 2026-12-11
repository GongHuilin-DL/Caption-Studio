r"""WD14 ONNX 的 ``ai.onnx.ml`` opset 4 兼容改写（**纯标准库、零第三方依赖**）。

背景
----
``SmilingWolf/wd-vit-tagger-v3`` 的 ``model.onnx`` 由较新的导出器生成，
``opset_import`` 里声明了实验性的 ``ai.onnx.ml:4``；部分 onnxruntime 构建
（尤其是 Windows 上的旧 wheel）会直接拒绝：

    ONNX Runtime only *guarantees* support for models stamped with official
    released onnx opset versions. Opset 4 is under development ...
    Current official support for domain ai.onnx.ml is till opset 3.

v1.0~v1.2.2 的 ``_wd_compat()`` 用 ``onnx`` Python 包改写，但 worker 常由
独立 conda env 启动，那个 env 往往**没装 onnx**；旧实现遇到 ``ImportError``
会静默跳过改写、直接加载原模型，于是又回到 opset 报错。用户看到的
「建议升级 onnxruntime 或安装 onnx」其实是把「程序没能改写」说成了「环境缺包」。

本模块用标准库直接按 protobuf wire format 改写 ModelProto：
  * 找到顶层 ``field 8``（opset_import，OperatorSetIdProto repeated）；
  * 对 ``domain == "ai.onnx.ml"`` 且 ``version > 3`` 的条目：
      - 图里确实有 ML 域节点 → 把 version 降到官方支持的 3；
      - 没有（WD14 就是这种情况）→ 直接删除该声明，计算图一个字节不变；
  * 其它字段（含权重张量）原样拷贝，不碰 HF 缓存里的原文件。

采用**流式**读写：1GB 模型也不会整体进内存。外部数据（external_data）文件
会用硬链接 / 复制挂到副本目录，避免 ORT 按相对路径找不到。
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
from pathlib import Path
from typing import Any, BinaryIO

ML_DOMAIN = b"ai.onnx.ml"
MAX_OFFICIAL_ML_OPSET = 3
_MIN_MODEL_BYTES = 1024


def _read_varint(f: BinaryIO) -> tuple[int, bytes]:
    """返回 (值, 原始字节)；原始字节用于原样回写。"""
    val = 0
    shift = 0
    raw = bytearray()
    while True:
        b = f.read(1)
        if not b:
            raise EOFError("protobuf 意外结束（varint）")
        raw += b
        x = b[0]
        val |= (x & 0x7F) << shift
        if not (x & 0x80):
            return val, bytes(raw)
        shift += 7
        if shift > 70:
            raise ValueError("varint 超过 10 字节")


def _write_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _iter_fields(f: BinaryIO):
    """流式遍历 message 的顶层字段，产出 (field_no, wire, payload, raw_prefix)。

    ``raw_prefix`` = tag + (length varint，wire 2 时) + payload，
    直接写出即可原样保留该字段。
    """
    while True:
        head = f.read(1)
        if not head:
            return
        f.seek(-1, os.SEEK_CUR)
        try:
            tag, tag_raw = _read_varint(f)
        except EOFError:
            return
        field, wire = tag >> 3, tag & 7
        if field == 0:
            raise ValueError("非法 protobuf field 0")
        if wire == 0:                       # varint
            _, val_raw = _read_varint(f)
            yield field, wire, val_raw, tag_raw + val_raw
        elif wire == 1:                     # 64-bit
            payload = f.read(8)
            if len(payload) != 8:
                raise EOFError("protobuf 意外结束（fixed64）")
            yield field, wire, payload, tag_raw + payload
        elif wire == 2:                     # length-delimited
            size, len_raw = _read_varint(f)
            if size < 0 or size > (1 << 40):
                raise ValueError("protobuf length 异常")
            payload = f.read(size)
            if len(payload) != size:
                raise EOFError("protobuf 意外结束（length-delimited）")
            yield field, wire, payload, tag_raw + len_raw + payload
        elif wire == 5:                     # 32-bit
            payload = f.read(4)
            if len(payload) != 4:
                raise EOFError("protobuf 意外结束（fixed32）")
            yield field, wire, payload, tag_raw + payload
        else:
            raise ValueError(f"不支持的 protobuf wire type {wire}（group 已废弃）")


def _opset_item(payload: bytes) -> tuple[str, int, list[tuple[int, int, bytes, bytes]]]:
    """解析 OperatorSetIdProto：返回 (domain, version, 字段列表)。"""
    domain = ""
    version = 0
    fields = []
    for no, wire, val, raw in _iter_fields(io.BytesIO(payload)):
        fields.append((no, wire, val, raw))
        if no == 1 and wire == 2:
            domain = val.decode("utf-8", "replace")
        elif no == 2 and wire == 0:
            v, _ = _read_varint(io.BytesIO(val))
            version = v
    return domain, version, fields


def _rebuild_with_version(fields, version: int) -> bytes:
    """重建 OperatorSetIdProto，只把 field 2 (version) 换成新值。"""
    out = bytearray()
    for no, wire, val, raw in fields:
        if no == 2 and wire == 0:
            tag = _write_varint((2 << 3) | 0)
            out += tag + _write_varint(version)
        else:
            out += raw
    return bytes(out)


def _count_needle(src: Path, needle: bytes) -> int:
    """流式统计字节串出现次数（带跨块 overlap）。"""
    total, overlap = 0, b""
    with src.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return total
            buf = overlap + chunk
            total += buf.count(needle)
            overlap = buf[-(len(needle) - 1):] if len(needle) > 1 else b""


def inspect(src: Path) -> dict[str, Any]:
    """第一遍：只读解析 opset_import，返回诊断信息，不写文件。"""
    decls: list[dict[str, Any]] = []
    with src.open("rb") as f:
        for no, wire, payload, _raw in _iter_fields(f):
            if no != 8 or wire != 2:
                continue
            domain, version, _ = _opset_item(payload)
            decls.append({"domain": domain, "version": version})
    bad = [d for d in decls if d["domain"] == ML_DOMAIN.decode()
           and d["version"] > MAX_OFFICIAL_ML_OPSET]
    return {
        "opsets": decls,
        "bad": bad,
        "mlOccurrences": _count_needle(src, ML_DOMAIN),
        "needsRewrite": bool(bad),
    }


def _external_data_names(src: Path) -> list[str]:
    """尽量覆盖 ONNX 常见的外部数据文件名（不做完整 TensorProto 解析）。"""
    names: set[str] = set()
    for p in src.parent.iterdir():
        if not p.is_file() or p.resolve() == src.resolve():
            continue
        n = p.name.lower()
        if n.startswith(src.stem.lower()) and (
                n.endswith((".data", ".weight", ".weights", ".bin", ".onnx.data"))
                or ".data" in n):
            names.add(p.name)
    return sorted(names)


def _link_external(src: Path, out: Path) -> str:
    names = _external_data_names(src)
    done = []
    for n in names:
        s, d = src.parent / n, out.parent / n
        if d.exists():
            continue
        try:
            os.link(str(s), str(d))          # 同卷零拷贝
            done.append(n + "(硬链接)")
        except OSError:
            try:
                shutil.copy2(str(s), str(d))
                done.append(n + "(复制)")
            except OSError:
                pass
    return ("；外部数据 " + ", ".join(done)) if done else ""


def make_opset3_compat(src: Path, out_dir: Path | None = None) -> tuple[Path | None, str]:
    """生成兼容副本。返回 (副本路径或 None, 说明)。

    ``None`` 表示**不需要改写**（模型本来就没有 ai.onnx.ml:4），调用方应直接用
    原文件。任何解析异常都会抛出，绝不静默回退到原始模型。
    """
    src = Path(src).resolve()
    if not src.is_file() or src.stat().st_size < _MIN_MODEL_BYTES:
        raise ValueError(f"ONNX 文件不存在或过小：{src}")

    info = inspect(src)
    if not info["needsRewrite"]:
        return None, "opset 无需改写（无 ai.onnx.ml:4 声明）"

    st = src.stat()
    key = hashlib.sha256(
        f"{src}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    root = Path(out_dir) if out_dir else Path(
        os.environ.get("CAPTION_COMPAT_DIR",
                       str(Path.cwd() / "_wd14_compat")))
    out = root / key / "model.opset3.onnx"
    if out.is_file() and out.stat().st_size > _MIN_MODEL_BYTES:
        try:
            if not inspect(out)["needsRewrite"]:
                return out, "复用已有 opset 兼容副本" + _link_external(src, out)
        except Exception:
            pass                                 # 副本坏了就重生成

    # 保守判定：文件里 ai.onnx.ml 的出现次数 > opset 声明里的问题条目数
    # → 认为图里还有 ML 域节点被使用，降级到 3 而不是删声明。
    used_elsewhere = info["mlOccurrences"] > len(info["bad"])
    action = "降到 opset 3" if used_elsewhere else "移除未使用声明"

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".onnx.tmp")
    changed = 0
    try:
        with src.open("rb") as fin, tmp.open("wb") as fout:
            for no, wire, payload, raw in _iter_fields(fin):
                if no == 8 and wire == 2:
                    domain, version, fields = _opset_item(payload)
                    if domain == ML_DOMAIN.decode() and \
                            version > MAX_OFFICIAL_ML_OPSET:
                        changed += 1
                        if used_elsewhere:
                            new_payload = _rebuild_with_version(
                                fields, MAX_OFFICIAL_ML_OPSET)
                            tag = _write_varint((8 << 3) | 2)
                            fout.write(tag + _write_varint(len(new_payload))
                                       + new_payload)
                        # else：删除该声明，不写任何字节
                        continue
                fout.write(raw)
        if not changed:
            tmp.unlink(missing_ok=True)
            return None, "opset 无需改写"
        # 写完后自检：副本必须不再含 >3 的 ai.onnx.ml 声明
        check = inspect(tmp)
        if check["needsRewrite"]:
            raise RuntimeError("兼容副本仍含 ai.onnx.ml:4，放弃使用")
        os.replace(str(tmp), str(out))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    extra = _link_external(src, out)
    return out, (f"零依赖生成 opset 兼容副本（{action}，{changed} 条声明，"
                 f"原文件未改动）{extra}")


if __name__ == "__main__":            # 手工排错：python onnx_compat.py <model.onnx>
    import json
    import sys
    p = Path(sys.argv[1])
    print(json.dumps(inspect(p), ensure_ascii=False, indent=2))
    if len(sys.argv) > 2:
        q, note = make_opset3_compat(p, Path(sys.argv[2]))
        print(note, "->", q)

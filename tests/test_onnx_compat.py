r"""v1.2.3：WD14 ai.onnx.ml opset 4 的**零依赖** protobuf 改写回归。

不安装 onnx，不加载真实权重；用手写的 protobuf 字节构造最小 ModelProto，
验证「删声明 / 降到 3 / 原文件不动 / 外部数据 / 复用 / 损坏输入不静默」。
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import onnx_compat as oc
from server import vision_worker as vw


def vi(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def f_varint(no: int, val: int) -> bytes:
    return vi((no << 3) | 0) + vi(val)


def f_bytes(no: int, payload: bytes) -> bytes:
    return vi((no << 3) | 2) + vi(len(payload)) + payload


def opset_item(domain: str, version: int) -> bytes:
    p = f_bytes(1, domain.encode()) if domain else b""
    return p + f_varint(2, version)


def ml_node() -> bytes:
    """一个 domain=ai.onnx.ml 的 NodeProto（模拟图里真的用了 ML 算子）。"""
    return f_bytes(4, b"LabelEncoder") + f_bytes(7, b"ai.onnx.ml")


def graph(with_ml: bool = False) -> bytes:
    node = ml_node() if with_ml else f_bytes(4, b"Conv")
    return f_bytes(1, node)


def model_bytes(opsets, *, with_ml=False, padding=b"P" * 2048) -> bytes:
    b = f_varint(1, 9)                       # ir_version
    b += f_bytes(2, b"caption-studio-test")  # producer_name
    b += f_bytes(7, graph(with_ml))          # graph
    b += f_bytes(14, padding)                # metadata_props（任意填充）
    for domain, version in opsets:
        b += f_bytes(8, opset_item(domain, version))
    return b


def make_model(path: Path, opsets, **kw) -> bytes:
    data = model_bytes(opsets, **kw)
    path.write_bytes(data)
    return data


def parse_opsets(path: Path):
    info = oc.inspect(path)
    return [(d["domain"], d["version"]) for d in info["opsets"]]


class TestProtobufPrimitives(unittest.TestCase):
    def test_varint_roundtrip(self):
        import io
        for n in (0, 1, 3, 4, 127, 128, 300, 65535, 2 ** 33):
            raw = vi(n)
            got, used = oc._read_varint(io.BytesIO(raw))
            self.assertEqual(got, n)
            self.assertEqual(used, raw)
        self.assertEqual(oc._write_varint(3), b"\x03")

    def test_iter_fields_preserves_raw_bytes(self):
        payload = b"\xaa" * 300
        raw = model_bytes([("", 17)], padding=payload)
        import io
        fields = list(oc._iter_fields(io.BytesIO(raw)))
        self.assertEqual(b"".join(x[3] for x in fields), raw)
        self.assertIn((14, 2, payload), [(a, b, c) for a, b, c, _ in fields])


class TestInspect(unittest.TestCase):
    def test_detects_bad_opset(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)])
            info = oc.inspect(p)
            self.assertEqual(len(info["bad"]), 1)
            self.assertTrue(info["needsRewrite"])
            self.assertEqual(info["mlOccurrences"], 1)

    def test_no_rewrite_needed_for_opset3(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 3)])
            info = oc.inspect(p)
            self.assertFalse(info["needsRewrite"])

    def test_ml_node_raises_occurrence_count(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)], with_ml=True)
            self.assertEqual(oc.inspect(p)["mlOccurrences"], 2)


class TestRewrite(unittest.TestCase):
    def test_unused_ml_declaration_is_removed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            original = make_model(p, [("", 17), ("ai.onnx.ml", 4)],
                                  padding=b"P" * 200000)
            out, note = oc.make_opset3_compat(p, root / "compat")
            self.assertIn("移除未使用声明", note)
            self.assertIn("零依赖", note)
            self.assertNotEqual(out, p)
            self.assertEqual(parse_opsets(out), [("", 17)])
            self.assertEqual(p.read_bytes(), original, "原文件被改动")
            self.assertFalse(oc.inspect(out)["needsRewrite"])
            # 其它字段（含 200KB 填充）逐字节保留
            self.assertIn(b"P" * 200000, out.read_bytes())

    def test_used_ml_opset_is_downgraded_to_3(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)], with_ml=True)
            out, note = oc.make_opset3_compat(p, root / "compat")
            self.assertIn("降到 opset 3", note)
            self.assertEqual(parse_opsets(out), [("", 17), ("ai.onnx.ml", 3)])
            self.assertEqual(out.read_bytes().count(b"ai.onnx.ml"), 2)

    def test_no_rewrite_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 3)])
            out, note = oc.make_opset3_compat(p, root / "compat")
            self.assertIsNone(out)
            self.assertIn("无需改写", note)

    def test_multiple_bad_declarations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4),
                           ("ai.onnx.ml", 5)])
            out, note = oc.make_opset3_compat(p, root / "compat")
            self.assertIn("2 条声明", note)
            self.assertEqual(parse_opsets(out), [("", 17)])

    def test_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)])
            a, n1 = oc.make_opset3_compat(p, root / "compat")
            b, n2 = oc.make_opset3_compat(p, root / "compat")
            self.assertEqual(a, b)
            self.assertIn("复用", n2)

    def test_external_data_is_linked_or_copied(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)])
            (root / "model.onnx.data").write_bytes(b"EXTERNAL" * 100)
            out, note = oc.make_opset3_compat(p, root / "compat")
            self.assertIn("外部数据", note)
            self.assertEqual((out.parent / "model.onnx.data").read_bytes(),
                             b"EXTERNAL" * 100)

    def test_corrupt_input_raises_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            p.write_bytes(b"\x42\x80")          # field 8, 截断的 length
            with self.assertRaises(Exception):
                oc.make_opset3_compat(p, root / "compat")
            self.assertEqual(list((root / "compat").rglob("*.tmp")), [])

    def test_tiny_file_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            p.write_bytes(b"x")
            with self.assertRaises(ValueError):
                oc.make_opset3_compat(p, root / "compat")


class TestWorkerIntegration(unittest.TestCase):
    def test_wd_compat_uses_zero_dep_module_without_onnx_package(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            make_model(p, [("", 17), ("ai.onnx.ml", 4)])
            old = vw.MODEL
            vw.MODEL = {"id": "wd14", "params": {}}
            try:
                with mock.patch.dict(os.environ, {
                        "CAPTION_COMPAT_DIR": str(root / "compat")}), \
                     mock.patch.dict(sys.modules, {"onnx": None}), \
                     mock.patch.object(vw, "diag"):
                    out, note = vw._wd_compat(p)
                self.assertNotEqual(out, p)
                self.assertIn("零依赖", note)
                self.assertEqual(parse_opsets(out), [("", 17)])
            finally:
                vw.MODEL = old

    def test_wd_compat_never_silently_falls_back_to_original(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "model.onnx"
            p.write_bytes(b"\x42\x80")
            old = vw.MODEL
            vw.MODEL = {"id": "wd14", "params": {}}
            try:
                with mock.patch.dict(sys.modules, {"onnx": None}), \
                     mock.patch.object(vw, "_compat_module",
                                       side_effect=RuntimeError("boom")):
                    with self.assertRaises(RuntimeError) as cm:
                        vw._wd_compat(p)
                self.assertIn("兼容改写失败", str(cm.exception))
                self.assertIn("boom", str(cm.exception))
                self.assertNotIn("建议升级 onnxruntime 或安装 onnx",
                                 str(cm.exception))
            finally:
                vw.MODEL = old


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
r"""图像反推 worker（独立进程，可由不同 conda env 启动）。

主服务用 stdin/stdout 的**一行纯 ASCII JSON** 通信：
    ready  {"ok":true,"ready":true,...}
    load   {"op":"load"}                       -> {"ok":true,"loaded":true}
    infer  {"op":"infer_batch","paths":[...],"params":{...},"decoder":{...}}
                                               -> {"ok":true,"results":[...]}
    health {"op":"health"}                     -> {"ok":true,...}
    unload {"op":"unload"}                     -> {"ok":true} 然后退出

继承提示词工坊 v5.3.5 的四处修复：离线优先找权重、纯 ASCII 握手、
ai.onnx.ml opset 4 兼容副本、WD14 NHWC/NCHW 输入布局自适应。
"""
from __future__ import annotations

import argparse
import base64
import copy
import gc
import io
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

MODEL: dict[str, Any] = {}
STATE: dict[str, Any] = {"loaded": False}
CACHE_ROOTS: list[Path] = []

# JoyCaption 两代整合权重都基于 Llama 3.1 + LLaVA；量化仓常缺
# preprocessor_config.json，processor 从原版仓库回退加载（模型权重仍用所选仓库）。
JOY_PROCESSOR_FALLBACKS = (
    "fancyfeast/llama-joycaption-alpha-two-hf-llava",
    "fancyfeast/llama-joycaption-beta-one-hf-llava",
)


# ── v1.1：版本约束 / 错误诊断 ──────────────────────────────────────
def version_tuple(s: str) -> tuple[int, int, int]:
    parts = [int(x) for x in re.findall(r"\d+", str(s or ""))[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])  # type: ignore[return-value]


def satisfies(version: str, pin: str) -> bool:
    """通用版本约束比较；v1.1.1 起加载路径不再调用，仅作诊断参考工具。"""
    v = version_tuple(version)
    for term in str(pin or "").split(","):
        term = term.strip()
        if not term:
            continue
        m = re.match(r"(==|>=|<=|!=|>|<)?\s*([\d.]+)", term)
        if not m:
            continue
        op, target = m.group(1) or "==", version_tuple(m.group(2))
        if op == "==" and v != target:
            return False
        if op == "!=" and v == target:
            return False
        if op == ">=" and v < target:
            return False
        if op == ">" and v <= target:
            return False
        if op == "<=" and v > target:
            return False
        if op == "<" and v >= target:
            return False
    return True


# ── 版本策略（v1.1.1 修订）──────────────────────────────────────────
# 旧工程 v5.3.5 的 worker_main.py 从不做运行时版本断言：
#   JoyCaption 直接用 LlavaForConditionalGeneration；
#   Qwen2.5-VL 在缺少原生类时回退 AutoModelForCausalLM。
# vision.config.json 里的 transformersPin 只是文档建议，运行时从不读取。
# 实测同一个 4.48.3 env 可跑通全部六个模型。v1.1 曾把该建议误当成硬门禁
# （require_transformers），把本来可用的环境拒之门外，属回归，现予撤销。
# 只保留 satisfies() 作为通用版本比较工具；加载路径一律「能力探测」，
# 版本仅作为排错参考，绝不预先拒绝。


def qwen25_diagnosis(original: str = "") -> str:
    """v1.1.2：4.48.x 缺 qwen2_5_vl 架构的精确诊断。

    已核实：
      * Qwen/Qwen2.5-VL-3B-Instruct-AWQ 的 config.json 为
        model_type=qwen2_5_vl、transformers_version=4.49.0.dev0，且**无 auto_map**；
      * transformers 4.48 / 4.48.1 报的就是这串 KeyError / 架构未识别；
      * 没有 auto_map 时 trust_remote_code=True 不会补齐架构，重试必然二次失败。
    所以这里不再宣称「已自动回退成功」，直接给出最小改动方案。
    """
    try:
        import transformers
        ver = str(getattr(transformers, "__version__", "?"))
    except Exception:
        ver = "?"
    mid = str(MODEL.get("id", "qwen3b")).upper().replace("-", "_")
    return (
        "【影境诊断】Qwen2.5-VL 架构未注册\n"
        f"当前 worker 解释器：{sys.executable}\n"
        f"该解释器的 transformers：{ver}\n"
        "Qwen2.5-VL-3B-Instruct-AWQ 的 config.json 写明 model_type=qwen2_5_vl、"
        "transformers_version=4.49.0.dev0；4.48.x 没有内置该架构，而该权重仓"
        "不带 auto_map / remote code，因此 trust_remote_code 与 "
        "AutoModelForCausalLM 回退都无法补齐——这是库本身缺实现，不是影境的"
        "版本门禁。\n"
        "【最小改动】只给这一个模型指定装了 transformers>=4.49 的解释器，"
        "其余五个模型保持现状：\n"
        f"  set CAPTION_{mid}_PYTHON=<那个 env 的 python.exe>\n"
        "  重启服务；或在「模型」页把该模型的 python 填成绝对路径。\n"
        "旧工程 v5.3.5 会自动找 envs/qwen25，影境 v1.1.2 起也会自动查找；"
        "若旧 env 不在默认位置，设 CAPTION_MODELS_DIR 指向它的上级目录。\n"
        f"原始错误：{original[:220]}"
    )


def bnb_status() -> tuple[str, str]:
    """v1.2.3：区分「没装」与「装了但导入失败」。

    旧版只写 ``try: import bitsandbytes / except ImportError``，而
    ``ModuleNotFoundError: No module named 'triton.ops'`` 正是 ImportError 的
    子类，于是把「bnb 依赖链坏了」误报成「没装 bitsandbytes」，给出的
    ``pip install bitsandbytes`` 根本修不好。
    """
    import importlib.util
    try:
        import bitsandbytes  # noqa: F401
        return "ok", ""
    except ImportError as e:
        # ModuleNotFoundError('triton.ops') 也是 ImportError，但它是「装了、
        # 依赖链坏了」，不是「没装 bnb」。用 find_spec + 模块名区分。
        try:
            spec = importlib.util.find_spec("bitsandbytes")
        except (ValueError, ImportError):
            spec = None
        msg = str(e)
        if spec is None and (
                "No module named 'bitsandbytes'" in msg
                or "import of bitsandbytes halted" in msg):
            return "missing", ""
        return "broken", f"{type(e).__name__}: {msg}"
    except Exception as e:
        # DLL 加载失败等
        return "broken", f"{type(e).__name__}: {e}"


def bnb_diagnosis(status: str, err: str, *, context: str = "") -> str:
    """生成可复制的修复说明。status: missing / broken / ok。"""
    py = sys.executable
    if status == "missing":
        return (
            "【影境诊断】bitsandbytes 未安装\n"
            f"当前 worker 解释器：{py}\n"
            "JoyCaption 的 NF4 量化（运行时量化与预量化权重都需要）依赖 "
            "bitsandbytes。请用**这个解释器**安装：\n"
            f'  "{py}" -m pip install bitsandbytes accelerate\n'
            "装完重启服务即可；若旧工程另有装好 bnb 的 joy env，改设 "
            "CAPTION_JOY_PYTHON / CAPTION_JOY_NF4_PYTHON 指向它的 python.exe "
            "（其余模型不用动）。\n"
            "注意：altModelIds 只是备用仓库提示，不会自动替换你选中的模型。")
    low = (err or "").lower()
    triton = "triton" in low or "triton.ops" in low
    head = ("【影境诊断】bitsandbytes 已安装，但导入失败"
            "（**不是没装，重复 pip install 不会解决**）\n"
            f"当前 worker 解释器：{py}\n"
            f"导入错误：{err[:300]}\n")
    if triton:
        head += (
            "典型成因：Windows 上 triton 由 triton-windows 提供，triton 3.x\n"
            "移除了 `triton.ops`，而部分 bitsandbytes 版本仍会 import 它；\n"
            "transformers 加载量化模型时又会 import "
            "transformers.integrations.bitsandbytes，\n"
            "于是**连不需要 bnb 的 Qwen2.5-VL-AWQ 也会被这个坏掉的 bnb 带崩**。\n")
    head += (
        "【先确认版本】\n"
        f'  "{py}" -m pip show bitsandbytes triton triton-windows\n'
        f'  "{py}" -c "import bitsandbytes; print(bitsandbytes.__version__)"\n'
        "【路线 A · 修好依赖链】把 bitsandbytes 与 triton 换成相互匹配的版本\n"
        "（以 bitsandbytes 官方文档 / 模型卡为准，别在 6 个模型共用的 env 里\n"
        "随意升级 transformers）：\n"
        f'  "{py}" -m pip install -U --force-reinstall bitsandbytes\n'
        "【路线 B · 绕开】Qwen2.5-VL-AWQ 用的是 AWQ 内核（autoawq /\n"
        "gptqmodel），本来不需要 bnb。可为它单独建一个**不装 bitsandbytes**\n"
        "的干净 env，然后设 CAPTION_QWEN3B_PYTHON=<该 env 的 python.exe> 并\n"
        "重启服务，其余五个模型保持现状。\n"
        "【JoyCaption 例外】它必须依赖 bnb，无法绕开，只能走路线 A 或换到\n"
        "旧工程那个 bnb 完好的 joy env。\n")
    if context:
        head += f"\n触发位置：{context}\n"
    return head


def humanize_error(e: BaseException) -> str:
    """把几类高频底层异常翻译成可行动中文，避免界面只显示半截英文。"""
    s = str(e)
    low = s.lower()
    if "【影境诊断】" in s:
        return s          # 已是我们自己的精确诊断，别再套一层泛化文案
    if ("failed to import transformers.integrations.bitsandbytes" in low or
            "triton.ops" in low or
            ("bitsandbytes" in low and "import" in low and "error" in low)):
        st, err = bnb_status()
        return (bnb_diagnosis(
            st, err,
            context="transformers 导入 bitsandbytes 集成时失败（常见于 "
                    "Qwen2.5-VL-AWQ 等非 bnb 模型被坏掉的 bnb 带崩）")
            + f"\n原始错误：{s[:260]}")
    if "ValidateOpsetForDomain" in s or \
            ("ai.onnx.ml" in low and "opset" in low):
        return (
            "【影境诊断】WD14 的 ai.onnx.ml opset 4 仍被 onnxruntime 拒绝\n"
            "v1.2.3 起程序会用**纯标准库**生成兼容副本（不要求 worker 装 onnx\n"
            "包，不改 HF 缓存原文件）：图里没用 ML 域算子就删掉该声明，用了就\n"
            "降到官方支持的 opset 3。\n"
            "请检查后端日志的 `[caption-worker] WD14 opset: ...` 一行：\n"
            "  · 显示『零依赖生成 opset 兼容副本』却仍报错 → 把该行与完整 stderr\n"
            "    一起反馈；也可能是 onnxruntime 构建过旧，升级它即可。\n"
            "  · 显示『兼容改写失败』→ 说明模型格式超出解析范围，把该行贴出来。\n"
            f"当前 HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(默认)')} · "
            f"缓存={os.environ.get('HF_HUB_CACHE', '(默认)')}\n"
            f"原始错误：{s[:260]}")
    if "preprocessor_config.json" in s and "does not appear" in low:
        return ("权重目录缺少 preprocessor_config.json（processor 配置）。\n"
                "JoyCaption NF4 量化仓常缺此文件；程序会自动从原版仓库回退，"
                "若仍失败请补下（**不要加 --local-dir**，worker 按 repo id 去 "
                "HF 缓存里找）：\n"
                "  hf download fancyfeast/llama-joycaption-alpha-two-hf-llava\n"
                "下载命令见「设置 → 模型下载」，先设好 HF_ENDPOINT 与代理。\n"
                f"原始错误：{s[:260]}")
    if "converting from tiktoken failed" in low or \
            "sentencepiece tokenizer.model" in low:
        return ("JoyCaption 的 tokenizer 是 Llama 3.1（Tiktoken）格式，但仓库里\n"
                "缺少 SentencePiece 的 tokenizer.model，transformers 的 slow→fast\n"
                "转换失败。程序会自动改用 fast tokenizer 重试；若仍失败，请补下\n"
                "带 tokenizer.model 的原版仓库，或升级该 env 的 transformers。\n"
                f"原始错误：{s[:260]}")
    if ("couldn't connect to" in low and "cached files" in low) or \
            "not the path to a directory containing a file named config.json" in low:
        return ("这是**缓存缺失**的固定措辞，不等于网络故障：worker 默认纯离线\n"
                "加载，transformers 找不到本地文件时会写成 'We couldn't connect\n"
                "to ... couldn't find it in the cached files'。\n"
                "请在「设置 → 模型下载」复制补下命令，把仓库下到 HF 缓存（不要\n"
                "用 --local-dir）；或勾选「允许 worker 在线补下」并配好代理/镜像。\n"
                f"当前 HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(默认)')} · "
                f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE', '(默认)')} · "
                f"离线={fp_kwargs().get('local_files_only')}\n"
                f"原始错误：{s[:260]}")
    if "qwen2_5_vl" in low or "does not recognize this architecture" in low:
        return qwen25_diagnosis(s)
    if "autoawq" in low or "gptqmodel" in low or "awq" in low and "kernel" in low:
        return ("AWQ 量化权重缺少推理内核。请按模型卡安装 autoawq 或 "
                "gptqmodel==7.3.1（以模型卡为准），或改用非 AWQ 权重。\n"
                f"原始错误：{s[:260]}")
    if "input type" in low and "bias type" in low:
        return ("模型权重与图像输入 dtype 不一致（processor 输出 float32，"
                "模型是 fp16/bf16）。v1.1 已统一在喂入前 cast；若仍出现，"
                "请检查是否用了自定义 processor。\n"
                f"原始错误：{s[:260]}")
    if "mat1 and mat2 shapes cannot be multiplied" in low:
        return (
            "JoyCaption 的 4bit 量化与 SigLIP vision head 冲突"
            "（**不是显存不足、不是权重损坏、不是网络或 transformers 版本问题**）。\n"
            "  机理：vision_tower.vision_model.head.attention 是 "
            "torch.nn.MultiheadAttention，4bit 加载会把它的 out_proj 换成\n"
            "  Linear4bit（Params4bit，权重是 1-D 打包的 uint8），而 "
            "MultiheadAttention.forward 直接把该权重交给 F.linear，\n"
            "  于是 mat1（1×hidden）乘上了打包数据（1×若干），维度爆炸。\n"
            "  该问题在 John6666/llama-joycaption-alpha-two-hf-llava-nf4 的\n"
            "  上游讨论里由仓库作者本人确认过（『一直报 mat1/mat2 不匹配』，\n"
            "  因此未正式发布推理脚本）；官方 4bit 示例是把 out_proj 换回\n"
            "  普通 nn.Linear 来绕开。\n"
            "  v1.2.2 已在模型加载后自动完成该修复（优先解包保留权重）。\n"
            "  请先看后端日志的 `[caption-worker] JoyCaption vision head：` 一行：\n"
            "    · 显示『已修复』但仍报错 → 把该行与完整 stderr 一起反馈；\n"
            "    · 显示『修复异常』或『不是 MultiheadAttention』 → 说明本机\n"
            "      transformers 的 vision tower 结构不同，把该行贴出来。\n"
            "  彻底方案（可选）：改用原版 BF16 权重 + 运行时 NF4 量化，\n"
            "  见「模型」页说明 / CHANGELOG_v1.2.2.md。\n"
            f"原始错误：{s[:260]}")
    if "lfs pointer" in low or "safetensors" in low and "header" in low:
        return ("权重文件疑似只下载了 LFS 指针 / 元数据。请重新执行 "
                "hf download <repoId> 断点续传，或删除残缺 snapshot 后重下。\n"
                f"原始错误：{s[:260]}")
    return f"{type(e).__name__}: {s}"


def reply(**kw: Any) -> None:
    # ensure_ascii=True：Windows GBK 控制台下 stdout 也只含 ASCII，避免握手崩溃
    sys.stdout.write(json.dumps(kw, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def diag(msg: str) -> None:
    try:
        sys.stderr.write(f"[caption-worker] {msg}\n")
        sys.stderr.flush()
    except Exception:
        pass


def fail(msg: str, kind: str = "runtime") -> None:
    # v1.1：版本 / processor 诊断较长，截断到 900 会把修复命令切掉
    reply(ok=False, error=str(msg)[:1800], kind=kind,
          model=MODEL.get("id", ""), adapter=MODEL.get("adapter", ""))


# ── 权重定位（离线优先）──────────────────────────────────────────────
def hf_cache_roots() -> list[Path]:
    roots = []
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(key):
            roots.append(Path(os.environ[key]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def snapshot_has_weights(d: Path) -> bool:
    """v1.1：区分「完整权重」与「只有 config.json / LFS 指针的 0.00GB 快照」。"""
    try:
        for f in d.iterdir():
            if f.suffix.lower() not in (".safetensors", ".bin", ".onnx", ".gguf"):
                continue
            try:
                if f.is_file() and f.stat().st_size > 1024 * 1024:
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def resolve_local_dir(repo: str, required: tuple[str, ...] = (),
                      require_weights: bool = False) -> str:
    def ok(d: Path) -> bool:
        if not d.is_dir():
            return False
        if required and not all((d / r).is_file() for r in required):
            return False
        return not require_weights or snapshot_has_weights(d)

    project = Path(os.environ.get("CAPTION_MODELS_DIR", "") or "models").resolve()
    cand = project / repo.replace("/", "--")
    if ok(cand):
        return str(cand)
    slug = "models--" + repo.replace("/", "--")
    for root in CACHE_ROOTS or hf_cache_roots():
        base = root / slug
        snaps = base / "snapshots"
        if not snaps.is_dir():
            continue
        for snap in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime,
                           reverse=True):
            if ok(snap):
                return str(snap)
    return ""


def hf_online() -> bool:
    """v1.2.1：设置页「允许 worker 在线补下」注入 CAPTION_HF_ONLINE=1。
    HF_HUB_OFFLINE=1 优先级更高，强制保持离线。"""
    return (os.environ.get("CAPTION_HF_ONLINE") == "1" and
            os.environ.get("HF_HUB_OFFLINE") != "1")


def fp_kwargs(**kw):
    # 默认纯离线（v1.1 起如此）：缓存缺失时 transformers 会写成
    # "We couldn't connect to ... couldn't find it in the cached files"，
    # 容易被误判成网络故障。开启在线补下后才真正允许联网。
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    want_local = bool(MODEL.get("params", {}).get("localFilesOnly", True))
    kw.setdefault("local_files_only", offline or (want_local and not hf_online()))
    rev = MODEL.get("revision") or MODEL.get("params", {}).get("revision") or ""
    if rev:
        kw.setdefault("revision", rev)
    return kw


def from_pretrained(cls, repo: str, *, processor: bool = False, **kw):
    """processor 与 model 分开判定必需文件，避免把 Windows 本地路径当 HF repo id。"""
    kw = fp_kwargs(**kw)
    local = (resolve_local_dir(repo, ("preprocessor_config.json",))
             if processor else
             resolve_local_dir(repo, ("config.json",), require_weights=True))
    target = local or repo
    if not local and kw.get("local_files_only"):
        raise RuntimeError(
            f"离线模式下未找到 {repo} 的完整本地"
            f"{'processor 配置' if processor else '权重（config.json + >1MB 权重文件）'}；"
            f"请执行 hf download {repo} 后重试（不要只保留元数据 snapshot）")
    return cls.from_pretrained(target, **kw)


# ── 图像 ────────────────────────────────────────────────────────────
def load_images(paths: list[str], data_urls: list[str] | None = None,
                max_side: int = 1024):
    from PIL import Image
    out = []
    for i, p in enumerate(paths):
        try:
            if p and Path(p).is_file():
                im = Image.open(p).convert("RGB")
            elif data_urls and i < len(data_urls) and data_urls[i]:
                raw = base64.b64decode(str(data_urls[i]).split(",", 1)[-1])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            else:
                raise FileNotFoundError(f"图片不存在：{p}")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            out.append(im)
        except Exception as e:
            raise RuntimeError(f"读取第 {i+1} 张图片失败：{e}") from e
    if not out:
        raise RuntimeError("infer_batch 未收到任何图片")
    return out


def peak_vram() -> int:
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated() / 1048576)
    except Exception:
        pass
    return 0


def reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def set_seed(seed: Any) -> None:
    try:
        n = int(seed)
    except (TypeError, ValueError):
        return
    if n < 0:
        return
    try:
        import torch
        torch.manual_seed(n)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(n)
    except Exception:
        pass


def model_place(model):
    """兼容 model.device / device_map 两种写法，返回 (device, dtype)。"""
    try:
        p = next(model.parameters())
        return p.device, p.dtype
    except Exception:
        return getattr(model, "device", "cpu"), getattr(model, "dtype", None)


def to_model_inputs(model, inputs):
    """v1.1 关键修复：processor 常输出 float32 pixel_values，模型权重是 fp16/bf16。

    旧版只做 `.to(model.device)`，Florence-2 的视觉卷积会报
    `Input type (float) and bias type (struct c10::Half) should be the same`。
    这里只把**浮点张量**转成模型参数 dtype；input_ids / attention_mask /
    image_grid_thw 等整型张量保持原样，非张量（列表 / 字符串）原样透传。
    """
    import torch
    device, dtype = model_place(model)
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            if (v.is_floating_point() and dtype is not None
                    and dtype in (torch.float16, torch.bfloat16)):
                v = v.to(device=device, dtype=dtype)
            else:
                v = v.to(device)
        out[k] = v
    return out


# ── WD14（ONNX + opset 兼容 + NHWC 自适应，v5.3.4/5 修复）───────────
def _compat_module():
    """worker 是独立脚本，按文件路径加载同目录模块，避免依赖包路径。"""
    import importlib.util
    p = Path(__file__).with_name("onnx_compat.py")
    spec = importlib.util.spec_from_file_location("caption_onnx_compat", p)
    if not spec or not spec.loader:
        raise ImportError(f"无法加载 {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wd_compat(onnx_file: Path) -> tuple[Path, str]:
    """v1.2.3：优先用零依赖的 protobuf 流式改写，不要求 worker 装 onnx 包。

    旧实现遇到 ImportError 会静默返回原文件，于是 opset 4 原样喂给 ORT 又被拒，
    旧提示只让用户去升级 ORT 或补装 onnx 包——把「程序没改写」说成了
    「环境缺包」。现在纯标准库必然可用；只有它真的解析失败时才退回 onnx 包，
    并且**不再静默回退到原始模型**。
    """
    compat_dir = Path(os.environ.get(
        "CAPTION_COMPAT_DIR", str(Path.cwd() / "_wd14_compat")))
    errors: list[str] = []
    try:
        mod = _compat_module()
        out, note = mod.make_opset3_compat(onnx_file, compat_dir)
        return (out or onnx_file), note
    except Exception as e:
        errors.append(f"零依赖改写：{type(e).__name__}: {str(e)[:160]}")
    try:
        import onnx                                   # 兜底：env 里恰好装了
        st = onnx_file.stat()
        import hashlib
        key = hashlib.sha256(
            f"{onnx_file.resolve()}|{st.st_size}|{int(st.st_mtime)}"
            .encode()).hexdigest()[:12]
        out = compat_dir / key / "model.opset3.onnx"
        if out.is_file() and out.stat().st_size > 1024:
            return out, "复用已有 opset 兼容副本（onnx 包）"
        m = onnx.load_model(str(onnx_file), load_external_data=True)
        used = any((n.domain or "") == "ai.onnx.ml" for n in m.graph.node)
        kept, changed = [], False
        for o in m.opset_import:
            if (o.domain or "") == "ai.onnx.ml" and int(o.version) > 3:
                changed = True
                if used:
                    o.version = 3
                    kept.append(o)
            else:
                kept.append(o)
        if not changed:
            return onnx_file, "opset 无需改写（onnx 包复核）"
        del m.opset_import[:]
        m.opset_import.extend(kept)
        out.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(m, str(out))
        return out, "onnx 包生成 ai.onnx.ml opset 3 兼容副本"
    except Exception as e:
        errors.append(f"onnx 包改写：{type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError(
        "WD14 的 ai.onnx.ml opset 4 兼容改写失败，无法安全加载原模型。\n"
        + "\n".join(errors) +
        "\n请把后端 [caption-worker] WD14 opset 日志与这段错误一起反馈。")


def _wd_meta(shape) -> tuple[int, str]:
    dims = list(shape or [])
    layout = "nchw"
    if len(dims) >= 4:
        if dims[1] == 3:
            layout = "nchw"
        elif dims[-1] == 3:
            layout = "nhwc"
    ints = [d for d in dims if isinstance(d, int) and not isinstance(d, bool)]
    cands = [d for d in ints if d > 3 and d != 1]
    return (max(cands) if cands else 448), layout


def _wd_prepare(image, size: int, layout: str):
    import numpy as np
    from PIL import Image
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    a = np.asarray(canvas.resize((size, size), Image.LANCZOS), dtype=np.float32)
    a = a[:, :, ::-1]                       # RGB -> BGR
    arr = a[None, ...] if layout == "nhwc" else a.transpose(2, 0, 1)[None, ...]
    import numpy as np
    return np.ascontiguousarray(arr)


def load_wd14() -> None:
    import csv
    import numpy as np  # noqa: F401
    import onnxruntime as ort
    repo = MODEL["repoId"]
    hit = resolve_local_dir(repo, ("model.onnx", "selected_tags.csv"),
                            require_weights=True)
    if not hit:
        # v1.1：旧版 snapshot_download 在离线模式下可能返回一个只有
        # config / README 的快照（LFS 指针），随后 next(glob("*.onnx")) 为 None，
        # 报「权重不全」却看不出根因。
        from huggingface_hub import snapshot_download
        hit = snapshot_download(repo, local_files_only=True)
        if not snapshot_has_weights(Path(hit)):
            raise RuntimeError(
                f"WD14 权重只有元数据 / LFS 指针（{hit}）。请执行 "
                f"hf download {repo} 断点续传，或检查 HF 缓存里的 .onnx 是否完整。")
    root = Path(hit)
    onnx = next(root.glob("*.onnx"), None)
    csvf = next(root.glob("selected_tags.csv"), None)
    if not onnx or not csvf:
        raise FileNotFoundError(f"WD14 权重不全：{root}；请 hf download {repo}")
    compat, note = _wd_compat(onnx)
    diag(f"WD14 opset: {note}")
    providers = MODEL.get("providers") or ["CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(str(compat), providers=providers)
    except Exception as e:
        diag(f"WD14 ORT 载入失败（副本={compat}）：{str(e)[:300]}")
        if "ValidateOpsetForDomain" not in str(e):
            raise
        raise RuntimeError(
            f"ONNX Runtime 仍拒绝 opset 4：{e}\n"
            f"已尝试的兼容副本：{compat}（见 [caption-worker] WD14 opset 日志）。"
            "\nv1.2.3 的零依赖改写本应消除该声明；若仍失败请把该日志贴出来，"
            "或升级该 env 的 onnxruntime。") from e
    with csvf.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    meta = sess.get_inputs()[0]
    size, layout = _wd_meta(meta.shape)
    STATE.update({"session": sess, "tags": rows, "input": meta.name,
                  "size": size, "layout": layout})
    diag(f"WD14 就绪：{len(rows)} 标签 · shape={list(meta.shape)} "
         f"→ size={size} layout={layout}")


def infer_wd14(images, params, decoder):
    import numpy as np
    sess = STATE["session"]
    batch = np.concatenate(
        [_wd_prepare(im, STATE["size"], STATE["layout"]) for im in images], axis=0)
    try:
        probs = sess.run(None, {STATE["input"]: batch})[0]
    except Exception as e:
        if "invalid dimensions" not in str(e).lower():
            raise
        alt = "nhwc" if STATE["layout"] == "nchw" else "nchw"
        batch = np.concatenate(
            [_wd_prepare(im, STATE["size"], alt) for im in images], axis=0)
        probs = sess.run(None, {STATE["input"]: batch})[0]
        STATE["layout"] = alt
        diag(f"WD14 布局自适应 → {alt}")
    thr = float(params.get("tagThreshold", 0.35))
    cap = int(params.get("tagMaxCount", 40))
    include_rating = truthy(params.get("includeRating", True))
    out = []
    for row_prob in probs:
        general, chars, rating = [], [], {}
        for row, p in zip(STATE["tags"], row_prob):
            name = str(row.get("name", "")).strip()
            cat = str(row.get("category", "")).strip()
            score = float(p)
            if cat == "9":
                rating[name] = round(score, 4)
                continue
            if score < thr:
                continue
            (chars if cat == "4" else general).append((name, score))
        general.sort(key=lambda x: -x[1])
        chars.sort(key=lambda x: -x[1])
        tags = [n.replace("_", " ") for n, _ in (chars + general)][:cap]
        text = ", ".join(tags)
        out.append({"text": text, "raw": text, "tags": tags,
                    "rating": rating if include_rating else {},
                    "elapsedMs": 0, "peakVramMb": 0})
    return out


# ── 生成式模型 ──────────────────────────────────────────────────────
JOY_TEMPLATES = {
    "flux": "Write a long descriptive caption for this image in a formal tone. "
            "Describe the subject, composition, lighting, camera and lens, "
            "materials, colors and style in one continuous paragraph.",
    "sdxl": "Write a detailed comma-separated list of prompt keywords for this image, "
            "including subject, pose, lighting, camera, style and quality tags.",
    "danbooru": "Write a descriptive caption for this image in a formal tone, "
                "then list the most relevant Danbooru-style tags.",
    "plain": "Write a long descriptive caption for this image in a formal tone.",
}

DEFAULT_PROMPTS = {
    "florence": "",
    "qwen2vl": "Describe this image in great detail, including subject, composition, "
               "lighting, camera, materials and style.",
    "qwen25vl": "请用一段中文详细描述这张图片，包含主体、构图、光线、镜头、材质与风格。",
    "joy": "",
}


def load_florence() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    repo = MODEL["repoId"]
    proc = from_pretrained(AutoProcessor, repo, processor=True,
                           trust_remote_code=True)
    model = from_pretrained(AutoModelForCausalLM, repo, trust_remote_code=True,
                            torch_dtype=torch.float16).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    STATE.update({"processor": proc, "model": model})
    diag(f"Florence 就绪：{repo}")


def load_qwen2vl() -> None:
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    repo = MODEL["repoId"]
    proc = from_pretrained(AutoProcessor, repo, processor=True)
    model = from_pretrained(Qwen2VLForConditionalGeneration, repo,
                            torch_dtype="auto", device_map="auto").eval()
    STATE.update({"processor": proc, "model": model})
    diag(f"Qwen2-VL 就绪：{repo}")


def repo_has_remote_code(repo: str) -> bool:
    """config.json 带 auto_map 且对应 .py 确实在本地目录里，才算有 remote code。"""
    d = resolve_local_dir(repo, ("config.json",))
    if not d:
        return False
    try:
        cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
        amap = cfg.get("auto_map") or {}
        files = {str(v).split(".")[0] + ".py" for v in amap.values()
                 if isinstance(v, str) and "." in v}
        return bool(files) and all((Path(d) / f).is_file() for f in files)
    except Exception:
        return False


def load_qwen25vl() -> None:
    """v1.1.2：能力探测 + 精确诊断。

    v1.1.1 曾无条件在架构报错后带 trust_remote_code 重试，但
    Qwen2.5-VL-3B-Instruct-AWQ 的 config.json 没有 auto_map、仓库不带
    modeling_*.py，重试必然二次失败。现在只有真的存在 remote code 时才开启；
    否则直接给出「该解释器缺 qwen2_5_vl 实现」的可行动诊断。
    """
    from transformers import AutoProcessor
    repo = MODEL["repoId"]
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VL
        loader = "Qwen2_5_VLForConditionalGeneration"
    except ImportError:
        from transformers import AutoModelForCausalLM as VL
        loader = "AutoModelForCausalLM"

    remote = repo_has_remote_code(repo)
    kw: dict[str, Any] = {"torch_dtype": "auto", "device_map": "auto"}
    if remote:
        kw["trust_remote_code"] = True
    try:
        proc = from_pretrained(AutoProcessor, repo, processor=True)
        model = from_pretrained(VL, repo, **kw)
    except Exception as e:
        low = str(e).lower()
        if "qwen2_5_vl" not in low and \
                "does not recognize this architecture" not in low and \
                "unrecognized configuration" not in low:
            raise
        raise RuntimeError(qwen25_diagnosis(str(e))) from e
    model = model.eval()
    STATE.update({"processor": proc, "model": model, "loader": loader})
    diag(f"Qwen2.5-VL 就绪：{repo} · {loader} · remote_code={remote}")


def joy_processor_candidates(model: dict[str, Any]) -> list[str]:
    """processor 候选仓库：优先显式配置 → 模型自身 → 原版 JoyCaption 仓库。"""
    out: list[str] = []
    for key in ("processorRepoId", "repoId"):
        v = str(model.get(key) or "").strip()
        if v:
            out.append(v)
    out.extend(str(x) for x in (model.get("processorFallbackIds") or []) if x)
    out.extend(JOY_PROCESSOR_FALLBACKS)
    seen, uniq = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def repair_vision_head_attention(model, torch, dtype) -> str:
    """v1.2.2 关键修复：4bit 量化与 SigLIP vision head 不兼容。

    JoyCaption 的 vision tower 是 SigLIP(2)，其 pooling head 用的是
    ``torch.nn.MultiheadAttention``。q/k/v 合并成一个裸 ``in_proj_weight``
    Parameter（bnb 不会动它），但 ``out_proj`` 是 ``nn.Linear``，加载 4bit
    权重时会被替换成 ``Linear4bit``（Params4bit，权重是 **1-D 打包的 uint8**）。

    ``MultiheadAttention.forward`` 走 ``F.multi_head_attention_forward``，
    直接取 ``out_proj.weight`` 喂给 ``F.linear``，于是拿到打包数据：

        mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)

    这与显存、权重完整性、transformers 版本都无关，是量化参数形态问题。
    官方 4bit 示例脚本的做法就是把 ``out_proj`` 换回普通 ``nn.Linear``：
    https://gist.github.com/ (fpgaminer/joycaption 的 joycaption_4bit.py)

    这里优先用 bnb 解包**保留原权重**，解包不可用才回退到重建。
    LLaVA 取 ``hidden_states[-2]`` 作为图像特征，head 的输出不进入
    projector，因此即便重建也不影响反推结果。
    """
    try:
        head = getattr(getattr(getattr(model, "vision_tower", None),
                               "vision_model", None), "head", None)
        attn = getattr(head, "attention", None)
    except Exception:
        return "vision head 不可访问，跳过"
    mha_cls = getattr(getattr(torch, "nn", None), "MultiheadAttention", None)
    if attn is None or mha_cls is None or not isinstance(attn, mha_cls):
        return "head.attention 不是 nn.MultiheadAttention，无需修复"
    proj = getattr(attn, "out_proj", None)
    w = getattr(proj, "weight", None) if proj is not None else None
    if w is None:
        return "head.attention.out_proj 无权重，跳过"

    dim_fn = getattr(w, "dim", None)
    ndim = dim_fn() if callable(dim_fn) else 0
    is_float = bool(getattr(w, "is_floating_point", lambda: True)())
    shape = tuple(getattr(w, "shape", ()) or ())
    broken = ndim != 2 or not is_float or \
        (len(shape) == 2 and shape[0] != shape[1])
    proj_name = type(proj).__name__
    if not broken:
        return "out_proj 权重已是 2-D 浮点方阵，无需修复"

    embed_dim = int(getattr(attn, "embed_dim", 0) or 0)
    if not embed_dim and len(shape) == 2:
        embed_dim = int(shape[0])
    if embed_dim <= 0:
        return "无法确定 embed_dim，跳过修复"

    device = model_place(model)[0]
    has_bias = getattr(proj, "bias", None) is not None
    restored = None
    dequantized = False
    # ① 优先解包保留权重
    try:
        import bitsandbytes as bnb
        qs = getattr(w, "quant_state", None)
        if qs is not None:
            deq = bnb.functional.dequantize_4bit(w.data, qs)
            deq = deq.to(device=device, dtype=dtype)
            lin = torch.nn.Linear(embed_dim, embed_dim, bias=has_bias,
                                  device=device, dtype=dtype)
            with torch.no_grad():
                lin.weight.copy_(deq.reshape(embed_dim, embed_dim))
                if has_bias and lin.bias is not None:
                    lin.bias.copy_(proj.bias.detach().to(
                        device=device, dtype=dtype))
            restored = lin
            dequantized = True
    except Exception as e:
        diag(f"vision head out_proj 解包失败，改用重建：{str(e)[:140]}")
    # ② 回退：重建（head 输出不参与 LLaVA 图像特征）
    if restored is None:
        restored = torch.nn.Linear(embed_dim, embed_dim, bias=has_bias,
                                   device=device, dtype=dtype)
    attn.out_proj = restored
    return (f"已修复 vision head out_proj：{proj_name} → nn.Linear"
            f"（embed_dim={embed_dim}，shape={shape or (ndim,)}，"
            f"{'解包保留权重' if dequantized else '重建'}）")


def joy_load_processor(target: str):
    """v1.2.1：JoyCaption 基于 Llama 3.1，仓库常只有 tiktoken 的
    tokenizer.json 而没有 SentencePiece 的 tokenizer.model。AutoProcessor
    构造 slow→fast 时会抛 "Converting from Tiktoken failed"。强制
    use_fast=True 直接读 tokenizer.json 即可绕过转换。"""
    from transformers import AutoProcessor
    try:
        return AutoProcessor.from_pretrained(target, **fp_kwargs())
    except Exception as e:
        if "Converting from Tiktoken failed" not in str(e) and \
                "SentencePiece" not in str(e):
            raise
        diag("processor 缺 tokenizer.model，改用 fast tokenizer 重试")
        return AutoProcessor.from_pretrained(target, use_fast=True, **fp_kwargs())


def load_joy() -> None:
    """v1.1.1：不做版本门禁，按能力直接加载（同旧工程 v5.3.5）。

    LlavaForConditionalGeneration 在 4.48.3 即可用；transformersPin 只是
    文档建议。processor 分离 / bnb 明确报错 / 权重门禁 / dtype 归一化保留。
    """
    repo = str(MODEL["repoId"])
    quant = str(MODEL.get("quant") or "")
    # v1.2.3：把依赖检查放到 import torch / transformers 之前 —— 坏掉的 bnb
    # 往往会让 transformers 自身都 import 失败，那时再也走不到这里。
    # bitsandbytes 对「运行时 4bit 量化」与「预量化 NF4 权重」都必需；
    # 缺了就明确报错，绝不把 Beta One 悄悄换成 Alpha Two NF4。
    if quant in ("nf4", "nf4-prebuilt"):
        st, err = bnb_status()
        if st != "ok":
            mid = str(MODEL.get("id", "joy")).upper().replace("-", "_")
            text = bnb_diagnosis(
                st, err,
                context=f"JoyCaption {MODEL.get('label', mid)} 加载 NF4 权重")
            if st == "missing":
                text += (f"\n也可改设 CAPTION_{mid}_PYTHON 指向旧工程装好 bnb 的 "
                         "joy env 的 python.exe 并重启（其余模型不用动）。\n"
                         "注意：altModelIds 只是备用仓库提示，不会自动替换你选中的模型。")
            raise RuntimeError(text)

    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": 0}
    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        # 官方 4bit 示例用 bnb_4bit_quant_storage=bf16 让量化参数与模型同 dtype；
        # 老版本 BitsAndBytesConfig 不认这个参数时会告警，这里做能力探测回退。
        bnb_kw: dict[str, Any] = {
            "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": torch.bfloat16,
        }
        try:
            kw["quantization_config"] = BitsAndBytesConfig(
                **bnb_kw, bnb_4bit_quant_storage=torch.bfloat16)
        except (TypeError, ValueError):
            kw["quantization_config"] = BitsAndBytesConfig(**bnb_kw)
    # quant == "nf4-prebuilt"：config.json 自带量化配置，不能再套 BitsAndBytesConfig

    # processor 与权重分离：NF4 量化仓常缺 preprocessor_config.json，
    # 从 Alpha Two / Beta One 原版仓库回退，权重仍使用用户选择的 repo。
    last = None
    proc = None
    used_repo = ""
    for cand in joy_processor_candidates(MODEL):
        local = resolve_local_dir(cand, ("preprocessor_config.json",))
        target = local or cand
        try:
            proc = joy_load_processor(target)
            used_repo = cand
            diag(f"JoyCaption processor 命中：{cand} → {target}")
            break
        except Exception as e:
            last = e
            diag(f"JoyCaption processor 候选 {cand} 不可用：{str(e)[:160]}")
    if proc is None:
        cmds = "\n".join(f"  hf download {c}" for c in
                         joy_processor_candidates(MODEL)[:3])
        raise RuntimeError(
            "JoyCaption 找不到可用的 processor（preprocessor_config.json）。\n"
            "请补下任一原版仓库后重启（下到 HF 缓存，**不要加 --local-dir**）：\n"
            + cmds +
            "\n下载命令见「设置 → 模型下载」；需先配好 HF_ENDPOINT 与代理，"
            "或勾选「允许 worker 在线补下」。\n"
            f"当前 HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(默认)')} · "
            f"HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE', '(默认)')} · "
            f"离线加载={fp_kwargs().get('local_files_only')}\n"
            f"最后一次错误：{humanize_error(last) if last else '无'}")

    model_local = resolve_local_dir(repo, ("config.json",), require_weights=True)
    if not model_local and not hf_online():
        raise RuntimeError(
            f"离线模式下 {repo} 没有完整权重（可能只有元数据 / LFS 指针）。"
            f"请执行 hf download {repo} 断点续传后重启服务；"
            f"或勾选「允许 worker 在线补下」。")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_local or repo, **kw, **fp_kwargs()).eval()
    # v1.2.2：4bit 量化会把 SigLIP vision head 的 out_proj 换成 Linear4bit，
    # 而 nn.MultiheadAttention 直接拿打包权重做 F.linear → mat1/mat2 维度爆炸。
    # 在第一次 forward 之前还原，两条量化路径（运行时 / 预量化）都覆盖。
    head_repair = "未执行"
    try:
        head_repair = repair_vision_head_attention(
            model, torch, torch.bfloat16)
        diag(f"JoyCaption vision head：{head_repair}")
    except Exception as e:
        diag(f"JoyCaption vision head 修复异常（继续尝试推理）："
             f"{type(e).__name__}: {str(e)[:180]}")
        head_repair = f"修复异常：{type(e).__name__}"
    STATE.update({"processor": proc, "model": model, "model_id": repo,
                  "processorRepoId": used_repo, "headRepair": head_repair})
    diag(f"JoyCaption 就绪：权重={repo} · processor={used_repo} · {head_repair}")


def infer_florence(images, params, dec_kw):
    import torch
    proc, model = STATE["processor"], STATE["model"]
    task = params.get("task") or "<MORE_DETAILED_CAPTION>"
    override = str(params.get("promptOverride") or "").strip()
    prompts = [override or task] * len(images)
    reset_peak()
    t0 = time.perf_counter()
    inputs = proc(text=prompts, images=images, return_tensors="pt", padding=True)
    inputs = to_model_inputs(model, inputs)
    with torch.no_grad():
        ids = model.generate(**inputs, **dec_kw)
    texts = proc.batch_decode(ids.detach().cpu(), skip_special_tokens=True)
    ms = round((time.perf_counter() - t0) * 1000)
    return [{"text": t.strip(), "raw": t.strip(), "tags": [], "rating": {},
             "elapsedMs": ms, "peakVramMb": peak_vram()} for t in texts]


def infer_qwen(images, params, dec_kw, kind: str):
    import torch
    proc, model = STATE["processor"], STATE["model"]
    override = str(params.get("promptOverride") or "").strip()
    chinese = truthy(params.get("chinese", True))
    if kind == "qwen25vl" and not override:
        instruction = ("请用一段中文详细描述这张图片，包含主体、构图、光线、镜头、材质与风格。"
                       if chinese else DEFAULT_PROMPTS["qwen2vl"])
    else:
        instruction = override or DEFAULT_PROMPTS["qwen2vl"]
    msgs, imgs = [], []
    for im in images:
        imgs.append(im)
        msgs.append([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": instruction}]}])
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
             for m in msgs]
    reset_peak()
    t0 = time.perf_counter()
    inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt")
    inputs = to_model_inputs(model, inputs)
    with torch.no_grad():
        ids = model.generate(**inputs, **dec_kw)
    trimmed = [o[len(i):].detach().cpu() for i, o in
               zip(inputs["input_ids"], ids)]
    raws = proc.batch_decode(trimmed, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)
    ms = round((time.perf_counter() - t0) * 1000)
    return [{"text": r.strip(), "raw": r.strip(), "tags": [], "rating": {},
             "elapsedMs": ms, "peakVramMb": peak_vram()} for r in raws]


def infer_joy(images, params, dec_kw):
    """LLaVA 整合权重对多图 batch 支持有限，逐张推理但保持 batch 接口。"""
    import torch
    proc, model = STATE["processor"], STATE["model"]
    tpl = params.get("template") or "flux"
    override = str(params.get("promptOverride") or "").strip()
    prompt = override or JOY_TEMPLATES.get(tpl, JOY_TEMPLATES["flux"])
    convo = [{"role": "system", "content": "You are a helpful image captioner."},
             {"role": "user", "content": prompt}]
    convo_string = proc.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=True)
    out = []
    for im in images:
        reset_peak()
        t0 = time.perf_counter()
        inputs = proc(text=[convo_string], images=[im], return_tensors="pt")
        inputs = to_model_inputs(model, inputs)
        with torch.no_grad():
            ids = model.generate(**inputs, **dec_kw)[0]
        trimmed = ids[inputs["input_ids"].shape[1]:].detach().cpu()
        raw = proc.tokenizer.decode(trimmed, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
        out.append({"text": raw, "raw": raw, "tags": [], "rating": {},
                    "elapsedMs": round((time.perf_counter() - t0) * 1000),
                    "peakVramMb": peak_vram()})
    return out


# ── mock / rest ─────────────────────────────────────────────────────
def infer_mock(images, params, dec_kw):
    out = []
    for i, im in enumerate(images):
        txt = (f"[MOCK {MODEL.get('id','mock')}] a detailed caption of image {i+1}, "
               f"size {im.width}x{im.height}, subject, composition, soft lighting, "
               f"shallow depth of field")
        out.append({"text": txt, "raw": txt,
                    "tags": ["mock", "demonstration"],
                    "rating": {"general": 0.99},
                    "elapsedMs": 5, "peakVramMb": 0})
    return out


def infer_rest(images, params, dec_kw):
    import urllib.request
    url = str(MODEL.get("url") or "").strip()
    if not url:
        raise RuntimeError("自定义 REST 模型未配置 url")
    out = []
    for im in images:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        payload = {"image": "data:image/png;base64," +
                   base64.b64encode(buf.getvalue()).decode(),
                   "params": params, "decoder": dec_kw}
        req = urllib.request.Request(
            url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = str(data.get("text") or data.get("caption") or "")
        out.append({"text": text, "raw": text, "tags": data.get("tags") or [],
                    "rating": data.get("rating") or {},
                    "elapsedMs": round((time.perf_counter() - t0) * 1000),
                    "peakVramMb": 0})
    return out


LOADERS = {"wd14": load_wd14, "florence": load_florence,
           "qwen2vl": load_qwen2vl, "qwen25vl": load_qwen25vl,
           "joy": load_joy}
INFERERS = {"wd14": lambda ims, p, d: infer_wd14(ims, p, d),
            "florence": infer_florence,
            "qwen2vl": lambda ims, p, d: infer_qwen(ims, p, d, "qwen2vl"),
            "qwen25vl": lambda ims, p, d: infer_qwen(ims, p, d, "qwen25vl"),
            "joy": infer_joy, "mock": infer_mock, "rest": infer_rest}


def do_load() -> None:
    adapter = MODEL.get("adapter", "mock")
    if STATE.get("loaded"):
        return
    if adapter in LOADERS:
        LOADERS[adapter]()
    elif adapter in ("mock", "rest"):
        pass
    else:
        raise RuntimeError(f"未知 adapter：{adapter}")
    STATE["loaded"] = True


def do_infer(req: dict[str, Any]) -> dict[str, Any]:
    import importlib.util
    # decode_kwargs 从主工程 models.py 动态载入，保证 worker 与前端同一份定义
    spec = importlib.util.spec_from_file_location(
        "_caption_models", str(Path(__file__).with_name("models.py")))
    m = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(m)

    params = dict(req.get("params") or {})
    decoder = dict(req.get("decoder") or {})
    dec_kw = m.decode_kwargs(decoder, params) if MODEL.get("supportsDecoder") else {}
    set_seed(decoder.get("seed", -1))
    images = load_images(req.get("paths") or [], req.get("dataUrls"),
                         int(params.get("imageMaxSide", 1024)))
    adapter = MODEL.get("adapter", "mock")
    fn = INFERERS.get(adapter)
    if not fn:
        raise RuntimeError(f"未知 adapter：{adapter}")
    t0 = time.perf_counter()
    results = fn(images, params, dec_kw)
    return {"results": results, "batch": len(images),
            "elapsedMs": round((time.perf_counter() - t0) * 1000)}


def main() -> int:
    global MODEL, CACHE_ROOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", default="{}")
    a = ap.parse_args()
    try:
        MODEL = json.loads(a.config_json)
    except Exception as e:
        MODEL = {"id": "unknown", "adapter": "mock"}
        diag(f"config-json 解析失败：{e}")
    CACHE_ROOTS = hf_cache_roots()
    diag(f"HF 环境：endpoint={os.environ.get('HF_ENDPOINT', '(默认 huggingface.co)')}"
         f" · offline={os.environ.get('HF_HUB_OFFLINE', '0')}"
         f" · disableXet={os.environ.get('HF_HUB_DISABLE_XET', '0')}"
         f" · cache={os.environ.get('HF_HUB_CACHE') or os.environ.get('HF_HOME') or '(默认)'}"
         f" · online={os.environ.get('CAPTION_HF_ONLINE', '0')}"
         f" · 查找根目录={[str(p) for p in CACHE_ROOTS]}")
    reply(ok=True, ready=True, model=MODEL.get("id", ""),
          adapter=MODEL.get("adapter", ""), python=sys.executable)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "load":
                do_load()
                reply(ok=True, loaded=True, adapter=MODEL.get("adapter", ""))
            elif op == "infer_batch":
                do_load()
                reply(ok=True, **do_infer(req))
            elif op == "health":
                reply(ok=True, loaded=STATE.get("loaded", False),
                      adapter=MODEL.get("adapter", ""))
            elif op == "unload":
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                reply(ok=True, unloaded=True)
                break
            else:
                fail(f"未知 op：{op}")
        except Exception as e:
            diag(traceback.format_exc()[-1200:])
            text = humanize_error(e)
            dep_marks = ("ImportError", "需要 transformers", "需要 bitsandbytes",
                         "AWQ 量化权重缺少", "未安装", "未找到", "【影境诊断】")
            kind = ("dependency" if isinstance(e, ImportError)
                    or any(x in text for x in dep_marks) else "runtime")
            fail(text, kind)
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

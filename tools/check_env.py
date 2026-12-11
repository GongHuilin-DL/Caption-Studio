#!/usr/bin/env python3
r"""影境 Caption Studio · 本机模型环境自检（不加载任何权重）。

用法：
    python tools/check_env.py
    python tools/check_env.py --json

检查内容：
* 每个模型**实际会用到**哪个 python.exe，以及这个路径是怎么解析出来的
* 该解释器里的 transformers / torch 版本、关键架构类与依赖是否存在
* HF 缓存目录是否命中（只看路径，不读权重内容）
* 按模型给出「可加载 / 缺什么」结论与可直接复制的修复命令

v1.1.2：不做任何版本 assert，但会把真实能力摊开——
transformers 4.48.x 没有注册 qwen2_5_vl，这是库的事实，不是版本门禁。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.engine import Worker  # noqa: E402
from server.models import ADAPTER_DEPS, ModelRegistry  # noqa: E402

# 单个 probe 输出一行 JSON；只做 import / hasattr，不加载任何权重。
PROBE = r"""
import json, importlib.util
r = {}
try:
    import transformers as t
    r['transformers'] = str(t.__version__)
    r['qwen25_cls'] = hasattr(t, 'Qwen2_5_VLForConditionalGeneration')
    r['llava_cls'] = hasattr(t, 'LlavaForConditionalGeneration')
except Exception as e:
    r['transformers'] = 'MISSING'
    r['qwen25_cls'] = False
    r['llava_cls'] = False
    r['transformers_error'] = str(e)[:120]
try:
    import torch
    r['torch'] = str(torch.__version__)
except Exception:
    r['torch'] = 'MISSING'
for key, mod in (('bitsandbytes','bitsandbytes'), ('qwen_vl_utils','qwen_vl_utils'),
                 ('autoawq','autoawq'), ('gptqmodel','gptqmodel'),
                 ('onnxruntime','onnxruntime'), ('triton','triton'),
                 ('pillow','PIL')):
    try:
        r[key] = importlib.util.find_spec(mod) is not None
    except Exception:
        r[key] = False
# v1.2.3：find_spec 只能说明「装了」，不能说明「能 import」。
# Windows 上 triton.ops 缺失会让 bnb 处于半坏状态，连不需要 bnb 的
# Qwen2.5-VL-AWQ 都会被 transformers 的 bnb integration 带崩。
r['bitsandbytes_ok'] = False
r['bitsandbytes_error'] = ''
if r.get('bitsandbytes'):
    try:
        import bitsandbytes
        r['bitsandbytes_ok'] = True
        r['bitsandbytes_version'] = str(getattr(bitsandbytes, '__version__', '?'))
    except Exception as e:
        r['bitsandbytes_error'] = type(e).__name__ + ': ' + str(e)[:200]
r['bnb_healthy'] = (not r.get('bitsandbytes')) or r['bitsandbytes_ok']
print(json.dumps(r))
"""

# 每个 adapter 真正需要的能力；qwen25vl 的 qwen25_cls 是硬条件。
REQUIRED = {
    "wd14": [("onnxruntime", "onnxruntime"), ("pillow", "Pillow")],
    "florence": [("torch_ok", "torch"), ("transformers_ok", "transformers"),
                 ("pillow", "Pillow")],
    "qwen2vl": [("torch_ok", "torch"), ("transformers_ok", "transformers"),
                ("qwen_vl_utils", "qwen-vl-utils"), ("pillow", "Pillow")],
    "qwen25vl": [("torch_ok", "torch"), ("transformers_ok", "transformers"),
                 ("qwen25_cls", "transformers 原生 Qwen2_5_VL 架构类"),
                 ("qwen_vl_utils", "qwen-vl-utils"), ("pillow", "Pillow"),
                 ("bnb_healthy", "bitsandbytes 依赖链完好（坏掉会拖垮 AWQ 加载）")],
    "joy": [("torch_ok", "torch"), ("transformers_ok", "transformers"),
            ("llava_cls", "LlavaForConditionalGeneration"),
            ("bitsandbytes_ok", "bitsandbytes 可正常 import"),
            ("pillow", "Pillow")],
}

FIX = {
    "wd14": "onnxruntime onnx numpy pillow huggingface_hub",
    "florence": "torch transformers pillow accelerate",
    "qwen2vl": "torch transformers pillow qwen-vl-utils",
    "qwen25vl": '"transformers>=4.49" torch pillow qwen-vl-utils accelerate',
    "joy": "torch transformers pillow accelerate bitsandbytes",
}


def cache_hit(repo: str) -> str:
    roots = []
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(k):
            roots.append(Path(os.environ[k]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    if os.environ.get("CAPTION_MODELS_DIR"):
        roots.append(Path(os.environ["CAPTION_MODELS_DIR"]))
    slug = "models--" + repo.replace("/", "--")
    for r in roots:
        for d in (r / slug, r / repo.replace("/", "--")):
            if d.is_dir():
                return str(d)
    return ""


def probe(py: str) -> dict:
    try:
        r = subprocess.run([py, "-c", PROBE], capture_output=True,
                           text=True, timeout=15)
        line = (r.stdout or "").strip().splitlines()
        if r.returncode == 0 and line:
            out = json.loads(line[-1])
        else:
            out = {"_error": ((r.stderr or r.stdout or "").strip()
                              .splitlines() or ["无法执行"])[-1][:180]}
    except Exception as e:
        out = {"_error": f"无法执行解释器：{e}"}
    out["torch_ok"] = out.get("torch", "MISSING") != "MISSING"
    out["transformers_ok"] = out.get("transformers", "MISSING") != "MISSING"
    return out


def _cap(caps: dict, key: str):
    """兼容旧版 probe / 测试里没有新字段的 caps 字典。"""
    if key in caps:
        return caps[key]
    if key == "bitsandbytes_ok":
        return caps.get("bitsandbytes", False)
    if key == "bnb_healthy":
        return True                 # 旧数据未检测 => 不凭空判失败
    return caps.get(key)


def evaluate(adapter: str, caps: dict) -> tuple[bool, list[str], str]:
    if adapter in ("mock", "rest"):
        return True, [], ""
    missing = [label for key, label in REQUIRED.get(adapter, [])
               if not _cap(caps, key)]
    if caps.get("_error") and not caps.get("torch_ok"):
        missing.insert(0, "解释器本身无法探测")
    return (not missing), missing, ""


def main() -> int:
    ap = argparse.ArgumentParser(description="影境 Caption Studio 环境自检")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    reg = ModelRegistry(ROOT / "config" / "models.json")
    wf = ROOT / "server" / "vision_worker.py"
    rows = []
    for m in reg.list():
        w = Worker(m, wf)
        py, why = w.resolve_python()
        caps = probe(py)
        ok, missing, _ = evaluate(m.get("adapter", ""), caps)
        mid = str(m.get("id", "")).upper().replace("-", "_")
        fix = ""
        if missing:
            deps = FIX.get(m.get("adapter", ""), ADAPTER_DEPS.get(
                m.get("adapter", ""), ""))
            fix = f'"{py}" -m pip install {deps}'
        rows.append({
            "model": m["id"], "adapter": m["adapter"],
            "repoId": m.get("repoId", ""), "python": py, "pythonSource": why,
            "ready": ok, "missing": missing,
            "transformers": caps.get("transformers", "?"),
            "torch": caps.get("torch", "?"),
            "qwen25Class": caps.get("qwen25_cls", False),
            "llavaClass": caps.get("llava_cls", False),
            "bitsandbytes": caps.get("bitsandbytes", False),
            "bitsandbytesOk": caps.get("bitsandbytes_ok", False),
            "bitsandbytesError": caps.get("bitsandbytes_error", ""),
            "triton": caps.get("triton", False),
            "probeError": caps.get("_error", ""),
            "cacheHit": (cache_hit(m.get("repoId", ""))
                         if m.get("repoId") else "（无需权重）") or
                        "未命中（首次运行按需下载或转离线报错）",
            "fix": fix,
            "envVar": f"CAPTION_{mid}_PYTHON",
        })
    env = {k: os.environ.get(k, "") for k in
           ("HF_ENDPOINT", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_XET",
            "HF_HUB_CACHE", "HF_HOME", "CAPTION_HF_ONLINE",
            "CAPTION_MODELS_DIR", "CAPTION_VISION_PYTHON",
            "CAPTION_QWEN3B_PYTHON", "PA_VISION_QWEN3B_PYTHON",
            "CONDA_PREFIX")}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = "********"          # 只显示「有」，不回显明文
    out = {"ok": all(r["ready"] for r in rows), "rows": rows, "env": env}
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    print("=" * 78)
    print(" 影境 Caption Studio · 环境自检（不加载权重、不做版本断言）")
    print("=" * 78)
    for r in rows:
        print(f"\n[{r['model']}] {r['adapter']}  {r['repoId']}")
        print(f"  python   : {r['python']}")
        print(f"  来源     : {r['pythonSource']}")
        print(f"  环境     : transformers {r['transformers']} · torch {r['torch']}"
              f" · qwen25类 {'有' if r['qwen25Class'] else '无'}"
              f" · llava类 {'有' if r['llavaClass'] else '无'}"
              f" · bnb {'有' if r['bitsandbytes'] else '无'}"
              f"（可 import {'是' if r['bitsandbytesOk'] else '否'}）"
              f" · triton {'有' if r['triton'] else '无'}")
        if r["bitsandbytesError"]:
            print(f"  bnb 错误 : {r['bitsandbytesError']}")
            print( "  提示     : 这是「装了但导入失败」，不是没装；"
                   "重复 pip install 不会解决。")
            print(f"  排查     : \"{r['python']}\" -m pip show "
                  "bitsandbytes triton triton-windows")
        if r["probeError"]:
            print(f"  探测错误 : {r['probeError']}")
        print(f"  结论     : {'就绪' if r['ready'] else '缺 ' + ' / '.join(r['missing'])}")
        print(f"  权重缓存 : {r['cacheHit']}")
        if r["fix"]:
            print(f"  修复     : {r['fix']}")
        if not r["ready"]:
            print(f"  或只给它 : set {r['envVar']}=<已装好依赖的 env 的 python.exe>")
    print("\n" + "-" * 78)
    print("说明：")
    print("  · 旧工程 v5.3.5 的 python=auto 会主动找 envs/qwen25、envs/joy、envs/wd14；")
    print("    影境 v1.1.2 起沿用同一规则，也会读 PA_VISION_*_PYTHON。")
    print("  · transformers 4.48.x 本身没有 qwen2_5_vl 架构实现，且 Qwen2.5-VL-AWQ")
    print("    仓库不带 auto_map，回退 / trust_remote_code 都补不齐；该模型需要一个")
    print("    >=4.49 的解释器。其余五个模型不需要动。")
    print("  · 若旧 env 不在默认位置：设 CAPTION_MODELS_DIR 指向它的上级目录，")
    print("    或直接在「模型」页把该模型的 python 填成绝对路径，然后重启服务。")
    print("  · v1.2.3：bitsandbytes 会做真实 import 探测。Windows 上 triton 3.x")
    print("    移除了 triton.ops，部分 bnb 版本仍会 import 它 —— 这种「装了但坏掉」")
    print("    的状态会让 JoyCaption 误报缺 bnb、并让 Qwen2.5-VL-AWQ 报")
    print("    Failed to import transformers.integrations.bitsandbytes。")
    print("    auto 解析现在会按能力挑选解释器；也可用 CAPTION_QWEN3B_PYTHON 给")
    print("    AWQ 指定一个不装 bnb 的干净 env（AWQ 用 autoawq / gptqmodel）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

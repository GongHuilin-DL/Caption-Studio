r"""模型注册表 · 内置 6 个图像反推后端 + 用户自定义模型。

设计要点
--------
* 与「提示词工坊 v5.3.5」的 6 个 vision 后端一一对应，repoId / revision /
  quant / transport 沿用原配置，可直接复用你已有的 HF 缓存。
* 每个模型声明 `paramsSchema`（模型特有参数）与 `decoderSchema`（解码策略），
  前端据此**自动生成表单**，新增模型不需要改前端。
* 自定义模型写入 config/models.json：可基于内置 adapter 换 repoId / 参数，
  也可用 `rest` 接任何新的图像反推 HTTP 服务（未来扩展无需改代码）。
* `python` 支持 auto / 绝对路径：不同模型可指向不同 conda env，避免
  transformers 版本冲突（沿用原工程的三环境隔离经验）。
"""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

# ── 可复用的参数片段 ────────────────────────────────────────────────
P = {
    "promptOverride": {
        "type": "textarea", "label": "自定义指令（留空用模型默认）", "default": "",
        "help": "覆盖模型内置的提问/任务提示语；JoyCaption / Florence / Qwen 生效"},
    "maxNewTokens": {
        "type": "int", "label": "最大生成 token 数", "default": 384,
        "min": 16, "max": 2048, "step": 16, "unit": "tokens"},
    "imageMaxSide": {
        "type": "int", "label": "图片最长边", "default": 1024,
        "min": 256, "max": 2048, "step": 64, "unit": "px"},
    "tagThreshold": {
        "type": "float", "label": "标签置信度阈值", "default": 0.35,
        "min": 0.0, "max": 1.0, "step": 0.01},
    "tagMaxCount": {
        "type": "int", "label": "最多输出标签数", "default": 40,
        "min": 1, "max": 200, "step": 1},
    "includeRating": {
        "type": "bool", "label": "附带 rating 评分", "default": True},
    "template": {
        "type": "select", "label": "提示语模板", "default": "flux",
        "options": [
            {"value": "flux", "label": "FLUX · 连续长描述"},
            {"value": "sdxl", "label": "SDXL · 逗号关键词"},
            {"value": "danbooru", "label": "Danbooru · 描述+标签"},
            {"value": "plain", "label": "Plain · 自然描述"}],
    },
    "task": {
        "type": "select", "label": "Florence 任务", "default": "<MORE_DETAILED_CAPTION>",
        "options": [
            {"value": "<CAPTION>", "label": "简短描述"},
            {"value": "<DETAILED_CAPTION>", "label": "详细描述"},
            {"value": "<MORE_DETAILED_CAPTION>", "label": "更详细描述（默认）"},
            {"value": "<OD>", "label": "目标检测"}],
    },
    "chinese": {
        "type": "bool", "label": "用中文描述", "default": True,
        "help": "Qwen2.5-VL-3B 默认输出中文"},
    "revision": {
        "type": "text", "label": "HF revision", "default": "",
        "help": "留空用最新；Florence-2 固定 00d2f157..."},
    "localFilesOnly": {
        "type": "bool", "label": "仅本机权重（离线）", "default": True},
}

# 解码策略：所有生成式模型共用，前端按 strategy 动态显隐字段
DECODER_SCHEMA: list[dict[str, Any]] = [
    {"key": "strategy", "type": "select", "label": "解码策略", "default": "greedy",
     "options": [{"value": "greedy", "label": "贪心 greedy · 稳定可复现"},
                 {"value": "sample", "label": "采样 sample · 更自然"},
                 {"value": "beam", "label": "束搜索 beam · 更保守"}],
     "help": "WD14 是判别式标签模型，解码参数不适用"},
    {"key": "doSample", "type": "bool", "label": "do_sample（显式）", "default": False,
     "showWhen": {"strategy": ["sample"]}},
    {"key": "temperature", "type": "float", "label": "temperature", "default": 0.6,
     "min": 0.01, "max": 2.0, "step": 0.05, "showWhen": {"strategy": ["sample"]}},
    {"key": "topP", "type": "float", "label": "top_p", "default": 0.9,
     "min": 0.0, "max": 1.0, "step": 0.01, "showWhen": {"strategy": ["sample"]}},
    {"key": "topK", "type": "int", "label": "top_k（0=不启用）", "default": 0,
     "min": 0, "max": 200, "step": 1, "showWhen": {"strategy": ["sample"]}},
    {"key": "typicalP", "type": "float", "label": "typical_p（0=不启用）", "default": 0.0,
     "min": 0.0, "max": 1.0, "step": 0.01, "showWhen": {"strategy": ["sample"]}},
    {"key": "repetitionPenalty", "type": "float", "label": "repetition_penalty",
     "default": 1.0, "min": 1.0, "max": 2.0, "step": 0.05},
    {"key": "numBeams", "type": "int", "label": "num_beams", "default": 3,
     "min": 1, "max": 12, "step": 1, "showWhen": {"strategy": ["beam"]}},
    {"key": "lengthPenalty", "type": "float", "label": "length_penalty", "default": 1.0,
     "min": 0.1, "max": 3.0, "step": 0.1, "showWhen": {"strategy": ["beam"]}},
    {"key": "earlyStopping", "type": "bool", "label": "early_stopping", "default": True,
     "showWhen": {"strategy": ["beam"]}},
    {"key": "noRepeatNgramSize", "type": "int", "label": "no_repeat_ngram_size（0=不启用）",
     "default": 0, "min": 0, "max": 10, "step": 1},
    {"key": "minNewTokens", "type": "int", "label": "min_new_tokens", "default": 0,
     "min": 0, "max": 512, "step": 8},
    {"key": "seed", "type": "int", "label": "随机种子（-1=不固定）", "default": -1,
     "min": -1, "max": 2147483647, "step": 1},
]


def schema_defaults(schema: list[dict[str, Any]]) -> dict[str, Any]:
    return {f["key"]: copy.deepcopy(f.get("default")) for f in schema}


def param_defaults(keys: list[str]) -> dict[str, Any]:
    return {k: copy.deepcopy(P[k].get("default")) for k in keys if k in P}


def truthy(v: Any) -> bool:
    """v1.1 修复：旧版 bool('false') 会得到 True，REST/表单字符串会反向打开开关。"""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def worker_fingerprint(m: dict[str, Any]) -> tuple:
    """worker 启动时固化的配置。

    params / decoder 通过每次 infer_batch 请求传入，不需要重启；
    但 repoId / revision / quant / python / processor 来源只在启动时读取，
    这些变了必须重建 worker，否则界面改了配置却仍在跑旧模型。
    """
    return (
        str(m.get("id", "")), str(m.get("adapter", "")),
        str(m.get("repoId", "")), str(m.get("revision", "")),
        str(m.get("quant", "")), str(m.get("python", "")),
        str(m.get("url", "")), str(m.get("processorRepoId", "")),
        tuple(str(x) for x in (m.get("processorFallbackIds") or [])),
    )


def _model(*, mid, label, adapter, repo, keys, **extra) -> dict[str, Any]:
    m = {
        "id": mid, "label": label, "adapter": adapter, "repoId": repo,
        "enabled": True, "builtin": True, "python": "auto",
        "paramsSchema": [dict(P[k], key=k) for k in keys],
        "params": param_defaults(keys),
        "decoder": schema_defaults(DECODER_SCHEMA),
        "supportsDecoder": adapter not in ("wd14", "rest"),
        "supportsBatch": True,
        "altModelIds": [], "gated": False,
        "note": "",
    }
    m.update(extra)
    return m


BUILTIN: dict[str, dict[str, Any]] = {
    "wd14": _model(
        mid="wd14", label="WD14 · wd-vit-tagger-v3", adapter="wd14",
        repo="SmilingWolf/wd-vit-tagger-v3",
        keys=["tagThreshold", "tagMaxCount", "includeRating", "imageMaxSide",
              "localFilesOnly"],
        device="cpu", providers=["CPUExecutionProvider"],
        note="ONNX 标签模型，输出 Danbooru 风格 tag；无解码阶段"),
    "florence": _model(
        mid="florence", label="Florence-2-large", adapter="florence",
        repo="microsoft/Florence-2-large",
        keys=["task", "maxNewTokens", "imageMaxSide", "revision", "localFilesOnly",
              "promptOverride"],
        revision="00d2f1570b00c6dea5df998f5635db96840436bc",
        transformersPin="auto",
        note="按能力探测加载；官方建议 4.44.2 配合锁定 revision，仅作参考"),
    "qwen": _model(
        mid="qwen", label="Qwen2-VL-2B-Instruct", adapter="qwen2vl",
        repo="Qwen/Qwen2-VL-2B-Instruct",
        keys=["maxNewTokens", "imageMaxSide", "promptOverride", "localFilesOnly"],
        transformersPin="auto",
        note="原工程 inprocess 通道，此处统一走独立 worker"),
    "qwen3b": _model(
        mid="qwen3b", label="Qwen2.5-VL-3B-Instruct-AWQ", adapter="qwen25vl",
        repo="Qwen/Qwen2.5-VL-3B-Instruct-AWQ",
        keys=["chinese", "maxNewTokens", "imageMaxSide", "promptOverride",
              "localFilesOnly"],
        quant="awq", transformersPin="auto",
        note="AWQ 量化，默认中文描述；需 qwen-vl-utils 与 AWQ 内核（autoawq / gptqmodel，以模型卡为准）"),
    "joy": _model(
        mid="joy", label="JoyCaption Beta One (LLaVA)", adapter="joy",
        repo="fancyfeast/llama-joycaption-beta-one-hf-llava",
        keys=["template", "maxNewTokens", "imageMaxSide", "revision",
              "localFilesOnly", "promptOverride"],
        quant="nf4", gated=True,
        # v1.1：altModelIds 仅作备用仓库提示，不再自动把 Beta One 换成 NF4 权重
        altModelIds=["John6666/llama-joycaption-alpha-two-hf-llava-nf4"],
        processorRepoId="fancyfeast/llama-joycaption-beta-one-hf-llava",
        processorFallbackIds=[
            "fancyfeast/llama-joycaption-alpha-two-hf-llava",
            "fancyfeast/llama-joycaption-beta-one-hf-llava"],
        transformersPin="auto",
        note="Llama 3.1 gated；原版 BF16 约 18GB，加载时做运行时 NF4 量化（需 bitsandbytes）"),
    "joy-nf4": _model(
        mid="joy-nf4", label="JoyCaption Alpha Two · NF4", adapter="joy",
        repo="John6666/llama-joycaption-alpha-two-hf-llava-nf4",
        keys=["template", "maxNewTokens", "imageMaxSide", "localFilesOnly",
              "promptOverride"],
        quant="nf4-prebuilt", transformersPin="auto",
        # 彻底方案（可选）：改用原版 BF16 权重 + 运行时 NF4 量化，见手册 2.6
        runtimeRepoId="fancyfeast/llama-joycaption-alpha-two-hf-llava",
        # NF4 量化仓常缺 preprocessor_config.json：processor 从 Alpha Two 原版仓库取
        processorRepoId="fancyfeast/llama-joycaption-alpha-two-hf-llava",
        processorFallbackIds=[
            "fancyfeast/llama-joycaption-alpha-two-hf-llava",
            "fancyfeast/llama-joycaption-beta-one-hf-llava"],
        note="社区预量化 NF4；上游作者亦报告过 mat1/mat2 维度错误，v1.2.2 已自动"
             "修复 SigLIP vision head 的量化 out_proj。processor 从原版仓库回退"),
}

# 每个 adapter 需要的依赖，供「环境自检」与报错提示
# transformersPin 与这里的依赖都不锁 transformers 版本，仅作排错参考：
# 旧工程 v5.3.5 在同一个 4.48.3 env 跑通全部六个模型，靠的是能力探测
# （LlavaForConditionalGeneration / AutoModelForCausalLM 回退）。
ADAPTER_DEPS: dict[str, str] = {
    "wd14": "onnxruntime onnx numpy pillow huggingface_hub",
    "florence": "torch transformers pillow accelerate",
    "qwen2vl": "torch transformers pillow qwen-vl-utils",
    "qwen25vl": "torch transformers pillow qwen-vl-utils accelerate",
    "joy": "torch transformers pillow accelerate bitsandbytes",
    "mock": "（无，演示用）",
    "rest": "（无，调用外部 HTTP 服务）",
}

CUSTOM_TEMPLATE: dict[str, Any] = {
    "id": "", "label": "", "adapter": "qwen2vl", "repoId": "",
    "enabled": True, "builtin": False, "python": "auto",
    "paramsSchema": [], "params": {}, "decoder": schema_defaults(DECODER_SCHEMA),
    "supportsDecoder": True, "supportsBatch": True,
    "altModelIds": [], "gated": False, "note": "", "url": "", "revision": "",
}


class ModelRegistry:
    """内置 + 自定义；自定义存 config/models.json，线程安全。"""

    def __init__(self, custom_file: str | Path | None = None):
        self.custom_file = Path(custom_file) if custom_file else None
        self.lock = threading.RLock()
        self._custom: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.custom_file or not self.custom_file.is_file():
            return
        try:
            data = json.loads(self.custom_file.read_text(encoding="utf-8"))
            for m in (data.get("models") or []):
                if isinstance(m, dict) and m.get("id"):
                    self._custom[str(m["id"])] = self._normalize(m)
        except Exception:
            self._custom = {}

    def _save(self) -> None:
        if not self.custom_file:
            return
        self.custom_file.parent.mkdir(parents=True, exist_ok=True)
        self.custom_file.write_text(
            json.dumps({"version": 1, "models": list(self._custom.values())},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _normalize(m: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(CUSTOM_TEMPLATE)
        out.update(copy.deepcopy(m))
        out["builtin"] = False
        out["id"] = str(out["id"]).strip()
        out["label"] = str(out["label"]).strip() or out["id"]
        out["supportsDecoder"] = out["adapter"] not in ("wd14", "rest")
        if not isinstance(out.get("paramsSchema"), list):
            out["paramsSchema"] = []
        if not isinstance(out.get("decoder"), dict):
            out["decoder"] = schema_defaults(DECODER_SCHEMA)
        return out

    def list(self, include_disabled: bool = True) -> list[dict[str, Any]]:
        with self.lock:
            allm = {**copy.deepcopy(BUILTIN), **copy.deepcopy(self._custom)}
        rows = [m for m in allm.values() if include_disabled or m.get("enabled")]
        return sorted(rows, key=lambda m: (not m.get("builtin", True), m["id"]))

    def get(self, mid: str) -> dict[str, Any] | None:
        with self.lock:
            if mid in self._custom:
                return copy.deepcopy(self._custom[mid])
        return copy.deepcopy(BUILTIN.get(mid))

    def add(self, m: dict[str, Any]) -> dict[str, Any]:
        clean = self._normalize(m)
        if not clean["id"]:
            raise ValueError("模型 id 不能为空")
        if clean["id"] in BUILTIN:
            raise ValueError(f"'{clean['id']}' 是内置模型 id，请换一个")
        if clean["adapter"] not in ADAPTER_DEPS:
            raise ValueError(f"未知 adapter：{clean['adapter']}")
        with self.lock:
            self._custom[clean["id"]] = clean
            self._save()
        return clean

    def update(self, mid: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            base = self.get(mid)
            if not base:
                raise KeyError(mid)
            merged = {**base, **patch, "id": mid, "builtin": base.get("builtin", False)}
            clean = self._normalize(merged)
            if mid in BUILTIN:
                # 内置模型只允许改运行时字段，不落盘覆盖定义
                return clean
            self._custom[mid] = clean
            self._save()
        return clean

    def remove(self, mid: str) -> bool:
        with self.lock:
            if mid not in self._custom:
                return False
            del self._custom[mid]
            self._save()
            return True

    def adapters(self) -> list[dict[str, Any]]:
        return [{"id": k, "deps": v} for k, v in ADAPTER_DEPS.items()]


def merge_runtime(model: dict[str, Any], params: dict[str, Any] | None,
                  decoder: dict[str, Any] | None) -> dict[str, Any]:
    """把用户提交的参数与模型默认值合并，并做类型/范围裁剪（防止越界传进 generate）。"""
    out = copy.deepcopy(model)
    merged_p = dict(model.get("params") or {})
    for k, v in (params or {}).items():
        merged_p[k] = v
    for f in model.get("paramsSchema") or []:
        k = f.get("key")
        if k not in merged_p:
            continue
        try:
            if f.get("type") == "int":
                merged_p[k] = int(merged_p[k])
            elif f.get("type") == "float":
                merged_p[k] = float(merged_p[k])
            elif f.get("type") == "bool":
                merged_p[k] = truthy(merged_p[k])
            if "min" in f and isinstance(merged_p[k], (int, float)):
                merged_p[k] = max(f["min"], merged_p[k])
            if "max" in f and isinstance(merged_p[k], (int, float)):
                merged_p[k] = min(f["max"], merged_p[k])
        except (TypeError, ValueError):
            merged_p[k] = f.get("default")
    out["params"] = merged_p

    merged_d = dict(model.get("decoder") or {})
    for k, v in (decoder or {}).items():
        merged_d[k] = v
    for f in DECODER_SCHEMA:
        k = f["key"]
        if k not in merged_d:
            continue
        try:
            if f["type"] == "int":
                merged_d[k] = int(merged_d[k])
            elif f["type"] == "float":
                merged_d[k] = float(merged_d[k])
            elif f["type"] == "bool":
                merged_d[k] = truthy(merged_d[k])
            if "min" in f and isinstance(merged_d[k], (int, float)):
                merged_d[k] = max(f["min"], merged_d[k])
            if "max" in f and isinstance(merged_d[k], (int, float)):
                merged_d[k] = min(f["max"], merged_d[k])
        except (TypeError, ValueError):
            merged_d[k] = f.get("default")
    if not out.get("supportsDecoder"):
        merged_d = {}
    out["decoder"] = merged_d
    return out


def decode_kwargs(decoder: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """把界面解码配置翻译成 transformers.generate(**kwargs)。"""
    if not decoder:
        return {}
    strategy = decoder.get("strategy", "greedy")
    kw: dict[str, Any] = {
        "max_new_tokens": int(params.get("maxNewTokens", 384)),
        "repetition_penalty": float(decoder.get("repetitionPenalty", 1.0)),
        "do_sample": strategy == "sample",
    }
    ngram = int(decoder.get("noRepeatNgramSize", 0) or 0)
    if ngram > 0:
        kw["no_repeat_ngram_size"] = ngram
    mn = int(decoder.get("minNewTokens", 0) or 0)
    if mn > 0:
        kw["min_new_tokens"] = mn
    if strategy == "sample":
        kw["temperature"] = float(decoder.get("temperature", 0.6))
        kw["top_p"] = float(decoder.get("topP", 0.9))
        tk = int(decoder.get("topK", 0) or 0)
        if tk > 0:
            kw["top_k"] = tk
        tp = float(decoder.get("typicalP", 0.0) or 0.0)
        if tp > 0:
            kw["typical_p"] = tp
    elif strategy == "beam":
        kw["num_beams"] = max(1, int(decoder.get("numBeams", 3)))
        kw["length_penalty"] = float(decoder.get("lengthPenalty", 1.0))
        kw["early_stopping"] = truthy(decoder.get("earlyStopping", True))
    return kw

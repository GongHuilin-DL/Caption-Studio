r"""设置持久化与密钥脱敏。

所有设置写入 config/settings.json（gitignore），启动时自动载入：
    主题预设 / 主色 / 字号 / 翻译服务 / AI 服务 / 队列与引擎参数
GET 时密钥回显为掩码；POST 原样回传掩码则保留磁盘真值。
"""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

from . import hf as hflib
from . import proxy as proxylib
from .services import AI_PRESETS, TRANSLATE_PRESETS

MASK = "********"
SECRET_KEYS = ("apiKey", "secret", "appid", "token", "password")

THEME_PRESETS: dict[str, dict[str, Any]] = {
    "classic": {"label": "经典蓝（浅色）", "mode": "light", "accent": "#3b6cf6",
                "accent2": "#7a5cf0", "font": 17, "bg": "#f4f6fa", "panel": "#ffffff"},
    "midnight": {"label": "午夜蓝（深色）", "mode": "dark", "accent": "#5b8cff",
                 "accent2": "#a37bff", "font": 17, "bg": "#0f1420", "panel": "#182031"},
    "graphite": {"label": "石墨灰（深色）", "mode": "dark", "accent": "#9aa7bd",
                 "accent2": "#cfd8e8", "font": 17, "bg": "#14161b", "panel": "#1d2027"},
    "forest": {"label": "森林绿", "mode": "light", "accent": "#17855b",
               "accent2": "#4bbf88", "font": 17, "bg": "#f3f7f4", "panel": "#ffffff"},
    "sakura": {"label": "樱粉", "mode": "light", "accent": "#d1558a",
               "accent2": "#f097b8", "font": 17, "bg": "#fdf5f8", "panel": "#ffffff"},
    "amber": {"label": "琥珀", "mode": "dark", "accent": "#d99a3c",
              "accent2": "#f0c374", "font": 17, "bg": "#191510", "panel": "#241e16"},
    "celadon": {"label": "青瓷", "mode": "light", "accent": "#2f8a86",
                "accent2": "#76c5bd", "font": 17, "bg": "#f1f8f7", "panel": "#ffffff"},
    "violet": {"label": "紫罗兰（深色）", "mode": "dark", "accent": "#8b6cf0",
               "accent2": "#c4a6ff", "font": 17, "bg": "#151221", "panel": "#201a32"},
}


def defaults() -> dict[str, Any]:
    return {
        "version": 1,
        "theme": {"preset": "classic", "mode": "light",
                  "accent": "#3b6cf6", "accent2": "#7a5cf0",
                  "font": 17, "followSystem": False},
        "translate": {
            "active": "mymemory", "source": "auto", "target": "zh",
            "providers": copy.deepcopy(TRANSLATE_PRESETS)},
        "ai": {
            "active": "ollama",
            "providers": {k: {**copy.deepcopy(v), "apiKey": "", "appid": "",
                              "secret": "", "timeoutSec": 90, "temperature": 0.3}
                          for k, v in AI_PRESETS.items()}},
        "llm": {"defaultStyle": "flux", "autoAppend": True},
        "engine": {"defaultBatchSize": 4, "loadTimeoutSec": 300,
                   "inferTimeoutSec": 900, "exclusiveWorker": True,
                   "autoStart": True, "saveImages": True},
        # v1.2：HTTP / HTTPS 代理（Clash 等本地代理默认 127.0.0.1:7890）。
        # enabled=false 时完全不改变原有网络行为。
        "proxy": {
            "enabled": False,
            "httpHost": proxylib.DEFAULT_HOST, "httpPort": proxylib.DEFAULT_PORT,
            "httpsHost": proxylib.DEFAULT_HOST, "httpsPort": proxylib.DEFAULT_PORT,
            "noProxy": proxylib.DEFAULT_NO_PROXY,
            "applyToWorker": True,
        },
        # v1.2.1：HF 下载源显式配置（国内镜像 / 离线 / Xet / Token / 缓存）。
        # enabled=false 时不注入任何变量，系统怎么设的仍怎么生效。
        "hf": {
            "enabled": False,
            "endpoint": hflib.DEFAULT_ENDPOINT,
            "offline": False,
            "disableXet": True,
            "allowOnline": False,
            "token": "",
            "hubCache": "",
        },
    }


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def mask(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: (MASK if k in SECRET_KEYS and str(v or "") else mask(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask(x) for x in obj]
    return obj


def unmask(new: Any, old: Any) -> Any:
    if isinstance(new, list):
        old_list = old if isinstance(old, list) else []
        return [unmask(v, old_list[i] if i < len(old_list) else None)
                for i, v in enumerate(new)]
    if not isinstance(new, dict):
        return new
    out = {}
    for k, v in new.items():
        if k in SECRET_KEYS and v == MASK:
            out[k] = old.get(k, "") if isinstance(old, dict) else ""
        elif isinstance(v, dict) and isinstance(old, dict):
            out[k] = unmask(v, old.get(k, {}))
        else:
            out[k] = v
    return out


class Settings:
    def __init__(self, config_dir: str | Path):
        self.dir = Path(config_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "settings.json"
        self.example = self.dir / "settings.example.json"
        self.lock = threading.RLock()
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        for f in (self.file, self.example):
            if f.is_file():
                try:
                    return merge(defaults(), json.loads(f.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return defaults()

    def save(self, patch: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            if patch:
                self.data = merge(self.data, unmask(patch, self.data))
                self._validate()
            self.file.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8")
            return copy.deepcopy(self.data)

    def _validate(self) -> None:
        t = self.data.get("theme") or {}
        if t.get("preset") not in THEME_PRESETS and t.get("preset") != "custom":
            t["preset"] = "custom"
        def clamp(v, default, lo, hi):
            try:
                return max(lo, min(hi, int(v)))
            except (TypeError, ValueError):
                return default

        t["font"] = clamp(t.get("font"), 17, 13, 24)
        acc = str(t.get("accent") or "#3b6cf6")
        if not acc.startswith("#") or len(acc) != 7:
            t["accent"] = "#3b6cf6"
        e = self.data.setdefault("engine", {})
        e["defaultBatchSize"] = clamp(e.get("defaultBatchSize"), 4, 1, 64)
        # v1.1：超时值来自表单字符串，非法输入旧版会让引擎拿到字符串后
        # float() 崩在推理线程里；这里统一归一化。
        for k, default in (("loadTimeoutSec", 300), ("inferTimeoutSec", 900)):
            e[k] = clamp(e.get(k), default, 10, 86400)
        # v1.2：代理表单值统一清洗（端口范围、host 前缀、URL 拼接），
        # 避免非法端口在 build_opener / 子进程环境变量里变成隐蔽错误。
        self.data["proxy"] = proxylib.normalize(self.data.get("proxy"))
        self.data["hf"] = hflib.normalize(self.data.get("hf"))

    def public(self) -> dict[str, Any]:
        with self.lock:
            return mask(copy.deepcopy(self.data))

    def translate_cfg(self, override: str | None = None) -> dict[str, Any]:
        sec = self.data["translate"]
        key = override or sec.get("active") or "mymemory"
        cfg = copy.deepcopy(sec["providers"].get(key) or {})
        cfg.setdefault("type", key)
        return cfg

    def ai_cfg(self, override: str | None = None) -> dict[str, Any]:
        sec = self.data["ai"]
        key = override or sec.get("active") or "ollama"
        cfg = copy.deepcopy(sec["providers"].get(key) or {})
        cfg.setdefault("type", "openai")
        return cfg

    def proxy_cfg(self) -> dict[str, Any]:
        """返回规范化后的代理配置（每次现算，设置改动立即生效）。"""
        with self.lock:
            return proxylib.normalize(self.data.get("proxy"))

    def hf_cfg(self) -> dict[str, Any]:
        """返回规范化后的 HF 下载源配置（含磁盘上的真实 token）。"""
        with self.lock:
            return hflib.normalize(self.data.get("hf"))

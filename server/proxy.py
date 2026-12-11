r"""统一代理配置（零第三方依赖，仅标准库）。

供三处共用：
  1. `services._http()` —— 翻译 / AI / 后处理的对外请求；
  2. `engine.Worker.start()` —— 把代理写成标准环境变量注入模型 worker
     （huggingface_hub / requests / worker 内的 REST 适配器会自动读取）；
  3. `/api/proxy/test` —— 连通性自检。

设计要点：
  * HTTP / HTTPS 分别填 IP 与端口（Clash 默认 127.0.0.1:7890）；
  * `noProxy` 默认绕过 127.0.0.1 / localhost / ::1，避免开了代理后
    Ollama、LM Studio、Cherry Studio 网关等本机服务反而连不上；
  * enabled=false 时**完全不改变**原有行为（urlopen 仍读系统环境变量），
    保证向后兼容；enabled=true 时用显式 ProxyHandler 覆盖环境变量。
"""
from __future__ import annotations

import ipaddress
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_NO_PROXY = "127.0.0.1,localhost,::1"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7890


def _clean_host(v: Any, fallback: str = "") -> str:
    """去掉协议前缀 / 路径 / 粘进来的端口，只留 host（兼容直接粘 URL）。"""
    s = str(v or "").strip()
    s = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", s)
    s = s.split("/")[0].split("?")[0].strip()
    # "127.0.0.1:7890" / "[::1]:7890" → 剥掉端口，端口仍以独立字段为准
    m = re.match(r"^(\[[^\]]+\]|[^:]+):\d+$", s)
    if m:
        s = m.group(1)[1:-1] if m.group(1).startswith("[") else m.group(1)
    return s or fallback


def _clean_port(v: Any, fallback: int = DEFAULT_PORT) -> int:
    try:
        p = int(str(v).strip())
    except (TypeError, ValueError):
        return fallback
    return p if 1 <= p <= 65535 else fallback


def _authority(host: str, port: int) -> str:
    """拼成 http://host:port；IPv6 自动加方括号。"""
    h = _clean_host(host)
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"http://{h}:{port}" if h else ""


def normalize(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """把任意表单输入规范化成稳定的 ProxySpec；不抛异常。"""
    c = dict(cfg or {})
    http_host = _clean_host(c.get("httpHost"), DEFAULT_HOST)
    https_host = _clean_host(c.get("httpsHost"), "") or http_host
    http_port = _clean_port(c.get("httpPort"), DEFAULT_PORT)
    https_port = _clean_port(c.get("httpsPort"), http_port)
    no_proxy = str(c.get("noProxy") or DEFAULT_NO_PROXY).strip()
    http_url = _authority(http_host, http_port) if http_host else ""
    https_url = _authority(https_host, https_port) if https_host else ""
    enabled = bool(c.get("enabled")) and bool(http_url or https_url)
    return {
        "enabled": enabled,
        "httpHost": http_host, "httpPort": http_port, "httpUrl": http_url,
        "httpsHost": https_host, "httpsPort": https_port, "httpsUrl": https_url,
        "noProxy": no_proxy,
        "applyToWorker": bool(c.get("applyToWorker", True)),
    }


def bypass(url: str, no_proxy: str) -> bool:
    """判断目标 host 是否应绕过代理。支持精确、后缀、* 与 CIDR。"""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    for raw in str(no_proxy or "").split(","):
        item = raw.strip().lower().lstrip(".")
        if not item:
            continue
        if item == "*":
            return True
        if host == item or host.endswith("." + item):
            return True
        try:
            if ipaddress.ip_address(host) in ipaddress.ip_network(item, strict=False):
                return True
        except (ValueError, TypeError):
            continue
    return False


def proxy_for_url(url: str, spec: dict[str, Any] | None) -> dict[str, str]:
    """返回可直接喂给 urllib.request.ProxyHandler 的映射。"""
    s = normalize(spec) if spec else normalize({})
    if not s["enabled"] or bypass(url, s["noProxy"]):
        return {}
    scheme = (urllib.parse.urlsplit(url).scheme or "http").lower()
    target = s["httpsUrl"] if scheme == "https" else s["httpUrl"]
    if not target:
        target = s["httpUrl"] or s["httpsUrl"]
    return {scheme: target} if target else {}


def build_opener(url: str, spec: dict[str, Any] | None):
    """显式 ProxyHandler（覆盖系统环境变量），带 noProxy 判定。"""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(proxy_for_url(url, spec)))


def env_overrides(spec: dict[str, Any] | None) -> dict[str, str]:
    """给子进程 / huggingface_hub / requests 用的标准环境变量。

    enabled=false 或 applyToWorker=false 时返回空字典 —— 不清除系统已有
    变量，保持用户原来的环境。
    """
    s = normalize(spec) if spec else normalize({})
    if not s["enabled"] or not s["applyToWorker"]:
        return {}
    out: dict[str, str] = {}
    for key, val in (("HTTP_PROXY", s["httpUrl"]), ("http_proxy", s["httpUrl"]),
                     ("HTTPS_PROXY", s["httpsUrl"]), ("https_proxy", s["httpsUrl"]),
                     ("NO_PROXY", s["noProxy"]), ("no_proxy", s["noProxy"])):
        if val:
            out[key] = val
    return out


def describe(spec: dict[str, Any] | None) -> str:
    s = normalize(spec) if spec else normalize({})
    if not s["enabled"]:
        return "未启用（沿用系统环境变量）"
    parts = []
    if s["httpUrl"]:
        parts.append("HTTP " + s["httpUrl"])
    if s["httpsUrl"] and s["httpsUrl"] != s["httpUrl"]:
        parts.append("HTTPS " + s["httpsUrl"])
    return " · ".join(parts) + f" · 绕过 {s['noProxy']}" + (
        "" if s["applyToWorker"] else " · 不注入模型 worker")


def tcp_check(host: str, port: int, timeout: float = 3.0) -> dict[str, Any]:
    """只测 TCP 能否连上代理端口，不发任何业务请求。"""
    h = _clean_host(host)
    t0 = time.perf_counter()
    try:
        with socket.create_connection((h, int(port)), timeout=timeout):
            pass
        return {"ok": True, "host": h, "port": int(port),
                "elapsedMs": round((time.perf_counter() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "host": h, "port": int(port),
                "error": f"{type(e).__name__}: {e}",
                "elapsedMs": round((time.perf_counter() - t0) * 1000)}


def http_probe(url: str, spec: dict[str, Any] | None,
               timeout: float = 8.0) -> dict[str, Any]:
    """用当前代理配置真正发一个 GET，验证代理链路（不依赖业务语义）。"""
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, method="GET",
                                     headers={"User-Agent": "CaptionStudio/1.2"})
        with build_opener(url, spec).open(req, timeout=timeout) as r:
            body = r.read(256)
            return {"ok": True, "status": r.status,
                    "sample": body.decode("utf-8", "replace")[:80],
                    "elapsedMs": round((time.perf_counter() - t0) * 1000)}
    except urllib.error.HTTPError as e:
        # 代理通了但目标站返回 4xx/5xx：链路本身是通的
        return {"ok": True, "status": e.code,
                "sample": "目标站返回 HTTP " + str(e.code),
                "elapsedMs": round((time.perf_counter() - t0) * 1000)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "elapsedMs": round((time.perf_counter() - t0) * 1000)}

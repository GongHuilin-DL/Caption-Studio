r"""Hugging Face 下载源显式配置（零第三方依赖）。

v1.2.1：v1.2 的代理已经能注入模型 worker，但 HF 相关变量仍只能靠「系统
环境变量继承」：双击 start.bat / Windows 服务 / 改了设置没重启时很容易丢，
于是出现「明明设了 HF_ENDPOINT，worker 还是报连不上 hf-mirror.com」。
这里把下载源做成设置项，和代理一起显式注入 worker。

同时解决一个更隐蔽的问题：worker 默认 `local_files_only=True`（纯离线），
任何「缓存缺失」都会被 transformers 写成「We couldn't connect to
'https://hf-mirror.com' ... couldn't find it in the cached files」——看起来
像网络故障，其实是离线模式没缓存。`allowOnline` 让 worker 自己补下缺失文件。
"""
from __future__ import annotations

import re
from typing import Any

DEFAULT_ENDPOINT = "https://hf-mirror.com"
MASK = "********"

# 常用补下仓库（JoyCaption 两代 processor / tokenizer 来源）
JOY_REPOS = (
    "fancyfeast/llama-joycaption-alpha-two-hf-llava",
    "fancyfeast/llama-joycaption-beta-one-hf-llava",
)


def _clean_endpoint(v: Any) -> str:
    s = str(v or "").strip().rstrip("/")
    if not s:
        return DEFAULT_ENDPOINT
    if not re.match(r"^https?://", s, re.I):
        s = "https://" + s
    return s


def _clean_path(v: Any) -> str:
    return str(v or "").strip().strip('"').strip("'")


def normalize(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """把表单输入规范化成稳定的 HF 配置；不抛异常。"""
    c = dict(cfg or {})
    token = str(c.get("token") or "").strip()
    endpoint = _clean_endpoint(c.get("endpoint"))
    enabled = bool(c.get("enabled"))
    return {
        "enabled": enabled,
        "endpoint": endpoint,
        "offline": bool(c.get("offline")),
        "disableXet": bool(c.get("disableXet", True)),
        # 让 worker 不再强制 local_files_only=True，可自行补下缺失 processor
        "allowOnline": bool(c.get("allowOnline")),
        "token": token,
        "hubCache": _clean_path(c.get("hubCache")),
    }


def env_overrides(spec: dict[str, Any] | None) -> dict[str, str]:
    """注入模型 worker 的标准环境变量。enabled=false 时返回空字典，
    不清除系统已有变量 —— 保持向后兼容。"""
    s = normalize(spec) if spec else normalize({})
    if not s["enabled"]:
        return {}
    out: dict[str, str] = {"HF_ENDPOINT": s["endpoint"]}
    if s["disableXet"]:
        out["HF_HUB_DISABLE_XET"] = "1"
    if s["offline"]:
        out["HF_HUB_OFFLINE"] = "1"
    if s["hubCache"]:
        out["HF_HUB_CACHE"] = s["hubCache"]
    if s["token"] and s["token"] != MASK:
        out["HF_TOKEN"] = s["token"]
    # 程序内部开关：worker 的 fp_kwargs() 读到后允许在线加载
    if s["allowOnline"] and not s["offline"]:
        out["CAPTION_HF_ONLINE"] = "1"
    return out


def public_env(spec: dict[str, Any] | None) -> dict[str, str]:
    """给界面看的变量预览：token 永远不回传明文。"""
    env = env_overrides(spec)
    if "HF_TOKEN" in env:
        env["HF_TOKEN"] = MASK
    return env


def describe(spec: dict[str, Any] | None) -> str:
    s = normalize(spec) if spec else normalize({})
    if not s["enabled"]:
        return "未启用（沿用系统环境变量，worker 默认纯离线加载）"
    bits = [s["endpoint"]]
    if s["disableXet"]:
        bits.append("禁用 Xet")
    if s["offline"]:
        bits.append("强制离线")
    elif s["allowOnline"]:
        bits.append("允许在线补下")
    else:
        bits.append("worker 纯离线")
    if s["hubCache"]:
        bits.append("缓存 " + s["hubCache"])
    if s["token"]:
        bits.append("已配 Token")
    return " · ".join(bits)


def download_commands(repos: tuple[str, ...] = JOY_REPOS,
                      spec: dict[str, Any] | None = None) -> str:
    """生成可直接粘进 PowerShell 的补下命令。

    关键：**不要加 --local-dir**。worker 用 repo id 找的是 HF_HUB_CACHE 里的
    `models--org--repo/snapshots/<hash>`；--local-dir 平铺目录不在查找路径里。
    """
    s = normalize(spec) if spec else normalize({})
    lines = [
        "# Windows PowerShell（Linux / macOS 把 $env:X = \"Y\" 换成 export X=Y）",
        f'$env:HF_ENDPOINT = "{s["endpoint"]}"',
    ]
    if s["disableXet"]:
        lines.append('$env:HF_HUB_DISABLE_XET = "1"')
    if s["hubCache"]:
        lines.append(f'$env:HF_HUB_CACHE = "{s["hubCache"]}"')
    lines += [
        "python -m pip install -U huggingface_hub   # 首次使用需要 hf 命令",
        "",
        "# 下到 HF 缓存即可，不要加 --local-dir（worker 按 repo id 去缓存里找）",
    ]
    for r in repos:
        lines.append(f"hf download {r}")
    lines += [
        "",
        "# gated 仓库：hf download --token hf_*** <repo>（镜像站不支持网页登录）",
        "# 缓存齐了之后可强制离线，避免每次启动都去联网探测：",
        '# $env:HF_HUB_OFFLINE = "1"',
    ]
    return "\n".join(lines)

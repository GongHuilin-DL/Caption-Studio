r"""三种后处理服务（零第三方依赖，仅 urllib）：

1. 多家免费翻译 API（7 家 + 自定义 REST）
2. 云端 / 本地 LLM（OpenAI 兼容 / Anthropic / DashScope 原生 / 通用 REST）
   —— 润色、扩展、丰富，以及「改写为特定文生图模型的提示语格式与风格」
3. 风格预设：SD1.5 / SDXL / SD3 / Pony / Illustrious / FLUX /
   Qwen-Image / Hunyuan / Kolors / Seedream / Midjourney / Ideogram / Danbooru
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import socket
import urllib.error
import urllib.parse
import urllib.request

from . import proxy as proxylib
from typing import Any

# v1.2：全局代理配置，由 App 在启动与「保存设置」后调用 set_proxy_spec()
# 刷新。所有对外请求共享同一份不可变 dict（替换引用，线程安全）。
_PROXY_SPEC: dict[str, Any] = {}


def set_proxy_spec(spec: dict[str, Any] | None) -> dict[str, Any]:
    global _PROXY_SPEC
    _PROXY_SPEC = proxylib.normalize(spec)
    return dict(_PROXY_SPEC)


def get_proxy_spec() -> dict[str, Any]:
    return dict(_PROXY_SPEC)

# ── 翻译 ────────────────────────────────────────────────────────────
TRANSLATE_PRESETS: dict[str, dict[str, Any]] = {
    "mymemory": {"type": "mymemory", "label": "MyMemory", "needKey": False,
                 "url": "https://api.mymemory.translated.net/get",
                 "note": "免注册，匿名每日约 5000 字符"},
    "libretranslate": {"type": "libretranslate", "label": "LibreTranslate",
                       "needKey": False,
                       "url": "https://libretranslate.com/translate",
                       "note": "免注册 / 可自托管；公共实例可能限流"},
    "google_free": {"type": "google_free", "label": "Google 免费端点",
                    "needKey": False,
                    "url": "https://translate.googleapis.com/translate_a/single",
                    "note": "非官方公开端点，稳定性不保证"},
    "deepl_free": {"type": "deepl_free", "label": "DeepL Free", "needKey": True,
                   "url": "https://api-free.deepl.com/v2/translate",
                   "note": "每月 50 万字符免费"},
    "baidu": {"type": "baidu", "label": "百度翻译", "needKey": True,
              "url": "https://fanyi-api.baidu.com/api/trans/vip/translate",
              "note": "标准版免费；需 appid + secret"},
    "youdao": {"type": "youdao", "label": "有道翻译", "needKey": True,
               "url": "https://openapi.youdao.com/api",
               "note": "需应用 ID + 应用密钥"},
    "custom": {"type": "rest", "label": "自定义 REST", "needKey": False,
               "url": "", "method": "POST",
               "bodyTemplate": {"q": "{{text}}", "from": "{{from}}", "to": "{{to}}"},
               "responsePath": "translatedText",
               "note": "占位符 {{text}} / {{from}} / {{to}}"},
}

LANG = {"auto": "auto", "zh": "zh-CN", "zh-cn": "zh-CN", "中文": "zh-CN",
        "en": "en", "english": "en", "英文": "en", "ja": "ja", "ko": "ko",
        "fr": "fr", "de": "de", "es": "es", "ru": "ru"}


class ServiceError(RuntimeError):
    pass


def explain_http_error(code: int, body: str, url: str = "") -> str:
    """v1.2.1：把厂商返回的 HTTP 错误翻译成能照着做的中文。

    典型场景：阿里云百炼 / 通义千问返回 402 Insufficient Balance，旧版只把
    原始 JSON 丢进 toast，用户看不出是「欠费」还是「Key 填错」还是「程序坏了」。
    """
    low = (body or "").lower()
    raw = (body or "").strip()[:350]
    dashscope = "dashscope" in (url or "").lower() or "aliyun" in (url or "").lower()

    if code == 402 or "insufficient balance" in low or \
            "insufficient_balance" in low or "欠费" in body or \
            "arrears" in low:
        head = ("HTTP 402 · 账户余额不足 / 免费额度已用尽"
                "（不是 API Key 填错，也不是影境的配置问题）")
        if dashscope:
            return (head + "\n"
                    "· 阿里云百炼与通义千问原生协议共用同一个阿里云账号、同一把\n"
                    "  API Key 和同一份额度，所以两个服务一起报 402 是预期现象。\n"
                    "· 到「阿里云百炼控制台 → 费用 / 账单 → 余额」确认是否欠费，"
                    "以及新用户免费 Token 额度是否已到期或用完；"
                    "免费额度过期后会转为按量计费，余额为 0 就会返回 402。\n"
                    "· 确认 Key 所属地域：北京地域用 "
                    "dashscope.aliyuncs.com/compatible-mode/v1，"
                    "新加坡地域是另一套 endpoint 与额度，不通用。\n"
                    "· 充值或换成有额度的 Key 后，直接再点「测试连接」即可，"
                    "不用重启服务。\n"
                    "· 注意：「测试连接」会真实发一条极短请求并产生微量计费；"
                    "额度是此前用完的，不是这一次测试耗尽的。\n"
                    f"原始返回：{raw}")
        return (head + "\n请到该服务商控制台检查余额 / 套餐 / 免费额度有效期，"
                f"充值后重试。\n原始返回：{raw}")
    if code == 401 or "invalid api key" in low or "authentication" in low:
        return (f"HTTP 401 · API Key 无效或已失效。请重新复制完整 Key（不要带空格），"
                f"并确认它属于当前填的 endpoint 地域。\n原始返回：{raw}")
    if code == 403:
        return (f"HTTP 403 · 无权限。通常是模型未开通 / 账号未实名 / Key 所属地域"
                f"与 endpoint 不一致。\n原始返回：{raw}")
    if code == 429 or "rate limit" in low or "quota" in low:
        return (f"HTTP 429 · 触发限流或配额上限。稍后重试，或在控制台提升 QPS / "
                f"TPS 配额。\n原始返回：{raw}")
    if code == 404:
        return (f"HTTP 404 · 端点或模型名不对。检查 Base URL / URL 是否带 /v1，"
                f"以及模型 ID 是否在该服务的模型列表里。\n原始返回：{raw}")
    if code == 400:
        return (f"HTTP 400 · 请求参数不被接受。重点检查模型名、temperature、"
                f"max_tokens 与协议类型是否匹配。\n原始返回：{raw}")
    return f"HTTP {code}：{raw}"


def norm_lang(s: str) -> str:
    return LANG.get(str(s or "").strip().lower(), str(s or "auto"))


def _short(lang: str) -> str:
    return lang.split("-")[0] if lang != "auto" else "auto"


def _http(url: str, *, method="GET", data: bytes | None = None,
          headers: dict[str, str] | None = None, timeout=25,
          proxy_spec: dict[str, Any] | None = None) -> tuple[bytes, float]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    spec = get_proxy_spec() if proxy_spec is None else proxylib.normalize(proxy_spec)
    t0 = time.perf_counter()
    try:
        # enabled=false 时走默认 opener（仍读系统环境变量），行为与旧版一致；
        # enabled=true 时用显式 ProxyHandler 覆盖，并按 noProxy 绕过本机服务。
        opener = (proxylib.build_opener(url, spec) if spec.get("enabled")
                  else None)
        ctx = opener.open(req, timeout=timeout) if opener else \
            urllib.request.urlopen(req, timeout=timeout)
        with ctx as r:
            return r.read(), (time.perf_counter() - t0) * 1000
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise ServiceError(explain_http_error(e.code, body, url)) from e
    except (TimeoutError, socket.timeout) as e:
        raise ServiceError(f"请求超时（{timeout}s）") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise ServiceError(f"请求超时（{timeout}s）") from e
        raise ServiceError(f"连接失败：{e.reason}") from e


def _dig(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        if not part:
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _render(t: Any, ctx: dict[str, str]) -> Any:
    if isinstance(t, str):
        out = t
        for k, v in ctx.items():
            out = out.replace("{{" + k + "}}", v)
        return out
    if isinstance(t, list):
        return [_render(x, ctx) for x in t]
    if isinstance(t, dict):
        return {k: _render(v, ctx) for k, v in t.items()}
    return t


def translate(text: str, source: str, target: str,
              cfg: dict[str, Any]) -> dict[str, Any]:
    text = str(text or "").strip()
    if not text:
        raise ServiceError("待翻译文本为空")
    if not cfg:
        raise ServiceError("未配置翻译服务")
    src, tgt = norm_lang(source), norm_lang(target)
    if src == tgt and src != "auto":
        return {"text": text, "provider": cfg.get("label", ""),
                "source": src, "target": tgt, "elapsedMs": 0,
                "note": "源语言与目标语言相同"}
    kind = str(cfg.get("type") or "").lower()
    url, label = str(cfg.get("url") or ""), str(cfg.get("label") or kind)
    key = str(cfg.get("apiKey") or "").strip()
    timeout = float(cfg.get("timeoutSec", 25))
    # v1.1：百度 / 有道用 appid + secret，没有 apiKey；旧版通用校验会
    # 在凭证齐全时仍报「需要 API Key / appid」，按服务类型分别判定。
    if kind in ("baidu", "youdao"):
        if not str(cfg.get("appid") or "").strip() or \
                not str(cfg.get("secret") or key).strip():
            raise ServiceError(f"{label} 需要 appid 与 secret（密钥）")
    elif cfg.get("needKey") and not key:
        raise ServiceError(f"{label} 需要 API Key / appid")

    if kind == "mymemory":
        q = urllib.parse.urlencode({"q": text,
                                    "langpair": f"{_short(src)}|{_short(tgt)}",
                                    **({"de": cfg["email"]} if cfg.get("email") else {})})
        raw, ms = _http(f"{url or TRANSLATE_PRESETS['mymemory']['url']}?{q}",
                        timeout=timeout)
        d = json.loads(raw)
        out = str((d.get("responseData") or {}).get("translatedText") or "")

    elif kind == "libretranslate":
        payload = {"q": text, "source": _short(src), "target": _short(tgt),
                   "format": "text"}
        if key:
            payload["api_key"] = key
        raw, ms = _http(url, method="POST",
                        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json"}, timeout=timeout)
        out = str(json.loads(raw).get("translatedText") or "")

    elif kind == "google_free":
        q = urllib.parse.urlencode({"client": "gtx", "sl": _short(src),
                                    "tl": _short(tgt), "dt": "t", "q": text})
        raw, ms = _http(f"{url}?{q}", timeout=timeout)
        try:
            chunks = (json.loads(raw) or [None])[0] or []
            out = "".join(s[0] for s in chunks if s and s[0])
        except (IndexError, TypeError, ValueError, json.JSONDecodeError):
            out = ""

    elif kind == "deepl_free":
        payload = {"text": text, "target_lang": _short(tgt).upper()}
        # v1.1：DeepL 不接受 source_lang=AUTO，自动检测应省略该字段
        if src != "auto":
            payload["source_lang"] = _short(src).upper()
        form = urllib.parse.urlencode(payload).encode()
        raw, ms = _http(url, method="POST", data=form,
                        headers={"Authorization": f"DeepL-Auth-Key {key}",
                                 "Content-Type": "application/x-www-form-urlencoded"},
                        timeout=timeout)
        out = str((json.loads(raw).get("translations") or [{}])[0].get("text") or "")

    elif kind == "baidu":
        appid = str(cfg.get("appid") or "").strip()
        secret = str(cfg.get("secret") or key).strip()
        if not appid or not secret:
            raise ServiceError("百度翻译需要 appid 与 secret")
        salt = str(random.randint(10000, 99999999))
        sign = hashlib.md5(f"{appid}{text}{salt}{secret}".encode()).hexdigest()
        form = urllib.parse.urlencode({"q": text, "from": _short(src),
                                       "to": _short(tgt), "appid": appid,
                                       "salt": salt, "sign": sign}).encode()
        raw, ms = _http(url, method="POST", data=form,
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                        timeout=timeout)
        d = json.loads(raw)
        if d.get("error_code"):
            raise ServiceError(f"百度翻译错误 {d['error_code']}：{d.get('error_msg')}")
        out = "\n".join(x.get("dst", "") for x in (d.get("trans_result") or []))

    elif kind == "youdao":
        appid = str(cfg.get("appid") or "").strip()
        secret = str(cfg.get("secret") or key).strip()
        if not appid or not secret:
            raise ServiceError("有道翻译需要 appid 与 secret")
        salt, curtime = str(random.randint(10000, 99999999)), str(int(time.time()))
        inp = text[:20] + str(len(text)) + text[20:40] if len(text) > 20 else text
        sign = hashlib.sha256(f"{appid}{inp}{salt}{curtime}{secret}"
                              .encode()).hexdigest()
        form = urllib.parse.urlencode({"q": text, "from": _short(src),
                                       "to": _short(tgt), "appKey": appid,
                                       "salt": salt, "sign": sign,
                                       "signType": "v3", "curtime": curtime}).encode()
        raw, ms = _http(url, method="POST", data=form,
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                        timeout=timeout)
        d = json.loads(raw)
        if d.get("errorCode") and d["errorCode"] != "0":
            raise ServiceError(f"有道翻译错误 {d['errorCode']}")
        out = "\n".join(x for x in (d.get("translation") or []) if x)

    elif kind == "rest":
        if not url:
            raise ServiceError("自定义 REST 翻译未配置 url")
        ctx = {"text": text, "from": src, "to": tgt,
               "source": src, "target": tgt}
        tmpl = cfg.get("bodyTemplate") or {"q": text, "source": src, "target": tgt}
        body = _render(tmpl, ctx)
        hdr = {"Content-Type": "application/json"}
        if key:
            hdr["Authorization"] = f"Bearer {key}"
        hdr.update({str(k): str(v) for k, v in (cfg.get("headers") or {}).items()})
        if str(cfg.get("method") or "POST").upper() == "GET":
            q = urllib.parse.urlencode({k: v for k, v in body.items()
                                        if isinstance(v, (str, int, float))}) \
                if isinstance(body, dict) else ""
            raw, ms = _http(f"{url}?{q}", headers=hdr, timeout=timeout)
        else:
            raw, ms = _http(url, method="POST",
                            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                            headers=hdr, timeout=timeout)
        out = str(_dig(json.loads(raw), str(cfg.get("responsePath") or
                                            "translatedText")) or "")
    else:
        raise ServiceError(f"未知翻译服务：{kind}")

    if not out.strip():
        raise ServiceError(f"{label} 返回空译文（可能限流或格式不符）")
    return {"text": out.strip(), "provider": label, "source": src,
            "target": tgt, "elapsedMs": round(ms)}


def test_translate(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        r = translate("hello", "en", "zh", cfg)
        return {"ok": True, "provider": r["provider"],
                "elapsedMs": r["elapsedMs"], "sample": r["text"][:80]}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── LLM ─────────────────────────────────────────────────────────────
AI_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {"type": "openai", "label": "OpenAI",
               "baseUrl": "https://api.openai.com/v1",
               "model": "gpt-4o-mini", "needKey": True},
    "groq": {"type": "openai", "label": "Groq（免费额度）",
             "baseUrl": "https://api.groq.com/openai/v1",
             "model": "llama-3.1-8b-instant", "needKey": True},
    "deepseek": {"type": "openai", "label": "DeepSeek",
                 "baseUrl": "https://api.deepseek.com/v1",
                 "model": "deepseek-chat", "needKey": True},
    "moonshot": {"type": "openai", "label": "Moonshot",
                 "baseUrl": "https://api.moonshot.cn/v1",
                 "model": "moonshot-v1-8k", "needKey": True},
    # v1.2：阿里云百炼 / 通义千问 / Cherry Studio 统一网关。
    # 百炼 OpenAI 兼容端点：https://dashscope.aliyuncs.com/compatible-mode/v1
    # 千问原生协议端点：/api/v1/services/aigc/text2text/text-generation
    #   —— 两者共用同一把 DASHSCOPE_API_KEY，只是协议不同，都可在界面改 URL。
    # Cherry Studio：设置 → 统一网关，默认 http://127.0.0.1:23333/v1，
    #   Authorization: Bearer <网关 API 密钥>（与上游厂商的 Key 不是同一个）。
    "aliyun": {"type": "openai", "label": "阿里云百炼（DashScope）",
               "baseUrl": "https://dashscope.aliyuncs.com/compatible-mode/v1",
               "model": "qwen-plus", "needKey": True,
               "note": "北京地域 OpenAI 兼容端点；模型可改 qwen-max / qwen-turbo / qwen3.7-plus 等"},
    "qwen": {"type": "dashscope", "label": "通义千问（DashScope 原生）",
             "url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
                    "text2text/text-generation",
             "model": "qwen-plus", "needKey": True,
             "note": "原生 text-generation 协议（output.text / output.choices）；"
                     "与百炼共用同一把 API Key，URL 可自行改"},
    "cherry": {"type": "openai", "label": "Cherry Studio 统一网关",
               "baseUrl": "http://127.0.0.1:23333/v1",
               "model": "", "needKey": True,
               "note": "Cherry Studio → 设置 → 统一网关 → 启动后复制 URL 与网关 API 密钥；"
                       "模型名填网关模型列表里的 ID（如 provider:model）"},
    "ollama": {"type": "openai", "label": "Ollama（本地）",
               "baseUrl": "http://127.0.0.1:11434/v1",
               "model": "qwen2.5:7b", "needKey": False},
    "llamacpp": {"type": "openai", "label": "llama.cpp server",
                 "baseUrl": "http://127.0.0.1:8080/v1",
                 "model": "local-model", "needKey": False},
    "lmstudio": {"type": "openai", "label": "LM Studio",
                 "baseUrl": "http://127.0.0.1:1234/v1",
                 "model": "local-model", "needKey": False},
    "vllm": {"type": "openai", "label": "vLLM",
             "baseUrl": "http://127.0.0.1:8000/v1",
             "model": "local-model", "needKey": False},
    "anthropic": {"type": "anthropic", "label": "Anthropic",
                  "baseUrl": "https://api.anthropic.com/v1",
                  "model": "claude-3-5-haiku-latest", "needKey": True},
    "custom": {"type": "rest", "label": "自定义 REST",
               "url": "", "needKey": False,
               "bodyTemplate": {"prompt": "{{prompt}}"},
               "responsePath": "text"},
}

ACTIONS: dict[str, dict[str, str]] = {
    "polish": {"label": "润色", "prompt": (
        "你是 AI 绘图提示词编辑。对下面这段提示语做润色：保持全部关键元素，"
        "修正语法、词序与标点，不新增主体或人物，输出纯英文逗号分隔短语，"
        "不要解释、不要编号。\n\n提示语：\n{text}")},
    "expand": {"label": "扩展", "prompt": (
        "你是 AI 绘图提示词编辑。对下面这段提示语做扩展：保留原有元素，"
        "补充合理的光照、构图、镜头、材质、氛围细节，不新增人物，"
        "输出纯英文逗号分隔短语，不要解释。\n\n提示语：\n{text}")},
    "enrich": {"label": "丰富", "prompt": (
        "你是 AI 绘图提示词编辑。让下面这段提示语更饱满：主体细节、环境、"
        "色彩、质感、景深、情绪与画质修饰词，不新增人物，"
        "输出纯英文逗号分隔短语，不要解释。\n\n提示语：\n{text}")},
    "rewrite_zh": {"label": "中文化", "prompt": (
        "把下面这段 AI 绘图提示语改写成通顺自然的中文描述，保留全部关键元素，"
        "只输出中文正文。\n\n提示语：\n{text}")},
}

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "sd15": {"label": "SD 1.5", "family": "SD 系列",
             "hint": "短关键词 + 质量词，权重语法 (word:1.2)，约 60–75 token",
             "format": "英文逗号分隔的短关键词，前置质量词，可用 (tag:1.2) 加权"},
    "sdxl": {"label": "SDXL", "family": "SD 系列",
             "hint": "自然语言短语 + 质量词，避免 Danbooru tag 堆叠",
             "format": "英文逗号分隔的自然描述短语，主体→环境→光照→风格→画质"},
    "sd3": {"label": "SD3 / SD3.5", "family": "SD 系列",
            "hint": "完整自然句，重语义与空间关系，不堆砌质量词",
            "format": "流畅英文句子，明确主体、位置关系、光线与材质"},
    "pony": {"label": "Pony / Illustrious", "family": "SD 系列",
             "hint": "Danbooru 标签 + score_9 系列质量前缀",
             "format": "score_9, score_8_up, score_7_up, 后接 Danbooru 风格下划线标签"},
    "flux": {"label": "FLUX.1 / FLUX.2", "family": "FLUX 系列",
             "hint": "长段连续自然语言描述，对语法与空间关系敏感",
             "format": "一整段正式英文描述，含主体、构图、镜头、光线、材质、色彩与风格"},
    "flux-krea": {"label": "FLUX Krea", "family": "FLUX 系列",
                  "hint": "偏摄影语言，强调相机、胶片、光线质感",
                  "format": "摄影式英文长描述，含相机机型/镜头/光圈/胶片/光线"},
    "qwen-image": {"label": "Qwen-Image（千问）", "family": "千问",
                   "hint": "中英皆可，长文本渲染友好，画面描述结构化",
                   "format": "结构化中文或英文长描述：主体、场景、文字内容、版式、光照、风格"},
    "hunyuan": {"label": "HunyuanImage（混元）", "family": "其它主流",
                "hint": "中文语义强，适合具象叙事与国风元素",
                "format": "通顺中文长描述，明确主体、动作、环境与氛围"},
    "kolors": {"label": "Kolors（可图）", "family": "其它主流",
               "hint": "中文描述 + 风格词，色彩描写收益高",
               "format": "中文描述句，补充色彩、光影、质感与风格词"},
    "seedream": {"label": "Seedream（即梦）", "family": "其它主流",
                 "hint": "中文自然语言，支持复杂构图与文字排版描述",
                 "format": "中文完整描述，含构图层次、文字内容与美学风格"},
    "midjourney": {"label": "Midjourney", "family": "其它主流",
                   "hint": "描述句 + 参数后缀（--ar / --stylize / --v）",
                   "format": "英文描述句后附 --ar 16:9 --stylize 250 等参数"},
    "ideogram": {"label": "Ideogram", "family": "其它主流",
                 "hint": "强调排版与文字内容，用引号包住要渲染的文字",
                 "format": "英文描述，并用双引号明确画面中出现的文字"},
    "danbooru": {"label": "Danbooru Tag", "family": "标签类",
                 "hint": "下划线标签、逗号分隔，无自然语言",
                 "format": "纯 Danbooru 风格标签，按人物→服装→姿势→背景→画质排序"},
}


def style_prompt(text: str, style: str) -> str:
    s = STYLE_PRESETS.get(style)
    if not s:
        raise ServiceError(f"未知风格：{style}")
    return (f"你是资深 AI 绘图提示词工程师。请把下面这段图像反推结果，改写成"
            f"符合【{s['label']}】模型的提示语。\n\n"
            f"【目标格式】{s['format']}\n"
            f"【模型要点】{s['hint']}\n\n"
            f"【改写要求】\n"
            f"1. 保留原图描述里的全部关键视觉元素，不新增人物、不凭空发明主体；\n"
            f"2. 严格按目标格式输出，只输出提示语正文；\n"
            f"3. 不要解释、不要编号、不要 Markdown、不要加引号包裹整段。\n\n"
            f"【原始反推结果】\n{text.strip()}")


def build_ai_request(cfg: dict[str, Any], prompt: str) -> tuple[str, dict, dict]:
    kind = str(cfg.get("type") or "openai").lower()
    key = str(cfg.get("apiKey") or "").strip()
    h = {"Content-Type": "application/json"}
    timeout_keys = ("maxTokens", "max_tokens")
    mt = next((int(cfg[k]) for k in timeout_keys if cfg.get(k)), 1024)
    temp = float(cfg.get("temperature", 0.3))
    if kind == "rest":
        url = str(cfg.get("url") or "")
        if not url:
            raise ServiceError("通用 REST 未配置 url")
        tmpl = cfg.get("bodyTemplate") or {"prompt": "{{prompt}}"}
        payload = _render(tmpl, {"prompt": prompt, "text": prompt})
        hdr = dict(h)
        if key:
            hdr["Authorization"] = f"Bearer {key}"
        hdr.update({str(k): str(v) for k, v in (cfg.get("headers") or {}).items()})
        return url, hdr, payload
    if kind == "dashscope":
        # 通义千问 / 百炼原生 text-generation 协议（非 OpenAI 兼容）。
        # result_format=message 时返回 output.choices[0].message.content；
        # 老版本返回 output.text，两种都在 ai_extract() 里兼容。
        url = str(cfg.get("url") or "").strip()
        if not url:
            raise ServiceError("通义千问（原生协议）未配置 url")
        hdr = {**h, "Authorization": f"Bearer {key}"}
        hdr.update({str(k): str(v) for k, v in (cfg.get("headers") or {}).items()})
        payload = {
            "model": cfg.get("model") or "qwen-plus",
            "input": {"messages": [
                {"role": "system", "content": "You are a precise prompt editor. "
                                              "Output only the final prompt."},
                {"role": "user", "content": prompt}]},
            "parameters": {"temperature": temp, "max_tokens": mt,
                           "result_format": "message"},
        }
        return url, hdr, payload
    if kind == "anthropic":
        base = str(cfg.get("baseUrl") or "").rstrip("/")
        url = base if base.endswith("/messages") else base + "/messages"
        hdr = {**h, "x-api-key": key, "anthropic-version": "2023-06-01"}
        payload = {"model": cfg.get("model") or "claude-3-5-haiku-latest",
                   "max_tokens": mt, "temperature": temp,
                   "messages": [{"role": "user", "content": prompt}]}
        return url, hdr, payload
    base = str(cfg.get("baseUrl") or "").rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    if key:
        h["Authorization"] = f"Bearer {key}"
    payload = {"model": cfg.get("model") or "local-model",
               "messages": [{"role": "system",
                             "content": "You are a precise prompt editor. "
                                        "Output only the final prompt."},
                            {"role": "user", "content": prompt}],
               "temperature": temp, "max_tokens": mt, "stream": False}
    return url, h, payload


def ai_extract(cfg: dict[str, Any], data: dict[str, Any]) -> str:
    path = str(cfg.get("responsePath") or "")
    if path:
        v = _dig(data, path)
        # 自定义 REST 的模板被切回 OpenAI 兼容后可能残留 responsePath；
        # 取不到时继续按标准格式解析，不能因此判「返回中没有文本」。
        if v is not None and str(v).strip():
            return str(v).strip()
    if str(cfg.get("type") or "").lower() == "anthropic":
        return "".join(b.get("text", "") for b in (data.get("content") or [])
                       if isinstance(b, dict)).strip()
    # v1.2：DashScope 原生 text-generation 的两种返回形态
    out = data.get("output")
    if isinstance(out, dict):
        if str(out.get("text") or "").strip():
            return str(out["text"]).strip()
        ch = out.get("choices") or []
        if ch and isinstance(ch[0], dict):
            c = (ch[0].get("message") or {}).get("content")
            if isinstance(c, list):
                return "".join(str(x.get("text", "")) for x in c
                               if isinstance(x, dict)).strip()
            if c is not None and str(c).strip():
                return str(c).strip()
    elif isinstance(out, str) and out.strip():
        return out.strip()
    ch = data.get("choices") or []
    if ch and isinstance(ch[0], dict):
        c = (ch[0].get("message") or {}).get("content")
        if isinstance(c, list):
            return "".join(str(x.get("text", "")) for x in c
                           if isinstance(x, dict)).strip()
        if c is not None:
            return str(c).strip()
        if ch[0].get("text"):
            return str(ch[0]["text"]).strip()
    for k in ("text", "response", "output", "generated_text", "result"):
        if k in data:
            return str(data[k]).strip()
    return ""


def ai_chat(cfg: dict[str, Any], prompt: str) -> dict[str, Any]:
    if not cfg or not str(cfg.get("baseUrl") or cfg.get("url") or "").strip():
        raise ServiceError("未配置 AI 服务地址")
    if cfg.get("needKey") and not str(cfg.get("apiKey") or "").strip():
        raise ServiceError(f"{cfg.get('label','该服务')} 需要 API Key")
    url, headers, payload = build_ai_request(cfg, prompt)
    raw, ms = _http(url, method="POST",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers, timeout=float(cfg.get("timeoutSec", 90)))
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ServiceError(f"返回不是 JSON：{raw[:200]}") from e
    text = ai_extract(cfg, data)
    if not text:
        raise ServiceError("服务返回中未找到文本")
    return {"text": text, "provider": cfg.get("label") or cfg.get("type"),
            "model": cfg.get("model", ""), "elapsedMs": round(ms)}


def ai_action(cfg: dict[str, Any], action: str, text: str,
              style: str = "") -> dict[str, Any]:
    if not str(text or "").strip():
        raise ServiceError("提示语为空")
    if action == "style":
        prompt = style_prompt(text, style or "flux")
        label = f"风格化 · {STYLE_PRESETS.get(style or 'flux', {}).get('label','')}"
    else:
        a = ACTIONS.get(action)
        if not a:
            raise ServiceError(f"未知动作：{action}")
        prompt = a["prompt"].replace("{text}", text.strip())
        label = a["label"]
    r = ai_chat(cfg, prompt)
    r.update({"action": action, "actionLabel": label, "style": style})
    return r


def test_ai(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        r = ai_chat({**cfg, "timeoutSec": 15}, "Reply with exactly: OK")
        return {"ok": True, "provider": r["provider"], "model": r["model"],
                "elapsedMs": r["elapsedMs"], "sample": r["text"][:100]}
    except Exception as e:
        return {"ok": False, "error": str(e)}

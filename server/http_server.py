r"""本地 HTTP 服务（仅绑定 127.0.0.1，零第三方依赖）。

主要路由
--------
GET  /api/state                 全量状态（设置 / 模型 / 队列 / 任务 / 统计）
POST /api/tasks/add             提交任务（单张或多张图片）
POST /api/queues/*              队列增改删 / 暂停恢复 / 排序
POST /api/tasks/*               任务取消 / 重试 / 删除 / 清空
GET  /api/history               历史排序筛选
GET  /api/history/item          单条完整记录（含参数快照）
POST /api/history/*             删除记录 / 删除整个任务历史
POST /api/models/*              新增 / 修改 / 移除自定义模型
POST /api/translate /ai/styles  后处理
POST /api/translate/test /ai/test  服务自检（支持未保存的表单草稿）
POST /api/proxy/test            代理连通性自检
POST /api/settings              保存设置（密钥脱敏回传，代理即时生效）
GET  /api/image                 读取记录里的原图副本
POST /api/files/scan            按本地路径扫描目录里的图片
"""
from __future__ import annotations

import json
import mimetypes
import os
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import hf as hflib
from . import proxy as proxylib
from . import services
from .engine import CaptionEngine, Worker
from .models import ADAPTER_DEPS, DECODER_SCHEMA, ModelRegistry
from .settings import MASK, THEME_PRESETS, Settings, defaults as default_settings
from .store import SORT_FIELDS, Store, now

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


class App:
    def __init__(self, data_dir: str | Path | None = None,
                 config_dir: str | Path | None = None):
        self.config_dir = Path(config_dir) if config_dir else (ROOT / "config")
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(data_dir) if data_dir else (ROOT / "data")
        self.settings = Settings(self.config_dir)
        self.store = Store(self.data_dir)
        self.registry = ModelRegistry(self.config_dir / "models.json")
        self.engine = CaptionEngine(self.store, self.registry,
                                    settings=self.settings.data["engine"],
                                    proxy=self.settings.proxy_cfg(),
                                    hf=self.settings.hf_cfg())
        services.set_proxy_spec(self.settings.proxy_cfg())
        if self.settings.data["engine"].get("autoStart", True):
            self.engine.start()

    def apply_settings(self, patch: dict[str, Any] | None = None
                       ) -> dict[str, Any]:
        """设置落盘后，让代理 / HF 下载源 / 引擎参数立即生效（无需重启服务）。"""
        data = self.settings.save(patch)
        spec = self.settings.proxy_cfg()
        services.set_proxy_spec(spec)
        self.engine.set_proxy(spec)
        self.engine.set_hf(self.settings.hf_cfg())
        self.engine.settings = data.get("engine") or {}
        return data

    def shutdown(self) -> None:
        self.engine.stop()
        self.settings.save()

    def state(self) -> dict[str, Any]:
        snap = self.engine.snapshot()
        # v1.1.2：把「实际会用哪个 python.exe、为什么」一并回传，界面直接
        # 可见。auto 不再是黑盒，用户一眼能确认是否复用了旧工程那套 env。
        models = []
        wf = Path(__file__).with_name("vision_worker.py")
        for m in self.registry.list():
            d = dict(m)
            py, why = Worker(d, wf).resolve_python()
            d["pythonResolved"] = py
            d["pythonSource"] = why
            models.append(d)
        return {
            "ok": True,
            "settings": self.settings.public(),
            "themes": [{"id": k, **v} for k, v in THEME_PRESETS.items()],
            "models": models,
            "adapters": self.registry.adapters(),
            "decoderSchema": DECODER_SCHEMA,
            "queues": snap["queues"],
            "tasks": snap["tasks"],
            "stats": self.store.stats(),
            "translation": {
                "providers": [{"id": k, "label": v.get("label", k),
                               "needKey": v.get("needKey", False),
                               "note": v.get("note", "")}
                              for k, v in self.settings.data["translate"]["providers"].items()],
                "active": self.settings.data["translate"].get("active"),
                "source": self.settings.data["translate"].get("source"),
                "target": self.settings.data["translate"].get("target"),
            },
            "llm": {
                "providers": [{"id": k, "label": v.get("label", k),
                               "needKey": v.get("needKey", False),
                               "type": v.get("type", ""),
                               "note": v.get("note", "")}
                              for k, v in self.settings.data["ai"]["providers"].items()],
                "active": self.settings.data["ai"].get("active"),
                "actions": [{"id": k, "label": v["label"]}
                            for k, v in services.ACTIONS.items()],
                "styles": [{"id": k, **v} for k, v in services.STYLE_PRESETS.items()],
            },
            "sortFields": [{"id": k, "label": v} for k, v in SORT_FIELDS.items()],
            "proxy": {**self.settings.proxy_cfg(),
                      "summary": proxylib.describe(self.settings.proxy_cfg())},
            "hf": {
                # public() 已把 token 变成掩码，绝不回传明文
                **self.settings.public()["hf"],
                "summary": hflib.describe(self.settings.hf_cfg()),
                "env": hflib.public_env(self.settings.hf_cfg()),
                "commands": hflib.download_commands(
                    spec=self.settings.hf_cfg()),
                "repos": list(hflib.JOY_REPOS),
            },
        }


# v1.2：「测试翻译 / 测试连接 / 测试代理」允许直接用表单里尚未保存的值，
# 但只允许下面这些键，且掩码值不覆盖磁盘真值 —— 不会把草稿写进 settings.json。
DRAFT_ALLOWED: dict[str, tuple[str, ...]] = {
    "translate": ("url", "apiKey", "secret", "appid", "email", "method",
                  "headers", "bodyTemplate", "responsePath", "timeoutSec",
                  "label"),
    "ai": ("baseUrl", "url", "model", "apiKey", "temperature", "timeoutSec",
           "maxTokens", "max_tokens", "responsePath", "headers",
           "bodyTemplate", "label"),
    "proxy": ("enabled", "httpHost", "httpPort", "httpsHost", "httpsPort",
              "noProxy", "applyToWorker"),
    "hf": ("enabled", "endpoint", "offline", "disableXet", "allowOnline",
           "token", "hubCache"),
}


def with_draft(base: dict[str, Any], draft: Any, kind: str) -> dict[str, Any]:
    if not isinstance(draft, dict):
        return dict(base)
    out = dict(base)
    for k in DRAFT_ALLOWED.get(kind, ()):
        if k not in draft or draft[k] is None:
            continue
        v = draft[k]
        if isinstance(v, str) and v == MASK:
            continue                      # 界面掩码 → 保留磁盘上的真实密钥
        out[k] = v
    return out


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        server_version = "CaptionStudio/1.0"

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, obj: Any, code: int = 200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _err(self, msg: str, code: int = 400):
            self._json({"ok": False, "error": str(msg)}, code)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as e:
                raise ValueError(f"请求体不是合法 JSON：{e}")

        def _static(self, rel: str):
            name = "index.html" if rel in ("", "/") else rel.lstrip("/")
            p = (WEB / name).resolve()
            if WEB.resolve() not in p.parents or not p.is_file():
                return self._err("not found", 404)
            ct = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if ct.startswith("text/") or ct in ("application/javascript",):
                ct += "; charset=utf-8"
            self._send(200, p.read_bytes(), ct)

        # ── GET ─────────────────────────────────────────────────────
        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            p, q = u.path, urllib.parse.parse_qs(u.query)
            try:
                if not p.startswith("/api/"):
                    return self._static(p)
                one = lambda k, d="": (q.get(k) or [d])[0]
                if p == "/api/state":
                    return self._json(app.state())
                if p == "/api/diagnostics":
                    return self._json({"ok": True, **app.engine.diagnostics()})
                if p == "/api/history":
                    desc = one("desc", "1") not in ("0", "false", "False")
                    try:
                        limit = max(0, int(one("limit", "0") or 0))
                    except ValueError:
                        limit = 0
                    f = {"sortBy": one("sortBy", "finishedAt"), "model": one("model"),
                         "queue": one("queue"), "status": one("status"),
                         "keyword": one("keyword"), "desc": desc}
                    return self._json({"ok": True, "filters": f,
                                       **app.store.history(
                                           sort_by=f["sortBy"], desc=desc,
                                           model=f["model"], queue=f["queue"],
                                           status=f["status"],
                                           keyword=f["keyword"], limit=limit)})
                if p == "/api/history/item":
                    d = app.store.get_item(one("taskId"), one("id"))
                    if not d:
                        return self._err("记录不存在", 404)
                    return self._json({"ok": True, "item": d})
                if p == "/api/task/record":
                    d = app.store.get_task_record(one("taskId"))
                    if not d:
                        return self._err("任务快照不存在", 404)
                    return self._json({"ok": True, "task": d})
                if p == "/api/image":
                    rel = urllib.parse.unquote(one("path"))
                    f = (app.store.root / rel).resolve()
                    if app.store.root.resolve() not in f.parents or not f.is_file():
                        return self._err("图片不存在或路径越界", 404)
                    ct = mimetypes.guess_type(f.name)[0] or "image/png"
                    return self._send(200, f.read_bytes(), ct)
                if p == "/api/styles":
                    return self._json({"ok": True, "styles": [
                        {"id": k, **v} for k, v in services.STYLE_PRESETS.items()]})
                if p == "/api/models":
                    return self._json({"ok": True, "models": app.registry.list(),
                                       "adapters": app.registry.adapters()})
                return self._err("unknown api", 404)
            except (KeyError, ValueError, FileNotFoundError, NotADirectoryError) as e:
                # v1.1：非法 ID / 参数属于客户端错误，旧版会落进 500 分支
                return self._err(str(e), 400)
            except Exception as e:
                traceback.print_exc()
                return self._err(f"{type(e).__name__}: {e}", 500)

        # ── POST ────────────────────────────────────────────────────
        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path
            try:
                b = self._body()
                s = app.settings
                e = app.engine
                # v1.2：每次请求都从磁盘设置刷新一次，保证界面改完代理
                # 立刻作用于翻译 / AI；已运行的 worker 由指纹变化自动重建。
                services.set_proxy_spec(s.proxy_cfg())

                # 设置（v1.2：保存后代理立即生效，无需重启）
                if p == "/api/settings":
                    patch = b.get("settings") if isinstance(
                        b.get("settings"), dict) else b
                    app.apply_settings(patch)
                    return self._json({"ok": True, "settings": s.public()})
                if p == "/api/settings/reset":
                    s.data = default_settings()
                    app.apply_settings()
                    return self._json({"ok": True, "settings": s.public()})

                # 模型
                if p == "/api/models/add":
                    return self._json({"ok": True, "model": app.registry.add(
                        b.get("model") or b)})
                if p == "/api/models/update":
                    return self._json({"ok": True, "model": app.registry.update(
                        str(b.get("id") or ""), b.get("patch") or b)})
                if p == "/api/models/remove":
                    ok = app.registry.remove(str(b.get("id") or ""))
                    e.unload_model(str(b.get("id") or ""))
                    return self._json({"ok": ok})
                if p == "/api/worker/unload":
                    return self._json({"ok": e.unload_model(str(b.get("id") or ""))})

                # 队列
                if p == "/api/queues/add":
                    return self._json({"ok": True, "queue": e.add_queue(
                        str(b.get("name") or ""), int(b.get("batchSize") or 4))})
                if p == "/api/queues/update":
                    return self._json({"ok": True, "queue": e.update_queue(
                        str(b.get("id") or ""), b.get("patch") or {})})
                if p == "/api/queues/delete":
                    return self._json({"ok": True, **e.delete_queue(
                        str(b.get("id") or ""), str(b.get("moveTo") or ""))})
                if p == "/api/queues/reorder":
                    return self._json(e.reorder_queue(
                        str(b.get("id") or ""), b.get("taskIds") or []))

                # 任务
                if p == "/api/tasks/add":
                    return self._json({"ok": True, "task": e.add_task(
                        queue_id=str(b.get("queueId") or ""),
                        name=str(b.get("name") or ""),
                        model_id=str(b.get("modelId") or ""),
                        images=b.get("images") or [],
                        params=b.get("params") or {},
                        decoder=b.get("decoder") or {},
                        batch_size=b.get("batchSize"))})
                if p == "/api/tasks/update":
                    return self._json({"ok": True, "task": e.update_task(
                        str(b.get("id") or ""), b.get("patch") or {})})
                if p == "/api/tasks/cancel":
                    return self._json(e.cancel_task(str(b.get("id") or "")))
                if p == "/api/tasks/retry":
                    return self._json(e.retry_task(str(b.get("id") or ""),
                                                   bool(b.get("onlyFailed", True))))
                if p == "/api/tasks/delete":
                    return self._json(e.delete_task(str(b.get("id") or ""),
                                                    bool(b.get("withHistory", False))))
                if p == "/api/tasks/clear":
                    return self._json({"ok": True, **e.clear_completed(
                        bool(b.get("withHistory", False)))})

                # 历史
                if p == "/api/history/delete":
                    ok = app.store.delete_item(str(b.get("taskId") or ""),
                                               str(b.get("id") or ""))
                    return self._json({"ok": ok})
                if p == "/api/history/delete-task":
                    return self._json({"ok": True, "removed":
                                       app.store.delete_task(str(b.get("taskId") or ""))})
                if p == "/api/history/annotate":
                    d = app.store.append_derivative(
                        str(b.get("taskId") or ""), str(b.get("id") or ""),
                        {"kind": str(b.get("kind") or "text"),
                         "label": str(b.get("label") or ""),
                         "text": str(b.get("text") or ""),
                         "provider": str(b.get("provider") or ""),
                         "style": str(b.get("style") or ""),
                         "createdAt": now()})
                    if not d:
                        return self._err("记录不存在", 404)
                    return self._json({"ok": True, "item": d})

                # 翻译 / AI
                if p == "/api/translate":
                    return self._json({"ok": True, **services.translate(
                        b.get("text", ""),
                        b.get("source") or s.data["translate"].get("source", "auto"),
                        b.get("target") or s.data["translate"].get("target", "zh"),
                        s.translate_cfg(b.get("provider")))})
                if p == "/api/translate/test":
                    cfg = with_draft(s.translate_cfg(b.get("provider")),
                                     b.get("draft"), "translate")
                    return self._json(services.test_translate(cfg))
                if p == "/api/ai":
                    return self._json({"ok": True, **services.ai_action(
                        s.ai_cfg(b.get("provider")),
                        str(b.get("action") or "polish"),
                        b.get("text", ""), str(b.get("style") or ""))})
                if p == "/api/ai/test":
                    cfg = with_draft(s.ai_cfg(b.get("provider")),
                                     b.get("draft"), "ai")
                    return self._json(services.test_ai(cfg))
                if p == "/api/proxy/test":
                    spec = proxylib.normalize(with_draft(
                        s.proxy_cfg(), b.get("draft"), "proxy"))
                    checks = []
                    for scheme, hk, pk in (("HTTP", "httpHost", "httpPort"),
                                           ("HTTPS", "httpsHost", "httpsPort")):
                        r = proxylib.tcp_check(spec[hk], spec[pk], 3.0)
                        r["scheme"] = scheme
                        checks.append(r)
                    tcp_ok = all(c["ok"] for c in checks)
                    probe = None
                    url = str(b.get("probeUrl") or "").strip()
                    if url:
                        probe = proxylib.http_probe(url, spec, 8.0)
                    passed = bool(spec["enabled"]) and tcp_ok and (
                        probe is None or probe["ok"])
                    msg = (f"{proxylib.describe(spec)}；"
                           + "；".join(
                               f"{c['scheme']} {'通' if c['ok'] else '不通'}"
                               f"({c['host']}:{c['port']})" for c in checks))
                    if probe:
                        msg += f"；外网探测 {'通' if probe['ok'] else '不通'}"
                        if not probe["ok"]:
                            msg += "（端口通但转发失败时，检查 Clash 规则 / 上游连通性）"
                    if not spec["enabled"]:
                        msg = "代理未启用：请勾选「启用代理」并填写地址后重试"
                    return self._json({
                        "ok": True, "passed": passed, "tcp": checks,
                        "http": probe, "summary": proxylib.describe(spec),
                        "message": msg})
                if p == "/api/hf/test":
                    # v1.2.1：直接验证「当前代理 + 当前下载源」能否访问 HF API。
                    # 用草稿（未保存的表单值），不写盘；token 不回显。
                    pspec = proxylib.normalize(with_draft(
                        s.proxy_cfg(), b.get("proxyDraft"), "proxy"))
                    hspec = hflib.normalize(with_draft(
                        s.hf_cfg(), b.get("draft"), "hf"))
                    env = hflib.env_overrides(hspec)
                    endpoint = env.get("HF_ENDPOINT") or \
                        str(os.environ.get("HF_ENDPOINT") or
                            hflib.DEFAULT_ENDPOINT).rstrip("/")
                    repo = str(b.get("repo") or hflib.JOY_REPOS[0])
                    url = endpoint + "/api/models/" + \
                        urllib.parse.quote(repo, safe="")
                    probe = proxylib.http_probe(url, pspec, 8.0)
                    msg = (f"下载源 {endpoint} · {proxylib.describe(pspec)}；"
                           f"{'可达' if probe['ok'] else '不可达'}")
                    if not probe["ok"]:
                        msg += ("（先在「代理」页测试并保存 Clash，或检查 "
                                "HF_ENDPOINT / 上游连通性；离线缺失缓存不是网络故障）")
                    else:
                        msg += f" · HTTP {probe.get('status', '')}"
                    return self._json({
                        "ok": True, "passed": bool(probe["ok"]),
                        "url": url, "endpoint": endpoint, "http": probe,
                        "env": hflib.public_env(hspec),
                        "summary": hflib.describe(hspec), "message": msg})
                if p == "/api/ai/prompt":
                    return self._json({"ok": True, "prompt": services.style_prompt(
                        b.get("text", ""), str(b.get("style") or "flux"))})

                # 本地路径扫描（图片批量导入）
                if p == "/api/files/scan":
                    folder = Path(str(b.get("path") or "").strip().strip('"'))
                    if not folder.is_dir():
                        return self._err(f"不是目录：{folder}")
                    rec = bool(b.get("recursive", True))
                    it = folder.rglob("*") if rec else folder.glob("*")
                    rows = [{"name": f.name, "path": str(f),
                             "size": f.stat().st_size}
                            for f in sorted(it)
                            if f.is_file() and f.suffix.lower() in IMAGE_EXT]
                    return self._json({"ok": True, "files": rows,
                                       "total": len(rows), "root": str(folder)})

                return self._err("unknown api", 404)
            except (KeyError, ValueError, FileNotFoundError, NotADirectoryError) as ex:
                return self._err(str(ex), 400)
            except services.ServiceError as ex:
                return self._err(str(ex), 502)
            except Exception as ex:
                traceback.print_exc()
                return self._err(f"{type(ex).__name__}: {ex}", 500)

    return H


def create_server(host: str = "127.0.0.1", port: int = 8770,
                  data_dir: str | Path | None = None,
                  config_dir: str | Path | None = None
                  ) -> tuple[ThreadingHTTPServer, App]:
    app = App(data_dir=data_dir, config_dir=config_dir)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    return httpd, app

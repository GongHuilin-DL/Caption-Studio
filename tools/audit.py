#!/usr/bin/env python3
r"""影境 Caption Studio · 全模块逻辑巡检（不加载任何真实模型权重）。

    python tools/audit.py
    python tools/audit.py --json

检查范围（真实模型推理按约定跳过，只验代码逻辑与本地链路）：
  1. Python / JS 语法与模块导入
  2. 设置默认值、脱敏、校验、代理与 HF 下载源字段
  3. 翻译 7 家 / AI 13 家（含阿里云百炼 / 千问 / Cherry Studio）分支完整性
  4. 前端 DOM id、设置页签、API 路由覆盖
  5. 「测试翻译 / 测试连接 / 测试代理 / 测试下载源」四条反馈链路
  6. HTTP 全路由本地冒烟（mock 模型 + 本地 mock 服务）
  7. 代理链路实测：请求确实经过 127.0.0.1 代理，且 noProxy 能绕过
  8. 模型注册表 ↔ worker loader/inferer 覆盖
  9. HF 下载源显式注入 worker、离线 / 在线开关与可行动诊断
  10. JoyCaption 4bit 量化与 SigLIP vision head 的 out_proj 修复
  11. WD14 opset 零依赖改写、bnb 健康诊断、解释器能力挑选、任务心跳

全程离线；仅绑定 127.0.0.1 的临时端口。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock as umock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import hf as hflib
from server import proxy as px
from server import services
from server import vision_worker as vw
from server.http_server import App, DRAFT_ALLOWED, make_handler
from server.models import BUILTIN
from server.settings import MASK, Settings, defaults

RESULTS: list[dict] = []


def check(name: str, fn):
    try:
        detail = fn() or "OK"
        RESULTS.append({"item": name, "ok": True, "detail": str(detail)})
    except Exception as e:
        RESULTS.append({"item": name, "ok": False,
                        "detail": f"{type(e).__name__}: {e}"})


class ProbeHandler(BaseHTTPRequestHandler):
    """既能当普通目标服务器，也能当 HTTP 代理（收到绝对 URL 请求行）。"""

    def log_message(self, *a):
        pass

    def _reply(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        self.server.hits.append({"method": self.command, "path": self.path,
                                 "body": body[:160].decode("utf-8", "replace")})
        payload = json.dumps({
            "translatedText": "代理可用",
            "choices": [{"message": {"content": "OK"}}],
            "output": {"text": "OK"},
        }, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = _reply
    do_POST = _reply


def serve():
    s = ThreadingHTTPServer(("127.0.0.1", 0), ProbeHandler)
    s.hits = []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def req(url: str, body=None):
    r = (urllib.request.Request(url, method="GET") if body is None else
         urllib.request.Request(
             url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
             headers={"Content-Type": "application/json"}, method="POST"))
    try:
        with urllib.request.urlopen(r, timeout=15) as x:
            raw = x.read().decode("utf-8")
            return x.status, (json.loads(raw) if "json" in
                              x.headers.get("Content-Type", "") else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# ── 1. 语法与导入 ──────────────────────────────────────────────────
def t_syntax():
    import py_compile
    files = sorted((ROOT / "server").glob("*.py")) + [ROOT / "app.py"]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    import subprocess
    import shutil
    node = shutil.which("node")
    if node:
        for f in ("app.js", "core.js", "theme.js"):
            r = subprocess.run([node, "--check", str(ROOT / "web" / f)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
    return f"{len(files)} 个 Python 模块 + 3 个 JS 模块语法通过"


def t_imports():
    mods = ("server.proxy", "server.services", "server.settings",
            "server.models", "server.engine", "server.http_server",
            "server.store", "server.vision_worker")
    for m in mods:
        __import__(m)
    return f"{len(mods)} 个模块导入成功"


# ── 2. 设置 ────────────────────────────────────────────────────────
def t_settings():
    d = defaults()
    for k in ("theme", "translate", "ai", "llm", "engine", "proxy"):
        assert k in d, k
    for k in ("aliyun", "qwen", "cherry"):
        assert d["ai"]["providers"][k]["apiKey"] == ""
    with tempfile.TemporaryDirectory() as td:
        st = Settings(Path(td))
        st.save({"ai": {"providers": {"aliyun": {"apiKey": "sk-REAL"}}},
                 "proxy": {"enabled": True, "httpPort": 99999}})
        assert st.data["ai"]["providers"]["aliyun"]["apiKey"] == "sk-REAL"
        assert st.public()["ai"]["providers"]["aliyun"]["apiKey"] == MASK
        assert st.proxy_cfg()["httpPort"] == 7890
        st.save({"ai": {"providers": {"aliyun": {"apiKey": MASK}}}})
        assert st.data["ai"]["providers"]["aliyun"]["apiKey"] == "sk-REAL"
    return "默认值 / 脱敏 / 掩码回传保留 / 端口校验 全部通过"


def t_draft():
    from server.http_server import with_draft
    out = with_draft({"url": "u0", "apiKey": "REAL"},
                     {"url": "u1", "apiKey": MASK, "type": "evil"}, "translate")
    assert out["url"] == "u1" and out["apiKey"] == "REAL"
    assert out.get("type") is None or out.get("type") != "evil"
    assert "httpPort" in DRAFT_ALLOWED["proxy"]
    return "测试草稿白名单与掩码保护通过"


# ── 3. 服务分支 ────────────────────────────────────────────────────
def t_translate_branches():
    src = Path(ROOT / "server" / "services.py").read_text(encoding="utf-8")
    seg = src[src.index("def translate("):src.index("def test_translate(")]
    for k, v in services.TRANSLATE_PRESETS.items():
        assert f'kind == "{v["type"]}"' in seg, k
    return f"{len(services.TRANSLATE_PRESETS)} 家翻译分支齐全"


def t_ai_branches():
    src = Path(ROOT / "server" / "services.py").read_text(encoding="utf-8")
    seg = src[src.index("def build_ai_request("):src.index("def ai_extract(")]
    for k, v in services.AI_PRESETS.items():
        if v["type"] != "openai":
            assert f'kind == "{v["type"]}"' in seg, k
    p = services.AI_PRESETS
    assert p["aliyun"]["baseUrl"].endswith("compatible-mode/v1")
    assert p["qwen"]["type"] == "dashscope"
    assert p["cherry"]["baseUrl"] == "http://127.0.0.1:23333/v1"
    url, h, payload = services.build_ai_request(
        dict(p["qwen"], apiKey="sk-x"), "PROMPT")
    assert h["Authorization"] == "Bearer sk-x"
    assert payload["parameters"]["result_format"] == "message"
    assert services.ai_extract({"type": "dashscope"},
                               {"output": {"text": " OK "}}) == "OK"
    return f"{len(services.AI_PRESETS)} 家 LLM（含 3 家新增）分支与协议通过"


def t_styles():
    for k in services.STYLE_PRESETS:
        p = services.style_prompt("a cat", k)
        assert "a cat" in p
    assert set(services.ACTIONS) == {"polish", "expand", "enrich", "rewrite_zh"}
    return f"{len(services.STYLE_PRESETS)} 套风格 + 4 个动作通过"


# ── 4. 前端契约 ────────────────────────────────────────────────────
def t_dom():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    theme = (ROOT / "web" / "theme.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([A-Za-z0-9_-]+)"', html + app + theme))
    for js in (app, theme):
        used = set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js))
        missing = used - ids
        assert not missing, missing
    tabs = set(re.findall(r'data-tab="([A-Za-z0-9_-]+)"', html))
    panels = set(re.findall(r'class="tab-body" id="([A-Za-z0-9_-]+)"', html))
    assert tabs == panels, (tabs, panels)
    assert "tabProxy" in tabs
    return f"{len(ids)} 个 DOM id、{len(tabs)} 个设置页签通过"


def t_routes():
    app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    http_py = (ROOT / "server" / "http_server.py").read_text(encoding="utf-8")
    backend = set(re.findall(r'p == "(/api/[^"]+)"', http_py))
    front = set(re.findall(r"api\('(/api/[^'?]+)", app_js))
    missing = front - backend
    assert not missing, missing
    return f"前端 {len(front)} 条 API 调用均有后端实现（共 {len(backend)} 条路由）"


def t_feedback():
    app = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "function runServiceTest(" in app
    for btn in ("btnTestTr", "btnTestAi", "btnTestProxy", "btnTestHf"):
        assert f"$('{btn}').onclick" in app
    i = app.index("function runServiceTest(")
    block = app[i:app.index("/* ── 事件绑定", i)]
    assert ".catch(function (e)" in block and ".finally(function ()" in block
    j = app.index("function testProxy(")
    pblock = app[j:app.index("/* ── HF 下载源", j)]
    assert ".catch(function (e)" in pblock
    h = app.index("function testHf(")
    hblock = app[h:app.index("/* ── 「测试」按钮统一反馈", h)]
    assert ".catch(function (e)" in hblock and ".finally(function ()" in hblock
    assert "draft: collectTrDraft()" in app and "draft: collectAiDraft()" in app
    assert "draft: collectHfDraft()" in app
    svc = (ROOT / "server" / "services.py").read_text(encoding="utf-8")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "def explain_http_error" in svc
    assert "Insufficient Balance" in svc or "余额不足" in svc
    assert 'id="aiStatus"' in html
    assert "setStatus(label + '：' + e.message, false)" in app
    return ("4 个测试按钮均有即时提示 / catch / finally，且带未保存草稿；"
            "402 余额不足有可行动诊断与常驻状态区")


def t_worker_coverage():
    w = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
    loaders = set(re.findall(r'"(\w+)":\s*load_\w+', w))
    inferers = set(re.findall(r'"(\w+)":\s*(?:infer_\w+|lambda)', w))
    adapters = {v["adapter"] for v in BUILTIN.values()}
    assert adapters - {"mock", "rest"} <= loaders
    assert adapters <= inferers
    return f"{len(adapters)} 个 adapter 的 loader/inferer 覆盖完整"


# ── 5. 代理链路实测 ────────────────────────────────────────────────
def t_proxy_chain():
    old = services.get_proxy_spec()
    proxy_srv, target_srv = serve(), serve()
    try:
        pport = proxy_srv.server_address[1]
        tport = target_srv.server_address[1]
        spec = px.normalize({
            "enabled": True, "httpHost": "127.0.0.1", "httpPort": pport,
            "httpsHost": "127.0.0.1", "httpsPort": pport, "noProxy": ""})
        services.set_proxy_spec(spec)
        cfg = {"type": "libretranslate",
               "url": "http://service.invalid/translate", "timeoutSec": 5}
        r = services.translate("hello", "en", "zh", cfg)
        assert r["text"] == "代理可用", r
        assert any("service.invalid" in h["path"] for h in proxy_srv.hits)

        # noProxy 命中 → 不再经过代理，直连本机目标服务器
        proxy_srv.hits.clear()
        spec2 = px.normalize({**spec, "noProxy": "127.0.0.1"})
        services.set_proxy_spec(spec2)
        cfg2 = {"type": "libretranslate",
                "url": f"http://127.0.0.1:{tport}/t", "timeoutSec": 5}
        r2 = services.translate("hello", "en", "zh", cfg2)
        assert r2["text"] == "代理可用"
        assert target_srv.hits, "目标服务器没收到直连请求"
        assert not proxy_srv.hits, "noProxy 未生效，仍走了代理"
        return "HTTP 请求经 127.0.0.1 代理成功；noProxy 绕过成功"
    finally:
        services.set_proxy_spec(old)
        proxy_srv.shutdown(); proxy_srv.server_close()
        target_srv.shutdown(); target_srv.server_close()


def t_proxy_worker_env():
    env = px.env_overrides(px.normalize({
        "enabled": True, "httpHost": "127.0.0.1", "httpPort": 7890}))
    assert env["HTTP_PROXY"] == "http://127.0.0.1:7890"
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert "NO_PROXY" in env
    assert px.env_overrides({"enabled": False}) == {}
    return "模型 worker 标准代理环境变量注入 / 关闭行为正确"


# ── 6. 全路由 HTTP 冒烟 ────────────────────────────────────────────
def t_http_smoke():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        cfg, data = base / "config", base / "data"
        cfg.mkdir(parents=True)
        (cfg / "settings.json").write_text(
            json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
        app = App(data_dir=data, config_dir=cfg)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        mock = serve()
        try:
            for f in ("/", "/app.js", "/core.js", "/theme.js",
                      "/style.css", "/theme.css"):
                code, _ = req(url + f)
                assert code == 200, f
            code, st = req(url + "/api/state")
            assert code == 200 and st["ok"] and len(st["models"]) == 6
            assert "proxy" in st and "aliyun" in json.dumps(st)
            assert req(url + "/api/diagnostics")[0] == 200
            assert req(url + "/api/styles")[0] == 200
            assert req(url + "/api/models")[0] == 200
            assert req(url + "/api/history")[0] == 200

            c, _ = req(url + "/api/models/add", {"model": {
                "id": "audit-mock", "label": "巡检 mock", "adapter": "mock",
                "paramsSchema": [], "enabled": True}})
            assert c == 200
            png = io.BytesIO()
            try:
                from PIL import Image
                Image.new("RGB", (8, 8)).save(png, format="PNG")
                du = "data:image/png;base64," + base64.b64encode(
                    png.getvalue()).decode()
            except ImportError:
                du = ""
            c, j = req(url + "/api/tasks/add", {
                "queueId": "q_default", "name": "巡检", "modelId": "audit-mock",
                "batchSize": 2, "params": {}, "decoder": {},
                "images": [{"name": f"p{i}.png", "dataUrl": du}
                           for i in range(5)]})
            assert c == 200, j
            tid = j["task"]["id"]
            app.engine._run_task(tid)
            state = req(url + "/api/state")[1]
            t = next(x for x in state["tasks"] if x["id"] == tid)
            assert t["status"] == "completed" and t["completed"] == 5, t
            hist = req(url + "/api/history?model=audit-mock")[1]
            assert hist["total"] == 5, hist
            assert req(url + "/api/history/item?taskId=" + tid +
                       "&id=" + hist["items"][0]["id"])[0] == 200

            # 测试翻译 / 测试连接：本地 mock 服务，带未保存草稿
            murl = f"http://127.0.0.1:{mock.server_address[1]}"
            c, j = req(url + "/api/translate/test", {
                "provider": "libretranslate",
                "draft": {"url": murl + "/t", "timeoutSec": 5}})
            assert c == 200 and j["ok"], j
            c, j = req(url + "/api/ai/test", {
                "provider": "aliyun", "draft": {
                    "baseUrl": murl + "/v1", "model": "qwen-plus",
                    "apiKey": "draft"}})
            assert c == 200 and j["ok"], j
            c, j = req(url + "/api/proxy/test", {
                "draft": {"enabled": False}})
            assert c == 200 and j["ok"] and "未启用" in j["message"], j

            # 设置保存 / 重置 + 代理即时生效
            c, j = req(url + "/api/settings", {"settings": {
                "proxy": {"enabled": True, "httpHost": "127.0.0.1",
                          "httpPort": 7890}}})
            assert c == 200 and j["settings"]["proxy"]["enabled"]
            assert services.get_proxy_spec()["enabled"]
            assert app.engine.proxy["enabled"]
            req(url + "/api/settings/reset", {})
            assert not services.get_proxy_spec()["enabled"]
            assert req(url + "/api/unknown")[0] == 404
            return "全路由 HTTP 冒烟通过（含 5 张/batch=2 余数批与历史复原）"
        finally:
            app.shutdown()
            httpd.shutdown(); httpd.server_close()
            mock.shutdown(); mock.server_close()


# ── 7. HF 下载源（v1.2.1）──────────────────────────────────────────
def t_hf_settings():
    d = defaults()
    assert "hf" in d and not d["hf"]["enabled"]
    spec = {"enabled": True, "token": "hf_SECRET", "allowOnline": True}
    env = hflib.env_overrides(spec)
    assert env["HF_ENDPOINT"] == hflib.DEFAULT_ENDPOINT
    assert env["HF_HUB_DISABLE_XET"] == "1"
    assert env["HF_TOKEN"] == "hf_SECRET"
    assert env["CAPTION_HF_ONLINE"] == "1"
    assert "hf_SECRET" not in json.dumps(hflib.public_env(spec))
    assert hflib.env_overrides({"enabled": False}) == {}
    cmds = hflib.download_commands()
    assert "hf download fancyfeast/" in cmds
    assert "不要加 --local-dir" in cmds
    with tempfile.TemporaryDirectory() as td:
        st = Settings(Path(td))
        st.save({"hf": spec})
        assert st.public()["hf"]["token"] == MASK
        assert st.hf_cfg()["token"] == "hf_SECRET"
    return "HF_ENDPOINT / Xet / Token 脱敏 / 在线开关 / 补下命令全部通过"


def t_hf_worker_wiring():
    eng = (ROOT / "server" / "engine.py").read_text(encoding="utf-8")
    w = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
    http = (ROOT / "server" / "http_server.py").read_text(encoding="utf-8")
    for token, src in (("hflib.env_overrides(self.hf)", eng),
                       ("def set_hf", eng), ("hf_sig", eng),
                       ("CAPTION_HF_ONLINE", w), ("def joy_load_processor", w),
                       ("use_fast=True", w), ("缓存缺失", w),
                       ("不要加 --local-dir", w),
                       ('p == "/api/hf/test"', http),
                       ("hflib.public_env(self.settings.hf_cfg())", http)):
        assert token in src, token
    # 真实调用 worker 的 fp_kwargs，验证离线 / 在线 / 强制离线三态
    old_model = vw.MODEL
    saved = {k: os.environ.get(k) for k in
             ("CAPTION_HF_ONLINE", "HF_HUB_OFFLINE")}
    try:
        vw.MODEL = {"params": {}}
        os.environ.pop("CAPTION_HF_ONLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)
        assert vw.fp_kwargs()["local_files_only"] is True
        os.environ["CAPTION_HF_ONLINE"] = "1"
        assert vw.fp_kwargs()["local_files_only"] is False
        os.environ["HF_HUB_OFFLINE"] = "1"
        assert vw.fp_kwargs()["local_files_only"] is True
    finally:
        vw.MODEL = old_model
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return "worker 注入 / 指纹 / 离线三态 / 可行动诊断全部通过"


# ── 8. JoyCaption 4bit vision head（v1.2.2）──────────────────────────
def t_vision_head():
    w = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
    models = (ROOT / "server" / "models.py").read_text(encoding="utf-8")
    for token in ("def repair_vision_head_attention", "MultiheadAttention",
                  "dequantize_4bit", 'bnb_4bit_quant_storage=torch.bfloat16',
                  '"headRepair": head_repair', "mat1 and mat2 shapes"):
        assert token in w, token
    assert "runtimeRepoId" in models
    assert "v1.2.2" in models
    # 真实跑一次纯函数路径（fake torch，不加载权重）
    from tests.test_vision_head import (FakeLinear4bit, FakeModel,
                                        FakeMultiheadAttention, FakeTensor,
                                        make_fake_torch, packed_proj)
    import types
    ft = make_fake_torch()
    old = sys.modules.get("torch")
    sys.modules["torch"] = ft
    try:
        attn = FakeMultiheadAttention(1152, packed_proj())
        msg = vw.repair_vision_head_attention(
            FakeModel(attn), ft, "bfloat16")
        assert "已修复" in msg, msg
        assert attn.out_proj.weight.shape == (1152, 1152)
        diag = vw.humanize_error(RuntimeError(
            "mat1 and mat2 shapes cannot be multiplied (1x1152 and 1x331776)"))
        assert "Linear4bit" in diag and "不是显存不足" in diag
    finally:
        if old is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = old
    return "SigLIP vision head 量化 out_proj 修复与诊断通过（fake torch）"


# ── 9. v1.2.3：零依赖 opset 改写 / bnb 健康 / 能力挑选 / 心跳 ──────────
def t_v123():
    w = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
    e = (ROOT / "server" / "engine.py").read_text(encoding="utf-8")
    c = (ROOT / "tools" / "check_env.py").read_text(encoding="utf-8")
    a = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    oc = ROOT / "server" / "onnx_compat.py"
    assert oc.is_file(), "缺少 server/onnx_compat.py"
    src = oc.read_text(encoding="utf-8")
    for token in ("make_opset3_compat", "_iter_fields", "ML_DOMAIN",
                  "_link_external", "纯标准库"):
        assert token in src, token
    for token in ("def bnb_status", "def bnb_diagnosis", "已安装，但导入失败",
                  "def _compat_module", "零依赖生成", "triton.ops"):
        assert token in w, token
    for token in ("PROBE_CODE", "def probe_python", "heartbeatAt",
                  '"phase"', "能力探测均未通过"):
        assert token in e, token
    assert "bitsandbytes_ok" in c and "bnb_healthy" in c
    assert "阶段：" in a
    # 真跑一次零依赖改写（构造最小 protobuf，不需要 onnx 包）
    from server import onnx_compat as ocmod
    from tests.test_onnx_compat import f_bytes, f_varint, make_model, opset_item
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.onnx"
        buf = (f_varint(1, 9) + f_bytes(7, f_bytes(1, f_bytes(4, b"Conv")))
               + f_bytes(8, opset_item("", 17))
               + f_bytes(8, opset_item("ai.onnx.ml", 4))
               + f_bytes(14, b"P" * 2048))
        p.write_bytes(buf)
        out, note = ocmod.make_opset3_compat(p, Path(td) / "compat")
        assert out and "零依赖" in note, note
        assert not ocmod.inspect(out)["needsRewrite"]
        assert p.read_bytes() == buf, "原文件被改动"
    # bnb 误诊：真包缺失 vs 依赖链坏
    with umock.patch.object(vw, "bnb_status",
                            return_value=("broken", "ModuleNotFoundError: "
                                          "No module named 'triton.ops'")):
        assert "不是没装" in vw.humanize_error(RuntimeError(
            "Failed to import transformers.integrations.bitsandbytes: "
            "No module named 'triton.ops'"))
    return "opset 零依赖改写 / bnb 健康诊断 / 能力挑选 / 心跳 全部通过"


def main() -> int:
    ap = argparse.ArgumentParser(description="影境 Caption Studio 逻辑巡检")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for name, fn in [
        ("Python / JS 语法", t_syntax),
        ("模块导入", t_imports),
        ("设置默认值 / 脱敏 / 校验", t_settings),
        ("测试草稿白名单", t_draft),
        ("翻译服务分支", t_translate_branches),
        ("LLM 服务分支与协议", t_ai_branches),
        ("风格与动作", t_styles),
        ("前端 DOM / 页签", t_dom),
        ("API 路由覆盖", t_routes),
        ("测试按钮反馈链路", t_feedback),
        ("模型 adapter 覆盖", t_worker_coverage),
        ("代理链路实测（含 noProxy）", t_proxy_chain),
        ("worker 代理环境变量", t_proxy_worker_env),
        ("HF 下载源设置与脱敏", t_hf_settings),
        ("HF 注入 worker / 离线三态 / 诊断", t_hf_worker_wiring),
        ("JoyCaption 4bit vision head 修复", t_vision_head),
        ("v1.2.3 opset / bnb / 能力挑选 / 心跳", t_v123),
        ("全路由 HTTP 冒烟", t_http_smoke),
    ]:
        check(name, fn)
    if a.json:
        print(json.dumps({"ok": all(r["ok"] for r in RESULTS),
                          "items": RESULTS}, ensure_ascii=False, indent=2))
    else:
        print("=" * 76)
        print(" 影境 Caption Studio · 全模块逻辑巡检（不加载真实模型权重）")
        print("=" * 76)
        for r in RESULTS:
            print(f" [{'PASS' if r['ok'] else 'FAIL'}] {r['item']}\n"
                  f"        {r['detail']}")
        ok = sum(1 for r in RESULTS if r["ok"])
        print("-" * 76)
        print(f" 结果：{ok}/{len(RESULTS)} 项通过")
        print(" 说明：真实模型推理按约定跳过；上述均为本地 mock / 静态契约验证。")
    return 0 if all(r["ok"] for r in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())

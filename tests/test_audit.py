r"""v1.2 全模块逻辑巡检（静态契约 + 前端反馈回归）。

用户要求「整体检测各个功能模块的逻辑、功能是否正常，真实模型推理可以不测」。
这里不加载任何权重，只验证代码层面的完整性：DOM 引用、路由覆盖、
provider 分支、设置字段、代理注入点、测试按钮反馈路径。
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import services
from server.http_server import DRAFT_ALLOWED
from server.models import BUILTIN
from server.settings import defaults

HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
APP = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
THEME = (ROOT / "web" / "theme.js").read_text(encoding="utf-8")
CORE = (ROOT / "web" / "core.js").read_text(encoding="utf-8")
HTTP = (ROOT / "server" / "http_server.py").read_text(encoding="utf-8")
ENGINE = (ROOT / "server" / "engine.py").read_text(encoding="utf-8")
SERVICES = (ROOT / "server" / "services.py").read_text(encoding="utf-8")
WORKER = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
SETTINGS = (ROOT / "server" / "settings.py").read_text(encoding="utf-8")


def ids_in_html() -> set[str]:
    # 静态 index.html + app.js / theme.js 里 innerHTML 动态生成的节点
    return set(re.findall(r'\bid="([A-Za-z0-9_-]+)"',
                          HTML + "\n" + APP + "\n" + THEME))


def ids_used_in_js(js: str) -> set[str]:
    return set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js)) | \
           set(re.findall(r"getElementById\('([A-Za-z0-9_-]+)'\)", js))


class TestDomContracts(unittest.TestCase):
    def test_all_js_dom_ids_exist(self):
        have = ids_in_html()
        for name, js in (("app.js", APP), ("theme.js", THEME)):
            missing = sorted(ids_used_in_js(js) - have)
            self.assertEqual(missing, [], f"{name} 引用了不存在的 DOM id")

    def test_proxy_form_ids_present(self):
        have = ids_in_html()
        for i in ("tabProxy", "pxEnabled", "pxHttpHost", "pxHttpPort",
                  "pxHttpsHost", "pxHttpsPort", "pxNoProxy", "pxApplyWorker",
                  "btnProxyClash", "btnTestProxy", "btnSaveProxy", "pxStatus"):
            self.assertIn(i, have, i)

    def test_hf_form_ids_present(self):
        have = ids_in_html()
        for i in ("tabHf", "hfEnabled", "hfEndpoint", "hfHubCache", "hfToken",
                  "hfDisableXet", "hfAllowOnline", "hfOffline", "btnHfMirror",
                  "btnTestHf", "btnSaveHf", "hfStatus", "hfCommands"):
            self.assertIn(i, have, i)

    def test_settings_tabs_match_panels(self):
        tabs = set(re.findall(r'data-tab="([A-Za-z0-9_-]+)"', HTML))
        panels = set(re.findall(r'class="tab-body" id="([A-Za-z0-9_-]+)"', HTML))
        self.assertEqual(tabs, panels)
        for t in tabs:
            self.assertIn("'" + t + "'", APP)

    def test_static_assets_exist(self):
        for f in re.findall(r'(?:src|href)="(/[^"]+)"', HTML):
            self.assertTrue((ROOT / "web" / f.lstrip("/")).is_file(), f)


class TestRouteContracts(unittest.TestCase):
    def test_frontend_api_calls_have_backend_handler(self):
        backend = set(re.findall(r'p == "(/api/[^"]+)"', HTTP))
        frontend = set(re.findall(r"api\('(/api/[^'?]+)", APP))
        # 前端拼接的查询串路径取前缀；后端固定路径必须存在
        missing = sorted(x for x in frontend if x not in backend)
        self.assertEqual(missing, [], f"前端调用了未实现的路由：{missing}")

    def test_new_routes_registered(self):
        for r in ("/api/proxy/test", "/api/hf/test", "/api/translate/test",
                  "/api/ai/test", "/api/settings", "/api/settings/reset"):
            self.assertIn('p == "' + r + '"', HTTP, r)

    def test_post_routes_sync_proxy(self):
        self.assertIn("services.set_proxy_spec(s.proxy_cfg())", HTTP)
        self.assertIn("apply_settings(patch)", HTTP)
        self.assertIn("app.apply_settings()", HTTP)


class TestServiceContracts(unittest.TestCase):
    def test_translate_types_all_branched(self):
        src = SERVICES[SERVICES.index("def translate("):
                       SERVICES.index("def test_translate(")]
        for k, v in services.TRANSLATE_PRESETS.items():
            t = v["type"]
            self.assertIn(f'kind == "{t}"', src, f"{k} 的 type={t} 无分支")

    def test_ai_types_all_branched(self):
        src = SERVICES[SERVICES.index("def build_ai_request("):
                       SERVICES.index("def ai_extract(")]
        for k, v in services.AI_PRESETS.items():
            t = v["type"]
            if t == "openai":        # openai 是 else 默认分支
                self.assertIn('kind == "rest"', src)
                continue
            self.assertIn(f'kind == "{t}"', src, f"{k} 的 type={t} 无分支")

    def test_dashscope_extract_paths(self):
        src = SERVICES[SERVICES.index("def ai_extract("):
                       SERVICES.index("def ai_chat(")]
        for token in ('data.get("output")', 'out.get("text")',
                      'out.get("choices")'):
            self.assertIn(token, src)

    def test_draft_whitelists_cover_form_fields(self):
        self.assertIn("apiKey", DRAFT_ALLOWED["translate"])
        self.assertIn("secret", DRAFT_ALLOWED["translate"])
        self.assertIn("baseUrl", DRAFT_ALLOWED["ai"])
        self.assertIn("url", DRAFT_ALLOWED["ai"])
        self.assertIn("httpPort", DRAFT_ALLOWED["proxy"])

    def test_settings_defaults_complete(self):
        d = defaults()
        for section in ("theme", "translate", "ai", "llm", "engine", "proxy"):
            self.assertIn(section, d)
        for k in ("aliyun", "qwen", "cherry"):
            self.assertIn(k, d["ai"]["providers"])
        self.assertIn("proxy_cfg", SETTINGS)
        self.assertIn("proxylib.normalize", SETTINGS)

    def test_worker_adapters_cover_registry(self):
        loaders = set(re.findall(r'"(\w+)":\s*load_\w+', WORKER))
        inferers = set(re.findall(r'"(\w+)":\s*(?:infer_\w+|lambda)', WORKER))
        adapters = {v["adapter"] for v in BUILTIN.values()}
        # mock / rest 无加载阶段，wd14 / 生成式模型有 load_*
        need_load = adapters - {"mock", "rest"}
        self.assertTrue(need_load <= loaders | {"wd14"},
                        f"缺 loader：{need_load - loaders}")
        self.assertTrue(adapters <= inferers,
                        f"缺 inferer：{adapters - inferers}")


class TestProxyWiring(unittest.TestCase):
    def test_all_three_consumers_wired(self):
        self.assertIn("proxylib.build_opener(url, spec)", SERVICES)
        self.assertIn("proxylib.env_overrides(self.proxy)", ENGINE)
        self.assertIn("services.set_proxy_spec", HTTP)
        self.assertIn("proxy=self.settings.proxy_cfg()", HTTP)

    def test_http_uses_proxy_aware_path(self):
        self.assertIn("opener.open(req, timeout=timeout)", SERVICES)

    def test_no_proxy_default_protects_local_services(self):
        from server import proxy as px
        self.assertIn("127.0.0.1", px.DEFAULT_NO_PROXY)
        self.assertIn("localhost", px.DEFAULT_NO_PROXY)


class TestFeedbackContracts(unittest.TestCase):
    """第 3 项：测试翻译 / 测试连接 / 测试代理 / 测试下载源不能静默。"""

    def test_run_service_test_has_catch_and_finally(self):
        i = APP.index("function runServiceTest(")
        block = APP[i:APP.index("/* ── 事件绑定", i)]
        self.assertIn(".catch(function (e)", block)
        self.assertIn(".finally(function ()", block)
        self.assertIn("toast('正在'", block)

    def test_four_test_buttons_bound(self):
        for btn in ("btnTestTr", "btnTestAi", "btnTestProxy", "btnTestHf"):
            self.assertIn("$('" + btn + "').onclick", APP, btn)

    def test_translate_and_ai_tests_send_draft(self):
        self.assertIn("draft: collectTrDraft()", APP)
        self.assertIn("draft: collectAiDraft()", APP)

    def test_ai_service_note_is_shown(self):
        self.assertIn('id="aiNote"', HTML)
        self.assertIn("$('aiNote').textContent", APP)
        llm = HTTP[HTTP.index('"llm": {'):HTTP.index('"sortFields"')]
        self.assertIn('"note": v.get("note"', llm)

    def test_proxy_test_has_catch_and_status(self):
        i = APP.index("function testProxy(")
        block = APP[i:APP.index("/* ── HF 下载源", i)]
        self.assertIn(".catch(function (e)", block)
        self.assertIn("$('pxStatus').textContent", block)

    def test_hf_test_has_catch_and_status(self):
        i = APP.index("function testHf(")
        block = APP[i:APP.index("/* ── 「测试」按钮统一反馈", i)]
        self.assertIn(".catch(function (e)", block)
        self.assertIn(".finally(function ()", block)
        self.assertIn("$('hfStatus').textContent", block)
        self.assertIn("draft: collectHfDraft()", block)
        self.assertIn("proxyDraft: collectProxyDraft()", block)

    def test_no_bare_test_then_without_catch(self):
        # 旧的静默写法：api('/api/translate/test', ...).then(...); 没有 catch
        self.assertNotIn("api('/api/translate/test', { provider:", APP)
        self.assertNotIn("api('/api/ai/test', { provider:", APP)


class TestCoreLogic(unittest.TestCase):
    def test_core_exports(self):
        for fn in ("visible", "normalize", "chunk", "progress", "sortRows",
                   "filterRows", "formatMs", "formatTime", "shortText",
                   "decodeSummary", "paramRows"):
            self.assertIn(fn + ":", CORE)

    def test_history_filters_wired(self):
        for i in ("hSort", "hModel", "hQueue", "hStatus"):
            self.assertIn("'" + i + "'", APP)
        self.assertIn("['hSort', 'hModel', 'hQueue', 'hStatus']", APP)


class TestHfContracts(unittest.TestCase):
    """v1.2.1：下载源显式注入 worker、离线开关与可行动诊断。"""

    def test_settings_defaults_and_cfg(self):
        self.assertIn('"hf": {', SETTINGS)
        self.assertIn("hflib.normalize(self.data.get(\"hf\"))", SETTINGS)
        self.assertIn("def hf_cfg", SETTINGS)
        self.assertIn("hf", defaults())

    def test_engine_injects_hf_env(self):
        self.assertIn("hflib.env_overrides(self.hf)", ENGINE)
        self.assertIn("def set_hf", ENGINE)
        self.assertIn("hf_sig", ENGINE)
        self.assertIn("proxy=self.proxy, hf=self.hf", ENGINE)

    def test_http_state_exposes_hf_without_leaking_token(self):
        self.assertIn('"hf": {', HTTP)
        self.assertIn("hflib.public_env(self.settings.hf_cfg())", HTTP)
        self.assertIn("self.settings.public()[\"hf\"]", HTTP)
        self.assertIn('p == "/api/hf/test"', HTTP)
        self.assertIn('"hf": ("enabled", "endpoint"', HTTP)

    def test_worker_offline_and_diagnostics(self):
        self.assertIn("CAPTION_HF_ONLINE", WORKER)
        self.assertIn("def hf_online", WORKER)
        self.assertIn("def joy_load_processor", WORKER)
        self.assertIn("use_fast=True", WORKER)
        self.assertIn("缓存缺失", WORKER)
        self.assertIn("Converting from Tiktoken failed", WORKER)
        self.assertIn("不要加 --local-dir", WORKER)

    def test_hf_module_exists(self):
        p = ROOT / "server" / "hf.py"
        self.assertTrue(p.is_file())
        self.assertIn("DEFAULT_ENDPOINT", p.read_text(encoding="utf-8"))

    def test_http_error_diagnostics(self):
        self.assertIn("def explain_http_error", SERVICES)
        self.assertIn("explain_http_error(e.code, body, url)", SERVICES)
        self.assertIn("insufficient balance", SERVICES.lower())
        self.assertIn("共用同一个阿里云账号", SERVICES)
        self.assertIn('id="aiStatus"', HTML)
        self.assertIn("function setStatus(txt, ok)", APP)


class TestVisionHeadContracts(unittest.TestCase):
    """v1.2.2：4bit 量化与 SigLIP vision head 的兼容性修复。"""

    def test_repair_wired_into_load_joy(self):
        src = (ROOT / "server" / "vision_worker.py").read_text(
            encoding="utf-8")
        self.assertIn("def repair_vision_head_attention", src)
        self.assertIn("repair_vision_head_attention(\n            model, torch, torch.bfloat16)", src)
        self.assertIn('"headRepair": head_repair', src)
        self.assertIn("mat1 and mat2 shapes cannot be multiplied", src)
        self.assertIn("dequantize_4bit", src)

    def test_runtime_quantization_uses_storage_dtype(self):
        src = (ROOT / "server" / "vision_worker.py").read_text(
            encoding="utf-8")
        self.assertIn("bnb_4bit_quant_storage=torch.bfloat16", src)
        self.assertIn("except (TypeError, ValueError)", src)

    def test_model_notes_are_honest(self):
        from server.models import BUILTIN
        nf = BUILTIN["joy-nf4"]
        self.assertEqual(nf["runtimeRepoId"],
                         "fancyfeast/llama-joycaption-alpha-two-hf-llava")
        self.assertIn("v1.2.2", nf["note"])
        self.assertNotIn("主推", nf["note"])


class TestV123Contracts(unittest.TestCase):
    """零依赖 opset 改写 / bnb 健康 / 能力挑选 / 心跳看门狗。"""

    def test_onnx_compat_module(self):
        p = ROOT / "server" / "onnx_compat.py"
        self.assertTrue(p.is_file())
        src = p.read_text(encoding="utf-8")
        for t in ("make_opset3_compat", "_iter_fields", "ML_DOMAIN",
                  "_link_external", "纯标准库"):
            self.assertIn(t, src)

    def test_worker_uses_zero_dep_compat_and_bnb_probe(self):
        w = (ROOT / "server" / "vision_worker.py").read_text(
            encoding="utf-8")
        for t in ("def _compat_module", "def bnb_status", "def bnb_diagnosis",
                  "已安装，但导入失败", "零依赖", "triton.ops"):
            self.assertIn(t, w)
        self.assertNotIn("未装 onnx，跳过 opset 兼容改写", w)
        self.assertNotIn("建议升级 onnxruntime 或安装 onnx", w)

    def test_engine_probe_and_heartbeat(self):
        e = (ROOT / "server" / "engine.py").read_text(encoding="utf-8")
        for t in ("PROBE_CODE", "def probe_python", "heartbeatAt",
                  '"phase"', "能力探测均未通过"):
            self.assertIn(t, e)
        self.assertIn("grace = float(self.settings.get(\"inferTimeoutSec\", 900)) + 90",
                      e)

    def test_check_env_and_frontend(self):
        c = (ROOT / "tools" / "check_env.py").read_text(encoding="utf-8")
        self.assertIn("bitsandbytes_ok", c)
        self.assertIn("bnb_healthy", c)
        self.assertIn("阶段：", APP)


if __name__ == "__main__":
    unittest.main(verbosity=2)

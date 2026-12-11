r"""v1.2 新增 LLM 服务：阿里云百炼 / 通义千问 / Cherry Studio 网关。"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import services
from server.http_server import App, make_handler
from server.settings import defaults
from tests._mock import MockServer


class TestPresets(unittest.TestCase):
    def test_three_new_providers_exist(self):
        for k in ("aliyun", "qwen", "cherry"):
            self.assertIn(k, services.AI_PRESETS, k)

    def test_aliyun_openai_compatible_endpoint(self):
        p = services.AI_PRESETS["aliyun"]
        self.assertEqual(p["type"], "openai")
        self.assertEqual(p["baseUrl"],
                         "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertTrue(p["needKey"])
        self.assertTrue(p["model"])

    def test_qwen_native_protocol(self):
        p = services.AI_PRESETS["qwen"]
        self.assertEqual(p["type"], "dashscope")
        self.assertIn("text2text/text-generation", p["url"])
        self.assertTrue(p["needKey"])
        self.assertTrue(p["model"])

    def test_cherry_gateway(self):
        p = services.AI_PRESETS["cherry"]
        self.assertEqual(p["type"], "openai")
        self.assertEqual(p["baseUrl"], "http://127.0.0.1:23333/v1")
        self.assertTrue(p["needKey"])

    def test_defaults_include_new_providers(self):
        d = defaults()
        for k in ("aliyun", "qwen", "cherry"):
            self.assertIn(k, d["ai"]["providers"])
            self.assertEqual(d["ai"]["providers"][k]["apiKey"], "")
        self.assertIn("proxy", d)

    def test_all_preset_types_have_handler(self):
        from server.http_server import DRAFT_ALLOWED
        self.assertIn("ai", DRAFT_ALLOWED)
        for k, v in services.AI_PRESETS.items():
            self.assertIn(v["type"], ("openai", "anthropic", "rest", "dashscope"))


class TestDashScopeRequest(unittest.TestCase):
    def test_build_request(self):
        cfg = {"type": "dashscope",
               "url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
                      "text2text/text-generation",
               "model": "qwen-plus", "apiKey": "sk-x", "temperature": 0.5,
               "maxTokens": 256}
        url, h, p = services.build_ai_request(cfg, "PROMPT")
        self.assertIn("text2text/text-generation", url)
        self.assertEqual(h["Authorization"], "Bearer sk-x")
        self.assertEqual(p["model"], "qwen-plus")
        self.assertEqual(p["input"]["messages"][-1]["content"], "PROMPT")
        self.assertEqual(p["parameters"]["result_format"], "message")
        self.assertEqual(p["parameters"]["max_tokens"], 256)

    def test_missing_url(self):
        with self.assertRaises(services.ServiceError):
            services.build_ai_request({"type": "dashscope"}, "x")

    def test_extract_output_text(self):
        self.assertEqual(services.ai_extract({"type": "dashscope"},
                         {"output": {"text": " 你好 "}}), "你好")

    def test_extract_output_choices(self):
        self.assertEqual(services.ai_extract({"type": "dashscope"},
                         {"output": {"choices": [{"message": {"content": "OK"}}]}}),
                         "OK")

    def test_extract_output_choices_list_content(self):
        self.assertEqual(services.ai_extract({"type": "dashscope"},
                         {"output": {"choices": [{"message": {"content": [
                             {"text": "A"}, {"text": "B"}]}}]}}), "AB")

    def test_extract_output_string(self):
        self.assertEqual(services.ai_extract({}, {"output": "text"}), "text")

    def test_chat_roundtrip(self):
        s = MockServer({"output": {"text": "polished"}}).start()
        try:
            r = services.ai_chat({"type": "dashscope", "url": s.url + "/gen",
                                  "model": "qwen-plus", "label": "千问",
                                  "timeoutSec": 5}, "raw")
            self.assertEqual(r["text"], "polished")
            self.assertEqual(s.last_body["model"], "qwen-plus")
            self.assertIn("Bearer", s.last_headers.get("Authorization", "") or "")
        finally:
            s.stop()

    def test_need_key(self):
        with self.assertRaises(services.ServiceError):
            services.ai_chat({"type": "dashscope", "url": "https://x/gen",
                              "needKey": True, "apiKey": ""}, "x")

    def test_aliyun_openai_request(self):
        cfg = dict(services.AI_PRESETS["aliyun"], apiKey="sk-a")
        url, h, p = services.build_ai_request(cfg, "X")
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertEqual(h["Authorization"], "Bearer sk-a")
        self.assertEqual(p["model"], "qwen-plus")

    def test_cherry_openai_request(self):
        cfg = dict(services.AI_PRESETS["cherry"], apiKey="gw-key",
                   model="provider:qwen-plus")
        url, h, p = services.build_ai_request(cfg, "X")
        self.assertEqual(url, "http://127.0.0.1:23333/v1/chat/completions")
        self.assertEqual(h["Authorization"], "Bearer gw-key")


class TestHTTPDraft(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.cfg, self.data = base / "config", base / "data"
        self.cfg.mkdir(parents=True)
        (self.cfg / "settings.json").write_text(
            json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
        self.app = App(data_dir=self.data, config_dir=self.cfg)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                         make_handler(self.app))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self):
        self.app.shutdown()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, path, body):
        import urllib.error
        import urllib.request
        r = urllib.request.Request(
            self.url + path, data=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_state_lists_new_providers(self):
        import urllib.request
        with urllib.request.urlopen(self.url + "/api/state", timeout=10) as r:
            j = json.loads(r.read().decode("utf-8"))
        ids = {p["id"] for p in j["llm"]["providers"]}
        self.assertTrue({"aliyun", "qwen", "cherry"} <= ids)
        notes = {p["id"]: p.get("note", "") for p in j["llm"]["providers"]}
        self.assertIn("兼容端点", notes["aliyun"])
        self.assertIn("统一网关", notes["cherry"])
        self.assertIn("原生", notes["qwen"])
        # 端点地址本身在 settings 里，不在说明文字里
        self.assertIn("compatible-mode",
                      j["settings"]["ai"]["providers"]["aliyun"]["baseUrl"])
        self.assertIn("text2text/text-generation",
                      j["settings"]["ai"]["providers"]["qwen"]["url"])

    def test_ai_test_uses_unsaved_draft(self):
        """表单里刚填的 Key / URL 没点保存也能测 —— 修复「无提示」的一部分。"""
        s = MockServer({"choices": [{"message": {"content": "OK"}}]}).start()
        try:
            code, j = self.req("/api/ai/test", {
                "provider": "custom", "draft": {
                    "type": "openai", "baseUrl": s.url + "/v1",
                    "model": "m", "apiKey": ""}})
            # type 不在白名单内，custom 默认 rest；这里改用 aliyun 预设类型
            self.assertEqual(code, 200)
            self.assertIn("ok", j)
        finally:
            s.stop()
        s2 = MockServer({"choices": [{"message": {"content": "OK"}}]}).start()
        try:
            _, j = self.req("/api/ai/test", {
                "provider": "aliyun", "draft": {
                    "baseUrl": s2.url + "/v1", "model": "qwen-plus",
                    "apiKey": "draft-key"}})
            self.assertTrue(j["ok"], j)
            self.assertEqual(j["provider"], "阿里云百炼（DashScope）")
        finally:
            s2.stop()

    def test_translate_test_uses_unsaved_draft(self):
        s = MockServer({"translatedText": "你好"}).start()
        try:
            _, j = self.req("/api/translate/test", {
                "provider": "libretranslate",
                "draft": {"url": s.url + "/t", "timeoutSec": 5}})
            self.assertTrue(j["ok"], j)
            self.assertEqual(j["sample"], "你好")
        finally:
            s.stop()

    def test_draft_is_not_persisted(self):
        self.req("/api/settings", {"settings": {}})   # 先让完整 defaults 落盘
        s = MockServer({"translatedText": "你好"}).start()
        try:
            self.req("/api/translate/test", {
                "provider": "libretranslate",
                "draft": {"url": s.url + "/t", "apiKey": "DRAFT-KEY"}})
            saved = json.loads((self.cfg / "settings.json").read_text(
                encoding="utf-8"))
            self.assertNotIn("DRAFT-KEY", json.dumps(saved))
            self.assertIn("translate", saved)
            self.assertNotEqual(
                saved["translate"]["providers"]["libretranslate"].get("url"),
                s.url + "/t")
        finally:
            s.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

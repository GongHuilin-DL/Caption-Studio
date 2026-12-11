r"""翻译 7 家 / AI 三种协议 / 风格提示语（全部本地 mock，不联网）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import services
from tests._mock import MockServer


class TestTranslateBasics(unittest.TestCase):
    def test_preset_count(self):
        self.assertEqual(len(services.TRANSLATE_PRESETS), 7)
        free = [k for k, v in services.TRANSLATE_PRESETS.items()
                if not v.get("needKey")]
        self.assertEqual(set(free),
                         {"mymemory", "libretranslate", "google_free", "custom"})

    def test_norm_lang(self):
        self.assertEqual(services.norm_lang("中文"), "zh-CN")
        self.assertEqual(services.norm_lang("EN"), "en")
        self.assertEqual(services.norm_lang("xx"), "xx")

    def test_same_language(self):
        r = services.translate("hello", "en", "en", {"type": "mymemory"})
        self.assertEqual(r["text"], "hello")
        self.assertIn("相同", r["note"])

    def test_empty(self):
        with self.assertRaises(services.ServiceError):
            services.translate("", "auto", "en", {"type": "mymemory"})

    def test_missing_key(self):
        with self.assertRaises(services.ServiceError):
            services.translate("hello", "en", "zh",
                               {"type": "deepl_free", "needKey": True})


class TestTranslateProviders(unittest.TestCase):
    def _t(self, cfg, text="hello", src="en", tgt="zh"):
        return services.translate(text, src, tgt, cfg)

    def test_mymemory(self):
        s = MockServer({"responseData": {"translatedText": "你好"},
                        "responseStatus": 200}).start()
        try:
            r = self._t({"type": "mymemory", "url": s.url + "/get",
                         "label": "MyMemory", "timeoutSec": 5})
            self.assertEqual(r["text"], "你好")
            self.assertIn("langpair=en%7Czh", s.last_path)
        finally:
            s.stop()

    def test_libretranslate(self):
        s = MockServer({"translatedText": "bonjour"}).start()
        try:
            r = self._t({"type": "libretranslate", "url": s.url + "/t",
                         "timeoutSec": 5}, tgt="fr")
            self.assertEqual(r["text"], "bonjour")
            self.assertEqual(s.last_body["target"], "fr")
        finally:
            s.stop()

    def test_google_free(self):
        s = MockServer([[["你好", "hello", None, None, 10]]]).start()
        try:
            self.assertEqual(self._t({"type": "google_free", "url": s.url + "/s",
                                      "timeoutSec": 5})["text"], "你好")
        finally:
            s.stop()

    def test_deepl(self):
        s = MockServer({"translations": [{"text": "Hallo"}]}).start()
        try:
            r = self._t({"type": "deepl_free", "url": s.url + "/v2/translate",
                         "apiKey": "k", "timeoutSec": 5}, tgt="de")
            self.assertEqual(r["text"], "Hallo")
            self.assertIn("DeepL-Auth-Key", s.last_headers.get("Authorization", ""))
        finally:
            s.stop()

    def test_baidu_and_youdao(self):
        s = MockServer({"trans_result": [{"src": "hello", "dst": "你好"}]}).start()
        try:
            r = self._t({"type": "baidu", "url": s.url + "/t",
                         "appid": "id", "secret": "sec", "timeoutSec": 5})
            self.assertEqual(r["text"], "你好")
        finally:
            s.stop()
        s2 = MockServer({"errorCode": "0", "translation": ["你好"]}).start()
        try:
            r = self._t({"type": "youdao", "url": s2.url + "/api",
                         "appid": "id", "secret": "sec", "timeoutSec": 5})
            self.assertEqual(r["text"], "你好")
        finally:
            s2.stop()

    def test_custom_rest(self):
        s = MockServer({"data": {"text": "译"}}).start()
        try:
            cfg = {"type": "rest", "url": s.url + "/t",
                   "bodyTemplate": {"q": "{{text}}", "to": "{{to}}"},
                   "responsePath": "data.text", "timeoutSec": 5}
            r = self._t(cfg, text="abc")
            self.assertEqual(r["text"], "译")
            self.assertEqual(s.last_body["q"], "abc")
            self.assertEqual(s.last_body["to"], "zh-CN")
        finally:
            s.stop()

    def test_http_error_and_empty(self):
        s = MockServer({"error": "limit"}, status=429).start()
        try:
            with self.assertRaises(services.ServiceError) as cm:
                self._t({"type": "libretranslate", "url": s.url + "/t",
                         "timeoutSec": 5})
            self.assertIn("HTTP 429", str(cm.exception))
        finally:
            s.stop()

    def test_test_service(self):
        s = MockServer({"translatedText": "你好"}).start()
        try:
            self.assertTrue(services.test_translate(
                {"type": "libretranslate", "url": s.url + "/t",
                 "timeoutSec": 5})["ok"])
        finally:
            s.stop()
        self.assertFalse(services.test_translate({"type": "nope"})["ok"])


class TestAI(unittest.TestCase):
    def test_presets_and_actions(self):
        self.assertGreaterEqual(len(services.AI_PRESETS), 9)
        self.assertEqual(set(services.ACTIONS),
                         {"polish", "expand", "enrich", "rewrite_zh"})
        for a in services.ACTIONS.values():
            self.assertIn("{text}", a["prompt"])

    def test_openai_request(self):
        cfg = {"type": "openai", "baseUrl": "http://x/v1",
               "model": "gpt-4o-mini", "apiKey": "sk-1"}
        url, h, p = services.build_ai_request(cfg, "PROMPT")
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertEqual(h["Authorization"], "Bearer sk-1")
        self.assertEqual(p["messages"][-1]["content"], "PROMPT")
        self.assertFalse(p["stream"])

    def test_anthropic_request(self):
        cfg = {"type": "anthropic", "baseUrl": "https://api.anthropic.com/v1",
               "model": "claude-3-5-haiku-latest", "apiKey": "k"}
        url, h, p = services.build_ai_request(cfg, "X")
        self.assertTrue(url.endswith("/messages"))
        self.assertEqual(h["x-api-key"], "k")
        self.assertEqual(h["anthropic-version"], "2023-06-01")

    def test_rest_request(self):
        cfg = {"type": "rest", "url": "http://x/gen",
               "bodyTemplate": {"prompt": "{{prompt}}", "n": ["{{text}}"]}}
        url, h, p = services.build_ai_request(cfg, "ABC")
        self.assertEqual(url, "http://x/gen")
        self.assertEqual(p, {"prompt": "ABC", "n": ["ABC"]})

    def test_extract_variants(self):
        self.assertEqual(services.ai_extract({},
            {"choices": [{"message": {"content": " ok "}}]}), "ok")
        self.assertEqual(services.ai_extract({"type": "anthropic"},
            {"content": [{"text": "a"}, {"text": "b"}]}), "ab")
        self.assertEqual(services.ai_extract({"responsePath": "data.0.t"},
            {"data": [{"t": "v"}]}), "v")
        self.assertEqual(services.ai_extract({}, {"text": "t"}), "t")

    def test_chat_roundtrip(self):
        s = MockServer({"choices": [{"message": {"content": "polished"}}]}).start()
        try:
            r = services.ai_chat({"type": "openai", "baseUrl": s.url + "/v1",
                                  "model": "m", "label": "Mock",
                                  "timeoutSec": 5}, "raw")
            self.assertEqual(r["text"], "polished")
            self.assertEqual(s.last_body["model"], "m")
        finally:
            s.stop()

    def test_action_and_style(self):
        s = MockServer({"choices": [{"message": {"content": "result"}}]}).start()
        try:
            cfg = {"type": "openai", "baseUrl": s.url + "/v1",
                   "model": "m", "timeoutSec": 5}
            r = services.ai_action(cfg, "expand", "a cat")
            self.assertEqual(r["actionLabel"], "扩展")
            self.assertIn("a cat", s.last_body["messages"][-1]["content"])
            r2 = services.ai_action(cfg, "style", "a cat", "qwen-image")
            self.assertIn("Qwen-Image", r2["actionLabel"])
            self.assertIn("结构化", s.last_body["messages"][-1]["content"])
        finally:
            s.stop()

    def test_style_presets_cover_required_families(self):
        fam = {v["family"] for v in services.STYLE_PRESETS.values()}
        self.assertIn("SD 系列", fam)
        self.assertIn("FLUX 系列", fam)
        self.assertIn("千问", fam)
        self.assertGreaterEqual(len(services.STYLE_PRESETS), 12)
        for k, v in services.STYLE_PRESETS.items():
            p = services.style_prompt("a cat", k)
            self.assertIn("a cat", p)
            self.assertIn(v["format"], p)
        with self.assertRaises(services.ServiceError):
            services.style_prompt("x", "nope")

    def test_missing_config(self):
        with self.assertRaises(services.ServiceError):
            services.ai_chat({}, "x")
        with self.assertRaises(services.ServiceError):
            services.ai_chat({"type": "openai", "baseUrl": "http://x/v1",
                              "needKey": True, "apiKey": ""}, "x")

    def test_test_ai(self):
        s = MockServer({"choices": [{"message": {"content": "OK"}}]}).start()
        try:
            self.assertTrue(services.test_ai(
                {"type": "openai", "baseUrl": s.url + "/v1", "model": "m"})["ok"])
        finally:
            s.stop()
        self.assertFalse(services.test_ai({"type": "openai", "baseUrl": ""})["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

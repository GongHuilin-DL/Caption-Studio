r"""v1.2.1 HF 下载源 / 离线缓存 / JoyCaption 诊断专项回归（全本地，不联网）。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import hf as hflib
from server import proxy as proxylib
from server.http_server import App, DRAFT_ALLOWED, make_handler, with_draft
from server.settings import MASK, Settings, defaults
from server import vision_worker as vw
from tests._mock import MockServer

CLASH = {"enabled": True, "httpHost": "127.0.0.1", "httpPort": 7890,
         "httpsHost": "127.0.0.1", "httpsPort": 7890}


class TestHfNormalize(unittest.TestCase):
    def test_defaults_disabled(self):
        s = hflib.normalize(None)
        self.assertFalse(s["enabled"])
        self.assertEqual(s["endpoint"], hflib.DEFAULT_ENDPOINT)
        self.assertTrue(s["disableXet"])
        self.assertFalse(s["allowOnline"])

    def test_endpoint_cleaning(self):
        for raw, want in (("https://hf-mirror.com/", "https://hf-mirror.com"),
                          ("hf-mirror.com", "https://hf-mirror.com"),
                          ("", hflib.DEFAULT_ENDPOINT)):
            self.assertEqual(hflib.normalize({"endpoint": raw})["endpoint"], want)

    def test_env_overrides_disabled_is_empty(self):
        self.assertEqual(hflib.env_overrides({"enabled": False}), {})

    def test_env_overrides_full(self):
        s = hflib.normalize({"enabled": True, "endpoint": "https://hf-mirror.com",
                             "offline": False, "disableXet": True,
                             "allowOnline": True, "token": "hf_REAL",
                             "hubCache": r"F:\hf-cache"})
        env = hflib.env_overrides(s)
        self.assertEqual(env["HF_ENDPOINT"], "https://hf-mirror.com")
        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertEqual(env["HF_HUB_CACHE"], r"F:\hf-cache")
        self.assertEqual(env["HF_TOKEN"], "hf_REAL")
        self.assertEqual(env["CAPTION_HF_ONLINE"], "1")
        self.assertNotIn("HF_HUB_OFFLINE", env)

    def test_offline_beats_online(self):
        s = hflib.normalize({"enabled": True, "offline": True,
                             "allowOnline": True})
        env = hflib.env_overrides(s)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("CAPTION_HF_ONLINE", env)

    def test_mask_token_never_injected(self):
        env = hflib.env_overrides({"enabled": True, "token": MASK})
        self.assertNotIn("HF_TOKEN", env)

    def test_public_env_masks_token(self):
        env = hflib.public_env({"enabled": True, "token": "hf_SECRET"})
        self.assertEqual(env["HF_TOKEN"], MASK)
        self.assertNotIn("hf_SECRET", json.dumps(env))

    def test_describe(self):
        self.assertIn("未启用", hflib.describe({"enabled": False}))
        self.assertIn("hf-mirror", hflib.describe({"enabled": True}))
        self.assertIn("强制离线", hflib.describe(
            {"enabled": True, "offline": True}))

    def test_download_commands(self):
        txt = hflib.download_commands(spec={"enabled": True})
        self.assertIn('$env:HF_ENDPOINT = "https://hf-mirror.com"', txt)
        self.assertIn("$env:HF_HUB_DISABLE_XET", txt)
        self.assertIn("hf download fancyfeast/llama-joycaption-alpha-two-hf-llava",
                      txt)
        self.assertIn("不要加 --local-dir", txt)
        self.assertNotIn("hf download --local-dir", txt)
        self.assertIn("--token hf_***", txt)


class TestHfSettings(unittest.TestCase):
    def test_defaults_contain_hf(self):
        d = defaults()
        self.assertIn("hf", d)
        self.assertFalse(d["hf"]["enabled"])
        self.assertEqual(d["hf"]["endpoint"], hflib.DEFAULT_ENDPOINT)

    def test_validate_mask_and_unmask(self):
        with tempfile.TemporaryDirectory() as td:
            st = Settings(Path(td))
            st.save({"hf": {"enabled": True, "token": "hf_REAL",
                            "endpoint": "hf-mirror.com/"}})
            self.assertEqual(st.hf_cfg()["endpoint"],
                             "https://hf-mirror.com")
            pub = st.public()["hf"]
            self.assertEqual(pub["token"], MASK)
            # 掩码原样回传 → 磁盘真值保留
            st.save({"hf": {"token": MASK, "allowOnline": True}})
            self.assertEqual(st.hf_cfg()["token"], "hf_REAL")
            self.assertTrue(st.hf_cfg()["allowOnline"])

    def test_draft_whitelist(self):
        self.assertIn("hf", DRAFT_ALLOWED)
        self.assertIn("token", DRAFT_ALLOWED["hf"])
        base = {"token": "hf_REAL", "endpoint": "https://x"}
        out = with_draft(base, {"endpoint": "https://y", "token": MASK,
                                "evil": 1}, "hf")
        self.assertEqual(out["token"], "hf_REAL")
        self.assertEqual(out["endpoint"], "https://y")
        self.assertNotIn("evil", out)


class TestWorkerFpKwargs(unittest.TestCase):
    """真实调用 worker 的 fp_kwargs（不需要 torch / transformers）。"""

    def setUp(self):
        self.old_model = vw.MODEL
        vw.MODEL = {"id": "mock", "adapter": "mock", "params": {}}
        self.env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self.env_patch.start()
        for k in ("CAPTION_HF_ONLINE", "HF_HUB_OFFLINE"):
            os.environ.pop(k, None)

    def tearDown(self):
        self.env_patch.stop()
        vw.MODEL = self.old_model

    def test_default_is_offline(self):
        self.assertTrue(vw.fp_kwargs()["local_files_only"])
        self.assertFalse(vw.hf_online())

    def test_online_switch_allows_download(self):
        os.environ["CAPTION_HF_ONLINE"] = "1"
        self.assertTrue(vw.hf_online())
        self.assertFalse(vw.fp_kwargs()["local_files_only"])

    def test_hf_hub_offline_wins(self):
        os.environ["CAPTION_HF_ONLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.assertFalse(vw.hf_online())
        self.assertTrue(vw.fp_kwargs()["local_files_only"])

    def test_explicit_local_files_only_param(self):
        vw.MODEL = {"id": "x", "params": {"localFilesOnly": False}}
        self.assertFalse(vw.fp_kwargs()["local_files_only"])


class TestJoyProcessorFallback(unittest.TestCase):
    def test_fast_tokenizer_retry(self):
        calls = []

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls.append(kw)
                if not kw.get("use_fast"):
                    raise ValueError(
                        "Converting from Tiktoken failed, if a converter for "
                        "SentencePiece is available, provide a model path with "
                        "a SentencePiece tokenizer.model file.")
                return "PROC"

        fake = types.ModuleType("transformers")
        fake.AutoProcessor = FakeProcessor
        old = vw.MODEL
        vw.MODEL = {"id": "joy", "params": {}}
        try:
            with mock.patch.dict(sys.modules, {"transformers": fake}):
                self.assertEqual(vw.joy_load_processor("repo"), "PROC")
        finally:
            vw.MODEL = old
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[-1].get("use_fast"))

    def test_other_exception_is_not_swallowed(self):
        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, target, **kw):
                raise OSError("network down")

        fake = types.ModuleType("transformers")
        fake.AutoProcessor = FakeProcessor
        old = vw.MODEL
        vw.MODEL = {"id": "joy", "params": {}}
        try:
            with mock.patch.dict(sys.modules, {"transformers": fake}):
                with self.assertRaises(OSError):
                    vw.joy_load_processor("repo")
        finally:
            vw.MODEL = old

    def test_humanize_cached_files(self):
        e = OSError("We couldn't connect to 'https://hf-mirror.com' to load "
                    "this file, couldn't find it in the cached files and it "
                    "looks like fancyfeast/x is not the path to a directory "
                    "containing a file named config.json.")
        text = vw.humanize_error(e)
        self.assertIn("缓存缺失", text)
        self.assertIn("不要", text)
        self.assertIn("HF_ENDPOINT", text)

    def test_humanize_tiktoken(self):
        e = ValueError("Converting from Tiktoken failed, if a converter for "
                       "SentencePiece is available, provide a model path with "
                       "a SentencePiece tokenizer.model file.")
        text = vw.humanize_error(e)
        self.assertIn("tokenizer.model", text)
        self.assertIn("fast tokenizer", text)


class TestWorkerEnvInjection(unittest.TestCase):
    def test_start_injects_hf_env(self):
        from server.engine import Worker
        spec = hflib.normalize({"enabled": True, "token": "hf_REAL",
                                "allowOnline": True})
        w = Worker({"id": "x", "adapter": "mock", "python": "auto"},
                   ROOT / "server" / "vision_worker.py", hf=spec)
        captured = {}

        class FakeQ:
            def get(self, timeout=None):
                return {"ok": True, "ready": True}

            def put(self, x):
                pass

        class FakeProc:
            stdout = iter([])
            stderr = iter([])
            stdin = None

            def poll(self):
                return None

        def fake_popen(cmd, **kw):
            captured["env"] = kw.get("env", {})
            return FakeProc()

        with mock.patch("subprocess.Popen", side_effect=fake_popen), \
             mock.patch("server.engine.queue.Queue", return_value=FakeQ()):
            w.start()
        env = captured["env"]
        self.assertEqual(env["HF_ENDPOINT"], "https://hf-mirror.com")
        self.assertEqual(env["HF_TOKEN"], "hf_REAL")
        self.assertEqual(env["CAPTION_HF_ONLINE"], "1")


class TestHfHTTP(unittest.TestCase):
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

    def req(self, path, body=None):
        import urllib.error
        import urllib.request
        r = (urllib.request.Request(self.url + path, method="GET")
             if body is None else urllib.request.Request(
                 self.url + path,
                 data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                 headers={"Content-Type": "application/json"}, method="POST"))
        try:
            with urllib.request.urlopen(r, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_state_has_hf_without_token_leak(self):
        self.req("/api/settings", {"settings": {"hf": {
            "enabled": True, "token": "hf_SECRET", "allowOnline": True}}})
        _, j = self.req("/api/state")
        self.assertIn("hf", j)
        self.assertIn("summary", j["hf"])
        self.assertIn("commands", j["hf"])
        self.assertIn("HF_ENDPOINT", j["hf"]["env"])
        self.assertEqual(j["hf"]["token"], MASK)
        self.assertNotIn("hf_SECRET", json.dumps(j))

    def test_save_and_reset_sync_engine_hf(self):
        self.req("/api/settings", {"settings": {"hf": {
            "enabled": True, "endpoint": "https://hf-mirror.com"}}})
        self.assertTrue(self.app.engine.hf["enabled"])
        self.assertEqual(self.app.engine.hf["endpoint"],
                         "https://hf-mirror.com")
        self.req("/api/settings/reset", {})
        self.assertFalse(self.app.engine.hf["enabled"])

    def test_hf_test_route_with_local_mock(self):
        s = MockServer({"id": "fancyfeast/x"}).start()
        try:
            code, j = self.req("/api/hf/test", {
                "draft": {"enabled": True, "endpoint": s.url,
                          "disableXet": False, "offline": False},
                "proxyDraft": {"enabled": False},
                "repo": "fancyfeast/llama-joycaption-alpha-two-hf-llava"})
            self.assertEqual(code, 200)
            self.assertTrue(j["passed"], j)
            self.assertIn("/api/models/", j["url"])
            self.assertIn("可达", j["message"])
        finally:
            s.stop()

    def test_hf_test_does_not_persist_draft(self):
        self.req("/api/settings", {"settings": {}})   # 先让完整 defaults 落盘
        s = MockServer({"id": "x"}).start()
        try:
            self.req("/api/hf/test", {
                "draft": {"enabled": True, "endpoint": s.url,
                          "token": "DRAFT-TOKEN"}})
            saved = json.loads((self.cfg / "settings.json").read_text(
                encoding="utf-8"))
            self.assertNotIn("DRAFT-TOKEN", json.dumps(saved))
            self.assertFalse(saved["hf"]["enabled"])
        finally:
            s.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

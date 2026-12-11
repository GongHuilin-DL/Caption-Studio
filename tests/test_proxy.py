r"""v1.2 代理功能专项回归（不联网，全部本地 mock）。"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import proxy as px
from server import services
from server.http_server import App, make_handler, with_draft
from server.settings import MASK, Settings, defaults
from tests._mock import MockServer


class TestNormalize(unittest.TestCase):
    def test_defaults_disabled(self):
        s = px.normalize(None)
        self.assertFalse(s["enabled"])
        self.assertEqual(s["httpHost"], "127.0.0.1")
        self.assertEqual(s["httpPort"], 7890)

    def test_clash_preset(self):
        s = px.normalize({"enabled": True, "httpHost": "127.0.0.1",
                          "httpPort": 7890, "httpsHost": "127.0.0.1",
                          "httpsPort": 7890})
        self.assertTrue(s["enabled"])
        self.assertEqual(s["httpUrl"], "http://127.0.0.1:7890")
        self.assertEqual(s["httpsUrl"], "http://127.0.0.1:7890")

    def test_url_pasted_into_host_is_cleaned(self):
        s = px.normalize({"enabled": True,
                          "httpHost": "http://127.0.0.1:7890/",
                          "httpPort": 7890})
        self.assertEqual(s["httpHost"], "127.0.0.1")
        self.assertEqual(s["httpUrl"], "http://127.0.0.1:7890")

    def test_invalid_port_falls_back(self):
        s = px.normalize({"enabled": True, "httpPort": 99999,
                          "httpsPort": "abc"})
        self.assertEqual(s["httpPort"], 7890)
        self.assertEqual(s["httpsPort"], 7890)

    def test_https_host_falls_back_to_http_host(self):
        s = px.normalize({"enabled": True, "httpHost": "10.0.0.2",
                          "httpPort": 1080, "httpsHost": "", "httpsPort": ""})
        self.assertEqual(s["httpsHost"], "10.0.0.2")
        self.assertEqual(s["httpsUrl"], "http://10.0.0.2:1080")

    def test_ipv6_wrapped(self):
        s = px.normalize({"enabled": True, "httpHost": "::1", "httpPort": 7890})
        self.assertEqual(s["httpUrl"], "http://[::1]:7890")

    def test_empty_host_uses_clash_default(self):
        # 清空 host 但勾了启用：回退到 127.0.0.1:7890，仍然可用
        s = px.normalize({"enabled": True, "httpHost": "", "httpsHost": ""})
        self.assertTrue(s["enabled"])
        self.assertEqual(s["httpUrl"], "http://127.0.0.1:7890")


class TestBypass(unittest.TestCase):
    def test_local_defaults(self):
        for u in ("http://127.0.0.1:11434/v1", "http://localhost:23333/v1",
                  "http://[::1]:1234/v1"):
            self.assertTrue(px.bypass(u, px.DEFAULT_NO_PROXY), u)

    def test_suffix_and_wildcard(self):
        self.assertTrue(px.bypass("https://api.example.com/v1", ".example.com"))
        self.assertTrue(px.bypass("https://a.b.example.com", "example.com"))
        self.assertTrue(px.bypass("https://x.com", "*"))
        self.assertFalse(px.bypass("https://api.openai.com/v1",
                                   px.DEFAULT_NO_PROXY))

    def test_cidr(self):
        self.assertTrue(px.bypass("http://10.1.2.3:8080", "10.0.0.0/8"))
        self.assertFalse(px.bypass("http://192.168.1.5", "10.0.0.0/8"))


class TestProxiesAndOpener(unittest.TestCase):
    def setUp(self):
        self.spec = px.normalize({"enabled": True, "httpHost": "127.0.0.1",
                                  "httpPort": 7890, "httpsHost": "127.0.0.2",
                                  "httpsPort": 7891})

    def test_http_and_https_split(self):
        self.assertEqual(px.proxy_for_url("http://x.com/a", self.spec),
                         {"http": "http://127.0.0.1:7890"})
        self.assertEqual(px.proxy_for_url("https://x.com/a", self.spec),
                         {"https": "http://127.0.0.2:7891"})

    def test_bypass_wins(self):
        s = px.normalize({**self.spec, "noProxy": "x.com"})
        self.assertEqual(px.proxy_for_url("https://x.com/a", s), {})

    def test_disabled_is_empty(self):
        self.assertEqual(px.proxy_for_url("https://x.com",
                                          px.normalize({"enabled": False})), {})

    def test_opener_has_expected_handler(self):
        import urllib.request
        op = px.build_opener("https://api.openai.com/v1/x", self.spec)
        handlers = [h for h in op.handlers
                    if isinstance(h, urllib.request.ProxyHandler)]
        self.assertTrue(handlers)
        self.assertEqual(handlers[0].proxies,
                         {"https": "http://127.0.0.2:7891"})

    def test_env_overrides(self):
        env = px.env_overrides(self.spec)
        self.assertEqual(env["HTTP_PROXY"], "http://127.0.0.1:7890")
        self.assertEqual(env["HTTPS_PROXY"], "http://127.0.0.2:7891")
        self.assertEqual(env["NO_PROXY"], px.DEFAULT_NO_PROXY)
        self.assertEqual(env["http_proxy"], env["HTTP_PROXY"])

    def test_env_overrides_respects_flags(self):
        self.assertEqual(px.env_overrides({"enabled": False}), {})
        self.assertEqual(px.env_overrides(
            px.normalize({**self.spec, "applyToWorker": False})), {})

    def test_describe(self):
        self.assertIn("127.0.0.1:7890", px.describe(self.spec))
        self.assertIn("未启用", px.describe({"enabled": False}))


class TestProbe(unittest.TestCase):
    def test_tcp_ok_and_fail(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            r = px.tcp_check("127.0.0.1", port, 2.0)
            self.assertTrue(r["ok"], r)
        finally:
            srv.close()
        r2 = px.tcp_check("127.0.0.1", port, 1.0)
        self.assertFalse(r2["ok"])  # 端口已关闭

    def test_http_probe_local(self):
        s = MockServer({"ok": True}).start()
        try:
            r = px.http_probe(s.url + "/ping", {"enabled": False}, 5.0)
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["status"], 200)
        finally:
            s.stop()


class TestSettingsAndDraft(unittest.TestCase):
    def test_defaults_and_validate(self):
        d = defaults()
        self.assertIn("proxy", d)
        self.assertFalse(d["proxy"]["enabled"])
        with tempfile.TemporaryDirectory() as td:
            st = Settings(Path(td))
            st.save({"proxy": {"enabled": True, "httpPort": "abc",
                               "httpHost": "http://127.0.0.1/",
                               "httpsPort": 70000}})
            cfg = st.proxy_cfg()
            self.assertEqual(cfg["httpPort"], 7890)
            self.assertEqual(cfg["httpsPort"], 7890)
            self.assertEqual(cfg["httpHost"], "127.0.0.1")

    def test_with_draft_whitelist_and_mask(self):
        base = {"type": "mymemory", "apiKey": "REAL", "url": "u0"}
        out = with_draft(base, {"url": "u1", "apiKey": MASK,
                                "type": "evil", "nope": 1}, "translate")
        self.assertEqual(out["url"], "u1")
        self.assertEqual(out["apiKey"], "REAL")     # 掩码不覆盖真值
        self.assertEqual(out["type"], "mymemory")   # 白名单外不可改
        self.assertNotIn("nope", out)
        self.assertEqual(with_draft(base, None, "translate"), base)

    def test_proxy_draft_keys(self):
        out = with_draft({"enabled": False}, {"enabled": True,
                         "httpPort": 1080, "apiKey": "x"}, "proxy")
        self.assertTrue(out["enabled"])
        self.assertEqual(out["httpPort"], 1080)
        self.assertNotIn("apiKey", out)


class TestHTTPProxy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.cfg, self.data = base / "config", base / "data"
        self.cfg.mkdir(parents=True)
        (self.cfg / "settings.json").write_text(
            json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
        self.old_spec = services.get_proxy_spec()
        self.app = App(data_dir=self.data, config_dir=self.cfg)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                         make_handler(self.app))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self):
        services.set_proxy_spec(self.old_spec)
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

    def test_state_has_proxy(self):
        _, j = self.req("/api/state")
        self.assertIn("proxy", j)
        self.assertIn("httpHost", j["proxy"])
        self.assertIn("summary", j["proxy"])

    def test_save_applies_immediately(self):
        code, j = self.req("/api/settings", {"settings": {"proxy": {
            "enabled": True, "httpHost": "127.0.0.1", "httpPort": 7890,
            "httpsHost": "127.0.0.1", "httpsPort": 7890}}})
        self.assertEqual(code, 200)
        self.assertTrue(j["settings"]["proxy"]["enabled"])
        self.assertTrue(services.get_proxy_spec()["enabled"])
        self.assertTrue(self.app.engine.proxy["enabled"])
        self.assertEqual(self.app.engine.proxy["httpPort"], 7890)

    def test_reset_syncs_proxy(self):
        self.req("/api/settings", {"settings": {"proxy": {"enabled": True}}})
        self.req("/api/settings/reset", {})
        self.assertFalse(services.get_proxy_spec()["enabled"])
        self.assertFalse(self.app.engine.proxy["enabled"])

    def test_proxy_test_route(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            _, j = self.req("/api/proxy/test", {"draft": {
                "enabled": True, "httpHost": "127.0.0.1", "httpPort": port,
                "httpsHost": "127.0.0.1", "httpsPort": port}})
        finally:
            srv.close()
        self.assertTrue(j["ok"])
        self.assertTrue(j["passed"])
        self.assertEqual(len(j["tcp"]), 2)
        self.assertIn("HTTP 通", j["message"])

    def test_proxy_test_disabled_reports_reason(self):
        _, j = self.req("/api/proxy/test", {"draft": {"enabled": False}})
        self.assertFalse(j["passed"])
        self.assertIn("未启用", j["message"])


class TestWorkerEnvInjection(unittest.TestCase):
    def test_start_injects_proxy_env(self):
        from server.engine import Worker
        spec = px.normalize({"enabled": True, "httpHost": "127.0.0.1",
                             "httpPort": 7890, "applyToWorker": True})
        w = Worker({"id": "x", "adapter": "mock", "python": "auto"},
                   ROOT / "server" / "vision_worker.py", proxy=spec)
        captured = {}

        class FakeQ:
            def get(self, timeout=None):
                return {"ok": True, "ready": True}

            def put(self, x):
                pass

        class FakeProc:
            stdout = iter([])          # _reader 立即结束，补一个 EOF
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
        self.assertEqual(env.get("HTTP_PROXY"), "http://127.0.0.1:7890")
        self.assertEqual(env.get("HTTPS_PROXY"), "http://127.0.0.1:7890")
        self.assertEqual(env.get("NO_PROXY"), px.DEFAULT_NO_PROXY)

    def test_disabled_does_not_inject(self):
        from server.engine import Worker
        w = Worker({"id": "x", "adapter": "mock", "python": "auto"},
                   ROOT / "server" / "vision_worker.py",
                   proxy={"enabled": False})
        self.assertEqual(px.env_overrides(w.proxy), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)

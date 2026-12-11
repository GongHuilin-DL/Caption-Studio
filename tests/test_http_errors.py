r"""v1.2.1：厂商 HTTP 错误（尤其 402 余额不足）的可行动诊断回归。

全本地，不联网、不调用任何真实模型或付费 API。
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import services

BALANCE_BODY = json.dumps({
    "error": {
        "message": "Insufficient Balance (request id: 1ebecf24-10e9-49fb-82fe-65731e93af35)",
        "type": "insufficient balance_error",
        "param": None,
        "code": "insufficient balance error",
    }}, ensure_ascii=False).encode("utf-8")


class TestExplainHttpError(unittest.TestCase):
    def test_402_dashscope_is_actionable(self):
        s = services.explain_http_error(
            402, BALANCE_BODY.decode("utf-8"),
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        self.assertIn("余额不足", s)
        self.assertIn("不是 API Key 填错", s)
        self.assertIn("共用同一个阿里云账号", s)
        self.assertIn("免费 Token", s)
        self.assertIn("北京地域", s)
        self.assertIn("直接再点「测试连接」", s)
        self.assertIn("微量计费", s)
        self.assertIn("原始返回", s)
        self.assertIn("1ebecf24", s)          # request id 保留，便于找厂商客服

    def test_402_detected_from_body_without_status_code(self):
        s = services.explain_http_error(
            400, "Insufficient Balance (request id: abc)", "http://127.0.0.1/v1")
        self.assertIn("余额不足", s)

    def test_402_non_dashscope(self):
        s = services.explain_http_error(402, "no money", "https://api.other.com")
        self.assertIn("余额不足", s)
        self.assertIn("控制台", s)
        self.assertNotIn("阿里云百炼", s)

    def test_other_codes(self):
        expect = {
            401: "API Key 无效",
            403: "无权限",
            429: "限流",
            404: "端点或模型名",
            400: "请求参数",
            500: "HTTP 500",
        }
        for code, kw in expect.items():
            with self.subTest(code=code):
                self.assertIn(kw, services.explain_http_error(code, "{}"))

    def test_429_body_keyword(self):
        self.assertIn("限流", services.explain_http_error(
            400, '{"error":"rate limit exceeded"}'))


class _Handler(BaseHTTPRequestHandler):
    status = 402
    body = BALANCE_BODY

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *a):
        pass


class TestRealHttpChain(unittest.TestCase):
    """从真实 HTTP 402 响应一路走到 test_ai 的返回值。"""

    def setUp(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def cfg(self):
        return {"type": "openai", "label": "阿里云百炼（DashScope）",
                "baseUrl": self.base, "model": "qwen-plus",
                "apiKey": "sk-test", "needKey": True, "timeoutSec": 5}

    def test_http_raises_actionable_error(self):
        with self.assertRaises(services.ServiceError) as cm:
            services.ai_chat(self.cfg(), "hi")
        self.assertIn("余额不足", str(cm.exception))

    def test_test_ai_returns_actionable_error(self):
        j = services.test_ai(self.cfg())
        self.assertFalse(j["ok"])
        self.assertIn("余额不足", j["error"])
        self.assertIn("不是 API Key 填错", j["error"])

    def test_translate_test_also_humanized(self):
        cfg = {"type": "libretranslate", "url": self.base + "/translate",
               "timeoutSec": 5}
        j = services.test_translate(cfg)
        self.assertFalse(j["ok"])
        self.assertIn("余额不足", j["error"])


class TestFrontendFeedback(unittest.TestCase):
    def test_ai_status_box_exists_and_is_wired(self):
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
        self.assertIn('id="aiStatus"', html)
        self.assertIn(".cmd-box[hidden]", css)
        self.assertIn("function setStatus(txt, ok)", js)
        self.assertIn("'aiStatus'", js)
        self.assertIn("setStatus(label + '：' + e.message, false)", js)


if __name__ == "__main__":
    unittest.main(verbosity=2)

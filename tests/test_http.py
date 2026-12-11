r"""HTTP 服务端到端：路由 / 任务提交 / 历史复原 / 设置脱敏 / 模型与队列。"""
from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.http_server import App, make_handler
from http.server import ThreadingHTTPServer
from tests._mock import MockServer


def png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 120, 220)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class HTTPCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.cfg = cls.base / "config"
        cls.data = cls.base / "data"
        cls.cfg.mkdir(parents=True, exist_ok=True)
        # 关掉后台调度，测试里手动推进任务，结果确定
        (cls.cfg / "settings.json").write_text(
            json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
        cls.app = App(data_dir=cls.data, config_dir=cls.cfg)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.app))
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.t = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def req(self, path, body=None):
        r = urllib.request.Request(self.url + path, method="GET") if body is None \
            else urllib.request.Request(
                self.url + path,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=20) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if "json" in
                    resp.headers.get("Content-Type", "") else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    # ── 01 基础 ────────────────────────────────────────────────────
    def test_01_state_shape(self):
        code, j = self.req("/api/state")
        self.assertEqual(code, 200)
        self.assertTrue(j["ok"])
        self.assertEqual(len(j["models"]), 6)
        self.assertEqual(len(j["themes"]), 8)
        self.assertGreaterEqual(len(j["llm"]["styles"]), 12)
        self.assertEqual(len(j["llm"]["actions"]), 4)
        self.assertEqual(len(j["translation"]["providers"]), 7)
        self.assertEqual(len(j["decoderSchema"]), 13)
        self.assertGreaterEqual(len(j["sortFields"]), 6)
        self.assertEqual(j["queues"][0]["id"], "q_default")

    def test_02_static_files(self):
        for f in ("/", "/app.js", "/core.js", "/theme.js",
                  "/style.css", "/theme.css"):
            with urllib.request.urlopen(self.url + f, timeout=10) as r:
                self.assertEqual(r.status, 200, f)
                self.assertTrue(r.read())

    # ── 02 设置 ────────────────────────────────────────────────────
    def test_03_settings_masking(self):
        code, _ = self.req("/api/settings", {"settings": {"ai": {
            "active": "openai", "providers": {"openai": {
                "apiKey": "sk-REAL-123", "model": "gpt-4o-mini"}}}}})
        self.assertEqual(code, 200)
        _, j = self.req("/api/state")
        p = j["settings"]["ai"]["providers"]["openai"]
        self.assertEqual(p["apiKey"], "********")
        self.assertNotIn("sk-REAL-123", json.dumps(j))
        self.assertEqual(self.app.settings.data["ai"]["providers"]["openai"]["apiKey"],
                         "sk-REAL-123")
        # 掩码原样回传 → 真值保留
        self.req("/api/settings", {"settings": {"ai": {"providers": {
            "openai": {"apiKey": p["apiKey"], "model": "gpt-4o"}}}}})
        self.assertEqual(self.app.settings.data["ai"]["providers"]["openai"]["apiKey"],
                         "sk-REAL-123")
        self.assertEqual(self.app.settings.data["ai"]["providers"]["openai"]["model"],
                         "gpt-4o")

    def test_04_theme_persist(self):
        code, j = self.req("/api/settings", {"settings": {"theme": {
            "preset": "midnight", "mode": "dark", "accent": "#5b8cff",
            "accent2": "#a37bff", "font": 20}}})
        self.assertEqual(code, 200)
        self.assertEqual(j["settings"]["theme"]["font"], 20)
        t = json.loads((self.cfg / "settings.json").read_text(encoding="utf-8"))["theme"]
        self.assertEqual(t["preset"], "midnight")
        self.assertEqual(t["font"], 20)

    # ── 03 模型 ────────────────────────────────────────────────────
    def test_05_custom_model_crud(self):
        code, j = self.req("/api/models/add", {"model": {
            "id": "mine", "label": "我的 REST 反推", "adapter": "rest",
            "url": "http://127.0.0.1:9999/caption",
            "paramsSchema": [{"key": "foo", "type": "int", "label": "Foo",
                              "default": 3, "min": 1, "max": 9}]}})
        self.assertEqual(code, 200)
        self.assertEqual(j["model"]["supportsDecoder"], False)
        self.assertEqual(len(self.req("/api/state")[1]["models"]), 7)
        self.req("/api/models/update", {"id": "mine", "patch": {"label": "改过名"}})
        self.assertEqual(self.req("/api/models")[1]["models"][-1]["label"],
                         "改过名")
        self.req("/api/models/remove", {"id": "mine"})
        self.assertEqual(len(self.req("/api/models")[1]["models"]), 6)

    # ── 04 队列 ────────────────────────────────────────────────────
    def test_06_queue_crud(self):
        _, j = self.req("/api/queues/add", {"name": "高优先级", "batchSize": 8})
        qid = j["queue"]["id"]
        self.assertEqual(j["queue"]["batchSize"], 8)
        self.req("/api/queues/update", {"id": qid,
                                        "patch": {"status": "paused", "name": "改名"}})
        qs = self.req("/api/state")[1]["queues"]
        self.assertEqual(next(q for q in qs if q["id"] == qid)["status"], "paused")
        self.req("/api/queues/delete", {"id": qid})
        self.assertEqual(len(self.req("/api/state")[1]["queues"]), 1)

    # ── 05 文件扫描 ────────────────────────────────────────────────
    def test_07_scan_folder(self):
        d = self.base / "pics"
        d.mkdir(exist_ok=True)
        Image.new("RGB", (8, 8)).save(d / "a.png")
        (d / "note.txt").write_text("x", encoding="utf-8")
        code, j = self.req("/api/files/scan", {"path": str(d), "recursive": True})
        self.assertEqual(code, 200)
        self.assertEqual(j["total"], 1)
        self.assertEqual(j["files"][0]["name"], "a.png")
        code2, _ = self.req("/api/files/scan", {"path": str(d / "none")})
        self.assertEqual(code2, 400)

    # ── 06 任务全流程 ──────────────────────────────────────────────
    def test_08_task_full_flow(self):
        # 先加一个无需权重的演示模型
        self.req("/api/models/add", {"model": {
            "id": "demo-mock", "label": "演示模型", "adapter": "mock",
            "paramsSchema": [], "enabled": True}})
        imgs = [{"name": f"p{i}.png", "dataUrl": png_b64()} for i in range(3)]
        code, j = self.req("/api/tasks/add", {
            "queueId": "q_default", "name": "端到端任务", "modelId": "demo-mock",
            "batchSize": 2, "images": imgs,
            "params": {}, "decoder": {"strategy": "greedy"}})
        self.assertEqual(code, 200)
        tid = j["task"]["id"]
        self.assertEqual(j["task"]["total"], 3)
        self.assertEqual([i["batchIndex"] for i in j["task"]["items"]],
                         [0, 0, 1])
        self.app.engine._run_task(tid)      # 手动推进（后台调度已关）
        got = next(t for t in self.req("/api/state")[1]["tasks"]
                   if t["id"] == tid)
        self.assertEqual(got["status"], "completed")
        self.assertEqual(got["completed"], 3)
        self.assertEqual(got["progress"], 100)

    def test_09_history_and_full_record(self):
        code, h = self.req("/api/history?sortBy=finishedAt&desc=1")
        self.assertEqual(code, 200)
        self.assertEqual(h["total"], 3)
        r = h["items"][0]
        for k in ("text", "imagePath", "modelId", "modelName", "params",
                  "decoder", "batchIndex", "queueBatch", "addedAt",
                  "finishedAt", "peakVramMb", "elapsedMs"):
            self.assertIn(k, r)
        code, d = self.req("/api/history/item?taskId=" +
                           urllib.parse.quote(r["taskId"]) +
                           "&id=" + urllib.parse.quote(r["id"]))
        self.assertEqual(code, 200)
        self.assertIn("MOCK", d["item"]["text"])
        img = self.req("/api/image?path=" +
                       urllib.parse.quote(r["imagePath"]))
        self.assertEqual(img[0], 200)
        self.assertTrue(img[1].startswith(b"\x89PNG"))
        # 排序 / 筛选
        self.assertEqual(self.req("/api/history?sortBy=queueBatch&desc=0")[1]["total"], 3)
        self.assertEqual(self.req("/api/history?model=demo-mock")[1]["total"], 3)
        self.assertEqual(self.req("/api/history?model=nope")[1]["total"], 0)
        self.assertEqual(self.req("/api/history?keyword=MOCK")[1]["total"], 3)
        self.assertEqual(self.req("/api/history?limit=1")[1]["total"], 3)
        self.assertEqual(len(self.req("/api/history?limit=1")[1]["items"]), 1)

    def test_10_annotate_and_delete_record(self):
        h = self.req("/api/history")[1]
        r = h["items"][0]
        code, j = self.req("/api/history/annotate", {
            "taskId": r["taskId"], "id": r["id"], "kind": "translate",
            "label": "中译英", "text": "translated text", "provider": "Mock"})
        self.assertEqual(code, 200)
        self.assertEqual(len(j["item"]["derivatives"]), 1)
        # 删除一条
        self.req("/api/history/delete", {"taskId": r["taskId"], "id": r["id"]})
        self.assertEqual(self.req("/api/history")[1]["total"], 2)

    def test_11_task_controls(self):
        # 取消尚未执行的任务
        code, j = self.req("/api/tasks/add", {
            "queueId": "q_default", "name": "待取消", "modelId": "demo-mock",
            "batchSize": 1, "images": [{"name": "x.png", "dataUrl": png_b64()}]})
        tid = j["task"]["id"]
        self.assertTrue(self.req("/api/tasks/cancel", {"id": tid})[1]["ok"])
        self.assertTrue(self.req("/api/tasks/retry", {"id": tid})[1]["ok"])
        self.assertEqual(self.req("/api/tasks/delete", {"id": tid})[1]["ok"], True)
        self.assertIsNone(next((t for t in self.req("/api/state")[1]["tasks"]
                                if t["id"] == tid), None))

    # ── 07 后处理 ──────────────────────────────────────────────────
    def test_12_translate_via_mock(self):
        s = MockServer({"translatedText": "你好世界"}).start()
        try:
            self.req("/api/settings", {"settings": {"translate": {
                "active": "custom", "providers": {"custom": {
                    "url": s.url + "/t", "responsePath": "translatedText",
                    "type": "rest"}}}}})
            code, j = self.req("/api/translate", {"text": "hello world",
                                                  "source": "en", "target": "zh"})
            self.assertEqual(code, 200)
            self.assertEqual(j["text"], "你好世界")
            self.assertTrue(self.req("/api/translate/test",
                                     {"provider": "custom"})[1]["ok"])
        finally:
            s.stop()

    def test_13_ai_actions_and_style(self):
        s = MockServer({"choices": [{"message": {"content": "styled prompt"}}]}).start()
        try:
            self.req("/api/settings", {"settings": {"ai": {
                "active": "custom", "providers": {"custom": {
                    "type": "openai", "baseUrl": s.url + "/v1",
                    "model": "mock", "needKey": False}}}}})
            code, j = self.req("/api/ai", {"action": "expand", "text": "a cat"})
            self.assertEqual(code, 200)
            self.assertEqual(j["text"], "styled prompt")
            self.assertEqual(j["actionLabel"], "扩展")
            code, j2 = self.req("/api/ai", {"action": "style",
                                            "style": "flux", "text": "a cat"})
            self.assertIn("FLUX", j2["actionLabel"])
            self.assertIn("FLUX", s.last_body["messages"][-1]["content"])
            self.assertEqual(self.req("/api/styles")[1]["styles"][0]["family"],
                             "SD 系列")
            self.assertIn("原始反推结果", self.req("/api/ai/prompt",
                {"text": "x", "style": "qwen-image"})[1]["prompt"])
        finally:
            s.stop()

    # ── 08 诊断 ────────────────────────────────────────────────────
    def test_14_diagnostics_and_unload(self):
        code, j = self.req("/api/diagnostics")
        self.assertEqual(code, 200)
        self.assertIn("workers", j)
        self.assertIn("logs", j)
        self.assertIn("ok", self.req("/api/worker/unload",
                                     {"id": "demo-mock"})[1])

    def test_15_unknown_api_and_bad_body(self):
        self.assertEqual(self.req("/api/nope")[0], 404)
        self.assertEqual(self.req("/api/tasks/add", {"images": []})[0], 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

r"""任务队列引擎端到端：真实 worker 子进程 / batch / 管理 / 失败处理。

用两个 worker：
* 真实的 server/vision_worker.py 的 mock adapter（验证完整协议与 Pillow 图片读取）
* tests/echo_worker.py（验证模型参数与解码参数确实穿过进程边界）
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.engine import CaptionEngine
from server.models import DECODER_SCHEMA, ModelRegistry, schema_defaults
from server.store import Store

REAL_WORKER = ROOT / "server" / "vision_worker.py"
ECHO_WORKER = ROOT / "tests" / "echo_worker.py"


class EngineCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cfg = self.base / "config"
        self.data = self.base / "data"
        self.store = Store(self.data)
        self.reg = ModelRegistry(self.cfg / "models.json")
        self.reg.add({"id": "demo-mock", "label": "演示模型", "adapter": "mock",
                      "repoId": "", "enabled": True, "paramsSchema": [],
                      "params": {}, "decoder": schema_defaults(DECODER_SCHEMA),
                      "note": "测试"})
        self.imgs = []
        for i in range(5):
            p = self.base / f"pic{i}.png"
            Image.new("RGB", (64 + i, 48), (i * 30, 100, 200)).save(p)
            self.imgs.append({"name": p.name, "path": str(p)})
        self.engine = CaptionEngine(self.store, self.reg, worker_file=REAL_WORKER,
                                    settings={"loadTimeoutSec": 30,
                                              "inferTimeoutSec": 60})

    def tearDown(self):
        self.engine.stop()
        self.tmp.cleanup()

    def submit(self, n=5, bs=2, qid=None, name="任务A"):
        return self.engine.add_task(
            queue_id=qid or "q_default", name=name, model_id="demo-mock",
            images=self.imgs[:n], batch_size=bs,
            params={}, decoder={"strategy": "greedy"})

    # ── 核心流程 ──────────────────────────────────────────────────
    def test_batch_inference_and_full_records(self):
        t = self.submit(n=5, bs=2)
        self.assertEqual([i["batchIndex"] for i in t["items"]], [0, 0, 1, 1, 2])
        self.engine._run_task(t["id"])
        done = self.engine.get_task(t["id"])
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["completed"], 5)
        self.assertEqual(done["failed"], 0)
        self.assertEqual(done["progress"], 100)
        self.assertTrue(done["finishedAt"])
        h = self.store.history(sort_by="name", desc=False)
        self.assertEqual(h["total"], 5)
        for r in h["items"]:
            self.assertIn("MOCK demo-mock", r["text"])
            self.assertTrue(r["imagePath"])
            self.assertTrue((self.data / r["imagePath"]).is_file())
            self.assertEqual(r["modelId"], "demo-mock")
            self.assertEqual(r["taskName"], "任务A")
            self.assertEqual(r["queueBatch"], 1)
            self.assertEqual(r["batchSize"], 2)
            self.assertIn("params", r)
            self.assertIn("decoder", r)
            self.assertTrue(r["addedAt"] and r["finishedAt"])
        self.assertEqual(sorted(set(r["batchIndex"] for r in h["items"])),
                         [0, 1, 2])

    def test_single_image_task(self):
        t = self.submit(n=1, bs=4)
        self.engine._run_task(t["id"])
        self.assertEqual(self.store.history()["total"], 1)
        self.assertEqual(self.engine.get_task(t["id"])["completed"], 1)

    def test_worker_reused_across_tasks(self):
        self.engine._run_task(self.submit(n=2, bs=2, name="A")["id"])
        first = self.engine.workers["demo-mock"].proc
        self.engine._run_task(self.submit(n=2, bs=2, name="B")["id"])
        self.assertEqual(len(self.engine.workers), 1)
        self.assertIs(self.engine.workers["demo-mock"].proc, first)
        self.assertEqual(self.store.history()["total"], 4)

    def test_params_and_decoder_reach_worker(self):
        e2 = CaptionEngine(self.store, self.reg, worker_file=ECHO_WORKER)
        try:
            m = {"id": "echo", "adapter": "echo", "params": {}, "decoder": {}}
            w = e2._worker_for(m)
            r = w.request({"op": "infer_batch",
                           "paths": [self.imgs[0]["path"], self.imgs[1]["path"]],
                           "params": {"maxNewTokens": 777},
                           "decoder": {"strategy": "sample",
                                       "temperature": 0.42}})
            self.assertEqual(r["batch"], 2)
            self.assertIn("maxNewTokens=777", r["results"][0]["text"])
            self.assertIn("strategy=sample", r["results"][0]["text"])
            self.assertIn("temperature=0.42", r["results"][0]["text"])
            self.assertIn("ECHO 2/2", r["results"][1]["text"])
        finally:
            e2.stop()

    # ── 队列管理 ──────────────────────────────────────────────────
    def test_queue_crud_and_pause(self):
        q = self.engine.add_queue("高优先级", batch_size=8)
        self.assertEqual(q["batchSize"], 8)
        self.assertEqual(len(self.engine.queues), 2)
        u = self.engine.update_queue(q["id"], {"status": "paused",
                                               "batchSize": 99, "name": "改名"})
        self.assertEqual(u["status"], "paused")
        self.assertEqual(u["batchSize"], 64)   # 上限裁剪
        self.assertEqual(u["name"], "改名")
        self.assertIsNone(self.engine._next_task())  # 默认队列空；新队列暂停
        r = self.engine.delete_queue(q["id"])
        self.assertEqual(r["removed"], "改名")
        self.assertEqual(len(self.engine.queues), 1)
        with self.assertRaises(ValueError):
            self.engine.delete_queue("q_default")   # 至少保留一个队列

    def test_delete_queue_moves_tasks(self):
        q = self.engine.add_queue("Q2")
        t = self.submit(n=1, bs=1, qid=q["id"])
        r = self.engine.delete_queue(q["id"])
        self.assertEqual(r["moved"], 1)
        self.assertEqual(self.engine.get_task(t["id"])["queueId"], "q_default")

    def test_reorder(self):
        a = self.submit(n=1, bs=1, name="A")
        b = self.submit(n=1, bs=1, name="B")
        q = self.engine.queues[0]
        self.engine.reorder_queue(q["id"], [b["id"], a["id"]])
        self.assertEqual(q["taskIds"][0], b["id"])

    # ── 任务管理 ──────────────────────────────────────────────────
    def test_cancel_before_run(self):
        t = self.submit(n=3, bs=2)
        r = self.engine.cancel_task(t["id"])
        self.assertTrue(r["ok"])
        self.assertEqual(self.engine.get_task(t["id"])["status"], "canceled")
        self.assertIsNone(self.engine._next_task())

    def test_retry_failed_items(self):
        t = self.submit(n=2, bs=2)
        task = self.engine.get_task(t["id"])
        for it in task["items"]:
            it["status"] = "failed"
            it["error"] = "模拟失败"
        r = self.engine.retry_task(t["id"])
        self.assertTrue(r["ok"])
        self.assertEqual(r["retried"], 2)
        self.assertEqual(self.engine.get_task(t["id"])["status"], "queued")
        self.engine._run_task(t["id"])
        self.assertEqual(self.engine.get_task(t["id"])["completed"], 2)

    def test_delete_task_keeps_history(self):
        t = self.submit(n=2, bs=2)
        self.engine._run_task(t["id"])
        self.engine.delete_task(t["id"], with_history=False)
        self.assertIsNone(self.engine.get_task(t["id"]))
        self.assertEqual(self.store.history()["total"], 2)
        self.assertEqual(self.store.delete_task(t["id"]), 2)
        self.assertEqual(self.store.history()["total"], 0)

    def test_update_task_batch_size(self):
        t = self.submit(n=5, bs=2)
        self.engine.update_task(t["id"], {"batchSize": 3})
        self.assertEqual([i["batchIndex"] for i in
                          self.engine.get_task(t["id"])["items"]],
                         [0, 0, 0, 1, 1])

    def test_clear_completed(self):
        t = self.submit(n=1, bs=1)
        self.engine._run_task(t["id"])
        r = self.engine.clear_completed()
        self.assertEqual(r["removedTasks"], 1)
        self.assertEqual(len(self.engine.tasks), 0)

    # ── 失败处理 ──────────────────────────────────────────────────
    def test_load_failure_marks_task_failed(self):
        bad = self.base / "bad_worker.py"
        bad.write_text("import sys; sys.stdout.write('{\"ok\":false,\"error\":\"no deps\"}\\n'); "
                       "sys.stdout.flush()\n", encoding="utf-8")
        e2 = CaptionEngine(Store(self.base / "d2"), self.reg, worker_file=bad)
        try:
            t = e2.add_task(queue_id="q_default", name="坏任务",
                            model_id="demo-mock", images=self.imgs[:2],
                            batch_size=2)
            e2._run_task(t["id"])
            got = e2.get_task(t["id"])
            self.assertEqual(got["status"], "failed")
            self.assertIn("模型加载失败", got["note"])
        finally:
            e2.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

r"""持久化 / 历史排序筛选 / 删除 / 重启恢复 / 衍生文本。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.store import Store, now


def rec(i, *, model="m1", model_name="Model A", queue="q1", batch=1,
        finished="2026-01-01T10:00:00", created="2026-01-01T09:00:00",
        text="a cat", status="completed"):
    return {"id": f"i{i}", "taskId": "t1", "taskName": "任务1",
            "queueId": queue, "queueName": "默认队列", "queueBatch": batch,
            "batchIndex": 0, "name": f"img{i}.png", "imagePath": "",
            "status": status, "text": text, "raw": text, "tags": [],
            "rating": {}, "elapsedMs": 100 + i, "peakVramMb": 0,
            "modelId": model, "modelName": model_name, "adapter": "mock",
            "repoId": "", "params": {"maxNewTokens": 384},
            "decoder": {"strategy": "greedy"},
            "createdAt": created, "addedAt": created,
            "finishedAt": finished, "error": ""}


class StoreCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Store(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_upload(self):
        u = self.s.save_upload("u1", 'a/b:c.png', b"12345")
        self.assertEqual(u["size"], 5)
        self.assertEqual(u["name"], "abc.png")
        self.assertTrue(Path(u["path"]).is_file())

    def test_item_roundtrip_and_full_snapshot(self):
        r = rec(1)
        self.s.save_item("t1", r)
        got = self.s.get_item("t1", "i1")
        self.assertEqual(got["text"], "a cat")
        self.assertEqual(got["params"], {"maxNewTokens": 384})
        self.assertEqual(got["decoder"], {"strategy": "greedy"})
        self.assertEqual(got["queueBatch"], 1)
        self.assertIn("addedAt", got)
        self.assertIn("finishedAt", got)

    def test_copy_image_inside_records(self):
        u = self.s.save_upload("u1", "photo.png", b"\x89PNG\r\n")
        r = rec(1)
        r["imagePath"] = self.s.copy_image("t1", "i1", u["path"])
        self.assertTrue(r["imagePath"].startswith("records/t1/images/"))
        self.assertTrue((self.s.root / r["imagePath"]).is_file())
        self.s.save_item("t1", r)
        self.assertEqual(self.s.get_item("t1", "i1")["imagePath"],
                         r["imagePath"])

    def test_history_sort_all_fields(self):
        rows = [rec(1, model="m1", model_name="Alpha", batch=2,
                    finished="2026-01-03T10:00:00", created="2026-01-01T09:00:00"),
                rec(2, model="m2", model_name="Beta", batch=1,
                    finished="2026-01-02T10:00:00", created="2026-01-05T09:00:00"),
                rec(3, model="m1", model_name="Alpha", batch=3,
                    finished="2026-01-01T10:00:00", created="2026-01-03T09:00:00")]
        for r in rows:
            self.s.save_item("t1", r)
        h = self.s.history(sort_by="finishedAt", desc=True)
        self.assertEqual([x["id"] for x in h["items"]], ["i1", "i2", "i3"])
        h = self.s.history(sort_by="queueBatch", desc=False)
        self.assertEqual([x["queueBatch"] for x in h["items"]], [1, 2, 3])
        h = self.s.history(sort_by="createdAt", desc=True)
        self.assertEqual([x["id"] for x in h["items"]], ["i2", "i3", "i1"])
        h = self.s.history(sort_by="modelName", desc=False)
        self.assertEqual([x["modelName"] for x in h["items"]],
                         ["Alpha", "Alpha", "Beta"])
        h = self.s.history(sort_by="elapsedMs", desc=True)
        self.assertEqual([x["elapsedMs"] for x in h["items"]], [103, 102, 101])
        self.assertIn("fields", h)
        self.assertEqual(len(h["fields"]), 7)

    def test_history_filters(self):
        for r in [rec(1, model="m1", text="a cat", status="completed"),
                  rec(2, model="m2", text="a dog", status="failed"),
                  rec(3, model="m1", text="a bird", status="completed")]:
            self.s.save_item("t1", r)
        self.assertEqual(self.s.history(model="m1")["total"], 2)
        self.assertEqual(self.s.history(status="failed")["total"], 1)
        self.assertEqual(self.s.history(keyword="DOG")["total"], 1)
        self.assertEqual(self.s.history(keyword="img3")["total"], 1)
        self.assertEqual(self.s.history(queue="q1", limit=2)["total"], 3)
        self.assertEqual(len(self.s.history(queue="q1", limit=2)["items"]), 2)

    def test_delete_item_and_task(self):
        u = self.s.save_upload("u1", "p.png", b"123")
        r = rec(1)
        r["imagePath"] = self.s.copy_image("t1", "i1", u["path"])
        self.s.save_item("t1", r)
        self.s.save_item("t1", rec(2))
        self.assertTrue(self.s.delete_item("t1", "i1"))
        self.assertFalse((self.s.root / r["imagePath"]).exists())
        self.assertEqual(self.s.history()["total"], 1)
        self.assertEqual(self.s.delete_task("t1"), 1)
        self.assertEqual(self.s.history()["total"], 0)

    def test_stats(self):
        self.s.save_item("t1", rec(1, model="m1"))
        self.s.save_item("t1", rec(2, model="m1", status="failed"))
        st = self.s.stats()
        self.assertEqual(st["records"], 2)
        self.assertEqual(st["completed"], 1)
        self.assertEqual(st["failed"], 1)
        self.assertEqual(st["byModel"]["Model A"], 2)

    def test_state_restart_recovers_running(self):
        q = [{"id": "q1", "name": "Q", "status": "running",
              "batchSize": 4, "taskIds": ["t1"]}]
        t = [{"id": "t1", "queueId": "q1", "status": "running",
              "items": [{"id": "i1", "status": "running"},
                        {"id": "i2", "status": "pending"}]}]
        self.s.save_state(q, t)
        q2, t2 = Store(self.tmp.name).load_state()
        self.assertEqual(t2[0]["status"], "queued")
        self.assertEqual(t2[0]["items"][0]["status"], "pending")
        self.assertIn("服务重启", t2[0]["note"])

    def test_derivative(self):
        self.s.save_item("t1", rec(1))
        d = self.s.append_derivative("t1", "i1",
                                     {"kind": "translate", "label": "中译英",
                                      "text": "a cat", "provider": "MyMemory"})
        self.assertEqual(len(d["derivatives"]), 1)
        self.assertEqual(self.s.get_item("t1", "i1")["derivatives"][0]["kind"],
                         "translate")
        self.assertIsNone(self.s.append_derivative("t1", "nope", {}))

    def test_atomic_json_no_tmp_left(self):
        self.s.save_state([], [])
        self.assertFalse(list(self.s.state.glob("*.tmp")))
        self.assertTrue(json.loads(self.s.queues_file.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main(verbosity=2)

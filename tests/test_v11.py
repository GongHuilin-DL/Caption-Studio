r"""影境 Caption Studio · v1.1 逻辑缺陷专项回归。

覆盖用户实测的 5 个问题 + 全模块走查发现的隐藏 bug：
  1. 历史记录 4 个过滤条件改完不刷新界面
  2. Florence-2 fp16 权重 / float32 图像输入 dtype 冲突
  3. Qwen2.5-VL 与 4.44.2 主环境 / worker 复用 / 显存互斥
  4-5. JoyCaption NF4 缺 preprocessor_config.json、Beta One 被换成 NF4 权重
  6. 非整数倍 batch 的余数批
  7. 队列迁移 / 重排 / 取消 / 全失败状态 / 迟到结果 / 路径穿越 / 历史排序等

全部用本地 mock，不加载任何真实权重、不联网、不需要 torch / transformers。
"""
from __future__ import annotations

import json
import queue
import sys
import tempfile
import threading
import types
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import services, vision_worker as vw
from server.engine import CaptionEngine, Worker
from server.http_server import App, make_handler
from server.models import DECODER_SCHEMA, ModelRegistry, merge_runtime, schema_defaults, truthy, worker_fingerprint
from server.settings import Settings
from server.store import Store, safe_id
from tests._mock import MockServer
from http.server import ThreadingHTTPServer

REAL_WORKER = ROOT / "server" / "vision_worker.py"
APP_JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
WORKER_PY = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
MODELS_PY = (ROOT / "server" / "models.py").read_text(encoding="utf-8")


def png(path: Path, i: int = 0) -> Path:
    Image.new("RGB", (32 + i, 24), (i * 20 % 255, 100, 200)).save(path)
    return path


# ══════════════════════════════════════════════════════════════════
# 问题 1：历史过滤条件刷新
# ══════════════════════════════════════════════════════════════════
class TestHistoryRefresh(unittest.TestCase):
    def test_four_filters_bound_to_change(self):
        self.assertIn("'hSort', 'hModel', 'hQueue', 'hStatus'", APP_JS)
        self.assertIn("$(id).onchange = function () { refreshHistory(); };", APP_JS)

    def test_stale_responses_discarded(self):
        self.assertIn("var seq = ++S.histSeq", APP_JS)
        self.assertIn("if (seq !== S.histSeq) return j", APP_JS)

    def test_queue_filter_not_rebuilt_unconditionally(self):
        self.assertIn("S.histQueueSig", APP_JS)
        self.assertIn("if (sig === S.histQueueSig", APP_JS)
        # 重建后必须显式恢复选中值，否则查询参数里的 queue 会被悄悄清空
        self.assertIn("$('hQueue').value = cur", APP_JS)

    def test_poll_refreshes_when_record_count_changes(self):
        self.assertIn("before !== S.histRecords", APP_JS)
        self.assertIn("if (before >= 0 && before !== S.histRecords)", APP_JS)

    def test_summary_element_and_render(self):
        self.assertIn('id="historySummary"', INDEX_HTML)
        self.assertIn("$('historySummary').textContent", APP_JS)
        self.assertIn("S.histTotal = j.total || 0", APP_JS)

    def test_backend_echoes_applied_filters(self):
        with tempfile.TemporaryDirectory() as td:
            s = Store(Path(td))
            s.save_item("t1", {"id": "i1", "taskId": "t1", "taskName": "甲任务",
                               "modelId": "mA", "queueId": "q1", "status": "completed",
                               "text": "a cat", "name": "a.png", "finishedAt": "2026-01-02",
                               "createdAt": "2026-01-01", "queueBatch": 2, "elapsedMs": 12})
            s.save_item("t1", {"id": "i2", "taskId": "t1", "taskName": "乙任务",
                               "modelId": "mB", "queueId": "q2", "status": "failed",
                               "text": "a dog", "name": "b.png", "finishedAt": "2026-01-03",
                               "createdAt": "2026-01-01", "queueBatch": 10, "elapsedMs": 9})
            self.assertEqual(s.history(model="mA")["total"], 1)
            self.assertEqual(s.history(queue="q2")["total"], 1)
            self.assertEqual(s.history(status="failed")["total"], 1)
            self.assertEqual(s.history(keyword="甲任务")["total"], 1)
            self.assertEqual(s.history(keyword="a dog")["total"], 1)
            self.assertEqual(s.history(model="mA", status="failed")["total"], 0)


class TestHistoryHTTPFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.cfg = cls.base / "cfg"
        cls.data = cls.base / "data"
        cls.cfg.mkdir(parents=True)
        (cls.cfg / "settings.json").write_text(
            json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
        cls.store = Store(cls.data)
        for i, (m, st, q) in enumerate((("mA", "completed", "q1"),
                                        ("mA", "failed", "q1"),
                                        ("mB", "completed", "q2"))):
            cls.store.save_item("t1", {
                "id": f"i{i}", "taskId": "t1", "taskName": f"任务{i}",
                "modelId": m, "modelName": m, "queueId": q, "queueName": q,
                "status": st, "text": f"caption {i}", "name": f"p{i}.png",
                "finishedAt": f"2026-01-0{i+1}", "createdAt": "2026-01-01",
                "queueBatch": i + 1, "elapsedMs": 10 + i})
        cls.app = App(data_dir=cls.data, config_dir=cls.cfg)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.app))
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.th = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def get(self, path):
        import urllib.request
        import urllib.error
        try:
            with urllib.request.urlopen(self.url + path, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def post(self, path, body):
        import urllib.request
        import urllib.error
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_filters_echoed_and_effective(self):
        code, j = self.get("/api/history?model=mA&status=failed&sortBy=queueBatch&desc=0")
        self.assertEqual(code, 200)
        self.assertEqual(j["total"], 1)
        self.assertEqual(j["items"][0]["modelId"], "mA")
        self.assertEqual(j["filters"]["model"], "mA")
        self.assertEqual(j["filters"]["status"], "failed")
        self.assertEqual(j["filters"]["sortBy"], "queueBatch")
        self.assertFalse(j["filters"]["desc"])

    def test_bad_limit_does_not_500(self):
        self.assertEqual(self.get("/api/history?limit=abc")[0], 200)

    def test_settings_reset_syncs_engine(self):
        self.post("/api/settings", {"settings": {"engine": {
            "loadTimeoutSec": 123, "inferTimeoutSec": 456,
            "exclusiveWorker": False}}})
        self.assertEqual(self.app.engine.settings["loadTimeoutSec"], 123)
        self.post("/api/settings/reset", {})
        self.assertEqual(self.app.engine.settings["loadTimeoutSec"], 300)
        self.assertEqual(self.app.engine.settings["exclusiveWorker"], True)

    def test_path_traversal_rejected(self):
        self.assertEqual(self.get(
            "/api/history/item?taskId=..%2F..%2Fetc&id=i0")[0], 400)
        self.assertEqual(self.post("/api/history/delete", {
            "taskId": "..", "id": "../passwd"})[0], 400)
        self.assertEqual(self.get(
            "/api/task/record?taskId=..%2Fsettings")[0], 400)


# ══════════════════════════════════════════════════════════════════
# 问题 2：Florence dtype 冲突
# ══════════════════════════════════════════════════════════════════
class FakeTensor:
    def __init__(self, dtype, floating=True, device="cpu"):
        self.dtype, self._floating, self.device = dtype, floating, device

    def is_floating_point(self):
        return self._floating

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        return self


class FakeTorch(types.ModuleType):
    float16, bfloat16, float32 = "fp16", "bf16", "fp32"

    def is_tensor(self, v):
        return isinstance(v, FakeTensor)


class FakeModel:
    def __init__(self, dtype="fp16", device="cuda:0"):
        self.p = FakeTensor(dtype, False, device)

    def parameters(self):
        return iter([self.p])

    def eval(self):
        return self


class TestDtype(unittest.TestCase):
    def setUp(self):
        self.orig = sys.modules.get("torch")
        sys.modules["torch"] = FakeTorch("torch")

    def tearDown(self):
        if self.orig is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = self.orig

    def test_float_pixels_cast_to_model_dtype(self):
        inputs = {"pixel_values": FakeTensor("fp32"),
                  "input_ids": FakeTensor("int", floating=False),
                  "attention_mask": FakeTensor("int", floating=False),
                  "texts": ["a", "b"]}
        out = vw.to_model_inputs(FakeModel("fp16"), inputs)
        self.assertEqual(out["pixel_values"].dtype, "fp16")
        self.assertEqual(out["pixel_values"].device, "cuda:0")
        # 整型张量只搬设备，不能被 cast 成 fp16
        self.assertEqual(out["input_ids"].dtype, "int")
        self.assertEqual(out["attention_mask"].dtype, "int")
        self.assertEqual(out["texts"], ["a", "b"])

    def test_bf16_model(self):
        out = vw.to_model_inputs(FakeModel("bf16"),
                                 {"pixel_values": FakeTensor("fp32")})
        self.assertEqual(out["pixel_values"].dtype, "bf16")

    def test_fp32_model_keeps_float32(self):
        out = vw.to_model_inputs(FakeModel("fp32"),
                                 {"pixel_values": FakeTensor("fp32")})
        self.assertEqual(out["pixel_values"].dtype, "fp32")
        self.assertEqual(out["pixel_values"].device, "cuda:0")

    def test_all_three_inferers_use_normalizer(self):
        self.assertEqual(WORKER_PY.count("= to_model_inputs(model, inputs)"), 3)
        self.assertNotIn('inputs = {k: (v.to(model.device)', WORKER_PY)
        self.assertNotIn('inputs["pixel_values"].to(torch.bfloat16)', WORKER_PY)

    def test_decode_moved_to_cpu(self):
        self.assertIn("ids.detach().cpu()", WORKER_PY)   # Florence
        self.assertIn("].detach().cpu()", WORKER_PY)     # Qwen / Joy


# ══════════════════════════════════════════════════════════════════
# 问题 3：Qwen2.5-VL 版本 / worker 复用 / 显存互斥
# ══════════════════════════════════════════════════════════════════
class TestQwen25(unittest.TestCase):
    def test_version_pin_logic(self):
        self.assertTrue(vw.satisfies("4.44.2", "4.44.2"))
        self.assertFalse(vw.satisfies("4.49.0", "4.44.2"))
        self.assertTrue(vw.satisfies("4.49.0", ">=4.49"))
        self.assertTrue(vw.satisfies("4.56.1", ">=4.49"))
        self.assertFalse(vw.satisfies("4.44.2", ">=4.49"))
        self.assertTrue(vw.satisfies("4.51.0", ">=4.49,<4.52"))
        self.assertFalse(vw.satisfies("4.52.0", ">=4.49,<4.52"))

    def test_capability_fallback_restored(self):
        # v1.1.1：撤销硬门禁，恢复旧工程的能力探测回退
        self.assertNotIn("require_transformers(", WORKER_PY)
        self.assertIn("AutoModelForCausalLM as VL", WORKER_PY)
        self.assertIn("Qwen2_5_VLForConditionalGeneration as VL", WORKER_PY)
        self.assertIn("trust_remote_code=True", WORKER_PY)

    def test_registry_no_upper_cap(self):
        m = ModelRegistry().get("qwen3b")
        self.assertEqual(m["transformersPin"], "auto")
        self.assertIn("AWQ", m["note"])

    def test_error_is_actionable_chinese(self):
        e = ValueError("The checkpoint you are trying to load has model type "
                       "`qwen2_5_vl` but Transformers does not recognize this architecture.")
        s = vw.humanize_error(e)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertIn("AutoModelForCausalLM", s)
        self.assertIn("其余五个模型保持现状", s)
        self.assertIn("【影境诊断】", s)

    def test_worker_fingerprint_covers_startup_fields(self):
        m = ModelRegistry().get("qwen3b")
        a = worker_fingerprint(m)
        b = worker_fingerprint({**m, "repoId": "other/repo"})
        c = worker_fingerprint({**m, "python": "X:/env/python.exe"})
        d = worker_fingerprint({**m, "processorRepoId": "foo/bar"})
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, d)
        # params 是每次请求传入的，不应触发重启
        self.assertEqual(a, worker_fingerprint({**m, "params": {"maxNewTokens": 1}}))

    def test_worker_rebuilt_when_config_changes(self):
        with tempfile.TemporaryDirectory() as td:
            e = CaptionEngine(Store(Path(td)), ModelRegistry(),
                              worker_file=REAL_WORKER)
            try:
                m = ModelRegistry().get("qwen3b")
                w1 = e._worker_for(m)
                w2 = e._worker_for(m)
                self.assertIs(w1, w2)
                m2 = {**m, "revision": "new-rev"}
                w3 = e._worker_for(m2)
                self.assertIsNot(w3, w1)
            finally:
                e.stop()

    def test_exclusive_worker_unloads_other_heavy_model(self):
        with tempfile.TemporaryDirectory() as td:
            e = CaptionEngine(Store(Path(td)), ModelRegistry(),
                              worker_file=REAL_WORKER,
                              settings={"exclusiveWorker": True})
            try:
                m1 = ModelRegistry().get("florence")
                m2 = ModelRegistry().get("qwen3b")
                e._worker_for(m1)
                self.assertIn("florence", e.workers)
                e._worker_for(m2)
                self.assertNotIn("florence", e.workers)
                self.assertIn("qwen3b", e.workers)
            finally:
                e.stop()

    def test_reader_pinned_to_its_own_queue(self):
        w = Worker(ModelRegistry().get("qwen3b"), REAL_WORKER)
        old_q = w._q
        new_q = queue.Queue()

        def lines():
            yield '{"ok":true,"ready":true}\n'
            w._q = new_q       # 运行期间「重启」换了队列，旧线程不能写进去
            yield '{"ok":true,"loaded":true}\n'

        w.proc = types.SimpleNamespace(stdout=lines())
        t = threading.Thread(target=w._reader)
        t.start()
        t.join(timeout=3)
        self.assertFalse(t.is_alive())
        self.assertGreaterEqual(old_q.qsize(), 3)   # ready + loaded + EOF
        self.assertEqual(new_q.qsize(), 0)


# ══════════════════════════════════════════════════════════════════
# 问题 4/5：JoyCaption processor 分离 / 不再偷换权重
# ══════════════════════════════════════════════════════════════════
class TestJoy(unittest.TestCase):
    def setUp(self):
        self.orig = {k: sys.modules.get(k) for k in
                     ("torch", "transformers", "bitsandbytes")}

    def tearDown(self):
        for k, v in self.orig.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        vw.MODEL = {}
        vw.STATE = {"loaded": False}

    def test_candidates_prefer_original_repos(self):
        m = ModelRegistry().get("joy-nf4")
        c = vw.joy_processor_candidates(m)
        self.assertEqual(c[0], "fancyfeast/llama-joycaption-alpha-two-hf-llava")
        self.assertIn(m["repoId"], c)      # 也保留所选仓作为候选
        self.assertEqual(len(c), len(set(c)))

    def test_no_silent_weight_swap(self):
        self.assertNotIn("repo = alts[0]", WORKER_PY)
        self.assertIn("altModelIds 只是备用仓库提示", WORKER_PY)
        self.assertIn("processorRepoId", MODELS_PY)
        self.assertIn("processorFallbackIds", MODELS_PY)

    def test_processor_error_is_actionable(self):
        e = OSError("H:\\whisper-models\\hub\\models--John6666--x\\snapshots\\abc "
                    "does not appear to have a file named preprocessor_config.json.")
        s = vw.humanize_error(e)
        self.assertIn("preprocessor_config.json", s)
        self.assertIn("hf download", s)
        self.assertIn("原版仓库", s)

    def _fake_transformers(self, processor_ok_repo):
        calls = {"processor": [], "model": []}

        class AutoProcessor:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls["processor"].append(target)
                if target != processor_ok_repo:
                    raise OSError("does not appear to have a file named "
                                  "preprocessor_config.json")
                return "PROCESSOR"

        class Llava:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls["model"].append(target)
                return FakeModel("bf16")

        class BitsAndBytesConfig:
            def __init__(self, **kw):
                self.kw = kw

        mod = types.ModuleType("transformers")
        mod.AutoProcessor = AutoProcessor
        mod.LlavaForConditionalGeneration = Llava
        mod.BitsAndBytesConfig = BitsAndBytesConfig
        mod.__version__ = "4.51.0"
        sys.modules["transformers"] = mod
        sys.modules["bitsandbytes"] = types.ModuleType("bitsandbytes")
        sys.modules["torch"] = FakeTorch("torch")
        return calls

    def _run_load(self, mid, calls):
        vw.MODEL = ModelRegistry().get(mid)
        vw.STATE = {"loaded": False}
        with mock.patch.object(vw, "fp_kwargs", return_value={}), \
             mock.patch.object(vw, "resolve_local_dir",
                               side_effect=lambda repo, required=(),
                               require_weights=False: (
                                   "/fake/weights" if require_weights else
                                   ("/fake/alpha" if "alpha-two" in repo else "")
                               )):
            vw.load_joy()
        return calls

    def test_nf4_processor_falls_back_but_weights_stay_nf4(self):
        calls = self._fake_transformers("/fake/alpha")
        self._run_load("joy-nf4", calls)
        self.assertEqual(calls["processor"][-1], "/fake/alpha")
        self.assertEqual(calls["model"], ["/fake/weights"])
        self.assertEqual(vw.STATE["model_id"],
                         "John6666/llama-joycaption-alpha-two-hf-llava-nf4")
        self.assertIn("alpha-two", vw.STATE["processorRepoId"])

    def test_beta_one_never_becomes_nf4(self):
        calls = self._fake_transformers("/fake/alpha")
        self._run_load("joy", calls)
        self.assertEqual(vw.STATE["model_id"],
                         "fancyfeast/llama-joycaption-beta-one-hf-llava")
        self.assertEqual(calls["model"], ["/fake/weights"])

    def test_missing_bitsandbytes_fails_loudly(self):
        self._fake_transformers("/fake/alpha")
        sys.modules.pop("bitsandbytes", None)
        sys.modules["bitsandbytes"] = None       # import 会抛 ImportError
        vw.MODEL = ModelRegistry().get("joy-nf4")
        with self.assertRaises(RuntimeError) as cm:
            vw.load_joy()
        self.assertIn("bitsandbytes", str(cm.exception))
        self.assertIn("不会自动替换", str(cm.exception))


# ══════════════════════════════════════════════════════════════════
# 问题 6：非整数倍 batch + 引擎状态机
# ══════════════════════════════════════════════════════════════════
class EngineBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.store = Store(self.base / "data")
        self.reg = ModelRegistry(self.base / "cfg" / "models.json")
        self.reg.add({"id": "demo-mock", "label": "演示", "adapter": "mock",
                      "repoId": "", "enabled": True, "paramsSchema": [],
                      "params": {}, "decoder": schema_defaults(DECODER_SCHEMA)})
        self.imgs = []
        for i in range(8):
            p = self.base / f"p{i}.png"
            png(p, i)
            self.imgs.append({"name": p.name, "path": str(p)})
        self.engine = CaptionEngine(self.store, self.reg,
                                    worker_file=REAL_WORKER,
                                    settings={"loadTimeoutSec": 30,
                                              "inferTimeoutSec": 60,
                                              "exclusiveWorker": True})

    def tearDown(self):
        self.engine.stop()
        self.tmp.cleanup()

    def submit(self, n, bs, **kw):
        return self.engine.add_task(
            queue_id="q_default", name=kw.get("name", "任务"),
            model_id="demo-mock", images=self.imgs[:n], batch_size=bs)


class TestRemainderBatch(EngineBase):
    def test_all_remainder_combinations_complete(self):
        for n in (1, 2, 3, 4, 5, 7):
            for bs in (1, 2, 3, 4):
                t = self.submit(n, bs, name=f"n{n}-bs{bs}")
                idx = [i["batchIndex"] for i in t["items"]]
                self.assertEqual(idx, [i // bs for i in range(n)], (n, bs))
                self.engine._run_task(t["id"])
                done = self.engine.get_task(t["id"])
                self.assertEqual(done["status"], "completed", (n, bs))
                self.assertEqual(done["completed"], n, (n, bs))
                self.assertEqual(done["failed"], 0, (n, bs))
                self.assertEqual(done["progress"], 100, (n, bs))
        self.assertEqual(self.store.history(limit=0)["total"],
                         sum((1, 2, 3, 4, 5, 7)) * 4)

    def test_last_batch_keeps_exact_remainder_records(self):
        t = self.submit(5, 2)
        self.engine._run_task(t["id"])
        rows = self.store.history(sort_by="batchIndex", desc=False)["items"]
        self.assertEqual(sorted(r["batchIndex"] for r in rows), [0, 0, 1, 1, 2])
        last = [r for r in rows if r["batchIndex"] == 2]
        self.assertEqual(len(last), 1)
        self.assertIn("MOCK", last[0]["text"])
        self.assertTrue(last[0]["imagePath"])


class TestEngineStateMachine(EngineBase):
    def test_delete_queue_appends_migrated_task_ids(self):
        q = self.engine.add_queue("Q2")
        t = self.submit(1, 1)
        self.engine.update_queue(q["id"], {"status": "paused"})
        # 把任务挂到 Q2 后删除 Q2，应迁移回默认队列并可被调度
        self.engine.tasks[0]["queueId"] = q["id"]
        q["taskIds"].append(t["id"])
        self.engine.queues[0]["taskIds"] = []
        self.engine.delete_queue(q["id"])
        self.assertIn(t["id"], self.engine.queues[0]["taskIds"])
        self.assertIsNotNone(self.engine._next_task())

    def test_reorder_rejects_foreign_task_ids(self):
        t = self.submit(1, 1)
        self.engine.reorder_queue("q_default", ["FOREIGN", t["id"]])
        self.assertEqual(self.engine.queues[0]["taskIds"], [t["id"]])

    def test_invalid_status_rejected(self):
        t = self.submit(1, 1)
        with self.assertRaises(ValueError):
            self.engine.update_task(t["id"], {"status": "whatever"})

    def test_queue_batch_never_repeats_after_delete(self):
        a = self.submit(1, 1)
        b = self.submit(1, 1)
        self.assertEqual((a["queueBatch"], b["queueBatch"]), (1, 2))
        self.engine.delete_task(a["id"])
        c = self.submit(1, 1)
        self.assertEqual(c["queueBatch"], 3)

    def test_cancel_marks_running_items_and_counts(self):
        t = self.submit(3, 2)
        task = self.engine.get_task(t["id"])
        task["status"] = "running"
        task["items"][0]["status"] = "completed"
        task["items"][1]["status"] = "running"
        self.engine.cancel_task(t["id"])
        got = self.engine.get_task(t["id"])
        self.assertEqual([x["status"] for x in got["items"]],
                         ["completed", "canceled", "canceled"])
        self.assertEqual(got["completed"], 1)
        self.assertEqual(got["progress"], 100)

    def test_late_result_cannot_revive_canceled_task(self):
        t = self.submit(1, 1)
        task = self.engine.get_task(t["id"])
        it = task["items"][0]
        task["status"] = "canceled"
        it["status"] = "canceled"
        self.engine._finish_item(t["id"], it, ok=True,
                                 result={"text": "迟到的结果", "raw": ""})
        self.assertEqual(it["status"], "canceled")
        self.assertEqual(self.store.history()["total"], 0)

    def test_all_failed_task_is_marked_failed(self):
        bad = self.base / "fail_worker.py"
        bad.write_text(
            "import sys, json\n"
            "sys.stdout.write(json.dumps({'ok':True,'ready':True})+chr(10))\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    r=json.loads(line)\n"
            "    if r.get('op')=='load': print(json.dumps({'ok':True,'loaded':True}),flush=True)\n"
            "    elif r.get('op')=='infer_batch': print(json.dumps({'ok':False,'error':'boom'}),flush=True)\n"
            "    elif r.get('op')=='unload': print(json.dumps({'ok':True}),flush=True); break\n",
            encoding="utf-8")
        e2 = CaptionEngine(self.store, self.reg, worker_file=bad,
                           settings={"loadTimeoutSec": 30, "inferTimeoutSec": 30})
        try:
            t = e2.add_task(queue_id="q_default", name="全失败",
                            model_id="demo-mock", images=self.imgs[:2],
                            batch_size=2)
            e2._run_task(t["id"])
            got = e2.get_task(t["id"])
            self.assertEqual(got["status"], "failed")
            self.assertEqual(got["completed"], 0)
            self.assertEqual(got["failed"], 2)
            self.assertEqual(got["progress"], 100)
            self.assertEqual(self.store.history(status="failed")["total"], 2)
        finally:
            e2.stop()

    def test_load_failure_counts_progress(self):
        bad = self.base / "bad_worker.py"
        bad.write_text("import sys; sys.stdout.write('{\"ok\":false,\"error\":\"no deps\"}\\n'); "
                       "sys.stdout.flush()\n", encoding="utf-8")
        e2 = CaptionEngine(self.store, self.reg, worker_file=bad)
        try:
            t = e2.add_task(queue_id="q_default", name="加载失败",
                            model_id="demo-mock", images=self.imgs[:3],
                            batch_size=2)
            e2._run_task(t["id"])
            got = e2.get_task(t["id"])
            self.assertEqual(got["status"], "failed")
            self.assertEqual(got["failed"], 3)
            self.assertEqual(got["progress"], 100)
            self.assertIn("模型加载失败", got["note"])
        finally:
            e2.stop()

    def test_stale_running_task_recovered(self):
        t = self.submit(1, 1)
        task = self.engine.get_task(t["id"])
        task["status"] = "running"
        task["startedAt"] = "2000-01-01T00:00:00"
        task["items"][0]["status"] = "running"
        self.engine._recover_stale()
        self.assertEqual(task["status"], "queued")
        self.assertEqual(task["items"][0]["status"], "pending")


# ══════════════════════════════════════════════════════════════════
# 其它模块：存储 / 设置 / 翻译 / 权重快照
# ══════════════════════════════════════════════════════════════════
class TestStoreBugs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Store(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_safe_id(self):
        self.assertEqual(safe_id("t_abc-1.2"), "t_abc-1.2")
        for bad in ("../etc", "a/b", r"a\b", "", "..", "a b"):
            with self.assertRaises(ValueError):
                safe_id(bad)

    def test_numeric_sort_not_lexicographic(self):
        for i, ms in enumerate((9, 10, 100, 2)):
            self.s.save_item("t1", {"id": f"i{i}", "taskId": "t1",
                                    "elapsedMs": ms, "queueBatch": ms,
                                    "name": f"p{i}.png", "status": "completed",
                                    "finishedAt": "2026-01-01"})
        self.assertEqual([r["elapsedMs"] for r in
                          self.s.history(sort_by="elapsedMs", desc=False)["items"]],
                         [2, 9, 10, 100])

    def test_mixed_types_never_crash_sort(self):
        rows = [{"id": "a", "elapsedMs": 5}, {"id": "b", "elapsedMs": None},
                {"id": "c", "elapsedMs": "12"}, {"id": "d"}]
        for r in rows:
            self.s.save_item("t1", {"taskId": "t1", "name": "p.png",
                                    "status": "completed", **r})
        h = self.s.history(sort_by="elapsedMs", desc=True)
        self.assertEqual(h["total"], 4)
        self.assertEqual(len(h["items"]), 4)

    def test_keyword_matches_task_name_and_error(self):
        self.s.save_item("t1", {"id": "i1", "taskId": "t1", "taskName": "春节特辑",
                                "name": "p.png", "text": "", "error": "超时",
                                "status": "failed", "finishedAt": "2026-01-01"})
        self.assertEqual(self.s.history(keyword="春节")["total"], 1)
        self.assertEqual(self.s.history(keyword="超时")["total"], 1)


class TestSettingsBugs(unittest.TestCase):
    def test_invalid_numbers_do_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            s = Settings(Path(td))
            s.save({"theme": {"font": "abc", "accent": "red"},
                    "engine": {"defaultBatchSize": "oops",
                               "loadTimeoutSec": "x", "inferTimeoutSec": None}})
            self.assertEqual(s.data["theme"]["font"], 17)
            self.assertEqual(s.data["engine"]["defaultBatchSize"], 4)
            self.assertEqual(s.data["engine"]["loadTimeoutSec"], 300)
            self.assertEqual(s.data["engine"]["inferTimeoutSec"], 900)


class TestServiceBugs(unittest.TestCase):
    def test_bool_string_parsing(self):
        self.assertFalse(truthy("false"))
        self.assertFalse(truthy("False"))
        self.assertFalse(truthy("0"))
        self.assertTrue(truthy("true"))
        self.assertTrue(truthy("1"))
        m = ModelRegistry().get("qwen3b")
        out = merge_runtime(m, {"chinese": "false", "localFilesOnly": "0"}, {})
        self.assertFalse(out["params"]["chinese"])
        self.assertFalse(out["params"]["localFilesOnly"])

    def test_baidu_accepts_appid_plus_secret(self):
        s = MockServer({"trans_result": [{"src": "hello", "dst": "你好"}]}).start()
        try:
            cfg = {"type": "baidu", "url": s.url + "/t", "appid": "id",
                   "secret": "sec", "needKey": True, "timeoutSec": 5}
            self.assertEqual(services.translate("hello", "en", "zh", cfg)["text"],
                             "你好")
            self.assertNotIn("apiKey", cfg)
        finally:
            s.stop()

    def test_youdao_accepts_appid_plus_secret(self):
        s = MockServer({"errorCode": "0", "translation": ["你好"]}).start()
        try:
            cfg = {"type": "youdao", "url": s.url + "/api", "appid": "id",
                   "secret": "sec", "needKey": True, "timeoutSec": 5}
            self.assertEqual(services.translate("hello", "en", "zh", cfg)["text"],
                             "你好")
        finally:
            s.stop()

    def test_deepl_omits_source_lang_auto(self):
        s = MockServer({"translations": [{"text": "Hallo"}]}).start()
        try:
            services.translate("hello", "auto", "de", {
                "type": "deepl_free", "url": s.url + "/v2/translate",
                "apiKey": "k", "timeoutSec": 5})
            body = urllib.parse.parse_qs(str(s.last_body))
            self.assertNotIn("source_lang", body)
            self.assertEqual(body["target_lang"], ["DE"])
        finally:
            s.stop()

    def test_google_free_empty_response_is_service_error(self):
        s = MockServer({}).start()
        try:
            with self.assertRaises(services.ServiceError):
                services.translate("hello", "en", "zh", {
                    "type": "google_free", "url": s.url + "/s", "timeoutSec": 5})
        finally:
            s.stop()


class TestEnvCheck(unittest.TestCase):
    def test_probe_script_is_valid_python(self):
        sys.path.insert(0, str(ROOT))
        from tools.check_env import PROBE
        compile(PROBE, "<probe>", "exec")

    def test_probe_does_not_assert_version(self):
        # v1.1.1 起不做断言；v1.1.2 起会探测原生架构类是否存在
        sys.path.insert(0, str(ROOT))
        from tools.check_env import PROBE
        self.assertNotIn("assert ", PROBE)
        self.assertIn("Qwen2_5_VLForConditionalGeneration", PROBE)
        self.assertIn("bitsandbytes", PROBE)

    def test_pip_hint_is_shell_safe(self):
        from server.models import ADAPTER_DEPS
        for adapter, deps in ADAPTER_DEPS.items():
            if "transformers>=" in deps:
                self.assertIn('"transformers>=', deps, adapter)
        self.assertNotIn("(", ADAPTER_DEPS["qwen25vl"])
        self.assertIn("bitsandbytes", ADAPTER_DEPS["joy"])


class TestWeightSnapshot(unittest.TestCase):
    def test_metadata_only_snapshot_is_not_weights(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "models--org--repo" / "snapshots" / "abc"
            (d / "items").mkdir(parents=True)
            (d / "config.json").write_text("{}", encoding="utf-8")
            (d / "model.safetensors").write_bytes(b"x" * 100)  # LFS 指针大小
            self.assertFalse(vw.snapshot_has_weights(d))
            big = d / "real.safetensors"
            big.write_bytes(b"0" * (1024 * 1024 + 1))
            self.assertTrue(vw.snapshot_has_weights(d))

    def test_resolve_skips_incomplete_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snap = root / "models--org--repo" / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"x" * 64)
            orig = vw.CACHE_ROOTS
            vw.CACHE_ROOTS = [root]
            try:
                self.assertEqual(vw.resolve_local_dir(
                    "org/repo", ("config.json",), require_weights=True), "")
                (snap / "real.bin").write_bytes(b"0" * (1024 * 1024 + 1))
                self.assertEqual(vw.resolve_local_dir(
                    "org/repo", ("config.json",), require_weights=True), str(snap))
            finally:
                vw.CACHE_ROOTS = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)

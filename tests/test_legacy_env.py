r"""影境 Caption Studio · v1.1.2 专项回归。

背景：用户沿用旧工程 v5.3.5「跑通全部模型」的环境，影境却报
  qwen3b: qwen2_5_vl 架构未识别
  joy   : 缺 bitsandbytes
查明根因是旧工程 _resolve_python() 在 python="auto" 时会按名字主动找
envs/qwen25、envs/joy、envs/wd14，而影境只回退到启动 app.py 的解释器。

本测试全部用临时目录 / 假 transformers，不联网、不加载真实权重。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import vision_worker as vw
from server.engine import LEGACY_ENV_NAMES, Worker
from server.http_server import App, make_handler
from server.models import ModelRegistry
from tools.check_env import PROBE, REQUIRED, evaluate

WF = ROOT / "server" / "vision_worker.py"
WORKER_PY = WF.read_text(encoding="utf-8")

ENV_KEYS = (
    "CAPTION_QWEN3B_PYTHON", "PA_VISION_QWEN3B_PYTHON",
    "CAPTION_JOY_PYTHON", "PA_VISION_JOY_PYTHON",
    "CAPTION_JOY_NF4_PYTHON", "PA_VISION_JOY_NF4_PYTHON",
    "CAPTION_WD14_PYTHON", "PA_VISION_WD14_PYTHON",
    "CAPTION_VISION_PYTHON", "PA_VISION_PYTHON",
    "CAPTION_MODELS_DIR", "PA_VISION_MODELS_DIR",
    "MODELS_DIR", "PA_VISION_MODELS_ROOT", "CONDA_PREFIX",
)


def clean_env(extra: dict | None = None):
    """清空所有会影响解释器解析的变量，只保留 extra。"""
    keep = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    keep.update(extra or {})
    return mock.patch.dict(os.environ, keep, clear=True)


def fake_python(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return str(path)


class TestLegacyEnvNames(unittest.TestCase):
    def test_mapping_matches_prompt_atelier(self):
        # 旧工程 _ENV_NAMES = {"joy":"joy","qwen3b":"qwen25","wd14":"wd14"}
        self.assertEqual(LEGACY_ENV_NAMES["qwen3b"], "qwen25")
        self.assertEqual(LEGACY_ENV_NAMES["joy"], "joy")
        self.assertEqual(LEGACY_ENV_NAMES["joy-nf4"], "joy")
        self.assertEqual(LEGACY_ENV_NAMES["wd14"], "wd14")
        self.assertNotIn("florence", LEGACY_ENV_NAMES)
        self.assertNotIn("qwen", LEGACY_ENV_NAMES)


class TestResolvePython(unittest.TestCase):
    def setUp(self):
        self.reg = ModelRegistry()

    def test_explicit_config_wins(self):
        w = Worker({**self.reg.get("qwen3b"), "python": "X:/mine/python.exe"}, WF)
        with clean_env():
            self.assertEqual(w.resolve_python(),
                             ("X:/mine/python.exe", "模型配置里显式指定"))

    def test_caption_var_and_legacy_pa_var(self):
        with tempfile.TemporaryDirectory() as td:
            a = fake_python(Path(td) / "a" / "python.exe")
            b = fake_python(Path(td) / "b" / "python.exe")
            w = Worker(self.reg.get("qwen3b"), WF)
            with clean_env({"CAPTION_QWEN3B_PYTHON": a}):
                self.assertEqual(w.resolve_python()[0], a)
                self.assertIn("CAPTION_QWEN3B_PYTHON", w.resolve_python()[1])
            with clean_env({"PA_VISION_QWEN3B_PYTHON": b}):
                self.assertEqual(w.resolve_python()[0], b)
                self.assertIn("PA_VISION_QWEN3B_PYTHON", w.resolve_python()[1])
            # CAPTION_* 优先于旧工程同名变量
            with clean_env({"CAPTION_QWEN3B_PYTHON": a,
                            "PA_VISION_QWEN3B_PYTHON": b}):
                self.assertEqual(w.resolve_python()[0], a)

    def test_generic_var(self):
        with tempfile.TemporaryDirectory() as td:
            p = fake_python(Path(td) / "common" / "python.exe")
            w = Worker(self.reg.get("qwen3b"), WF)
            with clean_env({"CAPTION_VISION_PYTHON": p}):
                self.assertEqual(w.resolve_python()[0], p)
            with clean_env({"PA_VISION_PYTHON": p}):
                self.assertEqual(w.resolve_python()[0], p)

    def test_legacy_named_env_auto_discovered(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py = fake_python(root / "envs" / "qwen25" / "python.exe")
            w = Worker(self.reg.get("qwen3b"), WF)
            with clean_env({"CAPTION_MODELS_DIR": str(root)}):
                got, why = w.resolve_python()
            self.assertEqual(got, py)
            self.assertIn("qwen25", why)
            self.assertIn("旧工程同名 env", why)

    def test_pa_vision_models_dir_also_works(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py = fake_python(root / "envs" / "joy" / "python.exe")
            w = Worker(self.reg.get("joy-nf4"), WF)
            with clean_env({"PA_VISION_MODELS_DIR": str(root)}):
                got, why = w.resolve_python()
            self.assertEqual(got, py)
            self.assertIn("joy", why)

    def test_bin_python_variant(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py = fake_python(root / "envs" / "wd14" / "bin" / "python")
            w = Worker(self.reg.get("wd14"), WF)
            with clean_env({"CAPTION_MODELS_DIR": str(root)}):
                self.assertEqual(w.resolve_python()[0], py)

    def test_florence_has_no_named_env(self):
        w = Worker(self.reg.get("florence"), WF)
        with clean_env():
            with mock.patch.object(Worker, "_legacy_env_candidates",
                                   return_value=iter([])):
                _, why = w.resolve_python()
        self.assertIn("回退", why)

    def test_falls_back_to_sys_executable_with_clear_reason(self):
        w = Worker(self.reg.get("qwen3b"), WF)
        with clean_env():
            with mock.patch.object(Worker, "_legacy_env_candidates",
                                   return_value=iter([])):
                got, why = w.resolve_python()
        self.assertEqual(got, sys.executable)
        self.assertIn("回退", why)
        self.assertIn("app.py", why)

    def test_mock_rest_fixed_to_main_interpreter(self):
        for adapter in ("mock", "rest"):
            w = Worker({"id": "x", "adapter": adapter, "python": "auto"}, WF)
            with clean_env({"CAPTION_VISION_PYTHON": "Z:/nope.exe"}):
                self.assertEqual(w.resolve_python()[0], sys.executable)

    def test_nonexistent_env_var_is_skipped(self):
        w = Worker(self.reg.get("qwen3b"), WF)
        with clean_env({"CAPTION_QWEN3B_PYTHON": "Z:/does-not-exist.exe"}):
            with mock.patch.object(Worker, "_legacy_env_candidates",
                                   return_value=iter([])):
                self.assertEqual(w.resolve_python()[0], sys.executable)

    def test_fingerprint_changes_when_python_changes(self):
        """引擎把解析后的解释器纳入指纹 → 换 env 自动重建 worker。"""
        from server.engine import CaptionEngine
        from server.store import Store
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            a = fake_python(base / "a" / "python.exe")
            b = fake_python(base / "b" / "python.exe")
            e = CaptionEngine(Store(base / "data"), ModelRegistry(),
                              worker_file=WF, settings={"autoStart": False})
            try:
                m = ModelRegistry().get("qwen3b")
                with clean_env({"CAPTION_QWEN3B_PYTHON": a}):
                    w1 = e._worker_for(m)
                with clean_env({"CAPTION_QWEN3B_PYTHON": a}):
                    self.assertIs(e._worker_for(m), w1)
                with clean_env({"CAPTION_QWEN3B_PYTHON": b}):
                    w2 = e._worker_for(m)
                self.assertIsNot(w2, w1)
            finally:
                e.stop()


class TestStateExposesResolvedPython(unittest.TestCase):
    def test_state_returns_resolved_and_source(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg, data = base / "cfg", base / "data"
            cfg.mkdir(parents=True)
            (cfg / "settings.json").write_text(
                json.dumps({"engine": {"autoStart": False}}), encoding="utf-8")
            app = App(data_dir=data, config_dir=cfg)
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                with clean_env():
                    with urllib.request.urlopen(url + "/api/state", timeout=10) as r:
                        j = json.loads(r.read().decode("utf-8"))
                ms = {m["id"]: m for m in j["models"]}
                self.assertTrue(ms["qwen3b"]["pythonResolved"])
                self.assertTrue(ms["qwen3b"]["pythonSource"])
                self.assertTrue(ms["joy"]["pythonResolved"])
                self.assertIn("python", ms["qwen3b"])
            finally:
                app.shutdown()
                httpd.shutdown()
                httpd.server_close()


class FakeTorch(types.ModuleType):
    bfloat16 = "bf16"


def fake_transformers(*, native=False, llava=True):
    mod = types.ModuleType("transformers")
    mod.__version__ = "4.48.3"
    calls = {"processor": 0, "model": [], "kw": []}

    class AutoProcessor:
        @classmethod
        def from_pretrained(cls, target, **kw):
            calls["processor"] += 1
            return "PROC"

    class AutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, target, **kw):
            calls["model"].append("AutoModelForCausalLM")
            calls["kw"].append(dict(kw))
            return types.SimpleNamespace(eval=lambda: "MODEL")

    mod.AutoProcessor = AutoProcessor
    mod.AutoModelForCausalLM = AutoModelForCausalLM
    if llava:
        class LlavaForConditionalGeneration:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls["model"].append("LlavaForConditionalGeneration")
                return types.SimpleNamespace(eval=lambda: "MODEL")

        mod.LlavaForConditionalGeneration = LlavaForConditionalGeneration
    if native:
        class Qwen2_5_VLForConditionalGeneration:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls["model"].append("Qwen2_5_VLForConditionalGeneration")
                return types.SimpleNamespace(eval=lambda: "MODEL")

        mod.Qwen2_5_VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration
    return mod, calls


ARCH_ERR = ValueError(
    "The checkpoint you are trying to load has model type `qwen2_5_vl` "
    "but Transformers does not recognize this architecture.")


class TestRemoteCodeDetection(unittest.TestCase):
    def test_no_auto_map_returns_false(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(
                json.dumps({"model_type": "qwen2_5_vl",
                            "architectures": ["Qwen2_5_VLForConditionalGeneration"]}),
                encoding="utf-8")
            with mock.patch.object(vw, "resolve_local_dir", return_value=str(d)):
                self.assertFalse(vw.repo_has_remote_code("org/repo"))

    def test_auto_map_without_py_returns_false(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps({
                "auto_map": {"AutoConfig": "configuration_x.MyConfig",
                             "AutoModelForCausalLM": "modeling_x.MyModel"}}),
                encoding="utf-8")
            with mock.patch.object(vw, "resolve_local_dir", return_value=str(d)):
                self.assertFalse(vw.repo_has_remote_code("org/repo"))

    def test_auto_map_with_py_returns_true(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps({
                "auto_map": {"AutoConfig": "configuration_x.MyConfig",
                             "AutoModelForCausalLM": "modeling_x.MyModel"}}),
                encoding="utf-8")
            (d / "configuration_x.py").write_text("# ok", encoding="utf-8")
            (d / "modeling_x.py").write_text("# ok", encoding="utf-8")
            with mock.patch.object(vw, "resolve_local_dir", return_value=str(d)):
                self.assertTrue(vw.repo_has_remote_code("org/repo"))

    def test_no_local_dir_returns_false(self):
        with mock.patch.object(vw, "resolve_local_dir", return_value=""):
            self.assertFalse(vw.repo_has_remote_code("org/repo"))


class TestQwen25Diagnosis(unittest.TestCase):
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

    def _install(self, *, raise_arch=True, remote=False):
        mod, calls = fake_transformers()
        sys.modules["transformers"] = mod
        sys.modules["torch"] = FakeTorch("torch")
        vw.MODEL = ModelRegistry().get("qwen3b")
        vw.STATE = {"loaded": False}
        n = {"model": 0}

        def fp(cls, repo, **kw):
            if kw.get("processor"):
                return "PROC"
            n["model"] += 1
            calls["kw"].append(dict(kw))
            if raise_arch and n["model"] == 1:
                raise ARCH_ERR
            return types.SimpleNamespace(eval=lambda: "MODEL")

        return fp, calls, n

    def test_no_auto_map_no_retry_and_precise_error(self):
        fp, calls, n = self._install()
        with mock.patch.object(vw, "repo_has_remote_code", return_value=False), \
             mock.patch.object(vw, "from_pretrained", side_effect=fp):
            with self.assertRaises(RuntimeError) as cm:
                vw.load_qwen25vl()
        s = str(cm.exception)
        self.assertIn("【影境诊断】", s)
        self.assertIn(sys.executable, s)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertIn("4.48.3", s)
        self.assertIn("auto_map", s)
        self.assertNotIn("已自动尝试", s)
        self.assertEqual(n["model"], 1, "无 auto_map 时不应二次重试")
        self.assertNotIn("trust_remote_code", calls["kw"][0])

    def test_remote_code_only_when_auto_map_present(self):
        fp, calls, _ = self._install(raise_arch=False)
        with mock.patch.object(vw, "repo_has_remote_code", return_value=True), \
             mock.patch.object(vw, "from_pretrained", side_effect=fp):
            vw.load_qwen25vl()
        self.assertTrue(calls["kw"][0].get("trust_remote_code"))
        self.assertEqual(vw.STATE["loader"], "AutoModelForCausalLM")

    def test_unrelated_error_propagates(self):
        fp, _, _ = self._install()
        with mock.patch.object(vw, "repo_has_remote_code", return_value=False), \
             mock.patch.object(vw, "from_pretrained",
                               side_effect=lambda cls, repo, **kw:
                               "PROC" if kw.get("processor") else
                               (_ for _ in ()).throw(OSError("权重损坏"))):
            with self.assertRaises(OSError):
                vw.load_qwen25vl()

    def test_humanize_error_passes_through_own_diagnosis(self):
        text = vw.qwen25_diagnosis("raw error")
        self.assertEqual(vw.humanize_error(RuntimeError(text)), text)

    def test_humanize_error_on_raw_hf_error(self):
        s = vw.humanize_error(ARCH_ERR)
        self.assertIn("【影境诊断】", s)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertNotIn("已自动尝试", s)


class TestBnbError(unittest.TestCase):
    def test_error_contains_interpreter_and_pip_command(self):
        mod, _ = fake_transformers()
        orig = sys.modules.get("transformers")
        sys.modules["transformers"] = mod
        sys.modules["torch"] = FakeTorch("torch")
        sys.modules["bitsandbytes"] = None      # import 抛 ImportError
        vw.MODEL = ModelRegistry().get("joy-nf4")
        vw.STATE = {"loaded": False}
        try:
            with self.assertRaises(RuntimeError) as cm:
                vw.load_joy()
            s = str(cm.exception)
            self.assertIn(sys.executable, s)
            self.assertIn("-m pip install", s)
            self.assertIn("CAPTION_JOY_NF4_PYTHON", s)
            self.assertNotIn("transformers>=4.49", s)
        finally:
            if orig is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = orig
            sys.modules.pop("bitsandbytes", None)
            sys.modules.pop("torch", None)
            vw.MODEL = {}
            vw.STATE = {"loaded": False}


class TestEnvCheck(unittest.TestCase):
    def test_probe_has_no_assert_and_checks_native_class(self):
        self.assertNotIn("assert ", PROBE)
        self.assertIn("Qwen2_5_VLForConditionalGeneration", PROBE)
        self.assertIn("bitsandbytes", PROBE)
        compile(PROBE, "<probe>", "exec")

    def test_qwen25_requires_native_class(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "qwen_vl_utils": True, "pillow": True, "qwen25_cls": False}
        ok, missing, _ = evaluate("qwen25vl", caps)
        self.assertFalse(ok)
        self.assertTrue(any("qwen2_5_vl" in x or "Qwen2_5_VL" in x
                            for x in missing))

    def test_qwen25_ready_with_native_class(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "qwen_vl_utils": True, "pillow": True, "qwen25_cls": True}
        self.assertTrue(evaluate("qwen25vl", caps)[0])

    def test_joy_requires_bnb(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "llava_cls": True, "pillow": True, "bitsandbytes": False}
        self.assertFalse(evaluate("joy", caps)[0])


class TestStaticContracts(unittest.TestCase):
    def test_no_unconditional_retry(self):
        self.assertIn("repo_has_remote_code", WORKER_PY)
        self.assertIn("qwen25_diagnosis", WORKER_PY)
        self.assertNotIn("首次加载失败，尝试 trust_remote_code", WORKER_PY)

    def test_state_and_frontend_show_resolved_python(self):
        from pathlib import Path
        http = (ROOT / "server" / "http_server.py").read_text(encoding="utf-8")
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn("pythonResolved", http)
        self.assertIn("pythonSource", http)
        self.assertIn("pythonResolved", js)
        self.assertIn("来源", js)


if __name__ == "__main__":
    unittest.main(verbosity=2)

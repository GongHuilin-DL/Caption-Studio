r"""v1.2.3：bitsandbytes「装了但导入失败」的误诊修复 + auto 能力探测回归。

复现用户日志：
  JoyCaption 两模型 → 「需要 bitsandbytes，但当前 worker 解释器没装」
  Qwen2.5-VL-AWQ  → Failed to import transformers.integrations.bitsandbytes
                     ... No module named 'triton.ops'
三者其实是同一个 multi_vlm env 里 bnb 依赖链坏掉；旧版把
ModuleNotFoundError('triton.ops') 当成「没装 bnb」。
"""
from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import vision_worker as vw
from server import engine as eng
from tools.check_env import PROBE, evaluate


@contextmanager
def fake_package(name: str, source: str):
    """临时把一个假包放进 sys.path，模拟 已安装 / 已安装但导入失败。"""
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / name
        pkg.mkdir()
        (pkg / "__init__.py").write_text(source, encoding="utf-8")
        sys.path.insert(0, td)
        importlib.invalidate_caches()
        sys.modules.pop(name, None)
        try:
            yield
        finally:
            sys.path.remove(td)
            sys.modules.pop(name, None)
            importlib.invalidate_caches()


class TestBnbStatus(unittest.TestCase):
    def test_missing(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            st, err = vw.bnb_status()
        self.assertEqual(st, "missing")
        self.assertEqual(err, "")

    def test_ok(self):
        with fake_package("bitsandbytes", "__version__ = '0.44.1'\n"):
            st, err = vw.bnb_status()
        self.assertEqual(st, "ok", err)

    def test_broken_triton_ops(self):
        src = "raise ModuleNotFoundError(\"No module named 'triton.ops'\")\n"
        with fake_package("bitsandbytes", src):
            st, err = vw.bnb_status()
        self.assertEqual(st, "broken")
        self.assertIn("triton.ops", err)

    def test_broken_dll(self):
        src = "raise OSError('DLL load failed while importing bitsandbytes')\n"
        with fake_package("bitsandbytes", src):
            st, err = vw.bnb_status()
        self.assertEqual(st, "broken")
        self.assertIn("DLL", err)


class TestBnbDiagnosis(unittest.TestCase):
    def test_missing_diagnosis(self):
        s = vw.bnb_diagnosis("missing", "")
        self.assertIn("未安装", s)
        self.assertIn("-m pip install bitsandbytes accelerate", s)

    def test_broken_diagnosis_is_actionable(self):
        s = vw.bnb_diagnosis(
            "broken", "ModuleNotFoundError: No module named 'triton.ops'",
            context="Qwen2.5-VL-AWQ 加载")
        self.assertIn("不是没装", s)
        self.assertIn("triton", s)
        self.assertIn("triton-windows", s)
        self.assertIn("pip show", s)
        self.assertIn("--force-reinstall", s)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertIn("Qwen2.5-VL-AWQ", s)
        self.assertIn("JoyCaption", s)
        self.assertNotIn("请用**这个解释器**安装", s)

    def test_broken_non_triton_still_actionable(self):
        s = vw.bnb_diagnosis("broken", "OSError: DLL load failed")
        self.assertIn("不是没装", s)
        self.assertIn("pip show", s)
        self.assertIn("DLL load failed", s)


class TestHumanize(unittest.TestCase):
    def test_transformers_bnb_integration_error(self):
        raw = ("Failed to import transformers.integrations.bitsandbytes "
               "because of the following error: No module named 'triton.ops'")
        with mock.patch.object(vw, "bnb_status",
                               return_value=("broken",
                                             "ModuleNotFoundError: "
                                             "No module named 'triton.ops'")):
            s = vw.humanize_error(RuntimeError(raw))
        self.assertIn("不是没装", s)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertIn("原始错误", s)
        self.assertIn("triton.ops", s)

    def test_wd14_opset_error(self):
        raw = ("ONNX Runtime ... ValidateOpsetForDomain Opset 4 is under "
               "development ... Current official support for domain "
               "ai.onnx.ml is till opset 3")
        s = vw.humanize_error(RuntimeError(raw))
        self.assertIn("WD14", s)
        self.assertIn("零依赖", s)
        self.assertIn("WD14 opset", s)
        self.assertNotIn("建议升级 onnxruntime 或安装 onnx", s)


class TestLoadJoy(unittest.TestCase):
    def setUp(self):
        self.old_model, self.old_state = vw.MODEL, dict(vw.STATE)
        vw.MODEL = {"id": "joy-nf4", "adapter": "joy",
                    "label": "JoyCaption Alpha Two · NF4",
                    "repoId": "John6666/llama-joycaption-alpha-two-hf-llava-nf4",
                    "quant": "nf4-prebuilt", "params": {}}
        vw.STATE = {"loaded": False}

    def tearDown(self):
        vw.MODEL, vw.STATE = self.old_model, self.old_state

    def test_broken_bnb_not_reported_as_missing(self):
        with mock.patch.object(
                vw, "bnb_status",
                return_value=("broken", "ModuleNotFoundError: "
                                        "No module named 'triton.ops'")):
            with self.assertRaises(RuntimeError) as cm:
                vw.load_joy()
        s = str(cm.exception)
        self.assertIn("已安装，但导入失败", s)
        self.assertIn("triton.ops", s)
        self.assertNotIn("没装。", s)
        self.assertIn("pip show", s)

    def test_missing_bnb_still_has_install_command(self):
        with mock.patch.object(vw, "bnb_status",
                               return_value=("missing", "")):
            with self.assertRaises(RuntimeError) as cm:
                vw.load_joy()
        s = str(cm.exception)
        self.assertIn("未安装", s)
        self.assertIn("-m pip install bitsandbytes accelerate", s)
        self.assertIn("CAPTION_JOY_NF4_PYTHON", s)


class TestProbeAndResolve(unittest.TestCase):
    def setUp(self):
        eng._PROBE_CACHE.clear()

    def tearDown(self):
        eng._PROBE_CACHE.clear()

    @staticmethod
    def _script(path: Path, body: str) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return str(path)

    def test_probe_ok_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            good = self._script(Path(td) / "good" / "python",
                                "print('CAPTION_PROBE_OK')\n")
            bad = self._script(Path(td) / "bad" / "python",
                               "print('nope')\n")
            self.assertEqual(eng.probe_python(good, "joy")[0], True)
            self.assertEqual(eng.probe_python(bad, "joy")[0], False)

    def test_unverifiable_candidate_is_not_vetoed(self):
        with tempfile.TemporaryDirectory() as td:
            notexec = Path(td) / "notexec" / "python.exe"
            notexec.parent.mkdir(parents=True)
            notexec.write_bytes(b"")
            ok, detail = eng.probe_python(str(notexec), "joy")
            self.assertIsNone(ok)
            self.assertIn("无法执行探测", detail)

    def test_auto_skips_broken_env_and_picks_healthy_one(self):
        with tempfile.TemporaryDirectory() as td:
            broken = self._script(Path(td) / "broken" / "python.exe",
                                  "print('nope')\n")
            healthy = self._script(Path(td) / "healthy" / "python.exe",
                                   "print('CAPTION_PROBE_OK')\n")
            w = eng.Worker({"id": "joy", "adapter": "joy", "python": "auto"},
                           ROOT / "server" / "vision_worker.py")
            with mock.patch.dict(os.environ, {
                    "CAPTION_VISION_PYTHON": broken,
                    "CAPTION_JOY_PYTHON": healthy}, clear=False):
                py, why = w.resolve_python()
            self.assertEqual(py, healthy)
            self.assertIn("能力探测通过", why)

    def test_explicit_python_bypasses_probe(self):
        w = eng.Worker({"id": "joy", "adapter": "joy",
                        "python": "X:/explicit/python.exe"},
                       ROOT / "server" / "vision_worker.py")
        with mock.patch.object(eng, "probe_python") as p:
            self.assertEqual(w.resolve_python()[0], "X:/explicit/python.exe")
        p.assert_not_called()

    def test_florence_not_probed(self):
        w = eng.Worker({"id": "florence", "adapter": "florence",
                        "python": "auto"},
                       ROOT / "server" / "vision_worker.py")
        with mock.patch.object(eng, "probe_python") as p:
            w.resolve_python()
        p.assert_not_called()

    def test_all_candidates_fail_still_uses_first_with_reason(self):
        with tempfile.TemporaryDirectory() as td:
            a = self._script(Path(td) / "a" / "python.exe", "print('nope')\n")
            b = self._script(Path(td) / "b" / "python.exe", "print('nope')\n")
            w = eng.Worker({"id": "wd14", "adapter": "wd14", "python": "auto"},
                           ROOT / "server" / "vision_worker.py")
            with mock.patch.dict(os.environ, {
                    "CAPTION_VISION_PYTHON": a,
                    "CAPTION_WD14_PYTHON": b}, clear=False), \
                 mock.patch.object(w, "_legacy_env_candidates",
                                   return_value=iter([])), \
                 mock.patch.object(eng, "probe_python",
                                   return_value=(False, "缺依赖：模拟全部失败")):
                py, why = w.resolve_python()
            self.assertEqual(py, b)          # 模型专属变量优先
            self.assertIn("能力探测均未通过", why)


class TestCheckEnv(unittest.TestCase):
    def test_probe_compiles_and_detects_bnb_health(self):
        compile(PROBE, "<probe>", "exec")
        self.assertIn("bitsandbytes_ok", PROBE)
        self.assertIn("bnb_healthy", PROBE)
        self.assertIn("triton", PROBE)
        self.assertNotIn("assert ", PROBE)

    def test_broken_bnb_makes_joy_not_ready(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "llava_cls": True, "pillow": True,
                "bitsandbytes": True, "bitsandbytes_ok": False}
        self.assertFalse(evaluate("joy", caps)[0])
        self.assertTrue(any("import" in x for x in evaluate("joy", caps)[1]))

    def test_healthy_bnb_makes_joy_ready(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "llava_cls": True, "pillow": True,
                "bitsandbytes": True, "bitsandbytes_ok": True}
        self.assertTrue(evaluate("joy", caps)[0])

    def test_broken_bnb_makes_qwen25_not_ready(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "qwen25_cls": True, "qwen_vl_utils": True,
                "pillow": True, "bnb_healthy": False}
        self.assertFalse(evaluate("qwen25vl", caps)[0])

    def test_legacy_caps_still_evaluate(self):
        caps = {"torch_ok": True, "transformers_ok": True,
                "qwen_vl_utils": True, "pillow": True, "qwen25_cls": True}
        self.assertTrue(evaluate("qwen25vl", caps)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)

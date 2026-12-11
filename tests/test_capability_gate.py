r"""影境 Caption Studio · v1.1.1 撤销 transformers 版本硬门禁的专项回归。

背景：用户反馈旧工程 v5.3.5 在同一个 transformers 4.48.3 环境里跑通全部
六个模型，而 v1.1 却报「JoyCaption 需要 transformers >=4.49」。核对旧工程
worker_main.py 后确认：它从不做版本断言，JoyCaption 直接用
LlavaForConditionalGeneration，Qwen2.5-VL 在缺少原生类时回退
AutoModelForCausalLM；vision.config.json 里的 transformersPin 只是文档建议。

这里用本地假 transformers 4.48.3 复现该环境，验证 v1.1.1 恢复能力探测后
可以正常加载。不联网、不加载真实权重、不需要 torch / transformers。
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server import vision_worker as vw
from server.models import ADAPTER_DEPS, ModelRegistry
from tools.check_env import PROBE

WORKER_PY = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")


class FakeModel:
    def __init__(self, tag="model"):
        self.tag = tag

    def eval(self):
        return self


class FakeTorch(types.ModuleType):
    bfloat16, float16, float32 = "bf16", "fp16", "fp32"


def fake_transformers(version: str = "4.48.3", *, native_qwen25: bool = False):
    """构造指定版本的假 transformers；缺原生类即模拟 4.48.3 的真实情形。"""
    mod = types.ModuleType("transformers")
    mod.__version__ = version
    calls: dict[str, list] = {"processor": [], "model": []}

    class AutoProcessor:
        @classmethod
        def from_pretrained(cls, target, **kw):
            calls["processor"].append((target, kw))
            return "PROCESSOR"

    class AutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, target, **kw):
            calls["model"].append(("AutoModelForCausalLM", target, kw))
            return FakeModel("auto")

    class LlavaForConditionalGeneration:
        @classmethod
        def from_pretrained(cls, target, **kw):
            calls["model"].append(("LlavaForConditionalGeneration", target, kw))
            return FakeModel("llava")

    class BitsAndBytesConfig:
        def __init__(self, **kw):
            self.kw = kw

    mod.AutoProcessor = AutoProcessor
    mod.AutoModelForCausalLM = AutoModelForCausalLM
    mod.LlavaForConditionalGeneration = LlavaForConditionalGeneration
    mod.BitsAndBytesConfig = BitsAndBytesConfig
    if native_qwen25:
        class Qwen2_5_VLForConditionalGeneration:
            @classmethod
            def from_pretrained(cls, target, **kw):
                calls["model"].append(
                    ("Qwen2_5_VLForConditionalGeneration", target, kw))
                return FakeModel("native")

        mod.Qwen2_5_VLForConditionalGeneration = Qwen2_5_VLForConditionalGeneration
    return mod, calls


class GateTestBase(unittest.TestCase):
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


class TestJoyCaptionNoGate(GateTestBase):
    def _install(self, version="4.48.3"):
        mod, calls = fake_transformers(version)
        sys.modules["transformers"] = mod
        sys.modules["torch"] = FakeTorch("torch")
        sys.modules["bitsandbytes"] = types.ModuleType("bitsandbytes")
        return calls

    def _load(self, mid):
        vw.MODEL = ModelRegistry().get(mid)
        vw.STATE = {"loaded": False}
        with mock.patch.object(vw, "fp_kwargs", return_value={}), \
             mock.patch.object(vw, "resolve_local_dir",
                               side_effect=lambda repo, required=(),
                               require_weights=False: (
                                   "/fake/weights" if require_weights
                                   else "/fake/alpha")):
            vw.load_joy()

    def test_4483_loads_joy_nf4_without_version_error(self):
        calls = self._install("4.48.3")
        self._load("joy-nf4")
        self.assertEqual(calls["model"][0][0], "LlavaForConditionalGeneration")
        self.assertEqual(vw.STATE["model_id"],
                         "John6666/llama-joycaption-alpha-two-hf-llava-nf4")
        self.assertIn("alpha-two", vw.STATE["processorRepoId"])

    def test_4442_also_loads_beta_one(self):
        calls = self._install("4.44.2")
        self._load("joy")
        self.assertEqual(calls["model"][0][0], "LlavaForConditionalGeneration")
        self.assertEqual(vw.STATE["model_id"],
                         "fancyfeast/llama-joycaption-beta-one-hf-llava")

    def test_missing_bnb_error_does_not_mention_version_gate(self):
        self._install("4.48.3")
        sys.modules["bitsandbytes"] = None       # import 抛 ImportError
        vw.MODEL = ModelRegistry().get("joy-nf4")
        with self.assertRaises(RuntimeError) as cm:
            vw.load_joy()
        self.assertIn("bitsandbytes", str(cm.exception))
        self.assertNotIn("transformers>=4.49", str(cm.exception))
        self.assertNotIn("独立 env", str(cm.exception))


class TestQwen25CapabilityFallback(GateTestBase):
    def _install(self, *, native=False, version="4.48.3"):
        mod, _ = fake_transformers(version, native_qwen25=native)
        sys.modules["transformers"] = mod
        sys.modules["torch"] = FakeTorch("torch")
        vw.MODEL = ModelRegistry().get("qwen3b")
        vw.STATE = {"loaded": False}

    @staticmethod
    def _recorder(raise_first=None):
        """返回 (side_effect, used, counter)，记录每次 from_pretrained 的类与参数。"""
        used, counter = [], {"n": 0}

        def fp(cls, repo, **kw):
            used.append((getattr(cls, "__name__", str(cls)), dict(kw)))
            if kw.get("processor"):
                return "PROCESSOR"
            counter["n"] += 1
            if raise_first and counter["n"] == 1:
                raise raise_first
            return FakeModel()

        return fp, used, counter

    def test_4483_falls_back_to_auto_model(self):
        self._install()
        fp, used, _ = self._recorder()
        with mock.patch.object(vw, "from_pretrained", side_effect=fp):
            vw.load_qwen25vl()
        self.assertEqual(vw.STATE["loader"], "AutoModelForCausalLM")
        self.assertEqual(used[1][0], "AutoModelForCausalLM")
        self.assertNotIn("trust_remote_code", used[1][1])

    def test_native_class_used_when_available(self):
        self._install(native=True, version="4.56.1")
        fp, used, _ = self._recorder()
        with mock.patch.object(vw, "from_pretrained", side_effect=fp):
            vw.load_qwen25vl()
        self.assertEqual(vw.STATE["loader"],
                         "Qwen2_5_VLForConditionalGeneration")
        self.assertEqual(used[1][0], "Qwen2_5_VLForConditionalGeneration")

    def test_no_auto_map_means_no_retry_and_precise_diagnosis(self):
        # v1.1.2：AWQ 仓库没有 auto_map，trust_remote_code 重试必然二次失败；
        # 现在只试一次，直接给精确诊断。
        self._install()
        err = ValueError(
            "The checkpoint has model type `qwen2_5_vl` but Transformers "
            "does not recognize this architecture.")
        fp, used, counter = self._recorder(raise_first=err)
        with mock.patch.object(vw, "repo_has_remote_code",
                               return_value=False), \
             mock.patch.object(vw, "from_pretrained", side_effect=fp):
            with self.assertRaises(RuntimeError) as cm:
                vw.load_qwen25vl()
        self.assertEqual(counter["n"], 1)
        self.assertNotIn("trust_remote_code", used[-1][1])
        self.assertIn("【影境诊断】", str(cm.exception))
        self.assertIn("CAPTION_QWEN3B_PYTHON", str(cm.exception))

    def test_remote_code_only_enabled_when_repo_really_has_it(self):
        self._install()
        fp, used, _ = self._recorder()
        with mock.patch.object(vw, "repo_has_remote_code",
                               return_value=True), \
             mock.patch.object(vw, "from_pretrained", side_effect=fp):
            vw.load_qwen25vl()
        self.assertTrue(used[1][1].get("trust_remote_code"))
        self.assertEqual(vw.STATE["loader"], "AutoModelForCausalLM")

    def test_unrelated_error_is_not_swallowed(self):
        self._install()

        def fp(cls, repo, **kw):
            if kw.get("processor"):
                return "PROCESSOR"
            raise OSError("权重文件损坏")

        with mock.patch.object(vw, "from_pretrained", side_effect=fp):
            with self.assertRaises(OSError):
                vw.load_qwen25vl()


class TestStaticContracts(unittest.TestCase):
    def test_no_runtime_version_gate(self):
        self.assertNotIn("require_transformers(", WORKER_PY)
        self.assertIn("AutoModelForCausalLM as VL", WORKER_PY)
        self.assertIn("Qwen2_5_VLForConditionalGeneration as VL", WORKER_PY)
        self.assertIn("repo_has_remote_code", WORKER_PY)
        self.assertIn("qwen25_diagnosis", WORKER_PY)
        self.assertIn('kw["trust_remote_code"] = True', WORKER_PY)
        self.assertNotIn("首次加载失败，尝试 trust_remote_code", WORKER_PY)

    def test_all_pins_are_advisory(self):
        for m in ModelRegistry().list():
            pin = str(m.get("transformersPin", ""))
            self.assertNotIn("4.49", pin, m["id"])
            self.assertNotIn("4.44.2", pin, m["id"])
        for mid in ("qwen3b", "joy", "joy-nf4"):
            self.assertEqual(ModelRegistry().get(mid)["transformersPin"],
                             "auto", mid)

    def test_deps_unlocked(self):
        for adapter, deps in ADAPTER_DEPS.items():
            self.assertNotIn("transformers==", deps, adapter)
            self.assertNotIn("transformers>=", deps, adapter)

    def test_probe_has_no_assert(self):
        self.assertNotIn("assert ", PROBE)
        self.assertIn("Qwen2_5_VLForConditionalGeneration", PROBE)
        compile(PROBE, "<probe>", "exec")

    def test_humanize_error_does_not_demand_upgrade(self):
        s = vw.humanize_error(ValueError(
            "model type `qwen2_5_vl` but Transformers does not recognize "
            "this architecture"))
        self.assertIn("AutoModelForCausalLM", s)
        self.assertIn("CAPTION_QWEN3B_PYTHON", s)
        self.assertNotIn("需要独立 env", s)
        self.assertNotIn("不要升级", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)

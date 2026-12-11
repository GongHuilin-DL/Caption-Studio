r"""v1.2.2：JoyCaption 4bit 量化与 SigLIP vision head 的兼容性修复回归。

全本地：用 fake torch / fake transformers / fake bitsandbytes 复现
`F.multi_head_attention_forward` 拿到 1-D 打包权重的场景，不需要真实权重、
不需要 GPU、不需要联网。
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
from server.models import BUILTIN


class FakeTensor:
    def __init__(self, shape=(1152, 1152), floating=True, quant_state=None,
                 data=None):
        self.shape = tuple(shape)
        self._floating = floating
        self.quant_state = quant_state
        self.data = data if data is not None else self
        self.copied_from = None

    def dim(self):
        return len(self.shape)

    def is_floating_point(self):
        return self._floating

    def to(self, **kw):
        return self

    def detach(self):
        return self

    def reshape(self, *shape):
        return FakeTensor(shape=shape, floating=True)

    def copy_(self, other):
        self.copied_from = other
        return self


class FakeLinear:
    def __init__(self, in_f, out_f, bias=True, device=None, dtype=None,
                 weight=None):
        self.in_features, self.out_features = in_f, out_f
        self.weight = weight if weight is not None else \
            FakeTensor(shape=(out_f, in_f))
        self.bias = FakeTensor(shape=(out_f,)) if bias else None
        self.device, self.dtype = device, dtype


class FakeLinear4bit(FakeLinear):
    """模拟 bnb 的 Linear4bit（权重是 1-D 打包数据）。"""
    pass


def packed_proj():
    return FakeLinear4bit(1152, 1152,
                          weight=FakeTensor(shape=(331776,), floating=False,
                                            quant_state=object()))


class FakeMultiheadAttention:
    def __init__(self, embed_dim=1152, proj=None):
        self.embed_dim = embed_dim
        self.out_proj = proj or FakeLinear(embed_dim, embed_dim)


class FakeParameter:
    device = "cuda:0"
    dtype = "bfloat16"


class FakeModel:
    def __init__(self, attn):
        self.vision_tower = types.SimpleNamespace(
            vision_model=types.SimpleNamespace(
                head=types.SimpleNamespace(attention=attn)))
        self.repaired = []

    def parameters(self):
        return iter([FakeParameter()])

    def eval(self):
        return self


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_fake_torch():
    t = types.ModuleType("torch")
    t.bfloat16 = "bfloat16"
    t.nn = types.SimpleNamespace(MultiheadAttention=FakeMultiheadAttention,
                                 Linear=FakeLinear)
    t.no_grad = _NoGrad
    return t


class TestRepairFunction(unittest.TestCase):
    """纯函数：验证判定、解包、重建、跳过四条路径。"""

    def setUp(self):
        self.fake_torch = make_fake_torch()
        self.env = mock.patch.dict(sys.modules, {"torch": self.fake_torch})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_broken_1d_packed_weight_is_replaced(self):
        # 量化后的 out_proj.weight：1-D uint8，带 quant_state
        proj = packed_proj()
        attn = FakeMultiheadAttention(1152, proj)
        model = FakeModel(attn)
        msg = vw.repair_vision_head_attention(model, self.fake_torch, "bfloat16")
        self.assertIn("已修复", msg)
        self.assertIn("embed_dim=1152", msg)
        self.assertNotIsInstance(attn.out_proj, type(proj))
        self.assertIsInstance(attn.out_proj, FakeLinear)
        self.assertEqual(attn.out_proj.weight.shape, (1152, 1152))

    def test_dequantize_preserves_weights_when_bnb_available(self):
        proj = packed_proj()
        attn = FakeMultiheadAttention(1152, proj)
        bnb = types.ModuleType("bitsandbytes")
        deq = FakeTensor(shape=(1152, 1152))
        bnb.functional = types.SimpleNamespace(
            dequantize_4bit=lambda w, qs: deq)
        with mock.patch.dict(sys.modules, {"bitsandbytes": bnb}):
            msg = vw.repair_vision_head_attention(
                FakeModel(attn), self.fake_torch, "bfloat16")
        self.assertIn("解包保留权重", msg)
        self.assertEqual(attn.out_proj.weight.copied_from.shape, (1152, 1152))

    def test_rebuild_when_dequantize_unavailable(self):
        proj = packed_proj()
        attn = FakeMultiheadAttention(1152, proj)
        with mock.patch.dict(sys.modules, {"bitsandbytes": None}):
            msg = vw.repair_vision_head_attention(
                FakeModel(attn), self.fake_torch, "bfloat16")
        self.assertIn("已修复", msg)
        self.assertIsInstance(attn.out_proj, FakeLinear)
        self.assertIn("重建", msg)

    def test_healthy_linear_is_untouched(self):
        proj = FakeLinear(1152, 1152, weight=FakeTensor(shape=(1152, 1152)))
        attn = FakeMultiheadAttention(1152, proj)
        msg = vw.repair_vision_head_attention(
            FakeModel(attn), self.fake_torch, "bfloat16")
        self.assertIn("无需修复", msg)
        self.assertIs(attn.out_proj, proj)

    def test_non_mha_head_is_skipped(self):
        attn = types.SimpleNamespace(out_proj=FakeLinear(1152, 1152))
        msg = vw.repair_vision_head_attention(
            FakeModel(attn), self.fake_torch, "bfloat16")
        self.assertIn("不是 nn.MultiheadAttention", msg)

    def test_missing_head_is_skipped(self):
        m = types.SimpleNamespace(vision_tower=None, parameters=lambda: iter([]))
        msg = vw.repair_vision_head_attention(m, self.fake_torch, "bfloat16")
        self.assertIn("无需修复", msg)


class TestDiagnosis(unittest.TestCase):
    def test_matmul_error_is_actionable(self):
        e = RuntimeError("mat1 and mat2 shapes cannot be multiplied "
                         "(1x1152 and 1x331776)")
        s = vw.humanize_error(e)
        self.assertIn("不是显存不足", s)
        self.assertIn("Linear4bit", s)
        self.assertIn("MultiheadAttention", s)
        self.assertIn("v1.2.2", s)
        self.assertIn("vision head", s)
        self.assertIn("原始错误", s)

    def test_other_matmul_error_not_lost(self):
        e = RuntimeError("mat1 and mat2 shapes cannot be multiplied (2x3 and 4x5)")
        self.assertIn("(2x3 and 4x5)", vw.humanize_error(e))


class TestLoadJoyWiring(unittest.TestCase):
    """端到端（fake 依赖）：load_joy 加载后必定调用修复并写入 STATE。"""

    def test_load_joy_calls_repair_for_prebuilt(self):
        fake_torch = make_fake_torch()
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoProcessor = type("AutoProcessor", (), {})
        fake_tf.LlavaForConditionalGeneration = type(
            "LlavaForConditionalGeneration", (), {
                "from_pretrained": classmethod(lambda cls, *a, **kw: FakeModel(
                    FakeMultiheadAttention(1152, packed_proj())))})
        bnb = types.ModuleType("bitsandbytes")
        bnb.functional = types.SimpleNamespace(
            dequantize_4bit=lambda w, qs: FakeTensor(shape=(1152, 1152)))
        old_model, old_state = vw.MODEL, dict(vw.STATE)
        vw.MODEL = {"id": "joy-nf4", "adapter": "joy",
                    "repoId": "John6666/llama-joycaption-alpha-two-hf-llava-nf4",
                    "quant": "nf4-prebuilt", "params": {}}
        vw.STATE = {"loaded": False}
        try:
            with mock.patch.dict(sys.modules, {
                    "torch": fake_torch, "transformers": fake_tf,
                    "bitsandbytes": bnb}), \
                 mock.patch.object(vw, "resolve_local_dir",
                                   return_value="/fake/snapshot"), \
                 mock.patch.object(vw, "joy_load_processor",
                                   return_value="PROC"), \
                 mock.patch.object(vw, "hf_online", return_value=False), \
                 mock.patch.object(vw, "fp_kwargs", return_value={}):
                vw.load_joy()
            self.assertEqual(vw.STATE["processor"], "PROC")
            self.assertIn("headRepair", vw.STATE)
            self.assertIn("已修复", vw.STATE["headRepair"])
            self.assertEqual(vw.STATE["model_id"],
                             "John6666/llama-joycaption-alpha-two-hf-llava-nf4")
        finally:
            vw.MODEL, vw.STATE = old_model, old_state


class TestModelMetadata(unittest.TestCase):
    def test_notes_and_runtime_repo(self):
        j = BUILTIN["joy"]
        nf = BUILTIN["joy-nf4"]
        self.assertEqual(j["quant"], "nf4")
        self.assertEqual(nf["quant"], "nf4-prebuilt")
        self.assertEqual(nf["runtimeRepoId"],
                         "fancyfeast/llama-joycaption-alpha-two-hf-llava")
        self.assertIn("v1.2.2", nf["note"])
        self.assertNotIn("主推", nf["note"])
        self.assertNotIn("请改选 joy-nf4", j["note"])

    def test_worker_source_calls_repair(self):
        src = (ROOT / "server" / "vision_worker.py").read_text(encoding="utf-8")
        self.assertIn("def repair_vision_head_attention", src)
        self.assertIn("repair_vision_head_attention(\n            model, torch, torch.bfloat16)", src)
        self.assertIn("bnb_4bit_quant_storage=torch.bfloat16", src)
        self.assertIn('"headRepair": head_repair', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)

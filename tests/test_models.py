r"""模型注册表 / 参数 schema / 解码策略 / 自定义模型。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.models import (ADAPTER_DEPS, BUILTIN, DECODER_SCHEMA,
                           ModelRegistry, decode_kwargs, merge_runtime,
                           param_defaults, schema_defaults)


class TestBuiltin(unittest.TestCase):
    def test_all_six_vision_backends(self):
        self.assertEqual(set(BUILTIN),
                         {"wd14", "florence", "qwen", "qwen3b", "joy", "joy-nf4"})
        reg = ModelRegistry()
        self.assertEqual(len(reg.list()), 6)
        ids = {m["id"] for m in reg.list()}
        self.assertTrue({"wd14", "florence", "qwen", "qwen3b", "joy"}.issubset(ids))

    def test_repo_ids_match_prompt_atelier(self):
        reg = ModelRegistry()
        expect = {
            "wd14": "SmilingWolf/wd-vit-tagger-v3",
            "florence": "microsoft/Florence-2-large",
            "qwen": "Qwen/Qwen2-VL-2B-Instruct",
            "qwen3b": "Qwen/Qwen2.5-VL-3B-Instruct-AWQ",
            "joy": "fancyfeast/llama-joycaption-beta-one-hf-llava",
        }
        for k, v in expect.items():
            self.assertEqual(reg.get(k)["repoId"], v)

    def test_florence_revision_pinned(self):
        m = ModelRegistry().get("florence")
        self.assertEqual(m["revision"],
                         "00d2f1570b00c6dea5df998f5635db96840436bc")

    def test_wd14_has_no_decoder(self):
        m = ModelRegistry().get("wd14")
        self.assertFalse(m["supportsDecoder"])
        self.assertIn("tagThreshold", m["params"])
        self.assertEqual(m["device"], "cpu")

    def test_joy_alt_model(self):
        m = ModelRegistry().get("joy")
        self.assertTrue(m["gated"])
        self.assertIn("John6666/", m["altModelIds"][0])

    def test_all_models_have_schema_defaults(self):
        for m in ModelRegistry().list():
            self.assertTrue(m["id"] and m["label"] and m["adapter"])
            for f in m["paramsSchema"]:
                self.assertIn("key", f)
                self.assertIn(f["key"], m["params"])
            if m["supportsDecoder"]:
                for f in DECODER_SCHEMA:
                    self.assertIn(f["key"], m["decoder"])

    def test_adapter_deps(self):
        for a in set(m["adapter"] for m in BUILTIN.values()):
            self.assertIn(a, ADAPTER_DEPS)


class TestDecode(unittest.TestCase):
    def test_schema_defaults(self):
        d = schema_defaults(DECODER_SCHEMA)
        self.assertEqual(d["strategy"], "greedy")
        self.assertEqual(d["numBeams"], 3)
        self.assertEqual(d["seed"], -1)
        self.assertEqual(len(DECODER_SCHEMA), 13)

    def test_greedy(self):
        d = schema_defaults(DECODER_SCHEMA)
        kw = decode_kwargs(d, {"maxNewTokens": 256})
        self.assertFalse(kw["do_sample"])
        self.assertEqual(kw["max_new_tokens"], 256)
        self.assertNotIn("temperature", kw)
        self.assertNotIn("num_beams", kw)

    def test_sample(self):
        d = schema_defaults(DECODER_SCHEMA)
        d.update({"strategy": "sample", "temperature": 0.7, "topP": 0.85,
                  "topK": 40, "typicalP": 0.5, "noRepeatNgramSize": 3,
                  "minNewTokens": 16})
        kw = decode_kwargs(d, {"maxNewTokens": 384})
        self.assertTrue(kw["do_sample"])
        self.assertEqual(kw["temperature"], 0.7)
        self.assertEqual(kw["top_p"], 0.85)
        self.assertEqual(kw["top_k"], 40)
        self.assertEqual(kw["typical_p"], 0.5)
        self.assertEqual(kw["no_repeat_ngram_size"], 3)
        self.assertEqual(kw["min_new_tokens"], 16)

    def test_beam(self):
        d = schema_defaults(DECODER_SCHEMA)
        d.update({"strategy": "beam", "numBeams": 5,
                  "lengthPenalty": 1.4, "earlyStopping": False})
        kw = decode_kwargs(d, {})
        self.assertEqual(kw["num_beams"], 5)
        self.assertEqual(kw["length_penalty"], 1.4)
        self.assertFalse(kw["early_stopping"])
        self.assertFalse(kw["do_sample"])

    def test_empty_decoder(self):
        self.assertEqual(decode_kwargs({}, {"maxNewTokens": 10}), {})


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.reg = ModelRegistry()
        self.m = self.reg.get("qwen3b")

    def test_defaults_kept(self):
        out = merge_runtime(self.m, {}, {})
        self.assertEqual(out["params"]["maxNewTokens"], 384)
        self.assertEqual(out["decoder"]["strategy"], "greedy")

    def test_override_and_clamp(self):
        out = merge_runtime(self.m,
                            {"maxNewTokens": 99999, "imageMaxSide": 4,
                             "chinese": False, "unknown": "x"},
                            {"temperature": 9, "numBeams": 999,
                             "strategy": "sample"})
        self.assertEqual(out["params"]["maxNewTokens"], 2048)
        self.assertEqual(out["params"]["imageMaxSide"], 256)
        self.assertFalse(out["params"]["chinese"])
        self.assertEqual(out["decoder"]["temperature"], 2.0)
        self.assertEqual(out["decoder"]["numBeams"], 12)
        self.assertEqual(out["decoder"]["strategy"], "sample")

    def test_bad_types_fall_back(self):
        out = merge_runtime(self.m, {"maxNewTokens": "abc"}, {"temperature": "x"})
        self.assertEqual(out["params"]["maxNewTokens"], 384)
        self.assertEqual(out["decoder"]["temperature"], 0.6)

    def test_wd14_decoder_dropped(self):
        wd = self.reg.get("wd14")
        out = merge_runtime(wd, {"tagThreshold": 0.5}, {"strategy": "beam"})
        self.assertEqual(out["decoder"], {})
        self.assertEqual(out["params"]["tagThreshold"], 0.5)

    def test_param_defaults(self):
        self.assertEqual(param_defaults(["maxNewTokens", "tagThreshold"]),
                         {"maxNewTokens": 384, "tagThreshold": 0.35})


class TestCustom(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.file = Path(self.tmp.name) / "models.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_and_persist(self):
        r = ModelRegistry(self.file)
        r.add({"id": "mine", "label": "我的模型", "adapter": "rest",
               "repoId": "", "url": "http://127.0.0.1:9000/caption",
               "paramsSchema": [{"key": "foo", "type": "int", "label": "Foo",
                                 "default": 3, "min": 1, "max": 9}]})
        self.assertFalse(r.get("mine")["supportsDecoder"])
        self.assertEqual(len(ModelRegistry(self.file).list()), 7)
        self.assertEqual(ModelRegistry(self.file).get("mine")["url"],
                         "http://127.0.0.1:9000/caption")

    def test_reject_builtin_id_and_unknown_adapter(self):
        r = ModelRegistry(self.file)
        with self.assertRaises(ValueError):
            r.add({"id": "wd14", "adapter": "mock"})
        with self.assertRaises(ValueError):
            r.add({"id": "x", "adapter": "nope"})
        with self.assertRaises(ValueError):
            r.add({"id": "", "adapter": "mock"})

    def test_update_and_remove(self):
        r = ModelRegistry(self.file)
        r.add({"id": "mine", "label": "A", "adapter": "mock"})
        u = r.update("mine", {"label": "B", "python": "C:/py.exe"})
        self.assertEqual(u["label"], "B")
        self.assertEqual(r.get("mine")["python"], "C:/py.exe")
        self.assertTrue(r.remove("mine"))
        self.assertFalse(r.remove("mine"))
        self.assertEqual(len(r.list()), 6)

    def test_builtin_update_does_not_persist(self):
        r = ModelRegistry(self.file)
        u = r.update("qwen3b", {"python": "X:/python.exe"})
        self.assertEqual(u["python"], "X:/python.exe")
        self.assertEqual(ModelRegistry(self.file).get("qwen3b")["python"], "auto")

    def test_corrupt_file(self):
        self.file.write_text("{broken", encoding="utf-8")
        self.assertEqual(len(ModelRegistry(self.file).list()), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

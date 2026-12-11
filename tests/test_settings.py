r"""设置持久化 / 主题预设 / 密钥脱敏 / 启动自动载入。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.settings import (MASK, THEME_PRESETS, Settings, defaults, mask,
                             merge, unmask)


class TestPure(unittest.TestCase):
    def test_defaults(self):
        d = defaults()
        self.assertEqual(d["theme"]["preset"], "classic")
        self.assertEqual(d["engine"]["defaultBatchSize"], 4)
        self.assertTrue(d["engine"]["autoStart"])
        self.assertEqual(len(d["translate"]["providers"]), 7)
        self.assertGreaterEqual(len(d["ai"]["providers"]), 9)

    def test_merge_deep(self):
        a = {"x": {"a": 1, "b": 2}, "y": 3}
        self.assertEqual(merge(a, {"x": {"b": 9}}),
                         {"x": {"a": 1, "b": 9}, "y": 3})

    def test_mask_and_unmask(self):
        raw = {"apiKey": "sk-1", "nested": {"secret": "s", "appid": "id"},
               "model": "m"}
        m = mask(raw)
        self.assertEqual(m["apiKey"], MASK)
        self.assertEqual(m["nested"]["secret"], MASK)
        self.assertEqual(m["model"], "m")
        self.assertNotIn("sk-1", json.dumps(m))
        back = unmask(m, raw)
        self.assertEqual(back["apiKey"], "sk-1")
        self.assertEqual(back["nested"]["appid"], "id")
        changed = unmask({"apiKey": "sk-2", "secret": MASK}, raw)
        self.assertEqual(changed["apiKey"], "sk-2")

    def test_themes(self):
        self.assertEqual(len(THEME_PRESETS), 8)
        self.assertEqual(THEME_PRESETS["midnight"]["mode"], "dark")
        self.assertTrue(all("accent" in t and "accent2" in t
                            for t in THEME_PRESETS.values()))


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "config"

    def tearDown(self):
        self.tmp.cleanup()

    def test_persist_and_reload(self):
        s = Settings(self.dir)
        s.save({"theme": {"preset": "violet", "mode": "dark", "font": 21,
                          "accent": "#8b6cf0", "accent2": "#c4a6ff"},
                "translate": {"active": "deepl_free", "target": "ja"}})
        s2 = Settings(self.dir)
        self.assertEqual(s2.data["theme"]["preset"], "violet")
        self.assertEqual(s2.data["theme"]["font"], 21)
        self.assertEqual(s2.data["translate"]["target"], "ja")
        self.assertTrue((self.dir / "settings.json").is_file())

    def test_validation(self):
        s = Settings(self.dir)
        s.save({"theme": {"preset": "不存在", "font": 999, "accent": "red"},
                "engine": {"defaultBatchSize": 999}})
        self.assertEqual(s.data["theme"]["preset"], "custom")
        self.assertEqual(s.data["theme"]["font"], 24)
        self.assertEqual(s.data["theme"]["accent"], "#3b6cf6")
        self.assertEqual(s.data["engine"]["defaultBatchSize"], 64)

    def test_public_masks_secrets(self):
        s = Settings(self.dir)
        s.save({"ai": {"providers": {"openai": {"apiKey": "hf_ABC"}}}})
        pub = s.public()
        self.assertEqual(pub["ai"]["providers"]["openai"]["apiKey"], MASK)
        self.assertEqual(s.data["ai"]["providers"]["openai"]["apiKey"], "hf_ABC")
        self.assertEqual(json.loads((self.dir / "settings.json")
                                    .read_text(encoding="utf-8"))
                         ["ai"]["providers"]["openai"]["apiKey"], "hf_ABC")

    def test_roundtrip_preserves_key(self):
        s = Settings(self.dir)
        s.save({"ai": {"active": "openai", "providers": {
            "openai": {"apiKey": "sk-REAL", "model": "gpt-4o-mini"}}}})
        pub = s.public()
        patch = pub["ai"]["providers"]["openai"]
        patch["model"] = "gpt-4o"
        s.save({"ai": {"providers": {"openai": patch}}})
        self.assertEqual(s.data["ai"]["providers"]["openai"]["apiKey"], "sk-REAL")
        self.assertEqual(s.data["ai"]["providers"]["openai"]["model"], "gpt-4o")

    def test_provider_cfg(self):
        s = Settings(self.dir)
        s.save({"translate": {"active": "google_free", "target": "ja"},
                "ai": {"active": "ollama"}})
        self.assertEqual(s.translate_cfg()["type"], "google_free")
        self.assertEqual(s.translate_cfg("baidu")["type"], "baidu")
        self.assertEqual(s.ai_cfg()["baseUrl"], "http://127.0.0.1:11434/v1")

    def test_example_file_fallback(self):
        ex = self.dir / "settings.example.json"
        ex.parent.mkdir(parents=True, exist_ok=True)
        ex.write_text(json.dumps({"theme": {"preset": "forest"}}),
                      encoding="utf-8")
        self.assertEqual(Settings(self.dir).data["theme"]["preset"], "forest")
        Settings(self.dir).save({"theme": {"preset": "sakura"}})
        self.assertEqual(Settings(self.dir).data["theme"]["preset"], "sakura")

    def test_corrupt_file(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "settings.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(Settings(self.dir).data["theme"]["preset"], "classic")


if __name__ == "__main__":
    unittest.main(verbosity=2)

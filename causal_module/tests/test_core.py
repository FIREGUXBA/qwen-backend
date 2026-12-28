import unittest
from pathlib import Path

from causal_module.data import (
    TokenCounter,
    build_doc_text,
    load_theme_events,
    load_theme_table,
)
from causal_module.predict import parse_output
from causal_module.split import split_graphs

PROJECT = Path(__file__).resolve().parents[2]


class ParseOutputTest(unittest.TestCase):
    def test_reverse_positive(self):
        parsed, error = parse_output('```json\n{"is_causal": true, "cause": "事件2", "effect": "事件1"}\n```')
        self.assertIsNone(error)
        self.assertEqual(parsed, {"is_causal": True, "cause": "事件2", "effect": "事件1"})

    def test_negative(self):
        parsed, error = parse_output('{"is_causal": false, "cause": null, "effect": null}')
        self.assertIsNone(error)
        self.assertFalse(parsed["is_causal"])


class SplitTest(unittest.TestCase):
    def test_split_matches_existing_stats(self):
        graphs = PROJECT / "motif" / "graphs"
        if not graphs.exists():
            self.skipTest("motif/graphs 不存在")
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            stats = split_graphs(graphs, tmp)
        expected = json.loads((PROJECT / "motif" / "output" / "stats.json").read_text(encoding="utf-8"))
        for key in ("docs", "events", "edges_valid", "instances_total"):
            self.assertEqual(stats["global"][key], expected["global"][key], key)


class DocTextTest(unittest.TestCase):
    def test_d001_uses_timeline(self):
        root = PROJECT / "taihai-complete"
        tokenizer = PROJECT / "models" / "Qwen3-8B"
        if not root.exists() or not tokenizer.exists():
            self.skipTest("数据集或 tokenizer 不存在")
        events = load_theme_events(root, "D001")
        counter = TokenCounter(str(tokenizer))
        text = build_doc_text(root, "D001", events, counter, 7000)
        self.assertTrue(text)
        self.assertLessEqual(counter.count(text), 7000)
        self.assertIn(events[0]["原句"].strip(), text)
        self.assertEqual(load_theme_table(root)["D001"]["主题名称"], "特朗普当选后蔡英文通话——打破37年惯例")


if __name__ == "__main__":
    unittest.main()

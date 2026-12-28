import unittest
from unittest.mock import Mock

from causal_module.schemas import CausalRequest
from causal_module.validation import validate_causal_payload


class ValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counter = Mock(count=len, count_chat=lambda system, user: len(system) + len(user))
        cls.base = {
            "doc_id": "D1",
            "doc_name": "标题",
            "doc_text": "正文",
            "events": [
                {"事件编号": "e1", "原句": "事件一"},
                {"事件编号": "e2", "原句": "事件二"},
            ],
        }

    def check(self, payload, **kwargs):
        return validate_causal_payload(
            CausalRequest.model_validate(payload),
            self.counter,
            max_events=kwargs.get("max_events", 100),
            max_context_tokens=kwargs.get("max_context_tokens", 32768),
            max_new_tokens=64,
        )

    def test_valid(self):
        result = self.check(self.base)
        self.assertEqual(result["doc_id"], "D1")
        self.assertFalse(result["split"])

    def test_duplicate_id(self):
        bad = {**self.base, "events": [{"事件编号": "e1", "原句": "a"}, {"事件编号": "e1", "原句": "b"}]}
        with self.assertRaisesRegex(ValueError, "事件编号重复"):
            self.check(bad)

    def test_empty_text(self):
        bad = {**self.base, "events": [{"事件编号": "e1", "原句": ""}]}
        with self.assertRaises(ValueError):
            self.check(bad)

    def test_too_many_events(self):
        bad = {**self.base, "events": [{"事件编号": f"e{i}", "原句": "x"} for i in range(101)]}
        with self.assertRaisesRegex(ValueError, "最多 100"):
            self.check(bad)

    def test_token_limit(self):
        bad = {**self.base, "doc_text": "很长" * 20000}
        with self.assertRaisesRegex(ValueError, "提示词超出"):
            self.check(bad)


if __name__ == "__main__":
    unittest.main()

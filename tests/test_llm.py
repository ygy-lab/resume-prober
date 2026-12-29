import unittest
from unittest import mock

from agent import llm


class TestChatJson(unittest.TestCase):
    def test_retry_on_truncated_doubles_max_tokens(self):
        calls = []

        def fake_chat(messages, **kw):
            calls.append(kw.get("max_tokens"))
            if len(calls) == 1:
                return llm.LLMResult(text='{"verdict": "答到', truncated=True,
                                     prompt_tokens=100, completion_tokens=50)
            return llm.LLMResult(text='{"verdict": "答到了"}', prompt_tokens=120, completion_tokens=30)

        with mock.patch.object(llm, "chat", side_effect=fake_chat):
            data, res = llm.chat_json([{"role": "user", "content": "x"}], max_tokens=400)
        self.assertEqual(data["verdict"], "答到了")
        self.assertEqual(calls, [400, 800])
        # 被截断那次的 tokens 也计入成本
        self.assertEqual(res.prompt_tokens, 220)
        self.assertEqual(res.completion_tokens, 80)

    def test_retry_on_bad_json(self):
        seq = [llm.LLMResult(text="这不是 JSON"), llm.LLMResult(text='{"ok": 1}')]
        with mock.patch.object(llm, "chat", side_effect=seq):
            data, _ = llm.chat_json([{"role": "user", "content": "x"}])
        self.assertEqual(data["ok"], 1)

    def test_raises_after_retries_exhausted(self):
        bad = llm.LLMResult(text="还是不是 JSON")
        with mock.patch.object(llm, "chat", return_value=bad):
            with self.assertRaises(RuntimeError):
                llm.chat_json([{"role": "user", "content": "x"}])

    def test_extract_json_strips_fence(self):
        data = llm.extract_json('```json\n{"a": [1, 2]}\n```')
        self.assertEqual(data["a"], [1, 2])


if __name__ == "__main__":
    unittest.main()

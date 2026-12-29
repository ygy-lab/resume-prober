import os
import unittest

from agent import agent_loop, loop


class TestAgentLoop(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("MOCK")
        os.environ["MOCK"] = "1"

    def tearDown(self):
        if self._old is None:
            os.environ.pop("MOCK", None)
        else:
            os.environ["MOCK"] = self._old

    def _session(self):
        with open("data/sample_resume.txt", encoding="utf-8") as f:
            resume = f.read()
        with open("data/sample_jd.txt", encoding="utf-8") as f:
            jd = f.read()
        return loop.Session(resume=resume, jd=jd)

    def test_prep_uses_tools(self):
        s = self._session()
        trace = agent_loop.agent_prep(s)
        self.assertEqual([x["tool"] for x in trace.steps],
                         ["extract_claims", "search_question_bank", "generate_questions"])
        self.assertEqual(len(s.questions), 8)

    def test_judge_and_finalize(self):
        s = self._session()
        agent_loop.agent_prep(s)
        answers = [
            "评测集 200 条 query，我自己标的，Top-1 命中。",
            "没有埋点。",
            "100 条按 5 类问法分层抽样。",
            "我会加书源自更新入口。",
            "问卷发了 120 份，回收 96 份。",
            "来自后台日志，统计 3 个月。",
            "换模型前后各测一次，数据更新前后各测一次。",
            "SQLite 开 WAL，串行写，哈希命名。",
        ]
        for i, q in enumerate(s.questions):
            layer, cur = 1, q.question
            while True:
                qq = loop.Question(id=q.id, quote=q.quote, type=q.type, question=cur)
                ans = answers[i % len(answers)] if layer == 1 else "补充：样本 200 条，来源后台日志。"
                j = agent_loop.agent_judge(s, qq, ans, layer=layer)
                if j["followup"] and layer < loop.MAX_LAYERS:
                    cur, layer = j["followup"], layer + 1
                    continue
                break
        trace, sugg = agent_loop.agent_finalize(s)
        self.assertEqual([x["tool"] for x in trace.steps], ["score_session", "rewrite_suggestions", "finish"])
        self.assertIn("koujing", trace.score)
        self.assertTrue(trace.summary)
        self.assertIn("next_prepare", sugg)


if __name__ == "__main__":
    unittest.main()

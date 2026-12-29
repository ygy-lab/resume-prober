import unittest

from agent import rubric


def rec(qid, typ, layer, answer, verdict):
    return {"qid": qid, "type": typ, "layer": layer, "answer": answer, "verdict": verdict}


class TestRubric(unittest.TestCase):
    def test_has_evidence(self):
        self.assertTrue(rubric.has_evidence("评测集 100 条"))
        self.assertTrue(rubric.has_evidence("数据来自后台日志"))
        self.assertFalse(rubric.has_evidence("我觉得效果挺好的"))
        self.assertFalse(rubric.has_evidence(""))

    def test_score_koujing(self):
        rs = [rec(1, "口径", 1, "100 条", "答到了"), rec(2, "口径", 1, "记不清", "没答到"),
              rec(3, "样本", 1, "100 条", "答到了")]
        self.assertEqual(rubric.score_koujing(rs), 2.5)
        # 第 2 题被追问到第 2 层答到了：按题算，不因多一层而扣分 → 2/2
        rs2 = rs + [rec(2, "口径", 2, "100 条，后台日志", "答到了")]
        self.assertEqual(rubric.score_koujing(rs2), 5.0)
        self.assertEqual(rubric.score_koujing([rec(1, "样本", 1, "x", "答到了")]), 0.0)

    def test_score_zhengju(self):
        rs = [rec(1, "口径", 1, "评测集 100 条", "答到了"), rec(2, "口径", 1, "挺好的", "没答到")]
        self.assertEqual(rubric.score_zhengju(rs), 2.5)

    def test_score_guiyin(self):
        rs = [rec(1, "归因", 1, "不知道", "没答到"), rec(1, "归因", 2, "看了日志，确认 30 条", "答到了"),
              rec(2, "归因", 1, "大概吧", "答到了"),
              rec(3, "归因", 1, "记不清", "没答到"), rec(3, "归因", 2, "还是没有", "没答到")]
        # 3 道归因题里，2 道最后一层答到了 → 5 * 2/3 = 3.3
        self.assertEqual(rubric.score_guiyin(rs), 3.3)
        self.assertEqual(rubric.score_guiyin([rec(1, "口径", 1, "x", "答到了")]), 0.0)

    def test_weak_points(self):
        qs = [{"id": 1, "quote": "A", "type": "口径", "question": "Q1"},
              {"id": 2, "quote": "B", "type": "归因", "question": "Q2"},
              {"id": 3, "quote": "C", "type": "边界", "question": "Q3"}]
        rs = [rec(1, "口径", 1, "x", "没答到"), rec(1, "口径", 2, "y", "没答到"), rec(1, "口径", 3, "z", "没答到"),
              rec(2, "归因", 1, "a", "没答到"), rec(2, "归因", 2, "b", "没答到"),
              rec(3, "边界", 1, "c", "没答到"), rec(3, "边界", 2, "d", "答到了")]
        weak = rubric.weak_points(rs, qs)
        self.assertEqual([w["qid"] for w in weak], [1, 2])
        self.assertEqual(weak[0]["max_layer"], 3)

    def test_summarize(self):
        qs = [{"id": 1, "quote": "A", "type": "口径", "question": "Q1"}]
        rs = [rec(1, "口径", 1, "评测集 100 条", "答到了")]
        s = rubric.summarize(rs, qs)
        self.assertEqual(s["koujing"], 5.0)
        self.assertEqual(s["turns"], 1)
        self.assertEqual(s["weak"], [])


if __name__ == "__main__":
    unittest.main()

"""评分规则：纯函数，不联网、不调模型。分数由规则算，模型只写改写建议。"""
from __future__ import annotations

import re

TYPES = ("口径", "样本", "归因", "边界")
VERDICTS = ("答到了", "没答到", "答偏了")

_NUM_RE = re.compile(r"\d")
_SOURCE_WORDS = ("后台", "日志", "问卷", "系统", "报告", "截图", "导出", "表格", "埋点", "统计", "抽样")


def has_evidence(text: str) -> bool:
    """回答里是否有具体数字或数据来源。"""
    if not text:
        return False
    return bool(_NUM_RE.search(text)) or any(w in text for w in _SOURCE_WORDS)


def _last_verdict(records, typ: str):
    """按题聚合：返回该类型每道题最后一层的判定 {qid: verdict}。"""
    last = {}
    for r in records:
        if r.get("type") != typ:
            continue
        q = r["qid"]
        if q not in last or r.get("layer", 1) >= last[q][0]:
            last[q] = (r.get("layer", 1), r.get("verdict", ""))
    return {q: v for q, (_, v) in last.items()}


def score_koujing(records) -> float:
    """口径完整度：口径类问题中"最后一层仍答到了"的比例 × 5（按题算，追问层数不重复扣分）。"""
    last = _last_verdict(records, "口径")
    if not last:
        return 0.0
    hit = sum(1 for v in last.values() if v == "答到了")
    return round(5.0 * hit / len(last), 1)


def score_zhengju(records) -> float:
    """证据强度：回答中含具体数字或来源的条数 ÷ 总回答条数 × 5。"""
    if not records:
        return 0.0
    hit = sum(1 for r in records if has_evidence(r.get("answer", "")))
    return round(5.0 * hit / len(records), 1)


def score_guiyin(records) -> float:
    """归因深度：归因类问题中"最后一层仍答到了"的比例 × 5（即扛住了追问到最后）。"""
    last = _last_verdict(records, "归因")
    if not last:
        return 0.0
    hit = sum(1 for v in last.values() if v == "答到了")
    return round(5.0 * hit / len(last), 1)


def weak_points(records, questions, k: int = 3):
    """薄弱点：没有任何一层"答到了"的问题，按追问层数从多到少取前 k 个。"""
    by_q = {}
    for r in records:
        q = r["qid"]
        d = by_q.setdefault(q, {"answered": False, "max_layer": 1})
        d["max_layer"] = max(d["max_layer"], r.get("layer", 1))
        if r.get("verdict") == "答到了":
            d["answered"] = True
    qmap = {q["id"]: q for q in questions}
    weak = []
    for qid, d in by_q.items():
        if d["answered"]:
            continue
        q = qmap.get(qid, {})
        weak.append({
            "qid": qid,
            "quote": q.get("quote", ""),
            "question": q.get("question", ""),
            "type": q.get("type", ""),
            "max_layer": d["max_layer"],
        })
    weak.sort(key=lambda x: (-x["max_layer"], x["qid"]))
    return weak[:k]


def summarize(records, questions, k: int = 3) -> dict:
    return {
        "koujing": score_koujing(records),
        "zhengju": score_zhengju(records),
        "guiyin": score_guiyin(records),
        "weak": weak_points(records, questions, k=k),
        "answered": sum(1 for r in records if r.get("verdict") == "答到了"),
        "turns": len(records),
    }

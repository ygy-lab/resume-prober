"""确定性工具：抽数字、检索追问库、文本清理。都不调模型。"""
from __future__ import annotations

import json
import re
from pathlib import Path

_SENT_SPLIT = re.compile(r"[。；;！!\n]+")
_HAS_NUM = re.compile(r"\d|%|％")


def clean_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", (text or "").replace("\r", "")).strip()


def extract_numeric_claims(text: str, limit: int = 20):
    """把简历拆成句子，留下"含数字/百分比"的句子——追问的靶子。"""
    out, seen = [], set()
    for seg in _SENT_SPLIT.split(clean_text(text)):
        s = seg.strip(" ，,、")
        if len(s) < 6 or not _HAS_NUM.search(s):
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _bigrams(s: str):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s}


def search_cases(query: str, k: int = 3, path: str | Path = "data/questions.jsonl"):
    """追问库检索：字符二元组重合度（不依赖向量库，够用且可解释）。"""
    p = Path(path)
    if not p.exists():
        return []
    q = _bigrams(query)
    scored = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        text = item.get("question", "") + " " + " ".join(item.get("tags", []))
        b = _bigrams(text)
        if not b:
            continue
        score = len(q & b) / (len(q | b) or 1)
        scored.append((score, item))
    scored.sort(key=lambda x: -x[0])
    return [item for s, item in scored[:k] if s > 0]

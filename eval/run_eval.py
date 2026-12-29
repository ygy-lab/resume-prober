"""评测脚本：对 eval/cases.csv 逐条生成追问，输出 eval/outputs.csv 供人工标注。

用法（在仓库根目录运行）：
  MOCK=1 python eval/run_eval.py          # 演示模式，不花钱
  python eval/run_eval.py                 # 真实调用（读 .env）
  python eval/run_eval.py --score         # 人工把 outputs.csv 的 hit / weak_covered 填成 0/1 后算指标
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import llm, loop  # noqa: E402

CASES = ROOT / "eval" / "cases.csv"
OUTPUTS = ROOT / "eval" / "outputs.csv"


def generate():
    llm.load_dotenv(ROOT / ".env")
    s = loop.Session(resume="", jd="")
    rows = []
    with CASES.open(encoding="utf-8-sig") as f:
        for case in csv.DictReader(f):
            qs = loop.generate_questions(case["resume"], case["jd"], n=8, session=s)
            for i, q in enumerate(qs):
                rows.append({
                    "case_id": case["case_id"], "question": q.question, "type": q.type, "quote": q.quote,
                    "hit": "", "weak_covered": "" if i == 0 else "x",   # weak_covered 只在每组第一行填 1/0
                })
            print(f"{case['case_id']}：生成 {len(qs)} 条")
    with OUTPUTS.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "question", "type", "quote", "hit", "weak_covered"])
        w.writeheader()
        w.writerows(rows)
    print(f"已写入 {OUTPUTS}；请人工把 hit 填 0/1，每组第一行 weak_covered 填 1/0，然后运行 --score")
    print(f"调用 {s.calls} 次｜估算成本 {s.cost_cny:.3f} 元")


def score():
    rows = list(csv.DictReader(OUTPUTS.open(encoding="utf-8-sig")))
    hits = [int(r["hit"]) for r in rows if r["hit"].strip() in ("0", "1")]
    weak = [int(r["weak_covered"]) for r in rows if r["weak_covered"].strip() in ("0", "1")]
    print(f"已标注追问 {len(hits)} 条；已标注薄弱点覆盖 {len(weak)} 条")
    if hits:
        print(f"追问命中率 = {sum(hits) / len(hits):.1%}")
    if weak:
        print(f"薄弱点召回率 = {sum(weak) / len(weak):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score() if a.score else generate()

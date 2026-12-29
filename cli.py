"""命令行跑一轮完整会话（先把命令行跑通，再上网页）。

用法（Git Bash）：
  MOCK=1 python cli.py --resume data/sample_resume.txt --jd data/sample_jd.txt --scripted
  python cli.py --resume data/sample_resume.txt --jd data/sample_jd.txt            # 真实调用，需 .env
  python cli.py --resume data/inputs/my_resume.txt --jd data/inputs/my_jd.txt --scripted
"""
from __future__ import annotations

import argparse
import os
import sys

from agent import agent_loop, llm, loop, rubric

SCRIPTED_ANSWERS = [
    "评测集 200 条 query，我自己标的，Top-1 命中，双人标注，分歧仲裁。",
    "30 名学生来自 3 个学院，按 5 类问题分层测试，前后测同一套题。",
    "换模型前后各测一次同一套 200 条题，数据更新前后再各测一次，两边各占多少能拆出来。",
    "我会加一个书源自更新入口，三天没更新就在页面标注信息可能过期。",
    "没有埋点。",
    "问卷发了 120 份，回收 96 份，覆盖 3 个学院，样本只代表这几个学院。",
    "2 天来自 96 份问卷自评，另外用小程序日志核对了 30 名用户的实际时长。",
    "SQLite 开了 WAL，上传串行写；同名文件用 课程 ID + 哈希 命名，不会覆盖。",
]
FOLLOWUP_ANSWER = "补充：样本 200 条，统计窗口 3 个月，数据来源是后台日志，口径是 Top-1 命中。"


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description="追问机命令行版")
    ap.add_argument("--resume", required=True, help="简历文本文件路径")
    ap.add_argument("--jd", default="", help="JD 文本文件路径（可选）")
    ap.add_argument("--n", type=int, default=8, help="生成几条追问")
    ap.add_argument("--mock", action="store_true", help="不调用模型，用内置样例")
    ap.add_argument("--scripted", action="store_true", help="用内置答案自动答完，不交互")
    ap.add_argument("--agent", action="store_true", help="用 Agent 内核（function calling 选工具）跑")
    ap.add_argument("--out", default="", help="把复盘报告写到这个文件")
    args = ap.parse_args(argv)

    llm.load_dotenv()
    if args.mock:
        os.environ["MOCK"] = "1"

    resume = read_text(args.resume)
    jd = read_text(args.jd) if args.jd else ""

    s = loop.Session(resume=resume, jd=jd)
    print(f"模式：{'演示（MOCK）' if llm.is_mock() else '真实调用'}｜模型：{os.getenv('LLM_MODEL', llm.DEFAULT_MODEL)}")
    if args.agent:
        trace = agent_loop.agent_prep(s)
        print("Agent 准备步骤：" + " → ".join(x["tool"] for x in trace.steps))
    else:
        s.questions = loop.generate_questions(resume, jd, n=args.n, session=s)
    print(f"\n生成了 {len(s.questions)} 条追问：\n")
    for q in s.questions:
        print(f"[{q.id}] ({q.type}) {q.question}")
        if q.quote:
            print(f"    原句：{q.quote}")

    print("\n—— 开始作答 ——")
    for i, q in enumerate(s.questions):
        print(f"\n第 {i + 1}/{len(s.questions)} 题（{q.type}）{q.question}")
        layer, cur_q = 1, q.question
        while True:
            scripted = None
            if args.scripted:
                scripted = SCRIPTED_ANSWERS[i % len(SCRIPTED_ANSWERS)] if layer == 1 else FOLLOWUP_ANSWER
                print(f"（脚本答案）{scripted}")
            else:
                try:
                    scripted = input(f"你的回答（第 {layer} 层）> ").strip()
                except EOFError:
                    scripted = ""
            if not scripted:
                print("（空答案按“没答到”处理）")
            qq = loop.Question(id=q.id, quote=q.quote, type=q.type, question=cur_q, why=q.why)
            j = agent_loop.agent_judge(s, qq, scripted, layer=layer) if args.agent else loop.judge(s, qq, scripted, layer=layer)
            print(f"判定：{j['verdict']}" + (f"｜还缺：{'；'.join(j['missing'])}" if j["missing"] else ""))
            if j["followup"] and layer < loop.MAX_LAYERS:
                print(f"追问：{j['followup']}")
                cur_q, layer = j["followup"], layer + 1
                continue
            break

    if args.agent:
        trace, suggestions = agent_loop.agent_finalize(s)
        summary = trace.score
        print("\nAgent 收尾步骤：" + " → ".join(x["tool"] for x in trace.steps))
        print("Agent 总结：" + trace.summary)
    else:
        summary = rubric.summarize(s.records, [q.to_dict() for q in s.questions])
        suggestions = loop.rewrite_suggestions(s)
    report = loop.build_report(s, summary, suggestions)
    print("\n" + "=" * 60 + "\n")
    print(report)
    print(f"调用 {s.calls} 次｜估算成本 {s.cost_cny:.3f} 元｜累计模型耗时 {s.latency_s:.1f} 秒")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"报告已写入：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

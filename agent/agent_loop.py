"""Agent 内核：模型用 function calling 自己决定调哪个工具；规则负责算分，护栏限制步数。

与 loop.py 的区别：
- loop.py 是固定流程（workflow）：先 generate_questions，再 judge，再 summarize；
- 本文件是 Agent 循环：把同一批能力包成工具（TOOLS），由模型选择调用顺序；
  MOCK=1 时用脚本化计划代替模型选择，便于单测与演示。

入口：
- agent_prep(session)    准备阶段：抽数字 / 检索追问库 / 生成 8 条追问
- agent_judge(session, q, answer, layer)  单步：调 judge_answer 判定一条回答
- agent_finalize(session) 收尾：score_session → rewrite_suggestions → finish
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import llm, loop, rubric, tools

MAX_STEPS = 10

AGENT_SYSTEM = (
    "你是「追问机」的调度 Agent。目标：用最少的步骤完成一次简历数字口径审计。"
    "可用工具：extract_claims（抽数字句）、search_question_bank（检索追问库）、"
    "generate_questions（生成 8 条追问）、judge_answer（判定一条回答）、"
    "score_session（规则算分）、rewrite_suggestions（改写建议）、finish（结束）。"
    "规则：一次只调一个工具；必须先 generate_questions 才能 judge_answer；"
    "分数只能由 score_session 给出，不要自己编分数。"
)

TOOLS = [
    {"type": "function", "function": {
        "name": "extract_claims", "description": "从简历里抽出含数字或比率的句子",
        "parameters": {"type": "object", "properties": {"resume": {"type": "string"}}, "required": ["resume"]}}},
    {"type": "function", "function": {
        "name": "search_question_bank", "description": "在追问库里检索相似的真实追问",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "generate_questions", "description": "根据简历与 JD 生成 8 条追问（口径/样本/归因/边界）",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}},
    {"type": "function", "function": {
        "name": "judge_answer", "description": "判定候选人对某条追问的回答，并给出下一层追问",
        "parameters": {"type": "object", "properties": {
            "qid": {"type": "integer"}, "answer": {"type": "string"}, "layer": {"type": "integer"}},
            "required": ["qid", "answer", "layer"]}}},
    {"type": "function", "function": {
        "name": "score_session", "description": "用规则给本次会话算分（口径/证据/归因，不调模型）",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "rewrite_suggestions", "description": "生成薄弱点改写建议与下一轮先准备",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "finish", "description": "结束审计并给出一句话总结",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]


@dataclass
class AgentTrace:
    steps: list = field(default_factory=list)   # [{"tool": ..., "args": {...}}]
    summary: str = ""
    score: dict = field(default_factory=dict)


def _tool_msg(cid: str, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": cid, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def _run_tool(name: str, args: dict, s: loop.Session) -> str:
    """执行工具，返回给模型看的观察文本（observation）。"""
    if name == "extract_claims":
        return json.dumps(tools.extract_numeric_claims(args.get("resume", s.resume))[:12], ensure_ascii=False)
    if name == "search_question_bank":
        return json.dumps(tools.search_cases(args.get("query", ""), k=3), ensure_ascii=False)
    if name == "generate_questions":
        s.questions = loop.generate_questions(s.resume, s.jd, n=int(args.get("n", 8)), session=s)
        return json.dumps([q.to_dict() for q in s.questions], ensure_ascii=False)
    if name == "judge_answer":
        q = next((x for x in s.questions if x.id == int(args.get("qid", 0))), None)
        if q is None:
            return json.dumps({"error": "qid 不存在，请先 generate_questions"}, ensure_ascii=False)
        j = loop.judge(s, q, str(args.get("answer", "")), layer=int(args.get("layer", 1)))
        return json.dumps(j, ensure_ascii=False)
    if name == "score_session":
        return json.dumps(rubric.summarize(s.records, [x.to_dict() for x in s.questions]), ensure_ascii=False)
    if name == "rewrite_suggestions":
        return json.dumps(loop.rewrite_suggestions(s), ensure_ascii=False)
    if name == "finish":
        return "done"
    return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)


# ---------- MOCK 的脚本化计划（代替模型选工具） ----------

def _mock_prep_call(s: loop.Session, steps: list):
    names = [x["tool"] for x in steps]
    if "extract_claims" not in names:
        return {"name": "extract_claims", "arguments": {"resume": s.resume}}
    if "search_question_bank" not in names:
        claims = tools.extract_numeric_claims(s.resume)
        return {"name": "search_question_bank", "arguments": {"query": claims[0] if claims else "评测集 样本"}}
    if "generate_questions" not in names:
        return {"name": "generate_questions", "arguments": {"n": 8}}
    return None


def _mock_final_call(s: loop.Session, steps: list):
    names = [x["tool"] for x in steps]
    if "score_session" not in names:
        return {"name": "score_session", "arguments": {}}
    if "rewrite_suggestions" not in names:
        return {"name": "rewrite_suggestions", "arguments": {}}
    if "finish" not in names:
        sc = rubric.summarize(s.records, [x.to_dict() for x in s.questions])
        return {"name": "finish", "arguments": {
            "summary": f"口径 {sc['koujing']}/5，证据 {sc['zhengju']}/5，归因 {sc['guiyin']}/5，共 {sc['turns']} 轮"}}
    return None


# ---------- 三个阶段 ----------

def agent_prep(session: loop.Session, max_steps: int = MAX_STEPS) -> AgentTrace:
    """准备阶段：模型自己决定调哪些工具，直到生成 8 条追问；没生成则兜底直接生成。"""
    trace = AgentTrace()
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": f"请开始审计。\n简历：\n{session.resume[:4000]}\nJD：\n{session.jd[:2000] or '（未提供）'}"},
    ]
    for _ in range(max_steps):
        if llm.is_mock():
            call = _mock_prep_call(session, trace.steps)
        else:
            try:
                out = llm.chat_tools(messages, TOOLS)
                call = out["tool_calls"][0] if out["tool_calls"] else None
            except Exception:  # noqa: BLE001  网络/超时：走下方兜底直接生成
                call = None
        if not call:
            break
        name, args = call["name"], call.get("arguments", {}) or {}
        obs = _run_tool(name, args, session)
        trace.steps.append({"tool": name, "args": args})
        cid = call.get("id") or f"call_{len(trace.steps)}"
        messages.append(_tool_msg(cid, name, args))
        messages.append({"role": "tool", "tool_call_id": cid, "content": obs[:4000]})
        if name == "generate_questions" and session.questions:
            break
    if not session.questions:  # 护栏：模型没调 generate_questions 也不至于空手
        session.questions = loop.generate_questions(session.resume, session.jd, session=session)
        trace.steps.append({"tool": "generate_questions(fallback)", "args": {"n": 8}})
    return trace


def agent_judge(session: loop.Session, q: loop.Question, answer: str, layer: int = 1) -> dict:
    """单步：让 Agent 调 judge_answer 工具判定一条回答；没调对就兜底直接判定。"""
    if llm.is_mock():
        call = {"name": "judge_answer", "arguments": {"qid": q.id, "answer": answer, "layer": layer}}
    else:
        messages = [
            {"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": f"用户对第 {q.id} 题（{q.type}）第 {layer} 层的回答是：{answer}\n请调用 judge_answer 判定。"},
        ]
        try:
            out = llm.chat_tools(messages, TOOLS)
            call = out["tool_calls"][0] if out["tool_calls"] else None
        except Exception:  # noqa: BLE001  网络/超时：不让页面挂住，直接走固定判定
            call = None
    if not call or call.get("name") != "judge_answer":
        return loop.judge(session, q, answer, layer=layer)
    args = call.get("arguments", {}) or {}
    return loop.judge(session, q, str(args.get("answer", answer)), layer=int(args.get("layer", layer)))


def agent_finalize(session: loop.Session, max_steps: int = 6):
    """收尾：模型依次调 score_session → rewrite_suggestions → finish；缺哪步补哪步。"""
    trace = AgentTrace()
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": "8 道题已答完。请依次调用 score_session、rewrite_suggestions、finish 完成收尾。"},
    ]
    score, sugg = None, None
    for _ in range(max_steps):
        if llm.is_mock():
            call = _mock_final_call(session, trace.steps)
        else:
            try:
                out = llm.chat_tools(messages, TOOLS)
                call = out["tool_calls"][0] if out["tool_calls"] else None
            except Exception:  # noqa: BLE001  网络/超时：走下方兜底直接算分
                call = None
        if not call:
            break
        name, args = call["name"], call.get("arguments", {}) or {}
        if name == "score_session":
            score = rubric.summarize(session.records, [x.to_dict() for x in session.questions])
            obs = json.dumps(score, ensure_ascii=False)
        elif name == "rewrite_suggestions":
            sugg = loop.rewrite_suggestions(session)
            obs = json.dumps(sugg, ensure_ascii=False)
        elif name == "finish":
            trace.summary = str(args.get("summary", ""))
            trace.steps.append({"tool": name, "args": args})
            break
        else:
            obs = json.dumps({"error": f"收尾阶段不需要 {name}"}, ensure_ascii=False)
        trace.steps.append({"tool": name, "args": args})
        cid = call.get("id") or f"call_{len(trace.steps)}"
        messages.append(_tool_msg(cid, name, args))
        messages.append({"role": "tool", "tool_call_id": cid, "content": obs[:4000]})
    if score is None:
        score = rubric.summarize(session.records, [x.to_dict() for x in session.questions])
    if sugg is None:
        sugg = loop.rewrite_suggestions(session)
    if not trace.summary:
        trace.summary = f"口径 {score['koujing']}/5，证据 {score['zhengju']}/5，归因 {score['guiyin']}/5"
    trace.score = score
    return trace, sugg

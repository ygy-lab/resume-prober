"""一次追问会话的状态与流程：生成追问 → 逐条作答/判定/追问下一层 → 评分卡 → 报告。"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import llm, prompts, rubric, tools

MAX_LAYERS = 3          # 单条最多追问到第 3 层
MAX_LLM_CALLS = 40      # 单会话调用上限（护栏，防失控）
DEFAULT_N = 8           # 默认生成 8 条追问


@dataclass
class Question:
    id: int
    quote: str
    type: str
    question: str
    why: str = ""

    def to_dict(self):
        return {"id": self.id, "quote": self.quote, "type": self.type, "question": self.question, "why": self.why}


@dataclass
class Session:
    resume: str
    jd: str = ""
    questions: list = field(default_factory=list)   # list[Question]
    records: list = field(default_factory=list)     # [{"qid","type","layer","answer","verdict"}]
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    @property
    def cost_cny(self) -> float:
        return (self.prompt_tokens * llm.price_in_per_m() + self.completion_tokens * llm.price_out_per_m()) / 1_000_000


def _account(s: Session, res: llm.LLMResult) -> None:
    s.calls += 1
    s.prompt_tokens += res.prompt_tokens
    s.completion_tokens += res.completion_tokens
    s.latency_s += res.latency_s
    if s.calls > MAX_LLM_CALLS:
        raise RuntimeError(f"单次会话调用超过 {MAX_LLM_CALLS} 次，已停止（护栏）")


def _norm_type(t: str) -> str:
    t = (t or "").strip()
    return t if t in rubric.TYPES else "口径"


def generate_questions(resume: str, jd: str = "", n: int = DEFAULT_N, company: str = "目标公司",
                       role: str = "AI 产品经理实习生", session: Session | None = None):
    """生成 n 条追问。真实模式调模型；MOCK 模式返回内置样例。"""
    resume, jd = tools.clean_text(resume), tools.clean_text(jd)
    if llm.is_mock():
        return [Question(**q) for q in _mock_questions(n)]
    msg = prompts.QUESTION_PROMPT.safe_substitute(
        company=company, role=role, n=n,
        resume=resume[:6000],
        jd=jd[:3000] or "（未提供，按通用 AI 产品岗面试官提问）",
    )
    data, res = llm.chat_json([{"role": "user", "content": msg}], max_tokens=2000)
    if session is not None:
        _account(session, res)
    qs = data.get("questions", []) if isinstance(data, dict) else []
    out = []
    for i, q in enumerate(qs[:n], start=1):
        if not isinstance(q, dict) or not q.get("question"):
            continue
        out.append(Question(
            id=i,
            quote=str(q.get("quote", ""))[:160],
            type=_norm_type(q.get("type")),
            question=str(q.get("question", "")),
            why=str(q.get("why", "")),
        ))
    if not out:
        raise RuntimeError("模型没有返回有效追问：检查 prompt 或换模型重试")
    return out


def judge(session: Session, q: Question, answer: str, layer: int = 1) -> dict:
    """判定一条回答；没答到且未到第 3 层时给出下一层追问。同时把这一轮记入 session.records。"""
    answer = tools.clean_text(answer)
    if llm.is_mock():
        j = _mock_judge(answer, layer)
    else:
        msg = prompts.JUDGE_PROMPT.safe_substitute(layer=layer, question=q.question, answer=answer)
        data, res = llm.chat_json([{"role": "user", "content": msg}], max_tokens=800)
        _account(session, res)
        verdict = str(data.get("verdict", "没答到")).strip()
        if verdict not in rubric.VERDICTS:
            verdict = "没答到"
        missing = data.get("missing", []) or []
        if not isinstance(missing, list):
            missing = [str(missing)]
        j = {
            "verdict": verdict,
            "missing": [str(x) for x in missing][:5],
            "followup": str(data.get("followup", "") or "").strip(),
        }
    if layer >= MAX_LAYERS or j["verdict"] == "答到了":
        j["followup"] = ""
    session.records.append({
        "qid": q.id, "type": q.type, "layer": layer,
        "answer": answer, "verdict": j["verdict"],
    })
    return j


def rewrite_suggestions(session: Session) -> dict:
    """改写建议 + 下一轮先准备（模型只写这两块，分数不归它管）。"""
    weak = rubric.weak_points(session.records, [q.to_dict() for q in session.questions])
    if llm.is_mock():
        return {
            "weak_points": [
                {
                    "quote": w["quote"] or "（未引用到原句）",
                    "problem": f"{w['type']}类问题追问到第 {w['max_layer']} 层仍未答到",
                    "rewrite": "在原句后补上：样本量、时间窗、判定口径、数据来源。",
                }
                for w in weak
            ],
            "next_prepare": [
                "把薄弱点的样本量和统计口径写成一句话",
                "准备一个被追问到第 3 层仍能回答的案例",
                "把每个数字的来源说清楚（后台 / 问卷 / 日志）",
            ],
        }
    qmap = {q.id: q for q in session.questions}
    lines = []
    for r in session.records:
        q = qmap.get(r["qid"])
        if not q:
            continue
        lines.append(f"[{q.type}·第{r['layer']}层] 问：{q.question}\n答：{r['answer']}\n判：{r['verdict']}")
    msg = prompts.REWRITE_PROMPT.safe_substitute(qa_text="\n".join(lines)[:6000])
    try:
        data, res = llm.chat_json([{"role": "user", "content": msg}], max_tokens=3000)
        _account(session, res)
        return {
            "weak_points": data.get("weak_points", []) or [],
            "next_prepare": data.get("next_prepare", []) or [],
        }
    except Exception as e:  # noqa: BLE001
        return {"weak_points": [], "next_prepare": [], "error": f"{type(e).__name__}: {e}"[:200]}


def build_report(session: Session, summary: dict, suggestions: dict) -> str:
    """把评分卡、薄弱点、改写建议拼成 Markdown 复盘报告。"""
    lines = [
        "# 追问机 · 复盘报告", "",
        "## 评分卡", "",
        f"- 口径完整度：{summary['koujing']} / 5",
        f"- 证据强度：{summary['zhengju']} / 5",
        f"- 归因深度：{summary['guiyin']} / 5",
        f"- 共回答 {summary['turns']} 轮，其中答到了 {summary['answered']} 轮；估算成本 {session.cost_cny:.3f} 元",
        "", "## 薄弱点 Top 3", "",
    ]
    if summary["weak"]:
        for i, w in enumerate(summary["weak"], 1):
            lines.append(f"{i}. [{w['type']}] {w['question']}（追问到第 {w['max_layer']} 层）")
            if w["quote"]:
                lines.append(f"   - 原句：{w['quote']}")
    else:
        lines.append("没有未答到的题。")
    lines += ["", "## 改写建议", ""]
    if suggestions.get("weak_points"):
        for w in suggestions["weak_points"]:
            lines.append(f"- 原句：{w.get('quote', '')}")
            lines.append(f"  - 问题：{w.get('problem', '')}")
            lines.append(f"  - 改写：{w.get('rewrite', '')}")
    else:
        if suggestions.get("error"):
            lines.append(f"（本轮改写建议生成失败：{suggestions['error']}）")
        else:
            lines.append("（本轮没有生成改写建议）")
    lines += ["", "## 下一轮先准备", ""]
    for q in suggestions.get("next_prepare", [])[:5]:
        lines.append(f"- {q}")
    return "\n".join(lines) + "\n"


# ---------- MOCK 数据（不联网、不花钱） ----------

_MOCK_QUESTIONS = [
    {"quote": "自建 200 条评测集与判定标准", "type": "口径", "question": "这 200 条评测集多少条 query？谁标的？准确率是 Top-1 命中还是人工判相关？", "why": "验证指标定义"},
    {"quote": "30 名学生实测", "type": "样本", "question": "30 名学生怎么选的？覆盖哪些专业？有没有对照组？", "why": "验证样本偏差"},
    {"quote": "推荐准确率从 60% 提升到 78%", "type": "归因", "question": "这 18 个百分点里，有多少来自换模型、多少来自数据？你怎么拆的？", "why": "验证归因是否成立"},
    {"quote": "上线首月 500 名用户，次日留存 45%", "type": "边界", "question": "如果书源三天不更新，你的产品方案是什么？", "why": "验证边界方案"},
    {"quote": "上线首月 500 名用户，次日留存 45%", "type": "口径", "question": "留存的分母是谁？有埋点吗？45% 怎么算的？", "why": "验证留存口径"},
    {"quote": "在 3 个学院做问卷", "type": "样本", "question": "问卷发了多少份？回收率多少？样本能代表全校吗？", "why": "验证样本代表性"},
    {"quote": "平均节省找书时间 2 天", "type": "归因", "question": "2 天怎么算的？是问卷自评还是行为数据？", "why": "验证数据来源"},
    {"quote": "支持 12 门课程、300 份笔记上传与检索", "type": "边界", "question": "并发上传会锁库吗？两个人同时传同名文件怎么办？", "why": "验证工程边界"},
]


def _mock_questions(n: int = DEFAULT_N):
    out = []
    for i in range(n):
        b = dict(_MOCK_QUESTIONS[i % len(_MOCK_QUESTIONS)])
        b["id"] = i + 1
        out.append(b)
    return out


def _mock_judge(answer: str, layer: int) -> dict:
    ok = len(answer) >= 18 and rubric.has_evidence(answer)
    if ok:
        return {"verdict": "答到了", "missing": [], "followup": ""}
    return {
        "verdict": "没答到",
        "missing": ["没有给出样本量 / 口径 / 来源"],
        "followup": "那这个数字的样本量、统计窗口和数据来源分别是什么？",
    }

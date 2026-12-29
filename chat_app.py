"""追问机 · 对话版（Agent 问答界面）。运行：streamlit run chat_app.py

和 app.py（分步版）的区别：像聊天一样，只看到一问一答；
背后由 agent_loop 的 function calling 选工具：抽数字 → 生成追问 → 判定 → 规则算分 → 改写建议。
"""
from __future__ import annotations

import os

import streamlit as st

from agent import agent_loop, llm, loop, rubric

st.set_page_config(page_title="追问机 · 对话版", page_icon="🎯", layout="centered")

# 部署到 Streamlit Cloud 时把 key 放在 Secrets 里；本地放 .env。两处都读。
try:
    for _k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # noqa: BLE001
    pass
llm.load_dotenv()


def _reset() -> None:
    ss = st.session_state
    ss.chat = []           # [{"role": "assistant"|"user", "content": "..."}]
    ss.stage = "input"     # input → qa → report
    ss.s = None
    ss.trace = []          # Agent 调过的工具
    ss.idx = 0             # 当前第几题（0 起）
    ss.layer = 1           # 当前第几层
    ss.cur_q = ""          # 当前问题（第 2 层起是追问）
    ss.summary = None
    ss.sugg = None
    ss.cost_calls = 0


if "chat" not in st.session_state:
    _reset()

ss = st.session_state

st.title("追问机 · 对话版")
st.caption("把简历贴给我。我只问简历里没有口径的数字，问到答不上来，再给你评分卡和改写建议。")

# ---------------- 侧边栏：Agent 步骤 / 费用 / 重置 ----------------
with st.sidebar:
    st.markdown("### Agent 工具调用")
    if ss.trace:
        for i, t in enumerate(ss.trace, 1):
            st.markdown(f"{i}. `{t['tool']}`")
    else:
        st.caption("还没开始。开始后这里会显示模型选了哪些工具。")
    if ss.s is not None:
        st.divider()
        st.caption(f"已调用模型 {ss.s.calls} 次｜估算成本 {ss.s.cost_cny:.3f} 元")
    st.divider()
    if st.button("重新开始"):
        _reset()
        st.rerun()


def _say(content: str, role: str = "assistant") -> None:
    ss.chat.append({"role": role, "content": content})


def _render_chat() -> None:
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])


# ---------------- 开始前的欢迎语 + 输入区 ----------------
if ss.stage == "input":
    if not ss.chat:
        _say(
            "你好，我是「追问机」。**把简历文字贴在下面**（JD 可选），我会挑出简历里没有口径的数字逐条追问。\n\n"
            "贴之前请把**姓名、电话、学校、公司名**换成占位符（如「张同学」「X 公司」）。"
            "对话内容会发送给模型接口用于生成追问，不会落盘保存。"
        )
    _render_chat()

    resume = st.text_area(
        "简历（粘贴文字）", height=220, key="resume_in",
        placeholder="把简历文字粘进来……只贴项目/实习经历段也可以（先替换姓名、电话、公司名）",
    )
    jd = st.text_area(
        "JD（可选）", height=110, key="jd_in",
        placeholder="粘贴岗位描述；不填则按通用 AI 产品岗提问",
    )
    mock = st.toggle("演示模式（不调用模型，用内置样例）", value=False, key="mock_in")
    if st.button("开始追问", type="primary", disabled=not resume.strip()):
        os.environ["MOCK"] = "1" if mock else ""
        with st.spinner("Agent 正在读简历、抽数字句、生成追问……"):
            s = loop.Session(resume=resume.strip(), jd=jd.strip())
            trace = agent_loop.agent_prep(s)
            ss.trace = [{"tool": x["tool"]} for x in trace.steps]
            ss.s = s
            ss.idx = 0
            ss.layer = 1
            q = s.questions[0]
            ss.cur_q = q.question
            _say(
                f"读完了，简历里挑出 **{len(s.questions)}** 个没有口径的地方。我们一条一条来。\n\n"
                f"---\n**第 1 / {len(s.questions)} 题 · `{q.type}` · 第 1 层**\n\n{q.question}\n\n"
                + (f"> 针对原句：{q.quote}" if q.quote else "")
            )
            ss.stage = "qa"
        st.rerun()

# ---------------- 对话作答 ----------------
elif ss.stage == "qa":
    _render_chat()
    answer = st.chat_input("输入你的回答，回车提交")
    if answer:
        _say(answer, "user")
        s = ss.s
        i, layer = ss.idx, ss.layer
        q = s.questions[i]
        qq = loop.Question(id=q.id, quote=q.quote, type=q.type, question=ss.cur_q, why=q.why)
        with st.chat_message("user"):
            st.markdown(answer)
        with st.chat_message("assistant"):
            with st.spinner("想一下……"):
                j = agent_loop.agent_judge(s, qq, answer, layer=layer)
            miss = "；".join(j["missing"]) if j["missing"] else ""
            head = f"判定：**{j['verdict']}**" + (f"｜还缺：{miss}" if miss else "")
            if j["followup"] and layer < loop.MAX_LAYERS:
                ss.layer = layer + 1
                ss.cur_q = j["followup"]
                _say(f"{head}\n\n**追问（第 {layer + 1} 层）**：{j['followup']}")
                st.markdown(f"{head}\n\n**追问（第 {layer + 1} 层）**：{j['followup']}")
            elif i + 1 < len(s.questions):
                ss.idx = i + 1
                ss.layer = 1
                nq = s.questions[i + 1]
                ss.cur_q = nq.question
                body = (
                    f"{head}\n\n---\n**第 {i + 2} / {len(s.questions)} 题 · `{nq.type}` · 第 1 层**\n\n{nq.question}"
                    + (f"\n\n> 针对原句：{nq.quote}" if nq.quote else "")
                )
                _say(body)
                st.markdown(body)
            else:
                _say(f"{head}\n\n---\n{len(s.questions)} 题答完了，我来算分、写改写建议。")
                st.markdown(f"{head}\n\n---\n{len(s.questions)} 题答完了，我来算分、写改写建议。")
                with st.spinner("Agent 正在算分、写改写建议……"):
                    trace, sugg = agent_loop.agent_finalize(s)
                    summary = trace.score
                    report = loop.build_report(s, summary, sugg)
                ss.trace += [{"tool": x["tool"]} for x in trace.steps]
                ss.summary, ss.sugg = summary, sugg
                _say(report)
                ss.stage = "report"
        st.rerun()

# ---------------- 结束：报告 + 下载 + 重开 ----------------
elif ss.stage == "report":
    _render_chat()
    st.download_button(
        "下载复盘报告（Markdown）",
        loop.build_report(ss.s, ss.summary, ss.sugg or {}),
        file_name="追问机_复盘报告.md",
        mime="text/markdown",
    )
    if st.button("重新开始"):
        _reset()
        st.rerun()

"""追问机 · Streamlit 页面。运行：streamlit run app.py"""
from __future__ import annotations

import os

import streamlit as st

from agent import llm, loop, rubric

st.set_page_config(page_title="追问机", page_icon="🎯", layout="centered")

# 部署到 Streamlit Cloud 时把 key 放在 Secrets 里；本地放 .env。两处都读。
try:
    for _k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # noqa: BLE001
    pass
llm.load_dotenv()

if "s" not in st.session_state:
    st.session_state.s = None
    st.session_state.stage = "input"
    st.session_state.idx = 0
    st.session_state.layer = 1
    st.session_state.cur_q = None
    st.session_state.last = None
    st.session_state.summary = None
    st.session_state.sugg = None

st.title("追问机")
st.caption("上传简历 + 粘贴 JD。它只做一件事：盯着简历里没有口径的数字追问，直到你答不上来。")

stage = st.session_state.stage

if stage == "input":
    st.info(
        "使用前请先把简历里的姓名、电话、学校、公司名换成占位符（如「张同学」「X 公司」）。"
        "本工具不保存简历：内容只存在本次会话内存，刷新或关闭页面即清空；作答时会发送给模型接口用于生成追问。"
    )
    resume = st.text_area(
        "简历（粘贴文字）", height=240,
        placeholder="把简历文字粘进来……只贴项目/实习经历段也可以（先替换姓名、电话、公司名）",
    )
    jd = st.text_area("JD（可选）", height=140, placeholder="粘贴岗位描述；不填则按通用 AI 产品岗提问")
    mock = st.toggle("演示模式（不调用模型，用内置样例）", value=False)
    if st.button("开始追问", type="primary", disabled=not resume.strip()):
        os.environ["MOCK"] = "1" if mock else ""
        with st.spinner("正在读简历、找数字……"):
            s = loop.Session(resume=resume.strip(), jd=jd.strip())
            s.questions = loop.generate_questions(s.resume, s.jd, n=8, session=s)
            st.session_state.s = s
            st.session_state.idx = 0
            st.session_state.layer = 1
            st.session_state.cur_q = s.questions[0].question
            st.session_state.last = None
            st.session_state.stage = "qa"
        st.rerun()

elif stage == "qa":
    s: loop.Session = st.session_state.s
    i = st.session_state.idx
    q = s.questions[i]
    layer = st.session_state.layer
    st.progress(i / len(s.questions), text=f"第 {i + 1} / {len(s.questions)} 条 · 第 {layer} 层")

    with st.container(border=True):
        st.markdown(f"**`{q.type}` {st.session_state.cur_q}**")
        if q.quote:
            st.caption(f"针对简历原句：{q.quote}")
        if q.why:
            st.caption(f"为什么问：{q.why}")

    if st.session_state.last:
        j = st.session_state.last
        st.info(f"上一条判定：**{j['verdict']}**" + (f"｜还缺：{'；'.join(j['missing'])}" if j["missing"] else ""))

    ans = st.text_area("你的回答", height=120, key=f"ans_{i}_{layer}")
    if st.button("提交回答", type="primary", disabled=not ans.strip()):
        qq = loop.Question(id=q.id, quote=q.quote, type=q.type, question=st.session_state.cur_q, why=q.why)
        j = loop.judge(s, qq, ans.strip(), layer=layer)
        if j["followup"] and layer < loop.MAX_LAYERS:
            st.session_state.last = j
            st.session_state.cur_q = j["followup"]
            st.session_state.layer = layer + 1
        else:
            nxt = i + 1
            st.session_state.last = None
            if nxt >= len(s.questions):
                st.session_state.summary = rubric.summarize(s.records, [x.to_dict() for x in s.questions])
                with st.spinner("生成改写建议……"):
                    st.session_state.sugg = loop.rewrite_suggestions(s)
                st.session_state.stage = "report"
            else:
                st.session_state.idx = nxt
                st.session_state.layer = 1
                st.session_state.cur_q = s.questions[nxt].question
        st.rerun()

elif stage == "report":
    s: loop.Session = st.session_state.s
    summary = st.session_state.summary
    sugg = st.session_state.sugg or {}
    report = loop.build_report(s, summary, sugg)

    st.subheader("评分卡")
    c1, c2, c3 = st.columns(3)
    c1.metric("口径完整度", f"{summary['koujing']} / 5")
    c2.metric("证据强度", f"{summary['zhengju']} / 5")
    c3.metric("归因深度", f"{summary['guiyin']} / 5")
    st.caption(f"共回答 {summary['turns']} 轮，答到了 {summary['answered']} 轮；估算成本 {s.cost_cny:.3f} 元")

    st.markdown("### 薄弱点 Top 3")
    if summary["weak"]:
        for n, w in enumerate(summary["weak"], 1):
            st.markdown(f"{n}. **[{w['type']}]** {w['question']}（追问到第 {w['max_layer']} 层）")
            if w["quote"]:
                st.caption(f"原句：{w['quote']}")
    else:
        st.success("没有未答到的题。")

    st.markdown("### 改写建议")
    if sugg.get("weak_points"):
        for w in sugg["weak_points"]:
            st.markdown(f"- 原句：{w.get('quote', '')}\n  - 问题：{w.get('problem', '')}\n  - 改写：{w.get('rewrite', '')}")
    if sugg.get("next_prepare"):
        st.markdown("### 下一轮先准备")
        for x in sugg["next_prepare"][:5]:
            st.markdown(f"- {x}")

    st.download_button("下载复盘报告（Markdown）", report, file_name="追问机_复盘报告.md", mime="text/markdown")
    if st.button("重新开始"):
        for k in ("s", "summary", "sugg", "last", "cur_q"):
            st.session_state[k] = None
        st.session_state.stage = "input"
        st.rerun()

# 追问机（resume-prober）

> 上传简历 + 粘贴 JD，它只做一件事：盯着简历里**没有口径的数字**追问到答不上来，然后给评分卡和改写建议。

## 它做什么

1. 输入简历文字 + JD（可选）；
2. 生成 8 条追问：**口径 / 样本 / 归因 / 边界** 四类，每条引用简历原句；
3. 你逐条作答 → 判定「答到了 / 没答到 / 答偏了」→ 没答到追问下一层（最多 3 层）；
4. 评分卡：口径完整度、证据强度、归因深度（**规则计算，模型不拍分**）；
5. 薄弱点 Top 3 + 改写建议 + 可复制的 Markdown 复盘报告。

## 快速开始（零安装先跑演示模式）

```bash
cd resume-prober
python -m venv .venv
source .venv/Scripts/activate          # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) 不花钱、不联网：用内置样例跑完一轮
MOCK=1 python cli.py --resume data/sample_resume.txt --jd data/sample_jd.txt --scripted
# PowerShell: $env:MOCK="1"; python cli.py --resume data/sample_resume.txt --jd data/sample_jd.txt --scripted

# 1b) Agent 模式：模型用 function calling 选工具（MOCK 下用脚本化计划代替）
MOCK=1 python cli.py --agent --resume data/sample_resume.txt --jd data/sample_jd.txt --scripted

# 2) 规则单测
python -m unittest discover -s tests -v

# 3) 接真实模型：复制 .env 并填入 key
cp .env.example .env
python cli.py --resume data/sample_resume.txt --jd data/sample_jd.txt

# 4) 起网页（两个界面，任选）
streamlit run app.py                    # 分步版：输入页 → 逐题页 → 报告页
streamlit run chat_app.py               # 对话版：像聊天，一问一答，侧边栏能看到 Agent 调了哪些工具
```

## 三种用法（别人怎么用）

| 方式 | 适合谁 | 需要什么 |
|---|---|---|
| ① 在线网页 | 不想安装 Python 的人 | 部署者：Streamlit Cloud + 一个 key；使用者：打开链接、粘贴简历 |
| ② 本地命令行 | 想在自己电脑上跑、用自己的 key | Python 3.10+、自己的 key |
| ③ MCP 接入 | 在 WorkBuddy / Claude Desktop / Cursor 等 Agent 客户端里用 | 一个支持 MCP 的客户端、自己的 key |

### ① 在线网页（推荐给同学和朋友）

部署见下节「部署到 Streamlit Community Cloud」。上线后把链接发给对方，对方只需三步：

1. 打开链接；
2. 粘贴简历正文（先把姓名、电话、学校、公司名替换为占位符）与 JD（可空），点「开始」；
3. 逐条作答，答完得到评分卡、薄弱点、改写建议，可下载 Markdown 复盘报告。

两个界面任选其一作为主文件部署：
- `app.py` 分步版：输入页 → 逐题页 → 报告页；
- `chat_app.py` 对话版：像和一个面试官聊天，只显示一问一答；侧边栏展示 Agent 在准备与收尾阶段自己选的工具（如 `extract_claims → search_question_bank → generate_questions`、`score_session → rewrite_suggestions → finish`）。

网页版用的是部署者的 key，费用由部署者承担；简历只存在本次会话内存里，刷新或关闭即清空。

### ② 本地命令行

见上面「快速开始」，把 `data/sample_resume.txt`、`data/sample_jd.txt` 换成自己的文件即可（`data/inputs/` 已在 `.gitignore` 里，不会误传）。

### ③ MCP 接入

```bash
pip install -r requirements-mcp.txt
```

然后在客户端配置里指向本仓库的 Python 与 `mcp_server.py`（路径换成你自己的）：

```json
{
  "mcpServers": {
    "resume-prober": {
      "command": "/path/to/resume-prober/.venv/Scripts/python.exe",
      "args": ["/path/to/resume-prober/mcp_server.py"],
      "env": { "PYTHONIOENCODING": "utf-8" }
    }
  }
}
```

`LLM_API_KEY` 写在仓库目录的 `.env` 里，不写进客户端配置。暴露 6 个工具：`extract_claims`、`search_question_bank`、`generate_questions`、`judge_answer`、`score_session`、`rewrite_suggestions`（后三个的模型调用需要 key）。

## 换模型只改 `.env` 三行

| 平台 | LLM_BASE_URL | LLM_MODEL | 备注 |
|---|---|---|---|
| DeepSeek（默认） | `https://api.deepseek.com` | `deepseek-flash` | 官方已下线 `deepseek-chat` / `deepseek-reasoner`，别用旧名字 |
| 阿里云百炼 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` | 新用户每模型 100 万 tokens 免费（90 天） |
| 火山方舟（豆包） | `https://ark.cn-beijing.volces.com/api/v3` | 控制台里的模型 / 接入点 ID | 每款语言模型 50 万 tokens 免费额度 |

三家都是 OpenAI 兼容接口，代码不用改。

## 部署到 Streamlit Community Cloud

1. 推到 GitHub（Public）；
2. share.streamlit.io → New app → 选仓库 / `main` / `app.py`；
3. Advanced settings → Secrets：

```toml
LLM_API_KEY = "sk-..."
LLM_BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-flash"
```

## 评测

- `eval/cases.csv`：评测集（`case_id, resume, jd, good_questions, weak_points`）
- `python eval/run_eval.py` 生成 `eval/outputs.csv`；人工把 `hit`、`weak_covered` 填 0/1；
- `python eval/run_eval.py --score` 输出**追问命中率**、**薄弱点召回率**；
- 成本与时延：`cli.py` 结束时会打印调用次数、估算成本、累计模型耗时。

## 目录结构

```
resume-prober/
  app.py              Streamlit 分步版页面（输入 → 逐题 → 报告）
  chat_app.py         Streamlit 对话版页面（聊天式问答 + 侧边栏 Agent 工具调用记录）
  cli.py              命令行版（先跑通它，再上网页）
  mcp_server.py       MCP Server 入口（把 6 个工具暴露给 DeepSeek Harness / Claude 等客户端）
  agent/
    llm.py            OpenAI 兼容客户端（DeepSeek / 通义 / 豆包），MOCK 模式
    prompts.py        三段 Prompt（追问生成 / 判定+追问 / 改写建议）
    rubric.py         评分规则（纯函数）
    tools.py          抽数字、追问库检索
    loop.py           固定流程（workflow）：会话流程、报告生成、护栏
    agent_loop.py     Agent 内核（function calling 选工具）：agent_prep / agent_judge / agent_finalize
  eval/               评测集与评测脚本
  data/               样例简历、样例 JD、追问库种子
  tests/              规则单测（12 个）
```

## 当前限制

- 只有文字版：没有语音、没有题目库模式；面试里问的是简历上的数字，不是通用面经题。
- 没有账号系统：网页版刷新即清空、不保存历史；报告靠手动下载。
- 改写建议里的数字如果记录里没有出现，会显示成 `【补：…】` 占位符，需要自己补真实口径。

## 不做清单

登录系统、语音面试、岗位抓取与投递、多 Agent 群面、App / 小程序。变体只进 Roadmap，不做。

## Roadmap

- v0.2：先抽数字（`extract_numeric_claims`）再生成追问；追问库检索（`search_cases`）接入 prompt；
- v0.3：Agent 内核（`agent_loop.py`，已可用 `--agent` 试跑）+ MCP Server 入口（`mcp_server.py`）+ 扣子/TRAE 轻量版发布版；
- v0.4：多 Agent 群面版；HR 批量审简历版；英文版。

## 注意

- 不要把 `.env` 和 `data/inputs/` 提交到 GitHub（`.gitignore` 已排除）；
- 简历数据请脱敏后再放进 `eval/` 或 README。

License: MIT

"""把追问机包成 MCP Server：任何支持 MCP 的 Agent 客户端都能调用。

装依赖：pip install -r requirements-mcp.txt   （mcp>=1.0；mcp 2.x 用 MCPServer，1.x 用 FastMCP，下面已兼容）

运行（通常由客户端自动拉起）：python mcp_server.py

客户端配置示例（WorkBuddy 的 ~/.workbuddy/mcp.json / Claude Desktop / Cursor）：
{
  "mcpServers": {
    "resume-prober": {
      "command": "C:/Users/91274/resume-prober/.venv/Scripts/python.exe",
      "args": ["C:/Users/91274/resume-prober/mcp_server.py"]
    }
  }
}
LLM_API_KEY 从同目录的 .env 读取（llm.load_dotenv），不需要写在客户端配置里。
"""
from __future__ import annotations

from pathlib import Path

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore

from agent import llm, loop, rubric, tools

ROOT = Path(__file__).resolve().parent
llm.load_dotenv(ROOT / ".env")
QUESTION_BANK = ROOT / "data" / "questions.jsonl"

mcp = _Server("resume-prober")


@mcp.tool()
def extract_claims(resume: str) -> list[str]:
    """从简历里抽出含数字或比率的句子（追问的靶子）。不调模型。"""
    return tools.extract_numeric_claims(resume)


@mcp.tool()
def search_question_bank(query: str, k: int = 3) -> list[dict]:
    """在追问库里检索相似的真实追问。不调模型。"""
    return tools.search_cases(query, k=k, path=QUESTION_BANK)


@mcp.tool()
def generate_questions(resume: str, jd: str = "", n: int = 8) -> list[dict]:
    """生成 n 条追问（口径/样本/归因/过程/边界），每条引用简历原句。需要 .env 里的 LLM_API_KEY。"""
    return [q.to_dict() for q in loop.generate_questions(resume, jd, n=n)]


@mcp.tool()
def judge_answer(question: str, answer: str, layer: int = 1, qtype: str = "口径") -> dict:
    """判定一条回答：答到了 / 没答到 / 答偏了，并给出下一层追问。需要 LLM_API_KEY。"""
    s = loop.Session(resume="", jd="")
    q = loop.Question(id=1, quote="", type=qtype, question=question)
    return loop.judge(s, q, answer, layer=layer)


@mcp.tool()
def score_session(records: list[dict], questions: list[dict]) -> dict:
    """用规则算分：口径完整度、证据强度、归因深度、薄弱点。不调模型。"""
    return rubric.summarize(records, questions)


@mcp.tool()
def rewrite_suggestions(records: list[dict], questions: list[dict]) -> dict:
    """生成薄弱点改写建议与下一轮先准备。需要 LLM_API_KEY。"""
    s = loop.Session(resume="", jd="", records=records)
    s.questions = [loop.Question(**q) for q in questions]
    return loop.rewrite_suggestions(s)


if __name__ == "__main__":
    mcp.run()

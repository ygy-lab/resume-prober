"""LLM 客户端：统一走 OpenAI 兼容接口（DeepSeek / 通义 / 豆包通用）。

换模型只改 .env 三行：LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
MOCK=1 时不联网、不花钱，用内置样例跑通全流程（单测与演示用）。
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

def price_in_per_m() -> float:
    """输入价（元 / 百万 tokens，仅用于成本估算；以官网为准）。"""
    return float(os.getenv("PRICE_IN_PER_M", "1.0"))


def price_out_per_m() -> float:
    """输出价（元 / 百万 tokens，仅用于成本估算；以官网为准）。"""
    return float(os.getenv("PRICE_OUT_PER_M", "2.0"))


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    truncated: bool = False   # True = 输出撞到 max_tokens 被截断（JSON 多半不完整）

    @property
    def cost_cny(self) -> float:
        return (self.prompt_tokens * price_in_per_m() + self.completion_tokens * price_out_per_m()) / 1_000_000


def load_dotenv(path: str | Path = ".env") -> None:
    """极简 .env 读取：KEY=VALUE；已存在的环境变量不覆盖。"""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def is_mock() -> bool:
    return os.getenv("MOCK", "").strip().lower() in ("1", "true", "yes")


def _strip_fence(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, flags=re.S)
    return m.group(1) if m else t


def extract_json(text: str):
    """从模型输出里取 JSON：去掉 ``` 围栏，再截取第一个 { 或 [ 到最后一个 } 或 ]。"""
    t = _strip_fence(text)
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        raise ValueError(f"模型输出里没有 JSON：{text[:200]}")
    start = min(starts)
    end = max(t.rfind("}"), t.rfind("]"))
    if end <= start:
        raise ValueError(f"JSON 不完整：{text[:200]}")
    return json.loads(t[start:end + 1])


def chat(messages, *, model=None, temperature=0.3, max_tokens=1500, json_mode=True) -> LLMResult:
    if is_mock():
        return LLMResult(text="{}", latency_s=0.0)
    from openai import OpenAI  # 延迟导入：MOCK 模式和单测不需要安装 openai

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("缺少 LLM_API_KEY：先 cp .env.example .env 并填入 key，或在终端 export LLM_API_KEY=...")
    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip(), timeout=60, max_retries=1)
    kwargs = dict(
        model=(model or os.getenv("LLM_MODEL", DEFAULT_MODEL).strip()),
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    resp = client.chat.completions.create(**kwargs)
    latency = time.time() - t0
    if resp is None or not getattr(resp, "choices", None):
        raise RuntimeError("模型接口返回空响应（choices 为空），请稍后重试")
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    return LLMResult(
        text=(choice.message.content if choice.message else "") or "",
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        latency_s=round(latency, 2),
        truncated=(getattr(choice, "finish_reason", None) == "length"),
    )


def chat_json(messages, *, retries: int = 1, **kw):
    """调模型 + 解析 JSON。

    失败重试（最多 retries 次）；若是被 max_tokens 截断，自动把 max_tokens 翻倍再试。
    返回 (data, LLMResult)；重试消耗的 tokens 也累加进返回的 LLMResult 里，成本不被低估。
    """
    last_err = None
    cur_kw = dict(kw)
    extra_in, extra_out, extra_s = 0, 0, 0.0
    for _ in range(retries + 1):
        try:
            res = chat(messages, json_mode=True, **cur_kw)
        except Exception as e:  # noqa: BLE001  网络/空响应等：重试
            last_err = e
            continue
        if res.truncated:  # 输出撞到 max_tokens：记成本、翻倍 max_tokens 重试
            extra_in += res.prompt_tokens
            extra_out += res.completion_tokens
            extra_s += res.latency_s
            last_err = ValueError(f"模型输出被 max_tokens={cur_kw.get('max_tokens')} 截断")
            cur_kw["max_tokens"] = min(int(cur_kw.get("max_tokens", 1500)) * 2, 8192)
            continue
        try:
            data = extract_json(res.text)
            res.prompt_tokens += extra_in
            res.completion_tokens += extra_out
            res.latency_s = round(res.latency_s + extra_s, 2)
            return data, res
        except Exception as e:  # noqa: BLE001  返回的不是合法 JSON：重试
            extra_in += res.prompt_tokens
            extra_out += res.completion_tokens
            extra_s += res.latency_s
            last_err = e
    raise RuntimeError(f"模型返回的不是合法 JSON：{last_err}")


def chat_tools(messages, tools, *, model=None, temperature=0.2, max_tokens=800):
    """OpenAI 兼容的 function calling：让模型自己选工具。

    返回 {"content": str, "tool_calls": [{"id", "name", "arguments"(dict)}]}。
    MOCK=1 时不联网，返回空 tool_calls（由 agent_loop 用脚本化计划代替）。
    """
    if is_mock():
        return {"content": "", "tool_calls": []}
    from openai import OpenAI

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("缺少 LLM_API_KEY：先 cp .env.example .env 并填入 key")
    client = OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip(), timeout=60, max_retries=1)
    resp = client.chat.completions.create(
        model=(model or os.getenv("LLM_MODEL", DEFAULT_MODEL).strip()),
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
        max_tokens=max_tokens,
    )
    msg = resp.choices[0].message if resp is not None and getattr(resp, "choices", None) else None
    if msg is None:
        raise RuntimeError("模型接口返回空响应（choices 为空），请稍后重试")
    calls = []
    for tc in (getattr(msg, "tool_calls", None) or []):
        try:
            args = json.loads(tc.function.arguments or "{}")
        except Exception:  # noqa: BLE001
            args = {}
        calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
    return {"content": msg.content or "", "tool_calls": calls}

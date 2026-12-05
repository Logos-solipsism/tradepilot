"""上下文压缩：阈值、摘要生成、降级、注入 system，以及 /chat 里的接线。

全离线：模型用桩，会话存储用内存后端，不发任何网络请求。
"""

from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import UpstreamError
from app.llm.client import FAKE_ANSWER, LlmResult, LlmUsage
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.base import trim_window
from app.session.compaction import (
    DEFAULT_KEEP_RECENT,
    DEFAULT_THRESHOLD,
    SUMMARY_HEADER,
    compact,
    inject_summary,
    should_compact,
)
from app.session.memory import MemorySessionStore

SECRET = "test-secret"

SUMMARY = "用户想买一双 40 码的跑步鞋，预算 300 元以内；已推荐过 7 号商品，用户嫌贵。"


def _history(count: int) -> list[dict]:
    """造 count 条 user/assistant 交替的历史，内容里带序号方便断言丢没丢对。"""
    out = []
    for i in range(count):
        role = "user" if i % 2 == 0 else "assistant"
        out.append({"role": role, "content": f"m{i}"})
    return out


class _SummarizingLlm:
    """把收到的 prompt 记下来，return 一段固定摘要。"""

    is_fake = False

    def __init__(self, summary: str = SUMMARY, fails: bool = False) -> None:
        self.summary = summary
        self.fails = fails
        self.prompts: list[list[dict]] = []

    async def complete(self, messages, *, tools=None):
        self.prompts.append(messages)
        if self.fails:
            raise UpstreamError("上游模型返回 HTTP 500")
        return LlmResult(content=self.summary, usage=LlmUsage())

    async def complete_stream(self, messages, *, tools=None):
        yield self.summary


class _CompactionFailsLlm(_SummarizingLlm):
    """只有压缩那一次调用失败，对话本身正常——用来验降级而不是验 502。"""

    async def complete(self, messages, *, tools=None):
        from app.session.compaction import SUMMARIZE_SYSTEM_PROMPT

        self.prompts.append(messages)
        if messages and messages[0].get("content") == SUMMARIZE_SYSTEM_PROMPT:
            raise UpstreamError("上游模型返回 HTTP 500")
        return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())


class _FakeLlm(_SummarizingLlm):
    """fake 模式：没有 key 时 LlmClient 就是这个状态，压缩必须跳过而不是用占位文案。"""

    is_fake = True


# ---------------------------------------------------------------- 纯函数部分


def test_should_compact_only_over_threshold():
    assert should_compact(_history(DEFAULT_THRESHOLD)) is False
    assert should_compact(_history(DEFAULT_THRESHOLD + 1)) is True
    assert should_compact(_history(3), threshold=2) is True
    # threshold <= 0 是关闭开关，不是"每轮都压"
    assert should_compact(_history(50), threshold=0) is False
    assert should_compact([], 0) is False


def test_default_threshold_stays_below_session_window():
    """阈值必须严格小于窗口：否则存储层先裁到窗口内，压缩永远不会触发。"""
    assert DEFAULT_THRESHOLD < Settings().session_window


def test_compact_summarizes_dropped_part_and_keeps_recent_verbatim():
    history = _history(14)
    llm = _SummarizingLlm()

    summary, kept = asyncio.run(compact(history, llm, keep_recent=6))

    assert summary == SUMMARY
    # 保留的是最近 6 条原文，逐字相同（不是摘要、不是重建的消息）
    assert kept == history[-6:]
    # 被丢弃的那 8 条进了摘要 prompt，保留的 6 条没有
    prompt_text = llm.prompts[0][-1]["content"]
    for message in history[:8]:
        assert message["content"] in prompt_text
    for message in history[-6:]:
        assert message["content"] not in prompt_text
    # 摘要请求是一次不带工具的纯文本调用
    assert len(llm.prompts) == 1
    assert [m["role"] for m in llm.prompts[0]] == ["system", "user"]


def test_compact_returns_no_summary_when_nothing_would_be_dropped():
    history = _history(4)
    llm = _SummarizingLlm()

    summary, kept = asyncio.run(compact(history, llm, keep_recent=6))

    # 一条都不会被丢：没有可压缩的东西，也就不该花那一次调用
    assert summary == ""
    assert kept == history
    assert llm.prompts == []


def test_compact_falls_back_to_trim_window_when_llm_fails():
    """压缩失败不能让请求挂掉：结果必须等于"没接压缩时本来会怎样"。"""
    history = _history(14)
    llm = _SummarizingLlm(fails=True)

    summary, kept = asyncio.run(compact(history, llm, keep_recent=6))

    assert summary == ""
    assert kept == trim_window(history, 6)


def test_compact_treats_empty_summary_as_failure():
    history = _history(14)

    summary, kept = asyncio.run(compact(history, _SummarizingLlm(summary="   "), keep_recent=6))

    # 空摘要拼进 system prompt 只会让提示词多一段空壳
    assert summary == ""
    assert kept == trim_window(history, 6)


def test_compact_skips_fake_mode_instead_of_faking_a_summary():
    history = _history(14)
    llm = _FakeLlm()

    summary, kept = asyncio.run(compact(history, llm, keep_recent=6))

    assert summary == ""
    assert kept == trim_window(history, 6)
    assert llm.prompts == []  # 一次模型调用都没发


def test_inject_summary_is_noop_without_summary():
    assert inject_summary("base", "") == "base"


def test_inject_summary_appends_after_system_prompt_with_marker():
    merged = inject_summary("base", SUMMARY)

    # 摘要拼成**同一段 system 文本**，不是一条新消息、也没有角色前缀
    assert merged == f"base\n\n{SUMMARY_HEADER}\n{SUMMARY}"
    assert merged.startswith("base")
    assert SUMMARY_HEADER in merged
    assert not merged.lstrip().startswith(("user:", "assistant:"))


# ---------------------------------------------------------------- /chat 接线


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


def ticket(user_id: int = 1) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def _client(llm, store=None) -> TestClient:
    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm,
        session_store=store or MemorySessionStore(window=40),
    )
    return TestClient(app)


def _seed(store: MemorySessionStore, count: int) -> None:
    asyncio.run(store.append(1, "s1", _history(count)))


def test_chat_below_threshold_does_not_compact():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD)

    with _client(llm, store) as c:
        r = c.post("/chat", json={"message": "hi", "session_id": "s1"},
                   headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    sent = llm.prompts[0]
    # 没压缩：system prompt 里没有摘要抬头，历史逐条都在
    assert SUMMARY_HEADER not in sent[0]["content"]
    assert [m["content"] for m in sent[1:-1]] == [f"m{i}" for i in range(DEFAULT_THRESHOLD)]


def test_chat_over_threshold_injects_summary_as_system_message():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with _client(llm, store) as c:
        r = c.post("/chat", json={"message": "那 41 码有吗", "session_id": "s1"},
                   headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    # 第 0 次调用是压缩，第 1 次才是真正的对话
    assert len(llm.prompts) == 2
    sent = llm.prompts[1]

    # 摘要进 system 消息，且 system 仍然只有一条、仍在最前面
    assert [m["role"] for m in sent].count("system") == 1
    assert sent[0]["role"] == "system"
    assert SUMMARY_HEADER in sent[0]["content"]
    assert SUMMARY in sent[0]["content"]

    # 中间那段被丢了，最近 DEFAULT_KEEP_RECENT 条原文还在
    tail = [f"m{i}" for i in range(DEFAULT_THRESHOLD + 2 - DEFAULT_KEEP_RECENT, DEFAULT_THRESHOLD + 2)]
    assert [m["content"] for m in sent[1:-1]] == tail
    # 角色顺序没乱：system → user → assistant → ... → 本轮 user
    roles = [m["role"] for m in sent]
    assert roles[1] == "user" and roles[-1] == "user"
    assert roles[1:-1] == ["user" if i % 2 == 0 else "assistant" for i in range(len(roles) - 2)]
    # 摘要没有被伪装成一条 user / assistant 消息：消息总数对得上
    assert len(sent) == 1 + DEFAULT_KEEP_RECENT + 1


def test_chat_degrades_to_trim_window_when_compaction_fails():
    """压缩挂了也要照常回答：降级路径的 messages 结构同样必须合法。"""
    llm = _CompactionFailsLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with _client(llm, store) as c:
        r = c.post("/chat", json={"message": "hi", "session_id": "s1"},
                   headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    assert r.json()["data"]["answer"]
    sent = llm.prompts[-1]
    assert SUMMARY_HEADER not in sent[0]["content"]
    # 降级的正是 trim_window 的结果，不多不少
    assert [m["content"] for m in sent[1:-1]] == [
        {"role": "user", "content": f"m{i}"}["content"]
        for i in range(DEFAULT_THRESHOLD + 2 - DEFAULT_KEEP_RECENT, DEFAULT_THRESHOLD + 2)
    ]


def test_chat_compaction_is_timed_as_its_own_stage(caplog):
    """压缩花的是额外的一次模型调用，耗时必须能从打点里单独看见。"""
    import json as _json

    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with caplog.at_level("INFO", logger="app.timing"):
        with _client(llm, store) as c:
            c.post("/chat", json={"message": "hi", "session_id": "s1"},
                   headers={"X-Internal-Ticket": ticket()})

    records = [_json.loads(rec.getMessage()) for rec in caplog.records
               if rec.name == "app.timing" and rec.getMessage().startswith("{")]
    record = records[-1]
    stages = {entry["stage"] for entry in record["stages"]}
    assert "session.compact" in stages
    assert "session.load" in stages

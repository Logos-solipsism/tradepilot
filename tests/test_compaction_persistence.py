"""上下文压缩持久化：跨请求摘要、增量游标、失败保留旧摘要、Redis 后端。

全离线：模型用桩，会话存储用 memory / 假 redis client。
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.client import FAKE_ANSWER, LlmResult, LlmUsage
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.base import CompactionState, compaction_key, session_key
from app.session.compaction import (
    DEFAULT_THRESHOLD,
    SUMMARIZE_SYSTEM_PROMPT,
    SUMMARY_HEADER,
)
from app.session.memory import MemorySessionStore
from app.session.redis_store import RedisSessionStore

SECRET = "test-secret"
SUMMARY = "用户想买一双 40 码的跑步鞋，预算 300 元以内；已推荐过 7 号商品，用户嫌贵。"


def _history(count: int) -> list[dict]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
        for i in range(count)
    ]


class _SummarizingLlm:
    """记录所有 prompt；对话调用返回 FAKE_ANSWER，压缩调用返回固定摘要或按配置失败。"""

    is_fake = False

    def __init__(self, summary: str = SUMMARY, fails: bool = False) -> None:
        self.summary = summary
        self.fails = fails
        self.prompts: list[list[dict]] = []

    def _is_summary(self, messages) -> bool:
        return bool(messages) and messages[0].get("content") == SUMMARIZE_SYSTEM_PROMPT

    async def complete(self, messages, *, tools=None):
        self.prompts.append(messages)
        if self._is_summary(messages):
            if self.fails:
                raise RuntimeError("summary upstream down")
            return LlmResult(content=self.summary, usage=LlmUsage())
        return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())

    async def complete_stream(self, messages, *, tools=None):
        yield FAKE_ANSWER


class _EchoingLlm(_SummarizingLlm):
    """摘要内容取自输入里出现过的 mN/qN 序号，方便断言滑出内容真的进了摘要。"""

    def __init__(self) -> None:
        super().__init__()

    async def complete(self, messages, *, tools=None):
        self.prompts.append(messages)
        if self._is_summary(messages):
            found = re.findall(r"[mq]\d+", messages[-1]["content"])
            return LlmResult(content="已覆盖:" + ",".join(found), usage=LlmUsage())
        return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())


class _FakeLlm(_SummarizingLlm):
    is_fake = True


def ticket(user_id: int = 1) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def _client(llm, store) -> TestClient:
    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm,
        session_store=store,
    )
    return TestClient(app)


def _seed(store, count: int, user_id: int = 1, session_id: str = "s1") -> None:
    asyncio.run(store.append(user_id, session_id, _history(count)))


def _post(c, user_id: int = 1, session_id: str = "s1", message: str = "hi"):
    return c.post(
        "/chat",
        json={"message": message, "session_id": session_id},
        headers={"X-Internal-Ticket": ticket(user_id)},
    )


def _summary_calls(llm) -> list[list[dict]]:
    return [p for p in llm.prompts if p and p[0].get("content") == SUMMARIZE_SYSTEM_PROMPT]


def _chat_prompt(llm) -> list[dict]:
    for prompt in reversed(llm.prompts):
        if prompt and prompt[0].get("content") != SUMMARIZE_SYSTEM_PROMPT:
            return prompt
    raise AssertionError("no chat call")


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


# ---------------------------------------------------------------- 持久化 / 增量


def test_summary_persists_across_requests_and_is_injected():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with _client(llm, store) as c:
        assert _post(c).status_code == 200
        assert len(_summary_calls(llm)) == 1
        second = _post(c, message="第二个问题")

    assert second.status_code == 200
    assert len(_summary_calls(llm)) == 1
    system = _chat_prompt(llm)[0]["content"]
    assert SUMMARY_HEADER in system
    assert SUMMARY in system
    saved = asyncio.run(store.load_compaction(1, "s1"))
    # 首次压缩覆盖到 8；后续 append 没有挤出窗口，游标保持 8
    assert saved == CompactionState(summary=SUMMARY, covered=8)


def test_no_repeated_compaction_until_enough_new_uncovered_messages():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with _client(llm, store) as c:
        for i in range(3):
            assert _post(c, message=f"q{i}").status_code == 200

    assert len(_summary_calls(llm)) == 1
    assert len(llm.prompts) == 4  # 1 次压缩 + 3 次对话


def test_compaction_only_feeds_messages_after_cursor():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)

    with _client(llm, store) as c:
        for i in range(5):
            assert _post(c, message=f"q{i}").status_code == 200

    calls = _summary_calls(llm)
    assert len(calls) == 2
    second_input = calls[1][-1]["content"]
    # 已被覆盖的旧消息原文不得再喂给压缩器
    for i in range(8):
        assert f": m{i}\n" not in second_input
        assert not second_input.endswith(f": m{i}")
    # 新滑出的部分在输入里
    assert ": m8" in second_input
    assert ": m9" in second_input
    # 旧摘要作为合并上下文一起带上
    assert SUMMARY in second_input


def test_failure_keeps_old_summary_in_prompt_and_storage():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=60)
    _seed(store, DEFAULT_THRESHOLD + 2)
    with _client(llm, store) as c:
        assert _post(c).status_code == 200
    before = asyncio.run(store.load_compaction(1, "s1"))
    assert before is not None and before.summary == SUMMARY

    asyncio.run(store.append(1, "s1", [{"role": "user", "content": f"n{i}"} for i in range(10)]))
    llm.fails = True
    with _client(llm, store) as c:
        r = _post(c, message="再问一句")

    assert r.status_code == 200
    assert r.json()["data"]["answer"]
    system = _chat_prompt(llm)[0]["content"]
    assert SUMMARY_HEADER in system and SUMMARY in system
    assert system.count(SUMMARY_HEADER) == 1
    assert asyncio.run(store.load_compaction(1, "s1")) == before


def test_empty_summary_keeps_old_summary_in_prompt_and_storage():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=60)
    _seed(store, DEFAULT_THRESHOLD + 2)
    with _client(llm, store) as c:
        assert _post(c).status_code == 200
    before = asyncio.run(store.load_compaction(1, "s1"))

    asyncio.run(store.append(1, "s1", [{"role": "user", "content": f"n{i}"} for i in range(10)]))
    llm.summary = "   "
    with _client(llm, store) as c:
        r = _post(c, message="再问一句")

    assert r.status_code == 200
    assert r.json()["data"]["answer"]
    system = _chat_prompt(llm)[0]["content"]
    assert SUMMARY_HEADER in system and SUMMARY in system
    assert asyncio.run(store.load_compaction(1, "s1")) == before


def test_fake_mode_does_not_compress_or_write_summary():
    llm = _FakeLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2)
    with _client(llm, store) as c:
        r = _post(c)
    assert r.status_code == 200
    assert asyncio.run(store.load_compaction(1, "s1")) is None
    assert len(llm.prompts) == 1
    assert SUMMARY_HEADER not in "".join(
        m["content"] for m in llm.prompts[0] if m["role"] == "system"
    )


def test_messages_evicted_from_window_are_absorbed_into_summary():
    llm = _EchoingLlm()
    store = MemorySessionStore(window=20)
    _seed(store, DEFAULT_THRESHOLD + 2)
    with _client(llm, store) as c:
        for i in range(8):
            assert _post(c, message=f"q{i}").status_code == 200

    # m0 早就滑出存储窗口，但它的内容仍在后续 system prompt 的摘要里
    assert all(m["content"] != "m0" for m in asyncio.run(store.load(1, "s1")))
    system = _chat_prompt(llm)[0]["content"]
    assert SUMMARY_HEADER in system
    assert ":m0" in system
    assert "m1" in system


def test_summary_is_isolated_by_user_and_session():
    llm = _SummarizingLlm()
    store = MemorySessionStore(window=40)
    _seed(store, DEFAULT_THRESHOLD + 2, user_id=1, session_id="s1")
    _seed(store, 2, user_id=1, session_id="s2")
    _seed(store, DEFAULT_THRESHOLD + 2, user_id=2, session_id="s1")

    with _client(llm, store) as c:
        assert _post(c, user_id=1, session_id="s1").status_code == 200
        assert _post(c, user_id=1, session_id="s2", message="hi").status_code == 200
        # s2 没有摘要，不应注入 u1/s1 的摘要
        assert SUMMARY_HEADER not in _chat_prompt(llm)[0]["content"]

    llm2 = _SummarizingLlm(summary="另一个用户的摘要")
    with _client(llm2, store) as c:
        assert _post(c, user_id=2, session_id="s1").status_code == 200
    assert SUMMARY not in _chat_prompt(llm2)[0]["content"]
    assert asyncio.run(store.load_compaction(1, "s1")) is not None
    assert asyncio.run(store.load_compaction(1, "s2")) is None
    assert asyncio.run(store.load_compaction(2, "s1")) is not None


def test_store_without_compaction_methods_degrades_to_old_behavior():
    class _Legacy:
        backend = "legacy"

        def __init__(self):
            self._data: dict[tuple[int, str], list[dict]] = {}

        async def load(self, user_id, session_id):
            return [dict(m) for m in self._data.get((user_id, session_id), [])]

        async def append(self, user_id, session_id, messages):
            self._data[(user_id, session_id)] = (
                self._data.get((user_id, session_id), []) + [dict(m) for m in messages]
            )[-40:]

        async def clear(self, user_id):
            self._data.clear()

    llm = _SummarizingLlm()
    store = _Legacy()
    store._data[(1, "s1")] = _history(DEFAULT_THRESHOLD + 2)
    with _client(llm, store) as c:
        assert _post(c).status_code == 200
        assert _post(c, message="again").status_code == 200
    assert len(_summary_calls(llm)) == 2


def test_memory_clear_and_isolation_of_compaction_state():
    store = MemorySessionStore(window=40)

    async def run():
        await store.save_compaction(1, "s1", CompactionState(summary="S1", covered=3))
        await store.save_compaction(1, "s2", CompactionState(summary="S2", covered=1))
        await store.save_compaction(2, "s1", CompactionState(summary="U2", covered=1))
        await store.clear(1)
        return (
            await store.load_compaction(1, "s1"),
            await store.load_compaction(1, "s2"),
            await store.load_compaction(2, "s1"),
        )

    assert asyncio.run(run()) == (None, None, CompactionState(summary="U2", covered=1))


# ---------------------------------------------------------------- Redis 后端


class _FakeRedis:
    def __init__(self):
        self.data: dict[str, str] = {}
        self.ttl: dict[str, int] = {}

    async def get(self, key):
        value = self.data.get(key)
        return value if isinstance(value, str) else None

    async def set(self, key, value, ex=None):
        self.data[key] = value
        if ex is not None:
            self.ttl[key] = ex

    async def scan_iter(self, match):
        for key in list(self.data):
            if fnmatch.fnmatch(key, match):
                yield key

    async def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)
            self.ttl.pop(key, None)

    async def ping(self):
        return True


def test_redis_compaction_roundtrip_clear_and_isolation():
    client = _FakeRedis()
    store = RedisSessionStore(client, window=20, ttl_days=7)

    async def run():
        await store.save_compaction(1, "s1", CompactionState(summary="S1", covered=4))
        state = await store.load_compaction(1, "s1")
        raw = json.loads(client.data[compaction_key(1, "s1")])
        ttl = client.ttl[compaction_key(1, "s1")]
        other = await store.load_compaction(2, "s1")
        await store.save_compaction(1, "s2", CompactionState(summary="S2", covered=1))
        await store.clear(1)
        return (
            state, raw, ttl, other,
            await store.load_compaction(1, "s1"),
            await store.load_compaction(1, "s2"),
        )

    state, raw, ttl, other, after, s2 = asyncio.run(run())
    assert state == CompactionState(summary="S1", covered=4)
    assert raw == {"summary": "S1", "covered": 4}
    assert compaction_key(1, "s1") == "tradepilot:session:1:s1:compaction"
    assert ttl == 7 * 86400
    assert other is None
    assert after is None and s2 is None


def test_redis_old_list_json_loads_and_append_shifts_cursor():
    client = _FakeRedis()
    store = RedisSessionStore(client, window=3, ttl_days=7)
    legacy = [{"role": "user", "content": f"m{i}"} for i in range(3)]
    client.data[session_key(1, "s1")] = json.dumps(legacy, ensure_ascii=False)

    async def run():
        loaded = await store.load(1, "s1")
        await store.save_compaction(1, "s1", CompactionState(summary="S", covered=2))
        await store.append(1, "s1", [
            {"role": "user", "content": "m3"},
            {"role": "assistant", "content": "m4"},
        ])
        return (
            loaded,
            await store.load_compaction(1, "s1"),
            await store.load(1, "s1"),
            json.loads(client.data[session_key(1, "s1")]),
        )

    loaded, after, hist, raw = asyncio.run(run())
    assert loaded == legacy
    assert after == CompactionState(summary="S", covered=0)
    assert [m["content"] for m in hist] == ["m2", "m3", "m4"]
    assert isinstance(raw, list)
    assert client.ttl[compaction_key(1, "s1")] == 7 * 86400


def test_redis_corrupt_compaction_degrades_to_none():
    client = _FakeRedis()
    store = RedisSessionStore(client)
    client.data[compaction_key(1, "s1")] = "not-json"

    assert asyncio.run(store.load_compaction(1, "s1")) is None

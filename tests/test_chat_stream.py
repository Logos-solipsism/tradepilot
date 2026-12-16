"""/chat 的 SSE 流式路径（TestClient 同步驱动，全离线）。

要钉住四件事：

1. 默认 `stream=false` 走老信封，**响应体形状一个字没变**；
2. `stream=true` 时 content-type 是 text/event-stream，且帧是 `data: {json}`；
3. 帧序列以 delta 开头、以 done 结尾，done 里带 session_id；
4. 上游失败时**在流里报 error 帧**，而不是半路断开让调用方去猜。
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import UpstreamError
from app.llm.client import FAKE_ANSWER
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.memory import MemorySessionStore

SECRET = "test-secret"


class _FakeLlm:
    """fake 模式的 LLM：complete() 与 complete_stream() 都给占位文案。"""

    is_fake = True

    async def complete(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmUsage

        return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())

    async def complete_stream(self, messages, *, tools=None):
        yield "这是"
        yield "流式的"
        yield "回答。"


class _BrokenStreamLlm(_FakeLlm):
    """非 fake 模式，但流式一轮中途抛错——模拟上游在流里挂掉。"""

    is_fake = False

    async def complete(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmUsage

        return LlmResult(content="", usage=LlmUsage())

    async def stream_round(self, messages, *, tools=None):
        from app.llm.client import LlmStreamChunk

        yield LlmStreamChunk(text="开头")
        raise UpstreamError("上游模型流式连接失败: ConnectError")


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


def ticket(user_id: int = 1) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def make_client(llm=None, store=None) -> TestClient:
    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm or _FakeLlm(),
        session_store=store or MemorySessionStore(),
    )
    return TestClient(app)


def _sse_frames(text: str) -> list[dict]:
    """把 SSE 响应体拆成 JSON 帧列表。"""
    out = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        out.append(json.loads(line[len("data:"):].strip()))
    return out


def test_stream_false_keeps_old_envelope_shape():
    """默认不带 stream 时，响应仍是老的 ApiEnvelope——Java 侧逐字解析不受影响。"""
    with make_client() as c:
        r = c.post(
            "/chat",
            json={"message": "hi"},
            headers={"X-Internal-Ticket": ticket()},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert body["code"] == 0
    # sources 是新增字段，但它是**加在末尾**的独立字段：老调用方按字段名读 answer/usage，
    # 不会被它影响。这条断言钉的是"字段集合"，所以它必须跟着契约一起变。
    assert set(body["data"]) == {"answer", "session_id", "tool_calls", "usage", "sources"}


def test_stream_true_returns_sse_with_delta_and_done():
    with make_client() as c:
        r = c.post(
            "/chat",
            json={"message": "hi", "stream": True},
            headers={"X-Internal-Ticket": ticket()},
        )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers.get("x-accel-buffering") == "no"

    frames = _sse_frames(r.text)
    assert frames, "SSE 响应里至少要有一帧"
    assert frames[0]["type"] == "delta"
    assert frames[-1]["type"] == "done"
    assert len(frames[-1]["session_id"]) == 36

    text = "".join(f["text"] for f in frames if f["type"] == "delta")
    assert text == "这是流式的回答。"


def test_stream_persists_session_before_done():
    """done 帧之前会话必须已经落盘：否则调用方拿 session_id 发下一句时历史还是空的。"""
    store = MemorySessionStore()
    with make_client(store=store) as c:
        r = c.post(
            "/chat",
            json={"message": "第一句", "stream": True},
            headers={"X-Internal-Ticket": ticket()},
        )
    sid = _sse_frames(r.text)[-1]["session_id"]

    # 只看公开接口：走一遍 load 就知道 done 之前有没有落盘。
    # 不用内部字段——那会把测试绑死在实现上，换个存储后端就红。
    history = asyncio.run(store.load(1, sid))
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "第一句"
    assert history[1]["content"] == "这是流式的回答。"

    # 再用同一个 session_id 发一轮非流式，确认能接上（上下文没断）
    with make_client(store=store) as c:
        c.post(
            "/chat",
            json={"message": "第二句", "session_id": sid},
            headers={"X-Internal-Ticket": ticket()},
        )
    after = asyncio.run(store.load(1, sid))
    assert [m["role"] for m in after] == ["user", "assistant", "user", "assistant"]


def test_stream_upstream_failure_emits_error_frame():
    """上游中途挂掉：要吐 error 帧，而不是让连接半路断掉。"""
    with make_client(llm=_BrokenStreamLlm()) as c:
        r = c.post(
            "/chat",
            json={"message": "hi", "stream": True},
            headers={"X-Internal-Ticket": ticket()},
        )
    frames = _sse_frames(r.text)
    assert frames[0]["type"] == "delta"
    assert frames[-1]["type"] == "error"
    assert "暂时不可用" in frames[-1]["message"]


def test_stream_requires_valid_ticket():
    with make_client() as c:
        r = c.post(
            "/chat",
            json={"message": "hi", "stream": True},
            headers={"X-Internal-Ticket": "1.2.3.deadbeef"},
        )
    assert r.status_code == 401


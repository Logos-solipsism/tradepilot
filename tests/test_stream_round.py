"""流式一轮只打一次模型：usage / tool_calls 累积 / 不重放（全离线）。"""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.loop import MAX_TOOL_ROUNDS, stream_final_answer
from app.config import Settings
from app.errors import UpstreamError
from app.llm.client import LlmClient, LlmResult, LlmStreamChunk, LlmUsage, ToolCall
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.memory import MemorySessionStore

SECRET = "test-secret"


class _StubToolbox:
    def __init__(self, result=('{"count":1,"items":[]}', True)) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    async def invoke(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result


class _StreamScriptLlm:
    """按轮脚本返回：每项是 (texts, result 或 Exception)。"""

    is_fake = False

    def __init__(self, script) -> None:
        self._script = list(script)
        self.rounds = 0
        self.messages_seen: list[list[dict]] = []
        self.tools_seen: list[object] = []

    async def stream_round(self, messages, *, tools=None):
        self.messages_seen.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        index = min(self.rounds, len(self._script) - 1)
        self.rounds += 1
        texts, result = self._script[index]
        for text in texts:
            yield LlmStreamChunk(text=text)
        if isinstance(result, Exception):
            raise result
        if result is not None:
            yield LlmStreamChunk(result=result)

    async def complete(self, messages, *, tools=None):
        raise AssertionError("流式路径不该再调用非流式 complete()")


async def _drain(llm, box=None, **kwargs):
    sink: dict = {}
    out = []
    async for chunk in stream_final_answer(
        llm, box or _StubToolbox(), [], "你好", sink=sink, **kwargs
    ):
        out.append(chunk)
    return "".join(out), sink


def test_direct_answer_calls_model_exactly_once():
    llm = _StreamScriptLlm(
        [(["你好，", "有什么可以帮你？"], LlmResult(content="你好，有什么可以帮你？", usage=LlmUsage(10, 20, 30)))]
    )
    answer, sink = asyncio.run(_drain(llm))
    assert answer == "你好，有什么可以帮你？"
    assert llm.rounds == 1
    assert (sink["usage"].input, sink["usage"].output, sink["usage"].total) == (10, 20, 30)
    assert llm.tools_seen == [llm.tools_seen[0]]  # 同一份 TOOL_SPECS
    assert llm.tools_seen[0]


def test_stream_round_with_tool_calls_executes_tool_then_answers():
    llm = _StreamScriptLlm(
        [
            (
                [],
                LlmResult(
                    content="",
                    usage=LlmUsage(5, 1, 6),
                    tool_calls=[ToolCall(id="c1", name="search_products", arguments='{"query":"跑步鞋"}')],
                ),
            ),
            (["找到", "商品 45"], LlmResult(content="找到商品 45", usage=LlmUsage(7, 2, 9))),
        ]
    )
    box = _StubToolbox()
    answer, sink = asyncio.run(_drain(llm, box))
    assert answer == "找到商品 45"
    assert box.calls == [("search_products", '{"query":"跑步鞋"}')]
    assert llm.rounds == 2
    # 第二轮上下文里要有 assistant(tool_calls) 与 tool 消息
    roles = [m["role"] for m in llm.messages_seen[1]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert (sink["usage"].input, sink["usage"].output, sink["usage"].total) == (12, 3, 15)
    assert [t.name for t in sink["traces"]] == ["search_products"]
    assert sink["traces"][0].ok is True


def test_preamble_with_tool_calls_is_kept_and_backfilled():
    llm = _StreamScriptLlm(
        [
            (
                ["我先查一下。"],
                LlmResult(
                    content="我先查一下。",
                    usage=LlmUsage(1, 1, 2),
                    tool_calls=[ToolCall(id="c1", name="search_products", arguments='{"query":"x"}')],
                ),
            ),
            (["结果在这里。"], LlmResult(content="结果在这里。", usage=LlmUsage(1, 1, 2))),
        ]
    )
    answer, _ = asyncio.run(_drain(llm))
    # 已吐文本不撤回、也不在最终回答里再生成一遍
    assert answer == "我先查一下。结果在这里。"
    assistant = next(m for m in llm.messages_seen[1] if m["role"] == "assistant")
    assert assistant["content"] == "我先查一下。"
    assert assistant["tool_calls"][0]["id"] == "c1"


def test_tool_failure_keeps_loop_and_usage_accumulates():
    llm = _StreamScriptLlm(
        [
            (
                [],
                LlmResult(
                    content="",
                    usage=LlmUsage(2, 1, 3),
                    tool_calls=[ToolCall(id="c1", name="search_products", arguments="{}")],
                ),
            ),
            (["暂时查不到。"], LlmResult(content="暂时查不到。", usage=LlmUsage(4, 2, 6))),
        ]
    )
    box = _StubToolbox(('{"error":"上游挂了"}', False))
    answer, sink = asyncio.run(_drain(llm, box))
    assert answer == "暂时查不到。"
    assert sink["traces"][0].ok is False
    assert sink["traces"][0].result == '{"error":"上游挂了"}'
    assert sink["usage"].total == 9


def test_max_rounds_caps_calls_and_ignores_finalize_tool_calls():
    loop_rounds = [
        (
            [],
            LlmResult(
                content="",
                usage=LlmUsage(1, 0, 1),
                tool_calls=[ToolCall(id=f"c{i}", name="search_products", arguments="{}")],
            ),
        )
        for i in range(MAX_TOOL_ROUNDS)
    ]
    llm = _StreamScriptLlm(
        [*loop_rounds, (["兜底结论。"], LlmResult(content="兜底结论。", usage=LlmUsage(1, 2, 3)))]
    )
    box = _StubToolbox()
    answer, sink = asyncio.run(_drain(llm, box))
    assert answer == "兜底结论。"
    assert llm.rounds == MAX_TOOL_ROUNDS + 1
    assert len(box.calls) == MAX_TOOL_ROUNDS
    assert len(sink["traces"]) == MAX_TOOL_ROUNDS


def test_stream_failure_after_delta_is_not_retried_in_loop():
    """一轮已经吐了 delta 之后出错：异常原样上抛，不重开一轮。"""
    llm = _StreamScriptLlm(
        [(["已经说了"], UpstreamError("流断了"))]
    )
    async def run():
        out = []
        try:
            async for chunk in stream_final_answer(llm, _StubToolbox(), [], "hi"):
                out.append(chunk)
        except UpstreamError:
            return out, True
        return out, False
    out, raised = asyncio.run(run())
    assert out == ["已经说了"]
    assert raised is True
    assert llm.rounds == 1


def test_adapter_without_deltas_still_yields_content_once():
    llm = _StreamScriptLlm([([], LlmResult(content="只给汇总", usage=LlmUsage(1, 1, 2)))])
    answer, _ = asyncio.run(_drain(llm))
    assert answer == "只给汇总"


# ---------------------------------------------------------------- SSE done 帧 usage

class _UsageSseLlm:
    is_fake = False

    async def stream_round(self, messages, *, tools=None):
        yield LlmStreamChunk(text="好的")
        yield LlmStreamChunk(
            result=LlmResult(content="好的", usage=LlmUsage(input=100, output=40, total=140))
        )


def test_sse_done_frame_usage_includes_streamed_round():
    ticket_mod.reset_nonce_cache()
    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=_UsageSseLlm(),
        session_store=MemorySessionStore(),
    )
    try:
        with TestClient(app) as c:
            r = c.post(
                "/chat",
                json={"message": "hi", "stream": True},
                headers={"X-Internal-Ticket": sign(1, secret=SECRET, ts=int(time.time()))},
            )
    finally:
        ticket_mod.reset_nonce_cache()
    frames = [json.loads(line[len("data:"):].strip()) for line in r.text.splitlines() if line.startswith("data:")]
    done = frames[-1]
    assert done["type"] == "done"
    assert done["usage"] == {"input": 100, "output": 40, "total": 140}


# ---------------------------------------------------------------- LlmClient 流式解析

def _client_settings(**overrides) -> Settings:
    base = dict(
        internal_secret="test-secret",
        llm_base_url="https://llm.test/v1",
        llm_api_key="sk-test",
        llm_model="test-model",
        llm_timeout_seconds=1.0,
        llm_max_attempts=1,
    )
    base.update(overrides)
    return Settings(**base)


def _sse_body(chunks: list[dict]) -> bytes:
    lines = ["data: " + json.dumps(c, ensure_ascii=False) for c in chunks]
    lines.append("data: [DONE]")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_stream_round_body_has_include_usage_and_accumulates_tool_arguments():
    seen: list[dict] = []
    body = _sse_body(
        [
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1", "function": {"name": "search_products", "arguments": "{\"query\":"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"跑步鞋\"}"}}]}}]},
            {"choices": [{"delta": {"content": "查"}}]},
            {"choices": [{"delta": {"content": "询中"}}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    client = LlmClient(_client_settings(), transport=httpx.MockTransport(handler))

    async def run():
        texts, result = [], None
        async for event in client.stream_round(
            [{"role": "user", "content": "hi"}], tools=[{"type": "function"}]
        ):
            if event.text:
                texts.append(event.text)
            if event.result is not None:
                result = event.result
        return texts, result

    texts, result = asyncio.run(run())
    assert texts == ["查", "询中"]
    assert result is not None
    assert result.content == "查询中"
    assert (result.usage.input, result.usage.output, result.usage.total) == (12, 7, 19)
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("call-1", "search_products", '{"query":"跑步鞋"}')
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert seen[0]["tools"] == [{"type": "function"}]


@pytest.mark.parametrize(
    ("tail", "error"),
    [
        (b"", r"\[DONE\]"),
        (b'data: {"choices":\n\ndata: [DONE]\n\n', "JSON"),
    ],
    ids=["missing-done", "malformed-json"],
)
def test_stream_round_rejects_incomplete_response(tail, error):
    body = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b'data: {"choices":[],"usage":{"total_tokens":19}}\n\n' + tail
    )
    client = LlmClient(
        _client_settings(),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)),
    )
    events = []

    async def run():
        async for event in client.stream_round([{"role": "user", "content": "hi"}]):
            events.append(event)

    with pytest.raises(UpstreamError, match=error):
        asyncio.run(run())
    assert events == [LlmStreamChunk(text="hi")]


def test_stream_round_no_retry_after_delta():
    calls = 0

    class _Broken(httpx.AsyncByteStream):
        def __init__(self, first: bytes) -> None:
            self._first = first

        async def __aiter__(self):
            yield self._first
            raise httpx.ReadTimeout("broke mid-stream")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        first = ("data: " + json.dumps({"choices": [{"delta": {"content": "已吐"}}]}, ensure_ascii=False) + "\n").encode("utf-8")
        return httpx.Response(200, stream=_Broken(first))

    client = LlmClient(_client_settings(llm_max_attempts=3), transport=httpx.MockTransport(handler))

    async def run():
        seen = []
        try:
            async for event in client.stream_round([{"role": "user", "content": "hi"}]):
                if event.text:
                    seen.append(event.text)
        except UpstreamError:
            return seen, True
        return seen, False

    seen, raised = asyncio.run(run())
    assert seen == ["已吐"]
    assert raised is True
    assert calls == 1

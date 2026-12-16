"""LlmClient 有界重试：全离线，httpx.MockTransport 注入。"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.config import Settings
from app.errors import UpstreamError
from app.llm.client import LlmClient


def _settings(**overrides) -> Settings:
    base = dict(
        internal_secret="test-secret",
        llm_base_url="https://llm.test/v1",
        llm_api_key="sk-test",
        llm_model="test-model",
        llm_timeout_seconds=1.0,
        # 退避设 0：测试只关心重试次数，不该真的睡
        llm_max_attempts=3,
        llm_retry_backoff_seconds=0.0,
    )
    base.update(overrides)
    return Settings(**base)


def _ok_body(content: str = "hello") -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _sse(chunks: list[str]) -> bytes:
    lines = []
    for text in chunks:
        lines.append(
            "data: " + __import__("json").dumps(
                {"choices": [{"delta": {"content": text}}]}, ensure_ascii=False
            )
        )
    lines.append("data: [DONE]")
    return ("\n".join(lines) + "\n").encode("utf-8")


class _BrokenStream(httpx.AsyncByteStream):
    """先吐一段 SSE，再在中途抛超时：模拟"已经吐过 delta 之后"的失败。"""

    def __init__(self, first: bytes) -> None:
        self._first = first

    async def __aiter__(self):
        yield self._first
        raise httpx.ReadTimeout("stream broke mid-way")


async def _collect_stream(client: LlmClient) -> list[str]:
    return [chunk async for chunk in client.complete_stream([{"role": "user", "content": "hi"}])]


def test_500_twice_then_200_succeeds_and_retries():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=_ok_body("recovered"))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert result.content == "recovered"
    assert len(calls) == 3


def test_429_is_retried_then_succeeds():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json=_ok_body("ok"))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert result.content == "ok"
    assert len(calls) == 2


def test_400_is_not_retried():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(400, json={"error": "bad request"})

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(UpstreamError) as exc:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert "400" in str(exc.value)
    assert len(calls) == 1


def test_timeout_is_retried_then_succeeds():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=_ok_body("after timeout"))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    result = asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert result.content == "after timeout"
    assert len(calls) == 3


def test_attempts_one_means_no_retry():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={"error": "down"})

    client = LlmClient(_settings(llm_max_attempts=1), transport=httpx.MockTransport(handler))
    with pytest.raises(UpstreamError) as exc:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert "503" in str(exc.value)
    assert len(calls) == 1


def test_exhausted_retries_raise_upstream_error_with_status():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(502, json={"error": "bad gateway"})

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(UpstreamError) as exc:
        asyncio.run(client.complete([{"role": "user", "content": "hi"}]))

    assert "502" in str(exc.value)
    assert len(calls) == 3


def test_stream_retries_before_any_delta_and_succeeds():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, content=_sse(["你好", "，世界"]))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    chunks = asyncio.run(_collect_stream(client))

    assert chunks == ["你好", "，世界"]
    assert len(calls) == 2


def test_stream_failure_after_delta_does_not_retry_and_emits_once():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, stream=_BrokenStream(_sse(["已经吐出的内容"])[:-len("data: [DONE]\n")]))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))

    async def run() -> tuple[list[str], UpstreamError | None]:
        seen: list[str] = []
        try:
            async for chunk in client.complete_stream([{"role": "user", "content": "hi"}]):
                seen.append(chunk)
        except UpstreamError as exc:
            return seen, exc
        return seen, None

    seen, error = asyncio.run(run())

    assert seen == ["已经吐出的内容"]
    assert error is not None
    assert "流式" in str(error)
    assert len(calls) == 1


def test_retry_after_integer_seconds_is_respected():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "slow down"}, headers={"Retry-After": "1"})
        return httpx.Response(200, json=_ok_body("ok"))

    client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
    slept: list[float] = []
    original_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        await original_sleep(0)

    async def run():
        import app.llm.client as mod

        prev = mod.asyncio.sleep
        mod.asyncio.sleep = fake_sleep
        try:
            return await client.complete([{"role": "user", "content": "hi"}])
        finally:
            mod.asyncio.sleep = prev

    result = asyncio.run(run())
    assert result.content == "ok"
    assert slept == [1.0]


def test_backoff_is_exponential_and_capped_at_two_seconds():
    client = LlmClient(_settings())
    assert client._backoff_seconds(1) == 0.0
    assert LlmClient(_settings(llm_retry_backoff_seconds=0.2))._backoff_seconds(1) == 0.2
    assert LlmClient(_settings(llm_retry_backoff_seconds=0.2))._backoff_seconds(2) == 0.4
    assert LlmClient(_settings(llm_retry_backoff_seconds=0.2))._backoff_seconds(10) == 2.0


def test_settings_validate_attempts_and_backoff():
    with pytest.raises(ValueError):
        Settings(llm_max_attempts=0)
    with pytest.raises(ValueError):
        Settings(llm_retry_backoff_seconds=-0.1)

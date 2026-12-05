"""采样参数（temperature / top_p）：请求体字段、取值范围校验、默认值。

全离线：httpx.MockTransport 注入，禁止真打网络。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm.client import FAKE_ANSWER, LlmClient


def _settings(**overrides) -> Settings:
    base = dict(
        internal_secret="test-secret",
        llm_base_url="https://llm.test/v1",
        llm_api_key="sk-test",
        llm_model="test-model",
        llm_timeout_seconds=1.0,
    )
    base.update(overrides)
    return Settings(**base)


def _ok_body(content: str = "hello") -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _capture(body: dict | None = None):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=body or _ok_body())

    return seen, handler


# ---------------------------------------------------------------- 默认值


def test_defaults_are_temperature_zero_and_top_p_one():
    settings = Settings()

    # 0.0 = 贪心解码：同样的历史 + 同样的问句必须给出同样的商品推荐，否则没法复盘
    assert settings.llm_temperature == 0.0
    assert settings.llm_top_p == 1.0


def test_defaults_flow_into_complete_request_body():
    seen, handler = _capture()

    asyncio.run(
        LlmClient(_settings(), transport=httpx.MockTransport(handler))
        .complete([{"role": "user", "content": "hi"}])
    )

    assert seen[0]["temperature"] == 0.0
    assert seen[0]["top_p"] == 1.0


def test_defaults_flow_into_complete_stream_request_body():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        # 流式响应是 SSE 帧，不是一整个 JSON body
        body = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body)

    async def run():
        client = LlmClient(_settings(), transport=httpx.MockTransport(handler))
        return [chunk async for chunk in client.complete_stream([{"role": "user", "content": "x"}])]

    assert asyncio.run(run()) == ["hi"]
    assert seen[0]["stream"] is True
    assert seen[0]["temperature"] == 0.0
    assert seen[0]["top_p"] == 1.0


# ---------------------------------------------------------------- 生效与取值范围


def test_configured_values_are_sent_verbatim():
    seen, handler = _capture()

    asyncio.run(
        LlmClient(_settings(llm_temperature=0.7, llm_top_p=0.9),
                  transport=httpx.MockTransport(handler))
        .complete([{"role": "user", "content": "hi"}])
    )

    assert seen[0]["temperature"] == 0.7
    assert seen[0]["top_p"] == 0.9


@pytest.mark.parametrize("bad", [-0.1, 2.01, 3.0, float("nan"), float("inf")])
def test_temperature_out_of_range_is_rejected_at_construction(bad):
    """越界必须在构造期报错，而不是透传给上游换一个 400 回来。"""
    with pytest.raises(ValueError) as exc:
        Settings(llm_temperature=bad)
    assert "LLM_TEMPERATURE" in str(exc.value)


@pytest.mark.parametrize("bad", [-0.01, 1.01, 2.0, float("nan")])
def test_top_p_out_of_range_is_rejected_at_construction(bad):
    with pytest.raises(ValueError) as exc:
        Settings(llm_top_p=bad)
    assert "LLM_TOP_P" in str(exc.value)


def test_boundary_values_are_accepted():
    assert Settings(llm_temperature=0.0, llm_top_p=0.0).llm_top_p == 0.0
    assert Settings(llm_temperature=2.0, llm_top_p=1.0).llm_temperature == 2.0


def test_invalid_value_never_reaches_the_wire():
    """校验发生在构造期：配置非法时连客户端都造不出来，不存在"带着坏值发请求"。"""
    seen, handler = _capture()

    with pytest.raises(ValueError):
        LlmClient(_settings(llm_temperature=9.9), transport=httpx.MockTransport(handler))

    assert seen == []


def test_sampling_exposes_effective_parameters_for_logging_and_tests():
    client = LlmClient(_settings(llm_temperature=1.5, llm_top_p=0.5))

    assert client.sampling == {"temperature": 1.5, "top_p": 0.5}
    assert LlmClient(_settings()).sampling == {"temperature": 0.0, "top_p": 1.0}


def test_fake_mode_still_makes_no_request_with_sampling_configured():
    seen, handler = _capture()

    result = asyncio.run(
        LlmClient(_settings(llm_api_key="", llm_temperature=1.2),
                  transport=httpx.MockTransport(handler))
        .complete([{"role": "user", "content": "hi"}])
    )

    assert result.content == FAKE_ANSWER
    assert seen == []

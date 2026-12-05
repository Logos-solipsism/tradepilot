"""大模型客户端：直接打 OpenAI 兼容的 /chat/completions（不引 openai SDK）。

LLM_API_KEY 为空时进入 **fake 模式**：不发任何网络请求，返回固定占位文案，
usage 全 0，/health 报 llm="fake"。这与后端既有决策"宁可降级也不让应用起不来"一致。

注意：fake 文案只用于本地开发占位，**不允许**在生产把它悄悄换成正常回复。

工具调用：tool_calls 里的 arguments 原样透传（模型给的原始 JSON 字符串），
本模块不解析、不校验，那是工具层（app/tools/）的事。
"""

from __future__ import annotations

import logging
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from app.config import Settings
from app.errors import UpstreamError

log = logging.getLogger(__name__)

FAKE_ANSWER = "[dev] 模型未配置，这是本地占位回复。"


@dataclass(frozen=True)
class LlmUsage:
    input: int = 0
    output: int = 0
    total: int = 0


@dataclass(frozen=True)
class ToolCall:
    """模型发起的一次工具调用。

    arguments 是模型给的**原始 JSON 字符串**，这里原样透传：解析失败也要如实记下来，
    因为它既是工具层的输入，也是回给调用方做审计的证据。
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LlmResult:
    content: str
    usage: LlmUsage = LlmUsage()
    tool_calls: list[ToolCall] = field(default_factory=list)


def _as_int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def _parse_tool_calls(raw) -> list[ToolCall]:
    """把上游的 tool_calls 归一成 ToolCall 列表。

    上游字段可能是 None、可能是别的类型、也可能混进残项：这里的策略是"取不出来的就不算
    一次工具调用"，宁可让模型少调一次工具，也不让半条记录漏到工具层去炸掉整个请求。
    """
    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            # 少数上游直接回对象；统一成字符串，工具层只认一种输入形状
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = item.get("id")
        calls.append(
            ToolCall(
                id=call_id if isinstance(call_id, str) else "",
                name=name,
                arguments=arguments,
            )
        )
    return calls


class LlmClient:
    """一个实例 = 一份配置。每次调用自建 AsyncClient，调用结束即关闭。"""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport

    @property
    def is_fake(self) -> bool:
        return self._settings.llm_is_fake

    @property
    def sampling(self) -> dict:
        """本次请求会带上的采样参数。

        默认 temperature=0.0 的理由（**可复现**）写在 `Settings` 的字段注释里；
        这里单独暴露一份是为了让"这一轮到底用了什么温度"可以被日志与测试直接读到，
        不必去翻构造配置再猜。
        取值范围已在 Settings.__post_init__ 校验，越界在构造期就抛，不会走到这里。
        """
        return {
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
        }

    async def complete(
        self, messages: list[dict], *, tools: list[dict] | None = None
    ) -> LlmResult:
        if self.is_fake:
            return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())

        payload = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
        }
        # tools 为空时 payload 与加工具前逐字相同：不给上游凭空多出两个字段
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._settings.llm_timeout_seconds, transport=self._transport
            ) as client:
                response = await client.post(
                    self._settings.chat_completions_url, json=payload, headers=headers
                )
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                f"上游模型超时({self._settings.llm_timeout_seconds}s): {type(exc).__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(f"上游模型连接失败: {type(exc).__name__}") from exc

        if response.status_code < 200 or response.status_code >= 300:
            # 只报状态码，不回传上游报文（可能含 key 或用户数据）
            raise UpstreamError(f"上游模型返回 HTTP {response.status_code}")

        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamError("上游模型返回的不是合法 JSON") from exc
        return self._parse(body)

    @staticmethod
    def _parse(body) -> LlmResult:
        if not isinstance(body, dict):
            raise UpstreamError("上游模型返回结构不符: 顶层不是对象")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise UpstreamError("上游模型返回结构不符: choices 缺失或为空")
        first = choices[0]
        if not isinstance(first, dict):
            raise UpstreamError("上游模型返回结构不符: choices[0] 不是对象")
        message = first.get("message")
        if not isinstance(message, dict):
            raise UpstreamError("上游模型返回结构不符: message 缺失")
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        content = message.get("content")
        if content is None:
            # OpenAI 兼容协议里"只调工具不答话"会返回 content=null：
            # 只有确实带了工具调用才允许，否则仍按结构不符处理
            if not tool_calls:
                raise UpstreamError("上游模型返回结构不符: content 不是字符串")
            content = ""
        elif not isinstance(content, str):
            raise UpstreamError("上游模型返回结构不符: content 不是字符串")
        usage_raw = body.get("usage")
        usage = usage_raw if isinstance(usage_raw, dict) else {}
        return LlmResult(
            content=content,
            usage=LlmUsage(
                input=_as_int(usage.get("prompt_tokens")),
                output=_as_int(usage.get("completion_tokens")),
                total=_as_int(usage.get("total_tokens")),
            ),
            tool_calls=tool_calls,
        )

    async def complete_stream(
        self, messages: list[dict], *, tools: list[dict] | None = None
    ) -> AsyncIterator[str]:
        """流式调用：逐块吐出增量文本，结束时不再返回汇总对象。

        <p><b>为什么单独开一个方法而不是给 complete() 加 stream 参数</b>：
        两者的<b>返回值形状不同</b>——complete 返回 LlmResult（含 usage 与 tool_calls），
        complete_stream 只能吐文本增量，usage 要等上游最后一个 chunk 才完整、tool_calls
        在流式下需要跨 chunk 拼接。混在一个方法里会让调用方到处判断"这次是哪种形状"。
        所以分开：**非流式路径一个字都没改**，流式是新增的独立入口。

        <p><b>为什么流式只用在最终回答，不用在 plan 节点</b>：plan 要的是结构化的
        tool_calls，流式解析 tool_calls 需要累积 JSON 片段、还要处理半截 JSON，
        收益（首字快）在这个节点上没有意义——它本来就不产出给用户看的文本。
        所以：**plan / finalize 走 complete()，只有最终答案那条链路走本方法。**

        <p>fake 模式（无 key）依然短路：吐一次占位文案，不发任何网络请求。
        """
        if self.is_fake:
            yield FAKE_ANSWER
            return

        # 两条路径带同一对采样参数：一致性按"最终回答"验收，
        # 流式与非流式给出不同的商品推荐就等于同一个问题有两个答案
        payload = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._settings.llm_timeout_seconds, transport=self._transport
            ) as client:
                async with client.stream(
                    "POST", self._settings.chat_completions_url, json=payload, headers=headers
                ) as response:
                    if response.status_code < 200 or response.status_code >= 300:
                        # 流式不会自动读 body：先读完再抛，避免连接泄露，
                        # 且同样只报状态码、不回传上游报文。
                        await response.aread()
                        raise UpstreamError(f"上游模型返回 HTTP {response.status_code}")
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[len("data:"):].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            # 单个 chunk 解析失败不中断整条流：丢掉这一块继续。
                            # 半个 JSON 是上游偶发行为，为它把已经吐出去的内容作废不划算。
                            continue
                        delta = self._delta_text(chunk)
                        if delta:
                            yield delta
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                f"上游模型流式超时({self._settings.llm_timeout_seconds}s): {type(exc).__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(f"上游模型流式连接失败: {type(exc).__name__}") from exc

    @staticmethod
    def _delta_text(chunk) -> str:
        """从流式 chunk 里取出增量文本；结构不符或没有文本时返回空串。

        流式下"取不出来"和"没有文本"是一回事：**都不该中断整条流**。
        """
        if not isinstance(chunk, dict):
            return ""
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        delta = first.get("delta")
        if not isinstance(delta, dict):
            return ""
        content = delta.get("content")
        return content if isinstance(content, str) else ""

    async def aclose(self) -> None:
        """当前实现每次调用自建连接，没有常驻资源需要释放。"""
        return None

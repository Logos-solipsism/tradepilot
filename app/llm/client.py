"""大模型客户端：直接打 OpenAI 兼容的 /chat/completions（不引 openai SDK）。

LLM_API_KEY 为空时进入 **fake 模式**：不发任何网络请求，返回固定占位文案，
usage 全 0，/health 报 llm="fake"。这与后端既有决策"宁可降级也不让应用起不来"一致。

注意：fake 文案只用于本地开发占位，**不允许**在生产把它悄悄换成正常回复。

工具调用：tool_calls 里的 arguments 原样透传（模型给的原始 JSON 字符串），
本模块不解析、不校验，那是工具层（app/tools/）的事。
"""

from __future__ import annotations

import asyncio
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


@dataclass(frozen=True)
class LlmStreamChunk:
    """流式一轮里的一个事件：文本增量，或收尾时的一份完整 LlmResult。"""

    text: str = ""
    result: LlmResult | None = None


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
        # 重试只包住"请求 + 状态码判定"：响应体不是 JSON、结构不符属于确定性错误，
        # 再打一次只会得到同样的结果，所以解析在重试循环之外。
        response = await self._post_with_retry(payload, headers)
        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamError("上游模型返回的不是合法 JSON") from exc
        return self._parse(body)

    def _is_retryable_status(self, status_code: int) -> bool:
        return status_code == 429 or 500 <= status_code < 600

    def _backoff_seconds(self, attempt: int) -> float:
        """第 attempt 次失败后的等待：指数退避，上限 2 秒。

        为什么设上限：attempts 配得再大也不该让一次请求在测试/线上挂几分钟，
        2 秒足以让偶发的 429 窗口过去，又不会把超时预算撑爆。
        """
        delay = self._settings.llm_retry_backoff_seconds * (2 ** (attempt - 1))
        return min(delay, 2.0)

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        """响应带整数秒 Retry-After 时尊重它；格式不是整数就忽略（不猜）。"""
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            seconds = int(raw.strip())
        except ValueError:
            return None
        return float(seconds) if seconds >= 0 else None

    async def _post_with_retry(self, payload: dict, headers: dict) -> httpx.Response:
        """非流式 POST：对超时/连接错/429/5xx 做有界重试；其余 4xx 直接抛。"""
        attempts = self._settings.llm_max_attempts
        last_error: UpstreamError | None = None
        for attempt in range(1, attempts + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self._settings.llm_timeout_seconds, transport=self._transport
                ) as client:
                    response = await client.post(
                        self._settings.chat_completions_url, json=payload, headers=headers
                    )
            except httpx.TimeoutException as exc:
                last_error = UpstreamError(
                    f"上游模型超时({self._settings.llm_timeout_seconds}s): {type(exc).__name__}"
                )
            except httpx.HTTPError as exc:
                last_error = UpstreamError(f"上游模型连接失败: {type(exc).__name__}")
            else:
                code = response.status_code
                if 200 <= code < 300:
                    return response
                last_error = UpstreamError(f"上游模型返回 HTTP {code}")
                if not self._is_retryable_status(code):
                    raise last_error
                if attempt < attempts:
                    delay = self._retry_after(response)
                    if delay is None:
                        delay = self._backoff_seconds(attempt)
                    await asyncio.sleep(min(delay, 2.0))
                    continue
                raise last_error

            # 走到这里说明是超时/连接错：还有次数就按指数退避后再试
            if attempt < attempts:
                await asyncio.sleep(self._backoff_seconds(attempt))
                continue
            raise last_error
        # for 循环只在 attempts >= 1 时进得来且必在循环内 return/raise；这里只是类型兜底
        raise last_error or UpstreamError("上游模型调用失败")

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
        """文本流式入口：逐块吐出增量文本。

        真实请求走 `stream_round()`（带 `include_usage` 与 tool_calls 累积），这里只
        滤出文本增量，保持既有"只吐 str"的调用方契约。fake 模式仍直接短路。
        工具循环要 usage / tool_calls 时用 `stream_round()`，不要靠本方法。
        """
        if self.is_fake:
            yield FAKE_ANSWER
            return
        async for event in self.stream_round(messages, tools=tools):
            if event.text:
                yield event.text

    async def stream_round(
        self, messages: list[dict], *, tools: list[dict] | None = None
    ) -> AsyncIterator[LlmStreamChunk]:
        """流式跑一轮：文本增量立即 yield，结束时 yield 一份完整 LlmResult。

        请求固定带 `stream_options={"include_usage": True}`：服务端会把 usage 放在
        末尾的独立 chunk（choices 常为空），只看 delta 文本会把它漏掉。
        tool_calls 在流式下按 index 分片到达：id/name 累积、arguments 字符串拼接，
        到流结束后再归一成 ToolCall 列表，和 complete() 的解析结果同形。

        有界重试只允许发生在**尚未 yield 过任何文本 delta**之前：一旦用户已经看到
        内容，再重放整条流会让同一段话出现两遍。
        """
        if self.is_fake:
            yield LlmStreamChunk(text=FAKE_ANSWER)
            yield LlmStreamChunk(result=LlmResult(content=FAKE_ANSWER, usage=LlmUsage()))
            return

        payload = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
            "top_p": self._settings.llm_top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        attempts = self._settings.llm_max_attempts
        yielded = False
        for attempt in range(1, attempts + 1):
            retry_after: float | None = None
            retrying_status = False
            content_parts: list[str] = []
            tool_parts: dict[int, dict] = {}
            usage = LlmUsage()
            try:
                async with httpx.AsyncClient(
                    timeout=self._settings.llm_timeout_seconds, transport=self._transport
                ) as client:
                    async with client.stream(
                        "POST", self._settings.chat_completions_url, json=payload, headers=headers
                    ) as response:
                        code = response.status_code
                        if code < 200 or code >= 300:
                            # 流式不会自动读 body：先读完再抛，避免连接泄露，
                            # 且同样只报状态码、不回传上游报文。
                            await response.aread()
                            error = UpstreamError(f"上游模型返回 HTTP {code}")
                            if self._is_retryable_status(code) and attempt < attempts:
                                retrying_status = True
                                retry_after = self._retry_after(response)
                            else:
                                raise error
                        else:
                            async for line in response.aiter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                data = line[len("data:"):].strip()
                                if data == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data)
                                except ValueError:
                                    # 跳过坏帧可能丢失正文或工具参数，不能把残缺结果当成功。
                                    raise UpstreamError("上游模型流式响应包含无效 JSON") from None
                                if not isinstance(chunk, dict):
                                    continue
                                chunk_usage = self._chunk_usage(chunk)
                                if chunk_usage is not None:
                                    # usage 在末尾的独立 chunk 里（choices 常为空），
                                    # 取最后一次出现的值即为本轮完整用量。
                                    usage = chunk_usage
                                for index, fragment in self._delta_tool_call_fragments(chunk):
                                    slot = tool_parts.setdefault(
                                        index, {"id": "", "name": "", "arguments": ""}
                                    )
                                    # id/name 可能被拆成多片；arguments 必须逐片拼接
                                    slot["id"] += fragment["id"]
                                    slot["name"] += fragment["name"]
                                    slot["arguments"] += fragment["arguments"]
                                delta = self._delta_text(chunk)
                                if delta:
                                    content_parts.append(delta)
                                    yielded = True
                                    yield LlmStreamChunk(text=delta)
                            else:
                                # EOF 不代表上游已发送完整结果，不能让下游落盘残缺回答。
                                raise UpstreamError("上游模型流式响应未收到 [DONE] 就结束")
                            yield LlmStreamChunk(
                                result=LlmResult(
                                    content="".join(content_parts),
                                    usage=usage,
                                    tool_calls=self._merge_tool_call_parts(tool_parts),
                                )
                            )
                            return
            except UpstreamError:
                # 协议错误、不可重试状态码或重试耗尽均原样抛出。
                raise
            except httpx.TimeoutException as exc:
                error = UpstreamError(
                    f"上游模型流式超时({self._settings.llm_timeout_seconds}s): {type(exc).__name__}"
                )
                if yielded or attempt >= attempts:
                    raise error from exc
            except httpx.HTTPError as exc:
                error = UpstreamError(f"上游模型流式连接失败: {type(exc).__name__}")
                if yielded or attempt >= attempts:
                    raise error from exc

            if retrying_status:
                delay = retry_after if retry_after is not None else self._backoff_seconds(attempt)
            else:
                delay = self._backoff_seconds(attempt)
            await asyncio.sleep(min(delay, 2.0))

    @staticmethod
    def _chunk_usage(chunk: dict) -> LlmUsage | None:
        """取出独立 usage chunk 里的用量；没有 usage（或为 null）时返回 None。

        OpenAI 兼容流式在 include_usage=True 时，最后一个 chunk 的 choices 为空、
        usage 才完整；中间 chunk 的 usage 往往是 null，不能当成"用量为 0"覆盖掉。
        """
        raw = chunk.get("usage")
        if not isinstance(raw, dict) or not raw:
            return None
        return LlmUsage(
            input=_as_int(raw.get("prompt_tokens")),
            output=_as_int(raw.get("completion_tokens")),
            total=_as_int(raw.get("total_tokens")),
        )

    @staticmethod
    def _delta_tool_call_fragments(chunk: dict) -> list[tuple[int, dict]]:
        """取出这一块里的 tool_calls 增量片段，按 index 归组。

        上游把一次调用的 id/name/arguments 拆成多片：id/name 通常只在第一片出现，
        arguments 则是一段段 JSON 文本。这里原样返回片段，由调用方累积拼接。
        """
        if not isinstance(chunk, dict):
            return []
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return []
        first = choices[0]
        if not isinstance(first, dict):
            return []
        delta = first.get("delta")
        if not isinstance(delta, dict):
            return []
        raw_calls = delta.get("tool_calls")
        if not isinstance(raw_calls, list):
            return []
        out: list[tuple[int, dict]] = []
        for pos, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            raw_index = item.get("index", pos)
            index = raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else pos
            raw_id = item.get("id")
            function = item.get("function")
            if not isinstance(function, dict):
                function = {}
            raw_name = function.get("name")
            raw_arguments = function.get("arguments")
            out.append(
                (
                    index,
                    {
                        "id": raw_id if isinstance(raw_id, str) else "",
                        "name": raw_name if isinstance(raw_name, str) else "",
                        # 少数上游在流里直接给对象：与 _parse_tool_calls 同规则统一成字符串
                        "arguments": (
                            raw_arguments
                            if isinstance(raw_arguments, str)
                            else (json.dumps(raw_arguments, ensure_ascii=False) if raw_arguments is not None else "")
                        ),
                    },
                )
            )
        return out

    @staticmethod
    def _merge_tool_call_parts(parts: dict[int, dict]) -> list[ToolCall]:
        """把按 index 累积的片段合成 ToolCall 列表，与 _parse_tool_calls 同规则过滤残项。"""
        calls: list[ToolCall] = []
        for index in sorted(parts):
            slot = parts[index]
            name = slot.get("name") or ""
            if not name:
                # 没有名字的残项不算一次工具调用（与 _parse_tool_calls 一致）
                continue
            calls.append(
                ToolCall(id=slot.get("id") or "", name=name, arguments=slot.get("arguments") or "")
            )
        return calls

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

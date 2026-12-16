"""把 LLM 与工具包成"会计时"的一层：只在请求路径上包一次，不改被包对象。

为什么用包装器而不是在 LlmClient / CatalogToolbox 里埋点：
被计时的那两个类本身与"这次请求叫什么 trace_id、属于哪个路由"毫无关系——把 recorder
塞进它们的构造函数等于让一个可复用的组件持有一次请求的上下文。包装器把"计时"这件事
留在装配处（deps.get_llm_client / get_toolbox），被包对象一个字符都不用改，
既有单测里直接 new 出来的 LlmClient / CatalogToolbox 也完全不受影响。

多轮的区分靠 recorder 的同名自增编号（n=1/2/3…），包装器自己不维护计数。
"""

from __future__ import annotations

import time


class CountedLlm:
    """给 LlmClient（或测试里的任意桩）套一层分段计时。

    除 complete / complete_stream 之外的一切属性与调用都原样转发给被包对象，
    因此 is_fake、aclose 之类的既有契约在包装后逐字不变。
    """

    __slots__ = ("_inner", "_recorder")

    def __init__(self, inner, recorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def complete(self, messages, *, tools=None):
        started = time.perf_counter()
        try:
            result = await self._inner.complete(messages, tools=tools)
        except BaseException as exc:
            self._recorder.stage_since("llm.complete", started, error=type(exc).__name__)
            raise
        self._recorder.stage_since(
            "llm.complete",
            started,
            tools=len(result.tool_calls) if getattr(result, "tool_calls", None) else 0,
        )
        return result

    def complete_stream(self, messages, *, tools=None):
        # 返回的是异步迭代器而不是 await 的结果：计时必须包住"被消费完"这件事，
        # 否则量到的只是"把请求发出去"的时间，首字延迟与总生成长度都会被漏掉。
        return self._timed_stream(self._inner.complete_stream(messages, tools=tools))

    async def _timed_stream(self, stream):
        started = time.perf_counter()
        try:
            async for chunk in stream:
                yield chunk
        except BaseException as exc:
            self._recorder.stage_since(
                "llm.complete_stream", started, error=type(exc).__name__
            )
            raise
        self._recorder.stage_since("llm.complete_stream", started)

    def stream_round(self, messages, *, tools=None):
        """流式的一整轮（含文本增量与收尾 result）。

        计时仍记在 llm.complete_stream 阶段：流式回答每一轮都只打一次模型，
        这个阶段的条数 = 流式模型调用次数。
        """
        return self._timed_round(self._inner.stream_round(messages, tools=tools))

    async def _timed_round(self, stream):
        started = time.perf_counter()
        try:
            async for event in stream:
                yield event
        except BaseException as exc:
            self._recorder.stage_since(
                "llm.complete_stream", started, error=type(exc).__name__
            )
            raise
        self._recorder.stage_since("llm.complete_stream", started)


class CountedToolbox:
    """给 CatalogToolbox 套一层：每次工具调用各记一段，失败也记。"""

    __slots__ = ("_inner", "_recorder")

    def __init__(self, inner, recorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def invoke(self, name: str, arguments: str):
        started = time.perf_counter()
        try:
            text, ok = await self._inner.invoke(name, arguments)
        except BaseException as exc:
            self._recorder.stage_since(
                "tool.invoke", started, tool=name, ok=False, error=type(exc).__name__
            )
            raise
        self._recorder.stage_since("tool.invoke", started, tool=name, ok=ok)
        return text, ok

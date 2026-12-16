"""分段耗时打点：断言"每一段都被真的记下来了"，而不是只断言日志里出现过某个词。

两套证据：
1. **日志层**：用一个捕获 Handler 收下 `app.timing` 打出的那一行，解 JSON 后按 stage 取耗时；
2. **函数层**：直接给 `StageRecorder` 注入假的 clock，钉死"序号自增 / 失败段也记账 /
   没有 recorder 时零开销"这三条与耗时无关的语义。

第 2 套必须存在，因为第 1 套量到的是真实耗时——真实耗时的值不可断言，只能断言
"存在且非负"，那很容易在某个 stage 被悄悄删掉之后仍然通过。序号与字段名是可断言的。
"""

from __future__ import annotations

import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.client import FAKE_ANSWER, LlmResult, LlmUsage
from app.main import create_app
from app.observability.instrument import CountedLlm, CountedToolbox
from app.observability.timing import StageRecorder, span
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.memory import MemorySessionStore

SECRET = "test-secret"


class _CapturingHandler(logging.Handler):
    """收下 `app.timing` 的日志行；测试据此断言真实打出来的那一行长什么样。"""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())

    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.lines]

    def by_route(self, route: str) -> list[dict]:
        return [r for r in self.records() if r.get("route") == route]


@pytest.fixture()
def captured():
    handler = _CapturingHandler()
    logger = logging.getLogger("app.timing")
    logger.addHandler(handler)
    # 必须显式设 level：pytest 的 logging 插件已经给 root 装了 handler，
    # 于是 create_app 里的 basicConfig 直接短路，root 的 level 停在 WARNING，
    # 这条 INFO 会在到达本 handler 之前就被过滤掉。
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.setLevel(logging.INFO)
    # propagate=False：不让这一行再流向 root handler 污染 pytest 的输出
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


def ticket(user_id: int = 1) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def _stages(record: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for entry in record["stages"]:
        out.setdefault(entry["stage"], []).append(entry)
    return out


# --- 日志层：一次真实请求打出来的那一行 ---------------------------------


class _TwoRoundLlm:
    """第一轮要一次工具，第二轮给答案；两次 complete 让"多轮分别记"可被验证。"""

    is_fake = False

    async def complete(self, messages, *, tools=None):
        from app.llm.client import ToolCall

        if not any(m.get("role") == "tool" for m in messages):
            return LlmResult(
                content="",
                usage=LlmUsage(input=10, output=2, total=12),
                tool_calls=[ToolCall(id="c1", name="search_products", arguments='{"query":"跑步鞋"}')],
            )
        return LlmResult(content="129 元这双。", usage=LlmUsage(input=20, output=5, total=25))

    async def aclose(self) -> None:
        return None


class _StubToolbox:
    async def invoke(self, name: str, arguments: str):
        return '{"count":1,"items":[]}', True


def _client(llm=None, toolbox=None) -> TestClient:
    from app.api.deps import get_toolbox

    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm or _TwoRoundLlm(),
        session_store=MemorySessionStore(),
    )
    if toolbox is not None:
        app.dependency_overrides[get_toolbox] = lambda: toolbox
    return TestClient(app)


def test_chat_emits_one_json_line_with_trace_route_stage_ms(captured):
    with _client(toolbox=_StubToolbox()) as c:
        r = c.post(
            "/chat",
            json={"message": "有跑步鞋吗", "trace_id": "trace-abc"},
            headers={"X-Internal-Ticket": ticket()},
        )
    assert r.status_code == 200

    records = captured.by_route("/chat")
    assert len(records) == 1, "一次请求只收口一行，不许刷屏"
    record = records[0]
    # 四个必填字段：trace_id / route / stage / ms
    assert record["trace_id"] == "trace-abc"
    assert record["route"] == "/chat"
    assert isinstance(record["total_ms"], float) and record["total_ms"] >= 0
    for entry in record["stages"]:
        assert set(entry) >= {"stage", "ms", "n"}
        assert isinstance(entry["ms"], float) and entry["ms"] >= 0

    stages = _stages(record)
    assert "session.load" in stages
    assert "session.append" in stages
    # 两轮 LLM 调用必须分别出现，而不是合并成一个平均数
    assert [e["n"] for e in stages["llm.complete"]] == [1, 2]
    # 一次工具调用，且带上工具名与成败
    assert len(stages["tool.invoke"]) == 1
    assert stages["tool.invoke"][0]["tool"] == "search_products"
    assert stages["tool.invoke"][0]["ok"] is True
    # 分段之和不能超过总耗时（允许微小误差：收口本身也有开销）
    assert sum(e["ms"] for e in record["stages"]) <= record["total_ms"] + 1.0


def test_chat_stream_emits_timing_with_stream_flag(captured):
    class _StreamLlm(_TwoRoundLlm):
        is_fake = True

        async def complete(self, messages, *, tools=None):
            return LlmResult(content=FAKE_ANSWER, usage=LlmUsage())

        async def complete_stream(self, messages, *, tools=None):
            yield "这是"
            yield "流式的"
            yield "回答。"

    with _client(llm=_StreamLlm()) as c:
        with c.stream(
            "POST",
            "/chat",
            json={"message": "hi", "stream": True, "trace_id": "trace-s"},
            headers={"X-Internal-Ticket": ticket()},
        ) as r:
            body = "".join(r.iter_text())

    assert "data:" in body
    records = captured.by_route("/chat")
    assert len(records) == 1
    record = records[0]
    assert record["stream"] is True
    assert record["status"] == "ok"
    assert record["chunks"] == 3
    # 流式路径的最终答案是逐块吐的，计时要包住"被消费完"，因此这一段必须存在
    assert "llm.complete_stream" in _stages(record)


def test_chat_timing_records_failed_stream(captured):
    class _BrokenLlm(_TwoRoundLlm):
        is_fake = False

        async def complete(self, messages, *, tools=None):
            return LlmResult(content="", usage=LlmUsage())

        async def stream_round(self, messages, *, tools=None):
            from app.llm.client import LlmStreamChunk

            yield LlmStreamChunk(text="开头")
            raise RuntimeError("上游断了")

    with _client(llm=_BrokenLlm()) as c:
        with c.stream(
            "POST",
            "/chat",
            json={"message": "hi", "stream": True},
            headers={"X-Internal-Ticket": ticket()},
        ) as r:
            "".join(r.iter_text())

    record = captured.by_route("/chat")[0]
    assert record["status"] == "error"
    assert record["error"] == "RuntimeError"
    # 失败的那一段同样要计入，否则"总耗时对不上分段之和"时无法解释
    stream_stage = _stages(record)["llm.complete_stream"][0]
    assert stream_stage["error"] == "RuntimeError"


def test_search_emits_index_and_retrieval_stages(captured):
    from app.retrieval.catalog import ProductDoc

    class _StubCatalog:
        async def fetch_all(self, page_size: int = 100):
            return [ProductDoc(id=1, title="跑步鞋", min_price=12900), ProductDoc(id=2, title="水壶")]

        async def aclose(self) -> None:
            return None

    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=_TwoRoundLlm(),
        session_store=MemorySessionStore(),
        catalog_client=_StubCatalog(),
    )
    from app.retrieval.embedding import HashingEmbedder
    from app.retrieval.vector_cache import VectorCache

    # 关掉后台建索引：让"本代 vector 未就绪"这件事在用例里是确定的
    app.state.vector_cache = VectorCache(HashingEmbedder(Settings().embedding_dimension), auto_build=False)

    with TestClient(app) as c:
        r1 = c.post("/search", json={"query": "跑步鞋"}, headers={"X-Internal-Ticket": ticket()})
        r2 = c.post("/search", json={"query": "跑步鞋"}, headers={"X-Internal-Ticket": ticket()})

    assert r1.status_code == 200 and r2.status_code == 200
    records = captured.by_route("/search")
    assert len(records) == 2
    first, second = records
    for record in (first, second):
        stages = _stages(record)
        assert {"catalog.docs", "index.wait", "index.get", "retrieval.two_way"} <= set(stages)
        assert record["search_route"] == "two"
        # 向量路没建好：如实报未就绪，并且不把后台建索引的时间算进请求
        assert record["vector_state"] == "idle"
        assert record["vector_build_spawned"] is False
    # 索引是否本代就绪：第一次要建（rebuilt=True），第二次直接命中（rebuilt=False）
    assert first["index_rebuilt"] is True
    assert second["index_rebuilt"] is False


def test_search_reports_vector_build_spawned_when_auto_build_on(captured):
    from app.retrieval.catalog import ProductDoc
    from app.retrieval.embedding import HashingEmbedder
    from app.retrieval.vector_cache import VectorCache

    class _StubCatalog:
        async def fetch_all(self, page_size: int = 100):
            return [ProductDoc(id=1, title="跑步鞋")]

        async def aclose(self) -> None:
            return None

    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=_TwoRoundLlm(),
        session_store=MemorySessionStore(),
        catalog_client=_StubCatalog(),
    )
    cache = VectorCache(HashingEmbedder(Settings().embedding_dimension), auto_build=True)
    app.state.vector_cache = cache

    with TestClient(app) as c:
        c.post("/search", json={"query": "跑步鞋"}, headers={"X-Internal-Ticket": ticket()})
    cache.wait_settled()

    record = captured.by_route("/search")[0]
    # 本请求只负责起线程；vector.request_build 量到的是起线程的开销（亚毫秒）
    assert record["vector_build_spawned"] is True
    assert _stages(record)["vector.request_build"][0]["ms"] < 50.0


# --- 函数层：注入 clock，把与时间无关的语义钉死 -------------------------


def test_recorder_numbers_repeated_stages_and_keeps_order():
    recorder = StageRecorder(trace_id="t", route="/x")
    recorder.stage("llm.complete", 1.23456)
    recorder.stage("tool.invoke", 2.0, tool="search_products")
    recorder.stage("llm.complete", 3.0)

    assert [(e["stage"], e["n"]) for e in recorder.stages] == [
        ("llm.complete", 1),
        ("tool.invoke", 1),
        ("llm.complete", 2),
    ]
    # 保留两位小数：0.01ms 以下的尾巴没有信息量
    assert recorder.stages[0]["ms"] == 1.23
    assert recorder.stages[1]["tool"] == "search_products"


def test_span_measures_with_injected_clock(monkeypatch):
    """用假 perf_counter 把"这一段到底量了多少"钉死，避免断言真实耗时。"""
    ticks = iter([100.0, 100.25, 200.0, 200.5])
    monkeypatch.setattr("app.observability.timing.time.perf_counter", lambda: next(ticks))

    recorder = StageRecorder(trace_id="t", route="/x")
    with recorder.span("session.load"):
        pass
    with recorder.span("llm.complete", round=1):
        pass

    assert recorder.stages == [
        {"stage": "session.load", "ms": 250.0, "n": 1},
        {"stage": "llm.complete", "ms": 500.0, "n": 1, "round": 1},
    ]


def test_span_records_failed_stage_and_reraises():
    recorder = StageRecorder(trace_id="t", route="/x")
    with pytest.raises(ValueError):
        with recorder.span("tool.invoke", tool="t"):
            raise ValueError("boom")

    entry = recorder.stages[0]
    assert entry["stage"] == "tool.invoke"
    assert entry["error"] == "ValueError"
    assert entry["tool"] == "t"


def test_span_without_recorder_is_a_noop():
    with span(None, "session.load"):
        pass
    assert StageRecorder(trace_id="t", route="/x").stages == []


def test_counted_llm_times_each_call_and_passes_attributes_through():
    # 不用 pytest-asyncio：这个项目其余测试都是同步驱动，为一个用例引插件不值；
    # asyncio.run 在这里就够了，也不改变被测代码的任何语义。
    import asyncio

    class _Inner:
        is_fake = False

        async def complete(self, messages, *, tools=None):
            return LlmResult(content="x", usage=LlmUsage())

        async def complete_stream(self, messages, *, tools=None):
            yield "a"
            yield "b"

    recorder = StageRecorder(trace_id="t", route="/x")
    wrapped = CountedLlm(_Inner(), recorder)

    # 属性透传：包装之后既有契约（is_fake 等）逐字不变
    assert wrapped.is_fake is False

    async def drive() -> list[str]:
        await wrapped.complete([])
        await wrapped.complete([])
        return [chunk async for chunk in wrapped.complete_stream([])]

    assert asyncio.run(drive()) == ["a", "b"]
    assert [e["n"] for e in recorder.stages if e["stage"] == "llm.complete"] == [1, 2]
    streamed = [e for e in recorder.stages if e["stage"] == "llm.complete_stream"]
    assert len(streamed) == 1


def test_counted_toolbox_records_failure_and_reraises():
    import asyncio

    class _Boom:
        async def invoke(self, name, arguments):
            raise RuntimeError("上游炸了")

    recorder = StageRecorder(trace_id="t", route="/x")
    wrapped = CountedToolbox(_Boom(), recorder)

    with pytest.raises(RuntimeError):
        asyncio.run(wrapped.invoke("search_products", "{}"))

    entry = recorder.stages[0]
    assert entry["stage"] == "tool.invoke"
    assert entry["ok"] is False
    assert entry["error"] == "RuntimeError"


def test_counted_toolbox_reports_ok_flag_from_inner_result():
    import asyncio

    class _Inner:
        async def invoke(self, name, arguments):
            return '{"count":0}', False

    recorder = StageRecorder(trace_id="t", route="/x")
    result = asyncio.run(CountedToolbox(_Inner(), recorder).invoke("get_product_detail", "{}"))
    assert result == ('{"count":0}', False)
    assert recorder.stages[0]["ok"] is False
    assert recorder.stages[0]["tool"] == "get_product_detail"

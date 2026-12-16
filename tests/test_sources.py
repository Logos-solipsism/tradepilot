"""引用溯源：从工具返回提取 sources（全离线）。

## 这个文件要钉住什么

1. 两个工具的形状都能解析：`search_products` 取 `items[].id`，`get_product_detail` 取顶层 `id`；
2. `ok=False` 的 trace **不产生** source——失败返回的 `{"error": ...}` 不是证据；
3. 脏数据（非法 JSON / 缺字段 / `items` 不是列表）**跳过而不抛**：
   提取引用是旁路能力，它失败不该让整轮对话 502；
4. 去重：同一商品被两个工具各返回一次，只出现一条；
5. `/chat` 的同步路径与 SSE 的 done 帧都带 sources；
6. **sources 与生成侧护栏同源**：答案里提到 id=999 但工具只返回 id=45 时，
   sources 里没有 999，同时护栏也判得出越界——两者读的是同一份工具返回，
   所以它们不可能给出相反结论。
"""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.agent.loop import ToolTrace
from app.agent.sources import Source, extract_sources
from app.config import Settings
from app.eval.gen_metrics import GenCase, judge
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.memory import MemorySessionStore

SECRET = "test-secret"


def _trace(
    name: str,
    result: str,
    ok: bool = True,
    arguments: str = "{}",
) -> ToolTrace:
    return ToolTrace(name=name, arguments=arguments, ok=ok, result=result)


def _search(items: list[dict]) -> str:
    return json.dumps({"count": len(items), "items": items}, ensure_ascii=False)


# ---------------------------------------------------------------- 提取


def test_search_result_yields_every_item():
    """`search_products` 的返回里每个 items[] 都是一条来源，顺序不能乱。"""
    traces = [
        _trace(
            "search_products",
            _search([
                {"id": 45, "title": "轻量跑步鞋", "min_price": 12900, "sku_count": 2},
                {"id": 46, "title": "越野跑鞋", "min_price": 19900, "sku_count": 1},
            ]),
        )
    ]

    assert extract_sources(traces) == [
        Source(product_id=45, title="轻量跑步鞋", tool="search_products"),
        Source(product_id=46, title="越野跑鞋", tool="search_products"),
    ]


def test_detail_result_yields_single_source():
    """`get_product_detail` 的 id 在顶层，没有 items —— 形状不同，不能只写一套解析。"""
    traces = [
        _trace(
            "get_product_detail",
            json.dumps(
                {"id": 7, "title": "降噪耳机", "min_price": None, "skus": [{"price": 69900}]},
                ensure_ascii=False,
            ),
        )
    ]

    assert extract_sources(traces) == [
        Source(product_id=7, title="降噪耳机", tool="get_product_detail")
    ]


def test_failed_trace_yields_nothing():
    """ok=False 的返回是 `{"error": ...}`，它不是证据——列出来就等于拿失败冒充引用。"""
    traces = [
        _trace("search_products", '{"error":"商品服务暂时不可用，请稍后再试"}', ok=False),
        # 哪怕失败 trace 的文本里恰好长得像商品，也不能采信
        _trace("search_products", _search([{"id": 45, "title": "轻量跑步鞋"}]), ok=False),
    ]

    assert extract_sources(traces) == []


@pytest.mark.parametrize(
    "result",
    [
        "",                                   # 空串（默认值，老调用方不传 result）
        "not json at all",                    # 完全不是 JSON
        '{"count":1,"items":[{"id":45}]}...(已截断)',  # _truncate 截断后的尾部
        "[1,2,3]",                            # 合法 JSON 但不是对象
        '{"count":1}',                        # 缺 items、也缺 id
        '{"count":1,"items":"oops"}',         # items 不是列表
        '{"count":1,"items":[1,2,3]}',        # items 里不是对象
        '{"count":1,"items":[{"title":"没有 id"}]}',   # 缺 id
        '{"count":1,"items":[{"id":"45"}]}',  # id 是字符串，不猜
        '{"count":1,"items":[{"id":true}]}',  # bool 是 int 的子类，必须挡掉
        '{"id":0,"title":"id 不能是 0"}',
    ],
)
def test_dirty_results_are_skipped_not_raised(result: str):
    """脏数据一律跳过：提取引用失败绝不能让 /chat 变 502，宁可不给引用也不能给错的。"""
    assert extract_sources([_trace("search_products", result)]) == []


def test_order_and_after_sale_results_never_yield_sources():
    """sources 只认商品域工具；订单明细里的 product_id / sku_id 不是商品引用。"""
    traces = [
        _trace(
            "query_my_orders",
            json.dumps({"count": 1, "items": [{
                "order_no": "O-1", "status": "PAID", "total_amount": 12900,
                "pay_amount": 12900, "create_time": "", "pay_time": "",
                "ship_time": "", "finish_time": "",
                "items": [{"product_id": 7, "sku_id": 11, "sku_code": "RUN-40",
                           "spec_desc": "40 码", "price": 12900, "quantity": 1,
                           "item_amount": 12900}],
            }]}, ensure_ascii=False),
        ),
        _trace(
            "query_my_after_sales",
            json.dumps({"count": 1, "items": [{
                "after_sale_no": "AS-1", "order_no": "O-1", "amount": 12900,
                "reason": "尺码不合适", "status": "APPLIED", "remark": "",
                "refund_time": "", "create_time": "",
            }]}, ensure_ascii=False),
        ),
        # 即便某个订单结果里恰好出现 id/title 形状，也不能被订单/售后工具带成引用
        _trace("query_my_orders", _search([{"id": 7, "title": "不是在售商品引用"}])),
    ]

    assert extract_sources(traces) == []


def test_same_product_from_two_tools_appears_once():
    """同一个商品被搜索命中原样返回、又被详情查过一次，只该出现一条（按出现顺序保留第一条）。"""
    traces = [
        _trace("search_products", _search([{"id": 45, "title": "轻量跑步鞋"}])),
        _trace(
            "get_product_detail",
            json.dumps({"id": 45, "title": "轻量跑步鞋（详情）", "skus": []}, ensure_ascii=False),
        ),
    ]

    sources = extract_sources(traces)

    assert len(sources) == 1
    assert sources[0].product_id == 45
    assert sources[0].tool == "search_products", "去重保留先出现的那条，不做优先级重排"


def test_missing_title_keeps_the_id():
    """标题缺失只影响展示文案，不该连 id 一起丢掉——id 才是引用的锚点。"""
    traces = [_trace("search_products", _search([{"id": 45}]))]

    assert extract_sources(traces) == [
        Source(product_id=45, title="", tool="search_products")
    ]


# ---------------------------------------------------------------- HTTP：两条路径都带 sources


class _TwoStepLlm:
    """第一轮要求调工具，第二轮给最终答案；不是 fake 模式，所以会走完整工具循环。"""

    is_fake = False

    def __init__(self, answer: str, call_name: str = "search_products",
                 call_arguments: str = '{"query":"跑步鞋"}') -> None:
        self.answer = answer
        self.call_name = call_name
        self.call_arguments = call_arguments
        self.calls: list[list[dict]] = []

    async def complete(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmUsage, ToolCall

        self.calls.append(messages)
        if len(self.calls) == 1:
            return LlmResult(
                content="",
                usage=LlmUsage(input=10, output=2, total=12),
                tool_calls=[
                    ToolCall(id="call-1", name=self.call_name, arguments=self.call_arguments)
                ],
            )
        return LlmResult(content=self.answer, usage=LlmUsage(input=20, output=5, total=25))

    async def complete_stream(self, messages, *, tools=None):
        yield self.answer

    async def stream_round(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmStreamChunk, LlmUsage, ToolCall

        self.calls.append(messages)
        if len(self.calls) == 1:
            yield LlmStreamChunk(
                result=LlmResult(
                    content="",
                    usage=LlmUsage(input=10, output=2, total=12),
                    tool_calls=[
                        ToolCall(id="call-1", name=self.call_name, arguments=self.call_arguments)
                    ],
                )
            )
            return
        yield LlmStreamChunk(text=self.answer)
        yield LlmStreamChunk(
            result=LlmResult(content=self.answer, usage=LlmUsage(input=20, output=5, total=25))
        )

    async def aclose(self) -> None:
        return None


class _StubToolbox:
    def __init__(self, result: tuple[str, bool]) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    async def invoke(self, name: str, arguments: str):
        self.calls.append((name, arguments))
        return self.result


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


def ticket(user_id: int = 1) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def _client(llm, toolbox) -> TestClient:
    from app.api.deps import get_toolbox

    app = create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm,
        session_store=MemorySessionStore(),
    )
    app.dependency_overrides[get_toolbox] = lambda: toolbox
    return TestClient(app)


SEARCH_RESULT = _search([
    {"id": 45, "title": "轻量跑步鞋", "min_price": 12900, "sku_count": 2},
    {"id": 46, "title": "越野跑鞋", "min_price": 19900, "sku_count": 1},
])


def test_sync_chat_returns_sources():
    """同步路径：data.sources 是按出现顺序排好的来源列表。"""
    llm = _TwoStepLlm(answer="轻量跑步鞋 129 元，40 码还有 5 件。")
    with _client(llm, _StubToolbox((SEARCH_RESULT, True))) as c:
        r = c.post("/chat", json={"message": "有跑步鞋吗"}, headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    assert r.json()["data"]["sources"] == [
        {"product_id": 45, "title": "轻量跑步鞋", "tool": "search_products"},
        {"product_id": 46, "title": "越野跑鞋", "tool": "search_products"},
    ]


class _NoToolLlm:
    """一轮就给出答案，从头到尾不调工具（寒暄类问题的真实形状）。"""

    is_fake = False

    def __init__(self, answer: str) -> None:
        self.answer = answer

    async def complete(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmUsage

        return LlmResult(content=self.answer, usage=LlmUsage())

    async def aclose(self) -> None:
        return None


def test_sync_chat_without_tools_returns_empty_sources():
    """没调工具就没有来源：空列表，不是 null（前端少一次判空）。

    不能拿"工具调了但失败"来替代这条：那测的是另一种情况（见下一个用例），
    "压根没查"和"查了没查到"在 sources 上都该是空，但原因完全不同。
    """
    with _client(_NoToolLlm("你好，想找点什么？"), _StubToolbox((SEARCH_RESULT, True))) as c:
        r = c.post("/chat", json={"message": "你好"}, headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    assert r.json()["data"]["sources"] == []


def test_sync_chat_failed_tool_yields_empty_sources():
    """工具失败：对话照常 200 跑完（既有契约），但 sources 必须是空的。"""
    llm = _TwoStepLlm(answer="商品服务暂时不可用，请稍后再试。")
    toolbox = _StubToolbox(('{"error":"商品服务暂时不可用，请稍后再试"}', False))
    with _client(llm, toolbox) as c:
        r = c.post("/chat", json={"message": "有跑步鞋吗"}, headers={"X-Internal-Ticket": ticket()})

    assert r.status_code == 200
    assert r.json()["data"]["sources"] == []


def test_stream_done_frame_carries_same_sources():
    """SSE 的 done 帧必须带与同步路径**完全相同**的 sources：同一句问题不该因流式而少给来源。"""
    llm = _TwoStepLlm(answer="轻量跑步鞋 129 元，40 码还有 5 件。")
    with _client(llm, _StubToolbox((SEARCH_RESULT, True))) as c:
        r = c.post(
            "/chat",
            json={"message": "有跑步鞋吗", "stream": True},
            headers={"X-Internal-Ticket": ticket()},
        )

    frames = [
        json.loads(line[len("data:"):].strip())
        for line in r.text.splitlines()
        if line.startswith("data:")
    ]
    done = frames[-1]
    assert done["type"] == "done"
    assert done["sources"] == [
        {"product_id": 45, "title": "轻量跑步鞋", "tool": "search_products"},
        {"product_id": 46, "title": "越野跑鞋", "tool": "search_products"},
    ]
    # delta 帧不进 sources：一帧只该有一件事，来源属于"这条流的完整账"
    assert all("sources" not in f for f in frames if f["type"] == "delta")


# ---------------------------------------------------------------- 与护栏同源


def test_sources_and_guardrail_share_the_same_tool_output():
    """sources 与生成侧护栏读的是**同一份工具返回**，所以它们不可能给出相反结论。

    场景：模型在答案里提到了 id=999（编的），而工具只返回了 id=45。
    - 护栏（`gen_metrics.judge`）读工具返回得到 returned_ids={45}，判 999 越界；
    - sources 也从同一份 traces 提取，所以只会列出 45，**不会**把 999 列成引用。

    如果 sources 改由模型标注产生，这里就会出现「护栏说 999 越界、sources 却把 999
    列成来源」的自相矛盾——两个都自称在描述同一件事，却给出相反的答案。
    """
    tool_result = _search([{"id": 45, "title": "轻量跑步鞋"}])
    traces = [_trace("search_products", tool_result)]
    answer = "推荐商品 45，另外商品 999 也不错。"

    sources = extract_sources(traces)
    # 护栏那半边：returned_ids 就是从这个工具返回里抽出来的集合
    result = judge(
        case=GenCase("有跑步鞋吗"),
        answer=answer,
        tool_called=True,
        returned_ids={s.product_id for s in sources},
        returned_prices={12900},
    )

    assert [s.product_id for s in sources] == [45]
    assert 999 not in {s.product_id for s in sources}, "999 不在工具返回里，sources 绝不能凭空列出来"
    assert result.out_of_scope_ids == [999], "同一份数据下，护栏必须判得出 999 越界"
    assert result.id_ok is False

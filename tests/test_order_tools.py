"""用户域工具（query_my_orders / query_my_after_sales）与订单客户端：全离线。"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import UpstreamError
from app.main import create_app
from app.security import ticket as ticket_mod
from app.security.ticket import sign
from app.session.memory import MemorySessionStore
from app.tools import order_tools
from app.tools.catalog_tools import (
    MAX_TOOL_RESULT_CHARS,
    TOOL_SPECS,
    TRUNCATED_SUFFIX,
    CatalogToolbox,
)
from app.tools.order_client import AfterSale, AgentOrderClient, TradeOrder, TradeOrderItem
from app.tools.order_tools import UserScopedToolbox

SECRET = "test-secret"


def _item(spec: str = "40 码 黑色") -> TradeOrderItem:
    return TradeOrderItem(
        sku_id=11, product_id=7, sku_code="RUN-40", spec_desc=spec,
        price=12900, quantity=1, item_amount=12900,
    )


def _order(user_id: int = 1001, no: str = "O-1", items=None) -> TradeOrder:
    return TradeOrder(
        order_no=no, user_id=user_id, merchant_id=3,
        total_amount=12900, pay_amount=12900, status="PAID",
        create_time="2026-01-01T10:00:00", pay_time="2026-01-01T10:00:05",
        ship_time="", finish_time="", items=tuple(items or [_item()]),
    )


def _after_sale(user_id: int = 1001, order_no: str = "O-1", status: str = "APPLIED") -> AfterSale:
    return AfterSale(
        after_sale_no="AS-1", order_no=order_no, user_id=user_id, merchant_id=3,
        amount=12900, reason="尺码不合适", status=status, remark="",
        refund_time="", create_time="2026-01-02T09:00:00",
    )


class _StubOrderClient:
    def __init__(self, orders=None, after_sales=None, fail: bool = False) -> None:
        self.orders = list(orders or [])
        self.after_sales = list(after_sales or [])
        self.fail = fail
        self.order_calls: list[tuple[int, str | None]] = []
        self.after_sale_calls: list[tuple[int, str | None, str | None]] = []

    async def fetch_orders(self, user_id: int, order_no=None):
        self.order_calls.append((user_id, order_no))
        if self.fail:
            raise UpstreamError("订单上游返回 HTTP 500")
        return list(self.orders)

    async def fetch_after_sales(self, user_id: int, order_no=None, status=None):
        self.after_sale_calls.append((user_id, order_no, status))
        if self.fail:
            raise UpstreamError("售后上游返回 HTTP 500")
        return list(self.after_sales)


def _base() -> CatalogToolbox:
    # 共享底座只被委托商品域工具，这里传什么都不影响订单工具
    return CatalogToolbox(object(), object())


def _scoped(user_id: int = 1001, client=None) -> UserScopedToolbox:
    return UserScopedToolbox(_base(), user_id, client or _StubOrderClient())


def _invoke(box, name: str, arguments: str):
    return asyncio.run(box.invoke(name, arguments))


# ---------------------------------------------------------------- schema / 权限


def test_order_tool_schemas_have_no_user_id_parameter():
    by_name = {s["function"]["name"]: s for s in TOOL_SPECS}
    for name in ("query_my_orders", "query_my_after_sales"):
        params = by_name[name]["function"]["parameters"]
        assert "userId" not in params["properties"]
        assert "user_id" not in params["properties"]
        assert params["additionalProperties"] is False
        assert params["required"] == []


@pytest.mark.parametrize("name", ["query_my_orders", "query_my_after_sales"])
@pytest.mark.parametrize("field", ["user_id", "userId"])
def test_model_supplied_user_id_is_rejected_before_upstream(name: str, field: str):
    stub = _StubOrderClient()
    text, ok = _invoke(_scoped(client=stub), name, json.dumps({field: 999}))
    assert ok is False
    assert field in json.loads(text)["error"]
    assert stub.order_calls == [] and stub.after_sale_calls == []


def test_unknown_argument_is_rejected():
    stub = _StubOrderClient()
    text, ok = _invoke(_scoped(client=stub), "query_my_orders", '{"limit":5}')
    assert ok is False
    assert "limit" in json.loads(text)["error"]
    assert stub.order_calls == []


def test_shared_base_refuses_user_domain_tools_without_ticket_context():
    # MCP 拿到的就是这种无用户态底座：即使被直接点名也不执行，更不能编 userId
    base = _base()
    for name in ("query_my_orders", "query_my_after_sales"):
        text, ok = asyncio.run(base.invoke(name, "{}"))
        assert ok is False
        assert "登录用户上下文" in json.loads(text)["error"]


# ---------------------------------------------------------------- HTTP + 票据身份


class _OrderCallingLlm:
    """第一轮调订单/售后工具，第二轮给最终答案。"""

    is_fake = False

    def __init__(self, name: str, arguments: str, answer: str = "查到了。") -> None:
        self.name = name
        self.arguments = arguments
        self.answer = answer
        self.calls: list[list[dict]] = []
        self.tools_seen: list[object] = []

    async def complete(self, messages, *, tools=None):
        from app.llm.client import LlmResult, LlmUsage, ToolCall

        self.calls.append(messages)
        self.tools_seen.append(tools)
        if len(self.calls) == 1:
            return LlmResult(
                content="",
                usage=LlmUsage(input=10, output=2, total=12),
                tool_calls=[ToolCall(id="call-1", name=self.name, arguments=self.arguments)],
            )
        return LlmResult(content=self.answer, usage=LlmUsage(input=20, output=5, total=25))

    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _clean_nonces():
    ticket_mod.reset_nonce_cache()
    yield
    ticket_mod.reset_nonce_cache()


def _ticket(user_id: int) -> str:
    return sign(user_id, secret=SECRET, ts=int(time.time()))


def _app(llm, order_client):
    return create_app(
        Settings(internal_secret=SECRET, llm_api_key=""),
        llm_client=llm,
        session_store=MemorySessionStore(),
        order_client=order_client,
    )


def test_ticket_user_id_is_the_only_identity_source():
    stub = _StubOrderClient(orders=[_order(user_id=42, no="O-42")])
    llm = _OrderCallingLlm("query_my_orders", '{"order_no":"O-42"}')
    with TestClient(_app(llm, stub)) as c:
        r = c.post("/chat", json={"message": "我上次买的那双鞋到哪了"},
                   headers={"X-Internal-Ticket": _ticket(42)})
    assert r.status_code == 200
    assert stub.order_calls == [(42, "O-42")]
    trace = r.json()["data"]["tool_calls"][0]
    assert trace["ok"] is True
    # 模型看到的 4 个工具 schema 中没有任何 userId 参数
    seen_tools = llm.tools_seen[0]
    assert [t["function"]["name"] for t in seen_tools] == [
        s["function"]["name"] for s in TOOL_SPECS
    ]
    for spec in seen_tools:
        props = spec["function"]["parameters"]["properties"]
        assert "user_id" not in props and "userId" not in props


def test_model_cannot_override_ticket_identity_via_arguments():
    stub = _StubOrderClient(orders=[])
    llm = _OrderCallingLlm("query_my_orders", '{"user_id": 999}')
    with TestClient(_app(llm, stub)) as c:
        r = c.post("/chat", json={"message": "查订单"},
                   headers={"X-Internal-Ticket": _ticket(42)})
    assert r.status_code == 200
    assert r.json()["data"]["tool_calls"][0]["ok"] is False
    # 被参数校验挡住，上游一次都没被调用，更没有用 999 查过
    assert stub.order_calls == []


def test_after_sales_uses_ticket_user_id():
    stub = _StubOrderClient(after_sales=[_after_sale(user_id=77)])
    llm = _OrderCallingLlm("query_my_after_sales", '{"order_no":"O-1","status":"REFUNDED"}')
    with TestClient(_app(llm, stub)) as c:
        r = c.post("/chat", json={"message": "我退的钱到账了吗"},
                   headers={"X-Internal-Ticket": _ticket(77)})
    assert r.status_code == 200
    assert stub.after_sale_calls == [(77, "O-1", "REFUNDED")]


# ---------------------------------------------------------------- 并发不串用户


class _InterleavingOrderClient:
    """两个调用都进入 fetch_orders 后才放行：强制协程交错，暴露共享用户态。"""

    def __init__(self) -> None:
        self.started: list[tuple[int, str | None]] = []
        self.finished: list[tuple[int, str | None]] = []
        self._both_started = asyncio.Event()

    async def fetch_orders(self, user_id: int, order_no=None):
        self.started.append((user_id, order_no))
        if len(self.started) == 2:
            self._both_started.set()
        await self._both_started.wait()
        self.finished.append((user_id, order_no))
        return [_order(user_id=user_id, no=f"O-{user_id}")]


def test_two_users_interleaved_on_shared_base_never_cross():
    async def scenario():
        shared_base = _base()
        client = _InterleavingOrderClient()
        box_a = UserScopedToolbox(shared_base, 1001, client)
        box_b = UserScopedToolbox(shared_base, 2002, client)
        result_a, result_b = await asyncio.gather(
            box_a.invoke("query_my_orders", '{"order_no":"A"}'),
            box_b.invoke("query_my_orders", '{"order_no":"B"}'),
        )
        return shared_base, client, result_a, result_b

    shared_base, client, (text_a, ok_a), (text_b, ok_b) = asyncio.run(scenario())

    # 底座上没有任何用户态字段
    assert not hasattr(shared_base, "_user_id")
    # 两个协程确实交错（都 start 了才 finish），不是串行假象
    assert sorted(client.started) == [(1001, "A"), (2002, "B")]
    assert sorted(client.finished) == [(1001, "A"), (2002, "B")]
    assert ok_a is True and ok_b is True
    assert json.loads(text_a)["items"][0]["order_no"] == "O-1001"
    assert json.loads(text_b)["items"][0]["order_no"] == "O-2002"


# ---------------------------------------------------------------- 工具行为


def test_empty_orders_return_count_zero_and_compact_json():
    text, ok = _invoke(_scoped(), "query_my_orders", "{}")
    assert ok is True
    assert text == '{"count":0,"items":[]}'


def test_empty_after_sales_return_count_zero():
    text, ok = _invoke(_scoped(), "query_my_after_sales", "{}")
    assert ok is True
    assert json.loads(text) == {"count": 0, "items": []}


def test_orders_success_payload_is_compact_and_fielded():
    stub = _StubOrderClient(orders=[_order()])
    text, ok = _invoke(_scoped(client=stub), "query_my_orders", "{}")
    assert ok is True
    assert "\n" not in text and ": " not in text
    payload = json.loads(text)
    assert payload["count"] == 1
    order = payload["items"][0]
    assert set(order) == {
        "order_no", "status", "total_amount", "pay_amount",
        "create_time", "pay_time", "ship_time", "finish_time", "items",
    }
    assert set(order["items"][0]) == {
        "product_id", "sku_id", "sku_code", "spec_desc", "price", "quantity", "item_amount",
    }
    assert order["items"][0]["product_id"] == 7
    assert order["items"][0]["sku_id"] == 11


def test_orders_passes_order_no_filter():
    stub = _StubOrderClient(orders=[_order()])
    asyncio.run(_scoped(client=stub).invoke("query_my_orders", '{"order_no":" O-1 "}'))
    assert stub.order_calls == [(1001, "O-1")]


def test_after_sales_success_payload_fields():
    stub = _StubOrderClient(after_sales=[_after_sale()])
    text, ok = _invoke(_scoped(client=stub), "query_my_after_sales", "{}")
    assert ok is True
    row = json.loads(text)["items"][0]
    assert set(row) == {
        "after_sale_no", "order_no", "amount", "reason", "status",
        "remark", "refund_time", "create_time",
    }


@pytest.mark.parametrize("bad_status", ["PENDING", "refunded", "", " REFUNDED", 1, None])
def test_illegal_after_sale_status_is_rejected_without_upstream_call(bad_status):
    stub = _StubOrderClient()
    arguments = json.dumps({"status": bad_status})
    text, ok = _invoke(_scoped(client=stub), "query_my_after_sales", arguments)
    assert ok is False
    assert "status" in json.loads(text)["error"]
    assert stub.after_sale_calls == []


@pytest.mark.parametrize("bad_order_no", ["", "   ", 123, None])
def test_invalid_order_no_is_rejected(bad_order_no):
    stub = _StubOrderClient()
    arguments = json.dumps({"order_no": bad_order_no})
    text, ok = _invoke(_scoped(client=stub), "query_my_orders", arguments)
    assert ok is False
    assert "order_no" in json.loads(text)["error"]
    assert stub.order_calls == []


@pytest.mark.parametrize("name", ["query_my_orders", "query_my_after_sales"])
def test_bad_arguments_are_reported_not_raised(name: str):
    box = _scoped()
    for arguments in ("{not json", '["x"]'):
        text, ok = asyncio.run(box.invoke(name, arguments))
        assert ok is False
        assert json.loads(text)["error"] == "工具参数不是合法 JSON"


@pytest.mark.parametrize("name", ["query_my_orders", "query_my_after_sales"])
def test_upstream_failure_is_folded_not_raised_and_logged(name, caplog):
    stub = _StubOrderClient(fail=True)
    with caplog.at_level(logging.WARNING, logger="app.tools.order_tools"):
        text, ok = _invoke(_scoped(client=stub), name, "{}")
    assert ok is False
    payload = json.loads(text)
    assert payload["error"] == "订单服务暂时不可用，请稍后再试"
    assert "HTTP 500" not in text
    assert name in caplog.text
    assert "HTTP 500" in caplog.text


def test_long_order_result_is_truncated():
    orders = [_order(no=f"O-{i}", items=[_item("很长的规格" * 30)]) for i in range(60)]
    stub = _StubOrderClient(orders=orders)
    text, ok = _invoke(_scoped(client=stub), "query_my_orders", "{}")
    assert ok is True
    assert len(text) == MAX_TOOL_RESULT_CHARS + len(TRUNCATED_SUFFIX)
    assert text.endswith(TRUNCATED_SUFFIX)


def test_long_after_sale_result_is_truncated():
    rows = [
        AfterSale(
            after_sale_no=f"AS-{i}", order_no="O-1", user_id=1001, merchant_id=3,
            amount=12900, reason="很长的原因" * 30, status="APPLIED", remark="",
            refund_time="", create_time="2026-01-02T09:00:00",
        )
        for i in range(60)
    ]
    stub = _StubOrderClient(after_sales=rows)
    text, ok = _invoke(_scoped(client=stub), "query_my_after_sales", "{}")
    assert ok is True
    assert len(text) == MAX_TOOL_RESULT_CHARS + len(TRUNCATED_SUFFIX)
    assert text.endswith(TRUNCATED_SUFFIX)


def test_order_tool_logger_is_order_tools_not_catalog():
    assert order_tools.log.name == "app.tools.order_tools"


# ---------------------------------------------------------------- AgentOrderClient


def _settings(token: str = "tok-123") -> Settings:
    return Settings(
        internal_secret=SECRET, llm_api_key="", agent_service_token=token,
        agent_service_base_url="http://upstream.test",
    )


def _transport(handler):
    return httpx.MockTransport(handler)


def test_client_fetch_orders_contract_fields_and_headers():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={
            "code": 0,
            "data": [{
                "orderNo": "O-1", "userId": 1001, "merchantId": 3,
                "totalAmount": 15000, "payAmount": 12900, "status": "SHIPPED",
                "createTime": "2026-01-01T10:00:00", "payTime": "2026-01-01T10:00:05",
                "shipTime": "2026-01-02T08:00:00", "finishTime": "",
                "items": [{
                    "skuId": 11, "productId": 7, "skuCode": "RUN-40",
                    "specDesc": "40 码 黑色", "price": 12900, "quantity": 1,
                    "itemAmount": 12900,
                }],
            }],
        })

    client = AgentOrderClient(_settings(), transport=_transport(handler))
    orders = asyncio.run(client.fetch_orders(1001, order_no="O-1"))

    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert request.url.path == "/api/agent/trade-orders"
    assert request.url.params["userId"] == "1001"
    assert request.url.params["orderNo"] == "O-1"
    assert request.headers["X-Agent-Token"] == "tok-123"
    assert orders[0] == TradeOrder(
        order_no="O-1", user_id=1001, merchant_id=3,
        total_amount=15000, pay_amount=12900, status="SHIPPED",
        create_time="2026-01-01T10:00:00", pay_time="2026-01-01T10:00:05",
        ship_time="2026-01-02T08:00:00", finish_time="",
        items=(TradeOrderItem(
            sku_id=11, product_id=7, sku_code="RUN-40", spec_desc="40 码 黑色",
            price=12900, quantity=1, item_amount=12900,
        ),),
    )


def test_client_fetch_after_sales_contract_fields_and_params():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={
            "code": 0,
            "data": [{
                "afterSaleNo": "AS-1", "orderNo": "O-1", "userId": 1001,
                "merchantId": 3, "amount": 12900, "reason": "尺码不合适",
                "status": "REFUNDED", "remark": "已原路退回",
                "refundTime": "2026-01-03T12:00:00", "createTime": "2026-01-02T09:00:00",
            }],
        })

    client = AgentOrderClient(_settings(), transport=_transport(handler))
    rows = asyncio.run(client.fetch_after_sales(1001, order_no="O-1", status="REFUNDED"))

    request = seen[0]
    assert request.url.path == "/api/agent/after-sales"
    assert request.url.params["userId"] == "1001"
    assert request.url.params["orderNo"] == "O-1"
    assert request.url.params["status"] == "REFUNDED"
    assert rows[0] == AfterSale(
        after_sale_no="AS-1", order_no="O-1", user_id=1001, merchant_id=3,
        amount=12900, reason="尺码不合适", status="REFUNDED", remark="已原路退回",
        refund_time="2026-01-03T12:00:00", create_time="2026-01-02T09:00:00",
    )


def test_client_omits_optional_params_when_none():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"code": 0, "data": []})

    client = AgentOrderClient(_settings(), transport=_transport(handler))
    assert asyncio.run(client.fetch_orders(1001)) == []
    assert asyncio.run(client.fetch_after_sales(1001)) == []
    for request in seen:
        assert request.url.params["userId"] == "1001"
        assert "orderNo" not in request.url.params
        assert "status" not in request.url.params


def test_client_missing_token_fails_closed_without_request():
    called: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called.append(request)
        return httpx.Response(200, json={"code": 0, "data": []})

    client = AgentOrderClient(_settings(token="  "), transport=_transport(handler))
    for coro in (client.fetch_orders(1), client.fetch_after_sales(1)):
        with pytest.raises(UpstreamError, match="AGENT_SERVICE_TOKEN 未配置"):
            asyncio.run(coro)
    assert called == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"code": 1, "data": []}),
        httpx.Response(200, json={"code": 0, "data": {}}),
        httpx.Response(200, json={"code": 0, "data": ["x"]}),
    ],
)
def test_client_bad_upstream_responses_raise_upstream_error(response):
    client = AgentOrderClient(
        _settings(), transport=_transport(lambda request: response)
    )
    with pytest.raises(UpstreamError):
        asyncio.run(client.fetch_orders(1))


def test_client_timeout_raises_upstream_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client = AgentOrderClient(_settings(), transport=_transport(handler))
    with pytest.raises(UpstreamError, match="超时"):
        asyncio.run(client.fetch_after_sales(1))


def test_client_never_stores_user_id_between_calls():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params["userId"])
        return httpx.Response(200, json={"code": 0, "data": []})

    client = AgentOrderClient(_settings(), transport=_transport(handler))
    asyncio.run(client.fetch_orders(1001))
    asyncio.run(client.fetch_orders(2002))
    asyncio.run(client.fetch_after_sales(3003))
    assert seen == ["1001", "2002", "3003"]

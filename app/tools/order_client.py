"""Java 侧 /api/agent/trade-orders 与 /api/agent/after-sales 的只读客户端。

与 CatalogClient 复用同一套上游语义：同样的超时、X-Agent-Token、token 为空时
fail-closed、任何失败路径都抛 UpstreamError（绝不把故障伪装成"没有订单"）。
字段名逐字对齐 AgentTradeOrderVO / AgentTradeOrderItemVO / AgentAfterSaleVO。

这里不持有任何用户态：user_id 是每次调用显式传入的参数，不是实例字段。
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.config import Settings
from app.errors import UpstreamError
from app.retrieval.catalog import CATALOG_TIMEOUT_SECONDS


def _as_int(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def _as_opt_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_text(value) -> str:
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class TradeOrderItem:
    """对应 AgentTradeOrderItemVO。"""

    sku_id: int
    product_id: int
    sku_code: str
    spec_desc: str
    price: int | None
    quantity: int
    item_amount: int | None


@dataclass(frozen=True)
class TradeOrder:
    """对应 AgentTradeOrderVO；不含收货人信息是上游的设计，这里也拿不到。"""

    order_no: str
    user_id: int
    merchant_id: int
    total_amount: int | None
    pay_amount: int | None
    status: str
    create_time: str
    pay_time: str
    ship_time: str
    finish_time: str
    items: tuple[TradeOrderItem, ...] = ()


@dataclass(frozen=True)
class AfterSale:
    """对应 AgentAfterSaleVO。"""

    after_sale_no: str
    order_no: str
    user_id: int
    merchant_id: int
    amount: int | None
    reason: str
    status: str
    remark: str
    refund_time: str
    create_time: str


class AgentOrderClient:
    """一个实例 = 一份配置。每次请求自建 AsyncClient，与 CatalogClient 一致。"""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport

    async def fetch_orders(
        self, user_id: int, order_no: str | None = None
    ) -> list[TradeOrder]:
        params: dict = {"userId": int(user_id)}
        if order_no:
            params["orderNo"] = order_no
        rows = await self._get_list("/api/agent/trade-orders", params, "订单")
        return [self._parse_order(row) for row in rows]

    async def fetch_after_sales(
        self,
        user_id: int,
        order_no: str | None = None,
        status: str | None = None,
    ) -> list[AfterSale]:
        params: dict = {"userId": int(user_id)}
        if order_no:
            params["orderNo"] = order_no
        if status:
            params["status"] = status
        rows = await self._get_list("/api/agent/after-sales", params, "售后")
        return [self._parse_after_sale(row) for row in rows]

    async def _get_list(self, path: str, params: dict, label: str) -> list[dict]:
        token = (self._settings.agent_service_token or "").strip()
        if not token:
            # 与 CatalogClient 同一 fail-closed：没配 token 就不发请求
            raise UpstreamError("AGENT_SERVICE_TOKEN 未配置")

        url = self._settings.agent_service_base_url.rstrip("/") + path
        headers = {"X-Agent-Token": token}
        try:
            async with httpx.AsyncClient(
                timeout=CATALOG_TIMEOUT_SECONDS, transport=self._transport
            ) as client:
                response = await client.get(url, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                f"{label}上游超时({CATALOG_TIMEOUT_SECONDS}s): {type(exc).__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(f"{label}上游连接失败: {type(exc).__name__}") from exc

        if response.status_code < 200 or response.status_code >= 300:
            raise UpstreamError(f"{label}上游返回 HTTP {response.status_code}")

        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamError(f"{label}上游返回的不是合法 JSON") from exc
        return self._parse_list(body, label)

    @staticmethod
    def _parse_list(body, label: str) -> list[dict]:
        if not isinstance(body, dict):
            raise UpstreamError(f"{label}上游返回结构不符: 顶层不是对象")
        code = body.get("code")
        if code != 0:
            raise UpstreamError(f"{label}上游返回业务错误 code={code!r}")
        data = body.get("data")
        if not isinstance(data, list):
            raise UpstreamError(f"{label}上游返回结构不符: data 不是数组")
        for item in data:
            if not isinstance(item, dict):
                raise UpstreamError(f"{label}上游返回结构不符: data 元素不是对象")
        return data

    @staticmethod
    def _parse_order(row: dict) -> TradeOrder:
        raw_items = row.get("items")
        items: list[TradeOrderItem] = []
        for item in raw_items if isinstance(raw_items, list) else []:
            if not isinstance(item, dict):
                continue
            items.append(
                TradeOrderItem(
                    sku_id=_as_int(item.get("skuId")),
                    product_id=_as_int(item.get("productId")),
                    sku_code=_as_text(item.get("skuCode")),
                    spec_desc=_as_text(item.get("specDesc")),
                    price=_as_opt_int(item.get("price")),
                    quantity=_as_int(item.get("quantity")),
                    item_amount=_as_opt_int(item.get("itemAmount")),
                )
            )
        return TradeOrder(
            order_no=_as_text(row.get("orderNo")),
            user_id=_as_int(row.get("userId")),
            merchant_id=_as_int(row.get("merchantId")),
            total_amount=_as_opt_int(row.get("totalAmount")),
            pay_amount=_as_opt_int(row.get("payAmount")),
            status=_as_text(row.get("status")),
            create_time=_as_text(row.get("createTime")),
            pay_time=_as_text(row.get("payTime")),
            ship_time=_as_text(row.get("shipTime")),
            finish_time=_as_text(row.get("finishTime")),
            items=tuple(items),
        )

    @staticmethod
    def _parse_after_sale(row: dict) -> AfterSale:
        return AfterSale(
            after_sale_no=_as_text(row.get("afterSaleNo")),
            order_no=_as_text(row.get("orderNo")),
            user_id=_as_int(row.get("userId")),
            merchant_id=_as_int(row.get("merchantId")),
            amount=_as_opt_int(row.get("amount")),
            reason=_as_text(row.get("reason")),
            status=_as_text(row.get("status")),
            remark=_as_text(row.get("remark")),
            refund_time=_as_text(row.get("refundTime")),
            create_time=_as_text(row.get("createTime")),
        )

    async def aclose(self) -> None:
        """每次调用自建连接，无常驻资源需要释放（与 CatalogClient 一致）。"""
        return None

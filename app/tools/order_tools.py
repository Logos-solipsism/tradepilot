"""用户域工具：把订单 / 售后查询绑定到当前登录用户。

为什么不在共享 CatalogToolbox 上存 user_id：get_toolbox() 的实例缓存在 app.state，
所有用户共用；user_id 一旦成为实例字段，并发下 A 的请求就可能读到 B 的 userId。
这里改成每次请求包一层 UserScopedToolbox：user_id 是构造时传入、之后不再改的
私有字段，共享底座只保留无用户态的商品检索能力。订单客户端同样不存用户态，
user_id 是每次调用的显式参数。
"""

from __future__ import annotations

import logging

from app.errors import UpstreamError
from app.tools.catalog_tools import _dump, _error, _parse_arguments, _truncate
from app.tools.order_client import AfterSale, TradeOrder
from app.tools.specs import AFTER_SALE_STATUSES, TOOL_MY_AFTER_SALES, TOOL_MY_ORDERS

log = logging.getLogger(__name__)

_ORDER_KEYS = frozenset({"order_no"})
_AFTER_SALE_KEYS = frozenset({"order_no", "status"})


class UserScopedToolbox:
    """按请求把票据身份和共享工具底座绑在一起；实例只活一次请求。"""

    __slots__ = ("_base", "_user_id", "_order_client")

    def __init__(self, base, user_id: int, order_client) -> None:
        self._base = base
        self._user_id = user_id
        self._order_client = order_client

    def __getattr__(self, name: str):
        # 商品域旧调用方可能读 .index 等底座属性；这里只读转发，不写回
        return getattr(self._base, name)

    async def invoke(self, name: str, arguments: str) -> tuple[str, bool]:
        if name == TOOL_MY_ORDERS:
            return await self._orders(arguments)
        if name == TOOL_MY_AFTER_SALES:
            return await self._after_sales(arguments)
        # 商品域与未知工具沿用共享底座原有语义（未知工具报"未知工具"）
        return await self._base.invoke(name, arguments)

    async def _orders(self, arguments: str) -> tuple[str, bool]:
        raw, error = _parse_arguments(arguments)
        if error is not None:
            return error, False
        rejected = _reject_unknown(raw, _ORDER_KEYS)
        if rejected is not None:
            return rejected, False
        order_no, error = _order_no(raw)
        if error is not None:
            return error, False

        try:
            orders = await self._order_client.fetch_orders(self._user_id, order_no=order_no)
        except UpstreamError as exc:
            return self._upstream_failure(TOOL_MY_ORDERS, exc)

        payload = {"count": len(orders), "items": [_order_payload(o) for o in orders]}
        return _truncate(_dump(payload)), True

    async def _after_sales(self, arguments: str) -> tuple[str, bool]:
        raw, error = _parse_arguments(arguments)
        if error is not None:
            return error, False
        rejected = _reject_unknown(raw, _AFTER_SALE_KEYS)
        if rejected is not None:
            return rejected, False
        order_no, error = _order_no(raw)
        if error is not None:
            return error, False
        status, error = _after_sale_status(raw)
        if error is not None:
            return error, False

        try:
            rows = await self._order_client.fetch_after_sales(
                self._user_id, order_no=order_no, status=status
            )
        except UpstreamError as exc:
            return self._upstream_failure(TOOL_MY_AFTER_SALES, exc)

        payload = {"count": len(rows), "items": [_after_sale_payload(r) for r in rows]}
        return _truncate(_dump(payload)), True

    @staticmethod
    def _upstream_failure(tool: str, exc: UpstreamError) -> tuple[str, bool]:
        # 上游原因只进日志；模型只拿到可归类的摘要
        log.warning("工具上游失败 tool=%s reason=%s", tool, exc.message)
        return _error("订单服务暂时不可用，请稍后再试"), False


def _reject_unknown(raw: dict, allowed: frozenset[str]) -> str | None:
    """严格拒绝未知字段：模型硬塞 user_id 也不能被当作可忽略的多余参数。"""
    unknown = sorted(set(raw) - allowed)
    if not unknown:
        return None
    return _error("不支持的参数: " + ", ".join(unknown))


def _order_no(raw: dict) -> tuple[str | None, str | None]:
    if "order_no" not in raw:
        return None, None
    value = raw["order_no"]
    if not isinstance(value, str) or not value.strip():
        return None, _error("order_no 必须是非空字符串")
    return value.strip(), None


def _after_sale_status(raw: dict) -> tuple[str | None, str | None]:
    if "status" not in raw:
        return None, None
    value = raw["status"]
    # 白名单在本地先挡：非法状态不发给上游，也不把上游的泛化报错转给模型
    if not isinstance(value, str) or value not in AFTER_SALE_STATUSES:
        return None, _error("status 必须是 APPLIED / APPROVED / REJECTED / REFUNDED 之一")
    return value, None


def _order_payload(order: TradeOrder) -> dict:
    return {
        "order_no": order.order_no,
        "status": order.status,
        "total_amount": order.total_amount,
        "pay_amount": order.pay_amount,
        "create_time": order.create_time,
        "pay_time": order.pay_time,
        "ship_time": order.ship_time,
        "finish_time": order.finish_time,
        "items": [
            {
                "product_id": item.product_id,
                "sku_id": item.sku_id,
                "sku_code": item.sku_code,
                "spec_desc": item.spec_desc,
                "price": item.price,
                "quantity": item.quantity,
                "item_amount": item.item_amount,
            }
            for item in order.items
        ],
    }


def _after_sale_payload(row: AfterSale) -> dict:
    return {
        "after_sale_no": row.after_sale_no,
        "order_no": row.order_no,
        "amount": row.amount,
        "reason": row.reason,
        "status": row.status,
        "remark": row.remark,
        "refund_time": row.refund_time,
        "create_time": row.create_time,
    }

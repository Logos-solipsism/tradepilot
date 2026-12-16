"""引用来溯源：从**工具的实际返回**里提取被引用到的商品，而不是让模型标注。

## 为什么不让模型生成引用标记

1. **它会编**。模型在答案里写 `[1]` 或 `id=45` 时，这个 id 可能根本不存在于工具返回里——
   这正是 `app/eval/gen_metrics.py` 的 id 越界率要抓的东西。让模型自报引用，
   等于让它给自己的答案判卷。
2. **护栏与引用必须是同一份数据**。生成侧护栏判的就是「答案里的 id 是否越出工具返回」，
   它的 returned_ids 来自工具返回（见 `run_gen_eval.ToolHarvest`）。如果 sources 改由模型
   标注产生，就会出现「护栏说越界、sources 却把那个 id 列出来」的自相矛盾——
   两个都自称在描述同一件事，却给出相反结论，比都不做更糟。
3. **证据本来就在手边**。`ToolTrace.result` 存的是工具返回的 JSON 原文，商品 id 就在里面。
   从确定的输入做集合提取是纯函数，可复现、零成本、不引入新的不确定性。

所以本模块只做一件事：读 traces，抽 id，去重。**它是 sources 与护栏的共同上游**。

## 防御口径

工具返回可能是：非法 JSON（`catalog_tools._truncate` 截断后尾部会多出「...(已截断)」，
那份文本已经不是合法 JSON）、`{"error": ...}` 的失败报文、字段缺失、`items` 不是列表。
这些情况一律**跳过这一条 trace**，不抛异常：
提取引用是旁路能力，它失败绝不该让整轮对话 502——宁可不给引用，也不能给错的。
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import BaseModel

from app.tools.specs import TOOL_DETAIL, TOOL_SEARCH

if TYPE_CHECKING:  # 只在类型检查时引入：本模块不该为了一个注解就把 LangGraph 拖进来
    from app.agent.loop import ToolTrace


class Source(BaseModel):
    """一条引用来源。

    `product_id` 用下划线而不是 camelCase：同一条响应体里 `session_id` / `tool_calls`
    都是下划线，一个字段换风格只会让读这份 JSON 的人多一次疑惑。
    Java 侧把它映射成 camelCase 的 `productId` 再给前端（与 `min_price` -> `minPrice` 同一做法）。
    """

    product_id: int
    title: str
    # 这条商品是从哪个工具查出来的（search_products / get_product_detail），
    # 用于排查"这条引用到底算不算证据"——两个工具的可信度是同等的，但来源要能追溯。
    tool: str


def _as_int(value: object) -> int | None:
    """只认真正的整数：bool 是 int 的子类，必须挡掉（True 会变成 1）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _title(value: object) -> str:
    """标题只是展示文案：缺了不该连 id 一起丢，id 才是引用的锚点。"""
    return value if isinstance(value, str) else ""


def extract_sources(traces: list["ToolTrace"]) -> list[Source]:
    """从工具调用记录里提取来源，按**出现顺序**去重。

    - 只看 `ok=True` 的 trace：失败工具返回的是 `{"error": ...}`，那不是证据；
    - `search_products` 形如 `{"count":2,"items":[{"id":45,"title":"..."}]}`
      -> 取 `items[].id`；
    - `get_product_detail` 形如 `{"id":45,"title":"..."}` -> 取顶层 `id`；
    - 去重按 product_id：同一商品在搜索里露过一次、详情里又露过一次，只算一条
      （用户看到两遍同一个商品链接只会觉得乱）。
    """
    seen: set[int] = set()
    sources: list[Source] = []
    for trace in traces:
        if not getattr(trace, "ok", False):
            continue
        # 只有商品域工具的结果能证明"这是个可引用的商品"：订单/售后返回里的
        # product_id 是购买记录明细，不是可推荐的在售商品，不能变成引用卡片。
        if getattr(trace, "name", "") not in (TOOL_SEARCH, TOOL_DETAIL):
            continue
        try:
            data = json.loads(getattr(trace, "result", "") or "")
        except (TypeError, ValueError):
            # 非法 JSON（含被 _truncate 截断的文本）直接跳过：解析不了就当没查过
            continue
        if not isinstance(data, dict):
            continue
        tool = getattr(trace, "name", "")
        for product_id, title in _candidates(data):
            if product_id in seen:
                continue
            seen.add(product_id)
            sources.append(Source(product_id=product_id, title=title, tool=tool))
    return sources


def _candidates(data: dict) -> list[tuple[int, str]]:
    """一份工具返回里可能的 (id, title) 对：详情取顶层 id，搜索取 items[]。"""
    found: list[tuple[int, str]] = []

    items = data.get("items")
    # items 不是列表（缺失 / null / 被写成了字典）都不算候选，不是错误：
    # 详情工具本来就没有 items 字段，这个分支对它天然为空。
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            product_id = _as_int(item.get("id"))
            if product_id is not None and product_id > 0:
                found.append((product_id, _title(item.get("title"))))

    product_id = _as_int(data.get("id"))
    if product_id is not None and product_id > 0:
        found.append((product_id, _title(data.get("title"))))

    return found
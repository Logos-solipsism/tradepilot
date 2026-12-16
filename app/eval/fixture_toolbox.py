"""离线生成侧评测用的 fixture 工具箱。

形状与生产 `CatalogToolbox.invoke(name, arguments) -> (text, ok)` 一致，但数据只来自
`build_fixture_catalog()` 的 150 条 ProductDoc，不依赖 Java 服务，也不发网络请求。

参数校验与错误收敛复用 `CatalogToolbox` 的语义：非法 JSON / 非对象 / 参数越界 /
未知工具都收敛成 `(error JSON, False)`，不向上抛。这样评测里模型遇到的工具行为与
线上一致，判出来的失败才不是"因为评测壳不认参数"造成的假象。
"""

from __future__ import annotations

from app.eval.fixture_catalog import build_fixture_catalog
from app.retrieval.bm25 import BM25Index
from app.retrieval.catalog import ProductDoc
from app.tools.catalog_tools import (
    DEFAULT_TOP_K,
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    TOOL_DETAIL,
    TOOL_MY_AFTER_SALES,
    TOOL_MY_ORDERS,
    TOOL_SEARCH,
    _as_int,
    _dump,
    _error,
    _parse_arguments,
    _truncate,
)


class FixtureToolbox:
    """用固定商品语料实现的只读工具箱，只暴露公开的商品域工具。"""

    def __init__(self, docs: list[ProductDoc] | None = None) -> None:
        self._docs = list(docs) if docs is not None else build_fixture_catalog()
        self._by_id = {doc.id: doc for doc in self._docs}
        self._bm25 = BM25Index(self._docs)

    @property
    def docs(self) -> list[ProductDoc]:
        return self._docs

    async def invoke(self, name: str, arguments: str) -> tuple[str, bool]:
        raw, error = _parse_arguments(arguments)
        if error is not None:
            return error, False

        if name == TOOL_SEARCH:
            return self._search(raw)
        if name == TOOL_DETAIL:
            return self._detail(raw)
        if name in (TOOL_MY_ORDERS, TOOL_MY_AFTER_SALES):
            # 与 CatalogToolbox 一致：用户域工具需要登录票据，评测壳没有用户上下文
            return _error("该工具需要登录用户上下文"), False
        return _error(f"未知工具: {name}"), False

    def _search(self, raw: dict) -> tuple[str, bool]:
        query = raw.get("query")
        if not isinstance(query, str) or not query.strip():
            return _error("query 不能为空"), False
        if len(query) > MAX_QUERY_CHARS:
            return _error(f"query 长度不能超过 {MAX_QUERY_CHARS}"), False
        top_k = raw.get("top_k", DEFAULT_TOP_K)
        if top_k is None:
            top_k = DEFAULT_TOP_K
        parsed_k = _as_int(top_k)
        if parsed_k is None or parsed_k < 1 or parsed_k > MAX_TOP_K:
            return _error(f"top_k 必须是 1..{MAX_TOP_K} 的整数"), False

        hits = self._bm25.search_fused(query, top_k=parsed_k)
        items = [
            {
                "id": doc.id,
                "title": doc.title,
                "min_price": doc.min_price,
                "sku_count": doc.sku_count,
            }
            for doc, _score in hits
        ]
        return _truncate(_dump({"count": len(items), "items": items})), True

    def _detail(self, raw: dict) -> tuple[str, bool]:
        product_id = _as_int(raw.get("product_id"))
        if product_id is None or product_id < 1:
            return _error("product_id 必须是正整数"), False

        doc = self._by_id.get(product_id)
        if doc is None:
            # 与真实 CatalogClient 的业务结果一致：没有这个商品是 (error, False) 而不是故障
            return _error("没有找到这个商品"), False

        # fixture 只有 ProductDoc，没有 SKU 明细：只取 ProductDoc 真实存在的字段，
        # 字段形状与真实 _detail_payload 一致（id/title/description/min_price/skus）；
        # skus 给空列表，不编造 sku_code/spec_desc/stock。
        payload = {
            "id": doc.id,
            "title": doc.title,
            "description": doc.description,
            "min_price": doc.min_price,
            "skus": [],
        }
        return _truncate(_dump(payload)), True


def build_fixture_toolbox() -> FixtureToolbox:
    return FixtureToolbox()

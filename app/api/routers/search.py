"""POST /search：AI 搜索的检索入口（纯词法+向量，不调生成模型）。

检索走**三路 RRF 融合**（原文 token 的 BM25 + 泛化词的同源 BM25 + 向量余弦），
因此响应里的 score 是**融合分**（量级 ~0.03），不是 BM25 分、不是余弦分、
也不是相关度百分比。

**向量路随时可能缺席，缺席时退化为两路而不是失败**：文档向量要 embed 全量商品、
query 向量要调一次上游，两者都可能挂。两路结果本身是正确且可用的，向量只是排序增强，
所以这里统一降级两路 + WARNING，绝不把"向量没建起来"变成 503、也绝不变空结果。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request

from app.api.deps import (
    TicketContext,
    get_catalog_index,
    get_vector_cache,
    require_ticket,
)
from app.api.schemas import SearchData, SearchEnvelope, SearchHit, SearchRequestBody
from app.errors import UpstreamError
from app.observability.timing import StageRecorder
from app.retrieval.bm25 import BM25Index
from app.retrieval.catalog import CatalogIndex, ProductDoc
from app.retrieval.vector_cache import VectorCache

log = logging.getLogger(__name__)

router = APIRouter(tags=["search"])


class _Bm25Cache:
    """目录不变就不重建索引：BM25 建索引是 O(文档数)，不能每个请求重做。

    以 CatalogIndex 交出的 list 对象身份判断是否换代——CatalogIndex 每次
    刷新都会赋一个新 list，身份变化即意味着要重建。
    """

    def __init__(self) -> None:
        self._source: list | None = None
        self._index: BM25Index | None = None

    def get(self, docs: list) -> BM25Index:
        if self._index is None or self._source is not docs:
            self._index = BM25Index(docs)
            self._source = docs
        return self._index

    def is_current(self, docs: list) -> bool:
        """本代目录的索引是否已经建好：用来区分"这次搜索"与"顺手重建索引"的耗时。"""
        return self._index is not None and self._source is docs


def get_bm25_cache(request: Request) -> _Bm25Cache:
    cache = getattr(request.app.state, "bm25_cache", None)
    if cache is None:
        cache = _Bm25Cache()
        request.app.state.bm25_cache = cache
    return cache


def _search_three_way(
    index: BM25Index, vectors, body: SearchRequestBody, ctx: TicketContext
) -> list[tuple[ProductDoc, float]] | None:
    """走三路；query 向量这一步失败时返回 None 让调用方退回两路。

    **只接 UpstreamError**（上游超时/非 2xx/结构不符——这才是"embedding 调用失败"）。
    其他的 ValueError 不接：那是维度不符或文档集守卫，属于"代码/状态出错了"，
    降级会把一个结构性缺陷变成一条永远存在的 WARNING，正好和守卫要"顶到脸上"的意图相反。
    """
    try:
        return index.search_fused_three(body.query, vectors, top_k=body.top_k)
    except UpstreamError as exc:
        log.warning(
            "query 向量失败，本次请求降级为两路 BM25 user_id=%s trace_id=%s is_fake=%s: %s: %s",
            ctx.user_id,
            body.trace_id or ctx.trace_id,
            vectors.is_fake,
            type(exc).__name__,
            exc,
        )
        return None


@router.post("/search", response_model=SearchEnvelope)
async def search(
    body: SearchRequestBody,
    ctx: TicketContext = Depends(require_ticket),
    catalog: CatalogIndex = Depends(get_catalog_index),
    cache: _Bm25Cache = Depends(get_bm25_cache),
    vector_cache: VectorCache = Depends(get_vector_cache),
) -> SearchEnvelope:
    timing = StageRecorder(trace_id=body.trace_id or ctx.trace_id, route="/search")

    # UpstreamError 由 main.py 的异常处理器转成真实 HTTP 502：
    # 目录拉取失败绝不能降级成空结果——那等于对调用方说假话
    with timing.span("catalog.docs"):
        docs = await catalog.docs()
    hits: list[SearchHit] = []
    route = "two"
    build_spawned = False
    # 索引耗时按"本代是否已就绪"分开记：ready 时 index.get 只是一次对象身份比较（≈0ms），
    # 不 ready 时它包含 O(文档数) 的建索引。混成一段的话，"目录换代导致的抖动"会被平均掉。
    index_ready = False
    if docs:
        with timing.span("index.wait"):
            index_ready = cache.is_current(docs)
        with timing.span("index.get", rebuilt=not index_ready):
            index = cache.get(docs)
        # 向量索引**永远不在这里同步建**：全量 embed 要 2-3 秒，同步建等于让第一个
        # 用户白等。没建好就先起后台线程，本次请求照常用两路返回稳定结果。
        with timing.span("vector.peek", state=vector_cache.state(docs)):
            vectors = vector_cache.peek(docs)
        if vectors is None:
            # 本请求只是"起线程"，不等它跑完：所以这一段量的是线程启动开销（亚毫秒），
            # 真正的建索引耗时在后台线程里，由 vector_cache 的日志交代，不能记到请求头上
            with timing.span("vector.request_build"):
                build_spawned = vector_cache.request_build(docs)
        fused = None
        if vectors is not None:
            with timing.span("retrieval.fused_three"):
                fused = _search_three_way(index, vectors, body, ctx)
            if fused is not None:
                route = "three"
        if fused is None:
            # 向量路缺席（没建好 / 建失败 / 本次 query 失败）→ 两路。
            # 这不是降级的近似：search_fused 就是接入三路之前线上一直在跑的那条路
            with timing.span("retrieval.two_way"):
                fused = index.search_fused(body.query, top_k=body.top_k)
        hits = [
            SearchHit(
                id=doc.id,
                title=doc.title,
                min_price=doc.min_price,
                sku_count=doc.sku_count,
                score=score,
            )
            for doc, score in fused
        ]
    # 向量路的状态**只在切换点打日志**（不随请求刷屏）。降级那一次一定是 WARNING，
    # 因此"这一代目录退化了"不会只活在某个被淹没的 debug 行里。
    if docs:
        vector_cache.log_transition(vector_cache.state(docs))
    indexed = len(docs)
    log.info(
        "search done user_id=%s trace_id=%s indexed=%d hits=%d route=%s vectors=%s is_fake=%s",
        ctx.user_id,
        body.trace_id or ctx.trace_id,
        indexed,
        len(hits),
        route,
        vector_cache.state(docs) if docs else "idle",
        vector_cache.is_fake,
    )
    # 一行 JSON 收口：trace_id / route / stage / ms 固定，其余字段随路由给上下文。
    # index_ready=ready 表示本代向量索引已就绪（三路可用），building/degraded 即降级两路。
    timing.emit(
        user_id=ctx.user_id,
        hits=len(hits),
        indexed=indexed,
        # route 是检索路径（two=两路 BM25 / three=三路 RRF），只在检索这一层有意义
        search_route=route,
        index_rebuilt=not index_ready,
        vector_state=vector_cache.state(docs) if docs else "idle",
        # 本请求是否顺手起了向量索引的后台构建（不影响本请求耗时，但解释"下一次为什么变三路"）
        vector_build_spawned=build_spawned,
        is_fake=vector_cache.is_fake,
    )
    # query 原样回显：不 trim、不改写
    return SearchEnvelope(
        code=0,
        message="ok",
        data=SearchData(query=body.query, hits=hits, indexed=indexed),
    )

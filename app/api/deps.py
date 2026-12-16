"""FastAPI 依赖：票据校验（唯一可信身份来源）、trace_id、共享组件。"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Request

from app.config import Settings
from app.errors import TicketInvalidError
from app.llm.client import LlmClient
from app.retrieval.catalog import CatalogClient, CatalogIndex
from app.retrieval.vector_cache import VectorCache, build_vector_cache
from app.security.ticket import TicketError, verify
from app.session.base import SessionStore
from app.tools.catalog_tools import CatalogToolbox
from app.tools.order_client import AgentOrderClient
from app.tools.order_tools import UserScopedToolbox


@dataclass(frozen=True)
class TicketContext:
    user_id: int
    trace_id: str | None


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_session_store(request: Request) -> SessionStore:
    return request.app.state.session_store


def get_llm_client(request: Request) -> LlmClient:
    return request.app.state.llm_client


def get_catalog_index(request: Request) -> CatalogIndex:
    """通常由 lifespan 建好；若没跑（极端场景）就地补一个，别让 /health 500。"""
    index = getattr(request.app.state, "catalog_index", None)
    if index is None:
        settings = request.app.state.settings
        client = getattr(request.app.state, "catalog_client", None)
        if client is None:
            client = CatalogClient(settings)
            request.app.state.catalog_client = client
        index = CatalogIndex(client, ttl_seconds=settings.catalog_cache_ttl_seconds)
        request.app.state.catalog_index = index
    return index


def get_vector_cache(request: Request) -> VectorCache:
    """第三路的缓存（文档向量 + query 向量），通常由 create_app 建好。

    与 `_Bm25Cache` 不同的地方：这一份由应用装配时建好并挂在 state 上，因为它是
    `build_embedder` 决定的结果——"有没有配 EMBEDDING_API_KEY"必须在**启动日志**里
    就喊出来，等到第一个请求才喊就等于线上降级跑了很久才被看见。
    构造本身不发任何请求（文档向量是按需在后台建的），所以放在装配期不拖慢启动。
    """
    cache = getattr(request.app.state, "vector_cache", None)
    if cache is None:
        # 极端场景（没走 create_app 的装配）：就地补一份，WARNING 同样会打
        cache = build_vector_cache(request.app.state.settings)
        request.app.state.vector_cache = cache
    return cache


async def require_ticket(
    request: Request,
    settings: Settings = Depends(get_settings_dep),
) -> TicketContext:
    """校验 X-Internal-Ticket，返回调用方 userId。票据是 userId 的唯一来源。"""
    ticket = request.headers.get("X-Internal-Ticket")
    try:
        user_id = verify(ticket, secret=settings.internal_secret)
    except TicketError as exc:
        # 不把具体失败原因回给调用方：401 的语义只有"你没被信任"
        raise TicketInvalidError() from exc
    return TicketContext(user_id=user_id, trace_id=request.headers.get("X-Trace-Id"))

def get_toolbox(
    request: Request,
    ctx: TicketContext = Depends(require_ticket),
) -> UserScopedToolbox:
    """给导购 Agent 用的工具集合（每次请求一份用户作用域包装）。

    共享底座 CatalogToolbox 按索引对象身份缓存在 app.state（内部缓存 BM25，重建代价高），
    它不含任何用户态。缓存里的 user_id 一旦成为实例字段，并发请求就会串用户，所以这里
    每次请求新建 UserScopedToolbox，把票据里的 user_id 固定在这一个请求的实例上。
    """
    index = get_catalog_index(request)
    cached = getattr(request.app.state, "toolbox", None)
    if cached is not None and cached.index is index:
        base = cached
    else:
        client = getattr(request.app.state, "catalog_client", None)
        if client is None:
            client = CatalogClient(request.app.state.settings)
            request.app.state.catalog_client = client
        base = CatalogToolbox(index, client)
        request.app.state.toolbox = base

    order_client = getattr(request.app.state, "order_client", None)
    if order_client is None:
        order_client = AgentOrderClient(request.app.state.settings)
        request.app.state.order_client = order_client
    # 注意：缓存的只是无用户态的 base；包装器不经 app.state 复用
    return UserScopedToolbox(base, ctx.user_id, order_client)


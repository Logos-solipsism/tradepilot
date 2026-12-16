"""POST /chat：Java 后端转发进来的唯一入口（浏览器不直接调它）。"""

from __future__ import annotations

import json
import logging
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agent.loop import run_tool_loop, stream_final_answer
from app.agent.prompt import SYSTEM_PROMPT
from app.agent.sources import extract_sources
from app.api.deps import (
    TicketContext,
    get_llm_client,
    get_session_store,
    get_toolbox,
    require_ticket,
)
from app.api.schemas import ApiEnvelope, ChatData, ChatRequestBody, Usage
from app.llm.client import LlmClient
from app.observability.instrument import CountedLlm, CountedToolbox
from app.observability.timing import StageRecorder, span
from app.session.base import CompactionState, SessionStore
from app.session.compaction import compact_incremental, inject_summary, should_compact
from app.tools.order_tools import UserScopedToolbox

log = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


# response_model=None：这个接口有两种响应形状（JSON 信封 / SSE 流），
# 不能钉死成一种，否则 FastAPI 会把 StreamingResponse 也按信封序列化。
@router.post("/chat", response_model=None)
async def chat(
    body: ChatRequestBody,
    ctx: TicketContext = Depends(require_ticket),
    store: SessionStore = Depends(get_session_store),
    llm: LlmClient = Depends(get_llm_client),
    toolbox: UserScopedToolbox = Depends(get_toolbox),
):
    session_id = body.session_id or str(uuid.uuid4())
    trace_id = body.trace_id or ctx.trace_id

    # 分段计时只在本函数内建一次，再包给下面两条路径共用。之所以不放进 Depends：
    # 打点器要带上"这次是 /chat 还是 /search"，而依赖解析时还不知道路由走哪条。
    timing = StageRecorder(trace_id=trace_id, route="/chat")
    # 包装而不是改 LlmClient / CatalogToolbox：计时是"这一次请求"的属性，
    # 不该让两个可复用组件持有请求上下文。包装之后 is_fake / aclose 等契约逐字不变。
    llm = CountedLlm(llm, timing)
    toolbox = CountedToolbox(toolbox, timing)

    with timing.span("session.load"):
        history = await store.load(ctx.user_id, session_id)

    # 历史够长时先压成"摘要 + 最近几条"，再交给 Agent。
    # 放在这里而不是存储层，是因为压缩要调模型：落盘那一步必须保持确定、快、可重试
    # （理由见 app/session/compaction.py 的模块 docstring）。
    system_prompt, history_for_llm = await _prepare_context(
        llm, history, timing, store=store, user_id=ctx.user_id, session_id=session_id
    )

    # 流式：只在显式要求时走。默认路径（stream=False）与改动前逐字一致，
    # Java 侧仍按原来的信封解析，不受任何影响。
    if body.stream:
        return StreamingResponse(
            _sse_stream(
                store, llm, toolbox, ctx.user_id, session_id, trace_id, history_for_llm,
                body.message,
                timing=timing,
                system_prompt=system_prompt,
            ),
            media_type="text/event-stream",
            headers={
                # 关掉反向代理的缓冲，否则"流式"会被攒成一整块再发，白做
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # UpstreamError 由 main.py 的异常处理器转成真实 HTTP 502
    outcome = await run_tool_loop(
        llm, toolbox, history_for_llm, body.message, system_prompt=system_prompt
    )

    # 只落用户与最终回答：工具往返不写进会话，否则历史窗口会被工具 JSON 塞满，
    # 后面每一轮都要为这些中间结果重复付 token。
    with timing.span("session.append"):
        await store.append(
            ctx.user_id,
            session_id,
            [
                {"role": "user", "content": body.message},
                {"role": "assistant", "content": outcome.answer},
            ],
        )
    log.info(
        "chat done user_id=%s session_id=%s trace_id=%s history=%d tools=%d rounds=%d",
        ctx.user_id,
        session_id,
        trace_id,
        len(history),
        len(outcome.tool_calls),
        len(outcome.tool_calls) + 1,
    )
    # 一行 JSON 收口：trace_id / route / stage / ms 是固定字段，其余随路由给上下文。
    # 放在 return 之前、序列化之外——量到的是"后端处理完"，不含响应体编码时间。
    timing.emit(
        user_id=ctx.user_id,
        session_id=session_id,
        stream=False,
        history=len(history),
        tool_calls=len(outcome.tool_calls),
        usage_total=outcome.usage.total,
    )
    return ApiEnvelope(
        code=0,
        message="ok",
        data=ChatData(
            answer=outcome.answer,
            session_id=session_id,
            tool_calls=[
                {"name": t.name, "arguments": t.arguments, "ok": t.ok}
                for t in outcome.tool_calls
            ],
            usage=Usage(
                input=outcome.usage.input,
                output=outcome.usage.output,
                total=outcome.usage.total,
            ),
            # 引用与生成侧护栏同源：都读 traces 里的工具返回原文，不看答案里写了什么。
            sources=extract_sources(outcome.tool_calls),
        ),
    )


async def _load_compaction(store, user_id, session_id) -> CompactionState | None:
    """读已持久化的摘要与覆盖游标；旧后端没有这个方法时按"无摘要"降级。"""
    if store is None or user_id is None or session_id is None:
        return None
    loader = getattr(store, "load_compaction", None)
    if not callable(loader):
        return None
    try:
        state = await loader(user_id, session_id)
    except Exception as exc:  # noqa: BLE001 - 读摘要失败不能影响这一轮回答
        log.warning("读取摘要失败，按无摘要降级: %s", type(exc).__name__)
        return None
    if not isinstance(state, CompactionState):
        return None
    return state


async def _save_compaction(store, user_id, session_id, state: CompactionState) -> None:
    """写摘要与游标；旧后端没有这个方法时什么都不做（只在内存里生效）。"""
    if store is None or user_id is None or session_id is None:
        return
    saver = getattr(store, "save_compaction", None)
    if not callable(saver):
        return
    try:
        await saver(user_id, session_id, state)
    except Exception as exc:  # noqa: BLE001 - 写摘要失败不能影响这一轮回答
        log.warning("写入摘要失败: %s", type(exc).__name__)


async def _prepare_context(
    llm,
    history: list[dict],
    timing=None,
    *,
    store=None,
    user_id=None,
    session_id=None,
) -> tuple[str, list[dict]]:
    """决定这一轮把哪些历史、配哪份 system prompt 交给 Agent。

    摘要与覆盖游标按 (user_id, session_id) 持久化在会话 store 里：
    - 投给模型的最近历史是本轮仍要用到的部分（游标之后的）；
    - 只有"尚未被摘要覆盖的消息数"超过阈值才再次调用压缩器；
    - 只压游标之后、保留区之前的新增消息，旧摘要作为上下文一并合并；
    - 压缩失败 / 空摘要 / fake 模式：旧摘要继续注入，游标与存储保持原样。
    """
    state = await _load_compaction(store, user_id, session_id) if history else None
    summary = state.summary if state else ""
    covered = min(max(state.covered if state else 0, 0), len(history))

    if not should_compact(history, covered=covered):
        recent = history[covered:] if covered else history
        return inject_summary(SYSTEM_PROMPT, summary), recent

    with span(timing, "session.compact"):
        new_summary, kept = await compact_incremental(
            history, covered, llm, previous_summary=summary
        )
    if not new_summary:
        # 失败不覆盖旧摘要、不推进游标：下一次越线还会重新尝试压这些新增消息
        return inject_summary(SYSTEM_PROMPT, summary), kept

    new_covered = len(history) - len(kept)
    await _save_compaction(
        store,
        user_id,
        session_id,
        CompactionState(summary=new_summary, covered=new_covered),
    )
    # 摘要进 system prompt 而不是伪装成一条消息：伪装会污染角色语义（见 compaction 模块说明）
    return inject_summary(SYSTEM_PROMPT, new_summary), kept


async def _sse_stream(
    store, llm, toolbox, user_id, session_id, trace_id, history, message, timing=None,
    system_prompt: str = SYSTEM_PROMPT,
):
    """把流式回答包成 SSE 事件，并负责落会话。

    帧格式（每条都是 `data: <json>\n\n`）：

    - `{"type":"delta","text":"..."}` —— 增量文本，可能很多条；
    - `{"type":"done","session_id":"..."}` —— 结束；此时会话已经落盘；
    - `{"type":"error","message":"..."}` —— 上游失败。

    为什么要自己拼帧而不是直接 yield 原始文本：调用方（Java）要同时知道
    **文本什么时候结束**和**session_id 是什么**。只吐裸文本，调用方就得靠
    『连接关闭』来判断结束——断网和正常结束分不开。

    **落会话放在 done 之前**：先落盘再告诉调用方『完了』，否则调用方立刻
    用这个 session_id 发下一句时，历史可能还没写进去。
    """
    collected: list[str] = []
    # 审计与用量：流式路径也要能埋点，否则监控上只看得到同步调用
    sink: dict = {}
    try:
        async for chunk in stream_final_answer(
            llm, toolbox, history, message, system_prompt=system_prompt, sink=sink
        ):
            collected.append(chunk)
            yield f"data: {json.dumps({'type': 'delta', 'text': chunk}, ensure_ascii=False)}\n\n"
    except Exception as exc:  # 上游失败：在流里报错，而不是半路断开让调用方去猜
        log.warning("chat stream failed trace_id=%s cause=%s", trace_id, exc)
        if timing is not None:
            # 失败也记账：否则"流式为什么慢"永远只有成功样本可看
            timing.emit(
                user_id=user_id,
                session_id=session_id,
                stream=True,
                status="error",
                error=type(exc).__name__,
                chunks=len(collected),
            )
        payload = {"type": "error", "message": "上游模型暂时不可用"}
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        return

    answer = "".join(collected)
    if answer:
        # 与同步路径同一套规则：只落 user + assistant，工具往返不进历史
        with span(timing, "session.append"):
            await store.append(
                user_id,
                session_id,
                [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": answer},
                ],
            )
    log.info(
        "chat stream done user_id=%s session_id=%s trace_id=%s chunks=%d",
        user_id, session_id, trace_id, len(collected),
    )
    usage = sink.get("usage") or Usage()
    traces = sink.get("traces") or []
    if timing is not None:
        # 收口时机与 done 帧一致：此时会话已落盘、用量也已汇总，"这次请求花了多久"才有完整含义
        timing.emit(
            user_id=user_id,
            session_id=session_id,
            stream=True,
            status="ok",
            chunks=len(collected),
            tool_calls=len(traces),
            usage_total=usage.total,
        )
    # done 帧带上 tool_calls 与 usage：Java 侧据此打点，与同步路径的埋点口径一致。
    # 不放在 delta 帧里是因为一帧只该有一件事；放在收尾帧最自然——
    # 调用方要知道的是"这条流的完整账"。
    done = {
        "type": "done",
        "session_id": session_id,
        "tool_calls": [
            {"name": x.name, "arguments": x.arguments, "ok": x.ok} for x in traces
        ],
        "usage": {"input": usage.input, "output": usage.output, "total": usage.total},
        # 与同步路径同一个提取函数、同一份 traces：两条路径给的引用必须一模一样，
        # 否则同一句问题在流式/非流式下会看到不同的来源，用户第一反应是"这系统在乱说"。
        "sources": [s.model_dump() for s in extract_sources(traces)],
    }
    yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"

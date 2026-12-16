"""导购 Agent 的工具循环：模型 ⇄ 工具，直到给出最终回答或达到轮次上限。

为什么要有轮次上限：模型可能反复调同一个工具却不收敛（尤其工具一直返回空结果时），
没有上限就是一次请求无限次打上游、按 token 无限计费。MAX_TOOL_ROUNDS = 3 意味着
一次 /chat 最多 1 + 3 = 4 次模型调用，成本上界是可算的。

编排用 LangGraph 的 StateGraph 而不是手写 for 循环：三个节点各管一件事 ——
plan（带工具问模型一次）/ act（把模型要的工具执行掉并回灌结果）/ finalize（收口，
只要文字）。"还要不要再来一轮"由条件边回答，而不是靠循环变量和 break，
这样每条退出路径在图里都是显式的：要么 answer 有值走到 END，要么落进 finalize。

recursion_limit 与实际模型调用次数的换算（必须写死在这里，否则上限会悄悄失效）：
LangGraph 的一"超步"就是"一个节点执行一次"，它按超步计数，超步数达到 limit
时再要往下走就抛 GraphRecursionError（实测：某条路径要跑 N 个节点时，
limit = N 会报错、limit = N + 1 才通过 —— END 那次判定也算一步）。
最坏路径是跑满 max_rounds 都没收敛：plan, act, plan, act, …, plan, act, finalize，
共 2 * max_rounds + 1 个超步，所以下面取 2 * max_rounds + 2 正好够且不宽。
模型调用只发生在 plan 和 finalize 里，于是"超步上界"换算出的"调用上界"是
(max_rounds 次 plan + 1 次 finalize) = 1 + max_rounds 次，与手写版本逐字一致。

这里不碰会话存储：历史怎么落盘是 router 的事；本模块只负责"这一轮对话怎么跑完"。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agent.prompt import SYSTEM_PROMPT
from app.llm.client import LlmClient, LlmResult, LlmUsage, ToolCall
from app.tools.catalog_tools import TOOL_SPECS, CatalogToolbox

MAX_TOOL_ROUNDS = 3

MAX_ROUNDS_ANSWER = "这个问题我暂时没能查清楚，换个说法再问我一次？"


@dataclass(frozen=True)
class ToolTrace:
    """一次工具调用的审计记录：调了什么、参数原文、是否成功、返回了什么。

    `result` 是工具返回的 JSON 原文（与回灌给模型的那份逐字相同）。加它的理由只有一条：
    **引用必须从工具返回里提取，不能由模型标注**——模型标注的 id 可能是编的，而
    生成侧护栏（`app/eval/gen_metrics.py`）判的正是"答案里的 id 有没有越出工具返回"。
    两者必须读同一份数据，否则会出现"护栏说越界、sources 却列出来"的自相矛盾。

    默认空串是为了向后兼容：老调用方（以及只关心"调了什么"的埋点路径）不传也能用。
    """

    name: str
    arguments: str
    ok: bool
    result: str = ""


@dataclass(frozen=True)
class ChatOutcome:
    answer: str
    tool_calls: list[ToolTrace] = field(default_factory=list)
    usage: LlmUsage = LlmUsage()


def _plus(total: LlmUsage, extra: LlmUsage) -> LlmUsage:
    return LlmUsage(
        input=total.input + extra.input,
        output=total.output + extra.output,
        total=total.total + extra.total,
    )


def _assistant_message(content: str, tool_calls: list) -> dict:
    """把带工具调用的 assistant 轮按 OpenAI 格式回灌。

    content 为空要写成 None 而不是 ""：部分上游会拒绝空串 assistant 消息。
    """
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in tool_calls
        ],
    }


class _LoopState(TypedDict):
    """图里流动的状态：只放"这一轮对话的数据"。

    llm / toolbox 这类活对象绝不进 state：它们既没法序列化，也不该因为换了编排方式
    就换持有人。用闭包把它们捕获在节点函数里，state 只记对话本身
    （消息、待执行的调用、已用轮次、审计、累计用量、最终答案）。
    所有节点都返回"新值"而不是就地改列表，免得 state 里的引用被上一轮改写。
    """

    messages: list[dict]
    pending: list[ToolCall]
    rounds: int
    traces: list[ToolTrace]
    usage: LlmUsage
    answer: str


async def stream_final_answer(
    llm: LlmClient,
    toolbox: CatalogToolbox,
    history: list[dict],
    user_message: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_rounds: int = MAX_TOOL_ROUNDS,
    sink: dict | None = None,
) -> AsyncIterator[str]:
    """流式版本：**每一轮**（含带工具的轮）都走一次流式模型调用。

    为什么不再"非流式拿最终回答、再开流重说一遍"：那会让直答请求打两次模型，
    输出 token ×2、首字延迟 ≈ 一次完整生成 + 一次流式生成。现在每轮只调一次
    `llm.stream_round(messages, tools=TOOL_SPECS)`：

    - 文本 delta 立即 yield 给调用方；
    - 一轮结束时拿完整 LlmResult（含 usage 与按 index 拼好的 tool_calls）；
    - 有 tool_calls 就执行工具、把 assistant 轮与 tool 消息回灌后继续下一轮；
    - 没有 tool_calls 就结束。用满 max_rounds 后再来的一轮（finalize）只取文本，
      即使模型又给 tool_calls 也忽略，所以模型调用上界仍是 1 + max_rounds。

    某一轮同时吐了文本和 tool_calls 时：已吐出的文本作为 preamble 保留（不撤回），
    该轮累积的 content 原样写回 assistant 消息再跟 tool 消息；下一轮模型能看到
    "自己说过什么、查到了什么"。同一段最终回答不会被生成两次。

    fake 模式没有工具循环可言，仍直接流那一条占位文案。

    `sink`：可选的可变字典，跑完后写入 `traces`（工具调用审计）与 `usage`
    （每一轮 LlmUsage 的累计，含最终流式那一段）。
    """
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": user_message},
    ]
    traces: list[ToolTrace] = []
    usage = LlmUsage()
    if sink is not None:
        sink.setdefault("traces", traces)
        sink.setdefault("usage", usage)

    # fake 模式没有工具循环可言，直接流那一条占位文案
    if getattr(llm, "is_fake", False):
        async for chunk in llm.complete_stream(messages):
            yield chunk
        return

    rounds = 0
    while True:
        finalize = rounds >= max_rounds
        round_text: list[str] = []
        result = None
        async for event in llm.stream_round(messages, tools=TOOL_SPECS):
            if event.text:
                round_text.append(event.text)
                yield event.text
            if event.result is not None:
                result = event.result
        if result is None:
            result = LlmResult(content="".join(round_text))
        usage = _plus(usage, result.usage)
        if sink is not None:
            sink["usage"] = usage

        content = "".join(round_text)
        if not content and result.content:
            # 适配器只给汇总、没吐 delta 的情况：内容仍要下发，且只下发一次。
            content = result.content
            yield content

        # 收口轮（用满 max_rounds 之后的那次）即使模型又给 tool_calls 也忽略，
        # 否则"轮次上限"形同虚设。与 run_tool_loop 的 finalize 同一语义。
        tool_calls = [] if finalize else list(result.tool_calls or [])
        if not tool_calls:
            if finalize and not content:
                yield MAX_ROUNDS_ANSWER
            return

        # 同时有文本与 tool_calls：文本已作为 preamble 吐给用户，content 原样回灌。
        messages.append(_assistant_message(content, tool_calls))
        for call in tool_calls:
            text, ok = await toolbox.invoke(call.name, call.arguments)
            # result 存的是回灌给模型的那份原文：引用提取与生成侧护栏都读它。
            # 工具失败也照样进审计：ok=False 是证据，不是中断理由。
            traces.append(
                ToolTrace(name=call.name, arguments=call.arguments, ok=ok, result=text)
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        rounds += 1



async def run_tool_loop(
    llm: LlmClient,
    toolbox: CatalogToolbox,
    history: list[dict],
    user_message: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> ChatOutcome:
    """跑一轮完整对话：system + 历史 + 本轮问题，必要时穿插工具调用。"""
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": user_message},
    ]

    if getattr(llm, "is_fake", False):
        # fake 模式不该假装调工具：不发 tools，也就不会有 tool_calls。
        # 它一次 complete 就结束，没有"循环"可编排，所以直接短路、不进图 ——
        # 硬画成单节点图只是装饰，还会让"绝不发 tools"这条多绕一道手。
        result = await llm.complete(messages)
        return ChatOutcome(answer=result.content, tool_calls=[], usage=result.usage)

    async def _plan(state: _LoopState) -> dict:
        """带工具问模型一次。它要么要调工具，要么直接给答案。"""
        result = await llm.complete(state["messages"], tools=TOOL_SPECS)
        usage = _plus(state["usage"], result.usage)
        if not result.tool_calls:
            # 收敛了：answer 落进 state，条件边据此走到 END
            return {"usage": usage, "answer": result.content, "pending": []}
        # 先把 assistant 轮回灌进上下文（工具结果要跟在它后面），再把待执行的调用
        # 交给 act —— 顺序与手写版本一致：assistant 一轮、随后每个工具一条 tool 消息。
        return {
            "usage": usage,
            "messages": [*state["messages"], _assistant_message(result.content, result.tool_calls)],
            "pending": list(result.tool_calls),
        }

    async def _act(state: _LoopState) -> dict:
        """逐个执行模型要的工具，结果按 OpenAI 格式回灌。"""
        traces = list(state["traces"])
        messages = list(state["messages"])
        for call in state["pending"]:
            text, ok = await toolbox.invoke(call.name, call.arguments)
            # 工具失败也照样进审计：ok=False 是给调用方的证据，不是中断理由
            traces.append(
                ToolTrace(name=call.name, arguments=call.arguments, ok=ok, result=text)
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        return {
            "messages": messages,
            "traces": traces,
            "pending": [],
            "rounds": state["rounds"] + 1,
        }

    async def _finalize(state: _LoopState) -> dict:
        """用满轮次还没收敛：再问一次，只要文字。

        这次即使又给 tool_calls 也忽略，否则"上限"形同虚设 ——
        必须有一次是无论如何都要收口的，所以这里既不执行工具、也不回灌 assistant 轮。
        复用 CALL 的 tools 参数与手写版本保持一致（上游请求体逐字不变），
        只是把回复里的 tool_calls 丢掉。
        """
        result = await llm.complete(state["messages"], tools=TOOL_SPECS)
        return {
            "usage": _plus(state["usage"], result.usage),
            "answer": result.content or MAX_ROUNDS_ANSWER,
        }

    def _after_plan(state: _LoopState) -> str:
        """有待执行的工具就去 act，否则模型已经给了答案，收工。"""
        return "act" if state["pending"] else "done"

    def _after_act(state: _LoopState) -> str:
        """轮次没用完就再问一轮，用完了就去收口。"""
        return "finalize" if state["rounds"] >= max_rounds else "plan"

    workflow = StateGraph(_LoopState)
    workflow.add_node("plan", _plan)
    workflow.add_node("act", _act)
    workflow.add_node("finalize", _finalize)
    # max_rounds <= 0 表示一轮都不许跑，直接收口：入口就是 finalize，
    # 等价于手写版本里 range(0) 一次都不执行、直接落到兜底那次 complete。
    workflow.set_entry_point("plan" if max_rounds > 0 else "finalize")
    workflow.add_conditional_edges("plan", _after_plan, {"act": "act", "done": END})
    workflow.add_conditional_edges("act", _after_act, {"plan": "plan", "finalize": "finalize"})
    workflow.add_edge("finalize", END)

    final_state = await workflow.compile().ainvoke(
        {
            "messages": messages,
            "pending": [],
            "rounds": 0,
            "traces": [],
            "usage": LlmUsage(),
            "answer": "",
        },
        # 上界换算见模块 docstring：最坏 2 * max_rounds + 1 个超步，limit 要再 +1。
        # 兜底 max(..., 2)：max_rounds <= 0 时路径只剩 finalize 一个超步，而 LangGraph
        # 要求 limit >= 1 且"刚好等于超步数"仍会报错，所以给到 2 才是那条路径的最小可用值。
        config={"recursion_limit": max(2, 2 * max_rounds + 2)},
    )

    return ChatOutcome(
        answer=final_state["answer"],
        tool_calls=final_state["traces"],
        usage=final_state["usage"],
    )

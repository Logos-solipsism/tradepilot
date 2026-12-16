"""上下文压缩：把"即将被丢弃的历史"换成一段摘要，而不是直接扔掉。

**为什么放在应用层、不放进会话存储**：`trim_window` 现在是纯函数——同样的输入永远
给出同样的输出，没有 IO、没有模型调用。存储层每写一次就调它一次（memory / redis 两个
后端都是），把模型调用塞进那条路径等于让"落盘"这个本该确定、快、可重试的动作
变成一次会超时、会失败、还会改变落盘内容的外部调用。所以压缩只发生在 `/chat`：
那里本来就要为这次回答调模型，多一次调用的代价是可控的；而写历史的地方一次模型
都不该调。

**成本要说清楚**：压缩本身要**多花一次 LLM 调用**（输入是整段被压缩的历史，输出是
一段摘要）。这笔钱只有在两个条件同时成立时才划算：

1. 历史足够长——被压缩掉的部分比"摘要 + 这次调用本身的开销"更贵；
2. 压缩不是每轮都发生——触发一次之后历史会变短，要过若干轮才会再次越线。

按本仓库的窗口设置（`SESSION_WINDOW=20` 条、一条消息约几十到上百 token），一轮完整
对话是 user+assistant 两条。所以：

- 触发阈值取 **12 条**（约 6 轮）：再往上就接近窗口上限，压缩能省的 token 才开始
  抵得过那一次调用的固定开销；再往下则是"每两三轮就压缩一次"，纯亏。
- **阈值必须严格小于 SESSION_WINDOW**，否则存储层先把历史裁到窗口以内，应用层拿到
  的永远到不了阈值——功能看着接上了，实际一次都不会触发。这是把 20 改成 12 的
  真正原因，不是为了跟任务书里的示例值对齐。
- 保留最近 **6 条**（3 轮）原文：当前这一问通常就建立在最近两三轮的偏好与排除项上，
  摘要是有损的，最近几轮必须无损。

**为什么不把摘要伪装成一条 user / assistant 消息**：那会污染角色语义——下一轮模型
会以为用户真的说过那句话，或者以为系统自己给过那个承诺；而摘要里必然包含模型的
转述与省略，一旦被当成"原话"，后续的引用、审计、以及"用户到底要什么"的判断就都
不可信了。所以压缩结果只以**文本**形式拼进 system prompt（见 `inject_summary`）。

**持久化与增量**：摘要和"覆盖到存储历史第几条"的游标一起按 (user_id, session_id)
存在会话 store 里（`CompactionState`，见 `SessionStore` 之外的可选
`CompactionStore` Protocol）。触发条件看的是**尚未被覆盖的条数**而不是窗口内总条数；
下次压缩只把"游标之后、保留区之前"的新增消息交给压缩器（旧摘要作为合并上下文一起带上，
不重喂已覆盖的原始消息）。压缩失败 / 空摘要 / fake 模式时不推进游标、不覆盖旧摘要。
"""

from __future__ import annotations

import logging

from app.session.base import Message, trim_window

log = logging.getLogger(__name__)

# 触发压缩的历史条数（理由见模块 docstring：必须 < SESSION_WINDOW，否则永远不触发）
DEFAULT_THRESHOLD = 12
# 保留原文的最近条数：3 轮对话，最近几轮有损会直接影响这一问的正确性
DEFAULT_KEEP_RECENT = 6

# 摘要的注入位置与抬头：接在 system prompt 之后，让模型知道这段是"转述"不是原话
SUMMARY_HEADER = "【更早对话的摘要】（由压缩生成，非原话；如需细节请向用户确认）"

SUMMARIZE_SYSTEM_PROMPT = (
    "你是导购会话的压缩器。把给定的一段历史对话压缩成一段客观摘要，只保留："
    "用户已表达的需求与偏好（品类、尺码、预算、场景）、已经推荐过或已被排除的商品、"
    "以及尚未解决的问题。"
    "不要寒暄，不要编造对话里没有出现的商品 id 或价格，不要评价对话质量，"
    "只输出摘要正文本身。"
)

ROLE_LABELS = {"user": "用户", "assistant": "导购"}


def uncovered_count(messages: list[Message], covered: int) -> int:
    """尚未被摘要覆盖的消息条数。covered 是已覆盖的存储历史前缀长度。"""
    return max(0, len(messages) - max(0, covered))


def should_compact(
    messages: list[Message],
    threshold: int = DEFAULT_THRESHOLD,
    *,
    covered: int = 0,
) -> bool:
    """尚未被摘要覆盖的历史条数超过阈值才压缩。

    按覆盖条数而不是窗口内总条数判断：摘要已经覆盖过的部分不会再触发一次压缩，
    这样才会"触发一次之后过若干轮才再次越线"，而不是每轮都压同一批历史。

    threshold <= 0 视为**关闭**：给运维一个不用改代码就能停掉这条路径的开关，
    而不是留一个"设成 0 就每轮都压缩"的陷阱。
    """
    if threshold <= 0:
        return False
    return uncovered_count(messages, covered) > threshold


def inject_summary(system_prompt: str, summary: str) -> str:
    """把摘要拼进 system prompt。

    没有摘要时**原样返回**：降级路径（压缩失败 / 未达阈值 / fake 模式）不能
    在提示词里留下任何空壳，否则"这一轮有没有压缩"就无法从提示词本身判断。
    """
    if not summary:
        return system_prompt
    return f"{system_prompt}\n\n{SUMMARY_HEADER}\n{summary}"


async def compact(
    messages: list[Message],
    llm,
    keep_recent: int = DEFAULT_KEEP_RECENT,
) -> tuple[str, list[Message]]:
    """把"会被丢弃的那部分"压成一段摘要，返回 (摘要文本, 保留的最近消息)。

    永不抛异常：压缩是**优化**，不是主流程。任何失败都降级成
    `trim_window(messages, keep_recent)`——也就是"没有压缩时本来会怎样"，
    于是"压缩坏了"与"没接压缩"对调用方是同一个结果，不会让请求挂掉。
    """
    return await compact_incremental(messages, covered=0, llm=llm, keep_recent=keep_recent)


async def compact_incremental(
    messages: list[Message],
    covered: int,
    llm,
    previous_summary: str = "",
    keep_recent: int = DEFAULT_KEEP_RECENT,
) -> tuple[str, list[Message]]:
    """只压"游标之后、保留区之前"的新增消息，返回 (新摘要, 保留的最近消息)。

    旧摘要作为已有上下文一并交给压缩器合并，但**不会重新喂已覆盖的原始消息**。
    失败 / 空摘要 / fake 模式一律返回 ("", kept)：调用方据此保留旧摘要且不推进游标，
    不会用空摘要覆盖已有摘要，也不会写入存储（fake 模式不写）。
    """
    kept = trim_window(messages, keep_recent)
    keep_start = len(messages) - len(kept)
    start = max(0, covered)
    fresh = messages[start:keep_start] if start < keep_start else []
    if not fresh:
        return "", kept

    if getattr(llm, "is_fake", False):
        log.info("跳过上下文压缩：LLM 处于 fake 模式，不伪造摘要")
        return "", kept

    try:
        summary = await _summarize(llm, fresh, previous_summary)
    except Exception as exc:  # noqa: BLE001 - 压缩失败绝不能影响这一轮回答
        log.warning("上下文压缩失败，降级为 trim_window: %s", type(exc).__name__)
        return "", kept

    if not summary:
        log.warning("上下文压缩返回空摘要，降级为 trim_window")
        return "", kept

    log.info(
        "上下文压缩完成：%d 条历史（新增 %d 条，已覆盖 %d 条）→ 保留 %d 条 + %d 字摘要",
        len(messages), len(fresh), len(messages) - len(kept) - len(fresh), len(kept), len(summary),
    )
    return summary, kept


async def _summarize(llm, fresh: list[Message], previous_summary: str = "") -> str:
    """一次不带工具的模型调用：压缩是纯文本任务，给 tools 只会让它多绕一圈。"""
    body = _render(fresh)
    if previous_summary:
        # 增量合并：让压缩器把旧摘要与新滑出的对话合成一份新摘要，避免丢掉更早的事实
        body = f"【已有摘要】\n{previous_summary}\n\n【新增对话】\n{body}"
    prompt = [
        {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
        {"role": "user", "content": body},
    ]
    result = await llm.complete(prompt)
    content = getattr(result, "content", "")
    return content.strip() if isinstance(content, str) else ""


def _render(dropped: list[Message]) -> str:
    """把历史渲染成"谁说了什么"的纯文本。

    不用 JSON：摘要任务只要内容，JSON 的括号引号会白占 token，也让模型更容易
    把摘要写成结构复述而不是归纳。
    """
    lines: list[str] = []
    for message in dropped:
        role = message.get("role", "user")
        content = message.get("content") or ""
        lines.append(f"{ROLE_LABELS.get(role, role)}: {content}")
    return "\n".join(lines)

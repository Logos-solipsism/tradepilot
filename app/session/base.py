"""会话存储抽象：三个异步方法，memory / redis 两个后端都要满足。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

Message = dict[str, str]


def session_key(user_id: int, session_id: str) -> str:
    return f"tradepilot:session:{user_id}:{session_id}"


def compaction_key(user_id: int, session_id: str) -> str:
    # 沿用会话 key 的前缀：clear(user_id) 的 SCAN 前缀能一并清掉，不会留下孤儿摘要
    return f"{session_key(user_id, session_id)}:compaction"


@dataclass(frozen=True)
class CompactionState:
    """摘要 + 覆盖游标：covered 表示当前存储历史开头有多少条已被摘要覆盖。"""

    summary: str
    covered: int = 0


def trim_window(messages: list[Message], window: int) -> list[Message]:
    """只保留最近 window 条。

    理由是主动控制 token 成本：历史无限增长会让每一轮都变贵、变慢，
    并且早期内容对当前问题几乎没有边际价值。
    """
    if window <= 0:
        return []
    if len(messages) <= window:
        return [dict(item) for item in messages]
    return [dict(item) for item in messages[-window:]]


@runtime_checkable
class SessionStore(Protocol):
    """会话存储：load / append / clear 全部是异步的。"""

    backend: str

    async def load(self, user_id: int, session_id: str) -> list[Message]:
        ...

    async def append(self, user_id: int, session_id: str, messages: list[Message]) -> None:
        ...

    async def clear(self, user_id: int) -> None:
        ...


@runtime_checkable
class CompactionStore(Protocol):
    """会话存储的可选扩展：持久化摘要与覆盖游标。

    单独成 Protocol 而不是扩 SessionStore：不实现这两个方法的旧后端仍满足
    SessionStore，可继续按原有行为工作。
    """

    async def load_compaction(self, user_id: int, session_id: str) -> CompactionState | None:
        ...

    async def save_compaction(
        self, user_id: int, session_id: str, state: CompactionState
    ) -> None:
        ...

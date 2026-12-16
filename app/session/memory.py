"""进程内会话存储（默认后端，仅供开发/单实例）。"""

from __future__ import annotations

import asyncio
import time

from app.session.base import (
    CompactionState,
    Message,
    compaction_key,
    session_key,
    trim_window,
)


class MemorySessionStore:
    """dict + asyncio.Lock。

    进程重启即失忆，多 worker 之间互相看不见——生产请切 SESSION_BACKEND=redis。
    """

    backend = "memory"

    def __init__(self, window: int = 20, ttl_days: int = 7) -> None:
        self._window = window
        self._ttl_seconds = ttl_days * 86400
        self._store: dict[str, list[Message]] = {}
        self._summaries: dict[str, CompactionState] = {}
        self._expires_at: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def load(self, user_id: int, session_id: str) -> list[Message]:
        key = session_key(user_id, session_id)
        async with self._lock:
            self._drop_if_expired(key)
            stored = self._store.get(key)
            if not stored:
                return []
            return [dict(item) for item in stored]

    async def append(self, user_id: int, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        key = session_key(user_id, session_id)
        ckey = compaction_key(user_id, session_id)
        async with self._lock:
            self._drop_if_expired(key)
            self._drop_if_expired(ckey)
            merged = list(self._store.get(key, [])) + [dict(item) for item in messages]
            trimmed = trim_window(merged, self._window)
            evicted = len(merged) - len(trimmed)
            self._store[key] = trimmed
            deadline = time.time() + self._ttl_seconds
            self._expires_at[key] = deadline
            state = self._summaries.get(ckey)
            if state is not None:
                # 历史从窗口滑出 head 时游标跟着前移，摘要寿命与会话一致
                self._summaries[ckey] = CompactionState(
                    summary=state.summary, covered=max(0, state.covered - evicted)
                )
                self._expires_at[ckey] = deadline

    async def load_compaction(self, user_id: int, session_id: str) -> CompactionState | None:
        key = compaction_key(user_id, session_id)
        async with self._lock:
            self._drop_if_expired(key)
            return self._summaries.get(key)

    async def save_compaction(
        self, user_id: int, session_id: str, state: CompactionState
    ) -> None:
        key = compaction_key(user_id, session_id)
        async with self._lock:
            self._drop_if_expired(key)
            self._summaries[key] = CompactionState(summary=state.summary, covered=state.covered)
            self._expires_at[key] = time.time() + self._ttl_seconds

    async def clear(self, user_id: int) -> None:
        prefix = f"tradepilot:session:{user_id}:"
        async with self._lock:
            keys = {
                key
                for mapping in (self._store, self._summaries, self._expires_at)
                for key in mapping
                if key.startswith(prefix)
            }
            for key in keys:
                self._store.pop(key, None)
                self._summaries.pop(key, None)
                self._expires_at.pop(key, None)

    def _drop_if_expired(self, key: str) -> None:
        deadline = self._expires_at.get(key)
        if deadline is not None and deadline <= time.time():
            self._store.pop(key, None)
            self._summaries.pop(key, None)
            self._expires_at.pop(key, None)
            # 会话历史过期时摘要随之过期，不留孤儿摘要
            if not key.endswith(":compaction"):
                self._summaries.pop(f"{key}:compaction", None)
                self._expires_at.pop(f"{key}:compaction", None)

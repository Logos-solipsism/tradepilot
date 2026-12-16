"""Redis 会话存储：整段 JSON 序列化一个 list，带 TTL。

一个坏 key（被人手改过 / 旧格式）只降级成"空历史 + WARNING"，不能让整个服务挂掉。
摘要与覆盖游标另存一个 key（...:compaction），会话 key 里的 JSON list 格式保持不变。
"""

from __future__ import annotations

import json
import logging

from app.session.base import (
    CompactionState,
    Message,
    compaction_key,
    session_key,
    trim_window,
)

log = logging.getLogger(__name__)


class RedisSessionStore:
    backend = "redis"

    def __init__(self, client, window: int = 20, ttl_days: int = 7) -> None:
        self._client = client
        self._window = window
        self._ttl_seconds = ttl_days * 86400

    async def ping(self) -> bool:
        return bool(await self._client.ping())

    async def load(self, user_id: int, session_id: str) -> list[Message]:
        key = session_key(user_id, session_id)
        raw = await self._client.get(key)
        if not raw:
            return []
        try:
            decoded = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            log.warning("会话反序列化失败，按空历史降级: key=%s error=%s", key, exc)
            return []
        if not isinstance(decoded, list) or not all(isinstance(i, dict) for i in decoded):
            log.warning("会话内容结构不符，按空历史降级: key=%s type=%s", key, type(decoded).__name__)
            return []
        return [dict(item) for item in decoded]

    async def append(self, user_id: int, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        key = session_key(user_id, session_id)
        history = await self.load(user_id, session_id)
        merged = history + [dict(item) for item in messages]
        trimmed = trim_window(merged, self._window)
        evicted = len(merged) - len(trimmed)
        payload = json.dumps(trimmed, ensure_ascii=False)
        await self._client.set(key, payload, ex=self._ttl_seconds)
        state = await self.load_compaction(user_id, session_id)
        if state is not None:
            # 会话历史滑出 head 时游标同步前移；顺带刷新摘要 TTL，寿命与会话一致
            await self.save_compaction(
                user_id,
                session_id,
                CompactionState(summary=state.summary, covered=max(0, state.covered - evicted)),
            )

    async def load_compaction(self, user_id: int, session_id: str) -> CompactionState | None:
        key = compaction_key(user_id, session_id)
        raw = await self._client.get(key)
        if not raw:
            return None
        try:
            decoded = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            log.warning("摘要反序列化失败，按无摘要降级: key=%s error=%s", key, exc)
            return None
        if not isinstance(decoded, dict):
            log.warning("摘要内容结构不符，按无摘要降级: key=%s type=%s", key, type(decoded).__name__)
            return None
        summary = decoded.get("summary")
        covered = decoded.get("covered")
        if (
            not isinstance(summary, str)
            or not summary
            or not isinstance(covered, int)
            or isinstance(covered, bool)
            or covered < 0
        ):
            log.warning("摘要字段不合法，按无摘要降级: key=%s", key)
            return None
        return CompactionState(summary=summary, covered=covered)

    async def save_compaction(
        self, user_id: int, session_id: str, state: CompactionState
    ) -> None:
        key = compaction_key(user_id, session_id)
        payload = json.dumps(
            {"summary": state.summary, "covered": state.covered}, ensure_ascii=False
        )
        await self._client.set(key, payload, ex=self._ttl_seconds)

    async def clear(self, user_id: int) -> None:
        # 契约里 clear 只按用户清；session_id 未知，用 SCAN 前缀删除
        # 前缀同时覆盖 ...:compaction 摘要 key
        prefix = f"tradepilot:session:{user_id}:"
        keys = [key async for key in self._client.scan_iter(match=f"{prefix}*")]
        if keys:
            await self._client.delete(*keys)

import json
from typing import List, Dict
import redis.asyncio as aioredis

from .config import settings


class SessionManager:
    """Redis 会话管理"""

    def __init__(self):
        self._redis = aioredis.from_url(
            f"redis://{settings.redis_host}:{settings.redis_port}",
            decode_responses=True,
        )

    def _key(self, session_id: str) -> str:
        return f"session:{session_id}:messages"

    async def get_history(self, session_id: str) -> List[Dict[str, str]]:
        raw = await self._redis.get(self._key(session_id))
        if raw:
            return json.loads(raw)
        return []

    async def add_message(self, session_id: str, role: str, content: str):
        history = await self.get_history(session_id)
        history.append({"role": role, "content": content})
        # 只保留最近 20 条消息（10轮对话）
        history = history[-20:]
        await self._redis.setex(
            self._key(session_id),
            settings.session_ttl_hours * 3600,
            json.dumps(history, ensure_ascii=False),
        )

    async def clear_history(self, session_id: str):
        await self._redis.delete(self._key(session_id))

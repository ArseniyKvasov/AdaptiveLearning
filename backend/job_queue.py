from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

try:  # pragma: no cover - optional in dev mode
    import redis.asyncio as redis_asyncio
except Exception:  # pragma: no cover
    redis_asyncio = None

from backend.settings import settings


QUEUE_KEY = "adaptive-learning:jobs"


class JobQueue:
    def __init__(self) -> None:
        self._redis = None
        self._local_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def start(self) -> None:
        if settings.redis_url and redis_asyncio is not None:
            self._redis = redis_asyncio.from_url(settings.redis_url, decode_responses=True)

    async def stop(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()

    async def enqueue(self, job: dict[str, Any]) -> None:
        payload = json.dumps(job, ensure_ascii=False)
        if self._redis is not None:
            await self._redis.lpush(QUEUE_KEY, payload)
            return
        await self._local_queue.put(job)

    async def dequeue(self, timeout: float = 1.0) -> Optional[dict[str, Any]]:
        if self._redis is not None:
            result = await self._redis.brpop(QUEUE_KEY, timeout=timeout)
            if not result:
                return None
            _, payload = result
            try:
                data = json.loads(payload)
            except Exception:
                return None
            return data if isinstance(data, dict) else None
        try:
            return await asyncio.wait_for(self._local_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None


job_queue = JobQueue()


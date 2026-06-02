from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Optional

try:  # pragma: no cover - optional dependency in dev mode
    import redis.asyncio as redis_asyncio
except Exception:  # pragma: no cover
    redis_asyncio = None

from fastapi import WebSocket

from backend.settings import settings


CHANNEL_NAME = "adaptive-learning:events"


@dataclass(eq=False)
class ClientSubscription:
    websocket: WebSocket
    user_id: str = ""
    generation_id: str = ""
    after_revision: int = 0

    def matches(self, event: dict[str, Any]) -> bool:
        event_user_id = str(event.get("user_id") or "")
        event_generation_id = str(event.get("generation_id") or "")
        if self.generation_id and event_generation_id != self.generation_id:
            return False
        if self.user_id and event_user_id != self.user_id:
            return False
        return True


class EventHub:
    def __init__(self) -> None:
        self._subscriptions: set[ClientSubscription] = set()
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._redis = None
        self._listener_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        if settings.redis_url and redis_asyncio is not None:
            self._redis = redis_asyncio.from_url(settings.redis_url, decode_responses=True)
            self._listener_task = asyncio.create_task(self._listen_redis())
        else:
            self._listener_task = asyncio.create_task(self._listen_local())

    async def stop(self) -> None:
        if self._listener_task:
            self._listener_task.cancel()
            with contextlib.suppress(Exception):
                await self._listener_task
        if self._redis is not None:
            await self._redis.aclose()

    async def publish(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, ensure_ascii=False)
        if self._redis is not None:
            await self._redis.publish(CHANNEL_NAME, payload)
        else:
            await self._queue.put(event)

    async def register(self, subscription: ClientSubscription) -> None:
        self._subscriptions.add(subscription)

    async def unregister(self, websocket: WebSocket) -> None:
        self._subscriptions = {sub for sub in self._subscriptions if sub.websocket is not websocket}

    async def dispatch(self, event: dict[str, Any]) -> None:
        dead: list[ClientSubscription] = []
        for sub in list(self._subscriptions):
            if not sub.matches(event):
                continue
            try:
                await sub.websocket.send_text(json.dumps(event, ensure_ascii=False))
            except Exception:
                dead.append(sub)
        for sub in dead:
            self._subscriptions.discard(sub)

    async def _listen_local(self) -> None:
        while True:
            event = await self._queue.get()
            await self.dispatch(event)

    async def _listen_redis(self) -> None:
        if self._redis is None:
            return
        pubsub = self._redis.pubsub()
        await pubsub.subscribe(CHANNEL_NAME)
        try:
            async for message in pubsub.listen():
                if not message or message.get("type") != "message":
                    continue
                raw = message.get("data")
                if not isinstance(raw, str):
                    continue
                try:
                    event = json.loads(raw)
                except Exception:
                    continue
                if isinstance(event, dict):
                    await self.dispatch(event)
        finally:
            await pubsub.aclose()


import contextlib  # noqa: E402  pylint: disable=wrong-import-position


event_hub = EventHub()

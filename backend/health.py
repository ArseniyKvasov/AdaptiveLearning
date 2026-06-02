from __future__ import annotations

import asyncio
from typing import Any

import httpx

from backend.settings import settings
from backend.storage import ENGINE


async def _ping_sqlite_or_db() -> bool:
    def _probe() -> bool:
        with ENGINE.begin() as conn:
            conn.exec_driver_sql("SELECT 1")
        return True

    return await asyncio.to_thread(_probe)


async def _ping_redis() -> bool:
    if not settings.redis_url:
        return True
    try:
        import redis.asyncio as redis_asyncio
    except Exception:
        return False
    client = redis_asyncio.from_url(settings.redis_url, decode_responses=True)
    try:
        return bool(await client.ping())
    finally:
        await client.aclose()


async def backend_health() -> dict[str, Any]:
    db_ok = await _ping_sqlite_or_db()
    redis_ok = await _ping_redis()
    return {
        "ok": db_ok and redis_ok,
        "database": "ok" if db_ok else "down",
        "redis": "ok" if redis_ok else "down",
    }


async def ml_health() -> dict[str, Any]:
    if not settings.ml_url:
        return {
            "ok": False,
            "ml": "missing",
            "redis_ok": False,
            "google_ok": False,
            "transcription_ok": False,
            "transcription_mode": "",
        }
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.ml_url}/health")
            if response.status_code != 200:
                return {
                    "ok": False,
                    "ml": f"http_{response.status_code}",
                    "redis_ok": False,
                    "google_ok": False,
                    "transcription_ok": False,
                    "transcription_mode": "",
                }
            payload = response.json()
            redis_ok = bool(payload.get("redis_ok", payload.get("ok", True)))
            google_ok = bool(payload.get("google_ok", True))
            transcription_ok = bool(payload.get("transcription_ok", True))
            transcription_mode = str(payload.get("transcription_mode") or "").strip()
            ok = redis_ok and google_ok and transcription_ok
            return {
                "ok": ok,
                "ml": "ok" if ok else "degraded",
                "redis_ok": redis_ok,
                "google_ok": google_ok,
                "transcription_ok": transcription_ok,
                "transcription_mode": transcription_mode,
            }
    except Exception:
        return {
            "ok": False,
            "ml": "down",
            "redis_ok": False,
            "google_ok": False,
            "transcription_ok": False,
            "transcription_mode": "",
        }

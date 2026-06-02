from __future__ import annotations

from typing import Any


def generation_event(snapshot: dict[str, Any], event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "type": event_type,
        "generation_id": snapshot["id"],
        "user_id": snapshot["user_id"],
        "revision": int(snapshot.get("revision", 0) or 0),
        "payload": payload or {},
        "snapshot": snapshot,
    }


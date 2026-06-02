from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from sqlalchemy import Column, Float, Integer, MetaData, String, Table, Text, create_engine, delete, insert, select, update
from sqlalchemy.engine import Engine

from backend.settings import BASE_DIR, settings


metadata = MetaData()

users = Table(
    "users",
    metadata,
    Column("id", String, primary_key=True),
    Column("created_at", String, nullable=False),
)

generations = Table(
    "generations",
    metadata,
    Column("id", String, primary_key=True),
    Column("user_id", String, nullable=False, index=True),
    Column("file_name", String, nullable=False),
    Column("source_file_path", String, nullable=False, server_default=""),
    Column("source_hash", String, nullable=False, server_default=""),
    Column("status", String, nullable=False, index=True),
    Column("current_stage", String, nullable=False, server_default="upload"),
    Column("progress_percent", Float, nullable=False, server_default="0"),
    Column("revision", Integer, nullable=False, server_default="0"),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    Column("duration_seconds", Integer, nullable=False, server_default="0"),
    Column("timeout_deadline_at", String, nullable=False, server_default=""),
    Column("transcript_json", Text, nullable=False, server_default="[]"),
    Column("chunk_analyses_json", Text, nullable=False, server_default="[]"),
    Column("summary_json", Text, nullable=False, server_default="[]"),
    Column("quiz_json", Text, nullable=False, server_default="[]"),
    Column("analytics_json", Text, nullable=False, server_default="{}"),
    Column("practice_json", Text, nullable=False, server_default="{}"),
    Column("retryable_stages_json", Text, nullable=False, server_default="[]"),
    Column("ui_state_json", Text, nullable=False, server_default="{}"),
    Column("error_message", Text, nullable=False, server_default=""),
    Column("source_deleted_at", String, nullable=False, server_default=""),
)

generation_events = Table(
    "generation_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("generation_id", String, nullable=False, index=True),
    Column("revision", Integer, nullable=False, index=True),
    Column("event_type", String, nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("created_at", String, nullable=False),
)

student_attempts = Table(
    "student_attempts",
    metadata,
    Column("id", String, primary_key=True),
    Column("generation_id", String, nullable=False, index=True),
    Column("user_id", String, nullable=False, index=True),
    Column("created_at", String, nullable=False),
    Column("answers_json", Text, nullable=False),
    Column("results_json", Text, nullable=False),
    Column("mastery_json", Text, nullable=False),
    Column("recommendation", Text, nullable=False),
    Column("subtopic_to_revise", Text, nullable=False),
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def loads(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        parsed = json.loads(value)
    except Exception:
        return default
    return parsed if parsed is not None else default


def get_engine() -> Engine:
    return create_engine(settings.database_url, future=True, pool_pre_ping=True)


ENGINE = get_engine()


def init_storage() -> None:
    metadata.create_all(ENGINE)


def _row_to_generation(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "file_name": row["file_name"],
        "source_file_path": row["source_file_path"],
        "source_hash": row["source_hash"],
        "status": row["status"],
        "current_stage": row["current_stage"],
        "progress_percent": float(row["progress_percent"] or 0),
        "revision": int(row["revision"] or 0),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "duration_seconds": int(row["duration_seconds"] or 0),
        "timeout_deadline_at": row["timeout_deadline_at"],
        "transcript": loads(row["transcript_json"], []),
        "chunk_analyses": loads(row["chunk_analyses_json"], []),
        "summary": loads(row["summary_json"], []),
        "quiz": loads(row["quiz_json"], []),
        "analytics": loads(row["analytics_json"], {}),
        "practice": loads(row["practice_json"], {}),
        "retryable_stages": loads(row["retryable_stages_json"], []),
        "ui_state": loads(row["ui_state_json"], {}),
        "error_message": row["error_message"] or "",
        "source_deleted_at": row["source_deleted_at"] or "",
    }


def fetch_generation(generation_id: str) -> dict[str, Any] | None:
    with ENGINE.begin() as conn:
        row = conn.execute(select(generations).where(generations.c.id == generation_id)).mappings().first()
    return _row_to_generation(dict(row)) if row else None


def fetch_generation_row(generation_id: str) -> dict[str, Any] | None:
    with ENGINE.begin() as conn:
        row = conn.execute(select(generations).where(generations.c.id == generation_id)).mappings().first()
    return dict(row) if row else None


def list_generations(user_id: str, limit: int = 20) -> list[dict[str, Any]]:
    with ENGINE.begin() as conn:
        rows = conn.execute(
            select(generations).where(generations.c.user_id == user_id).order_by(generations.c.created_at.desc()).limit(limit)
        ).mappings().all()
    return [_row_to_generation(dict(row)) for row in rows]


def create_generation(
    *,
    generation_id: str,
    user_id: str,
    file_name: str,
    source_file_path: str,
    source_hash: str,
) -> dict[str, Any]:
    payload = {
        "id": generation_id,
        "user_id": user_id,
        "file_name": file_name,
        "source_file_path": source_file_path,
        "source_hash": source_hash,
        "status": "queued",
        "current_stage": "transcription",
        "progress_percent": 0,
        "revision": 0,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "duration_seconds": 0,
        "timeout_deadline_at": "",
        "transcript_json": dumps([]),
        "chunk_analyses_json": dumps([]),
        "summary_json": dumps([]),
        "quiz_json": dumps([]),
        "analytics_json": dumps({}),
        "practice_json": dumps({}),
        "retryable_stages_json": dumps([]),
        "ui_state_json": dumps({}),
        "error_message": "",
        "source_deleted_at": "",
    }
    with ENGINE.begin() as conn:
        conn.execute(insert(generations).values(**payload))
        conn.execute(
            insert(generation_events).values(
                generation_id=generation_id,
                revision=0,
                event_type="generation.created",
                payload_json=dumps({"id": generation_id, "status": "queued"}),
                created_at=now_iso(),
            )
        )
    return _row_to_generation(payload)


def _merge_patch(current: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(current)
    for key, value in patch.items():
        merged[key] = value
    return merged


def update_generation(
    generation_id: str,
    patch: dict[str, Any],
    *,
    event_type: str = "generation.updated",
    event_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with ENGINE.begin() as conn:
        row = conn.execute(select(generations).where(generations.c.id == generation_id)).mappings().first()
        if not row:
            raise KeyError(generation_id)
        current = _row_to_generation(dict(row))
        merged = _merge_patch(current, patch)
        revision = int(current["revision"]) + 1
        updates: dict[str, Any] = {
            "status": merged["status"],
            "current_stage": merged["current_stage"],
            "progress_percent": float(merged["progress_percent"] or 0),
            "revision": revision,
            "updated_at": now_iso(),
            "duration_seconds": int(merged["duration_seconds"] or 0),
            "timeout_deadline_at": merged["timeout_deadline_at"] or "",
            "transcript_json": dumps(merged["transcript"]),
            "chunk_analyses_json": dumps(merged["chunk_analyses"]),
            "summary_json": dumps(merged["summary"]),
            "quiz_json": dumps(merged["quiz"]),
            "analytics_json": dumps(merged["analytics"]),
            "practice_json": dumps(merged["practice"]),
            "retryable_stages_json": dumps(merged["retryable_stages"]),
            "ui_state_json": dumps(merged["ui_state"]),
            "error_message": merged["error_message"] or "",
            "source_file_path": merged["source_file_path"] or "",
            "source_hash": merged["source_hash"] or "",
            "file_name": merged["file_name"] or "",
            "source_deleted_at": merged["source_deleted_at"] or "",
        }
        conn.execute(update(generations).where(generations.c.id == generation_id).values(**updates))
        conn.execute(
            insert(generation_events).values(
                generation_id=generation_id,
                revision=revision,
                event_type=event_type,
                payload_json=dumps(event_payload or patch),
                created_at=now_iso(),
            )
        )
    return fetch_generation(generation_id) or merged


def append_generation_event(generation_id: str, revision: int, event_type: str, payload: dict[str, Any]) -> None:
    with ENGINE.begin() as conn:
        conn.execute(
            insert(generation_events).values(
                generation_id=generation_id,
                revision=revision,
                event_type=event_type,
                payload_json=dumps(payload),
                created_at=now_iso(),
            )
        )


def load_generation_events(generation_id: str, after_revision: int = 0) -> list[dict[str, Any]]:
    with ENGINE.begin() as conn:
        rows = conn.execute(
            select(generation_events)
            .where(generation_events.c.generation_id == generation_id, generation_events.c.revision > after_revision)
            .order_by(generation_events.c.revision.asc())
        ).mappings().all()
    return [dict(row) for row in rows]


def save_student_attempt(
    *,
    attempt_id: str,
    generation_id: str,
    user_id: str,
    answers: list[dict[str, Any]],
    results: list[dict[str, Any]],
    mastery: list[dict[str, Any]],
    recommendation: str,
    subtopic_to_revise: str,
) -> None:
    with ENGINE.begin() as conn:
        conn.execute(
            insert(student_attempts).values(
                id=attempt_id,
                generation_id=generation_id,
                user_id=user_id,
                created_at=now_iso(),
                answers_json=dumps(answers),
                results_json=dumps(results),
                mastery_json=dumps(mastery),
                recommendation=recommendation,
                subtopic_to_revise=subtopic_to_revise,
            )
        )


def load_student_attempts(generation_id: str) -> list[dict[str, Any]]:
    with ENGINE.begin() as conn:
        rows = conn.execute(
            select(student_attempts).where(student_attempts.c.generation_id == generation_id).order_by(student_attempts.c.created_at.asc())
        ).mappings().all()
    result = []
    for row in rows:
        result.append(
            {
                "id": row["id"],
                "generation_id": row["generation_id"],
                "user_id": row["user_id"],
                "created_at": row["created_at"],
                "answers": loads(row["answers_json"], []),
                "results": loads(row["results_json"], []),
                "mastery": loads(row["mastery_json"], []),
                "recommendation": row["recommendation"],
                "subtopic_to_revise": row["subtopic_to_revise"],
            }
        )
    return result


def delete_generation(generation_id: str) -> None:
    with ENGINE.begin() as conn:
        conn.execute(delete(generation_events).where(generation_events.c.generation_id == generation_id))
        conn.execute(delete(student_attempts).where(student_attempts.c.generation_id == generation_id))
        conn.execute(delete(generations).where(generations.c.id == generation_id))


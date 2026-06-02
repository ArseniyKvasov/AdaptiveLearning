from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator


SchemaVersion = Literal["v1"]
TaskStatus = Literal["queued", "running", "succeeded", "failed"]


class MLErrorPayload(BaseModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, Any] | None = None


class MLTaskEnvelope(BaseModel):
    schema_version: SchemaVersion
    task_type: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    status: TaskStatus
    result: dict[str, Any] | None = None
    error: MLErrorPayload | None = None

    @model_validator(mode="after")
    def _validate_terminal_payload(self) -> "MLTaskEnvelope":
        if self.status == "failed" and self.error is None:
            raise ValueError("failed task must include error")
        if self.status in {"queued", "running"} and self.result is not None:
            raise ValueError("non-terminal task must not include result")
        if self.status == "succeeded" and self.result is None:
            raise ValueError("succeeded task must include result")
        return self


class HealthResponse(BaseModel):
    redis_ok: bool
    google_ok: bool
    transcription_ok: bool
    transcription_mode: str = Field(min_length=1)


class MLProtocolError(RuntimeError):
    """Raised when ML response violates the agreed v1 schema."""


def parse_envelope(payload: Any, *, expected_task_type: str | None = None) -> MLTaskEnvelope:
    try:
        envelope = MLTaskEnvelope.model_validate(payload)
    except ValidationError as exc:  # pragma: no cover - propagated as protocol error
        raise MLProtocolError(f"ML envelope validation failed: {exc}") from exc

    if expected_task_type and envelope.task_type != expected_task_type:
        raise MLProtocolError(
            f"ML task_type mismatch: expected {expected_task_type!r}, got {envelope.task_type!r}"
        )
    return envelope


def response_message(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
    return fallback


def ensure_result_keys(result: dict[str, Any], required: list[str]) -> None:
    missing = [key for key in required if key not in result]
    if missing:
        raise MLProtocolError(f"ML result missing required keys: {', '.join(missing)}")

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


EventType = Literal[
    "generation.snapshot",
    "generation.created",
    "generation.updated",
    "generation.stage",
    "generation.failed",
    "generation.deleted",
]


class GenerationEvent(BaseModel):
    type: EventType
    generation_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    revision: int = Field(ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)


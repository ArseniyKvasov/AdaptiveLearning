from __future__ import annotations

import pytest

from contracts.ml import MLProtocolError, parse_envelope


def test_parse_envelope_accepts_v1_success() -> None:
    payload = {
        "schema_version": "v1",
        "task_type": "quiz",
        "job_id": "job_1",
        "status": "succeeded",
        "result": {"quiz": []},
        "error": None,
    }
    envelope = parse_envelope(payload, expected_task_type="quiz")
    assert envelope.job_id == "job_1"
    assert envelope.result == {"quiz": []}


def test_parse_envelope_rejects_unknown_task_type() -> None:
    payload = {
        "schema_version": "v1",
        "task_type": "lesson-summary",
        "job_id": "job_1",
        "status": "queued",
        "result": None,
        "error": None,
    }
    with pytest.raises(MLProtocolError):
        parse_envelope(payload, expected_task_type="quiz")


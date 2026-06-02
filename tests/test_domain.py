from __future__ import annotations

from backend.domain import build_mastery_from_results, downstream_closure, timeout_deadline_iso


def test_downstream_closure_for_summary_includes_quiz_and_practice() -> None:
    assert downstream_closure("summary") == ["summary", "quiz", "practice"]


def test_timeout_deadline_is_future_iso() -> None:
    deadline = timeout_deadline_iso(1000)
    assert "T" in deadline


def test_build_mastery_groups_answers_by_subtopic() -> None:
    mastery = build_mastery_from_results(
        [
            {"subtopic": "A", "score": 1},
            {"subtopic": "A", "score": 0},
            {"subtopic": "B", "score": 1},
        ],
        ["A", "B"],
    )
    assert mastery[0]["subtopic"] == "A"
    assert mastery[0]["total"] == 2
    assert mastery[1]["percent"] == 100


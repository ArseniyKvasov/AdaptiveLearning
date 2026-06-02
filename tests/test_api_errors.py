from __future__ import annotations

from fastapi.testclient import TestClient

import backend.main as main


class _FailingML:
    async def grade_open_answers(self, answers):  # noqa: ANN001
        raise RuntimeError("boom")

    async def make_quiz(self, summary):  # noqa: ANN001
        raise RuntimeError("boom")

    async def aclose(self) -> None:
        return None


def test_student_check_masks_ml_failure(monkeypatch) -> None:
    snapshot = {
        "id": "gen_1",
        "status": "completed",
        "quiz": [
            {
                "question_id": "q1",
                "question_type": "open_ended",
                "question_text": "Question",
                "correct_answer": "Answer",
                "subtopic": "Topic",
            }
        ],
        "analytics": {},
    }

    monkeypatch.setattr(main, "fetch_generation", lambda generation_id: snapshot)
    monkeypatch.setattr(main, "_ensure_guest_user", lambda request: "user_1")
    monkeypatch.setattr(main, "MLClient", _FailingML)
    monkeypatch.setattr(main, "save_student_attempt", lambda **kwargs: None)
    monkeypatch.setattr(main, "load_student_attempts", lambda generation_id: [])
    monkeypatch.setattr(main, "local_analytics", lambda generation_id, quiz, attempts: {"studentLink": f"/learn/{generation_id}", "studentsCompleted": 0, "mastery": [], "recommendations": []})

    async def _fake_commit_patch(generation_id, patch, event_type="generation.updated"):  # noqa: ANN001
        return {**snapshot, **patch}

    monkeypatch.setattr(main, "_commit_patch", _fake_commit_patch)

    client = TestClient(main.app)
    response = client.post("/api/student/gen_1/check", json={"answers": [{"question_id": "q1", "student_answer": "oops"}]})

    assert response.status_code == 500
    assert response.json()["detail"] == "Не удалось проверить открытые ответы."


def test_practice_quiz_masks_ml_failure(monkeypatch) -> None:
    snapshot = {
        "id": "gen_2",
        "status": "completed",
        "practice": {"summary": [{"subtopic": "Topic", "content": "Content"}]},
    }

    monkeypatch.setattr(main, "_public_snapshot", lambda generation_id: snapshot)
    monkeypatch.setattr(main, "_ensure_guest_user", lambda request: "user_1")
    monkeypatch.setattr(main, "MLClient", _FailingML)

    client = TestClient(main.app)
    response = client.post("/api/student/gen_2/practice/quiz")

    assert response.status_code == 500
    assert response.json()["detail"] == "Не удалось сформировать практический тест."

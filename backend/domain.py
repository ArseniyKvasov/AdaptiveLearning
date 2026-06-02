from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


PIPELINE_STAGE_ORDER = ["transcription", "summary", "quiz", "analytics"]
STAGE_DEPENDENCIES = {
    "transcription": ["summary", "quiz", "analytics", "practice"],
    "summary": ["quiz", "practice"],
    "quiz": ["practice"],
    "analytics": [],
    "practice": [],
}

STAGE_USER_MESSAGES = {
    "transcription": "Не удалось расшифровать запись.",
    "summary": "Не удалось сформировать конспект.",
    "quiz": "Не удалось сформировать тест.",
    "analytics": "Не удалось сформировать анализ речи преподавателя.",
    "practice": "Не удалось сформировать практику.",
}


def downstream_closure(stage: str) -> list[str]:
    stage = (stage or "").strip().lower()
    if stage == "all":
        return ["summary", "quiz", "analytics", "practice"]
    if stage == "transcription":
        return ["summary", "quiz", "analytics", "practice"]
    direct = STAGE_DEPENDENCIES.get(stage, [])
    return [stage, *direct]


def timeout_deadline_iso(duration_seconds: int) -> str:
    budget_seconds = max(int(duration_seconds * 0.2), 10 * 60)
    return (datetime.now(timezone.utc) + timedelta(seconds=budget_seconds)).isoformat()


def is_timeout_expired(timeout_deadline_at: str) -> bool:
    if not timeout_deadline_at:
        return False
    try:
        deadline = datetime.fromisoformat(timeout_deadline_at)
    except Exception:
        return False
    return datetime.now(timezone.utc) >= deadline


def generic_stage_error(stage: str) -> str:
    return STAGE_USER_MESSAGES.get(stage, "Не удалось завершить этап.")


def stage_retryable_after_timeout(stage: str) -> bool:
    return stage in {"summary", "quiz", "analytics", "practice"}


def count_nonempty_items(value: Any) -> int:
    if isinstance(value, list):
        return len([item for item in value if item is not None])
    if isinstance(value, dict):
        return len(value)
    return 0


def build_mastery_from_results(results: list[dict[str, Any]], quiz_subtopics: list[str]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, int]] = {}
    for item in results:
        subtopic = str(item.get("subtopic") or "").strip() or "Без темы"
        bucket = buckets.setdefault(subtopic, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if int(item.get("score", 0) or 0) > 0:
            bucket["correct"] += 1

    ordered_topics = []
    seen = set()
    for subtopic in quiz_subtopics:
        if subtopic not in seen:
            ordered_topics.append(subtopic)
            seen.add(subtopic)
    for subtopic in buckets:
        if subtopic not in seen:
            ordered_topics.append(subtopic)
            seen.add(subtopic)

    mastery: list[dict[str, Any]] = []
    for subtopic in ordered_topics:
        bucket = buckets.get(subtopic, {"correct": 0, "total": 0})
        total = int(bucket.get("total") or 0)
        correct = int(bucket.get("correct") or 0)
        percent = 0 if total == 0 else round((correct / total) * 100)
        mastery.append({"subtopic": subtopic, "percent": percent, "correct": correct, "total": total})
    return mastery


def build_recommendations_from_mastery(mastery: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recommendations: list[dict[str, Any]] = []
    for item in mastery:
        percent = int(item.get("percent", 0) or 0)
        if percent >= 80:
            continue
        if percent >= 60:
            priority = "medium"
            action = "Повторить ключевые определения и решить 1-2 дополнительных вопроса."
        else:
            priority = "high"
            action = "Вернуться к теме и пройти её заново по конспекту."
        recommendations.append(
            {
                "subtopic": str(item.get("subtopic") or "").strip(),
                "percent": percent,
                "priority": priority,
                "action": action,
            }
        )
    return recommendations


def summarize_recommendations(recommendations: list[dict[str, Any]]) -> str:
    if not recommendations:
        return "Результат хороший. Дополнительное повторение пока не требуется."
    top = recommendations[0]
    return f"Фокус для повторения: {top.get('subtopic', 'без темы')}."


def choose_subtopic_to_revise(recommendations: list[dict[str, Any]]) -> str:
    if not recommendations:
        return ""
    return str(recommendations[0].get("subtopic") or "").strip()


def quiz_subtopics(quiz: list[dict[str, Any]]) -> list[str]:
    subtopics: list[str] = []
    seen: set[str] = set()
    for idx, question in enumerate(quiz, start=1):
        subtopic = str(question.get("subtopic") or f"Раздел {idx}").strip()
        if subtopic not in seen:
            subtopics.append(subtopic)
            seen.add(subtopic)
    return subtopics


def local_analytics(generation_id: str, quiz: list[dict[str, Any]], attempts: list[dict[str, Any]]) -> dict[str, Any]:
    mastery: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    if attempts:
        latest = attempts[-1]
        mastery = latest.get("mastery", [])
        if not isinstance(mastery, list):
            mastery = []
        recommendations = build_recommendations_from_mastery(mastery)
    return {
        "studentLink": f"/learn/{generation_id}",
        "studentsCompleted": len(attempts),
        "mastery": mastery,
        "recommendations": recommendations,
    }


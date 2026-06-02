from __future__ import annotations

import asyncio
import hashlib
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from contracts.ml import HealthResponse, MLErrorPayload, MLTaskEnvelope


app = FastAPI(title="Adaptive Learning ML Reference", version="1.0.0")

_tasks: dict[str, MLTaskEnvelope] = {}
_task_ready_at: dict[str, float] = {}
_task_finals: dict[str, MLTaskEnvelope] = {}
_tasks_lock = asyncio.Lock()


def _queued(task_type: str, job_id: str) -> MLTaskEnvelope:
    return MLTaskEnvelope(
        schema_version="v1",
        task_type=task_type,
        job_id=job_id,
        status="queued",
        result=None,
        error=None,
    )


def _succeeded(task_type: str, job_id: str, result: dict[str, Any]) -> MLTaskEnvelope:
    return MLTaskEnvelope(
        schema_version="v1",
        task_type=task_type,
        job_id=job_id,
        status="succeeded",
        result=result,
        error=None,
    )


def _failed(task_type: str, job_id: str, code: str, message: str, details: dict[str, Any] | None = None) -> MLTaskEnvelope:
    return MLTaskEnvelope(
        schema_version="v1",
        task_type=task_type,
        job_id=job_id,
        status="failed",
        result=None,
        error=MLErrorPayload(code=code, message=message, details=details),
    )


async def _store_task(envelope: MLTaskEnvelope) -> None:
    async with _tasks_lock:
        _tasks[envelope.job_id] = envelope


def _job_id() -> str:
    return f"job_{uuid.uuid4().hex[:12]}"


def _fingerprint(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _transcript_for_chunk(chunk_id: int, start_ms: int, end_ms: int, audio_bytes: bytes) -> list[dict[str, Any]]:
    span = max(1000, end_ms - start_ms)
    seed = _fingerprint(chunk_id, start_ms, end_ms, len(audio_bytes))
    first = start_ms
    second = min(end_ms, start_ms + max(1000, span // 2))
    third = min(end_ms, start_ms + max(2000, span - 500))
    base = [
        "В этом фрагменте обсуждается ключевая тема занятия.",
        "Здесь выделяются основные определения и примеры.",
        "В конце звучит краткое подведение итогов.",
    ]
    offset = seed % len(base)
    texts = base[offset:] + base[:offset]
    return [
        {"start_ms": first, "text": f"Чанк {chunk_id}: {texts[0]}"},
        {"start_ms": second, "text": f"Чанк {chunk_id}: {texts[1]}"},
        {"start_ms": third, "text": f"Чанк {chunk_id}: {texts[2]}"},
    ]


def _chunk_analysis(chunk_id: int, transcript: list[dict[str, Any]], start_time: str, end_time: str) -> dict[str, Any]:
    transcript_text = " ".join(str(item.get("text") or "") for item in transcript)
    seed = _fingerprint(chunk_id, transcript_text, start_time, end_time)
    emphasis = [
        "тема раскрыта последовательно",
        "важно добавить больше примеров",
        "полезно ускорить темп объяснения",
    ]
    return {
        "chunk_id": chunk_id,
        "key_points": [
            f"{start_time}–{end_time}: {emphasis[seed % len(emphasis)]}",
            "Подчёркнуты базовые понятия и связи между ними.",
            "Есть места, где стоит дать короткую проверку понимания.",
        ],
        "speaking_rate": "balanced",
        "summary": f"Фрагмент {chunk_id} содержит завершённый смысловой блок.",
    }


def _lesson_summary(key_points: list[str], topic_hint: str = "") -> list[dict[str, Any]]:
    items = [str(point).strip() for point in key_points if str(point).strip()]
    if not items:
        items = ["Ключевые мысли занятия", "Практическое применение", "Повторение и выводы"]
    summary = []
    for idx, point in enumerate(items[:5], start=1):
        summary.append(
            {
                "subtopic": topic_hint.strip() or f"Тема {idx}",
                "content": f"{idx}. {point}",
            }
        )
    return summary


def _quiz(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    topics = [str(item.get("subtopic") or f"Тема {idx}").strip() for idx, item in enumerate(summary, start=1)]
    if not topics:
        topics = ["Тема 1", "Тема 2", "Тема 3"]
    quiz: list[dict[str, Any]] = []
    for idx in range(5):
        topic = topics[idx % len(topics)]
        correct_answer = idx % 4
        quiz.append(
            {
                "question_id": idx + 1,
                "question_type": "multiple_choice",
                "question_text": f"Как лучше всего описать ключевую идею по теме «{topic}»?",
                "options": [
                    "Сформулировать общее определение",
                    "Перепутать детали с выводами",
                    "Игнорировать примеры",
                    "Описать тему без структуры",
                ],
                "correct_answer": correct_answer,
                "explanation": "Правильный ответ помогает связать определение с примерами и выводом.",
                "subtopic": topic,
            }
        )
    for idx in range(2):
        topic = topics[(idx + 1) % len(topics)]
        quiz.append(
            {
                "question_id": 100 + idx + 1,
                "question_type": "open_ended",
                "question_text": f"Кратко объясните тему «{topic}» своими словами.",
                "correct_answer": f"Нужно объяснить тему {topic} через определение, пример и вывод.",
                "explanation": "Открытый ответ проверяет понимание и умение пересказать материал.",
                "subtopic": topic,
            }
        )
    return quiz


def _teacher_analysis(chunk_analyses: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(chunk_analyses)
    total_points = sum(len(item.get("key_points") or []) for item in chunk_analyses)
    if count:
        lesson_format = "Лекция"
        audience_engagement = f"Проанализировано {count} смысловых блоков и {total_points} ключевых тезисов."
        lesson_structure = "Материал подан последовательно: вводная часть, объяснение, закрепление."
        material_explanation = "Объяснение материала поддерживается примерами и короткими выводами после каждого блока."
        teacher_recommendation = "Полезно добавлять короткие паузы для проверки понимания и вопросов от аудитории."
        flags = "Серьёзных флагов не обнаружено."
    else:
        lesson_format = "Формат занятия не определён"
        audience_engagement = "Недостаточно данных для оценки вовлечения аудитории."
        lesson_structure = "Недостаточно данных для оценки структуры занятия."
        material_explanation = "Недостаточно данных для оценки объяснения материала."
        teacher_recommendation = "Рекомендуется повторно запустить анализ с более полным исходным материалом."
        flags = "Недостаточно данных для оценки флагов."
    return {
        "lesson_format": lesson_format,
        "audience_engagement": audience_engagement,
        "lesson_structure": lesson_structure,
        "material_explanation": material_explanation,
        "teacher_recommendation": teacher_recommendation,
        "flags": flags,
    }


def _practice_summary(payload: dict[str, Any]) -> list[dict[str, Any]]:
    weak_subtopics = [str(item).strip() for item in payload.get("weak_subtopics", []) if str(item).strip()]
    if not weak_subtopics:
        weak_subtopics = ["Ключевая тема"]
    return [
        {
            "subtopic": topic,
            "content": f"Повторите подтему «{topic}», затем закрепите её 1-2 короткими примерами.",
        }
        for topic in weak_subtopics[:4]
    ]


def _grade_open_answers(answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for item in answers:
        qid = str(item.get("question_id") or "").strip()
        if not qid:
            continue
        correct_answer = str(item.get("correct_answer") or "").strip().lower()
        student_answer = str(item.get("student_answer") or "").strip().lower()
        score = 0
        if correct_answer and student_answer:
            correct_words = [word for word in correct_answer.split() if len(word) > 3]
            if not correct_words:
                correct_words = correct_answer.split()
            matches = sum(1 for word in correct_words if word in student_answer)
            score = 1 if matches >= max(1, len(correct_words) // 3) else 0
        scored.append({"question_id": qid, "score": score})
    return scored


async def _submit(task_type: str, result_builder: Callable[[], dict[str, Any]]) -> MLTaskEnvelope:
    job_id = _job_id()
    queued = _queued(task_type, job_id)
    await _store_task(queued)
    try:
        result = result_builder()
    except Exception as exc:
        failed = _failed(task_type, job_id, "reference_error", "Reference ML failed to build result.", {"reason": str(exc)})
        await _store_task(failed)
        async with _tasks_lock:
            _task_ready_at.pop(job_id, None)
            _task_finals.pop(job_id, None)
        return failed
    final = _succeeded(task_type, job_id, result)
    async with _tasks_lock:
        _task_ready_at[job_id] = time.monotonic() + 0.15
        _task_finals[job_id] = final
    return queued


async def _ping_redis() -> bool:
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        return True
    try:
        import redis.asyncio as redis_asyncio
    except Exception:
        return False
    client = redis_asyncio.from_url(redis_url, decode_responses=True)
    try:
        return bool(await client.ping())
    finally:
        await client.aclose()


def _google_configured() -> bool:
    return bool(
        os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        or os.getenv("GOOGLE_CREDENTIALS_JSON", "").strip()
    )


def _google_ok() -> bool:
    return True


@app.get("/health", response_model=HealthResponse)
async def health() -> dict[str, Any]:
    redis_ok = await _ping_redis()
    google_ok = _google_ok()
    transcription_ok = True
    transcription_mode = "google" if _google_configured() else "reference"
    return {
        "redis_ok": redis_ok,
        "google_ok": google_ok,
        "transcription_ok": transcription_ok,
        "transcription_mode": transcription_mode,
    }


@app.get("/tasks/{job_id}")
async def get_task(job_id: str) -> MLTaskEnvelope:
    async with _tasks_lock:
        task = _tasks.get(job_id)
        ready_at = _task_ready_at.get(job_id)
        final = _task_finals.get(job_id)
        if task and task.status == "queued" and ready_at is not None and final is not None and time.monotonic() >= ready_at:
            _tasks[job_id] = final
            _task_ready_at.pop(job_id, None)
            _task_finals.pop(job_id, None)
            task = final
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task


@app.post("/transcribe-chunk")
async def transcribe_chunk(
    audio_file: UploadFile = File(...),
    chunk_id: int = Form(...),
    start_ms: int = Form(...),
    end_ms: int = Form(...),
) -> MLTaskEnvelope:
    audio_bytes = await audio_file.read()

    def build() -> dict[str, Any]:
        transcript = _transcript_for_chunk(chunk_id, start_ms, end_ms, audio_bytes)
        return {"transcript": transcript}

    return await _submit("transcribe-chunk", build)


@app.post("/chunk-analyze")
async def chunk_analyze(payload: dict[str, Any]) -> MLTaskEnvelope:
    chunk_id = int(payload.get("chunk_id", 0) or 0)
    start_time = str(payload.get("start_time") or "00:00:00")
    end_time = str(payload.get("end_time") or "00:00:00")
    transcript = list(payload.get("transcript") or [])

    def build() -> dict[str, Any]:
        return _chunk_analysis(chunk_id, transcript, start_time, end_time)

    return await _submit("chunk-analyze", build)


@app.post("/lesson-summary")
async def lesson_summary(payload: dict[str, Any]) -> MLTaskEnvelope:
    key_points = [str(item).strip() for item in payload.get("key_points", []) if str(item).strip()]
    topic_hint = str(payload.get("topic_hint") or "")

    def build() -> dict[str, Any]:
        return {"summary": _lesson_summary(key_points, topic_hint)}

    return await _submit("lesson-summary", build)


@app.post("/quiz")
async def quiz(payload: dict[str, Any]) -> MLTaskEnvelope:
    summary = list(payload.get("summary") or [])
    try:
        mcq_count = max(0, int(payload.get("mcq_count", 5) or 0))
    except (TypeError, ValueError):
        mcq_count = 5
    try:
        open_count = max(0, int(payload.get("open_count", 2) or 0))
    except (TypeError, ValueError):
        open_count = 2

    def build() -> dict[str, Any]:
        generated = _quiz(summary)
        multiple_choice = [item for item in generated if item.get("question_type") == "multiple_choice"][:mcq_count]
        open_ended = [item for item in generated if item.get("question_type") == "open_ended"][:open_count]
        return {"quiz": multiple_choice + open_ended}

    return await _submit("quiz", build)


@app.post("/teacher-analysis-aggregate")
async def teacher_analysis_aggregate(payload: dict[str, Any]) -> MLTaskEnvelope:
    chunk_analyses = list(payload.get("chunk_analyses") or [])

    def build() -> dict[str, Any]:
        return {"speech_analysis": _teacher_analysis(chunk_analyses)}

    return await _submit("teacher-analysis-aggregate", build)


@app.post("/practice-summary")
async def practice_summary(payload: dict[str, Any]) -> MLTaskEnvelope:
    def build() -> dict[str, Any]:
        return {"summary": _practice_summary(payload)}

    return await _submit("practice-summary", build)


@app.post("/grade-open-answers")
async def grade_open_answers(payload: dict[str, Any]) -> MLTaskEnvelope:
    answers = list(payload.get("answers") or [])

    def build() -> dict[str, Any]:
        return {"scores": _grade_open_answers(answers)}

    return await _submit("grade-open-answers", build)

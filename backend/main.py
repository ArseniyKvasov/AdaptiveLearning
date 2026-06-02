from __future__ import annotations

import asyncio
import hashlib
import logging
import json
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from backend.domain import (
    build_mastery_from_results,
    build_recommendations_from_mastery,
    choose_subtopic_to_revise,
    generic_stage_error,
    local_analytics,
    quiz_subtopics,
    summarize_recommendations,
)
from backend.health import backend_health
from backend.events import generation_event
from backend.job_queue import job_queue
from backend.ml_client import MLClient
from backend.realtime import ClientSubscription, event_hub
from backend.settings import BASE_DIR, settings
from backend.storage import (
    create_generation,
    delete_generation,
    dumps,
    fetch_generation,
    init_storage,
    list_generations,
    load_generation_events,
    load_student_attempts,
    now_iso,
    save_student_attempt,
    update_generation,
)
from worker.pipeline import run_generation_job


WEB_DIR = BASE_DIR / "web"
WEB_FAVICON_DIR = WEB_DIR / "favicon"
UPLOAD_ROOT = settings.upload_dir
logger = logging.getLogger(__name__)

app = FastAPI(title="Adaptive Learning")
app.add_middleware(SessionMiddleware, secret_key=settings.session_secret, same_site="lax", https_only=False)
app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")
app.mount("/teacher", StaticFiles(directory=str(WEB_DIR)), name="teacher")
app.mount("/favicon", StaticFiles(directory=str(WEB_FAVICON_DIR)), name="favicon")

_local_worker_task: asyncio.Task[None] | None = None


def _sanitize_filename(name: str) -> str:
    raw = Path(str(name or "media")).name
    stem = re.sub(r"[^0-9A-Za-zА-Яа-яЁё._-]+", "_", raw).strip("._-")
    return stem[:120] or "media"


def _ensure_guest_user(request: Request) -> str:
    user_id = request.session.get("user_id")
    if user_id:
        return user_id
    user_id = f"guest_{uuid.uuid4().hex[:12]}"
    request.session["user_id"] = user_id
    return user_id


def _public_snapshot(generation_id: str) -> dict[str, Any]:
    snapshot = fetch_generation(generation_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Not found")
    attempts = load_student_attempts(generation_id)
    analytics = dict(snapshot.get("analytics") or {})
    local = local_analytics(generation_id, snapshot.get("quiz") or [], attempts)
    analytics.update(local)
    if analytics.get("speech_analysis_error") and not analytics.get("speech_analysis"):
        analytics["speech_analysis"] = {}
    snapshot["analytics"] = analytics
    snapshot["student_attempts"] = attempts
    return snapshot


async def _commit_patch(generation_id: str, patch: dict[str, Any], event_type: str = "generation.updated") -> dict[str, Any]:
    snapshot = update_generation(generation_id, patch, event_type=event_type, event_payload=patch)
    await event_hub.publish(generation_event(snapshot, event_type, patch))
    return snapshot


async def _start_job(generation_id: str, stage: str = "all") -> None:
    await job_queue.enqueue({"generation_id": generation_id, "stage": stage})


async def _local_worker_loop() -> None:
    while True:
        job = await job_queue.dequeue(timeout=1.0)
        if not job:
            await asyncio.sleep(0.2)
            continue
        generation_id = str(job.get("generation_id") or "").strip()
        stage = str(job.get("stage") or "all").strip().lower() or "all"
        if not generation_id:
            continue
        await run_generation_job(generation_id, requested_stage=stage)


@app.on_event("startup")
async def on_startup() -> None:
    init_storage()
    await job_queue.start()
    await event_hub.start()
    global _local_worker_task
    if not settings.redis_url:
        _local_worker_task = asyncio.create_task(_local_worker_loop())


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global _local_worker_task
    if _local_worker_task:
        _local_worker_task.cancel()
        try:
            await _local_worker_task
        except BaseException:
            pass
    await event_hub.stop()
    await job_queue.stop()


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/learn/{generation_id}")
async def student_page(generation_id: str) -> RedirectResponse:
    return RedirectResponse(url=f"/material/{generation_id}/", status_code=307)


@app.get("/material")
async def material_root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/material/{generation_id}")
async def material_page(generation_id: str) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/material/{generation_id}/")
async def material_page_slash(generation_id: str) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/student")
async def student_root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/student/{generation_id}")
async def student_page_legacy(generation_id: str) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/student/{generation_id}/")
async def student_page_legacy_slash(generation_id: str) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/me")
async def api_me(request: Request) -> dict[str, Any]:
    return {"user_id": _ensure_guest_user(request)}


@app.get("/health")
async def health() -> dict[str, Any]:
    return await backend_health()


@app.get("/api/generations")
async def api_generations(request: Request) -> dict[str, Any]:
    user_id = _ensure_guest_user(request)
    items = list_generations(user_id)
    return {"items": items}


@app.post("/api/generations/upload")
async def api_generations_upload(request: Request, file: UploadFile = File(...)) -> JSONResponse:
    user_id = _ensure_guest_user(request)
    file_name = _sanitize_filename(file.filename or "media")
    generation_id = f"gen_{uuid.uuid4().hex[:14]}"
    target_dir = UPLOAD_ROOT / generation_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / file_name

    sha = hashlib.sha256()
    written = 0
    try:
        with target_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > 200 * 1024 * 1024:
                    target_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=400, detail="File too large")
                sha.update(chunk)
                out.write(chunk)

        create_generation(
            generation_id=generation_id,
            user_id=user_id,
            file_name=file_name,
            source_file_path=str(target_path),
            source_hash=sha.hexdigest(),
        )
        snapshot = fetch_generation(generation_id)
        if snapshot:
            await event_hub.publish(generation_event(snapshot, "generation.created", {"queued": True}))
        await _start_job(generation_id, "all")
        return JSONResponse(status_code=201, content={"id": generation_id, "file_name": file_name})
    finally:
        await file.close()


@app.get("/api/generations/{generation_id}")
async def api_generation_get(generation_id: str) -> dict[str, Any]:
    return _public_snapshot(generation_id)


@app.get("/api/generations/{generation_id}/speech-analysis.xlsx")
async def api_generation_speech_analysis_xlsx(generation_id: str) -> Response:
    snapshot = _public_snapshot(generation_id)
    analytics = dict(snapshot.get("analytics") or {})
    speech_analysis = analytics.get("speech_analysis") or {}
    mastery = analytics.get("mastery") or []
    recommendations = analytics.get("recommendations") or []

    from io import BytesIO

    from openpyxl import Workbook
    from openpyxl.styles import Font

    workbook = Workbook()
    ws = workbook.active
    ws.title = "speech_analysis"
    ws.append(["section", "value"])
    ws["A1"].font = Font(bold=True)
    ws["B1"].font = Font(bold=True)

    def write_rows(prefix: str, data: Any) -> None:
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    cell_value = dumps(value, ensure_ascii=False)
                else:
                    cell_value = value
                ws.append([f"{prefix}.{key}" if prefix else str(key), cell_value])
        elif isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                if isinstance(item, (dict, list)):
                    cell_value = dumps(item, ensure_ascii=False)
                else:
                    cell_value = item
                ws.append([f"{prefix}[{idx}]", cell_value])
        else:
            ws.append([prefix or "value", data])

    write_rows("speech_analysis", speech_analysis)

    mastery_ws = workbook.create_sheet("mastery")
    mastery_ws.append(["subtopic", "percent"])
    mastery_ws["A1"].font = Font(bold=True)
    mastery_ws["B1"].font = Font(bold=True)
    for item in mastery:
        if isinstance(item, dict):
            mastery_ws.append([item.get("subtopic", ""), item.get("percent", 0)])

    reco_ws = workbook.create_sheet("recommendations")
    reco_ws.append(["subtopic", "priority", "action"])
    reco_ws["A1"].font = Font(bold=True)
    reco_ws["B1"].font = Font(bold=True)
    reco_ws["C1"].font = Font(bold=True)
    for item in recommendations:
        if isinstance(item, dict):
            reco_ws.append([item.get("subtopic", ""), item.get("priority", ""), item.get("action", "")])

    buffer = BytesIO()
    workbook.save(buffer)
    buffer.seek(0)
    filename = f"speech_analysis_{generation_id[:16]}.xlsx"
    return Response(
        content=buffer.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/generations/{generation_id}/events")
async def api_generation_events(generation_id: str, after: int = 0) -> dict[str, Any]:
    generation = fetch_generation(generation_id)
    if not generation:
        raise HTTPException(status_code=404, detail="Not found")
    events = load_generation_events(generation_id, after_revision=after)
    return {"items": events}


@app.post("/api/generations/{generation_id}/retry")
async def api_generation_retry(generation_id: str, request: Request) -> dict[str, Any]:
    _ensure_guest_user(request)
    generation = fetch_generation(generation_id)
    if not generation:
        raise HTTPException(status_code=404, detail="Not found")
    if generation["status"] == "processing":
        raise HTTPException(status_code=409, detail="Генерация уже выполняется.")
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    stage = str((payload or {}).get("stage") or "all").strip().lower() or "all"
    if stage not in {"all", "transcription", "summary", "quiz", "analytics"}:
        stage = "all"
    patch = {
        "status": "queued",
        "current_stage": "transcription" if stage in {"all", "transcription"} else stage,
        "error_message": "",
    }
    if stage in {"all", "transcription"}:
        patch.update({
            "transcript": [],
            "chunk_analyses": [],
            "summary": [],
            "quiz": [],
            "analytics": {},
            "practice": {},
            "retryable_stages": ["summary", "quiz", "analytics", "practice"],
        })
    elif stage == "summary":
        patch.update({"summary": [], "quiz": [], "practice": {}, "retryable_stages": ["summary", "quiz", "practice"]})
    elif stage == "quiz":
        patch.update({"quiz": [], "practice": {}, "retryable_stages": ["quiz", "practice"]})
    elif stage == "analytics":
        patch.update({"analytics": {}, "retryable_stages": ["analytics"]})
    await _commit_patch(generation_id, patch, event_type="generation.updated")
    await _start_job(generation_id, stage)
    return {"ok": True, "queued": True, "stage": stage}


@app.delete("/api/generations/{generation_id}")
async def api_generation_delete(request: Request, generation_id: str) -> dict[str, Any]:
    _ensure_guest_user(request)
    snapshot = fetch_generation(generation_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Not found")
    delete_generation(generation_id)
    if snapshot:
        await event_hub.publish(
            {
                "type": "generation.deleted",
                "generation_id": generation_id,
                "user_id": snapshot.get("user_id", request.session.get("user_id", "")),
                "revision": int(snapshot.get("revision", 0) or 0),
                "payload": {},
                "snapshot": {"id": generation_id},
            }
        )
    return {"ok": True}


@app.patch("/api/generations/{generation_id}")
async def api_generation_patch(generation_id: str, request: Request) -> dict[str, Any]:
    _ensure_guest_user(request)
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    patch: dict[str, Any] = {}
    if isinstance(payload.get("summary"), list):
        patch["summary"] = payload["summary"]
    if isinstance(payload.get("quiz"), list):
        patch["quiz"] = payload["quiz"]
    if isinstance(payload.get("analytics"), dict):
        patch["analytics"] = payload["analytics"]
    if not patch:
        raise HTTPException(status_code=400, detail="Empty patch")
    if not fetch_generation(generation_id):
        raise HTTPException(status_code=404, detail="Not found")
    snapshot = await _commit_patch(generation_id, patch, event_type="generation.updated")
    return {"ok": True, "generation": snapshot}


@app.get("/api/student/{generation_id}")
async def api_student_snapshot(generation_id: str) -> dict[str, Any]:
    snapshot = _public_snapshot(generation_id)
    return snapshot


@app.post("/api/student/{generation_id}/check")
async def api_student_check(request: Request, generation_id: str) -> dict[str, Any]:
    user_id = _ensure_guest_user(request)
    generation = fetch_generation(generation_id)
    if not generation:
        raise HTTPException(status_code=404, detail="Материал недоступен.")
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    answers = payload.get("answers", []) if isinstance(payload, dict) else []
    if not isinstance(answers, list):
        raise HTTPException(status_code=400, detail="Некорректный формат ответов.")

    quiz = generation.get("quiz") or []
    answers_by_id: dict[str, dict[str, Any]] = {}
    for item in answers:
        if isinstance(item, dict):
            qid = str(item.get("question_id") or "").strip()
            if qid:
                answers_by_id[qid] = item

    results: list[dict[str, Any]] = []
    open_payload: list[dict[str, Any]] = []
    open_subtopics: dict[str, str] = {}
    for idx, question in enumerate(quiz, start=1):
        if not isinstance(question, dict):
            continue
        qid = str(question.get("question_id") or idx)
        qtype = str(question.get("question_type") or "multiple_choice")
        subtopic = str(question.get("subtopic") or f"Раздел {idx}").strip()
        answer = answers_by_id.get(qid, {})
        if qtype == "open_ended":
            open_subtopics[qid] = subtopic
            open_payload.append(
                {
                    "question_id": qid,
                    "question_text": question.get("question_text", ""),
                    "correct_answer": question.get("correct_answer", ""),
                    "student_answer": str(answer.get("student_answer") or answer.get("answer") or ""),
                }
            )
            continue
        try:
            selected = int(answer.get("answer"))
        except Exception:
            selected = -1
        score = 1 if selected == int(question.get("correct_answer", -999)) else 0
        results.append({"question_id": qid, "subtopic": subtopic, "score": score})

    if open_payload:
        ml = MLClient()
        try:
            open_scores = await ml.grade_open_answers(open_payload)
        except Exception as exc:
            logger.exception("Failed to grade open answers for generation %s", generation_id)
            raise HTTPException(status_code=500, detail="Не удалось проверить открытые ответы.") from exc
        finally:
            await ml.aclose()
        for row in open_scores:
            qid = str(row.get("question_id") or "")
            results.append(
                {
                    "question_id": qid,
                    "subtopic": open_subtopics.get(qid, ""),
                    "score": int(row.get("score", 0) or 0),
                }
            )

    mastery = build_mastery_from_results(results, quiz_subtopics(quiz))
    recommendations = build_recommendations_from_mastery(mastery)
    recommendation = summarize_recommendations(recommendations)
    subtopic_to_revise = choose_subtopic_to_revise(recommendations)
    attempt_id = f"att_{uuid.uuid4().hex[:14]}"
    save_student_attempt(
        attempt_id=attempt_id,
        generation_id=generation_id,
        user_id=user_id,
        answers=answers,
        results=results,
        mastery=mastery,
        recommendation=recommendation,
        subtopic_to_revise=subtopic_to_revise,
    )
    snapshot = _public_snapshot(generation_id)
    analytics = dict(snapshot.get("analytics") or {})
    analytics.update(local_analytics(generation_id, quiz, load_student_attempts(generation_id)))
    analytics["studentsCompleted"] = len(load_student_attempts(generation_id))
    snapshot = await _commit_patch(generation_id, {"analytics": analytics}, event_type="generation.updated")
    return {
        "results": results,
        "mastery": mastery,
        "recommendation": recommendation,
        "subtopic_to_revise": subtopic_to_revise,
        "recommendations": recommendations,
        "analytics": snapshot.get("analytics", {}),
    }


@app.post("/api/student/{generation_id}/practice")
async def api_student_practice(request: Request, generation_id: str) -> dict[str, Any]:
    _ensure_guest_user(request)
    generation = _public_snapshot(generation_id)
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    weak_subtopics = payload.get("weak_subtopics", []) if isinstance(payload, dict) else []
    if not isinstance(weak_subtopics, list):
        weak_subtopics = []
    if not weak_subtopics:
        recommendations = generation.get("analytics", {}).get("recommendations", [])
        weak_subtopics = [str(item.get("subtopic") or "").strip() for item in recommendations if isinstance(item, dict)][:2]
    if not weak_subtopics:
        raise HTTPException(status_code=400, detail="Нет слабых подтем для практики.")

    ml = MLClient()
    try:
        summary = await ml.make_practice_summary(
            {
                "weak_subtopics": weak_subtopics,
                "summary": generation.get("summary", []),
                "quiz": generation.get("quiz", []),
                "transcript": generation.get("transcript", []),
            }
        )
    except Exception as exc:
        logger.exception("Failed to build practice summary for generation %s", generation_id)
        raise HTTPException(status_code=500, detail="Не удалось сформировать практический конспект.") from exc
    finally:
        await ml.aclose()
    practice = {
        "status": "summary_ready",
        "stage": "summary",
        "weak_subtopics": weak_subtopics,
        "summary": summary,
        "quiz": [],
        "practice_round": int((generation.get("practice") or {}).get("practice_round") or 0) + 1,
        "round_submitted": False,
        "practice_completed": False,
        "updated_at": now_iso(),
        "error_message": "",
        "stale_reason": "",
    }
    snapshot = await _commit_patch(generation_id, {"practice": practice}, event_type="generation.updated")
    return {"practice": snapshot.get("practice", practice)}


@app.post("/api/student/{generation_id}/practice/quiz")
async def api_student_practice_quiz(request: Request, generation_id: str) -> dict[str, Any]:
    _ensure_guest_user(request)
    generation = _public_snapshot(generation_id)
    practice = generation.get("practice") or {}
    summary = practice.get("summary") or []
    if not summary:
        raise HTTPException(status_code=400, detail="Сначала нужно сгенерировать практический конспект.")
    ml = MLClient()
    try:
        quiz = await ml.make_quiz(summary)
    except Exception as exc:
        logger.exception("Failed to build practice quiz for generation %s", generation_id)
        raise HTTPException(status_code=500, detail="Не удалось сформировать практический тест.") from exc
    finally:
        await ml.aclose()
    practice = dict(practice)
    practice.update({"status": "completed", "stage": "quiz", "quiz": quiz, "updated_at": now_iso(), "error_message": ""})
    snapshot = await _commit_patch(generation_id, {"practice": practice}, event_type="generation.updated")
    return {"practice": snapshot.get("practice", practice)}


@app.post("/api/student/{generation_id}/practice/complete")
async def api_student_practice_complete(request: Request, generation_id: str) -> dict[str, Any]:
    _ensure_guest_user(request)
    generation = _public_snapshot(generation_id)
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    answers = payload.get("answers", []) if isinstance(payload, dict) else []
    if not isinstance(answers, list):
        raise HTTPException(status_code=400, detail="Некорректный формат ответов.")
    practice = dict(generation.get("practice") or {})
    quiz = practice.get("quiz") or []
    if not quiz:
        raise HTTPException(status_code=400, detail="Сначала нужно сгенерировать практический тест.")
    results = []
    for idx, question in enumerate(quiz, start=1):
        if not isinstance(question, dict):
            continue
        answer = answers[idx - 1] if idx - 1 < len(answers) and isinstance(answers[idx - 1], dict) else {}
        if str(question.get("question_type") or "") == "open_ended":
            results.append({"question_id": str(question.get("question_id") or idx), "subtopic": str(question.get("subtopic") or ""), "score": 0})
        else:
            try:
                selected = int(answer.get("answer"))
            except Exception:
                selected = -1
            score = 1 if selected == int(question.get("correct_answer", -999)) else 0
            results.append({"question_id": str(question.get("question_id") or idx), "subtopic": str(question.get("subtopic") or ""), "score": score})

    mastery = build_mastery_from_results(results, quiz_subtopics(quiz))
    recommendations = build_recommendations_from_mastery(mastery)
    practice.update(
        {
            "status": "completed",
            "stage": "quiz",
            "round_submitted": True,
            "practice_completed": not recommendations,
            "pending_weak_subtopics": [item["subtopic"] for item in recommendations],
            "weak_subtopics": practice.get("weak_subtopics", []),
            "updated_at": now_iso(),
            "error_message": "",
            "mastery": mastery,
        }
    )
    snapshot = await _commit_patch(generation_id, {"practice": practice}, event_type="generation.updated")
    return {"practice": snapshot.get("practice", practice), "results": results, "mastery": mastery, "recommendations": recommendations}


@app.websocket("/ws/generations")
async def ws_generations(websocket: WebSocket) -> None:
    user_id = websocket.query_params.get("user_id", "").strip()
    generation_id = websocket.query_params.get("generation_id", "").strip()
    after_revision = int(websocket.query_params.get("after", "0") or 0)
    if not user_id and not generation_id:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    subscription = ClientSubscription(websocket=websocket, user_id=user_id, generation_id=generation_id, after_revision=after_revision)
    await event_hub.register(subscription)
    try:
        if generation_id:
            snapshot = _public_snapshot(generation_id)
            await websocket.send_text(json.dumps({"type": "generation.snapshot", "snapshot": snapshot}, ensure_ascii=False))
            for event in load_generation_events(generation_id, after_revision=after_revision):
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": event["event_type"],
                            "generation_id": event["generation_id"],
                            "user_id": snapshot["user_id"],
                            "revision": event["revision"],
                            "payload": json.loads(event["payload_json"]),
                        },
                        ensure_ascii=False,
                    )
                )
        else:
            items = list_generations(user_id)
            await websocket.send_text(json.dumps({"type": "dashboard.snapshot", "items": items}, ensure_ascii=False))
        while True:
            try:
                _ = await websocket.receive_text()
            except WebSocketDisconnect:
                break
            await websocket.send_text(json.dumps({"type": "pong"}, ensure_ascii=False))
    finally:
        await event_hub.unregister(websocket)

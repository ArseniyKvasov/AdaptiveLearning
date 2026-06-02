from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.domain import (
    build_mastery_from_results,
    build_recommendations_from_mastery,
    choose_subtopic_to_revise,
    downstream_closure,
    generic_stage_error,
    is_timeout_expired,
    local_analytics,
    quiz_subtopics,
    summarize_recommendations,
    timeout_deadline_iso,
)
from backend.events import generation_event
from backend.ml_client import MLClient, MLProtocolError, MLServiceError
from backend.realtime import event_hub
from backend.settings import settings
from backend.storage import (
    dumps,
    fetch_generation,
    load_generation_events,
    load_student_attempts,
    now_iso,
    update_generation,
)


logger = logging.getLogger(__name__)


def _safe_timecode(seconds: float) -> str:
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _probe_duration_seconds(path: Path) -> int:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return max(0, int(float(proc.stdout.strip() or "0")))
    except Exception:
        return 0


def _convert_to_wav(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not target.exists():
        raise RuntimeError(proc.stderr.strip() or "ffmpeg conversion failed")


def _split_wav_into_chunks(source: Path, duration_seconds: int, chunk_seconds: int = 8 * 60) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    if duration_seconds <= 0:
        duration_seconds = chunk_seconds
    start = 0
    chunk_id = 0
    while start < duration_seconds:
        end = min(start + chunk_seconds, duration_seconds)
        chunks.append(
            {
                "chunk_id": chunk_id,
                "start_seconds": start,
                "end_seconds": end,
                "start_ms": start * 1000,
                "end_ms": end * 1000,
                "start_time": _safe_timecode(start),
                "end_time": _safe_timecode(end),
            }
        )
        chunk_id += 1
        start = end
    return chunks


def _source_file_path(snapshot: dict[str, Any]) -> Path | None:
    path = str(snapshot.get("source_file_path") or "").strip()
    if not path:
        return None
    return Path(path)


def _clear_downstream(snapshot: dict[str, Any], stage: str) -> dict[str, Any]:
    stage = stage.lower()
    if stage in {"all", "transcription"}:
        return {
            "status": "queued",
            "current_stage": "transcription",
            "progress_percent": 0,
            "transcript": [],
            "chunk_analyses": [],
            "summary": [],
            "quiz": [],
            "analytics": {},
            "practice": {},
            "retryable_stages": ["summary", "quiz", "analytics", "practice"],
            "error_message": "",
        }
    if stage == "summary":
        return {
            "status": "queued",
            "current_stage": "summary",
            "summary": [],
            "quiz": [],
            "practice": {},
            "retryable_stages": ["summary", "quiz", "practice"],
            "error_message": "",
        }
    if stage == "quiz":
        return {
            "status": "queued",
            "current_stage": "quiz",
            "quiz": [],
            "practice": {},
            "retryable_stages": ["quiz", "practice"],
            "error_message": "",
        }
    if stage == "analytics":
        return {
            "status": "queued",
            "current_stage": "analytics",
            "analytics": {},
            "retryable_stages": ["analytics"],
            "error_message": "",
        }
    return {"status": "queued", "error_message": ""}


async def _commit_and_publish(generation_id: str, patch: dict[str, Any], event_type: str = "generation.updated") -> dict[str, Any]:
    snapshot = update_generation(generation_id, patch, event_type=event_type, event_payload=patch)
    await event_hub.publish(generation_event(snapshot, event_type, patch))
    return snapshot


def _to_chunk_analyze_payload(chunk: dict[str, Any], transcript: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "chunk_id": chunk["chunk_id"],
        "start_time": chunk["start_time"],
        "end_time": chunk["end_time"],
        "start_ms": chunk["start_ms"],
        "end_ms": chunk["end_ms"],
        "transcript": transcript,
    }


def _normalize_practice_state(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return raw


@dataclass
class GenerationPipeline:
    ml: MLClient

    async def run(self, generation_id: str, requested_stage: str = "all") -> None:
        snapshot = fetch_generation(generation_id)
        if not snapshot:
            return

        requested_stage = (requested_stage or "all").lower()
        if requested_stage not in {"all", "transcription", "summary", "quiz", "analytics"}:
            requested_stage = "all"

        if snapshot["status"] not in {"queued", "processing", "partial", "failed"} and requested_stage == "all":
            # nothing to do unless a retry explicitly requested a stage
            return

        reset_patch = _clear_downstream(snapshot, requested_stage)
        snapshot = await _commit_and_publish(generation_id, reset_patch, event_type="generation.updated")

        try:
            if requested_stage in {"all", "transcription"} and not snapshot.get("transcript"):
                snapshot = await self._run_transcription(generation_id, snapshot)

            if not snapshot.get("transcript"):
                raise MLServiceError("Transcript missing after transcription stage", generic_stage_error("transcription"))

            snapshot = await self._run_downstream(generation_id, snapshot, requested_stage=requested_stage)
        except (MLServiceError, MLProtocolError) as exc:
            final_patch = {
                "status": "failed" if not snapshot.get("transcript") else "partial",
                "error_message": getattr(exc, "user_message", None) or generic_stage_error(requested_stage),
            }
            if snapshot.get("transcript"):
                retryable = list(snapshot.get("retryable_stages") or [])
                if requested_stage == "all" and "summary" not in retryable:
                    retryable = ["summary", "quiz", "analytics", "practice"]
                final_patch.setdefault("retryable_stages", retryable)
            snapshot = await _commit_and_publish(generation_id, final_patch, event_type="generation.failed")
            logger.exception("Generation %s failed", generation_id)
        except Exception as exc:
            final_patch = {
                "status": "failed" if not snapshot.get("transcript") else "partial",
                "error_message": generic_stage_error(requested_stage),
            }
            if snapshot.get("transcript"):
                final_patch["retryable_stages"] = list(snapshot.get("retryable_stages") or [])
            snapshot = await _commit_and_publish(generation_id, final_patch, event_type="generation.failed")
            logger.exception("Generation %s unexpected failure", generation_id)

    async def _run_transcription(self, generation_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        source_path = _source_file_path(snapshot)
        if not source_path or not source_path.exists():
            raise MLServiceError("Source file is missing", generic_stage_error("transcription"))

        with tempfile.TemporaryDirectory(prefix=f"adapt_{generation_id}_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            wav_path = tmp_dir / "source.wav"
            _convert_to_wav(source_path, wav_path)
            duration_seconds = _probe_duration_seconds(wav_path)
            chunks = _split_wav_into_chunks(wav_path, duration_seconds or 0)
            if not chunks:
                chunks = [
                    {
                        "chunk_id": 0,
                        "start_seconds": 0,
                        "end_seconds": max(1, duration_seconds or 1),
                        "start_ms": 0,
                        "end_ms": max(1, duration_seconds or 1) * 1000,
                        "start_time": "00:00:00",
                        "end_time": _safe_timecode(max(1, duration_seconds or 1)),
                    }
                ]

            sem = asyncio.Semaphore(settings.max_inflight_ml)

            async def process_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
                chunk_wav = tmp_dir / f"chunk_{chunk['chunk_id']:03d}.wav"
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        str(chunk["start_seconds"]),
                        "-i",
                        str(wav_path),
                        "-t",
                        str(max(1, chunk["end_seconds"] - chunk["start_seconds"])),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(chunk_wav),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0 or not chunk_wav.exists():
                    raise RuntimeError(proc.stderr.strip() or "ffmpeg chunking failed")
                audio_bytes = chunk_wav.read_bytes()
                async with sem:
                    transcript = await self.ml.transcribe_chunk(
                        file_name=f"{source_path.stem}_chunk_{chunk['chunk_id']:03d}.wav",
                        mime_type="audio/wav",
                        audio_bytes=audio_bytes,
                        chunk_id=int(chunk["chunk_id"]),
                        start_ms=int(chunk["start_ms"]),
                        end_ms=int(chunk["end_ms"]),
                    )
                async with sem:
                    analysis = await self.ml.analyze_chunk(_to_chunk_analyze_payload(chunk, transcript))
                return {
                    "chunk_id": chunk["chunk_id"],
                    "chunk": chunk,
                    "transcript": transcript,
                    "analysis": analysis,
                }

            completed: list[dict[str, Any]] = []
            tasks = [asyncio.create_task(process_chunk(chunk)) for chunk in chunks]
            done_count = 0
            for task in asyncio.as_completed(tasks):
                item = await task
                completed.append(item)
                done_count += 1
                transcript = []
                chunk_analyses = []
                for chunk_item in sorted(completed, key=lambda x: int(x["chunk_id"])):
                    transcript.extend(chunk_item["transcript"])
                    chunk_analyses.append(chunk_item["analysis"])
                progress = 5 + int((done_count / max(1, len(chunks))) * 30)
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "processing",
                        "current_stage": "transcription",
                        "progress_percent": progress,
                        "duration_seconds": duration_seconds,
                        "transcript": transcript,
                        "chunk_analyses": chunk_analyses,
                        "error_message": "",
                    },
                )
            transcript = []
            chunk_analyses = []
            for chunk_item in sorted(completed, key=lambda x: int(x["chunk_id"])):
                transcript.extend(chunk_item["transcript"])
                chunk_analyses.append(chunk_item["analysis"])

            source_deleted_at = now_iso()
            try:
                source_path.unlink(missing_ok=True)
            except Exception:
                pass

            snapshot = await _commit_and_publish(
                generation_id,
                {
                    "status": "processing",
                    "current_stage": "summary",
                    "progress_percent": 35,
                    "duration_seconds": duration_seconds,
                    "timeout_deadline_at": timeout_deadline_iso(duration_seconds),
                    "transcript": transcript,
                    "chunk_analyses": chunk_analyses,
                    "source_file_path": "",
                    "source_deleted_at": source_deleted_at,
                    "error_message": "",
                },
            )
            return snapshot

    async def _run_downstream(self, generation_id: str, snapshot: dict[str, Any], *, requested_stage: str) -> dict[str, Any]:
        deadline = snapshot.get("timeout_deadline_at") or ""
        if requested_stage == "transcription":
            return snapshot

        chunk_analyses = snapshot.get("chunk_analyses") or []
        if not isinstance(chunk_analyses, list) or not chunk_analyses:
            raise MLServiceError("Chunk analyses are missing", generic_stage_error("summary"))

        if is_timeout_expired(deadline):
            return await self._mark_timed_out(generation_id, snapshot)

        summary = list(snapshot.get("summary") or [])
        analytics = dict(snapshot.get("analytics") or {})
        summary_needed = requested_stage in {"all", "summary", "quiz"} and not snapshot.get("summary")
        quiz_needed = requested_stage in {"all", "summary", "quiz"}
        analytics_needed = requested_stage in {"all", "analytics"} and not snapshot.get("analytics")

        summary_task = None
        analytics_task = None
        if summary_needed:
            summary_task = asyncio.create_task(self._build_summary(snapshot))
        if analytics_needed:
            analytics_task = asyncio.create_task(self._build_analytics(generation_id, snapshot))

        errors: list[str] = []

        if summary_task:
            try:
                summary = await asyncio.wait_for(summary_task, timeout=self._remaining_budget_seconds(deadline))
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "processing",
                        "current_stage": "quiz",
                        "progress_percent": 65,
                        "summary": summary,
                        "error_message": "",
                    },
                )
            except Exception as exc:
                errors.append(generic_stage_error("summary"))
                logger.exception("Summary failed for generation %s", generation_id)
                summary_task = None
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "partial",
                        "current_stage": "summary",
                        "progress_percent": 45,
                        "summary": [],
                        "quiz": [],
                        "error_message": generic_stage_error("summary"),
                        "retryable_stages": ["summary", "quiz", "practice", "analytics"],
                    },
                    event_type="generation.failed",
                )

        if analytics_task:
            try:
                analytics = await asyncio.wait_for(analytics_task, timeout=self._remaining_budget_seconds(deadline))
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "analytics": analytics,
                        "error_message": snapshot.get("error_message", ""),
                    },
                )
            except Exception as exc:
                errors.append(generic_stage_error("analytics"))
                logger.exception("Analytics failed for generation %s", generation_id)
                analytics = {}
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "partial" if summary else "failed",
                        "current_stage": "analytics",
                        "analytics": {},
                        "error_message": generic_stage_error("analytics"),
                        "retryable_stages": list(set((snapshot.get("retryable_stages") or []) + ["analytics"])),
                    },
                    event_type="generation.failed",
                )

        if summary and quiz_needed and not is_timeout_expired(deadline):
            try:
                quiz = await asyncio.wait_for(self.ml.make_quiz(summary), timeout=self._remaining_budget_seconds(deadline))
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "processing",
                        "current_stage": "analytics" if analytics_needed else "completed",
                        "progress_percent": 85 if analytics_needed else 95,
                        "quiz": quiz,
                        "error_message": "",
                    },
                )
            except Exception as exc:
                errors.append(generic_stage_error("quiz"))
                logger.exception("Quiz failed for generation %s", generation_id)
                snapshot = await _commit_and_publish(
                    generation_id,
                    {
                        "status": "partial",
                        "current_stage": "quiz",
                        "quiz": [],
                        "error_message": generic_stage_error("quiz"),
                        "retryable_stages": list(set((snapshot.get("retryable_stages") or []) + ["quiz", "practice"])),
                    },
                    event_type="generation.failed",
                )

        if is_timeout_expired(deadline):
            return await self._mark_timed_out(generation_id, snapshot)

        retryable = list(snapshot.get("retryable_stages") or [])
        if summary and snapshot.get("quiz"):
            retryable = [stage for stage in retryable if stage not in {"summary", "quiz", "practice"}]
        if analytics and snapshot.get("analytics"):
            retryable = [stage for stage in retryable if stage != "analytics"]

        status = "completed"
        if errors:
            status = "partial"
        elif requested_stage in {"summary", "quiz", "analytics"}:
            status = "partial" if not (summary and snapshot.get("quiz") and snapshot.get("analytics")) else "completed"

        patch = {
            "status": status,
            "current_stage": "completed" if status == "completed" else snapshot.get("current_stage", "summary"),
            "progress_percent": 100 if status == "completed" else snapshot.get("progress_percent", 90),
            "summary": summary or snapshot.get("summary", []),
            "quiz": snapshot.get("quiz", []),
            "analytics": analytics or snapshot.get("analytics", {}),
            "retryable_stages": retryable,
            "error_message": "" if status == "completed" else snapshot.get("error_message", ""),
        }
        snapshot = await _commit_and_publish(generation_id, patch)
        if status != "completed":
            snapshot = await self._mark_partial(generation_id, snapshot)
        return snapshot

    async def _build_summary(self, snapshot: dict[str, Any]) -> list[dict[str, Any]]:
        key_points: list[str] = []
        for chunk in snapshot.get("chunk_analyses") or []:
            if not isinstance(chunk, dict):
                continue
            for item in chunk.get("key_points") or []:
                text = str(item).strip()
                if text:
                    key_points.append(text)
        if not key_points:
            raise MLProtocolError("No key_points available for summary")
        return await self.ml.make_lesson_summary(key_points)

    async def _build_analytics(self, generation_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        speech_analysis = await self.ml.make_teacher_analysis_aggregate(snapshot.get("chunk_analyses") or [])
        attempts = load_student_attempts(generation_id)
        analytics = local_analytics(generation_id, snapshot.get("quiz") or [], attempts)
        analytics["speech_analysis"] = speech_analysis
        return analytics

    async def _mark_timed_out(self, generation_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        retryable = list(snapshot.get("retryable_stages") or ["summary", "quiz", "analytics", "practice"])
        patch = {
            "status": "partial",
            "current_stage": snapshot.get("current_stage", "summary"),
            "retryable_stages": retryable,
            "error_message": "Не удалось завершить все этапы в отведённое время.",
        }
        return await _commit_and_publish(generation_id, patch, event_type="generation.failed")

    async def _mark_partial(self, generation_id: str, snapshot: dict[str, Any]) -> dict[str, Any]:
        attempts = load_student_attempts(generation_id)
        analytics = snapshot.get("analytics") or {}
        if analytics:
            analytics = dict(analytics)
            analytics["studentsCompleted"] = len(attempts)
        patch = {
            "status": "partial",
            "retryable_stages": list(snapshot.get("retryable_stages") or []),
        }
        if analytics:
            patch["analytics"] = analytics
        return await _commit_and_publish(generation_id, patch, event_type="generation.updated")

    def _remaining_budget_seconds(self, deadline_iso: str) -> float:
        if not deadline_iso:
            return 3600.0
        try:
            from datetime import datetime, timezone

            deadline = datetime.fromisoformat(deadline_iso)
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            return max(0.1, remaining)
        except Exception:
            return 3600.0


async def run_generation_job(generation_id: str, requested_stage: str = "all") -> None:
    ml = MLClient()
    try:
        pipeline = GenerationPipeline(ml=ml)
        await pipeline.run(generation_id, requested_stage=requested_stage)
    finally:
        await ml.aclose()

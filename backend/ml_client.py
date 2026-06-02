from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Optional

import httpx

from contracts.ml import MLProtocolError, MLErrorPayload, MLTaskEnvelope, ensure_result_keys, parse_envelope, response_message
from backend.settings import settings


logger = logging.getLogger(__name__)


class MLServiceError(RuntimeError):
    def __init__(self, message: str, user_message: str) -> None:
        super().__init__(message)
        self.user_message = user_message


def _fix_json_escapes(text: str) -> str:
    return text.replace("\x0c", "\\f").replace("\x0d", "\\r")


class MLClient:
    def __init__(self, *, base_url: str | None = None, api_key: str | None = None, schema_version: str | None = None) -> None:
        self.base_url = (base_url or settings.ml_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.ml_api_key
        self.schema_version = schema_version or settings.ml_schema_version
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=20.0))
        self._unfinished_jobs: dict[str, str] = {}
        self._unfinished_jobs_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    def _headers(self, *, multipart: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-API-Key"] = self.api_key
        if not multipart:
            headers["Content-Type"] = "application/json"
        return headers

    @staticmethod
    def _http_message(status_code: int) -> str:
        if status_code in (401, 403):
            return "Не удалось связаться с ML-сервисом."
        if status_code == 429:
            return "Не удалось обработать запрос к ML-сервису."
        if status_code >= 500:
            return "Не удалось связаться с ML-сервисом."
        return "Не удалось обработать запрос к ML-сервису."

    def _log(self, kind: str, payload: dict[str, Any]) -> None:
        logger.info("[ml:%s] %s", kind, json.dumps(payload, ensure_ascii=False, default=str)[:2500])

    async def _track_started(self, request_name: str, job_id: str, preview: Any) -> None:
        async with self._unfinished_jobs_lock:
            self._unfinished_jobs[job_id] = request_name
            unfinished = len(self._unfinished_jobs)
        self._log("submit", {"request": request_name, "job_id": job_id, "unfinished": unfinished, "payload": preview})

    async def _track_finished(self, request_name: str, job_id: str, preview: Any) -> None:
        async with self._unfinished_jobs_lock:
            self._unfinished_jobs.pop(job_id, None)
            unfinished = len(self._unfinished_jobs)
        self._log("done", {"request": request_name, "job_id": job_id, "unfinished": unfinished, "payload": preview})

    @staticmethod
    def _compact_preview(value: Any, limit: int = 800) -> str:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
        except Exception:
            text = repr(value)
        return text if len(text) <= limit else f"{text[: limit - 3]}..."

    async def _post_json(self, path: str, payload: dict[str, Any], timeout_s: float = 60.0) -> MLTaskEnvelope:
        url = f"{self.base_url}{path}"
        try:
            response = await self._http.post(url, headers=self._headers(), json=payload, timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise MLServiceError(f"ML request failed: {exc}", "Не удалось связаться с ML-сервисом.") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise MLServiceError(
                f"Invalid ML JSON from {path}: {response.text[:500]}",
                self._http_message(response.status_code),
            ) from exc

        if response.status_code >= 400:
            raise MLServiceError(
                f"ML HTTP error {response.status_code} from {path}: {data}",
                response_message(data, self._http_message(response.status_code)),
            )

        envelope = parse_envelope(data, expected_task_type=path.lstrip("/"))
        if envelope.schema_version != self.schema_version:
            raise MLProtocolError(
                f"ML schema version mismatch: expected {self.schema_version!r}, got {envelope.schema_version!r}"
            )
        return envelope

    async def _submit(self, path: str, payload: dict[str, Any], timeout_s: float = 60.0) -> MLTaskEnvelope:
        envelope = await self._post_json(path, payload, timeout_s=timeout_s)
        if not envelope.job_id or not envelope.status:
            raise MLProtocolError(f"Invalid ML ack for {path}: {envelope.model_dump()}")
        await self._track_started(path, envelope.job_id, self._compact_preview(payload))
        return envelope

    async def _submit_multipart(
        self,
        path: str,
        data: dict[str, str],
        files: dict[str, tuple[str, bytes, str]],
        timeout_s: float = 120.0,
    ) -> MLTaskEnvelope:
        url = f"{self.base_url}{path}"
        try:
            response = await self._http.post(
                url,
                headers=self._headers(multipart=True),
                data=data,
                files=files,
                timeout=timeout_s,
            )
        except httpx.HTTPError as exc:
            raise MLServiceError(f"ML multipart request failed: {exc}", "Не удалось связаться с ML-сервисом.") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise MLServiceError(
                f"Invalid multipart ML JSON from {path}: {response.text[:500]}",
                self._http_message(response.status_code),
            ) from exc

        if response.status_code >= 400:
            raise MLServiceError(
                f"ML multipart HTTP error {response.status_code} from {path}: {payload}",
                response_message(payload, self._http_message(response.status_code)),
            )

        envelope = parse_envelope(payload, expected_task_type=path.lstrip("/"))
        if envelope.schema_version != self.schema_version:
            raise MLProtocolError(
                f"ML schema version mismatch: expected {self.schema_version!r}, got {envelope.schema_version!r}"
            )
        if not envelope.job_id or not envelope.status:
            raise MLProtocolError(f"Invalid ML ack for {path}: {envelope.model_dump()}")
        await self._track_started(path, envelope.job_id, self._compact_preview(data))
        return envelope

    async def _poll_task(self, job_id: str, timeout_s: float = 60.0) -> MLTaskEnvelope:
        url = f"{self.base_url}/tasks/{job_id}"
        try:
            response = await self._http.get(url, headers=self._headers(), timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise MLServiceError(f"ML task polling failed: {exc}", "Не удалось связаться с ML-сервисом.") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise MLServiceError(
                f"Invalid ML task JSON: {response.text[:500]}",
                self._http_message(response.status_code),
            ) from exc

        if response.status_code >= 400:
            raise MLServiceError(
                f"ML task HTTP error {response.status_code}: {data}",
                response_message(data, self._http_message(response.status_code)),
            )

        envelope = parse_envelope(data)
        if envelope.schema_version != self.schema_version:
            raise MLProtocolError(
                f"ML schema version mismatch: expected {self.schema_version!r}, got {envelope.schema_version!r}"
            )
        return envelope

    async def _await_final(self, job: MLTaskEnvelope, *, timeout_s: float = 3600.0, poll_interval_s: float = 2.0) -> MLTaskEnvelope:
        job_id = job.job_id
        deadline = time.monotonic() + timeout_s
        current = job
        while True:
            if current.status in {"succeeded", "failed"}:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MLServiceError(f"Timed out waiting for {current.task_type}:{job_id}", "Не удалось получить ответ ML-сервиса.")
            await asyncio.sleep(min(poll_interval_s, max(0.25, remaining)))
            current = await self._poll_task(job_id, timeout_s=min(30.0, max(1.0, remaining)))
        if current.status == "failed":
            raise MLServiceError(
                f"ML task failed: {current.model_dump()}",
                current.error.message if current.error else "Не удалось выполнить задачу в ML-сервисе.",
            )
        return current

    @staticmethod
    def _normalize_transcript_items(items: Any) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            return []
        normalized: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            try:
                start_ms = int(item.get("start_ms", 0) or 0)
            except (TypeError, ValueError):
                start_ms = 0
            normalized.append({"start_ms": max(0, start_ms), "text": _fix_json_escapes(text)})
        return normalized

    async def transcribe_chunk(
        self,
        *,
        file_name: str,
        mime_type: str,
        audio_bytes: bytes,
        chunk_id: int,
        start_ms: int,
        end_ms: int,
    ) -> list[dict[str, Any]]:
        envelope = await self._submit_multipart(
            "/transcribe-chunk",
            data={"chunk_id": str(chunk_id), "start_ms": str(start_ms), "end_ms": str(end_ms)},
            files={"audio_file": (file_name, audio_bytes, mime_type)},
            timeout_s=120.0,
        )
        final = await self._await_final(envelope, timeout_s=3600.0)
        try:
            result = final.result or {}
            transcript = self._normalize_transcript_items(result.get("transcript"))
            if not transcript:
                raise MLProtocolError("transcribe-chunk result missing transcript items")
            return transcript
        finally:
            await self._track_finished("/transcribe-chunk", final.job_id, self._compact_preview(final.result or {}))

    async def _generic_task(self, path: str, payload: dict[str, Any], *, expected_result_keys: list[str], timeout_s: float = 60.0) -> dict[str, Any]:
        envelope = await self._submit(path, payload, timeout_s=timeout_s)
        final = await self._await_final(envelope, timeout_s=3600.0)
        try:
            result = final.result or {}
            ensure_result_keys(result, expected_result_keys)
            return result
        finally:
            await self._track_finished(path, final.job_id, self._compact_preview(final.result or {}))

    async def analyze_chunk(self, chunk_payload: dict[str, Any]) -> dict[str, Any]:
        result = await self._generic_task("/chunk-analyze", chunk_payload, expected_result_keys=["chunk_id", "key_points"])
        key_points = [str(item).strip() for item in result.get("key_points", []) if str(item).strip()]
        if not key_points:
            raise MLProtocolError("chunk-analyze returned empty key_points")
        result["key_points"] = key_points
        return result

    async def make_lesson_summary(self, key_points: list[str], *, topic_hint: str = "") -> list[dict[str, Any]]:
        result = await self._generic_task(
            "/lesson-summary",
            {"topic_hint": topic_hint, "key_points": [point for point in key_points if str(point).strip()]},
            expected_result_keys=["summary"],
        )
        summary = result.get("summary")
        if not isinstance(summary, list) or not summary:
            raise MLProtocolError("lesson-summary returned empty summary")
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(summary, start=1):
            if not isinstance(item, dict):
                continue
            subtopic = _fix_json_escapes(str(item.get("subtopic") or f"Раздел {idx}").strip())
            content = _fix_json_escapes(str(item.get("content") or "").strip())
            if subtopic and content:
                normalized.append({"subtopic": subtopic, "content": content})
        if not normalized:
            raise MLProtocolError("lesson-summary returned no valid summary items")
        return normalized

    async def make_quiz(self, summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = await self._generic_task("/quiz", {"summary": summary, "mcq_count": 5, "open_count": 2}, expected_result_keys=["quiz"])
        quiz = result.get("quiz")
        if not isinstance(quiz, list) or not quiz:
            raise MLProtocolError("quiz returned empty quiz")
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(quiz, start=1):
            if not isinstance(item, dict):
                continue
            qtype = str(item.get("question_type") or "multiple_choice").strip()
            question_text = _fix_json_escapes(str(item.get("question_text") or "").strip())
            subtopic = _fix_json_escapes(str(item.get("subtopic") or f"Раздел {idx}").strip())
            explanation = _fix_json_escapes(str(item.get("explanation") or "").strip())
            if not question_text:
                continue
            if qtype == "multiple_choice":
                options = item.get("options")
                if not isinstance(options, list) or len(options) < 2:
                    continue
                try:
                    correct_answer = int(item.get("correct_answer"))
                except (TypeError, ValueError):
                    continue
                normalized.append(
                    {
                        "question_id": int(item.get("question_id") or idx),
                        "question_type": "multiple_choice",
                        "question_text": question_text,
                        "options": [str(opt).strip() for opt in options],
                        "correct_answer": correct_answer,
                        "explanation": explanation,
                        "subtopic": subtopic,
                    }
                )
                continue
            correct_answer = _fix_json_escapes(str(item.get("correct_answer") or "").strip())
            if not correct_answer:
                continue
            normalized.append(
                {
                    "question_id": int(item.get("question_id") or idx),
                    "question_type": "open_ended",
                    "question_text": question_text,
                    "options": None,
                    "correct_answer": correct_answer,
                    "explanation": explanation,
                    "subtopic": subtopic,
                }
            )
        if not normalized:
            raise MLProtocolError("quiz returned no valid questions")
        return normalized

    async def make_teacher_analysis_aggregate(self, chunk_analyses: list[dict[str, Any]]) -> dict[str, Any]:
        result = await self._generic_task(
            "/teacher-analysis-aggregate",
            {"chunk_analyses": chunk_analyses},
            expected_result_keys=["speech_analysis"],
        )
        speech_analysis = result.get("speech_analysis")
        if not isinstance(speech_analysis, dict) or not speech_analysis:
            raise MLProtocolError("teacher-analysis-aggregate returned empty speech_analysis")
        return speech_analysis

    async def make_practice_summary(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        result = await self._generic_task("/practice-summary", payload, expected_result_keys=["summary"])
        summary = result.get("summary")
        if not isinstance(summary, list) or not summary:
            raise MLProtocolError("practice-summary returned empty summary")
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(summary, start=1):
            if not isinstance(item, dict):
                continue
            subtopic = _fix_json_escapes(str(item.get("subtopic") or f"Раздел {idx}").strip())
            content = _fix_json_escapes(str(item.get("content") or "").strip())
            if subtopic and content:
                normalized.append({"subtopic": subtopic, "content": content})
        if not normalized:
            raise MLProtocolError("practice-summary returned no valid summary items")
        return normalized

    async def grade_open_answers(self, answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = await self._generic_task("/grade-open-answers", {"answers": answers}, expected_result_keys=["scores"])
        scores = result.get("scores")
        if not isinstance(scores, list):
            raise MLProtocolError("grade-open-answers returned invalid scores")
        normalized: list[dict[str, Any]] = []
        for item in scores:
            if not isinstance(item, dict):
                continue
            qid = str(item.get("question_id") or "").strip()
            if not qid:
                continue
            try:
                score = 1 if int(item.get("score", 0) or 0) else 0
            except (TypeError, ValueError):
                score = 0
            normalized.append({"question_id": qid, "score": score})
        if not normalized:
            raise MLProtocolError("grade-open-answers returned no valid scores")
        return normalized

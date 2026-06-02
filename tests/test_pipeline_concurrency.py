from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import worker.pipeline as pipeline_module
from worker.pipeline import GenerationPipeline


class _CountingML:
    def __init__(self) -> None:
        self.in_flight = 0
        self.max_in_flight = 0

    async def transcribe_chunk(self, *, file_name, mime_type, audio_bytes, chunk_id, start_ms, end_ms):  # noqa: ANN001
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.05)
            return [{"start_ms": start_ms, "text": f"chunk {chunk_id}"}]
        finally:
            self.in_flight -= 1

    async def analyze_chunk(self, chunk_payload):  # noqa: ANN001
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.05)
            return {"chunk_id": chunk_payload["chunk_id"], "key_points": [f"kp {chunk_payload['chunk_id']}"]}
        finally:
            self.in_flight -= 1


@pytest.mark.asyncio
async def test_transcription_stage_caps_parallel_ml_calls(monkeypatch, tmp_path: Path) -> None:
    source_path = tmp_path / "source.mp3"
    source_path.write_bytes(b"audio")

    def fake_convert_to_wav(source: Path, target: Path) -> None:
        target.write_bytes(b"wav")

    def fake_probe_duration_seconds(path: Path) -> int:
        return 8 * 60 * 6

    def fake_split_wav_into_chunks(source: Path, duration_seconds: int, chunk_seconds: int = 8 * 60):  # noqa: ARG001
        return [
            {
                "chunk_id": idx,
                "start_seconds": idx * 60,
                "end_seconds": (idx + 1) * 60,
                "start_ms": idx * 60_000,
                "end_ms": (idx + 1) * 60_000,
                "start_time": f"00:{idx:02d}:00",
                "end_time": f"00:{idx + 1:02d}:00",
            }
            for idx in range(6)
        ]

    def fake_subprocess_run(args, capture_output=True, text=True, check=False):  # noqa: ANN001
        output_path = Path(args[-1])
        output_path.write_bytes(b"chunk")

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        return Result()

    snapshot = {
        "id": "gen_1",
        "status": "queued",
        "source_file_path": str(source_path),
        "retryable_stages": [],
    }
    state = dict(snapshot)

    async def fake_commit_and_publish(generation_id: str, patch: dict[str, object], event_type: str = "generation.updated"):  # noqa: ANN001
        state.update(patch)
        return dict(state)

    monkeypatch.setattr(pipeline_module, "_convert_to_wav", fake_convert_to_wav)
    monkeypatch.setattr(pipeline_module, "_probe_duration_seconds", fake_probe_duration_seconds)
    monkeypatch.setattr(pipeline_module, "_split_wav_into_chunks", fake_split_wav_into_chunks)
    monkeypatch.setattr(pipeline_module.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(pipeline_module, "_commit_and_publish", fake_commit_and_publish)
    fake_ml = _CountingML()
    pipeline = GenerationPipeline(ml=fake_ml)

    result = await pipeline._run_transcription("gen_1", snapshot)

    assert fake_ml.max_in_flight <= 4
    assert result["transcript"]
    assert not source_path.exists()

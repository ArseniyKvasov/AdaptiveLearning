from __future__ import annotations

import asyncio
import logging

from backend.job_queue import job_queue
from backend.realtime import event_hub
from backend.storage import init_storage
from worker.pipeline import run_generation_job


logger = logging.getLogger(__name__)


async def main() -> None:
    init_storage()
    await job_queue.start()
    await event_hub.start()
    logger.info("[worker] started")
    try:
        while True:
            job = await job_queue.dequeue(timeout=1.0)
            if not job:
                await asyncio.sleep(0.2)
                continue
            generation_id = str(job.get("generation_id") or "").strip()
            requested_stage = str(job.get("stage") or "all").strip().lower() or "all"
            if not generation_id:
                continue
            logger.info("[worker] processing %s stage=%s", generation_id, requested_stage)
            await run_generation_job(generation_id, requested_stage=requested_stage)
    finally:
        await event_hub.stop()
        await job_queue.stop()


if __name__ == "__main__":
    asyncio.run(main())

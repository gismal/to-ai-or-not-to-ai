"""
The ARQ background worker.
Nightly drift check and retrains when drift is found.
"""

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urlparse

from arq import Retry, cron
from arq.connections import RedisSettings, create_pool

from src.config import settings
from src.core.exceptions import DatabaseError
from src.infra.database import AsyncSessionLocal
from src.infra.model_info import read_model_info
from src.logger import logger
from src.repositories.feedback_repo import FeedbackRepository
from src.repositories.task_result_repo import TaskResultRepository

if TYPE_CHECKING:
    from src.services.retrain_service import DriftReport


# -- Model Retraining --------------------------
async def _record_start(task_name: str) -> int:
    """
    Records a job as RUNNING in its own transaction and returns the row's id.
    Committed right away (when the block ends) so the RUNNING row is visible while training runs, which can take up to an hour
    """
    async with AsyncSessionLocal.begin() as session:
        # commits on exit, rolls back on error
        record = await TaskResultRepository(session).create(task_name)
        return int(record.id)  # type: ignore[arg-type]


async def _record_outcome(record_id: int, error: str | None = None) -> None:
    """
    Records how a job ended (SUCCESS, or FAILED with the error) in its own transaction.
    Failures are recorded but never raised. Raising here trigger ARQ to retrain which has already finished
    """
    try:
        async with AsyncSessionLocal.begin() as session:
            repo = TaskResultRepository(session)
            if error is None:
                await repo.mark_success(record_id)
            else:
                await repo.mark_failed(record_id, error)
    except DatabaseError:
        logger.error(f"Could not record the outcome of task {record_id}", exc_info=True)


async def retrain_model(ctx: dict) -> dict:
    """
    Runs scripts/train.py in a subprocess (1 hour max) and records the outcome as a TaskResult.

    Honest note: on the free tier the worker has no training data and no GPU, so this is the
    hook for the future. For now, drift should notify a human (AI_SECURITY.md, action A5).

    Raises:
        Retry: when training fails, after recording it, so ARQ tries again in 60s up until max_tries
    """
    job_id = ctx.get("job_id", "unknown")
    logger.info(f"[{job_id}] Retraining task started.")
    record_id = await _record_start("retrain_model")

    try:
        process = await asyncio.create_subprocess_exec(
            "python",
            "scripts/train.py",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=3600)

        if process.returncode != 0:
            raise RuntimeError(stderr.decode().strip())

    except Exception as e:
        await _record_outcome(record_id, error=str(e))
        logger.error(f"[{job_id}] Retraining failed: {e}", exc_info=True)
        raise Retry(defer=60) from e

    await _record_outcome(record_id)
    logger.info(f"[{job_id}] Retraining completed successfully.")
    return {"status": "success", "task_result_id": record_id}


# -- Scheduled Drift Check ----------------------------------------
async def check_drift_scheduled(ctx: dict) -> "DriftReport":
    """
    Runs every night at 02:00 UTC (05:00 in Istanbul, best city in the world <3).
    Checks the users' error rate and queues a retrain if it's too high.
    """
    logger.info(f"Scheduled drift check starting at {datetime.now(UTC).isoformat()}")
    # lazy import to avoid circular dependency
    from src.services.retrain_service import RetrainService

    async with (
        AsyncSessionLocal() as session,
        await create_pool(WorkerSettings.redis_settings) as pool,
    ):
        # The worker has no app.state, so it reads the model's metadata itself, once per run.
        trained_at = read_model_info().trained_at_utc()
        service = RetrainService(FeedbackRepository(session), pool, trained_at)
        result = await service.check_drift_and_trigger()

    logger.info(f"Scheduled drift check complete: {result}")
    return result


# -- Worker config -----------------------------------------------------
_parsed = urlparse(settings.REDIS_URL)
_is_ssl = _parsed.scheme == "rediss"


class WorkerSettings:
    """
    What the ARQ worker runs (one job, one nightly cron) and how it reaches Redis.
    """

    functions: ClassVar[list] = [retrain_model]
    cron_jobs: ClassVar[list] = [
        cron(
            check_drift_scheduled,
            hour=2,
            minute=0,
            # the check is one database query; 2 minutes is plenty
            timeout=120,
        )
    ]
    # Built from REDIS_URL, so the same setting works locally (redis://) and on Upstash (rediss://, TLS).
    redis_settings = RedisSettings(
        host=_parsed.hostname or "redis",
        port=_parsed.port or 6379,
        username=_parsed.username,
        password=_parsed.password,
        database=int(_parsed.path.lstrip("/") or 0)
        if _parsed.path and _parsed.path != "/"
        else 0,
        ssl=_is_ssl,
        ssl_cert_reqs="none" if _is_ssl else "required",
    )
    # a failed job runs up to 3 times, 60 s apart (see NOTES: pointless while retraining can't succeed here)
    max_tries = 3
    # job_timeout (70 min) > the subprocess timeout (60 min), so the subprocess is the one that stops first
    job_timeout = 4200

    @staticmethod
    async def on_startup(ctx: dict) -> None:
        logger.info("ARQ worker started.")

    @staticmethod
    async def on_shutdown(ctx: dict) -> None:
        logger.info("ARQ worker shutting down.")

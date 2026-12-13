"""
The ARQ background worker. Scheduled jobs only.
Nightly drift check that just reports.
"""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar

from arq import cron
from arq.connections import RedisSettings

from src.config import settings
from src.core.exceptions import DatabaseError
from src.infra.database import AsyncSessionLocal
from src.infra.model_info import read_model_info
from src.logger import logger
from src.repositories.feedback_repo import FeedbackRepository
from src.repositories.task_result_repo import TaskResultRepository

if TYPE_CHECKING:
    from src.services.drift_service import DriftReport


# -- Job Bookkeeping: Task Results --------------------------
async def _record_start(task_name: str) -> int:
    """
    Records a job as RUNNING in its own transaction and returns the row's id.
    Committed right away (when the block ends), so the RUNNING row is visible while the job runs.
    """
    async with AsyncSessionLocal.begin() as session:
        # commits on exit, rolls back on error
        record = await TaskResultRepository(session).create(task_name)
        return int(record.id)  # type: ignore[arg-type]


async def _record_outcome(record_id: int, error: str | None = None) -> None:
    """
    Failures are recorded but never raised.
    A bookkeeping failure can't fail a job that already done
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


# -- Scheduled Drift Check ----------------------------------------
async def check_drift_scheduled(ctx: dict) -> "DriftReport":
    """
    Runs every night at 02:00 UTC (05:00 in Istanbul, best city in the world <3).
    Checks the users' error rate and reports it if it's too high. Drift shows up as a warning in the logs
    """
    logger.info(f"Scheduled drift check starting at {datetime.now(UTC).isoformat()}")
    # lazy import to avoid circular dependency
    from src.services.drift_service import DriftService

    async with AsyncSessionLocal() as session:
        # The worker has no app.state, so it reads the model's metadata itself, once per run.
        trained_at = read_model_info().trained_at_utc()
        service = DriftService(FeedbackRepository(session), trained_at)
        result = await service.check_drift()

    logger.info(f"Scheduled drift check complete: {result}")
    return result


# -- Worker config -----------------------------------------------------


def redis_settings(url: str) -> RedisSettings:
    """
    ARQ's connection settings from REDIS_URL

    rediss:// (Upstash) means TLS with the server's certificate and its hostname checked.
    without both anything on the network ath could pose as the Redis server
    when url = 'none' API skips the queue
    """
    if url == "none":
        return RedisSettings()
    conf = RedisSettings.from_dsn(url)
    if conf.ssl:
        # from_dns checks the certificate, not the hostname
        conf.ssl_check_hostname = True
    return conf


class WorkerSettings:
    """
    What the ARQ worker runs (nightly crons, no on-demand jobs) and how it reaches Redis.
    """

    functions: ClassVar[list] = []
    cron_jobs: ClassVar[list] = [
        cron(
            check_drift_scheduled,
            hour=2,
            minute=0,
            # the check is one database query; 2 minutes is plenty
            timeout=120,
        )
    ]
    redis_settings = redis_settings(settings.REDIS_URL)

    @staticmethod
    async def on_startup(ctx: dict) -> None:
        logger.info("ARQ worker started.")

    @staticmethod
    async def on_shutdown(ctx: dict) -> None:
        logger.info("ARQ worker shutting down.")

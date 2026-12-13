"""
Log retention: prediction logs and feedback older than LOG_RETENTION_DAYS are deleted
for good every night. This is the privacy page's promise, so it gets its own tests.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from src import main
from src.config import settings
from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.infra.tables.feedback_item import FeedbackItem
from src.infra.tables.prediction_log import PredictionLog
from src.infra.tables.task_results import TaskResult, TaskStatus
from src.repositories.feedback_repo import FeedbackRepository
from src.repositories.prediction_log_repo import PredictionLogRepository
from src.worker import tasks

OLD = timedelta(days=settings.LOG_RETENTION_DAYS + 1)
RECENT = timedelta(days=settings.LOG_RETENTION_DAYS - 1)


async def _predictions(session, *ages):
    """One prediction log per age (how long ago it was created)."""
    repo = PredictionLogRepository(session)
    for i, age in enumerate(ages):
        log = await repo.create_log(f"p{i}.jpg", 0.9, PredictionLabel.REAL, 10.0)
        log.created_at = datetime.now(UTC) - age  # type: ignore[assignment]
    await session.flush()


async def _feedback(session, *ages):
    """One vote per age; every second one soft-deleted, which must not save it."""
    repo = FeedbackRepository(session)
    for i, age in enumerate(ages):
        item = await repo.create_feedback(
            f"f{i}.jpg",
            PredictionLabel.REAL,
            0.9,
            FeedbackLabel.REAL,
            ErrorType.CORRECT,
        )
        item.created_at = datetime.now(UTC) - age  # type: ignore[assignment]
        item.is_deleted = i % 2 == 1  # type: ignore[assignment]
    await session.flush()


async def _count(session, model) -> int:
    return (await session.execute(select(func.count()).select_from(model))).scalar_one()


async def test_old_prediction_logs_are_deleted_and_recent_ones_kept(db_session):
    await _predictions(db_session, OLD, OLD, RECENT)
    cutoff = datetime.now(UTC) - timedelta(days=settings.LOG_RETENTION_DAYS)

    deleted = await PredictionLogRepository(db_session).delete_older_than(cutoff)

    assert deleted == 2
    assert await _count(db_session, PredictionLog) == 1


async def test_old_feedback_is_deleted_even_if_soft_deleted(db_session):
    """A soft delete only hides a row; the retention promise is about the data being gone."""
    await _feedback(db_session, OLD, OLD, RECENT)
    cutoff = datetime.now(UTC) - timedelta(days=settings.LOG_RETENTION_DAYS)

    deleted = await FeedbackRepository(db_session).delete_older_than(cutoff)

    assert deleted == 2
    assert await _count(db_session, FeedbackItem) == 1


class _TestSessions:
    """Stands in for AsyncSessionLocal: every begin() hands out the test's own session."""

    def __init__(self, session):
        self.session = session

    @asynccontextmanager
    async def _same(self):
        yield self.session

    def begin(self):
        return self._same()


async def test_the_nightly_job_cleans_both_tables_and_records_the_run(
    db_session, monkeypatch
):
    monkeypatch.setattr(tasks, "AsyncSessionLocal", _TestSessions(db_session))
    await _predictions(db_session, OLD, RECENT)
    await _feedback(db_session, OLD, OLD, RECENT)

    result = await tasks.purge_old_logs({})

    assert (result["prediction_logs"], result["feedback"]) == (1, 2)
    assert await _count(db_session, PredictionLog) == 1
    assert await _count(db_session, FeedbackItem) == 1
    run = (await db_session.execute(select(TaskResult))).scalar_one()
    assert (run.task_name, run.status) == ("purge_old_logs", TaskStatus.SUCCESS)


async def test_a_failed_purge_does_not_stop_the_daily_loop(monkeypatch):
    """Render runs no worker, so the API's loop is the only retention there: one bad night must not end it."""
    calls = []

    async def failing_purge(ctx):
        calls.append(ctx)
        raise RuntimeError("database asleep")

    async def stop_after_two_days(seconds):
        if len(calls) == 2:
            raise asyncio.CancelledError  # how the loop ends at shutdown

    monkeypatch.setattr(main, "purge_old_logs", failing_purge)
    monkeypatch.setattr(main.asyncio, "sleep", stop_after_two_days)

    try:
        await main.purge_logs_daily()
    except asyncio.CancelledError:
        pass

    assert len(calls) == 2

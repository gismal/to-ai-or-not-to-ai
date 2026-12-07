"""
Background job records (TaskResultRepository) and how the worker writes them.

The repository never commits; these tests run inside the test session, which is
rolled back afterwards. The worker's own transactions are covered with a fake
session factory, because the real one points at the app's database.
"""

import pytest

from src.core.exceptions import DatabaseError
from src.infra.models.task_results import TaskStatus
from src.repositories.task_result_repo import TaskResultRepository
from src.worker import tasks


async def test_a_new_job_is_running_and_has_an_id(db_session):
    record = await TaskResultRepository(db_session).create("retrain_model")

    assert record.id is not None
    assert record.status == TaskStatus.RUNNING
    assert record.completed_at is None


async def test_a_finished_job_gets_its_status_and_time(db_session):
    repo = TaskResultRepository(db_session)
    record = await repo.create("retrain_model")

    assert await repo.mark_success(int(record.id)) is True
    assert record.status == TaskStatus.SUCCESS
    assert record.completed_at is not None
    assert record.error is None


async def test_a_failed_job_keeps_its_error(db_session):
    repo = TaskResultRepository(db_session)
    record = await repo.create("retrain_model")

    await repo.mark_failed(int(record.id), "out of memory")

    assert record.status == TaskStatus.FAILED
    assert record.error == "out of memory"


async def test_finishing_an_unknown_job_is_reported_not_raised(db_session):
    assert await TaskResultRepository(db_session).mark_success(999_999) is False


async def test_the_repository_never_commits(db_session, monkeypatch):
    """The worker owns the transaction: a commit from inside the repository is a bug."""

    async def no_commit():
        raise AssertionError("the repository committed")

    monkeypatch.setattr(db_session, "commit", no_commit)
    repo = TaskResultRepository(db_session)
    record = await repo.create("retrain_model")
    await repo.mark_failed(int(record.id), "boom")


async def test_a_failure_to_record_the_outcome_never_reaches_arq(monkeypatch):
    """If the database is down when a job ends, the job must not be retried for that."""

    class BrokenBegin:
        async def __aenter__(self):
            raise DatabaseError("database down")

        async def __aexit__(self, *exc):
            return False

    class BrokenFactory:
        def begin(self):
            return BrokenBegin()

    monkeypatch.setattr(tasks, "AsyncSessionLocal", BrokenFactory())

    await tasks._record_outcome(1)  # must not raise
    await tasks._record_outcome(1, error="training failed")


async def test_unexpected_errors_still_surface(monkeypatch):
    """Only DatabaseError is swallowed; a programming error must not be hidden."""

    class BrokenBegin:
        async def __aenter__(self):
            raise TypeError("a bug")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(
        tasks,
        "AsyncSessionLocal",
        type("F", (), {"begin": lambda self: BrokenBegin()})(),
    )

    with pytest.raises(TypeError):
        await tasks._record_outcome(1)

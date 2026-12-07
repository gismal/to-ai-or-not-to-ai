"""
One row per background job: RUNNING when it starts, then SUCCESS or FAILED when it ends.

Like all of the repos, it never commits or rolls back. The worker owns each transaction (src/worker/tasks.py) because only it knows
when a step is finished
"""

from datetime import UTC, datetime

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import DatabaseError
from src.infra.models.task_results import TaskResult, TaskStatus
from src.logger import logger


class TaskResultRepository:
    """
    Records the jobs through caller's session
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, task_name: str) -> TaskResult:
        """Adds a new job as RUNNING and returns the row with its id filled in"""
        record = TaskResult(task_name=task_name, status=TaskStatus.RUNNING)
        try:
            self.session.add(record)
            await self.session.flush()  # send the INSERT now, so the row has its id
        except SQLAlchemyError as e:
            raise DatabaseError("Could not record the task.") from e
        return record

    async def mark_success(self, record_id: int) -> bool:
        """Updates the record to SUCCESS with a completion timestamp"""
        return await self._finish(record_id, TaskStatus.SUCCESS, error=None)

    async def mark_failed(self, record_id: int, error: str | None) -> bool:
        """
        Updates the record to FAILED with error message
        """
        return await self._finish(record_id, TaskStatus.FAILED, error=error)

    async def _finish(
        self, record_id: int, status: TaskStatus, error: str | None
    ) -> bool:
        """
        Sets the final status, the completion time and the error (if any).
        """
        try:
            record = await self.session.get(TaskResult, record_id)
            if record is None:
                logger.warning(f"TaskResult {record_id} not found for update")
                return False
            record.status = status  # type: ignore[assignment]
            # drop the timezone from UTC before saving
            record.completed_at = datetime.now(UTC).replace(tzinfo=None)  # type: ignore[assignment]
            record.error = error  # type: ignore[assignment]
            await self.session.flush()
        except SQLAlchemyError as e:
            raise DatabaseError(f"Could not update task {record_id}") from e
        return True

"""
Stores user votes.
docs/ENGINEERING-DECISIONS.md#every-vote-is-kept

Votes in the database through the caller's session
"""

from collections.abc import Sequence
from datetime import datetime
from typing import cast

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.core.exceptions import DatabaseError
from src.infra.tables.feedback_item import FeedbackItem
from src.logger import logger


class FeedbackRepository:
    """
    Votes in PostgreSQL, through the caller's session.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_feedback(
        self,
        filename: str,
        model_prediction: PredictionLabel,
        confidence: float,
        user_correction: FeedbackLabel,
        error_type: ErrorType,
        client_source: str = "API_v1",
    ) -> FeedbackItem:
        """Adds one vote to the session and returns it, with its id already filled in."""
        item = FeedbackItem(
            filename=filename,
            model_prediction=model_prediction,
            confidence=confidence,
            user_correction=user_correction,
            error_type=error_type,
            client_source=client_source,
        )
        try:
            self.session.add(item)
            # Send the INSERT now so the database assigns the id; the commit comes later.
            await self.session.flush()
        except SQLAlchemyError as e:
            raise DatabaseError("Feedback could not be saved.") from e
        logger.info(f"Feedback saved (id {item.id}): {error_type.value}")
        return item

    async def list_recent(
        self, limit: int = 100, offset: int = 0
    ) -> Sequence[FeedbackItem]:
        """Newest votes first, skipping deleted ones; limit/offset for paging."""
        stmt = (
            select(FeedbackItem)
            .where(FeedbackItem.is_deleted.is_(False))
            .order_by(FeedbackItem.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        try:
            return (await self.session.execute(stmt)).scalars().all()
        except SQLAlchemyError as e:
            raise DatabaseError("Could not read recent feedback.") from e

    async def count_by_error_type_since(self, cutoff: datetime) -> dict[ErrorType, int]:
        """
        How many live votes of each kind arrived since `cutoff`, e.g. {CORRECT: 18, FALSE_POSITIVE: 2}.

        One query, so all the counts describe the same rows. What they mean is the
        drift policy's business (src/services/drift_policy.py), not the repository's.
        """
        stmt = (
            select(FeedbackItem.error_type, func.count(FeedbackItem.id))
            .where(
                FeedbackItem.is_deleted.is_(False),
                FeedbackItem.created_at >= cutoff,
            )
            .group_by(FeedbackItem.error_type)
        )
        try:
            rows = (await self.session.execute(stmt)).all()
        except SQLAlchemyError as e:
            raise DatabaseError("Could not count feedback.") from e
        return {ErrorType(kind): count for kind, count in rows}

    async def soft_delete(self, record_id: int) -> bool:
        """Marks a vote as deleted, so the drift history stays intact. False if there's no such vote."""
        try:
            item = await self.session.get(FeedbackItem, record_id)
            if item is None:
                return False
            item.is_deleted = True  # type: ignore[assignment]
            await self.session.flush()
        except SQLAlchemyError as e:
            raise DatabaseError(f"Could not delete feedback {record_id}.") from e
        logger.info(f"Feedback {record_id} soft-deleted")
        return True

    async def get_feedback_by_filename(self, filename: str) -> FeedbackItem | None:
        """The latest live vote for this filename or None."""
        stmt = (
            select(FeedbackItem)
            .where(
                FeedbackItem.filename == filename,
                FeedbackItem.is_deleted.is_(False),
            )
            .order_by(FeedbackItem.created_at.desc())
            .limit(1)
        )
        try:
            return (await self.session.execute(stmt)).scalars().first()
        except SQLAlchemyError as e:
            raise DatabaseError("Could not fetch feedback by filename.") from e

    async def delete_older_than(self, cutoff: datetime) -> int:
        """
        Permanently deletes feedback rows (soft-deleted ones included) created before `cutoff`
        and returns how many went.

        A real delete, not a soft one: this is the privacy page's promise in code.
        """
        stmt = delete(FeedbackItem).where(FeedbackItem.created_at < cutoff)
        try:
            result = cast(CursorResult, await self.session.execute(stmt))
        except SQLAlchemyError as e:
            raise DatabaseError("Could not delete old feedback.") from e
        return result.rowcount or 0

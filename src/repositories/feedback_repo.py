"""
Stores user votes. Every vote is kept (soft-deleted, never erased):
docs/ENGINEERING-DECISIONS.md#every-vote-is-kept

Never commits or rolls back: whoever opened the session (the request, or a background job) does.
"""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.core.exceptions import DatabaseError
from src.infra.models.feedback_item import FeedbackItem
from src.logger import logger


class FeedbackRepository:
    """Votes in PostgreSQL, through the caller's session."""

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
        """The latest vote for this filename, or None."""
        stmt = (
            select(FeedbackItem)
            .where(FeedbackItem.filename == filename)
            .order_by(FeedbackItem.created_at.desc())
            .limit(1)
        )
        try:
            return (await self.session.execute(stmt)).scalars().first()
        except SQLAlchemyError as e:
            raise DatabaseError("Could not fetch feedback by filename.") from e

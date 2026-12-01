"""
Stores user votes. Every vote is kept (soft-deleted, never erased):
docs/ENGINEERING-DECISIONS.md#every-vote-is-kept
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.core.exceptions import DatabaseError
from src.infra.models.feedback_item import FeedbackItem
from src.logger import logger


class AbstractFeedbackRepository(ABC):
    """The interface FeedbackService relies on, so tests can swap in a fake and storage can change without touching the service."""

    @abstractmethod
    async def get_feedback_by_filename(self, filename: str) -> FeedbackItem | None:
        pass

    @abstractmethod
    async def create_feedback(
        self,
        filename: str,
        model_prediction: PredictionLabel,
        confidence: float,
        user_correction: FeedbackLabel,
        error_type: ErrorType,
        client_source: str = "API_v1",
    ) -> FeedbackItem:
        """Stores one vote and returns the saved row."""

    @abstractmethod
    async def get_recent_errors(
        self, limit: int = 100, offset: int = 0
    ) -> Sequence[FeedbackItem]:
        pass

    @abstractmethod
    async def soft_delete(self, record_id: int) -> bool:
        pass


class FeedbackRepository(AbstractFeedbackRepository):
    def __init__(self, session: AsyncSession):
        """The PostgreSQL implementation, using the request's database session."""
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
        db_item = FeedbackItem(
            filename=filename,
            model_prediction=model_prediction,
            confidence=confidence,
            user_correction=user_correction,
            error_type=error_type,
            client_source=client_source,
        )

        # flush + refresh: get the database-assigned id back without committing.
        # The commit happens once, at the end of the request (see get_db_session).
        try:
            self.session.add(db_item)
            await self.session.flush()
            await self.session.refresh(db_item)
            logger.info(
                f"Feedback saved: {filename}. Error type: {error_type.value} (ID: {db_item.id})"
            )
            return db_item
        except SQLAlchemyError as e:
            await self.session.rollback()
            logger.error(f"Error during saving the feedback: {e!s}")
            raise DatabaseError("Feedback could not be saved to the database.")

    async def get_recent_errors(
        self, limit: int = 100, offset: int = 0
    ) -> Sequence[FeedbackItem]:
        """Newest votes first, skipping deleted ones; limit/offset for paging."""
        try:
            stmt = (
                select(FeedbackItem)
                .where(FeedbackItem.is_deleted.is_(False))
                .order_by(FeedbackItem.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
            result = await self.session.execute(stmt)
            return result.scalars().all()
        except SQLAlchemyError as e:
            logger.error(f"Data reading error: {e!s}")
            raise DatabaseError("Failed to fetch recent errors.")

    async def soft_delete(self, record_id: int) -> bool:
        """Marks a vote as deleted instead of erasing it, so the history behind drift checks stays intact."""
        try:
            stmt = select(FeedbackItem).where(FeedbackItem.id == record_id)
            result = await self.session.execute(stmt)
            db_item = result.scalar_one_or_none()

            if db_item:
                db_item.is_deleted = True  # type: ignore
                await self.session.commit()
                logger.info(f"Record has been soft deleted. ID: {record_id}")
                return True
            return False
        except SQLAlchemyError as e:
            await self.session.rollback()
            logger.error(f"Soft delete error. ID: {record_id}: {e!s}")
            raise DatabaseError("Soft delete fails")

    async def get_feedback_by_filename(self, filename: str) -> FeedbackItem | None:
        """The latest vote for this filename, or None."""
        try:
            result = await self.session.execute(
                select(FeedbackItem)
                .where(FeedbackItem.filename == filename)
                .order_by(FeedbackItem.created_at.desc())
                .limit(1)
            )
            return result.scalars().first()
        except SQLAlchemyError as e:
            logger.error(f"Error fetching feedback by filename: {e}")
            raise DatabaseError("Failed to fetch feedback record")

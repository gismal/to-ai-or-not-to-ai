"""
Stores one row per prediction: the history the drift check and the review queue read from.

Like every repo here, it never commits or rolls back. Whoever opened session own the transaction (for a request, that's get_db_session)
"""

from datetime import datetime
from typing import cast

from sqlalchemy import CursorResult, delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import PredictionLabel
from src.core.exceptions import DatabaseError
from src.infra.tables.prediction_log import PredictionLog
from src.logger import logger

# The verdicts a human should look at: Everything the model was unsure about
UNCERTAIN_LABELS = [
    PredictionLabel.UNCERTAIN_LEANING_AI.value,
    PredictionLabel.UNCERTAIN_LEANING_REAL.value,
    PredictionLabel.UNCERTAIN_NEUTRAL.value,
]


class PredictionLogRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_log(
        self,
        filename: str,
        confidence: float,
        predicted_label: PredictionLabel,
        processing_time_ms: float,
        client_source: str = "API_v1",
    ) -> PredictionLog:
        """Adds one prediction log row to the session and returns it."""
        log = PredictionLog(
            filename=filename,
            confidence=confidence,
            predicted_label=predicted_label,
            processing_time_ms=processing_time_ms,
            client_source=client_source,
        )

        try:
            self.session.add(log)
            # send the INSERT now so row has its id
            await self.session.flush()
        except SQLAlchemyError as e:
            logger.error(f"Failed to log prediction for {filename}: {e}", exc_info=True)
            raise DatabaseError("Could not log the prediction") from e

        # No file in the log line
        logger.debug(f"Prediction logged: {predicted_label.value}")
        return log

    async def get(self, log_id: int) -> PredictionLog | None:
        """One prediction log by id, or None if there isn't one."""
        return await self.session.get(PredictionLog, log_id)

    async def list_uncertain(self, limit: int = 20) -> list[PredictionLog]:
        """The newest uncertain predictions that haven't been deleted"""
        stmt = (
            select(PredictionLog)
            .where(
                PredictionLog.predicted_label.in_(UNCERTAIN_LABELS),
                PredictionLog.is_deleted.is_(False),
            )
            .order_by(PredictionLog.created_at.desc())
            .limit(limit)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def delete_older_than(self, cutoff: datetime) -> int:
        """
        Permanently deletes prediction logs created before 'cutoff' and returns how many went
        For privacy reasons, it is a real delete, not a soft delete.
        Human labels on those logs go with them (ON DELETE CASCADE)
        """
        stmt = delete(PredictionLog).where(PredictionLog.created_at < cutoff)

        try:
            result = cast(CursorResult, await self.session.execute(stmt))
        except SQLAlchemyError as e:
            raise DatabaseError("Could not delete old prediction logs") from e
        return result.rowcount or 0

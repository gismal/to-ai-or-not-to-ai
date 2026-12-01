"""Stores one row per prediction: the history the drift check and the review queue read from."""

from abc import ABC, abstractmethod

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import PredictionLabel
from src.core.exceptions import DatabaseError
from src.infra.models.prediction_log import PredictionLog
from src.logger import logger


class AbstractPredictionLogRepository(ABC):
    """Writes prediction logs. Doesn't commit: the caller owns the transaction."""

    @abstractmethod
    async def create_log(
        self,
        filename: str,
        confidence: float,
        predicted_label: PredictionLabel,
        processing_time_ms: float,
        client_source: str = "API_v1",
    ) -> PredictionLog:
        pass


class PredictionLogRepository(AbstractPredictionLogRepository):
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
            # send the INSERT now (the caller commits)
            await self.session.flush()
            # reload id/created_at from the database (unused by the caller: see NOTES)
            await self.session.refresh(log)
            logger.info(f"Prediction logged: {filename} -> {predicted_label.value}")
            return log

        except SQLAlchemyError as e:
            logger.error(f"Failed to log prediction for {filename}: {e}", exc_info=True)
            raise DatabaseError

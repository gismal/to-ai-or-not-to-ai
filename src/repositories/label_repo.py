"""
Stores the labels an admin gives to uncertain predictions: the active-learning table

Never commits or rolls back. Whoever opened the session owns the transaction
"""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.enums import FeedbackLabel, PredictionLabel
from src.core.exceptions import DatabaseError, LabelExistsError
from src.infra.models.labeled_sample import LabeledSample
from src.infra.models.prediction_log import PredictionLog
from src.logger import logger


class LabelRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def exist_for(self, prediction_log_id: int) -> bool:
        """Whether this prediction already has a label"""
        found = await self.session.scalar(
            select(LabeledSample.id).where(
                LabeledSample.prediction_log_id == prediction_log_id
            )
        )
        return found is not None

    async def create(
        self, log: PredictionLog, correct_label: FeedbackLabel
    ) -> LabeledSample:
        """Adds a human label for this prediction to the session and returns it."""
        label = LabeledSample(
            prediction_log_id=log.id,
            filename=log.filename,
            original_prediction=PredictionLabel(log.predicted_label),
            correct_label=correct_label,
        )
        try:
            self.session.add(label)
            await self.session.flush()
        except IntegrityError as e:
            # Two requests passed exists_for at the same moment; the database's
            # one-label-per-prediction rule stopped the second one.
            raise LabelExistsError(
                f"Prediction log {log.id} is already labelled"
            ) from e
        except SQLAlchemyError as e:
            logger.error("Failed to save a label", exc_info=True)
            raise DatabaseError("Could not save the label") from e
        return label

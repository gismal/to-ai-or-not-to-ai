"""
Turns a user's vote into error type and stores
Voting is purely optional, so the votes show how happy the voters are, not how accurate the model is.
"""

from typing import Protocol

from src.core.enums import ErrorType, FeedbackLabel, PredictionLabel
from src.infra.tables.feedback_item import FeedbackItem
from src.logger import logger
from src.schemas.feedback import FeedbackCreateRequest


class FeedbackStore(Protocol):
    """What FeedbackService needs: somewhere to save a vote. FeedbackRepository fits, and so can a test fake."""

    async def create_feedback(
        self,
        filename: str,
        model_prediction: PredictionLabel,
        confidence: float,
        user_correction: FeedbackLabel,
        error_type: ErrorType,
        client_source: str = "API_v1",
    ) -> FeedbackItem: ...


class FeedbackService:
    """
    Saves user votes, each tagged with what kind of mistake (if any) it reports
    """

    def __init__(self, repo: FeedbackStore) -> None:
        self.repo = repo

    async def register_feedback(self, payload: FeedbackCreateRequest) -> None:
        """
        Classifies the vote and saves it.If saving fails, it logs and re-raises,
        so the API answers 500 instead of pretending the vote was saved.
        """
        try:
            error_type = classify_error(
                model_prediction=payload.model_prediction,
                user_correction=payload.user_correction,
            )
            await self.repo.create_feedback(
                filename=payload.filename,
                model_prediction=payload.model_prediction,
                confidence=payload.confidence,
                user_correction=payload.user_correction,
                error_type=error_type,
                client_source=payload.client_source,
            )
        except Exception as e:
            logger.error(f"Failed to save feedback: {e}", exc_info=True)
            raise


def classify_error(
    model_prediction: PredictionLabel, user_correction: FeedbackLabel
) -> ErrorType:
    """
    Compares the model prediction to user correction

    UNKNOWN: a "not sure" vote; it never counts toward drift
    CORRECT: model and user agree
    UNCERTAIN_FAIL: model was uncertain, user had a clear answer
    FALSE_POSITIVE: model said AI, user says human made
    FALSE_NEGATIVE: model said REAL, user says AI generated
    """
    if user_correction == FeedbackLabel.UNKNOWN:
        return ErrorType.UNKNOWN

    pred = model_prediction.value
    truth = user_correction.value

    if pred == truth:
        return ErrorType.CORRECT

    if "UNCERTAIN" in pred:
        return ErrorType.UNCERTAIN_FAIL

    if pred == "AI_GENERATED" and truth == "REAL":
        return ErrorType.FALSE_POSITIVE

    if pred == "REAL" and truth == "AI_GENERATED":
        return ErrorType.FALSE_NEGATIVE

    # safety net: only reachable if a new label is ever added
    return ErrorType.UNCERTAIN_FAIL

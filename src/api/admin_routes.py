"""
Defines admin domain. Does:
    drift monitoring (alerts a human, never retrains),
    active learning (the review queue)
"""

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import (
    get_drift_service,
    get_label_repository,
    get_prediction_log_repository,
    verify_api_key,
)
from src.core.enums import PredictionLabel
from src.core.exceptions import LabelExistsError
from src.logger import logger
from src.repositories.label_repo import LabelRepository
from src.repositories.prediction_log_repo import PredictionLogRepository
from src.schemas.label import LabelRequest, LabelResponse, UncertainPrediction
from src.services.drift_service import DriftService

admin_router = APIRouter(
    prefix="/v1/admin", tags=["Admin"], dependencies=[Depends(verify_api_key)]
)


@admin_router.post(
    "/check-drift",
    status_code=status.HTTP_200_OK,
    summary=" Check model drift and report it for a manual retraining",
)
async def check_drift(drift_service: DriftService = Depends(get_drift_service)):
    """
    Checks for model drift and reports it for a manual retraining.
    """
    return await drift_service.check_drift()


@admin_router.get(
    "/uncertain",
    response_model=list[UncertainPrediction],
    status_code=status.HTTP_200_OK,
    summary="List recent uncertain predictions awaiting human review",
)
async def list_uncertain(
    limit: int = 20,
    logs: PredictionLogRepository = Depends(get_prediction_log_repository),
):
    """
    Lists the uncertain predictions awaiting human review, up to the specified limit.
    """
    rows = await logs.list_uncertain(limit)

    return [
        UncertainPrediction(
            id=int(row.id),
            filename=str(row.filename),
            confidence=float(row.confidence),
            predicted_label=PredictionLabel(row.predicted_label),
            processing_time_ms=float(row.processing_time_ms or 0),
            created_at=row.created_at.isoformat(),
        )
        for row in rows
    ]


@admin_router.post(
    "/label",
    response_model=LabelResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a human-verified label for an uncertain prediction",
    responses={
        404: {"description": "No prediction log with this id"},
        409: {"description": "This prediction already has a label"},
    },
)
async def submit_label(
    payload: LabelRequest,
    logs: PredictionLogRepository = Depends(get_prediction_log_repository),
    labels: LabelRepository = Depends(get_label_repository),
):
    """
    Submits a human-verified label for an uncertain prediction.
    """
    log_id = payload.prediction_log_id
    already_labelled = HTTPException(
        status_code=409, detail=f"Prediction log {log_id} is already labelled."
    )

    log_row = await logs.get(log_id)
    if log_row is None:
        raise HTTPException(
            status_code=404, detail=f"Prediction log {log_id} not found"
        )
    if await labels.exist_for(log_id):
        raise already_labelled

    try:
        await labels.create(log_row, payload.correct_label)
    except LabelExistsError:
        # Lost a race with another request. Raising lets get_db_session roll back.
        raise already_labelled from None

    logger.info(f"Label saved: log {log_id} → {payload.correct_label.value}")
    return LabelResponse(
        prediction_log_id=log_id,
        correct_label=payload.correct_label,
        original_prediction=PredictionLabel(log_row.predicted_label),
    )

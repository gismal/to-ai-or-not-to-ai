"""
Inference endpoints (/predict, /predict-batch, /explain) and the shared upload validation.
All need an API key; the demo key has its own limits.
"""

import asyncio
import io
import time
from pathlib import PurePosixPath
from typing import Any

import magic
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

from src.api.deps import (
    get_explainability_service,
    get_inference_service,
    verify_public_key,
)
from src.api.rate_limits import charge_demo, demo_limit
from src.config import settings
from src.core.exceptions import InvalidImageFormatError
from src.infra.database import AsyncSessionLocal
from src.infra.limiter import limiter
from src.infra.model_info import current_model_info
from src.logger import logger
from src.ml.explainer import ExplainabilityService
from src.repositories.prediction_log_repo import PredictionLogRepository
from src.schemas.batch import BatchPredictionResponse
from src.schemas.explain import ExplainResponse
from src.schemas.predict import PredictionResponse
from src.services.inference_service import InferenceService

# every route here needs a valid key; the demo key also gets its own per-key limit
router = APIRouter(
    prefix="/v1/inference",
    tags=["Inference"],
    dependencies=[Depends(verify_public_key), Depends(demo_limit("inference"))],
)


def _with_model_version(result: Any, request: Request) -> Any:
    """
    Adds the serving model's version to a prediction.
    Why: docs/ENGINEERING-DECISIONS.md#every-answer-says-which-model-gave-it

    Returns:
        The same kind it was given: a dict or a response model.
    """
    version = current_model_info(request).version
    if isinstance(result, dict):
        return {**result, "model_version": version}
    return result.model_copy(update={"model_version": version})


# -- Predict --------------------------------------------------------
async def _log_prediction(**fields: Any) -> None:
    """
    Writes one prediction log row after the response has been sent.

    Uses its own database session, because the request's session is already closed
    when background tasks run. Never raises: a failed log write must not break an answer.
    Why? more details: docs/ENGINEERING-DECISIONS.md#logging-never-blocks-or-breaks-an-answer

    Args:
        **fields: The fields to write to the prediction log, including:
            filename: safe sanitized filename
            confidence: float
            predicted_label: str
            processing_time_ms: float
    """
    try:
        async with AsyncSessionLocal() as session:
            await PredictionLogRepository(session).create_log(**fields)
            await session.commit()
    except Exception as e:
        logger.error(f"Could not write the prediction log: {e}", exc_info=True)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify image origin",
    responses={
        200: {
            "description": "Truth will come to light. — The Merchant of Venice, II.ii"
        },
        400: {"description": "The mirror is cracked; these pixels yield no truth."},
        401: {"description": "All is not well; I doubt some foul play. — Hamlet, I.ii"},
        413: {
            "description": "What a piece of work is a man... yet what is this quintessence of dust? — Hamlet, II.ii"
        },
        429: {"description": "Brevity is the soul of wit. — Hamlet, II.ii"},
        500: {
            "description": "Something is rotten in the state of Denmark. — Hamlet, I.iv"
        },
        503: {
            "description": "The course of true inference never did run smooth. — adapted, A Midsummer Night's Dream"
        },
    },
    description="Validates the image and returns a verdict",
)
@limiter.limit(lambda: settings.PREDICT_RATE_LIMIT)
async def predict_image(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    service: InferenceService = Depends(get_inference_service),
):
    """
    Validates the upload, gets the verdict from InferenceService, and logs it in the background so the answer isn't kept waiting.

    Returns:
        PredictionResponse: The prediction result with model version and processing time.
    """
    content_bytes, safe_filename = await _read_and_validate(request, file)
    result = await service.predict(content_bytes, safe_filename)

    background_tasks.add_task(
        _log_prediction,
        filename=safe_filename,
        confidence=result.confidence,
        predicted_label=result.prediction,
        processing_time_ms=result.processing_time_ms,
    )
    return _with_model_version(result, request)


# -- Predict Batch --------------------------------------------------------
@router.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify multiple images in one request",
)
async def predict_batch(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    service: InferenceService = Depends(get_inference_service),
    api_key: str = Depends(verify_public_key),
):
    """
    Processes a batch of image files concurrently, validating each and executing ONNX inference.
    Similar to /predict, but handles multiple files in one request.

    Returns:
        BatchPredictionResponse: The batch prediction results with counts of successful and failed predictions.
    """

    # over the limit: score the first MAX_BATCH_SIZE images instead of rejecting the whole batch
    if len(files) > settings.MAX_BATCH_SIZE:
        files = files[: settings.MAX_BATCH_SIZE]

    # The demo budget counts images, not requests. The router already counted this request once, so the rest of
    # the batch costs len(files) - 1 more.
    await charge_demo(request, api_key, "inference", cost=len(files) - 1)

    async def process_one(f: UploadFile) -> dict:
        """
        Processing one file. Validates, gets predictions and logs the result.
        """
        try:
            content_bytes, safe_name = await _read_and_validate(request, f)
            result = await service.predict(content_bytes, safe_name)
            data: dict = result.model_dump()
            background_tasks.add_task(
                _log_prediction,
                filename=safe_name,
                confidence=data["confidence"],
                predicted_label=data["prediction"],
                processing_time_ms=data["processing_time_ms"],
            )
            return _with_model_version(data, request)
        except HTTPException as exc:
            logger.warning(f"Batch item validation failed ({f.filename}): {exc.detail}")
            return {
                "filename": f.filename,
                "error": str(exc.detail),
                "status": "FAILED",
            }
        except InvalidImageFormatError as exc:
            logger.warning(f"Batch item format failed ({f.filename}): {exc}")
            return {"filename": f.filename, "error": str(exc), "status": "FAILED"}
        except Exception as exc:
            logger.error(
                f"Batch item failed unexpectedly ({f.filename}): {exc}", exc_info=True
            )
            return {
                "filename": f.filename,
                "error": "This image can't be processed",
                "status": "FAILED",
            }

    # Process all files concurrently and gather results
    results = await asyncio.gather(*[process_one(f) for f in files])
    # one bad file doesn't fail the batch: it comes back as a FAILED item
    successful = sum(1 for r in results if r.get("status") != "FAILED")

    return BatchPredictionResponse(
        predictions=list(results),
        total=len(results),
        successful=successful,
        failed=len(results) - successful,
    )


# -- Explain --------------------------------------------------------
@router.post(
    "/explain",
    response_model=ExplainResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify image and return GradCAM heatmap",
    # its own tighter demo budget on top of the shared inference
    dependencies=[Depends(demo_limit("explain", settings.DEMO_EXPLAIN_PER_MIN))],
    description=(
        "Runs the full inference pipeline and generates a GradCAM heatmap "
        "showing which regions influenced the decision. "
        "Slower than /predict (~300-500ms) due to gradient computation."
    ),
    responses={
        200: {"description": "Prediction + heatmap returned successfully"},
        400: {"description": "Unsupported image format"},
        401: {"description": "Invalid or missing API key"},
        413: {"description": "File exceeds size limit"},
        429: {"description": "Demo rate limit reached"},
        500: {"description": "GradCAM or model failure"},
    },
)
async def explain_image(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    service: InferenceService = Depends(get_inference_service),
    explainer: ExplainabilityService = Depends(get_explainability_service),
):
    """
    The verdict plus a GradCAM heatmap of where the model looked.

    The verdict takes the same path as /predict (cache, metrics, familiarity), so both modes
    always agree; the heatmap is drawn fresh every time. Slower than /predict.
    """
    start = time.perf_counter()
    content_bytes, safe_filename = await _read_and_validate(request, file)
    verdict = await service.predict(
        content_bytes, safe_filename
    )  # same path as /predict
    heatmap = await explainer.explain(
        content_bytes, safe_filename
    )  # always drawn fresh

    result = {
        **verdict.model_dump(),
        "heatmap_base64": heatmap,
        # the whole request, verdict and heatmap together
        "processing_time_ms": round((time.perf_counter() - start) * 1000, 2),
        # the heatmap is always drawn fresh, even if the verdict came from the cache
        "cached": False,
    }

    background_tasks.add_task(
        _log_prediction,
        filename=safe_filename,
        confidence=verdict.confidence,
        predicted_label=verdict.prediction,
        processing_time_ms=result["processing_time_ms"],
    )
    return _with_model_version(result, request)


# -- Shared validation helper ------------------------------------------------------
async def _read_and_validate(
    request: Request,
    file: UploadFile,
) -> tuple[bytes, str]:
    """
    Single validation gate for every image endpoint.
    1. Reads at most MAX_UPLOAD_SIZE_MB + 1 bytes: a huge upload is rejected (413) without loading it all
    2. Checks the real file type from its bytes (python magic) because names and headers can mislead
    3. Rejects images smaller than MIN_IMAGE_DIMENSION in either width or height, because they are too small to judge reliably
    and images over MAX_IMAGE_PIXELS because decoding them could exhaust the server's memory. No pixel is decoded yet.
    4. Strips any path from the filename, so names like "../../x.png" are harmless. Returns a sanitized name

    Returns:
        tuple[bytes, str]: The image bytes and a safe sanitized filename.

    Raises:
        HTTPException: 413 if the file is too large
        InvalidImageFormatError: if the file is not a JPEG or PNG, or is too small or too large (answered with 400)
    """
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    # never read more than the limit allows
    content_bytes = await file.read(max_bytes + 1)
    if len(content_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max {settings.MAX_UPLOAD_SIZE_MB} MB allowed.",
        )

    mime = magic.from_buffer(content_bytes[:2048], mime=True)
    if mime not in ("image/jpeg", "image/png"):
        raise InvalidImageFormatError(
            f"Unsupported file type: {mime}. Only JPEG and PNG accepted."
        )

    try:
        with PILImage.open(io.BytesIO(content_bytes)) as img:
            w, h = img.size  # read from the header, nothing decoded yet
    except (PILImage.DecompressionBombError, UnidentifiedImageError, OSError) as e:
        # Right signature, unreadable content (or a size Pillow itself refuses)
        raise InvalidImageFormatError("The image could not be read.") from e

    if min(w, h) < settings.MIN_IMAGE_DIMENSION:
        raise InvalidImageFormatError(
            f"Image too small ({w}x{h}px). Minimum is {settings.MIN_IMAGE_DIMENSION}px."
        )
    if w * h > settings.MAX_IMAGE_PIXELS:
        raise InvalidImageFormatError(
            f"Image too large ({w}x{h}px). "
            f"Maximum is {settings.MAX_IMAGE_PIXELS // 1_000_000} megapixels: please resize it."
        )

    safe_filename = PurePosixPath(file.filename or "unnamed").name
    return content_bytes, safe_filename

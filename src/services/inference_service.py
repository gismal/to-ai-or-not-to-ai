"""
Organizes the inference pipeline: cache -> ONNX -> classify -> cache
Wraps the ONNX engine with the cache, the five-zone verdict, the familiarirt check and metrics.
For more details, see docs/ENGINEERING-DECISIONS.md#the-inference-pipeline-design
"""

import asyncio
import io
import time

from src.core.enums import InferenceStatus, PredictionLabel
from src.core.exceptions import ModelInferenceError
from src.infra.metrics import CACHE_COUNTER, FAMILIARITY_COUNTER, INFERENCE_HISTOGRAM
from src.ml.familiarity import FamiliarityCheck
from src.ml.predictor import ONNXPredictor
from src.schemas.predict import PredictionResponse
from src.services.cache_service import CacheService


class InferenceService:
    """
    Prediction process for a single image.
    """

    def __init__(
        self,
        predictor: ONNXPredictor,
        cache: CacheService,
        threshold: float,
        gray_area_margin: float = 0.35,
        familiarity: FamiliarityCheck | None = None,
        enforce_familiarity: bool = False,
    ) -> None:
        """
        Initializes the inference service with its dependencies

        Args:
            predictor: The loaded ONNX engine.
            cache: Prediction cache, or None to run without Redis.
            threshold: P(AI) at or above which the verdict is AI_GENERATED (0.75 on Render).
            gray_area_margin: How far below the threshold the uncertain zone reaches;
                at or below threshold - margin the verdict is REAL (0.40 on Render).
            familiarity (FamiliarityCheck | None): Measures how far an image is from
                the training data. None means the check is off.
            enforce_familiarity (bool): If True, unfamiliar images lose their definite
                verdict. If False (shadow mode), they're only counted in the metrics.
        """
        self.predictor = predictor
        self.threshold = threshold
        self.cache = cache
        self.lower_bound = threshold - gray_area_margin
        self.one_third = gray_area_margin / 3
        self.familiarity = familiarity
        self.enforce_familiarity = enforce_familiarity

    def _decide_class(self, confidence: float) -> PredictionLabel:
        """
        Turns P(AI) into one of five verdicts, so a score near a line never becomes a confident answer.
        There are five zones, designated by the threshold and lower_bound, with a gray area in between.
        Why five: docs/ENGINEERING-DECISIONS.md#five-verdicts-instead-of-two

        Zones (⅓ = gray_area_margin / 3; the edges count as definite):
          [0.00, lower_bound]           → REAL
          (lower_bound, lower_bound+⅓]  → UNCERTAIN_LEANING_REAL
          (lower_bound+⅓, threshold-⅓)  → UNCERTAIN_NEUTRAL
          [threshold-⅓, threshold)      → UNCERTAIN_LEANING_AI
          [threshold, 1.00]             → AI_GENERATED

        Even the UNCERTAIN zones has 3  sub-zones for a more granular analysis of the model's confidence.
        """
        # definite verdicts
        if confidence >= self.threshold:
            return PredictionLabel.AI_GENERATED
        if confidence <= self.lower_bound:
            return PredictionLabel.REAL

        # uncertain: which way does it lean? The gray area is divided into three sub-zones, each ⅓ of the gray area width.
        if confidence >= (self.threshold - self.one_third):
            return PredictionLabel.UNCERTAIN_LEANING_AI
        if confidence <= (self.lower_bound + self.one_third):
            return PredictionLabel.UNCERTAIN_LEANING_REAL
        return PredictionLabel.UNCERTAIN_NEUTRAL

    # -- Prediction -------------------------
    async def predict(
        self,
        content_bytes: bytes,
        filename: str,
    ) -> PredictionResponse:
        """
        Full prediction pipeline: cache -> ONNX -> classify -> cache
        If cache hits, the ONNX and classify steps are skipped. Also skips the metrics' familiarity count (unique images only)
        If cache misses, the result is stored in cache for future requests.

        Args:
            content_bytes: Raw, validated image bytes
            filename: safe sanitized filename

        Returns:
            PredictionResponse: Response dict matching PredictionResponse schema

        Raises:
            ModelInferenceError: If ONNX runtime fails
        """
        start = time.time()

        # -- 1. Cache lookup ---------------------
        cached = None
        if self.cache is not None:
            cached = await self.cache.get(content_bytes)

        if cached:
            # The cached entry holds the first upload's name and timing: replace them with this request's.
            # Storytime: docs/ENGINEERING-DECISIONS.md#the-cache-that-never-cached-my-favourite-one
            CACHE_COUNTER.labels(result="hit").inc()
            elapsed_ms = round((time.time() - start) * 1000, 2)
            return PredictionResponse(
                **{
                    **cached,
                    "filename": filename,
                    "processing_time_ms": elapsed_ms,
                    "cached": True,
                }
            )

        CACHE_COUNTER.labels(result="miss").inc()
        # -- 2. ONNX ------------------------------
        inference_start = time.time()

        file_stream = io.BytesIO(content_bytes)
        # ONNX is CPU work: run it in a thread so the event loop keeps serving other requests
        result = await asyncio.to_thread(self.predictor.predict, file_stream, filename)
        INFERENCE_HISTOGRAM.observe(time.time() - inference_start)

        if result.status == InferenceStatus.FAILED:
            raise ModelInferenceError(str(result.error))

        # -- 3. Classify ------------------------
        safe_confidence = float(
            result.confidence
        )  # numpy float → plain float for JSON and Pydantic

        prediction = self._decide_class(safe_confidence)

        # Familiarity: always measured and counted; only changes the verdict when enforced.
        # Shadow mode by default: docs/ENGINEERING-DECISIONS.md#a-familiarity-check-that-ships-switched-off
        familiar = None
        features = getattr(result, "features", None)
        if self.familiarity is not None and features is not None:
            looks_familiar = not self.familiarity.is_unfamiliar(features)
            FAMILIARITY_COUNTER.labels(
                result="familiar" if looks_familiar else "unfamiliar"
            ).inc()
            if self.enforce_familiarity:
                familiar = looks_familiar
                if not looks_familiar:
                    if prediction == PredictionLabel.AI_GENERATED:
                        prediction = PredictionLabel.UNCERTAIN_LEANING_AI
                    elif prediction == PredictionLabel.REAL:
                        prediction = PredictionLabel.UNCERTAIN_LEANING_REAL
        # -- 4. Build response --------------------
        response = {
            "filename": filename,
            "confidence": safe_confidence,
            "prediction": prediction,
            "status": InferenceStatus.SUCCESS,
            "familiar": familiar,
            "processing_time_ms": round((time.time() - start) * 1000, 2),
            "cached": False,
        }

        # -- 5. Cache the result ------------------------
        if self.cache is not None:
            await self.cache.set(content_bytes, response)

        return PredictionResponse(**response)  # type: ignore

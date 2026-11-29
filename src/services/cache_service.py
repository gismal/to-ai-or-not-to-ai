"""
Caches model predictions in Redis, so a repeated image doesn't run through the model again.
Design: docs/ENGINEERING-DECISIONS.md#the-cache-is-keyed-by-what-the-image-looks-like-and-which-model-saw-it
"""

import json

import redis.asyncio as aioredis

from src.core.enums import PredictionLabel
from src.logger import logger
from src.utils import generate_phash


class CacheService:
    """
    Keys are the image's perceptual hash plus the model version, so a re-saved copy still hits
    and a new model never reuses old answers. Fails open: any Redis error means "analyse again".
    """

    CACHE_TTL = 86_400  # 24 h
    KEY_PREFIX = "prediction"  # keys look like prediction:{model_version}:{phash}

    def __init__(
        self, redis_client: aioredis.Redis, model_version: str = "unknown"
    ) -> None:
        """
        Args:
            redis_client: Async Redis connection
            model_version: Part of every key, so a new model never serves an old model's answers
        """
        self._redis = redis_client
        self._prefix = f"{self.KEY_PREFIX}:{model_version}"

    # -- Private -----------------------
    def _make_key(self, image_bytes: bytes) -> str | None:
        """
        Stores a fresh prediction under the image's key for CACHE_TTL seconds. Never raises.
        Why phash? See details in ENGINEERING-DECISIONS.md
        """
        img_hash = generate_phash(image_bytes)
        return f"{self._prefix}:{img_hash}" if img_hash else None

    # --- Public API -------------
    async def get(self, image_bytes: bytes) -> dict | None:
        """
        The cached prediction, or None on a miss or any error.
        """
        if self._redis is None:
            return None
        key = self._make_key(image_bytes)
        if not key:
            return None

        try:
            raw = await self._redis.get(key)
            if not raw:
                return None

            result = json.loads(raw)
            # Redis stores the label as a plain string; turn it back into the enum, a PredictionLabel
            result["prediction"] = PredictionLabel(result["prediction"])
            logger.info(f"Cache hit: {key}")
            return result

        except Exception as e:
            logger.warning(f"Cache read failed for {key}: {e}")
            return None

    async def set(self, image_bytes: bytes, result: dict) -> None:
        """Stores a fresh prediction under the image's key for CACHE_TTL seconds. Never raises."""
        if self._redis is None:
            return
        key = self._make_key(image_bytes)
        if not key:
            return

        try:
            # don't change the caller's dict
            payload = result.copy()

            # JSON can't store an enum so convert it to a string before caching
            if isinstance(payload.get("prediction"), PredictionLabel):
                payload["prediction"] = payload["prediction"].value

            await self._redis.setex(key, self.CACHE_TTL, json.dumps(payload))
            logger.info(f"Cache set: {key} (TTL: {self.CACHE_TTL}s)")

        except Exception as e:
            logger.warning(f"Cache write failed for {key}: {e}")

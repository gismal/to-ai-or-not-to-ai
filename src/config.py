"""
Every setting comes from environment variables (.env locally, the Render dashboard in production).
"""

import os

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Authentication
    API_KEY: SecretStr
    DEMO_API_KEY: str = "demo-public"

    # Demo limit per IP for demo key. Images per minute
    DEMO_RATE_LIMIT_PER_MIN: int = 20
    # /explain runs GradCAM on torch: several times the work of /predict, so the demo gets less of it.
    # It still counts against the 20 above as well.
    DEMO_EXPLAIN_PER_MIN: int = 10

    # Per IP on /predict endpoint only
    PREDICT_RATE_LIMIT: str = "5/seconds"

    # The verdict lines: AI at ≥ 0.75, real at ≤ 0.40 (threshold − margin); in between is uncertain.
    # Kept wide on purpose: docs/ENGINEERING-DECISIONS.md#keeping-the-uncertain-zone-even-when-the-numbers-said-to-drop-it
    MODEL_THRESHOLD: float = 0.75
    GRAY_AREA_MARGIN: float = 0.35

    # Drift settings
    DRIFT_THRESHOLD: float = 0.15
    DRIFT_MIN_SAMPLES: int = 30
    # For privacy purposes all the prediction logs and feedbacks older than 90 days are deleted every night
    LOG_RETENTION_DAYS: int = 90

    # False: It's in shadow mode
    FAMILIARITY_ENFORCE: bool = False

    # Upload limits
    MAX_UPLOAD_SIZE_MB: int = 10
    MAX_BATCH_SIZE: int = 10
    # the model was trained on images at least 128 px on each side
    MIN_IMAGE_DIMENSION: int = 128
    MAX_IMAGE_PIXELS: int = 25_000_000  # Why 25 million? It's 25 megapixels. A phone photo is about 12 MP, so real photos pass easily.

    # Infrastructure
    DATABASE_URL: str
    REDIS_URL: str = "none"

    # True: logs also go to logs/app.log, and every SQL query is printed (local debugging only).
    DEBUG: bool = False

    # Security
    # Render sets this to the site's own address
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:8000",
        "http://localhost:3000",
    ]

    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_thresholds(self) -> "Settings":
        """
        Refuses a margin as large as the threshold: the REAL zone (≤ threshold - margin) would be empty.
        """

        if self.GRAY_AREA_MARGIN >= self.MODEL_THRESHOLD:
            raise ValueError(
                f"GRAY_AREA_MARGIN ({self.GRAY_AREA_MARGIN}) must be "
                f"smaller than MODEL_THRESHOLD ({self.MODEL_THRESHOLD})"
            )
        return self


settings = Settings()  # type: ignore[call-arg]

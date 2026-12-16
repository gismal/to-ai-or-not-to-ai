"""
The core of the application. Responsible from:
    1. startup wiring,
    2. routers,
    3. middleware,
    4. error handlers
    5. static frontend
"""

import asyncio
import re
import uuid
from contextlib import asynccontextmanager

import redis.exceptions
from arq import create_pool
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from src.api.admin_routes import admin_router
from src.api.feedback_routes import feedback_router
from src.api.health_routes import health_router
from src.api.inference_routes import router as inference_router
from src.config import settings
from src.core.exceptions import (
    DatabaseError,
    InvalidImageFormatError,
    ModelInferenceError,
)
from src.infra.limiter import limiter
from src.infra.model_info import read_model_info
from src.infra.redis_client import create_cache_client
from src.logger import logger, request_id_ctx
from src.ml.explainer import ExplainabilityService
from src.ml.familiarity import FamiliarityCheck
from src.ml.predictor import ONNXPredictor
from src.services.cache_service import CacheService
from src.services.inference_service import InferenceService
from src.worker.tasks import WorkerSettings, purge_old_logs


async def purge_logs_daily() -> None:
    """
    Deletes logs older than LOG_RETENTION_DAYS now, then once a day while the API runs
    Render's free plan runs only this web service, not the ARQ worker, so the API keeps the
    privacy page's promise itself. A free instance sleeps when idle and runs this again on
    every wake-up. Where the worker does run (docker compose), its 03:00 cron does the same.
    """
    while True:
        try:
            await purge_old_logs({})
        except Exception:
            logger.warning("Log retention didn't run this time", exc_info=True)
        await asyncio.sleep(24 * 60 * 60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup:
      1. Model info: read the serving model's version from models/metadata.json
      2. ARQ pool: Redis job queue and pHash cache, keyed by model version (same Redis)
      3. ONNX predictor + familiarity check
      4. InferenceService (receives cache, not arq_pool)
      5. ExplainabilityService
      6. Log retention: a background task, now and daily. Cleanup in 90 days.

    Shutdown:
        Stop retention task, close both Redis clients

    Redis is a nice-to-have: without it we lose the cache and the job queue, not the verdicts,
    so the app starts anyway. The model is not: no model, no show, so startup stops right here.
    """
    logger.info("Starting up API, loading ONNX model")
    app.state.model_info = read_model_info()
    logger.info(
        f"Serving model {app.state.model_info.version} "
        f"(trained {app.state.model_info.trained_at or 'unknown'})"
    )

    try:
        redis_url = settings.REDIS_URL

        if redis_url and redis_url != "none":
            # -- Redis: job queue -------------
            app.state.arq_pool = await create_pool(WorkerSettings.redis_settings)

            # -- Redis: cache --------------
            # a second Redis client for the cache, so cache calls don't share the job queue's connection
            app.state.cache_client = await create_cache_client()
            app.state.cache_service = CacheService(
                redis_client=app.state.cache_client,
                model_version=app.state.model_info.version,
            )
            logger.info("Redis connected")
        else:
            app.state.arq_pool = None
            app.state.cache_service = None

    except (
        redis.exceptions.ConnectionError,
        redis.exceptions.TimeoutError,
    ) as redis_exc:
        logger.warning(f"Redis unavailable ({redis_exc}) - caching disabled")
        app.state.arq_pool = None
        app.state.cache_service = None

    try:
        # -- ONNX Inference -----------------------
        logger.info("Loading AI models")
        predictor = ONNXPredictor()

        # -- Familiarity check (optional: verdicts aren't downgraded without it) --
        familiarity = FamiliarityCheck.load()
        logger.info(
            "Familiarity check loaded"
            if familiarity
            else "Familiarity check not found; verdicts won't be downgraded"
        )

        app.state.inference_service = InferenceService(
            predictor=predictor,
            cache=app.state.cache_service,
            threshold=settings.MODEL_THRESHOLD,
            gray_area_margin=settings.GRAY_AREA_MARGIN,
            familiarity=familiarity,
            enforce_familiarity=settings.FAMILIARITY_ENFORCE,
        )

        # -- GradCAM explainability --------------------------
        app.state.explainability_service = ExplainabilityService(
            checkpoint_path="models/best_checkpoint.pt",
            num_classes=2,
        )
        logger.info("All services ready")

        # -- Log retention (background, never blocks startup) --------
        app.state.retention_task = asyncio.create_task(purge_logs_daily())
    except Exception as e:
        logger.critical(f"Startup failed, can't load model: {e}", exc_info=True)
        raise

    yield

    logger.info("Shutting down")
    app.state.retention_task.cancel()
    if app.state.arq_pool:
        await app.state.arq_pool.aclose()
    if hasattr(app.state, "cache_client") and app.state.cache_client:
        await app.state.cache_client.aclose()


app = FastAPI(title="To AI or Not to AI", version="1.0.0", lifespan=lifespan)

# Routers: inference, health (public), feedback, admin (admin key only)
app.include_router(inference_router)
app.include_router(health_router)
app.include_router(feedback_router)
app.include_router(admin_router)


@app.get("/privacy", include_in_schema=False)
async def privacy():
    """The privacy policy page (linked from the extension's store listing)."""
    return FileResponse("frontend/privacy.html")


# list of the allowed characters
_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """
    Every request gets an ID or keeps the caller's X-Request-ID. That will be added to every log line,
    so one request can be traced end to end
    """
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if _REQUEST_ID.fullmatch(incoming) else str(uuid.uuid4())
    token = request_id_ctx.set(request_id)
    try:
        response = await call_next(request)
    finally:
        # undo if fails. next requests must not inherit this ID
        request_id_ctx.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response


# /metrics for Prometheus. Public for now: see NOTES
Instrumentator().instrument(app).expose(app, include_in_schema=False)

app.state.limiter = limiter
# slowapi's handler is typed for RateLimitExceeded only; Starlette expects a handler for any Exception.
# It works at runtime, so the narrow ignore stays.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

# Only our own site may call the API from a browser; no cookies (allow_credentials=False),
# and only the two methods the API uses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Domain errors become clear status codes (400, 500); the global handler answers anything
# unexpected with a generic message, so internals and stack traces never reach the client.
@app.exception_handler(InvalidImageFormatError)
async def invalid_image_handler(request: Request, exc: InvalidImageFormatError):
    """Handles unsupported file format errors globally"""
    return JSONResponse(status_code=400, content={"detail": f"{exc!s}"})


@app.exception_handler(ModelInferenceError)
async def model_error_handler(request: Request, exc: ModelInferenceError):
    """The model failed: the details go to the log, the client gets a plain message."""
    logger.error(f"Model Inference Error: {exc}", exc_info=exc)
    return JSONResponse(
        status_code=500, content={"detail": "The model could not process this image."}
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Bad request data: 422 with the field errors
    """
    logger.warning(f"Invalid data entry: {exc.errors()} - Endpoint: {request.url.path}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "detail": "Invalid request data submitted",
            "errors": exc.errors(),
        },
    )


@app.exception_handler(DatabaseError)
async def database_error_handler(request: Request, exc: DatabaseError):
    """
    Database errors: 500 with a generic message
    """
    logger.error(f"Database error: {exc} — Endpoint: {request.url.path}", exc_info=exc)
    return JSONResponse(
        status_code=500, content={"detail": "A database error occurred."}
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Anything unexpected: 500 with generic message; the details go to the log only
    """
    logger.error(
        f"Unexpected system error: {exc!s} - Endpoint: {request.url.path}", exc_info=exc
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Unexpected error occurred"},
    )


# The website's files (portrait, samples, og.png) under /static; the page itself is served at /.
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/", include_in_schema=False)
async def serve_playground():
    """
    Brings the frontend's index.html to the root URL that the extension opens in a browser.
    """
    return FileResponse("frontend/index.html")

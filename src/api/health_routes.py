"""
Health check on liveness and readiness: is the model loaded, and are the database and Redis reachable?
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_db_session
from src.infra.model_info import current_model_info
from src.logger import logger

health_router = APIRouter(tags=["System"])


@health_router.get(
    "/health",
    dependencies=[],  # no API key: Render's health check and the website's wake-up ping call this
    status_code=status.HTTP_200_OK,
    summary="System Health Check",
)
async def health_check(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Checks three things:
    1. Model: the ONNX predictor loaded at startup.
    2. Database: a `SELECT 1` succeeds.
    3. Redis: the job queue's connection was created at startup.

    Returns:
        {"status": "healthy", "checks": {...}, "model": {version, trained_at}}

    Raises:
        HTTPException: 503 with {"status": "degraded", "checks": {...}}, so you can see which part failed.
    """
    inference_service = request.app.state.inference_service
    is_model_loaded = (
        inference_service is not None and inference_service.predictor is not None
    )

    db_ok = False
    try:
        await session.execute(text("SELECT 1"))
        db_ok = True
    except SQLAlchemyError as db_exc:
        logger.error(f"Database health check failed: {db_exc}", exc_info=True)
    except Exception as e:
        logger.error(f"Database failed: {e}", exc_info=True)

    # the job queue's pool (not the cache), created at startup if Redis was reachable
    redis_ok = (
        hasattr(request.app.state, "arq_pool")
        and request.app.state.arq_pool is not None
    )

    checks = {"model": is_model_loaded, "database": db_ok, "redis": redis_ok}

    # any failed check raises 503 "degraded": Render and uptime monitors treat non-2xx (anything that isn't a success) as unhealthy
    if not all(checks.values()):
        raise HTTPException(
            status_code=503,
            detail={"status": "degraded", "checks": checks},
        )

    return {
        "status": "healthy",
        "checks": checks,
        "model": current_model_info(request).as_dict(),
    }

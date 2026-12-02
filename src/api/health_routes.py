"""
Health check on liveness and readiness: is the model loaded, and are the database and Redis reachable?
"""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_db_session
from src.infra.model_info import current_model_info
from src.logger import logger

health_router = APIRouter(tags=["System"])

REDIS_TIMEOUT_S = 1.0


async def _redis_reachable(request: Request) -> bool:
    """True if the job queue's Redis answers a ping within a second."""
    pool = getattr(request.app.state, "arq_pool", None)
    if pool is None:
        return False
    try:
        # a hanging Redis must not make /health hang too
        await asyncio.wait_for(pool.ping(), timeout=REDIS_TIMEOUT_S)
        return True
    except Exception as e:
        logger.warning(f"Redis health check failed: {e}")
        return False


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
    1. Model: the ONNX predictor loaded at startup. Critical
    2. Database: a `SELECT 1` succeeds. That's critical too
    3. Redis: the job queue answer a ping within a second. Optional: reported, never fails the check.

    Returns:
        {"status": "healthy" or "limited" (Redis down), "checks": {...}, "model": {version, trained_at}}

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

    checks = {
        "model": is_model_loaded,
        "database": db_ok,
        "redis": await _redis_reachable(request),
    }

    # Only the model and the database are critical. Without Redis the app still answers,
    # just without the cache and the job queue, so it stays 200 and reports it.
    if not (checks["model"] and checks["database"]):
        raise HTTPException(
            status_code=503,
            detail={"status": "degraded", "checks": checks},
        )

    return {
        "status": "healthy" if checks["redis"] else "limited",
        "checks": checks,
        "model": current_model_info(request).as_dict(),
    }

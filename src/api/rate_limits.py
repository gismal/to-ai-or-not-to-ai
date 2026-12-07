"""
Per-IP limits for the public demo key only.

Real keys aren't counted here; slowapi's per-route limits (only /predict for now) apply to every key.
Counts live in Redis, with process memory as the fallback, so a Redis outage never switches the demo limit off.
"""

import time

from fastapi import Depends, HTTPException, Request, status

from src.api.deps import _matches, verify_public_key
from src.config import settings
from src.infra.limiter import client_ip
from src.logger import logger

_memory: dict[str, int] = {}


def _incr_memo(key: str) -> int:
    """Counts in process memory (the fallback when Redis is down). Returns the new count."""
    if len(_memory) > 10_000:
        # Keys end with the window number. Past 10k entries, drop every past window,
        # so the fallback can't slowly eat the server's memory.
        current = key.rsplit(":", 1)[1]
        for stale in [k for k in _memory if k.rsplit(":", 1)[1] != current]:
            # deletes the old requests
            del _memory[stale]
    _memory[key] = _memory.get(key, 0) + 1

    return _memory[key]


async def _increment(request: Request, key: str, window: int) -> int:
    """
    Increases the counter from Redis. If Redis is unavailable, it logs a warning and runs the
    _incr_memo in fallback situation.

    Args:
        request (Request): received client requests
        key (str): unique rate-limit key for the IP and time window
        window (int): Rate limit window in seconds

    Returns:
        int: Updated request count

    """
    client = getattr(request.app.state, "cache_client", None)
    if client is not None:
        try:
            # One round trip: count it, and let the key expire just after its window ends.
            pipe = client.pipeline()
            pipe.incr(key)
            pipe.expire(key, window + 1)
            count, _ = await pipe.execute()
            return int(count)
        except Exception as e:
            logger.warning(f"Demo rate limit: Redis unavailable ({e}), using memory")

    return _incr_memo(key)


def demo_limit(scope: str, limit: int | None = None, window: int = 60):
    """
    FastAPI dependency that rate limits requests per IP for the demo key

    Args:
        scope (str): Context identifier for the route (inference, feedback etc.)
        limit (int|None): Max allowed request limit defined per window in config.py
        window (int): Time window size in seconds

    Raises:
        HTTPException: returns 429 status code if the rate limit is exceeded
    """

    async def dependency(
        request: Request, api_key: str = Depends(verify_public_key)
    ) -> None:
        if not _matches(api_key, settings.DEMO_API_KEY):
            return  # real keys aren't limited here
        capacity = limit if limit is not None else settings.DEMO_RATE_LIMIT_PER_MIN
        ip = client_ip(request)
        # Fixed one-minute windows, keyed demo_rl:{scope}:{ip}:{window number}.
        # Simple and cheap; the trade-off: a burst right at a window edge can get up to 2× through.
        count = await _increment(
            request, f"demo_rl:{scope}:{ip}:{int(time.time() // window)}", window
        )
        if count > capacity:
            retry = window - int(time.time() % window)
            logger.warning(f"Demo limit hit: scope = {scope} ip = {ip}")

            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Demo rate limit reached. Wait a moment or use your own key.",
                headers={"Retry-After": str(retry)},
            )

    return dependency

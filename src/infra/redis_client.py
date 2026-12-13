import redis.asyncio as aioredis

from src.config import settings
from src.logger import logger


async def create_cache_client() -> aioredis.Redis:
    """
    Creates a standalone async Redis client for the phash cache

    the key prefixes keep them apart: "prediction:" for the cache, "demo_rl:" for the demo
    limits, "arq:" for the job queue.
    A rediss:// URL is TLS with the server's certificate checked (redis-py's default).
    It shares REDIS_URL's database wih ARQ.
    """
    url = settings.REDIS_URL
    client = aioredis.from_url(
        url, decode_responses=False, socket_connect_timeout=5, socket_timeout=5
    )

    # verify connection at start
    try:
        await client.ping()
        logger.info("Redis cache client connected")

    except Exception as e:
        logger.warning(f"Redis cache client can't connect: {e}")

    return client

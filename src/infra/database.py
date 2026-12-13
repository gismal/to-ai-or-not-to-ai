from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.config import settings

is_sqlite = str(settings.DATABASE_URL).startswith("sqlite")

engine_kwargs: dict[str, Any] = {"echo": settings.DEBUG}

if not is_sqlite:
    engine_kwargs.update(
        {
            "pool_pre_ping": True,
            # 5 steady + 5 extra under load per process. API and worker each get their own
            "pool_size": 5,
            "max_overflow": 5,
        }
    )

engine = create_async_engine(str(settings.DATABASE_URL), **engine_kwargs)

# creates new session each request
AsyncSessionLocal = async_sessionmaker(
    bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
)


class Base(DeclarativeBase):
    pass

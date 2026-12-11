"""Database connection setup shared by application code and migration tooling."""

from collections.abc import AsyncIterator
from typing import cast

from fastapi import HTTPException, Request, status
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from main.config import Settings


def database_url(settings: Settings) -> URL:
    """Require connection configuration only when database access is requested."""
    if settings.database_url is None:
        raise ValueError(
            "Set MEMORY_LAYER_DATABASE_URL before running database operations"
        )
    return make_url(settings.database_url.get_secret_value())


def create_database_engine(settings: Settings) -> AsyncEngine:
    """Create a lazy, pooled async engine; the caller owns its disposal."""
    return create_async_engine(database_url(settings), pool_pre_ping=True)


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Provide one session per request while leaving write transactions to routes."""
    factory = cast(
        async_sessionmaker[AsyncSession] | None,
        getattr(request.app.state, "session_factory", None),
    )
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured",
        )
    async with factory() as session:
        yield session

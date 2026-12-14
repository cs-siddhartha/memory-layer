"""Database connection setup shared by application code and migration tooling."""

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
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

"""Run explicit migrations using the same validated connection settings as the app."""

import asyncio

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from main.config import Settings
from main.database import database_url
from main.models import Base


def configure_migrations(connection: Connection) -> None:
    """Bridge Alembic's synchronous migration runner onto an async connection."""
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_type=True
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_online() -> None:
    """Use a short-lived connection so migration processes leave no pooled resources."""
    engine = create_async_engine(database_url(Settings()), poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(configure_migrations)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    context.configure(
        url=database_url(Settings()),
        target_metadata=Base.metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(run_online())

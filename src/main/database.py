"""Database connection setup shared by application code and migration tooling."""

from collections.abc import AsyncIterator, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Protocol, TypeVar, TypeVarTuple, overload

from sqlalchemy.engine import URL, make_url
from sqlalchemy.engine.result import Result, ScalarResult
from sqlalchemy.sql.base import Executable
from sqlalchemy.sql.selectable import TypedReturnsRows

from main.config import Settings

_Row = TypeVar("_Row")
_Rows = TypeVarTuple("_Rows")


class MemorySession(Protocol):
    """The session operations used by the memory engine across both runtimes."""

    def begin(self) -> AbstractAsyncContextManager[object]: ...
    def add(self, instance: object) -> None: ...
    def add_all(self, instances: Iterable[object]) -> None: ...
    async def flush(self) -> None: ...
    async def delete(self, instance: object) -> None: ...
    @overload
    async def execute(self, statement: TypedReturnsRows[*_Rows]) -> Result[*_Rows]: ...
    @overload
    async def execute(self, statement: Executable) -> Result[*tuple[Any, ...]]: ...
    async def scalar(self, statement: TypedReturnsRows[_Row]) -> _Row | None: ...
    async def scalars(
        self, statement: TypedReturnsRows[_Row]
    ) -> ScalarResult[_Row]: ...


class SessionFactory(Protocol):
    """Lease an isolated session for a request or context lookup."""

    def __call__(self) -> AbstractAsyncContextManager[MemorySession]: ...


def database_url(settings: Settings) -> URL:
    """Require connection configuration only when database access is requested."""
    if settings.database_url is None:
        raise ValueError(
            "Set MEMORY_LAYER_DATABASE_URL before running database operations"
        )
    return make_url(settings.database_url.get_secret_value())


@asynccontextmanager
async def open_database(settings: Settings) -> AsyncIterator[SessionFactory]:
    """Load the native async engine only when the Uvicorn runtime needs it."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    engine = create_async_engine(database_url(settings), pool_pre_ping=True)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()

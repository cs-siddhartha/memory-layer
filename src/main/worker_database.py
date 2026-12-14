"""Lease Worker-safe PostgreSQL sessions without SQLAlchemy's greenlet layer."""

from asyncio import sleep
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, TypeVar, TypeVarTuple, overload

from sqlalchemy import URL, create_engine
from sqlalchemy.engine.result import Result, ScalarResult
from sqlalchemy.exc import DBAPIError, InterfaceError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool
from sqlalchemy.sql.base import Executable
from sqlalchemy.sql.selectable import TypedReturnsRows

from main.database import MemorySession, SessionFactory
from main.service_errors import ServiceError

_Row = TypeVar("_Row")
_Rows = TypeVarTuple("_Rows")


class DatabaseGate:
    """Serialize synchronous sockets without sharing pending futures across requests."""

    def __init__(self) -> None:
        self._busy = False

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        """Wait on a timer owned by the current Worker request."""
        while self._busy:
            await sleep(0.005)
        self._busy = True
        try:
            yield
        finally:
            self._busy = False


class WorkerSession:
    """Use synchronous ORM operations over Cloudflare's bridged TCP sockets."""

    def __init__(self, session: Session, gate: DatabaseGate) -> None:
        self.session = session
        self._gate = gate
        self._transaction_open = False

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[object]:
        """Leave commit and rollback at the shared service's existing boundaries."""
        async with self._gate.acquire():
            self._transaction_open = True
            try:
                with self.session.begin() as transaction:
                    yield transaction
            finally:
                self._transaction_open = False

    @asynccontextmanager
    async def _operation(self) -> AsyncIterator[None]:
        """Serialize socket activity while a request is in a synchronous driver call."""
        if self._transaction_open:
            yield
        else:
            async with self._gate.acquire():
                yield

    def add(self, instance: object) -> None:
        self.session.add(instance)

    def add_all(self, instances: Iterable[object]) -> None:
        self.session.add_all(instances)

    async def flush(self) -> None:
        async with self._operation():
            self.session.flush()

    async def delete(self, instance: object) -> None:
        async with self._operation():
            self.session.delete(instance)

    @overload
    async def execute(self, statement: TypedReturnsRows[*_Rows]) -> Result[*_Rows]: ...
    @overload
    async def execute(self, statement: Executable) -> Result[*tuple[Any, ...]]: ...
    async def execute(self, statement: Executable) -> Result[*tuple[Any, ...]]:
        async with self._operation():
            return self.session.execute(statement)

    async def scalar(self, statement: TypedReturnsRows[_Row]) -> _Row | None:
        async with self._operation():
            return self.session.scalar(statement)

    async def scalars(self, statement: TypedReturnsRows[_Row]) -> ScalarResult[_Row]:
        async with self._operation():
            return self.session.scalars(statement)


@lru_cache(maxsize=1)
def worker_sessions(url: URL) -> SessionFactory:
    """Reuse dialect metadata and let Hyperdrive pool the actual connections."""
    engine = create_engine(url, poolclass=NullPool, connect_args={"ssl_context": False})
    factory = sessionmaker(engine, expire_on_commit=False)
    gate = DatabaseGate()

    @asynccontextmanager
    async def open_session() -> AsyncIterator[MemorySession]:
        session = factory()
        try:
            try:
                yield WorkerSession(session, gate)
            finally:
                async with gate.acquire():
                    session.close()
        except DBAPIError as exc:
            # pg8000 can report a PostgreSQL startup rejection as ProgrammingError.
            args = exc.orig.args if exc.orig is not None else ()
            response = args[0] if args and isinstance(args[0], dict) else {}
            if (
                exc.connection_invalidated
                or isinstance(exc, InterfaceError)
                or response.get("V", response.get("S")) == "FATAL"
            ):
                raise ServiceError(503, "Database is unavailable") from None
            raise

    return open_session

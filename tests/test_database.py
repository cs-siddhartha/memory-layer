"""Exercise real PostgreSQL migrations and constraints in a disposable schema.

Set MEMORY_LAYER_TEST_DATABASE_URL to opt in. Each run uses its own schema;
existing tables in the supplied database are never migrated or dropped.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import delete, insert, inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from main.config import Settings
from main.database import create_database_engine
from main.models import Memory, MemoryOperation, MemoryVersion, SourceEvent

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


async def run_alembic(url: str, *arguments: str) -> str:
    """Run the real CLI without blocking the test event loop or exposing its URL."""
    process = await asyncio.create_subprocess_exec(
        str(PROJECT_ROOT / ".venv/bin/alembic"),
        *arguments,
        cwd=PROJECT_ROOT,
        env={**os.environ, "MEMORY_LAYER_DATABASE_URL": url},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise
    assert process.returncode == 0, stderr.decode()
    return stdout.decode()


@pytest.fixture(scope="module")
async def migrated_url() -> AsyncIterator[str]:
    """Isolate migrations in a new schema and clean up even after a failed check."""
    raw_url = os.environ.get("MEMORY_LAYER_TEST_DATABASE_URL")
    if not raw_url:
        pytest.skip("Set MEMORY_LAYER_TEST_DATABASE_URL to run PostgreSQL checks")
    settings = Settings(_env_file=None, database_url=SecretStr(raw_url))
    engine = create_database_engine(settings)
    schema = f"memory_layer_test_{uuid4().hex}"
    try:
        async with engine.begin() as connection:
            await connection.execute(CreateSchema(schema))
        url = make_url(raw_url).update_query_dict(
            {"options": f"-csearch_path={schema}"}
        )
        scoped_url = url.render_as_string(hide_password=False)
        await run_alembic(scoped_url, "upgrade", "head")
        yield scoped_url
    finally:
        try:
            async with engine.begin() as connection:
                await connection.execute(
                    DropSchema(schema, cascade=True, if_exists=True)
                )
        finally:
            await engine.dispose()


@pytest.fixture
async def connection(migrated_url: str) -> AsyncIterator[AsyncConnection]:
    """Roll each data scenario back so test ordering cannot change its result."""
    engine = create_async_engine(migrated_url)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                yield connection
            finally:
                await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.fixture
async def records(connection: AsyncConnection) -> tuple[UUID, UUID]:
    """Insert a valid source and fact used to test dependent records."""
    source_id, memory_id = uuid4(), uuid4()
    await connection.execute(
        insert(SourceEvent).values(
            id=source_id,
            owner_id="alice",
            scope_id="project-atlas",
            harness_id="test-cli",
            messages=[{"role": "user", "content": "Use PostgreSQL"}],
        )
    )
    await connection.execute(
        insert(Memory).values(
            id=memory_id,
            owner_id="alice",
            scope_id="project-atlas",
            source_event_id=source_id,
            content="Project Atlas uses PostgreSQL",
        )
    )
    return source_id, memory_id


async def test_migration_upgrade_downgrade_and_model_parity(migrated_url: str) -> None:
    """Verify reversible DDL and that future autogeneration sees no schema drift."""
    engine = create_async_engine(migrated_url)
    try:
        async with engine.connect() as connection:
            tables = await connection.run_sync(
                lambda conn: inspect(conn).get_table_names()
            )
        assert set(tables) == {
            "alembic_version",
            "source_events",
            "memories",
            "memory_versions",
            "memory_operations",
        }
        await run_alembic(migrated_url, "check")
        await run_alembic(migrated_url, "downgrade", "base")
        async with engine.connect() as connection:
            tables = await connection.run_sync(
                lambda conn: inspect(conn).get_table_names()
            )
        assert tables == ["alembic_version"]
        await run_alembic(migrated_url, "upgrade", "head")
    finally:
        await engine.dispose()


async def test_records_round_trip_with_provenance_and_defaults(
    connection: AsyncConnection, records: tuple[UUID, UUID]
) -> None:
    """Persist all four record types and recover attributed input and revision data."""
    source_id, memory_id = records
    await connection.execute(
        insert(MemoryVersion).values(
            owner_id="alice",
            scope_id="project-atlas",
            memory_id=memory_id,
            source_event_id=source_id,
            version_number=1,
            content="Use PostgreSQL",
        )
    )
    await connection.execute(
        insert(MemoryOperation).values(
            owner_id="alice",
            scope_id="project-atlas",
            memory_id=memory_id,
            source_event_id=source_id,
            operation="add",
        )
    )
    source = (await connection.execute(select(SourceEvent.__table__))).mappings().one()
    memory = (await connection.execute(select(Memory.__table__))).mappings().one()
    operation = (
        (await connection.execute(select(MemoryOperation.__table__))).mappings().one()
    )
    assert source["messages"] == [{"role": "user", "content": "Use PostgreSQL"}]
    assert memory["source_event_id"] == source_id
    assert memory["memory_type"] == "fact"
    assert memory["created_at"].tzinfo is not None
    assert operation["details"] == {}
    assert (
        await connection.execute(select(MemoryVersion.version_number))
    ).scalar_one() == 1


@pytest.mark.parametrize(
    ("model", "invalid_reference"),
    [
        (model, reference)
        for model in [Memory, MemoryVersion, MemoryOperation]
        for reference in ["owner", "scope", "missing_source", "missing_memory"]
        if model is not Memory or reference != "missing_memory"
    ],
)
async def test_invalid_provenance_is_rejected(
    connection: AsyncConnection,
    records: tuple[UUID, UUID],
    model: type[Memory] | type[MemoryVersion] | type[MemoryOperation],
    invalid_reference: str,
) -> None:
    """Reject orphan links and references crossing either authorization dimension."""
    source_id, memory_id = records
    values: dict[str, Any] = {
        "owner_id": "bob" if invalid_reference == "owner" else "alice",
        "scope_id": (
            "other-project" if invalid_reference == "scope" else "project-atlas"
        ),
        "source_event_id": (
            uuid4() if invalid_reference == "missing_source" else source_id
        ),
    }
    if model is Memory:
        values["content"] = "A fact"
    else:
        values["memory_id"] = (
            uuid4() if invalid_reference == "missing_memory" else memory_id
        )
        if model is MemoryVersion:
            values.update(version_number=1, content="A fact")
        else:
            values["operation"] = "add"
    with pytest.raises(IntegrityError):
        await connection.execute(insert(model).values(**values))


@pytest.mark.parametrize(
    ("model", "overrides"),
    [
        (Memory, {"content": "  "}),
        (MemoryVersion, {"version_number": 0}),
        (MemoryVersion, {"content": ""}),
        (MemoryOperation, {"operation": "unknown"}),
        (MemoryOperation, {"details": []}),
        (MemoryOperation, {"memory_id": None, "source_event_id": None}),
    ],
)
async def test_invalid_memory_values_are_rejected(
    connection: AsyncConnection,
    records: tuple[UUID, UUID],
    model: type[Memory] | type[MemoryVersion] | type[MemoryOperation],
    overrides: dict[str, Any],
) -> None:
    """Enforce content, revision, operation, and audit-subject invariants in SQL."""
    source_id, memory_id = records
    values: dict[str, Any] = {
        "owner_id": "alice",
        "scope_id": "project-atlas",
        "source_event_id": source_id,
    }
    if model is Memory:
        values["content"] = "A fact"
    elif model is MemoryVersion:
        values.update(memory_id=memory_id, version_number=1, content="A fact")
    else:
        values.update(memory_id=memory_id, operation="add")
    with pytest.raises(IntegrityError):
        await connection.execute(insert(model).values(**(values | overrides)))


async def test_duplicate_revision_is_rejected(
    connection: AsyncConnection, records: tuple[UUID, UUID]
) -> None:
    """Ensure a memory cannot have two snapshots with the same version number."""
    source_id, memory_id = records
    statement = insert(MemoryVersion).values(
        owner_id="alice",
        scope_id="project-atlas",
        memory_id=memory_id,
        source_event_id=source_id,
        version_number=1,
        content="A fact",
    )
    await connection.execute(statement)
    with pytest.raises(IntegrityError):
        await connection.execute(statement)


async def test_referenced_source_cannot_be_deleted_implicitly(
    connection: AsyncConnection, records: tuple[UUID, UUID]
) -> None:
    """Require lifecycle code to handle dependent evidence deliberately."""
    source_id, _ = records
    with pytest.raises(IntegrityError):
        await connection.execute(delete(SourceEvent).where(SourceEvent.id == source_id))

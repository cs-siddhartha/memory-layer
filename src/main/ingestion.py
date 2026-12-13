"""Turn a source event into searchable memories through a retryable write path."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

import httpx2
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from sqlalchemy import Text, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from main.config import Identifier
from main.embeddings import EmbeddingUnavailable, generate_embeddings
from main.entities import EntityMention
from main.extraction import (
    ExtractionUnavailable,
    FactCandidate,
    extract_facts_with_context,
)
from main.memories import (
    MEMORY_WHITESPACE,
    MemoryContent,
    MemoryCreate,
    create_memory,
    normalize_memory_text,
)
from main.models import (
    Memory,
    MemoryEntity,
    MemoryOperation,
    MemoryVersion,
    SourceEvent,
)
from main.source_events import SourceEventCreate, SourceEventRead, source_event_values
from main.temporal import TemporalDetails, TemporalIdentity

IngestionKey = Annotated[Identifier, Field(max_length=200)]
_INGESTION_KEY = TypeAdapter(IngestionKey)
FactKey = tuple[str, str, TemporalIdentity | None]


class IdempotencyConflict(ValueError):
    """A client reused an ingestion key for a different source payload."""


class IngestionNotFound(LookupError):
    """The scope does not contain a keyed ingestion event with the requested ID."""


class PreparedFact(BaseModel):
    """Carry a fact and its optional vector into the ingestion write transaction."""

    model_config = ConfigDict(extra="forbid")

    content: MemoryContent
    memory_type: Identifier = "fact"
    embedding: list[float] | None = None
    entities: list[EntityMention] = Field(default_factory=list)
    temporal: TemporalDetails | None = None


class IngestionResult(BaseModel):
    """Report the source and how many new facts this request committed."""

    source_event_id: UUID
    replayed: bool
    created_memories: int | None


async def ingest_source(
    session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    data: SourceEventCreate,
    key: str,
    *,
    extraction_client: httpx2.AsyncClient | None,
    embedding_client: httpx2.AsyncClient | None,
    model: str,
) -> IngestionResult:
    """Commit evidence first, then prepare facts without holding a write transaction."""
    async with session.begin():
        event = await stage_ingestion(session, data, key)
        source = SourceEventRead.model_validate(event)
        completed = event.ingestion_completed_at is not None
    if completed:
        return IngestionResult(
            source_event_id=source.id, replayed=True, created_memories=None
        )

    prepared: list[PreparedFact] = []
    if any(message.role == "user" for message in source.messages):
        if extraction_client is None:
            raise ExtractionUnavailable
        if embedding_client is None:
            raise EmbeddingUnavailable
        candidates = await extract_facts_with_context(
            extraction_client, embedding_client, sessions, source, model=model
        )
        distinct: dict[tuple[str, TemporalIdentity | None], FactCandidate] = {}
        for candidate in candidates:
            identity = candidate.temporal.identity() if candidate.temporal else None
            distinct.setdefault(
                (normalize_memory_text(candidate.content), identity), candidate
            )
        vectors = await generate_embeddings(
            embedding_client, [candidate.content for candidate in distinct.values()]
        )
        prepared = [
            PreparedFact(
                content=candidate.content,
                embedding=vector,
                entities=candidate.entities,
                temporal=candidate.temporal,
            )
            for candidate, vector in zip(distinct.values(), vectors, strict=True)
        ]

    async with session.begin():
        created = await complete_ingestion(
            session,
            source_event_id=source.id,
            owner_id=source.owner_id,
            scope_id=source.scope_id,
            facts=prepared,
        )
    return IngestionResult(
        source_event_id=source.id, replayed=created is None, created_memories=created
    )


async def stage_ingestion(
    session: AsyncSession, data: SourceEventCreate, idempotency_key: str
) -> SourceEvent:
    """Insert pending evidence or return the original event for an identical retry.

    The caller commits this transaction before starting any provider work.
    """
    key = _INGESTION_KEY.validate_python(idempotency_key)
    statement = (
        insert(SourceEvent)
        .values(**source_event_values(data), idempotency_key=key)
        .on_conflict_do_nothing(constraint="uq_source_events_ingestion_key")
        .returning(SourceEvent)
    )
    event = (await session.scalars(statement)).one_or_none()
    if event is not None:
        return event

    event = (
        await session.scalars(
            select(SourceEvent).where(
                SourceEvent.owner_id == data.owner_id,
                SourceEvent.scope_id == data.scope_id,
                SourceEvent.harness_id == data.harness_id,
                SourceEvent.idempotency_key == key,
            )
        )
    ).one()
    stored = SourceEventCreate.model_validate(event, from_attributes=True)
    # Equal instants with different local calendar dates can resolve "yesterday" differently.
    event_day = data.occurred_at.date() if data.occurred_at else None
    received_days = [
        msg.occurred_at.date() if msg.occurred_at else None for msg in data.messages
    ]
    stored_days = [
        msg.occurred_at.date() if msg.occurred_at else None for msg in stored.messages
    ]
    if (
        stored != data
        or received_days != stored_days
        or (
            event.occurred_local_date is not None
            and event.occurred_local_date != event_day
        )
    ):
        raise IdempotencyConflict(
            "Ingestion key already used with a different source event"
        )
    return event


async def complete_ingestion(
    session: AsyncSession,
    *,
    source_event_id: UUID,
    owner_id: str,
    scope_id: str,
    facts: Sequence[PreparedFact],
) -> int | None:
    """Stage a batch with its event marker, returning None for a completed replay.

    Callers provide an active write transaction. Concurrent completions of different
    events in the same scope serialize the exact-match check and inserts.
    """
    event = (
        await session.scalars(
            select(SourceEvent)
            .where(
                SourceEvent.id == source_event_id,
                SourceEvent.owner_id == owner_id,
                SourceEvent.scope_id == scope_id,
                SourceEvent.idempotency_key.is_not(None),
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).one_or_none()
    if event is None:
        raise IngestionNotFound
    if event.ingestion_completed_at is not None:
        return None

    candidates: dict[FactKey, PreparedFact] = {}
    for fact in facts:
        normalized = normalize_memory_text(fact.content)
        identity = fact.temporal.identity() if fact.temporal else None
        candidates.setdefault((fact.memory_type, normalized, identity), fact)

    created = 0
    if candidates:
        lock_name = json.dumps(["memory-ingestion", owner_id, scope_id])
        await session.execute(
            select(func.pg_advisory_xact_lock(func.hashtextextended(lock_name, 0)))
        )
        normalized_content = func.btrim(
            func.regexp_replace(Memory.content, MEMORY_WHITESPACE, " ", "g"), type_=Text
        )
        rows = await session.execute(
            select(Memory.id, Memory.memory_type, normalized_content, Memory.temporal)
            .where(
                Memory.owner_id == owner_id,
                Memory.scope_id == scope_id,
                tuple_(Memory.memory_type, normalized_content).in_(
                    list(
                        {
                            (memory_type, content)
                            for memory_type, content, _ in candidates
                        }
                    )
                ),
            )
            .order_by(Memory.created_at, Memory.id)
            .with_for_update()
        )
        existing: dict[FactKey, UUID] = {}
        for memory_id, memory_type, content, raw_temporal in rows:
            temporal = (
                TemporalDetails.model_validate(raw_temporal) if raw_temporal else None
            )
            identity = temporal.identity() if temporal else None
            existing.setdefault((memory_type, content, identity), memory_id)
        versions: dict[UUID, int] = {}
        if existing:
            revisions = await session.execute(
                select(MemoryVersion.memory_id, func.max(MemoryVersion.version_number))
                .where(MemoryVersion.memory_id.in_(list(existing.values())))
                .group_by(MemoryVersion.memory_id)
            )
            versions = {memory_id: number for memory_id, number in revisions}
        for key, fact in candidates.items():
            matched_id = existing.get(key)
            if matched_id is not None:
                session.add(
                    MemoryOperation(
                        owner_id=owner_id,
                        scope_id=scope_id,
                        memory_id=matched_id,
                        source_event_id=event.id,
                        operation="support",
                        details={"version_number": versions[matched_id]},
                    )
                )
                continue
            memory = await create_memory(
                session,
                MemoryCreate(
                    owner_id=owner_id,
                    scope_id=scope_id,
                    source_event_id=event.id,
                    memory_type=fact.memory_type,
                    content=fact.content,
                ),
                embedding=fact.embedding,
                temporal=fact.temporal,
            )
            session.add_all(
                MemoryEntity(
                    memory_id=memory.id,
                    owner_id=owner_id,
                    scope_id=scope_id,
                    name=entity.name,
                    kind=entity.kind,
                    aliases=entity.aliases,
                )
                for entity in fact.entities
            )
            created += 1

    event.ingestion_completed_at = datetime.now(UTC)
    await session.flush()
    return created

"""Persist scoped facts and retrieve them using bounded multi-signal ranking."""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID

from pgvector.sqlalchemy import VECTOR
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import (
    Float,
    and_,
    bindparam,
    case,
    delete,
    func,
    literal,
    literal_column,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB, REGCONFIG
from sqlalchemy.sql.elements import ColumnElement

from main.config import Identifier
from main.database import MemorySession
from main.embeddings import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, EMBEDDING_VERSION
from main.entities import label_pattern, normalize_label
from main.models import (
    Memory,
    MemoryEntity,
    MemoryOperation,
    MemoryVersion,
    SourceEvent,
)
from main.temporal import TemporalDetails, TemporalIdentity
from main.temporal_search import TemporalSearch, infer_temporal_search, temporal_scores

MemoryContent = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$"),
]
_MAX_CANDIDATES = 200
_TICKET_ID = re.compile(r"[A-Za-z][A-Za-z0-9]*-[0-9]+", re.ASCII)
MEMORY_WHITESPACE = "[ \t\n\r\f\v]+"


class MemoryCreate(BaseModel):
    """Accept an explicit fact attributed to an existing source in the same scope."""

    model_config = ConfigDict(extra="forbid")

    owner_id: Identifier
    scope_id: Identifier
    source_event_id: UUID
    content: MemoryContent
    memory_type: Identifier = "fact"


class MemoryRead(MemoryCreate):
    """Return a stored fact with its stable ID, provenance, and capture timestamps."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    id: UUID
    created_at: AwareDatetime
    updated_at: AwareDatetime
    temporal: TemporalDetails | None = None


class MemorySearch(BaseModel):
    """Describe a bounded search within a single owner and project scope."""

    model_config = ConfigDict(extra="forbid")

    owner_id: Identifier
    scope_id: Identifier
    query: MemoryContent
    limit: int = Field(default=10, ge=1, le=100)
    memory_type: Identifier | None = None
    source_event_id: UUID | None = None
    min_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        description="Minimum cosine similarity for vector retrieval.",
    )
    ranking: Literal["combined", "semantic"] = "combined"
    temporal: TemporalSearch | None = Field(
        default=None, description="Override temporal intent inference in combined mode."
    )
    max_content_chars: int = Field(
        default=12_000,
        ge=1,
        le=48_000,
        description="Total characters of returned fact text.",
    )


class MemorySearchHit(MemoryRead):
    """Return the fact, evidence reference, and scores for its retrieval signals."""

    similarity: float | None = Field(
        description="Cosine similarity when a compatible embedding exists."
    )
    keyword_score: float = Field(description="Normalized PostgreSQL keyword rank.")
    exact_identifier_match: bool = Field(
        default=False,
        description="An exact ticket ID match that takes priority in combined ranking.",
    )
    entity_score: float = Field(
        description="One if a linked name or alias appears in the query."
    )
    matched_entities: list[str]
    temporal_score: float | None = Field(
        description="Temporal relevance when the query has a time intent."
    )
    score: float = Field(description="Final ranking score for the requested mode.")


def normalize_memory_text(content: str) -> str:
    """Compare fact text by whitespace while preserving wording, punctuation, and case."""
    return re.sub(MEMORY_WHITESPACE, " ", content).strip(" ")


async def search_memories(
    session: MemorySession, search: MemorySearch, embedding: list[float]
) -> list[MemorySearchHit]:
    """Merge scoped candidates from vector and keyword retrieval, then rank whole facts."""
    query_vector = bindparam(
        "query_vector", embedding, type_=VECTOR(EMBEDDING_DIMENSIONS)
    )
    distance = Memory.embedding.op("<=>", return_type=Float())(query_vector)
    max_distance = 2.0 if search.min_similarity is None else 1.0 - search.min_similarity
    scoped = select(Memory.id).where(
        Memory.owner_id == search.owner_id,
        Memory.scope_id == search.scope_id,
    )
    if search.memory_type is not None:
        scoped = scoped.where(Memory.memory_type == search.memory_type)
    if search.source_event_id is not None:
        scoped = scoped.where(_supported_by(search.source_event_id))

    compatible_embedding = and_(
        Memory.embedding.is_not(None),
        Memory.embedding_model == EMBEDDING_MODEL,
        Memory.embedding_version == EMBEDDING_VERSION,
        Memory.embedding_dimensions == EMBEDDING_DIMENSIONS,
    )
    candidate_limit = min(search.limit * 4, _MAX_CANDIDATES)
    semantic_candidates = (
        scoped.where(compatible_embedding, distance <= max_distance)
        .order_by(distance, Memory.created_at.desc(), Memory.id.desc())
        .limit(candidate_limit)
    )
    combined = search.ranking == "combined"
    candidate_ids = semantic_candidates.cte("candidate_ids")
    candidate_distance: ColumnElement[float] = distance
    keyword_rank: ColumnElement[float] = literal(0.0)
    exact_identifier: ColumnElement[bool] = literal(False)
    entity_labels: ColumnElement[list[list[str]] | None] = literal(None, type_=JSONB)
    if combined:
        # Use the same fixed expression as the GIN index.
        dictionary = literal_column("'english'::regconfig", type_=REGCONFIG)
        terms = func.plainto_tsquery(dictionary, search.query)
        document = func.to_tsvector(dictionary, Memory.content)
        keyword_match = document.bool_op("@@")(terms)
        text_rank = func.ts_rank(document, terms, type_=Float)
        keyword_rank = case((keyword_match, text_rank), else_=0.0)
        if _TICKET_ID.fullmatch(search.query):
            exact_identifier = Memory.content.bool_op("~*")(
                rf"(^|[^[:alnum:]_-]){search.query}($|[^[:alnum:]_-])"
            )
        keyword_candidates = (
            scoped.where(keyword_match)
            .order_by(
                exact_identifier.desc(),
                text_rank.desc(),
                Memory.created_at.desc(),
                Memory.id.desc(),
            )
            .limit(candidate_limit)
        )
        candidate_ids = semantic_candidates.union(keyword_candidates).cte(
            "candidate_ids"
        )
        candidate_distance = case((compatible_embedding, distance))
        entity_labels = (
            select(
                func.jsonb_agg(
                    func.array_prepend(MemoryEntity.name, MemoryEntity.aliases),
                    type_=JSONB,
                )
            )
            .where(MemoryEntity.memory_id == Memory.id)
            .correlate(Memory)
            .scalar_subquery()
        )
    rows = await session.execute(
        select(
            Memory, candidate_distance, keyword_rank, entity_labels, exact_identifier
        )
        .join(candidate_ids, Memory.id == candidate_ids.c.id)
        .order_by(
            candidate_distance.asc().nulls_last(),
            Memory.created_at.desc(),
            Memory.id.desc(),
        )
    )
    query = normalize_label(search.query).casefold()
    facts = [
        (MemoryRead.model_validate(memory), cosine_distance, rank, labels, exact)
        for memory, cosine_distance, rank, labels, exact in rows
    ]
    timing: list[float | None] = [None] * len(facts)
    if combined:
        today = datetime.now(UTC).date()
        intent = search.temporal or infer_temporal_search(search.query, today)
        timing = temporal_scores(
            intent, [memory.temporal for memory, *_ in facts], today
        )
    ranked = []
    for (memory, cosine_distance, rank, labels, exact), temporal_score in zip(
        facts, timing, strict=True
    ):
        matched = sorted(
            {
                label
                for mention in labels or []
                for label in mention
                if re.search(label_pattern(label.casefold()), query)
            }
        )
        similarity = 1.0 - cosine_distance if cosine_distance is not None else None
        semantic_score = (
            min(1.0, max(0.0, (similarity + 1.0) / 2.0))
            if similarity is not None
            else 0.0
        )
        keyword_score = rank / (rank + 0.1)
        entity_score = float(bool(matched))
        score = semantic_score
        if combined:
            score = 0.7 * semantic_score + 0.2 * keyword_score + 0.1 * entity_score
        if temporal_score is not None:
            score = 0.75 * score + 0.25 * temporal_score
        ranked.append(
            MemorySearchHit(
                **memory.model_dump(),
                similarity=similarity,
                keyword_score=keyword_score,
                exact_identifier_match=exact,
                entity_score=entity_score,
                matched_entities=matched,
                temporal_score=temporal_score,
                score=score,
            )
        )
    ranked.sort(key=lambda hit: (hit.exact_identifier_match, hit.score), reverse=True)
    return _budget_search_hits(ranked, search)


def _budget_search_hits(
    ranked: Sequence[MemorySearchHit], search: MemorySearch
) -> list[MemorySearchHit]:
    """Return distinct whole facts within the requested count and text budgets."""
    accepted = []
    seen: set[tuple[str, str, TemporalIdentity | None]] = set()
    remaining = search.max_content_chars
    for hit in ranked:
        key = (
            hit.memory_type,
            normalize_memory_text(hit.content),
            hit.temporal.identity() if hit.temporal else None,
        )
        if key in seen or len(hit.content) > remaining:
            continue
        accepted.append(hit)
        seen.add(key)
        remaining -= len(hit.content)
        if len(accepted) == search.limit or remaining == 0:
            break
    return accepted


class SourceEventNotFound(LookupError):
    """Indicate that evidence is absent from the requested owner and scope."""


class MemoryCorrection(BaseModel):
    """Supply corrected text and the evidence that supports it."""

    model_config = ConfigDict(extra="forbid")

    content: MemoryContent
    source_event_id: UUID
    memory_type: Identifier | None = None


class MemoryRevisionRead(BaseModel):
    """Expose a snapshot of the fact and its evidence at a specific revision."""

    model_config = ConfigDict(from_attributes=True)

    version_number: int
    content: str
    memory_type: str
    source_event_id: UUID
    created_at: AwareDatetime
    temporal: TemporalDetails | None = None


async def _require_source_event(
    session: MemorySession, source_event_id: UUID, owner_id: str, scope_id: str
) -> None:
    """Check that evidence belongs to the same owner and scope as the fact."""
    source_id = await session.scalar(
        select(SourceEvent.id).where(
            SourceEvent.id == source_event_id,
            SourceEvent.owner_id == owner_id,
            SourceEvent.scope_id == scope_id,
        )
    )
    if source_id is None:
        raise SourceEventNotFound


def _set_embedding(memory: Memory, vector: list[float] | None) -> None:
    """Write or clear the vector and its metadata as one set."""
    memory.embedding = vector
    memory.embedding_model = EMBEDDING_MODEL if vector is not None else None
    memory.embedding_version = EMBEDDING_VERSION if vector is not None else None
    memory.embedding_dimensions = EMBEDDING_DIMENSIONS if vector is not None else None


async def create_memory(
    session: MemorySession,
    data: MemoryCreate,
    *,
    embedding: list[float] | None = None,
    temporal: TemporalDetails | None = None,
) -> Memory:
    """Flush a fact and its initial history without committing the caller's work."""
    await _require_source_event(
        session, data.source_event_id, data.owner_id, data.scope_id
    )
    memory = Memory(
        **data.model_dump(),
        temporal=temporal.model_dump(mode="json") if temporal else None,
    )
    _set_embedding(memory, embedding)
    session.add(memory)
    await session.flush()
    _record_revision(session, memory, 1, "add")
    await session.flush()
    return memory


def _record_revision(
    session: MemorySession,
    memory: Memory,
    version_number: int,
    operation: Literal["add", "correct"],
) -> None:
    """Stage the fact snapshot and the audit action for the same transaction."""
    session.add_all(
        [
            MemoryVersion(
                owner_id=memory.owner_id,
                scope_id=memory.scope_id,
                memory_id=memory.id,
                source_event_id=memory.source_event_id,
                version_number=version_number,
                content=memory.content,
                memory_type=memory.memory_type,
                temporal=memory.temporal,
            ),
            MemoryOperation(
                owner_id=memory.owner_id,
                scope_id=memory.scope_id,
                memory_id=memory.id,
                source_event_id=memory.source_event_id,
                operation=operation,
            ),
        ]
    )


async def get_memory(
    session: MemorySession,
    memory_id: UUID,
    *,
    owner_id: str,
    scope_id: str,
    for_update: bool = False,
) -> Memory | None:
    """Look up a scoped fact and optionally lock it for a lifecycle change."""
    query = select(Memory).where(
        Memory.id == memory_id, Memory.owner_id == owner_id, Memory.scope_id == scope_id
    )
    if for_update:
        query = query.with_for_update()
    return (await session.scalars(query)).one_or_none()


async def correct_memory(
    session: MemorySession,
    memory: Memory,
    correction: MemoryCorrection,
    *,
    embedding: list[float] | None = None,
) -> Memory:
    """Update a locked memory and append a revision when its values change."""
    memory_type = correction.memory_type or memory.memory_type
    if (memory.content, memory.source_event_id, memory.memory_type) == (
        correction.content,
        correction.source_event_id,
        memory_type,
    ):
        if embedding is not None and (
            memory.embedding_model,
            memory.embedding_dimensions,
            memory.embedding_version,
        ) != (EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_VERSION):
            _set_embedding(memory, embedding)
            await session.flush()
        return memory
    await _require_source_event(
        session, correction.source_event_id, memory.owner_id, memory.scope_id
    )
    latest = await session.scalar(
        select(func.max(MemoryVersion.version_number)).where(
            MemoryVersion.memory_id == memory.id
        )
    )
    if memory.content != correction.content or embedding is not None:
        _set_embedding(memory, embedding)
    if (memory.content, memory.source_event_id) != (
        correction.content,
        correction.source_event_id,
    ):
        memory.temporal = None
    if memory.content != correction.content:
        await session.execute(
            delete(MemoryEntity).where(MemoryEntity.memory_id == memory.id)
        )
    memory.content = correction.content
    memory.source_event_id = correction.source_event_id
    memory.memory_type = memory_type
    memory.updated_at = datetime.now(UTC)
    _record_revision(session, memory, (latest or 0) + 1, "correct")
    await session.flush()
    return memory


async def list_memory_revisions(
    session: MemorySession, memory: Memory, *, limit: int, offset: int
) -> Sequence[MemoryVersion]:
    """Read snapshots of a scoped memory, newest revision first."""
    result = await session.scalars(
        select(MemoryVersion)
        .where(MemoryVersion.memory_id == memory.id)
        .order_by(MemoryVersion.version_number.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.all()


async def delete_memory(session: MemorySession, memory: Memory) -> None:
    """Remove a locked memory and its dependent rows while keeping source events."""
    await session.execute(
        delete(MemoryOperation).where(MemoryOperation.memory_id == memory.id)
    )
    await session.execute(
        delete(MemoryVersion).where(MemoryVersion.memory_id == memory.id)
    )
    await session.delete(memory)
    await session.flush()


async def list_memories(
    session: MemorySession,
    *,
    owner_id: str,
    scope_id: str,
    memory_type: str | None,
    source_event_id: UUID | None,
    limit: int,
    offset: int,
) -> Sequence[Memory]:
    """Page through a single scope in a deterministic order, with optional filters."""
    query = select(Memory).where(
        Memory.owner_id == owner_id, Memory.scope_id == scope_id
    )
    if memory_type is not None:
        query = query.where(Memory.memory_type == memory_type)
    if source_event_id is not None:
        query = query.where(_supported_by(source_event_id))
    result = await session.scalars(
        query.order_by(Memory.created_at.desc(), Memory.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.all()


def _supported_by(source_event_id: UUID) -> ColumnElement[bool]:
    """Match sources for the current fact without attributing corrections to old repeats."""
    current_version = (
        select(func.max(MemoryVersion.version_number))
        .where(MemoryVersion.memory_id == Memory.id)
        .correlate(Memory)
        .scalar_subquery()
    )
    support = (
        select(MemoryOperation.id)
        .where(
            MemoryOperation.memory_id == Memory.id,
            MemoryOperation.source_event_id == source_event_id,
            MemoryOperation.operation == "support",
            MemoryOperation.details["version_number"].as_integer() == current_version,
        )
        .exists()
    )
    return or_(Memory.source_event_id == source_event_id, support)

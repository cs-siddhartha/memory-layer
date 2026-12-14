"""Run scoped memory operations independently of the calling transport."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast
from uuid import UUID

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.datastructures import State

from main.auth import require_scope
from main.config import ApiClientGrant
from main.embeddings import generate_embedding
from main.ingestion import IdempotencyConflict, IngestionResult, ingest_source
from main.memories import (
    MemoryCorrection,
    MemoryCreate,
    MemoryRead,
    MemoryRevisionRead,
    MemorySearch,
    MemorySearchHit,
    SourceEventNotFound,
    correct_memory,
    create_memory,
    delete_memory,
    get_memory,
    list_memories,
    list_memory_revisions,
    search_memories,
)
from main.models import Memory
from main.service_errors import ServiceError
from main.source_events import (
    SourceEventCreate,
    SourceEventRead,
    create_source_event,
    get_source_event,
    list_source_events,
)


@dataclass(frozen=True, slots=True)
class MemoryService:
    """Bind a caller and database session to the shared memory operations."""

    caller: ApiClientGrant
    session: AsyncSession
    sessions: async_sessionmaker[AsyncSession]
    embedding_client: httpx2.AsyncClient | None
    extraction_client: httpx2.AsyncClient | None
    extraction_model: str

    async def ingest(self, data: SourceEventCreate, key: str) -> IngestionResult:
        """Process one attributed source under the caller's grant and retry key."""
        require_scope(self.caller, data.owner_id, data.scope_id)
        try:
            return await ingest_source(
                self.session,
                self.sessions,
                data,
                key,
                extraction_client=self.extraction_client,
                embedding_client=self.embedding_client,
                model=self.extraction_model,
            )
        except IdempotencyConflict as exc:
            raise ServiceError(409, str(exc)) from None

    async def record_source(self, data: SourceEventCreate) -> SourceEventRead:
        """Commit original evidence and return the reference used for explicit writes."""
        require_scope(self.caller, data.owner_id, data.scope_id)
        async with self.session.begin():
            event = await create_source_event(self.session, data)
            return SourceEventRead.model_validate(event)

    async def get_source(
        self, event_id: UUID, owner_id: str, scope_id: str
    ) -> SourceEventRead:
        """Return original evidence only when the ID belongs to the granted scope."""
        require_scope(self.caller, owner_id, scope_id)
        event = await get_source_event(
            self.session, event_id, owner_id=owner_id, scope_id=scope_id
        )
        if event is None:
            raise ServiceError(404, "Source event not found")
        return SourceEventRead.model_validate(event)

    async def add(self, data: MemoryCreate) -> MemoryRead:
        """Commit an explicit fact and its revision with its supporting source."""
        require_scope(self.caller, data.owner_id, data.scope_id)
        embedding = await self._embed(data.content)
        try:
            async with self.session.begin():
                memory = await create_memory(self.session, data, embedding=embedding)
                return MemoryRead.model_validate(memory)
        except SourceEventNotFound:
            raise ServiceError(
                404, "Source event not found in this owner and scope"
            ) from None

    async def search(self, data: MemorySearch) -> list[MemorySearchHit]:
        """Reuse the same scoped search and ranking for HTTP and tool callers."""
        require_scope(self.caller, data.owner_id, data.scope_id)
        embedding = await self._embed(data.query)
        if embedding is None:
            raise ServiceError(503, "Embedding provider is not configured")
        return await search_memories(self.session, data, embedding)

    async def get(self, memory_id: UUID, owner_id: str, scope_id: str) -> MemoryRead:
        """Resolve a memory ID within the authorized scope."""
        return MemoryRead.model_validate(
            await self._memory(memory_id, owner_id, scope_id)
        )

    async def correct(
        self, memory_id: UUID, owner_id: str, scope_id: str, data: MemoryCorrection
    ) -> MemoryRead:
        """Replace an explicit fact through the existing versioned write path."""
        require_scope(self.caller, owner_id, scope_id)
        embedding = await self._embed(data.content)
        try:
            async with self.session.begin():
                memory = await self._memory(
                    memory_id, owner_id, scope_id, for_update=True
                )
                result = await correct_memory(
                    self.session, memory, data, embedding=embedding
                )
                return MemoryRead.model_validate(result)
        except SourceEventNotFound:
            raise ServiceError(
                404, "Source event not found in this owner and scope"
            ) from None

    async def history(
        self, memory_id: UUID, owner_id: str, scope_id: str, *, limit: int, offset: int
    ) -> list[MemoryRevisionRead]:
        """Return revision snapshots and their original source references."""
        memory = await self._memory(memory_id, owner_id, scope_id)
        revisions = await list_memory_revisions(
            self.session, memory, limit=limit, offset=offset
        )
        return [MemoryRevisionRead.model_validate(revision) for revision in revisions]

    async def delete(self, memory_id: UUID, owner_id: str, scope_id: str) -> None:
        """Delete the scoped memory and its history in one transaction."""
        async with self.session.begin():
            memory = await self._memory(memory_id, owner_id, scope_id, for_update=True)
            await delete_memory(self.session, memory)

    async def sources(
        self,
        owner_id: str,
        scope_id: str,
        *,
        harness_id: str | None,
        session_id: str | None,
        limit: int,
        offset: int,
    ) -> list[SourceEventRead]:
        """Page through authorized source events and their supplied harness origins."""
        require_scope(self.caller, owner_id, scope_id)
        events = await list_source_events(
            self.session,
            owner_id=owner_id,
            scope_id=scope_id,
            harness_id=harness_id,
            session_id=session_id,
            limit=limit,
            offset=offset,
        )
        return [SourceEventRead.model_validate(event) for event in events]

    async def memories(
        self,
        owner_id: str,
        scope_id: str,
        *,
        memory_type: str | None,
        source_event_id: UUID | None,
        limit: int,
        offset: int,
    ) -> list[MemoryRead]:
        """Page through scoped facts with optional type or evidence filters."""
        require_scope(self.caller, owner_id, scope_id)
        memories = await list_memories(
            self.session,
            owner_id=owner_id,
            scope_id=scope_id,
            memory_type=memory_type,
            source_event_id=source_event_id,
            limit=limit,
            offset=offset,
        )
        return [MemoryRead.model_validate(memory) for memory in memories]

    async def _memory(
        self, memory_id: UUID, owner_id: str, scope_id: str, *, for_update: bool = False
    ) -> Memory:
        """Share authorization and missing-record handling across memory operations."""
        require_scope(self.caller, owner_id, scope_id)
        memory = await get_memory(
            self.session,
            memory_id,
            owner_id=owner_id,
            scope_id=scope_id,
            for_update=for_update,
        )
        if memory is None:
            raise ServiceError(404, "Memory not found")
        return memory

    async def _embed(self, content: str) -> list[float] | None:
        """Leave explicit writes usable when embeddings are disabled."""
        if self.embedding_client is None:
            return None
        return await generate_embedding(self.embedding_client, content)


@asynccontextmanager
async def open_memory_service(
    state: State, caller: ApiClientGrant
) -> AsyncIterator[MemoryService]:
    """Borrow the shared resources and close the caller's session on exit."""
    sessions = cast(
        async_sessionmaker[AsyncSession] | None,
        getattr(state, "session_factory", None),
    )
    if sessions is None:
        raise ServiceError(503, "Database is not configured")
    async with sessions() as session:
        yield MemoryService(
            caller,
            session,
            sessions,
            cast(httpx2.AsyncClient | None, state.embedding_client),
            cast(httpx2.AsyncClient | None, state.extraction_client),
            cast(str, state.extraction_model),
        )

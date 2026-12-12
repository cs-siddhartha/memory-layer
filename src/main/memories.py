"""Persist explicit facts with scoped evidence, an initial revision, and audit history."""

from collections.abc import Sequence
from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from main.config import Identifier
from main.models import Memory, MemoryOperation, MemoryVersion, SourceEvent


class MemoryCreate(BaseModel):
    """Accept an explicit fact attributed to an existing source in the same scope."""

    model_config = ConfigDict(extra="forbid")

    owner_id: Identifier
    scope_id: Identifier
    source_event_id: UUID
    content: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$"),
    ]
    memory_type: Identifier = "fact"


class MemoryRead(MemoryCreate):
    """Return a stored fact with its stable ID, provenance, and capture timestamps."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    id: UUID
    created_at: AwareDatetime
    updated_at: AwareDatetime


class SourceEventNotFound(LookupError):
    """Indicate that evidence is absent from the requested owner and scope."""


async def create_memory(session: AsyncSession, data: MemoryCreate) -> Memory:
    """Flush a fact and its initial history without committing the caller's work."""
    source_id = await session.scalar(
        select(SourceEvent.id).where(
            SourceEvent.id == data.source_event_id,
            SourceEvent.owner_id == data.owner_id,
            SourceEvent.scope_id == data.scope_id,
        )
    )
    if source_id is None:
        raise SourceEventNotFound

    memory = Memory(**data.model_dump())
    session.add(memory)
    await session.flush()
    session.add_all(
        [
            MemoryVersion(
                owner_id=memory.owner_id,
                scope_id=memory.scope_id,
                memory_id=memory.id,
                source_event_id=memory.source_event_id,
                version_number=1,
                content=memory.content,
                memory_type=memory.memory_type,
            ),
            MemoryOperation(
                owner_id=memory.owner_id,
                scope_id=memory.scope_id,
                memory_id=memory.id,
                source_event_id=memory.source_event_id,
                operation="add",
            ),
        ]
    )
    await session.flush()
    return memory


async def get_memory(
    session: AsyncSession,
    memory_id: UUID,
    *,
    owner_id: str,
    scope_id: str,
) -> Memory | None:
    """Look up a fact only when its identifier, owner, and scope all match."""
    result = await session.scalars(
        select(Memory).where(
            Memory.id == memory_id,
            Memory.owner_id == owner_id,
            Memory.scope_id == scope_id,
        )
    )
    return result.one_or_none()


async def list_memories(
    session: AsyncSession,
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
        query = query.where(Memory.source_event_id == source_event_id)
    result = await session.scalars(
        query.order_by(Memory.created_at.desc(), Memory.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.all()

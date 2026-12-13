"""Validate and persist original inputs so future memories can cite their evidence."""

from collections.abc import Sequence
from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from main.config import Identifier
from main.models import SourceEvent


class SourceMessage(BaseModel):
    """Preserve a message's text, role, and optional speaker and event timestamp."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant", "system", "developer", "tool"]
    content: str
    speaker_id: Identifier | None = None
    occurred_at: AwareDatetime | None = None

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Reject empty input while retaining meaningful whitespace in source text."""
        if not value.strip():
            raise ValueError("Message content must not be blank")
        if "\x00" in value:
            raise ValueError("Message content cannot contain null characters")
        return value


class SourceEventCreate(BaseModel):
    """Describe an attributed input event independently of any particular harness."""

    model_config = ConfigDict(extra="forbid")

    owner_id: Identifier
    scope_id: Identifier
    harness_id: Identifier
    messages: list[SourceMessage] = Field(min_length=1)
    session_id: Identifier | None = None
    external_event_id: Identifier | None = None
    occurred_at: AwareDatetime | None = None


class SourceEventRead(SourceEventCreate):
    """Expose original evidence with its stable reference and capture timestamp."""

    model_config = ConfigDict(extra="forbid", from_attributes=True)

    id: UUID
    created_at: AwareDatetime
    occurred_local_date: date | None = Field(default=None, exclude=True)


async def create_source_event(
    session: AsyncSession, data: SourceEventCreate
) -> SourceEvent:
    """Flush a source event and its UUID without committing the caller's transaction.

    Keeping the transaction with the caller allows later ingestion to persist
    sources and derived records atomically. JSON serialization preserves nested
    message timestamps in a format PostgreSQL JSONB can store.
    """
    event = SourceEvent(**source_event_values(data))
    session.add(event)
    await session.flush()
    return event


def source_event_values(data: SourceEventCreate) -> dict[str, object]:
    """Serialize message timestamps for JSONB while keeping the event time typed."""
    return {
        **data.model_dump(exclude={"messages"}),
        "occurred_local_date": data.occurred_at.date() if data.occurred_at else None,
        "messages": [
            message.model_dump(mode="json", exclude_none=True)
            for message in data.messages
        ],
    }


async def get_source_event(
    session: AsyncSession,
    event_id: UUID,
    *,
    owner_id: str,
    scope_id: str,
) -> SourceEvent | None:
    """Retrieve evidence only when its ID, owner, and scope all match.

    This prevents accidental unscoped lookup; caller authorization will be
    enforced separately at the service boundary.
    """
    result = await session.scalars(
        select(SourceEvent).where(
            SourceEvent.id == event_id,
            SourceEvent.owner_id == owner_id,
            SourceEvent.scope_id == scope_id,
        )
    )
    return result.one_or_none()


async def list_source_events(
    session: AsyncSession,
    *,
    owner_id: str,
    scope_id: str,
    harness_id: str | None,
    session_id: str | None,
    limit: int,
    offset: int,
) -> Sequence[SourceEvent]:
    """Page through scoped evidence, optionally narrowing it by harness or session."""
    query = select(SourceEvent).where(
        SourceEvent.owner_id == owner_id, SourceEvent.scope_id == scope_id
    )
    if harness_id is not None:
        query = query.where(SourceEvent.harness_id == harness_id)
    if session_id is not None:
        query = query.where(SourceEvent.session_id == session_id)
    result = await session.scalars(
        query.order_by(SourceEvent.created_at.desc(), SourceEvent.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return result.all()

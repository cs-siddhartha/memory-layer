"""Initial memory records with database-enforced provenance and scope consistency."""

from datetime import date, datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from main.embeddings import EMBEDDING_DIMENSIONS


class Base(DeclarativeBase):
    """Keep constraint names stable so migrations can address them reliably."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class ScopedRecord:
    """Require explicit owner and scope values on every persisted record."""

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    owner_id: Mapped[str] = mapped_column(Text, nullable=False)
    scope_id: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class SourceEvent(ScopedRecord, Base):
    """Preserve attributed input messages and their harness/session origin."""

    __tablename__ = "source_events"
    __table_args__ = (
        UniqueConstraint("id", "owner_id", "scope_id"),
        UniqueConstraint(
            "owner_id",
            "scope_id",
            "harness_id",
            "idempotency_key",
            name="uq_source_events_ingestion_key",
        ),
        CheckConstraint(
            "ingestion_completed_at IS NULL OR idempotency_key IS NOT NULL",
            name="ingestion_requires_key",
        ),
        CheckConstraint("btrim(owner_id) <> ''", name="owner_not_blank"),
        CheckConstraint("btrim(scope_id) <> ''", name="scope_not_blank"),
        CheckConstraint("btrim(harness_id) <> ''", name="harness_not_blank"),
        CheckConstraint("jsonb_typeof(messages) = 'array'", name="messages_array"),
        Index(
            "ix_source_events_owner_scope_created", "owner_id", "scope_id", "created_at"
        ),
    )

    harness_id: Mapped[str] = mapped_column(Text)
    session_id: Mapped[str | None] = mapped_column(Text)
    external_event_id: Mapped[str | None] = mapped_column(Text)
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    occurred_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    occurred_local_date: Mapped[date | None] = mapped_column(Date)
    idempotency_key: Mapped[str | None] = mapped_column(Text)
    ingestion_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )


class Memory(ScopedRecord, Base):
    """Store a current fact linked to a source in the same owner and scope."""

    __tablename__ = "memories"
    __table_args__ = (
        UniqueConstraint("id", "owner_id", "scope_id"),
        ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
        ),
        CheckConstraint("btrim(content) <> ''", name="content_not_blank"),
        CheckConstraint("btrim(memory_type) <> ''", name="type_not_blank"),
        CheckConstraint(
            "(embedding IS NULL AND embedding_model IS NULL AND embedding_version IS NULL "
            "AND embedding_dimensions IS NULL) OR "
            "(embedding IS NOT NULL AND embedding_model IS NOT NULL "
            "AND embedding_version IS NOT NULL AND embedding_version > 0 "
            "AND embedding_dimensions IS NOT NULL "
            "AND embedding_dimensions = vector_dims(embedding))",
            name="embedding_metadata",
        ),
        Index("ix_memories_owner_scope_created", "owner_id", "scope_id", "created_at"),
        Index("ix_memories_source_event_id", "source_event_id"),
    )

    source_event_id: Mapped[UUID]
    content: Mapped[str] = mapped_column(Text)
    memory_type: Mapped[str] = mapped_column(Text, server_default="fact")
    embedding: Mapped[list[float] | None] = mapped_column(
        VECTOR(EMBEDDING_DIMENSIONS), deferred=True
    )
    embedding_model: Mapped[str | None] = mapped_column(Text)
    embedding_version: Mapped[int | None] = mapped_column(Integer)
    embedding_dimensions: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    temporal: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))


class KeywordRevision(Base):
    """Version each scope's keyword corpus independently of the serving process."""

    __tablename__ = "keyword_revisions"

    owner_id: Mapped[str] = mapped_column(Text, primary_key=True)
    scope_id: Mapped[str] = mapped_column(Text, primary_key=True)
    revision: Mapped[UUID] = mapped_column(nullable=False)


class MemoryEntity(ScopedRecord, Base):
    """Link a fact to a local entity mention without assigning a shared identity."""

    __tablename__ = "memory_entities"
    __table_args__ = (
        ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
            ondelete="CASCADE",
        ),
        Index("ix_memory_entities_memory_id", "memory_id"),
    )

    memory_id: Mapped[UUID]
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    aliases: Mapped[list[str]] = mapped_column(ARRAY(Text))


class MemoryVersion(ScopedRecord, Base):
    """Retain ordered fact snapshots with the source supporting each revision."""

    __tablename__ = "memory_versions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
        ),
        ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
        ),
        UniqueConstraint("memory_id", "version_number"),
        CheckConstraint("version_number > 0", name="positive_version"),
        CheckConstraint("btrim(content) <> ''", name="content_not_blank"),
        CheckConstraint("btrim(memory_type) <> ''", name="type_not_blank"),
        Index("ix_memory_versions_source_event_id", "source_event_id"),
    )

    memory_id: Mapped[UUID]
    source_event_id: Mapped[UUID]
    version_number: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    memory_type: Mapped[str] = mapped_column(Text, server_default="fact")
    temporal: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))


class MemoryOperation(ScopedRecord, Base):
    """Record lifecycle actions without embedding copies of sensitive fact text."""

    __tablename__ = "memory_operations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
        ),
        ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
        ),
        CheckConstraint("btrim(owner_id) <> ''", name="owner_not_blank"),
        CheckConstraint("btrim(scope_id) <> ''", name="scope_not_blank"),
        CheckConstraint(
            "operation IN ('add', 'correct', 'delete', 'support')",
            name="valid_operation",
        ),
        CheckConstraint("jsonb_typeof(details) = 'object'", name="details_object"),
        CheckConstraint(
            "memory_id IS NOT NULL OR source_event_id IS NOT NULL", name="has_subject"
        ),
        Index(
            "ix_memory_operations_owner_scope_created",
            "owner_id",
            "scope_id",
            "created_at",
        ),
        Index("ix_memory_operations_memory_id", "memory_id"),
        Index("ix_memory_operations_source_event_id", "source_event_id"),
    )

    memory_id: Mapped[UUID | None]
    source_event_id: Mapped[UUID | None]
    operation: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )

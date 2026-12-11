"""create scoped memory records

Revision ID: 0001
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply this schema revision."""
    op.create_table(
        "source_events",
        sa.Column("harness_id", sa.Text(), nullable=False),
        sa.Column("session_id", sa.Text(), nullable=True),
        sa.Column("external_event_id", sa.Text(), nullable=True),
        sa.Column("messages", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "btrim(harness_id) <> ''", name=op.f("ck_source_events_harness_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(owner_id) <> ''", name=op.f("ck_source_events_owner_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(scope_id) <> ''", name=op.f("ck_source_events_scope_not_blank")
        ),
        sa.CheckConstraint(
            "jsonb_typeof(messages) = 'array'",
            name=op.f("ck_source_events_messages_array"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_source_events")),
        sa.UniqueConstraint(
            "id", "owner_id", "scope_id", name=op.f("uq_source_events_id")
        ),
    )
    op.create_index(
        "ix_source_events_owner_scope_created",
        "source_events",
        ["owner_id", "scope_id", "created_at"],
        unique=False,
    )
    op.create_table(
        "memories",
        sa.Column("source_event_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("memory_type", sa.Text(), server_default="fact", nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "btrim(content) <> ''", name=op.f("ck_memories_content_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(memory_type) <> ''", name=op.f("ck_memories_type_not_blank")
        ),
        sa.ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
            name=op.f("fk_memories_source_event_id_source_events"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memories")),
        sa.UniqueConstraint("id", "owner_id", "scope_id", name=op.f("uq_memories_id")),
    )
    op.create_index(
        "ix_memories_owner_scope_created",
        "memories",
        ["owner_id", "scope_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_memories_source_event_id", "memories", ["source_event_id"], unique=False
    )
    op.create_table(
        "memory_operations",
        sa.Column("memory_id", sa.Uuid(), nullable=True),
        sa.Column("source_event_id", sa.Uuid(), nullable=True),
        sa.Column("operation", sa.Text(), nullable=False),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "btrim(owner_id) <> ''", name=op.f("ck_memory_operations_owner_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(scope_id) <> ''", name=op.f("ck_memory_operations_scope_not_blank")
        ),
        sa.CheckConstraint(
            "jsonb_typeof(details) = 'object'",
            name=op.f("ck_memory_operations_details_object"),
        ),
        sa.CheckConstraint(
            "operation IN ('add', 'correct', 'delete')",
            name=op.f("ck_memory_operations_valid_operation"),
        ),
        sa.CheckConstraint(
            "memory_id IS NOT NULL OR source_event_id IS NOT NULL",
            name=op.f("ck_memory_operations_has_subject"),
        ),
        sa.ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
            name=op.f("fk_memory_operations_memory_id_memories"),
        ),
        sa.ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
            name=op.f("fk_memory_operations_source_event_id_source_events"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memory_operations")),
    )
    op.create_index(
        "ix_memory_operations_memory_id",
        "memory_operations",
        ["memory_id"],
        unique=False,
    )
    op.create_index(
        "ix_memory_operations_owner_scope_created",
        "memory_operations",
        ["owner_id", "scope_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_memory_operations_source_event_id",
        "memory_operations",
        ["source_event_id"],
        unique=False,
    )
    op.create_table(
        "memory_versions",
        sa.Column("memory_id", sa.Uuid(), nullable=False),
        sa.Column("source_event_id", sa.Uuid(), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("memory_type", sa.Text(), server_default="fact", nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "btrim(content) <> ''", name=op.f("ck_memory_versions_content_not_blank")
        ),
        sa.CheckConstraint(
            "btrim(memory_type) <> ''", name=op.f("ck_memory_versions_type_not_blank")
        ),
        sa.CheckConstraint(
            "version_number > 0", name=op.f("ck_memory_versions_positive_version")
        ),
        sa.ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
            name=op.f("fk_memory_versions_memory_id_memories"),
        ),
        sa.ForeignKeyConstraint(
            ["source_event_id", "owner_id", "scope_id"],
            ["source_events.id", "source_events.owner_id", "source_events.scope_id"],
            name=op.f("fk_memory_versions_source_event_id_source_events"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_memory_versions")),
        sa.UniqueConstraint(
            "memory_id", "version_number", name=op.f("uq_memory_versions_memory_id")
        ),
    )
    op.create_index(
        "ix_memory_versions_source_event_id",
        "memory_versions",
        ["source_event_id"],
        unique=False,
    )


def downgrade() -> None:
    """Reverse this schema revision."""
    op.drop_index("ix_memory_versions_source_event_id", table_name="memory_versions")
    op.drop_table("memory_versions")
    op.drop_index(
        "ix_memory_operations_source_event_id", table_name="memory_operations"
    )
    op.drop_index(
        "ix_memory_operations_owner_scope_created", table_name="memory_operations"
    )
    op.drop_index("ix_memory_operations_memory_id", table_name="memory_operations")
    op.drop_table("memory_operations")
    op.drop_index("ix_memories_source_event_id", table_name="memories")
    op.drop_index("ix_memories_owner_scope_created", table_name="memories")
    op.drop_table("memories")
    op.drop_index("ix_source_events_owner_scope_created", table_name="source_events")
    op.drop_table("source_events")

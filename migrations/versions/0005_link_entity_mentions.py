"""Store scoped entity mentions alongside their supporting memories."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Make entity links optional for memories written before enrichment."""
    op.create_table(
        "memory_entities",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("memory_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("aliases", ARRAY(sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(
            ["memory_id", "owner_id", "scope_id"],
            ["memories.id", "memories.owner_id", "memories.scope_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memory_entities_memory_id", "memory_entities", ["memory_id"])


def downgrade() -> None:
    """Remove enrichment while retaining the underlying memories and sources."""
    op.drop_table("memory_entities")

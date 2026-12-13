"""Track keyed source ingestion and its completion."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add retry state while preserving existing source events."""
    op.add_column("source_events", sa.Column("idempotency_key", sa.Text()))
    op.add_column(
        "source_events", sa.Column("ingestion_completed_at", sa.DateTime(timezone=True))
    )
    op.create_unique_constraint(
        "uq_source_events_ingestion_key",
        "source_events",
        ["owner_id", "scope_id", "harness_id", "idempotency_key"],
    )
    op.create_check_constraint(
        op.f("ck_source_events_ingestion_requires_key"),
        "source_events",
        "ingestion_completed_at IS NULL OR idempotency_key IS NOT NULL",
    )


def downgrade() -> None:
    """Remove retry metadata without deleting any evidence or memories."""
    op.drop_constraint(
        op.f("ck_source_events_ingestion_requires_key"), "source_events", type_="check"
    )
    op.drop_constraint(
        "uq_source_events_ingestion_key", "source_events", type_="unique"
    )
    op.drop_column("source_events", "ingestion_completed_at")
    op.drop_column("source_events", "idempotency_key")

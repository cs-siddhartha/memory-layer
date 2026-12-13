"""Retain source-local dates and temporal evidence with facts and their revisions."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Allow old rows to retain unknown temporal metadata."""
    op.add_column("source_events", sa.Column("occurred_local_date", sa.Date()))
    op.add_column("memories", sa.Column("temporal", JSONB()))
    op.add_column("memory_versions", sa.Column("temporal", JSONB()))


def downgrade() -> None:
    """Remove temporal enrichment while preserving the source and fact text."""
    op.drop_column("memory_versions", "temporal")
    op.drop_column("memories", "temporal")
    op.drop_column("source_events", "occurred_local_date")

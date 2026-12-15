"""Index memory text for independent keyword retrieval."""

from alembic import op
from sqlalchemy import text

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Index existing and future facts with the same dictionary as search."""
    op.create_index(
        "ix_memories_content_fts",
        "memories",
        [text("to_tsvector('english'::regconfig, content)")],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_memories_content_fts", table_name="memories")

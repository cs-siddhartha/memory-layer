"""Store an optional pgvector representation of each current memory."""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add vectors and require their metadata to be present as a set."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("memories", sa.Column("embedding", VECTOR(1536)))
    op.add_column("memories", sa.Column("embedding_model", sa.Text()))
    op.add_column("memories", sa.Column("embedding_version", sa.Integer()))
    op.add_column("memories", sa.Column("embedding_dimensions", sa.Integer()))
    op.create_check_constraint(
        op.f("ck_memories_embedding_metadata"),
        "memories",
        "(embedding IS NULL AND embedding_model IS NULL AND embedding_version IS NULL "
        "AND embedding_dimensions IS NULL) OR "
        "(embedding IS NOT NULL AND embedding_model IS NOT NULL "
        "AND embedding_version IS NOT NULL AND embedding_version > 0 "
        "AND embedding_dimensions IS NOT NULL "
        "AND embedding_dimensions = vector_dims(embedding))",
    )


def downgrade() -> None:
    """Remove the memory columns without dropping a potentially shared extension."""
    op.drop_constraint(
        op.f("ck_memories_embedding_metadata"), "memories", type_="check"
    )
    for column in (
        "embedding_dimensions",
        "embedding_version",
        "embedding_model",
        "embedding",
    ):
        op.drop_column("memories", column)

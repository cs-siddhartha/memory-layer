"""Allow repeat source evidence to be recorded without revising memories."""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_CONSTRAINT = "ck_memory_operations_valid_operation"


def upgrade() -> None:
    """Extend the operation constraint to permit support records."""
    op.drop_constraint(op.f(_CONSTRAINT), "memory_operations", type_="check")
    op.create_check_constraint(
        op.f(_CONSTRAINT),
        "memory_operations",
        "operation IN ('add', 'correct', 'delete', 'support')",
    )


def downgrade() -> None:
    """Remove support links that the previous operation constraint cannot represent."""
    op.execute("DELETE FROM memory_operations WHERE operation = 'support'")
    op.drop_constraint(op.f(_CONSTRAINT), "memory_operations", type_="check")
    op.create_check_constraint(
        op.f(_CONSTRAINT),
        "memory_operations",
        "operation IN ('add', 'correct', 'delete')",
    )

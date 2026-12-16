"""Replace the PostgreSQL text index with transactional BM25S cache revisions."""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Invalidate the affected keyword corpus in the same transaction as writes."""
    op.create_table(
        "keyword_revisions",
        sa.Column("owner_id", sa.Text(), primary_key=True),
        sa.Column("scope_id", sa.Text(), primary_key=True),
        sa.Column("revision", sa.Uuid(), nullable=False),
    )
    op.execute("LOCK TABLE memories IN SHARE ROW EXCLUSIVE MODE")
    op.execute("""
        INSERT INTO keyword_revisions (owner_id, scope_id, revision)
        SELECT owner_id, scope_id, gen_random_uuid()
        FROM memories GROUP BY owner_id, scope_id
    """)
    op.execute("""
        CREATE FUNCTION refresh_keyword_revision() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'UPDATE' AND
                (OLD.owner_id, OLD.scope_id, OLD.content) IS NOT DISTINCT FROM
                (NEW.owner_id, NEW.scope_id, NEW.content) THEN
                RETURN NULL;
            END IF;

            INSERT INTO keyword_revisions (owner_id, scope_id, revision)
            SELECT owner_id, scope_id, gen_random_uuid()
            FROM (VALUES (OLD.owner_id, OLD.scope_id), (NEW.owner_id, NEW.scope_id))
                AS scopes(owner_id, scope_id)
            WHERE owner_id IS NOT NULL
            GROUP BY owner_id, scope_id
            ORDER BY owner_id, scope_id
            ON CONFLICT (owner_id, scope_id) DO UPDATE SET revision = EXCLUDED.revision;
            RETURN NULL;
        END;
        $$
    """)
    op.execute("""
        CREATE TRIGGER refresh_keyword_revision
        AFTER INSERT OR DELETE OR UPDATE OF owner_id, scope_id, content ON memories
        FOR EACH ROW EXECUTE FUNCTION refresh_keyword_revision()
    """)
    op.drop_index("ix_memories_content_fts", table_name="memories")


def downgrade() -> None:
    """Restore the index used by the previous release."""
    op.execute("DROP TRIGGER refresh_keyword_revision ON memories")
    op.execute("DROP FUNCTION refresh_keyword_revision()")
    op.drop_table("keyword_revisions")
    op.create_index(
        "ix_memories_content_fts",
        "memories",
        [sa.text("to_tsvector('english'::regconfig, content)")],
        postgresql_using="gin",
    )

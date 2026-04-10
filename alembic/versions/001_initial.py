"""Initial schema: users, datasets, embeddings, queries, insights

Revision ID: 001_initial
Revises:
Create Date: 2024-01-01 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from alembic import op

revision: str = "001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Vector dimension must match VECTOR_DIMENSION in your .env:
#   all-MiniLM-L6-v2        (local, free)  → 384
#   text-embedding-3-small  (OpenAI, paid) → 1536
# Default here is 384 for local/free setup.
VECTOR_DIM = 384


def upgrade() -> None:
    # pgvector extension — already enabled on Supabase; IF NOT EXISTS is safe
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # ── users ──────────────────────────────────────────────────────────────
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("full_name", sa.String(255), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # ── datasets ───────────────────────────────────────────────────────────
    op.create_table(
        "datasets",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("schema_info", postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column("row_count", sa.Integer(), nullable=True, server_default="0"),
        sa.Column("file_path", sa.String(500), nullable=True),
        sa.Column("table_name", sa.String(255), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_datasets_owner_id", "datasets", ["owner_id"])

    # ── data_embeddings ────────────────────────────────────────────────────
    op.create_table(
        "data_embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "dataset_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_type", sa.String(50), nullable=True),
        sa.Column("embedding", sa.Text(), nullable=True),   # overridden below
        sa.Column("metadata", postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.execute(
        f"ALTER TABLE data_embeddings ALTER COLUMN embedding "
        f"TYPE vector({VECTOR_DIM}) USING NULL::vector({VECTOR_DIM})"
    )
    op.create_index("ix_data_embeddings_dataset_id", "data_embeddings", ["dataset_id"])

    # ── analytics_queries ──────────────────────────────────────────────────
    op.create_table(
        "analytics_queries",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "dataset_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("datasets.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("natural_language_query", sa.Text(), nullable=False),
        sa.Column("generated_sql", sa.Text(), nullable=True),
        sa.Column("query_result", postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column("insight_text", sa.Text(), nullable=True),
        sa.Column("chart_config", postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "status",
            sa.Enum("pending", "processing", "completed", "failed", name="querystatus"),
            nullable=True,
            server_default="pending",
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("execution_time_ms", sa.Float(), nullable=True),
        sa.Column("tokens_used", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_analytics_queries_user_id", "analytics_queries", ["user_id"])
    op.create_index("ix_analytics_queries_dataset_id", "analytics_queries", ["dataset_id"])

    # ── business_insights ──────────────────────────────────────────────────
    op.create_table(
        "business_insights",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("insight_text", sa.Text(), nullable=False),
        sa.Column("category", sa.String(100), nullable=True),
        sa.Column("tags", postgresql.ARRAY(sa.String()), nullable=True),
        sa.Column("embedding", sa.Text(), nullable=True),   # overridden below
        sa.Column(
            "source_query_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analytics_queries.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "dataset_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("datasets.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("upvotes", sa.Integer(), nullable=True, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.execute(
        f"ALTER TABLE business_insights ALTER COLUMN embedding "
        f"TYPE vector({VECTOR_DIM}) USING NULL::vector({VECTOR_DIM})"
    )
    op.create_index("ix_business_insights_dataset_id", "business_insights", ["dataset_id"])


def downgrade() -> None:
    op.drop_table("business_insights")
    op.drop_table("analytics_queries")
    op.execute("DROP TYPE IF EXISTS querystatus")
    op.drop_table("data_embeddings")
    op.drop_table("datasets")
    op.drop_table("users")
    op.execute("DROP EXTENSION IF EXISTS vector")

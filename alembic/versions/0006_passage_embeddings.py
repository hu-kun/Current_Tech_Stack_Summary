"""passage embeddings

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-23

Stores one embedding per description passage for semantic retrieval. Vectors
use a portable double precision[] column; when the pgvector extension is
available it is enabled (best effort) so retrieval can cast the column to
vector and order by the pgvector distance operator.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, DOUBLE_PRECISION
from sqlalchemy.exc import SQLAlchemyError


# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: Union[str, Sequence[str], None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _try_enable_pgvector() -> None:
    """Enable pgvector when the server offers it; otherwise keep going.

    Tests and minimal local databases may not ship the extension. Retrieval
    falls back to computing cosine similarity in Python in that case.
    """
    bind = op.get_bind()
    available = bind.execute(
        sa.text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
    ).scalar()
    if not available:
        return
    try:
        with bind.begin_nested():
            op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except SQLAlchemyError:
        pass


def upgrade() -> None:
    _try_enable_pgvector()
    op.create_table(
        "passage_embeddings",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("description_hash", sa.Text(), nullable=False),
        sa.Column("passage_index", sa.Integer(), nullable=False),
        sa.Column("passage_text", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column(
            "embedding",
            ARRAY(DOUBLE_PRECISION),
            nullable=False,
        ),
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_passage_embeddings")),
        sa.UniqueConstraint(
            "description_hash",
            "passage_index",
            "embedding_model",
            name="uq_passage_embeddings_description_index_model",
        ),
        sa.CheckConstraint("dim > 0", name=op.f("ck_passage_embeddings_dim_positive")),
        sa.CheckConstraint(
            "passage_index >= 0",
            name=op.f("ck_passage_embeddings_passage_index_nonnegative"),
        ),
    )
    op.create_index(
        "ix_passage_embeddings_description_hash",
        "passage_embeddings",
        ["description_hash"],
    )
    op.create_index(
        "ix_passage_embeddings_model", "passage_embeddings", ["embedding_model"]
    )


def downgrade() -> None:
    op.drop_index("ix_passage_embeddings_model", table_name="passage_embeddings")
    op.drop_index(
        "ix_passage_embeddings_description_hash", table_name="passage_embeddings"
    )
    op.drop_table("passage_embeddings")

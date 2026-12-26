"""Versioned qualification extractions with groups, spans and failures

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-25
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0008"
down_revision: Union[str, Sequence[str], None] = "0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "qualification_extractions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("description_hash", sa.Text(), nullable=False),
        sa.Column("extraction_version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("extracted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("abstain_reason", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_qualification_extractions")),
        sa.UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_qualification_extractions_description_version_model",
        ),
    )
    op.create_table(
        "qualification_claims",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("qualification_extraction_id", sa.BigInteger(), nullable=False),
        sa.Column("skill_key", sa.Text(), nullable=False),
        sa.Column("skill_name", sa.Text(), nullable=False),
        sa.Column("raw_skill", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("group_id", sa.Text(), nullable=False),
        sa.Column("evidence_text", sa.Text(), nullable=False),
        sa.Column("source_start", sa.Integer(), nullable=False),
        sa.Column("source_end", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["qualification_extraction_id"],
            ["qualification_extractions.id"],
            name=op.f(
                "fk_qualification_claims_qualification_extraction_id_qualification_extractions"
            ),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_qualification_claims")),
        sa.UniqueConstraint(
            "qualification_extraction_id",
            "kind",
            "group_id",
            "skill_key",
            name="uq_qualification_claims_extraction_kind_group_skill",
        ),
        sa.CheckConstraint(
            "kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name=op.f("ck_qualification_claims_kind_valid"),
        ),
        sa.CheckConstraint(
            "source_start >= 0",
            name=op.f("ck_qualification_claims_source_start_nonnegative"),
        ),
        sa.CheckConstraint(
            "source_end > source_start",
            name=op.f("ck_qualification_claims_span_valid"),
        ),
    )
    op.create_index(
        "ix_qualification_claims_extraction_id",
        "qualification_claims",
        ["qualification_extraction_id"],
    )
    op.create_index(
        "ix_qualification_claims_skill_key",
        "qualification_claims",
        ["skill_key"],
    )
    op.create_table(
        "qualification_failures",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("description_hash", sa.Text(), nullable=False),
        sa.Column("extraction_version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("first_failed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_failed_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_qualification_failures")),
        sa.UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_qualification_failures_description_version_model",
        ),
    )


def downgrade() -> None:
    op.drop_table("qualification_failures")
    op.drop_index(
        "ix_qualification_claims_skill_key", table_name="qualification_claims"
    )
    op.drop_index(
        "ix_qualification_claims_extraction_id", table_name="qualification_claims"
    )
    op.drop_table("qualification_claims")
    op.drop_table("qualification_extractions")

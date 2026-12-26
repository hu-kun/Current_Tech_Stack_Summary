"""Skill Lab reproducible snapshots, claims, rollups and local reviews

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-25
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0007"
down_revision: Union[str, Sequence[str], None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "analysis_snapshots",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("snapshot_key", sa.Text(), nullable=False),
        sa.Column("run_id", sa.BigInteger(), nullable=True),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column("scope_label", sa.Text(), nullable=False),
        sa.Column("scope_version", sa.Text(), nullable=False),
        sa.Column("observed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("extractor_version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("vocabulary_hash", sa.Text(), nullable=False),
        sa.Column("dedup_version", sa.Text(), nullable=False),
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("coverage", sa.JSON(), nullable=True),
        sa.Column("scope_rules", sa.JSON(), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["collection_runs.id"],
            name=op.f("fk_analysis_snapshots_run_id_collection_runs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_analysis_snapshots")),
        sa.UniqueConstraint("snapshot_key", name="uq_analysis_snapshots_snapshot_key"),
        sa.CheckConstraint(
            "state IN ('building', 'complete', 'published', 'incomplete', 'failed')",
            name=op.f("ck_analysis_snapshots_state_valid"),
        ),
    )
    op.create_index(
        "ix_analysis_snapshots_scope_state",
        "analysis_snapshots",
        ["scope_id", "state"],
    )
    op.create_index(
        "ix_analysis_snapshots_observed_at",
        "analysis_snapshots",
        ["observed_at_utc"],
    )

    op.create_table(
        "snapshot_members",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("snapshot_id", sa.BigInteger(), nullable=False),
        sa.Column("posting_id", sa.BigInteger(), nullable=False),
        sa.Column("posting_version_id", sa.BigInteger(), nullable=False),
        sa.Column("description_hash", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_posting_id", sa.Text(), nullable=False),
        sa.Column("company", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("location", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("description_text", sa.Text(), nullable=False),
        sa.Column("source_first_published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source_updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("first_observed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_observed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("role_flags", sa.JSON(), nullable=True),
        sa.Column("role_rules", sa.JSON(), nullable=True),
        sa.Column("location_rule", sa.Text(), nullable=True),
        sa.Column("eligibility_reason", sa.Text(), nullable=True),
        sa.Column("extraction_id", sa.BigInteger(), nullable=True),
        sa.Column("extraction_status", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["analysis_snapshots.id"],
            name=op.f("fk_snapshot_members_snapshot_id_analysis_snapshots"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["posting_id"],
            ["job_postings.id"],
            name=op.f("fk_snapshot_members_posting_id_job_postings"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["posting_version_id"],
            ["posting_versions.id"],
            name=op.f("fk_snapshot_members_posting_version_id_posting_versions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_snapshot_members")),
        sa.UniqueConstraint(
            "snapshot_id", "posting_id", name="uq_snapshot_members_snapshot_posting"
        ),
        sa.CheckConstraint(
            "extraction_status IN ('valid', 'missing', 'unresolved', 'abstained')",
            name=op.f("ck_snapshot_members_extraction_status_valid"),
        ),
    )
    op.create_index(
        "ix_snapshot_members_snapshot_id", "snapshot_members", ["snapshot_id"]
    )
    op.create_index(
        "ix_snapshot_members_posting_id", "snapshot_members", ["posting_id"]
    )

    op.create_table(
        "snapshot_claims",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("snapshot_id", sa.BigInteger(), nullable=False),
        sa.Column("member_id", sa.BigInteger(), nullable=False),
        sa.Column("posting_id", sa.BigInteger(), nullable=False),
        sa.Column("group_id", sa.Text(), nullable=False),
        sa.Column("skill_key", sa.Text(), nullable=False),
        sa.Column("skill_name", sa.Text(), nullable=False),
        sa.Column("raw_skill", sa.Text(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("source_span", sa.Text(), nullable=True),
        sa.Column("source_start", sa.Integer(), nullable=True),
        sa.Column("source_end", sa.Integer(), nullable=True),
        sa.Column("source_version", sa.Text(), nullable=False),
        sa.Column("description_hash", sa.Text(), nullable=False),
        sa.Column("review_state", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["analysis_snapshots.id"],
            name=op.f("fk_snapshot_claims_snapshot_id_analysis_snapshots"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["member_id"],
            ["snapshot_members.id"],
            name=op.f("fk_snapshot_claims_member_id_snapshot_members"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_snapshot_claims")),
        sa.UniqueConstraint(
            "snapshot_id",
            "posting_id",
            "group_id",
            "skill_key",
            "kind",
            name="uq_snapshot_claims_member_group_skill_kind",
        ),
        sa.CheckConstraint(
            "kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name=op.f("ck_snapshot_claims_claim_kind_valid"),
        ),
        sa.CheckConstraint(
            "review_state IN ('unreviewed', 'flagged', 'confirmed')",
            name=op.f("ck_snapshot_claims_review_state_valid"),
        ),
    )
    op.create_index(
        "ix_snapshot_claims_snapshot_id", "snapshot_claims", ["snapshot_id"]
    )
    op.create_index(
        "ix_snapshot_claims_posting_id", "snapshot_claims", ["posting_id"]
    )
    op.create_index(
        "ix_snapshot_claims_skill_key", "snapshot_claims", ["skill_key"]
    )

    op.create_table(
        "skill_rollups",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("snapshot_id", sa.BigInteger(), nullable=False),
        sa.Column("cohort", sa.Text(), nullable=False),
        sa.Column("skill_key", sa.Text(), nullable=False),
        sa.Column("skill_name", sa.Text(), nullable=False),
        sa.Column("comparable_n", sa.Integer(), nullable=False),
        sa.Column("extracted_n", sa.Integer(), nullable=False),
        sa.Column("scorable_n", sa.Integer(), nullable=False),
        sa.Column("required_n", sa.Integer(), nullable=False),
        sa.Column("preferred_n", sa.Integer(), nullable=False),
        sa.Column("alternative_n", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["analysis_snapshots.id"],
            name=op.f("fk_skill_rollups_snapshot_id_analysis_snapshots"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_skill_rollups")),
        sa.UniqueConstraint(
            "snapshot_id",
            "cohort",
            "skill_key",
            name="uq_skill_rollups_snapshot_cohort_skill",
        ),
    )
    op.create_index("ix_skill_rollups_snapshot_id", "skill_rollups", ["snapshot_id"])

    op.create_table(
        "published_scopes",
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column("snapshot_id", sa.BigInteger(), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["analysis_snapshots.id"],
            name=op.f("fk_published_scopes_snapshot_id_analysis_snapshots"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("scope_id", name=op.f("pk_published_scopes")),
    )
    op.create_index(
        "ix_published_scopes_snapshot_id", "published_scopes", ["snapshot_id"]
    )

    op.create_table(
        "review_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("snapshot_id", sa.BigInteger(), nullable=False),
        sa.Column("posting_id", sa.BigInteger(), nullable=False),
        sa.Column("claim_id", sa.BigInteger(), nullable=False),
        sa.Column("prior_kind", sa.Text(), nullable=False),
        sa.Column("proposed_kind", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("reviewer_type", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["snapshot_id"],
            ["analysis_snapshots.id"],
            name=op.f("fk_review_events_snapshot_id_analysis_snapshots"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["snapshot_claims.id"],
            name=op.f("fk_review_events_claim_id_snapshot_claims"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_review_events")),
        sa.CheckConstraint(
            "proposed_kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name=op.f("ck_review_events_proposed_kind_valid"),
        ),
    )
    op.create_index(
        "ix_review_events_snapshot_id", "review_events", ["snapshot_id"]
    )
    op.create_index("ix_review_events_claim_id", "review_events", ["claim_id"])


def downgrade() -> None:
    op.drop_index("ix_review_events_claim_id", table_name="review_events")
    op.drop_index("ix_review_events_snapshot_id", table_name="review_events")
    op.drop_table("review_events")
    op.drop_index("ix_published_scopes_snapshot_id", table_name="published_scopes")
    op.drop_table("published_scopes")
    op.drop_index("ix_skill_rollups_snapshot_id", table_name="skill_rollups")
    op.drop_table("skill_rollups")
    op.drop_index("ix_snapshot_claims_skill_key", table_name="snapshot_claims")
    op.drop_index("ix_snapshot_claims_posting_id", table_name="snapshot_claims")
    op.drop_index("ix_snapshot_claims_snapshot_id", table_name="snapshot_claims")
    op.drop_table("snapshot_claims")
    op.drop_index("ix_snapshot_members_posting_id", table_name="snapshot_members")
    op.drop_index("ix_snapshot_members_snapshot_id", table_name="snapshot_members")
    op.drop_table("snapshot_members")
    op.drop_index(
        "ix_analysis_snapshots_observed_at", table_name="analysis_snapshots"
    )
    op.drop_index(
        "ix_analysis_snapshots_scope_state", table_name="analysis_snapshots"
    )
    op.drop_table("analysis_snapshots")

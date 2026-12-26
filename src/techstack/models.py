from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Text,
    UniqueConstraint,
    func,
)
from typing import Any
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class CollectionRun(Base):
    """One execution of the collection command across the configured boards."""

    __tablename__ = "collection_runs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    boards_configured: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    boards_succeeded: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    boards_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_fetched: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_new: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_changed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_unchanged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_relisted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_unlisted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_summary: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'succeeded', 'partial', 'failed')",
            name="status_valid",
        ),
    )


class BoardFetch(Base):
    """Outcome of fetching one board during a collection run."""

    __tablename__ = "board_fetches"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("collection_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    board_token: Mapped[str] = mapped_column(Text, nullable=False)
    company: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    http_status: Mapped[int | None] = mapped_column(Integer)
    postings_fetched: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_new: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_changed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_unchanged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_relisted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    postings_unlisted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    warnings: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("run_id", "board_token", name="uq_board_fetches_run_board"),
        CheckConstraint("status IN ('succeeded', 'failed')", name="status_valid"),
        Index("ix_board_fetches_run_id", "run_id"),
        Index("ix_board_fetches_board_started", "board_token", "started_at"),
    )


class JobPosting(Base):
    """Current state of a posting, unique per source and source posting ID."""

    __tablename__ = "job_postings"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    source_posting_id: Mapped[str] = mapped_column(Text, nullable=False)
    board_token: Mapped[str] = mapped_column(Text, nullable=False)
    company: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str] = mapped_column(Text, nullable=False, default="")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    description_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_first_published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    source_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    first_seen_run_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("collection_runs.id", ondelete="SET NULL")
    )
    last_seen_run_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("collection_runs.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    versions: Mapped[list[PostingVersion]] = relationship(
        back_populates="posting",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PostingVersion.id",
    )
    observations: Mapped[list[PostingObservation]] = relationship(
        back_populates="posting",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PostingObservation.id",
    )

    __table_args__ = (
        UniqueConstraint(
            "source", "source_posting_id", name="uq_job_postings_source_posting_id"
        ),
        Index("ix_job_postings_board_active", "board_token", "is_active"),
        Index("ix_job_postings_company", "company"),
        Index("ix_job_postings_description_hash", "description_hash"),
    )


class PostingVersion(Base):
    """A snapshot of a posting's description and listing fields.

    A new version is stored whenever the description, title, location, or URL
    changes. Reverting to an earlier description creates another version row.
    """

    __tablename__ = "posting_versions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    posting_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("job_postings.id", ondelete="CASCADE"),
        nullable=False,
    )
    snapshot_hash: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str] = mapped_column(Text, nullable=False, default="")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    description_html: Mapped[str] = mapped_column(Text, nullable=False, default="")
    description_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_first_published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    source_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    posting: Mapped[JobPosting] = relationship(back_populates="versions")

    __table_args__ = (
        Index("ix_posting_versions_posting_id", "posting_id"),
        Index(
            "ix_posting_versions_description_hash",
            "description_hash",
        ),
        Index("ix_posting_versions_snapshot", "posting_id", "snapshot_hash"),
    )


class PostingObservation(Base):
    """Evidence that a posting was listed when a board was collected."""

    __tablename__ = "posting_observations"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    posting_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("job_postings.id", ondelete="CASCADE"),
        nullable=False,
    )
    run_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("collection_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    board_token: Mapped[str] = mapped_column(Text, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    posting: Mapped[JobPosting] = relationship(back_populates="observations")

    __table_args__ = (
        UniqueConstraint(
            "posting_id", "run_id", name="uq_posting_observations_posting_run"
        ),
        Index("ix_posting_observations_posting_id", "posting_id"),
        Index("ix_posting_observations_run_id", "run_id"),
        Index("ix_posting_observations_observed_at", "observed_at"),
    )


class DuplicateCandidate(Base):
    """A pair of postings flagged as a likely cross-post for manual review.

    Confirming or rejecting a candidate only changes this row. The original
    postings, their versions, and their source URLs are never merged or
    deleted, so both source links remain available.
    """

    __tablename__ = "duplicate_candidates"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    posting_a_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("job_postings.id", ondelete="CASCADE"),
        nullable=False,
    )
    posting_b_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("job_postings.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    score: Mapped[float] = mapped_column(Double, nullable=False)
    title_similarity: Mapped[float] = mapped_column(Double, nullable=False)
    location_similarity: Mapped[float] = mapped_column(Double, nullable=False)
    description_similarity: Mapped[float] = mapped_column(Double, nullable=False)
    first_flagged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    review_note: Mapped[str | None] = mapped_column(Text)
    # Posting snapshot hashes at review time. A decision applies only while
    # both postings still match these snapshots; otherwise it needs re-review.
    reviewed_snapshot_a: Mapped[str | None] = mapped_column(Text)
    reviewed_snapshot_b: Mapped[str | None] = mapped_column(Text)

    posting_a: Mapped[JobPosting] = relationship(
        foreign_keys=[posting_a_id], lazy="joined"
    )
    posting_b: Mapped[JobPosting] = relationship(
        foreign_keys=[posting_b_id], lazy="joined"
    )

    __table_args__ = (
        UniqueConstraint(
            "posting_a_id", "posting_b_id", name="uq_duplicate_candidates_pair"
        ),
        CheckConstraint("posting_a_id < posting_b_id", name="pair_order"),
        CheckConstraint(
            "status IN ('pending', 'confirmed', 'rejected')", name="status_valid"
        ),
        Index("ix_duplicate_candidates_status", "status"),
        Index("ix_duplicate_candidates_posting_b_id", "posting_b_id"),
    )


class PostingExtraction(Base):
    """Validated extraction for one description hash and extraction version."""

    __tablename__ = "posting_extractions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    role: Mapped[str | None] = mapped_column(Text)
    role_evidence: Mapped[str | None] = mapped_column(Text)
    seniority: Mapped[str | None] = mapped_column(Text)
    seniority_evidence: Mapped[str | None] = mapped_column(Text)
    min_years_experience: Mapped[int | None] = mapped_column(Integer)
    experience_requirement: Mapped[str | None] = mapped_column(Text)
    experience_evidence: Mapped[str | None] = mapped_column(Text)

    skills: Mapped[list[ExtractionSkill]] = relationship(
        back_populates="extraction",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ExtractionSkill.id",
    )

    __table_args__ = (
        UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_posting_extractions_description_version_model",
        ),
    )


class ExtractionSkill(Base):
    """One required or preferred skill with its supporting passage."""

    __tablename__ = "extraction_skills"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    extraction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("posting_extractions.id", ondelete="CASCADE"),
        nullable=False,
    )
    skill_key: Mapped[str] = mapped_column(Text, nullable=False)
    skill_name: Mapped[str] = mapped_column(Text, nullable=False)
    raw_skill: Mapped[str] = mapped_column(Text, nullable=False)
    requirement: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)

    extraction: Mapped[PostingExtraction] = relationship(back_populates="skills")

    __table_args__ = (
        UniqueConstraint(
            "extraction_id",
            "requirement",
            "skill_key",
            name="uq_extraction_skills_extraction_requirement_skill",
        ),
        CheckConstraint(
            "requirement IN ('required', 'preferred')", name="requirement_valid"
        ),
        Index("ix_extraction_skills_extraction_id", "extraction_id"),
        Index("ix_extraction_skills_skill_key", "skill_key"),
    )


class ExtractionFailure(Base):
    """Most recent failed extraction attempt for a description/version/model."""

    __tablename__ = "extraction_failures"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    last_error: Mapped[str] = mapped_column(Text, nullable=False)
    first_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_extraction_failures_description_version_model",
        ),
    )


class AnalysisSnapshot(Base):
    """One pinned, reproducible analysis build for a scope and configuration."""

    __tablename__ = "analysis_snapshots"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    snapshot_key: Mapped[str] = mapped_column(Text, nullable=False)
    run_id: Mapped[int | None] = mapped_column(
        BigInteger,
        ForeignKey("collection_runs.id", ondelete="SET NULL"),
    )
    scope_id: Mapped[str] = mapped_column(Text, nullable=False)
    scope_label: Mapped[str] = mapped_column(Text, nullable=False, default="")
    scope_version: Mapped[str] = mapped_column(Text, nullable=False)
    observed_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    extractor_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    vocabulary_hash: Mapped[str] = mapped_column(Text, nullable=False)
    dedup_version: Mapped[str] = mapped_column(Text, nullable=False)
    provenance: Mapped[str] = mapped_column(
        Text, nullable=False, default="collected", server_default="collected"
    )
    fixture_id: Mapped[str | None] = mapped_column(Text)
    state: Mapped[str] = mapped_column(Text, nullable=False, default="building")
    coverage: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    scope_rules: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error_summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("snapshot_key", name="uq_analysis_snapshots_snapshot_key"),
        CheckConstraint(
            "state IN ('building', 'complete', 'published', 'incomplete', 'failed')",
            name="state_valid",
        ),
        CheckConstraint(
            "provenance IN ('collected', 'synthetic_demo')",
            name="provenance_valid",
        ),
        Index("ix_analysis_snapshots_scope_state", "scope_id", "state"),
        Index("ix_analysis_snapshots_observed_at", "observed_at_utc"),
    )


class SnapshotMember(Base):
    """One pinned representative posting in a snapshot."""

    __tablename__ = "snapshot_members"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("analysis_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    posting_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("job_postings.id", ondelete="CASCADE"),
        nullable=False,
    )
    posting_version_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("posting_versions.id", ondelete="CASCADE"),
        nullable=False,
    )
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    source_posting_id: Mapped[str] = mapped_column(Text, nullable=False)
    company: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str] = mapped_column(Text, nullable=False, default="")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    description_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_first_published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    source_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    first_observed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    last_observed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    role_flags: Mapped[list[str] | None] = mapped_column(JSON)
    role_rules: Mapped[dict[str, str] | None] = mapped_column(JSON)
    location_rule: Mapped[str | None] = mapped_column(Text)
    eligibility_reason: Mapped[str | None] = mapped_column(Text)
    extraction_id: Mapped[int | None] = mapped_column(BigInteger)
    extraction_status: Mapped[str] = mapped_column(
        Text, nullable=False, default="missing"
    )

    __table_args__ = (
        UniqueConstraint(
            "snapshot_id", "posting_id", name="uq_snapshot_members_snapshot_posting"
        ),
        CheckConstraint(
            "extraction_status IN ('valid', 'missing', 'unresolved', 'abstained')",
            name="extraction_status_valid",
        ),
        Index("ix_snapshot_members_snapshot_id", "snapshot_id"),
        Index("ix_snapshot_members_posting_id", "posting_id"),
    )


class SnapshotClaim(Base):
    """An immutable claim copied into a snapshot for historical replay."""

    __tablename__ = "snapshot_claims"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("analysis_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    member_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("snapshot_members.id", ondelete="CASCADE"),
        nullable=False,
    )
    posting_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    group_id: Mapped[str] = mapped_column(Text, nullable=False)
    skill_key: Mapped[str] = mapped_column(Text, nullable=False)
    skill_name: Mapped[str] = mapped_column(Text, nullable=False)
    raw_skill: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    source_span: Mapped[str | None] = mapped_column(Text)
    source_start: Mapped[int | None] = mapped_column(Integer)
    source_end: Mapped[int | None] = mapped_column(Integer)
    source_version: Mapped[str] = mapped_column(Text, nullable=False)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    review_state: Mapped[str] = mapped_column(
        Text, nullable=False, default="unreviewed"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "snapshot_id",
            "posting_id",
            "group_id",
            "skill_key",
            "kind",
            name="uq_snapshot_claims_member_group_skill_kind",
        ),
        CheckConstraint(
            "kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name="claim_kind_valid",
        ),
        CheckConstraint(
            "review_state IN ('unreviewed', 'flagged', 'confirmed')",
            name="review_state_valid",
        ),
        Index("ix_snapshot_claims_snapshot_id", "snapshot_id"),
        Index("ix_snapshot_claims_posting_id", "posting_id"),
        Index("ix_snapshot_claims_skill_key", "skill_key"),
    )


class SkillRollup(Base):
    """One skill counter row per snapshot and cohort."""

    __tablename__ = "skill_rollups"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("analysis_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    cohort: Mapped[str] = mapped_column(Text, nullable=False)
    skill_key: Mapped[str] = mapped_column(Text, nullable=False)
    skill_name: Mapped[str] = mapped_column(Text, nullable=False)
    comparable_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extracted_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    scorable_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    required_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    preferred_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    alternative_n: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    __table_args__ = (
        UniqueConstraint(
            "snapshot_id", "cohort", "skill_key", name="uq_skill_rollups_snapshot_cohort_skill"
        ),
        Index("ix_skill_rollups_snapshot_id", "snapshot_id"),
    )


class PublishedScope(Base):
    """Pointer to the currently published snapshot for one configured scope."""

    __tablename__ = "published_scopes"

    scope_id: Mapped[str] = mapped_column(Text, primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("analysis_snapshots.id", ondelete="RESTRICT"),
        nullable=False,
    )
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        Index("ix_published_scopes_snapshot_id", "snapshot_id"),
    )


class ReviewEvent(Base):
    """Append-only local review decision; original claims stay unchanged."""

    __tablename__ = "review_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    snapshot_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("analysis_snapshots.id", ondelete="CASCADE"),
        nullable=False,
    )
    posting_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    claim_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("snapshot_claims.id", ondelete="CASCADE"),
        nullable=False,
    )
    prior_kind: Mapped[str] = mapped_column(Text, nullable=False)
    proposed_kind: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reviewer_type: Mapped[str] = mapped_column(
        Text, nullable=False, default="local_private"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "proposed_kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name="proposed_kind_valid",
        ),
        Index("ix_review_events_snapshot_id", "snapshot_id"),
        Index("ix_review_events_claim_id", "claim_id"),
    )


class QualificationExtraction(Base):
    """Versioned qualification extraction cached independently of skills-v3."""

    __tablename__ = "qualification_extractions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    abstain_reason: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    total_tokens: Mapped[int | None] = mapped_column(Integer)

    claims: Mapped[list[QualificationClaim]] = relationship(
        back_populates="extraction",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="QualificationClaim.id",
    )

    __table_args__ = (
        UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_qualification_extractions_description_version_model",
        ),
    )


class QualificationClaim(Base):
    """One qualification claim with a modality, alternative group and exact span."""

    __tablename__ = "qualification_claims"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    qualification_extraction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("qualification_extractions.id", ondelete="CASCADE"),
        nullable=False,
    )
    skill_key: Mapped[str] = mapped_column(Text, nullable=False)
    skill_name: Mapped[str] = mapped_column(Text, nullable=False)
    raw_skill: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    group_id: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_start: Mapped[int] = mapped_column(Integer, nullable=False)
    source_end: Mapped[int] = mapped_column(Integer, nullable=False)

    extraction: Mapped[QualificationExtraction] = relationship(
        back_populates="claims"
    )

    __table_args__ = (
        UniqueConstraint(
            "qualification_extraction_id",
            "kind",
            "group_id",
            "skill_key",
            name="uq_qualification_claims_extraction_kind_group_skill",
        ),
        CheckConstraint(
            "kind IN ('required', 'preferred', 'duty', 'example', 'unresolved')",
            name="kind_valid",
        ),
        CheckConstraint("source_start >= 0", name="source_start_nonnegative"),
        CheckConstraint("source_end > source_start", name="span_valid"),
        Index(
            "ix_qualification_claims_extraction_id",
            "qualification_extraction_id",
        ),
        Index("ix_qualification_claims_skill_key", "skill_key"),
    )


class QualificationFailure(Base):
    """Most recent failed qualification extraction attempt."""

    __tablename__ = "qualification_failures"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_version: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    last_error: Mapped[str] = mapped_column(Text, nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    first_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_failed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "description_hash",
            "extraction_version",
            "model",
            name="uq_qualification_failures_description_version_model",
        ),
    )


class PassageEmbedding(Base):
    """Embedding for one passage of a description, cached by hash and model.

    Embeddings are generated by the separate embedding step (not DeepSeek) and
    keyed to the same ``description_hash`` as postings and extractions, so a
    changed description naturally needs new passages. Vectors are stored as a
    portable ``double precision[]``; when the pgvector extension is installed
    the retrieval query casts them to ``vector`` for SQL similarity search.
    """

    __tablename__ = "passage_embeddings"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    description_hash: Mapped[str] = mapped_column(Text, nullable=False)
    passage_index: Mapped[int] = mapped_column(Integer, nullable=False)
    passage_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        ARRAY(Double), nullable=False
    )
    embedded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "description_hash",
            "passage_index",
            "embedding_model",
            name="uq_passage_embeddings_description_index_model",
        ),
        CheckConstraint("dim > 0", name="dim_positive"),
        CheckConstraint("passage_index >= 0", name="passage_index_nonnegative"),
        Index("ix_passage_embeddings_description_hash", "description_hash"),
        Index("ix_passage_embeddings_model", "embedding_model"),
    )

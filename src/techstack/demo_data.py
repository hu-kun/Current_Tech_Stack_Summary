"""Reproducible, atomic, public-safe Skill Lab demo seeding.

The seed runs in one database transaction guarded by a PostgreSQL advisory
transaction lock. Running it twice returns the existing synthetic snapshot
without adding collection runs, observations or duplicate facts. Any failure
rolls the whole seed back so a retry starts from a clean state. Non-demo
postings or snapshots in the database are rejected before any write.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from .collector import apply_board_fetch
from .config import BoardConfig
from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION, normalize_skill
from .greenhouse import BoardPayload, parse_board_payload
from .models import (
    AnalysisSnapshot,
    BoardFetch,
    CollectionRun,
    ExtractionSkill,
    JobPosting,
    PostingExtraction,
    PublishedScope,
    QualificationClaim as QualificationClaimRow,
    QualificationExtraction,
)
from .provenance import (
    DEMO_BOARD_TOKEN,
    DEMO_FIXTURE_ID,
    SYNTHETIC_DEMO_PROVENANCE,
    SYNTHETIC_NOTICE,
    classify_posting_provenance,
)
from .qualification import QUALIFICATION_VERSION
from .replay import load_replay_fixture
from .snapshots import (
    SnapshotError,
    _snapshot_summary_from_row,
    build_snapshot_in_session,
)

DEMO_COMPANY = "Sample Demo Co"
DEMO_PROVENANCE = SYNTHETIC_NOTICE
DEMO_SEED_LOCK_ID = 728193645


class DemoSeedError(ValueError):
    """Raised when demo seeding is refused or cannot complete safely."""


def demo_payload() -> BoardPayload:
    fixture = load_replay_fixture()
    raw_jobs = []
    for job in fixture["jobs"]:
        raw_jobs.append(
            {
                "id": job["posting_id"],
                "title": job["title"],
                "location": {"name": job.get("location") or "Sample US city"},
                "company_name": job["company"],
                "content": f"<p>{job['description']}</p>",
                "absolute_url": job["url"],
                "first_published": "2026-01-10T09:00:00-05:00",
                "updated_at": "2026-01-20T10:10:00-05:00",
            }
        )
    return parse_board_payload(
        {"jobs": raw_jobs},
        board_token=DEMO_BOARD_TOKEN,
        fallback_company=DEMO_COMPANY,
        http_status=200,
    )


def _static_fetcher(payload: BoardPayload):
    class _Fetcher:
        def fetch_board(self, token: str, company: str | None = None):
            return payload

    return _Fetcher()


def _reject_non_demo_database(session: Session) -> None:
    postings = session.scalars(select(JobPosting)).all()
    for posting in postings:
        classification = classify_posting_provenance(
            posting.board_token, posting.url
        )
        if classification != "synthetic":
            raise DemoSeedError(
                "refusing to seed demo data into a database containing "
                f"non-demo posting {posting.source}:{posting.source_posting_id}"
            )
    non_demo_snapshots = list(
        session.scalars(
            select(AnalysisSnapshot).where(
                AnalysisSnapshot.provenance != SYNTHETIC_DEMO_PROVENANCE
            )
        ).all()
    )
    if non_demo_snapshots:
        raise DemoSeedError(
            "refusing to seed demo data into a database with non-demo snapshots"
        )
    pointers = list(session.scalars(select(PublishedScope)).all())
    for pointer in pointers:
        snapshot = session.get(AnalysisSnapshot, pointer.snapshot_id)
        if snapshot is None or snapshot.provenance != SYNTHETIC_DEMO_PROVENANCE:
            raise DemoSeedError(
                "refusing to seed demo data into a database with a live "
                "non-demo publication pointer"
            )


def _seed_extractions_in_session(
    session: Session,
    fixture: dict[str, Any],
    *,
    model: str,
    now: datetime,
) -> int:
    jobs_by_id = {job["posting_id"]: job for job in fixture["jobs"]}
    postings = {
        posting.source_posting_id: posting
        for posting in session.scalars(
            select(JobPosting).where(JobPosting.board_token == DEMO_BOARD_TOKEN)
        ).all()
    }
    baseline_added = 0
    for posting_id, posting in postings.items():
        job = jobs_by_id.get(posting_id)
        if job is None:
            continue
        required_groups = job.get("required_groups", [])
        required_keys = []
        for group in required_groups:
            for name in group:
                key = normalize_skill(name)[0]
                if key and key not in required_keys:
                    required_keys.append(key)
        preferred = [
            normalize_skill(name)[0]
            for name in job.get("preferred_skills", [])
            if normalize_skill(name)[0] not in required_keys
        ]
        existing_baseline = session.scalar(
            select(PostingExtraction.id).where(
                PostingExtraction.description_hash == posting.description_hash,
                PostingExtraction.extraction_version == EXTRACTION_VERSION,
                PostingExtraction.model == model,
            )
        )
        if existing_baseline is None:
            baseline = PostingExtraction(
                description_hash=posting.description_hash,
                extraction_version=EXTRACTION_VERSION,
                model=model,
                extracted_at=now,
                role=job["title"],
            )
            baseline.skills = []
            for name in required_keys:
                key, display = normalize_skill(name)
                baseline.skills.append(
                    ExtractionSkill(
                        skill_key=key,
                        skill_name=display,
                        raw_skill=name,
                        requirement="required",
                        evidence_text=posting.description_text[:40],
                    )
                )
            for name in preferred:
                key, display = normalize_skill(name)
                baseline.skills.append(
                    ExtractionSkill(
                        skill_key=key,
                        skill_name=display,
                        raw_skill=name,
                        requirement="preferred",
                        evidence_text=posting.description_text[:40],
                    )
                )
            session.add(baseline)
            baseline_added += 1

        existing_qualification = session.scalar(
            select(QualificationExtraction.id).where(
                QualificationExtraction.description_hash
                == posting.description_hash,
                QualificationExtraction.extraction_version
                == QUALIFICATION_VERSION,
                QualificationExtraction.model == model,
            )
        )
        if existing_qualification is not None:
            continue
        qualification = QualificationExtraction(
            description_hash=posting.description_hash,
            extraction_version=QUALIFICATION_VERSION,
            model=model,
            extracted_at=now,
            abstain_reason=None,
            latency_ms=None,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
        )
        qualification.claims = []
        for group_index, group in enumerate(required_groups, start=1):
            group_id = (
                f"required:alt:{group_index}"
                if len(group) > 1
                else f"required:{group_index}"
            )
            for name in group:
                key, display = normalize_skill(name)
                span = posting.description_text
                qualification.claims.append(
                    QualificationClaimRow(
                        skill_key=key,
                        skill_name=display,
                        raw_skill=name,
                        kind="required",
                        group_id=group_id,
                        evidence_text=span,
                        source_start=0,
                        source_end=max(1, len(span)),
                    )
                )
        for preferred_index, name in enumerate(preferred, start=1):
            key, display = normalize_skill(name)
            span = posting.description_text
            qualification.claims.append(
                QualificationClaimRow(
                    skill_key=key,
                    skill_name=display,
                    raw_skill=name,
                    kind="preferred",
                    group_id=f"preferred:{preferred_index}",
                    evidence_text=span,
                    source_start=0,
                    source_end=max(1, len(span)),
                )
            )
        session.add(qualification)
    return baseline_added


def _counts_and_result(
    session: Session,
    *,
    fixture: dict[str, Any],
    run_id: int,
    snapshot: AnalysisSnapshot,
    model: str,
    already_seeded: bool,
) -> dict[str, Any]:
    postings = int(
        session.scalar(
            select(func.count(JobPosting.id)).where(
                JobPosting.board_token == DEMO_BOARD_TOKEN
            )
        )
        or 0
    )
    baseline_count = int(
        session.scalar(select(func.count(PostingExtraction.id))) or 0
    )
    summary = _snapshot_summary_from_row(
        session, snapshot, created=not already_seeded
    )
    return {
        "provenance": DEMO_PROVENANCE,
        "provenance_code": SYNTHETIC_DEMO_PROVENANCE,
        "fixture_id": DEMO_FIXTURE_ID,
        "public_safe": True,
        "already_seeded": already_seeded,
        "board_token": DEMO_BOARD_TOKEN,
        "run_id": run_id,
        "collection_status": "succeeded",
        "postings_seeded": postings,
        "baseline_extractions": baseline_count,
        "snapshot": summary.to_dict(),
        "replay_fixture_version": fixture["version"],
    }


def seed_demo_data(
    session_factory: sessionmaker[Session],
    *,
    model: str = DEFAULT_MODEL,
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Seed a public-safe synthetic demo atomically and idempotently."""
    fixture = load_replay_fixture()
    now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    try:
        with session_factory.begin() as session:
            session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"),
                {"lock_id": DEMO_SEED_LOCK_ID},
            )
            _reject_non_demo_database(session)
            existing_snapshot = session.scalars(
                select(AnalysisSnapshot)
                .where(
                    AnalysisSnapshot.scope_id == "us_de_ai",
                    AnalysisSnapshot.provenance == SYNTHETIC_DEMO_PROVENANCE,
                    AnalysisSnapshot.fixture_id == DEMO_FIXTURE_ID,
                    AnalysisSnapshot.state == "published",
                )
                .order_by(AnalysisSnapshot.id.desc())
            ).first()
            if existing_snapshot is not None:
                return _counts_and_result(
                    session,
                    fixture=fixture,
                    run_id=existing_snapshot.run_id,
                    snapshot=existing_snapshot,
                    model=model,
                    already_seeded=True,
                )

            run = CollectionRun(
                source="greenhouse",
                status="running",
                started_at=now,
                boards_configured=1,
            )
            session.add(run)
            session.flush()
            payload = demo_payload()
            board = BoardConfig(token=DEMO_BOARD_TOKEN, company=DEMO_COMPANY)
            stats = apply_board_fetch(
                session,
                run_id=run.id,
                source="greenhouse",
                board=board,
                jobs=payload.jobs,
                observed_at=now,
            )
            session.add(
                BoardFetch(
                    run_id=run.id,
                    board_token=DEMO_BOARD_TOKEN,
                    company=DEMO_COMPANY,
                    status="succeeded",
                    started_at=now,
                    observed_at=now,
                    finished_at=now,
                    http_status=200,
                    postings_fetched=stats.postings_fetched,
                    postings_new=stats.postings_new,
                    postings_changed=stats.postings_changed,
                    postings_unchanged=stats.postings_unchanged,
                    postings_relisted=stats.postings_relisted,
                    postings_unlisted=stats.postings_unlisted,
                    skipped_count=0,
                )
            )
            run.status = "succeeded"
            run.finished_at = now
            run.boards_succeeded = 1
            run.boards_failed = 0
            run.postings_fetched = stats.postings_fetched
            run.postings_new = stats.postings_new
            run.postings_changed = stats.postings_changed
            run.postings_unchanged = stats.postings_unchanged
            run.postings_relisted = stats.postings_relisted
            run.postings_unlisted = stats.postings_unlisted
            run.error_summary = None

            _seed_extractions_in_session(
                session, fixture, model=model, now=now
            )
            summary = build_snapshot_in_session(
                session,
                scope_id="us_de_ai",
                run_id=run.id,
                extractor_version=QUALIFICATION_VERSION,
                model=model,
                provenance=SYNTHETIC_DEMO_PROVENANCE,
                fixture_id=DEMO_FIXTURE_ID,
                publish=True,
                now=now,
            )
            snapshot = session.get(AnalysisSnapshot, summary.snapshot_id)
            assert snapshot is not None
            return _counts_and_result(
                session,
                fixture=fixture,
                run_id=run.id,
                snapshot=snapshot,
                model=model,
                already_seeded=False,
            )
    except SnapshotError as exc:
        raise DemoSeedError(str(exc)) from exc


__all__ = [
    "DEMO_BOARD_TOKEN",
    "DEMO_COMPANY",
    "DEMO_PROVENANCE",
    "DemoSeedError",
    "demo_payload",
    "seed_demo_data",
]

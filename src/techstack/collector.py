from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Protocol, Sequence

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from .config import BoardConfig
from .greenhouse import BoardPayload, GreenhouseJob, make_snapshot_hash
from .models import (
    BoardFetch,
    CollectionRun,
    JobPosting,
    PostingObservation,
    PostingVersion,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BoardFetcher(Protocol):
    def fetch_board(self, token: str, company: str | None = None) -> BoardPayload: ...


@dataclass
class BoardStats:
    postings_fetched: int = 0
    postings_new: int = 0
    postings_changed: int = 0
    postings_unchanged: int = 0
    postings_relisted: int = 0
    postings_unlisted: int = 0


@dataclass
class BoardResult:
    board_token: str
    company: str | None
    status: str
    postings_fetched: int = 0
    postings_new: int = 0
    postings_changed: int = 0
    postings_unchanged: int = 0
    postings_relisted: int = 0
    postings_unlisted: int = 0
    skipped: int = 0
    http_status: int | None = None
    error: str | None = None
    observed_at: datetime | None = None
    duration_seconds: float = 0.0


@dataclass
class CollectionSummary:
    run_id: int
    source: str
    status: str
    started_at: datetime
    finished_at: datetime
    boards_configured: int
    boards_succeeded: int
    boards_failed: int
    postings_fetched: int
    postings_new: int
    postings_changed: int
    postings_unchanged: int
    postings_relisted: int
    postings_unlisted: int
    error_summary: str | None
    results: tuple[BoardResult, ...]


def collect(
    *,
    source: str,
    boards: Sequence[BoardConfig],
    session_factory: sessionmaker[Session],
    fetcher: BoardFetcher,
    clock: Callable[[], datetime] = utcnow,
) -> CollectionSummary:
    """Collect all configured boards and record one collection run.

    Each board is fetched over the network first and then saved in its own
    transaction. If a board fetch or save fails, that board's previously saved
    postings, versions, and observations are left untouched; the failure is
    recorded in board_fetches and reflected in the run status.
    """
    started_at = clock()
    with session_factory() as session:
        run = CollectionRun(
            source=source,
            status="running",
            started_at=started_at,
            boards_configured=len(boards),
        )
        session.add(run)
        session.commit()
        run_id = run.id

    results: list[BoardResult] = []
    aborted_error: str | None = None
    try:
        for board in boards:
            results.append(
                _collect_one_board(
                    run_id=run_id,
                    source=source,
                    board=board,
                    session_factory=session_factory,
                    fetcher=fetcher,
                    clock=clock,
                )
            )
    except BaseException as exc:  # noqa: BLE001 - finalize the run, then re-raise
        aborted_error = f"run aborted: {exc.__class__.__name__}: {exc}"
        raise
    finally:
        summary = _finalize_run(
            session_factory,
            run_id=run_id,
            source=source,
            started_at=started_at,
            finished_at=clock(),
            boards=boards,
            results=results,
            aborted_error=aborted_error,
        )
    return summary


def _format_error(exc: BaseException) -> str:
    text = str(exc).strip()
    if text:
        return f"{exc.__class__.__name__}: {text}"
    return exc.__class__.__name__


def _collect_one_board(
    *,
    run_id: int,
    source: str,
    board: BoardConfig,
    session_factory: sessionmaker[Session],
    fetcher: BoardFetcher,
    clock: Callable[[], datetime],
) -> BoardResult:
    started = clock()
    started_monotonic = time.monotonic()
    try:
        payload = fetcher.fetch_board(board.token, company=board.company)
        observed_at = clock()
    except Exception as exc:  # noqa: BLE001 - one failed board must not stop the run
        message = _format_error(exc)
        http_status = getattr(exc, "http_status", None)
        try:
            with session_factory.begin() as session:
                session.add(
                    BoardFetch(
                        run_id=run_id,
                        board_token=board.token,
                        company=board.company,
                        status="failed",
                        started_at=started,
                        finished_at=clock(),
                        http_status=http_status,
                        error=message[:2000],
                    )
                )
        except Exception:  # noqa: BLE001 - database error while recording the failure
            pass
        return BoardResult(
            board_token=board.token,
            company=board.company,
            status="failed",
            http_status=http_status,
            error=message,
            duration_seconds=time.monotonic() - started_monotonic,
        )

    warnings_text = "\n".join(payload.warnings) if payload.warnings else None
    try:
        with session_factory.begin() as session:
            stats = apply_board_fetch(
                session,
                run_id=run_id,
                source=source,
                board=board,
                jobs=payload.jobs,
                observed_at=observed_at,
            )
            session.add(
                BoardFetch(
                    run_id=run_id,
                    board_token=board.token,
                    company=board.company,
                    status="succeeded",
                    started_at=started,
                    observed_at=observed_at,
                    finished_at=clock(),
                    http_status=payload.http_status,
                    postings_fetched=stats.postings_fetched,
                    postings_new=stats.postings_new,
                    postings_changed=stats.postings_changed,
                    postings_unchanged=stats.postings_unchanged,
                    postings_relisted=stats.postings_relisted,
                    postings_unlisted=stats.postings_unlisted,
                    skipped_count=payload.skipped_count,
                    warnings=warnings_text,
                )
            )
    except Exception as exc:  # noqa: BLE001 - transaction rolled back; record failure
        message = f"could not save board fetch: {_format_error(exc)}"
        try:
            with session_factory.begin() as session:
                session.add(
                    BoardFetch(
                        run_id=run_id,
                        board_token=board.token,
                        company=board.company,
                        status="failed",
                        started_at=started,
                        finished_at=clock(),
                        http_status=payload.http_status,
                        error=message[:2000],
                    )
                )
        except Exception:  # noqa: BLE001 - database error while recording the failure
            pass
        return BoardResult(
            board_token=board.token,
            company=board.company,
            status="failed",
            error=message,
            duration_seconds=time.monotonic() - started_monotonic,
        )

    return BoardResult(
        board_token=board.token,
        company=board.company,
        status="succeeded",
        postings_fetched=stats.postings_fetched,
        postings_new=stats.postings_new,
        postings_changed=stats.postings_changed,
        postings_unchanged=stats.postings_unchanged,
        postings_relisted=stats.postings_relisted,
        postings_unlisted=stats.postings_unlisted,
        skipped=payload.skipped_count,
        http_status=payload.http_status,
        observed_at=observed_at,
        duration_seconds=time.monotonic() - started_monotonic,
    )


def _build_version(
    posting_id: int, job: GreenhouseJob, observed_at: datetime
) -> PostingVersion:
    return PostingVersion(
        posting_id=posting_id,
        snapshot_hash=make_snapshot_hash(
            title=job.title,
            location=job.location,
            url=job.url,
            description_hash=job.description_hash,
        ),
        title=job.title,
        location=job.location,
        url=job.url,
        description_hash=job.description_hash,
        description_html=job.description_html,
        description_text=job.description_text,
        source_first_published_at=job.source_first_published_at,
        source_updated_at=job.source_updated_at,
        first_observed_at=observed_at,
        last_observed_at=observed_at,
    )


def apply_board_fetch(
    session: Session,
    *,
    run_id: int,
    source: str,
    board: BoardConfig,
    jobs: Sequence[GreenhouseJob],
    observed_at: datetime,
) -> BoardStats:
    """Insert or update the postings returned by one successful board fetch."""
    unique_jobs: dict[str, GreenhouseJob] = {}
    for job in jobs:
        unique_jobs[job.source_posting_id] = job
    stats = BoardStats(postings_fetched=len(unique_jobs))

    existing_on_board = list(
        session.scalars(
            select(JobPosting).where(
                JobPosting.source == source,
                JobPosting.board_token == board.token,
            )
        ).all()
    )
    by_source_id = {posting.source_posting_id: posting for posting in existing_on_board}
    missing = [
        posting_id
        for posting_id in unique_jobs
        if posting_id not in by_source_id
    ]
    if missing:
        others = session.scalars(
            select(JobPosting).where(
                JobPosting.source == source,
                JobPosting.source_posting_id.in_(missing),
            )
        ).all()
        for posting in others:
            by_source_id[posting.source_posting_id] = posting

    seen: set[str] = set()
    for source_posting_id, job in unique_jobs.items():
        posting = by_source_id.get(source_posting_id)
        if posting is None:
            posting = JobPosting(
                source=source,
                source_posting_id=source_posting_id,
                board_token=board.token,
                company=job.company,
                title=job.title,
                location=job.location,
                url=job.url,
                description_hash=job.description_hash,
                description_text=job.description_text,
                source_first_published_at=job.source_first_published_at,
                source_updated_at=job.source_updated_at,
                first_observed_at=observed_at,
                last_observed_at=observed_at,
                is_active=True,
                first_seen_run_id=run_id,
                last_seen_run_id=run_id,
            )
            session.add(posting)
            session.flush()
            session.add(_build_version(posting.id, job, observed_at))
            stats.postings_new += 1
        else:
            snapshot_changed = (
                posting.title != job.title
                or posting.location != job.location
                or posting.url != job.url
                or posting.description_hash != job.description_hash
            )
            was_active = posting.is_active
            if posting.first_seen_run_id is None:
                posting.first_seen_run_id = run_id
            posting.board_token = board.token
            posting.company = job.company
            posting.title = job.title
            posting.location = job.location
            posting.url = job.url
            posting.description_hash = job.description_hash
            posting.description_text = job.description_text
            if job.source_first_published_at is not None:
                posting.source_first_published_at = job.source_first_published_at
            if job.source_updated_at is not None:
                posting.source_updated_at = job.source_updated_at
            posting.last_observed_at = observed_at
            posting.last_seen_run_id = run_id
            posting.is_active = True
            if snapshot_changed:
                session.add(_build_version(posting.id, job, observed_at))
                stats.postings_changed += 1
            else:
                current_version_id = session.scalar(
                    select(PostingVersion.id)
                    .where(PostingVersion.posting_id == posting.id)
                    .order_by(PostingVersion.id.desc())
                    .limit(1)
                )
                if current_version_id is not None:
                    session.execute(
                        update(PostingVersion)
                        .where(PostingVersion.id == current_version_id)
                        .values(last_observed_at=observed_at)
                    )
                stats.postings_unchanged += 1
            if not was_active:
                stats.postings_relisted += 1

        session.add(
            PostingObservation(
                posting_id=posting.id,
                run_id=run_id,
                board_token=board.token,
                observed_at=observed_at,
            )
        )
        seen.add(source_posting_id)

    for posting in existing_on_board:
        if posting.source_posting_id not in seen and posting.is_active:
            # Not listed in a successful fetch of this board. Keep the last
            # observed timestamp from the previous successful fetch.
            posting.is_active = False
            stats.postings_unlisted += 1

    return stats


def _finalize_run(
    session_factory: sessionmaker[Session],
    *,
    run_id: int,
    source: str,
    started_at: datetime,
    finished_at: datetime,
    boards: Sequence[BoardConfig],
    results: Sequence[BoardResult],
    aborted_error: str | None,
) -> CollectionSummary:
    configured = len(boards)
    succeeded = sum(1 for result in results if result.status == "succeeded")
    failed = configured - succeeded
    if aborted_error is not None or configured == 0:
        status = "failed"
    elif failed == 0:
        status = "succeeded"
    elif succeeded > 0:
        status = "partial"
    else:
        status = "failed"

    errors: list[str] = []
    if aborted_error:
        errors.append(aborted_error)
    errors.extend(
        f"{result.board_token}: {result.error}"
        for result in results
        if result.status == "failed" and result.error
    )
    error_summary = "; ".join(errors)[:4000] if errors else None

    totals = {
        "postings_fetched": sum(r.postings_fetched for r in results),
        "postings_new": sum(r.postings_new for r in results),
        "postings_changed": sum(r.postings_changed for r in results),
        "postings_unchanged": sum(r.postings_unchanged for r in results),
        "postings_relisted": sum(r.postings_relisted for r in results),
        "postings_unlisted": sum(r.postings_unlisted for r in results),
    }

    with session_factory.begin() as session:
        run = session.get(CollectionRun, run_id)
        if run is None:
            raise RuntimeError(f"collection run {run_id} disappeared")
        run.status = status
        run.finished_at = finished_at
        run.boards_succeeded = succeeded
        run.boards_failed = failed
        for key, value in totals.items():
            setattr(run, key, value)
        run.error_summary = error_summary

    return CollectionSummary(
        run_id=run_id,
        source=source,
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        boards_configured=configured,
        boards_succeeded=succeeded,
        boards_failed=failed,
        error_summary=error_summary,
        results=tuple(results),
        **totals,
    )

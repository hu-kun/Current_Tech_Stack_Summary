from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import BoardConfig
from .duplicates import effective_status, group_confirmed_duplicates
from .models import (
    BoardFetch,
    CollectionRun,
    DuplicateCandidate,
    JobPosting,
    PostingObservation,
)

SOURCE_DATE_NOTE = (
    "Source dates (first published, updated) are reported by the source board "
    "and may differ from publication dates. Observation dates are UTC times "
    "when this service fetched the board; collection history begins when the "
    "service started observing boards."
)
SAMPLE_DENOMINATOR_NOTE = (
    "postings_total counts every posting matching the report filters regardless "
    "of listing status. postings_included applies the status filter (currently "
    "listed postings only unless include_inactive is set) and is the sample "
    "denominator used for duplicate-sample scoping, deduplicated_postings_total, "
    "and future skill statistics."
)
TOP_LOCATIONS_IN_TEXT = 8


@dataclass(frozen=True)
class ReportFilters:
    location: str | None = None
    role_title_regex: str | None = None
    include_inactive: bool = False
    companies: tuple[str, ...] = ()
    limit: int | None = None


def iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return (
        value.astimezone(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _posting_link(posting: JobPosting) -> dict[str, Any]:
    return {
        "posting_id": posting.id,
        "company": posting.company,
        "title": posting.title,
        "location": posting.location,
        "url": posting.url,
        "is_active": posting.is_active,
    }


def _count(session: Session, column: Any, *conditions: Any) -> int:
    stmt = select(func.count(column))
    if conditions:
        stmt = stmt.where(*conditions)
    value = session.scalar(stmt)
    return int(value or 0)


def build_report(
    session: Session,
    *,
    configured_boards: Sequence[BoardConfig],
    filters: ReportFilters,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable listing report from the database."""
    if filters.role_title_regex:
        try:
            re.compile(filters.role_title_regex)
        except re.error as exc:
            raise ValueError(f"invalid role title regex: {exc}") from exc
    if filters.limit is not None and filters.limit < 0:
        raise ValueError("limit must be zero or greater")

    # --- Coverage -----------------------------------------------------------
    runs_total = _count(session, CollectionRun.id)
    latest_run = session.scalars(
        select(CollectionRun)
        .order_by(CollectionRun.started_at.desc(), CollectionRun.id.desc())
        .limit(1)
    ).first()
    latest_run_doc: dict[str, Any] | None = None
    if latest_run is not None:
        latest_run_doc = {
            "id": latest_run.id,
            "status": latest_run.status,
            "started_at": iso_utc(latest_run.started_at),
            "finished_at": iso_utc(latest_run.finished_at),
            "boards_configured": latest_run.boards_configured,
            "boards_succeeded": latest_run.boards_succeeded,
            "boards_failed": latest_run.boards_failed,
            "postings_fetched": latest_run.postings_fetched,
            "postings_new": latest_run.postings_new,
            "postings_changed": latest_run.postings_changed,
            "postings_unlisted": latest_run.postings_unlisted,
            "error_summary": latest_run.error_summary,
        }

    config_companies = {board.token: board.company for board in configured_boards}
    db_tokens = set(session.scalars(select(JobPosting.board_token).distinct()).all())
    db_tokens |= set(session.scalars(select(BoardFetch.board_token).distinct()).all())
    ordered_tokens = list(config_companies)
    ordered_tokens += sorted(token for token in db_tokens if token not in config_companies)

    boards_doc: list[dict[str, Any]] = []
    for token in ordered_tokens:
        last_fetch = session.scalars(
            select(BoardFetch)
            .where(BoardFetch.board_token == token)
            .order_by(BoardFetch.started_at.desc(), BoardFetch.id.desc())
            .limit(1)
        ).first()
        last_success = session.scalars(
            select(BoardFetch)
            .where(BoardFetch.board_token == token, BoardFetch.status == "succeeded")
            .order_by(BoardFetch.observed_at.desc().nullslast(), BoardFetch.id.desc())
            .limit(1)
        ).first()
        total = _count(session, JobPosting.id, JobPosting.board_token == token)
        active = _count(
            session,
            JobPosting.id,
            JobPosting.board_token == token,
            JobPosting.is_active.is_(True),
        )
        boards_doc.append(
            {
                "board_token": token,
                "company": config_companies.get(token)
                or (last_fetch.company if last_fetch and last_fetch.company else None)
                or (last_success.company if last_success and last_success.company else None),
                "configured": token in config_companies,
                "latest_attempt_status": last_fetch.status if last_fetch else None,
                "latest_attempt_at": iso_utc(last_fetch.started_at) if last_fetch else None,
                "latest_attempt_error": (
                    last_fetch.error
                    if last_fetch and last_fetch.status == "failed"
                    else None
                ),
                "last_success_observed_at": (
                    iso_utc(last_success.observed_at) if last_success else None
                ),
                "last_success_finished_at": (
                    iso_utc(last_success.finished_at) if last_success else None
                ),
                "postings_total": total,
                "postings_active": active,
            }
        )

    overall_first, overall_last = session.execute(
        select(
            func.min(JobPosting.first_observed_at),
            func.max(JobPosting.last_observed_at),
        )
    ).one()

    db_total = _count(session, JobPosting.id)
    db_active = _count(session, JobPosting.id, JobPosting.is_active.is_(True))

    # --- Filters ------------------------------------------------------------
    conditions: list[Any] = []
    location_text = (filters.location or "").strip()
    if location_text:
        conditions.append(
            JobPosting.location.ilike(
                f"%{_escape_like(location_text)}%", escape="\\"
            )
        )
    if filters.role_title_regex:
        conditions.append(JobPosting.title.op("~*")(filters.role_title_regex))
    if filters.companies:
        conditions.append(JobPosting.company.in_(list(filters.companies)))

    included_conditions = list(conditions)
    if not filters.include_inactive:
        included_conditions.append(JobPosting.is_active.is_(True))

    matching_total = _count(session, JobPosting.id, *conditions)
    matching_active = _count(
        session, JobPosting.id, *conditions, JobPosting.is_active.is_(True)
    )
    matching_inactive = matching_total - matching_active
    postings_included = _count(session, JobPosting.id, *included_conditions)

    (
        first_obs,
        last_obs,
        first_pub_min,
        first_pub_max,
        updated_min,
        updated_max,
    ) = session.execute(
        select(
            func.min(JobPosting.first_observed_at),
            func.max(JobPosting.last_observed_at),
            func.min(JobPosting.source_first_published_at),
            func.max(JobPosting.source_first_published_at),
            func.min(JobPosting.source_updated_at),
            func.max(JobPosting.source_updated_at),
        ).where(*included_conditions)
    ).one()

    by_company_rows = session.execute(
        select(
            JobPosting.company,
            func.count(JobPosting.id),
            func.count(JobPosting.id).filter(JobPosting.is_active.is_(True)),
        )
        .where(*conditions)
        .group_by(JobPosting.company)
        .order_by(func.count(JobPosting.id).desc(), JobPosting.company)
    ).all()
    by_company = [
        {
            "company": company,
            "count": int(count),
            "active_count": int(active_count),
        }
        for company, count, active_count in by_company_rows
    ]

    by_location_rows = session.execute(
        select(JobPosting.location, func.count(JobPosting.id))
        .where(*conditions)
        .group_by(JobPosting.location)
        .order_by(func.count(JobPosting.id).desc(), JobPosting.location)
    ).all()
    by_location = [
        {"location": location, "count": int(count)}
        for location, count in by_location_rows
    ]

    observation_count = func.count(PostingObservation.id)
    listing_stmt = (
        select(JobPosting, observation_count)
        .outerjoin(PostingObservation, PostingObservation.posting_id == JobPosting.id)
        .where(*included_conditions)
        .group_by(JobPosting.id)
        .order_by(JobPosting.company, JobPosting.title, JobPosting.id)
    )
    if filters.limit is not None:
        listing_stmt = listing_stmt.limit(filters.limit)
    listing_rows = session.execute(listing_stmt).all()

    all_candidates = list(
        session.scalars(
            select(DuplicateCandidate).order_by(DuplicateCandidate.id)
        )
        .unique()
        .all()
    )
    duplicate_counts = {"pending": 0, "needs_review": 0, "confirmed": 0, "rejected": 0}
    effective_by_candidate: dict[int, str] = {}
    for candidate in all_candidates:
        status = effective_status(candidate)
        effective_by_candidate[candidate.id] = status
        duplicate_counts[status] += 1

    confirmed_candidates = [
        candidate
        for candidate in all_candidates
        if effective_by_candidate[candidate.id] == "confirmed"
    ]
    confirmed_by_posting: dict[int, list[dict[str, Any]]] = {}
    for candidate in confirmed_candidates:
        posting_a = candidate.posting_a
        posting_b = candidate.posting_b
        confirmed_by_posting.setdefault(posting_a.id, []).append(
            _posting_link(posting_b)
        )
        confirmed_by_posting.setdefault(posting_b.id, []).append(
            _posting_link(posting_a)
        )

    # Duplicate counts and confirmed pairs for the included sample (both
    # postings match the report filters and status filter; limit is ignored).
    sample_posting_ids = set(
        session.scalars(select(JobPosting.id).where(*included_conditions)).all()
    )
    sample_duplicate_counts = {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 0,
        "rejected": 0,
    }
    sample_confirmed_pairs: list[tuple[JobPosting, JobPosting]] = []
    for candidate in all_candidates:
        if (
            candidate.posting_a.id in sample_posting_ids
            and candidate.posting_b.id in sample_posting_ids
        ):
            sample_duplicate_counts[effective_by_candidate[candidate.id]] += 1
            if effective_by_candidate[candidate.id] == "confirmed":
                sample_confirmed_pairs.append(
                    (candidate.posting_a, candidate.posting_b)
                )

    groups = group_confirmed_duplicates(all_candidates)
    groups_doc: list[dict[str, Any]] = []
    collapsed_group_count = 0
    conflicted_group_count = 0
    deduplicated_total = postings_included
    for group in groups:
        in_sample = [
            posting_id
            for posting_id in group.posting_ids
            if posting_id in sample_posting_ids
        ]
        if len(in_sample) < 2:
            continue
        if group.has_conflicts:
            conflicted_group_count += 1
        else:
            collapsed_group_count += 1
            deduplicated_total -= len(in_sample) - 1
        groups_doc.append(
            {
                "canonical_posting_id": group.canonical_posting_id,
                "posting_ids": list(group.posting_ids),
                "in_sample_posting_ids": in_sample,
                "has_conflicts": group.has_conflicts,
                "conflict_candidate_ids": list(group.conflict_candidate_ids),
            }
        )

    postings_doc = [
        {
            "id": posting.id,
            "source": posting.source,
            "source_posting_id": posting.source_posting_id,
            "board_token": posting.board_token,
            "company": posting.company,
            "title": posting.title,
            "location": posting.location,
            "url": posting.url,
            "source_first_published_at": iso_utc(posting.source_first_published_at),
            "source_updated_at": iso_utc(posting.source_updated_at),
            "first_observed_at": iso_utc(posting.first_observed_at),
            "last_observed_at": iso_utc(posting.last_observed_at),
            "is_active": posting.is_active,
            "observation_count": int(observations),
            "description_hash": posting.description_hash,
            "confirmed_duplicates": confirmed_by_posting.get(posting.id, []),
        }
        for posting, observations in listing_rows
    ]

    return {
        "generated_at": iso_utc(generated_at or datetime.now(timezone.utc)),
        "notes": [SOURCE_DATE_NOTE, SAMPLE_DENOMINATOR_NOTE],
        "filters": {
            "location": location_text or None,
            "role_title_regex": filters.role_title_regex or None,
            "include_inactive": filters.include_inactive,
            "companies": list(filters.companies),
            "limit": filters.limit,
        },
        "coverage": {
            "runs_total": runs_total,
            "latest_run": latest_run_doc,
            "observation_period": {
                "first_observed_at": iso_utc(overall_first),
                "last_observed_at": iso_utc(overall_last),
            },
            "boards": boards_doc,
        },
        "database": {
            "postings_total": db_total,
            "postings_active": db_active,
            "postings_not_listed": db_total - db_active,
        },
        "duplicates": {
            "database_counts": duplicate_counts,
            "sample": {
                "scope": (
                    "Both postings match the report filters and status filter "
                    "(limit is not applied)."
                ),
                "counts": sample_duplicate_counts,
                "confirmed_pairs": [
                    {
                        "posting_a": _posting_link(posting_a),
                        "posting_b": _posting_link(posting_b),
                    }
                    for posting_a, posting_b in sample_confirmed_pairs
                ],
                "groups": groups_doc,
                "collapsed_group_count": collapsed_group_count,
                "conflicted_group_count": conflicted_group_count,
            },
        },
        "sample": {
            "postings_total": matching_total,
            "postings_active": matching_active,
            "postings_inactive": matching_inactive,
            "postings_included": postings_included,
            "deduplicated_postings_total": deduplicated_total,
            "listings_shown": len(postings_doc),
            "observation_period": {
                "first_observed_at": iso_utc(first_obs),
                "last_observed_at": iso_utc(last_obs),
            },
            "source_date_range": {
                "first_published_min": iso_utc(first_pub_min),
                "first_published_max": iso_utc(first_pub_max),
                "updated_min": iso_utc(updated_min),
                "updated_max": iso_utc(updated_max),
            },
            "by_company": by_company,
            "by_location": by_location,
        },
        "postings": postings_doc,
    }


def _date_only(value: str | None) -> str:
    return value[:10] if value else "-"


def _dt_short(value: str | None) -> str:
    if not value:
        return "-"
    return value[:16].replace("T", " ") + "Z"


def _render_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], indent: str = "  "
) -> list[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("row width does not match header width")
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def format_row(cells: Sequence[str]) -> str:
        return (
            indent
            + "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(cells)).rstrip()
        )

    lines = [format_row(headers), indent + "  ".join("-" * width for width in widths)]
    lines.extend(format_row(row) for row in rows)
    return lines


def render_text_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"Job posting report - generated {report['generated_at']}")
    lines.append("")

    coverage = report["coverage"]
    lines.append("Collection coverage")
    latest = coverage["latest_run"]
    if latest is None:
        lines.append("  No collection runs recorded yet.")
    else:
        run_line = (
            f"  Runs recorded: {coverage['runs_total']}; latest run #{latest['id']} "
            f"{latest['status']} ({latest['boards_succeeded']}/"
            f"{latest['boards_configured']} boards succeeded) "
            f"{_dt_short(latest['started_at'])} -> {_dt_short(latest['finished_at'])}"
        )
        lines.append(run_line)
        if latest.get("error_summary"):
            lines.append(f"  Latest run errors: {latest['error_summary']}")
    overall = coverage["observation_period"]
    lines.append(
        "  Observation period (all postings): "
        f"{_date_only(overall['first_observed_at'])} -> "
        f"{_date_only(overall['last_observed_at'])}"
    )
    lines.append("  Boards:")
    board_rows: list[list[str]] = []
    failed_notes: list[str] = []
    for board in coverage["boards"]:
        if board["latest_attempt_status"] is None:
            attempt = "never fetched"
        else:
            attempt = (
                f"{board['latest_attempt_status']} "
                f"{_dt_short(board['latest_attempt_at'])}"
            )
        notes: list[str] = []
        if not board["configured"]:
            notes.append("not in config")
        if board["latest_attempt_status"] == "failed":
            notes.append("LATEST FETCH FAILED")
            failed_notes.append(
                f"  ! {board['board_token']}: latest fetch failed - "
                f"{board['latest_attempt_error']}"
            )
        board_rows.append(
            [
                board["board_token"],
                board["company"] or "-",
                attempt,
                _dt_short(board["last_success_observed_at"]),
                f"{board['postings_active']}/{board['postings_total']}",
                ", ".join(notes),
            ]
        )
    lines.extend(
        _render_table(
            [
                "Board",
                "Company",
                "Latest attempt",
                "Last success (observed)",
                "Active/total postings",
                "Notes",
            ],
            board_rows,
        )
    )
    lines.extend(failed_notes)
    lines.append(f"  {SOURCE_DATE_NOTE}")
    lines.append("")

    database = report["database"]
    lines.append("Database totals")
    lines.append(
        f"  Postings: {database['postings_total']} total, "
        f"{database['postings_active']} currently listed, "
        f"{database['postings_not_listed']} no longer listed"
    )
    duplicate_counts = report["duplicates"]["database_counts"]
    lines.append(
        f"  Duplicate candidates (database-wide): {duplicate_counts['pending']} pending, "
        f"{duplicate_counts['needs_review']} needs re-review, "
        f"{duplicate_counts['confirmed']} confirmed, "
        f"{duplicate_counts['rejected']} rejected"
    )
    lines.append("")

    filters = report["filters"]
    sample = report["sample"]
    lines.append("Filter")
    lines.append(
        f"  Location contains: {filters['location']!r}"
        if filters["location"]
        else "  Location: any"
    )
    if filters["role_title_regex"]:
        lines.append(f"  Title matches regex: {filters['role_title_regex']}")
    else:
        lines.append("  Title: any")
    if filters["companies"]:
        lines.append(f"  Companies: {', '.join(filters['companies'])}")
    else:
        lines.append("  Companies: all")
    lines.append(
        "  Status: all postings"
        if filters["include_inactive"]
        else "  Status: currently listed postings only"
    )
    lines.append(
        f"  Matching postings (all statuses): {sample['postings_total']} total "
        f"({sample['postings_active']} currently listed, "
        f"{sample['postings_inactive']} no longer listed)"
    )
    lines.append(
        "  Included in sample (status filter applied): "
        f"{sample['postings_included']} postings"
    )
    sample_duplicates = report["duplicates"]["sample"]
    sample_duplicate_counts = sample_duplicates["counts"]
    lines.append(
        "  Duplicate candidates (both postings in sample): "
        f"{sample_duplicate_counts['pending']} pending, "
        f"{sample_duplicate_counts['needs_review']} needs re-review, "
        f"{sample_duplicate_counts['confirmed']} confirmed, "
        f"{sample_duplicate_counts['rejected']} rejected"
    )
    lines.append(
        "  Deduplicated matching postings: "
        f"{sample['deduplicated_postings_total']} of {sample['postings_included']} "
        f"({sample_duplicates['collapsed_group_count']} confirmed group(s) collapsed; "
        f"{sample_duplicates['conflicted_group_count']} conflicted group(s) counted separately)"
    )
    sample_period = sample["observation_period"]
    lines.append(
        "  Observation period (matching): "
        f"{_date_only(sample_period['first_observed_at'])} -> "
        f"{_date_only(sample_period['last_observed_at'])}"
    )
    date_range = sample["source_date_range"]
    if date_range["first_published_min"] or date_range["updated_min"]:
        lines.append(
            "  Source date range (matching): first published "
            f"{_date_only(date_range['first_published_min'])} -> "
            f"{_date_only(date_range['first_published_max'])}; updated "
            f"{_date_only(date_range['updated_min'])} -> "
            f"{_date_only(date_range['updated_max'])}"
        )
    if sample["by_company"]:
        company_text = "; ".join(
            f"{item['company']}: {item['count']} ({item['active_count']} listed)"
            for item in sample["by_company"]
        )
        lines.append(f"  By company: {company_text}")
    else:
        lines.append("  By company: none")
    if sample["by_location"]:
        locations = sample["by_location"]
        shown = locations[:TOP_LOCATIONS_IN_TEXT]
        location_text = "; ".join(
            f"{item['location'] or '(blank)'} {item['count']}" for item in shown
        )
        remaining = len(locations) - len(shown)
        if remaining > 0:
            location_text += f"; (+{remaining} more)"
        lines.append(f"  Raw locations: {location_text}")
    lines.append("")

    postings = report["postings"]
    lines.append(
        f"Listings ({sample['listings_shown']} shown of "
        f"{sample['postings_total']} matching postings)"
    )
    if not postings:
        lines.append("  No postings match the current filters.")
    else:
        headers = [
            "Company",
            "Title",
            "Location",
            "Published*",
            "Updated*",
            "First obs.",
            "Last obs.",
            "Obs.",
        ]
        if filters["include_inactive"]:
            headers.append("Listed")
        headers.append("URL")
        rows: list[list[str]] = []
        for posting in postings:
            row = [
                posting["company"],
                posting["title"],
                posting["location"] or "-",
                _date_only(posting["source_first_published_at"]),
                _date_only(posting["source_updated_at"]),
                _date_only(posting["first_observed_at"]),
                _date_only(posting["last_observed_at"]),
                str(posting["observation_count"]),
            ]
            if filters["include_inactive"]:
                row.append("yes" if posting["is_active"] else "no")
            row.append(posting["url"])
            rows.append(row)
        lines.extend(_render_table(headers, rows))
        lines.append(
            "  * Source-reported dates, which may differ from publication dates. "
            "Obs. = collection runs in which the posting was observed."
        )

    link_info: dict[int, dict[str, Any]] = {}
    link_pairs: set[tuple[int, int]] = set()
    for posting in postings:
        link_info[posting["id"]] = {
            "posting_id": posting["id"],
            "company": posting["company"],
            "title": posting["title"],
            "location": posting["location"],
            "url": posting["url"],
        }
        for other in posting["confirmed_duplicates"]:
            link_info.setdefault(other["posting_id"], other)
            link_pairs.add(tuple(sorted((posting["id"], other["posting_id"]))))
    if link_pairs:
        lines.append("")
        lines.append(
            "Confirmed duplicate links involving listed postings "
            "(postings kept separate; source links preserved):"
        )
        for a_id, b_id in sorted(link_pairs):
            posting_a = link_info[a_id]
            posting_b = link_info[b_id]
            lines.append(
                f"  [{posting_a['posting_id']}] {posting_a['company']}: "
                f"{posting_a['title']} ({posting_a['location'] or '-'}) -> "
                f"{posting_a['url']}"
            )
            lines.append(
                f"      <-> [{posting_b['posting_id']}] {posting_b['company']}: "
                f"{posting_b['title']} ({posting_b['location'] or '-'}) -> "
                f"{posting_b['url']}"
            )
    return "\n".join(lines)

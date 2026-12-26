"""Skill-frequency and first-observed-period trend report.

Counts use the deduplicated active sample: postings matching the report
filters and status filter, with non-conflicted confirmed duplicate groups
collapsed to one representative posting. Shares divide by all comparable
postings in the denominator group, including postings without an extraction.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from .config import BoardConfig
from .duplicates import group_confirmed_duplicates
from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION
from .models import (
    BoardFetch,
    DuplicateCandidate,
    JobPosting,
    PostingExtraction,
)
from .report import ReportFilters, iso_utc

SKILL_REPORT_NOTES = [
    "Trend periods use first_observed_at (when this service first saw the posting); "
    "source update dates can differ from publication dates and collection history "
    "begins when the service started observing boards.",
    "Shares divide each skill count by all comparable postings in the denominator "
    "(including postings with no extraction, which count as not mentioning the skill). "
    "Non-conflicted confirmed duplicate groups collapse to one representative posting; "
    "conflicted groups count each member separately.",
    "Required wins when a skill is listed in both required and preferred skills.",
]


@dataclass(frozen=True)
class SkillReportOptions:
    filters: ReportFilters
    extraction_version: str = EXTRACTION_VERSION
    model: str = DEFAULT_MODEL
    period: str = "month"
    top_n: int | None = 20


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _posting_link(posting: JobPosting) -> dict[str, Any]:
    return {
        "posting_id": posting.id,
        "company": posting.company,
        "title": posting.title,
        "location": posting.location,
        "url": posting.url,
    }


def _period_start(moment: datetime, period: str) -> datetime:
    utc = moment.astimezone(timezone.utc)
    if period == "week":
        start = utc - timedelta(days=utc.weekday())
        return start.replace(hour=0, minute=0, second=0, microsecond=0)
    return utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _next_period_start(start: datetime, period: str) -> datetime:
    if period == "week":
        return start + timedelta(days=7)
    if start.month == 12:
        return start.replace(year=start.year + 1, month=1)
    return start.replace(month=start.month + 1)


def _period_label(start: datetime, period: str) -> str:
    if period == "week":
        return start.date().isoformat()
    return start.strftime("%Y-%m")


def _skill_table(
    postings: Sequence[JobPosting],
    extraction_by_hash: dict[str, PostingExtraction],
    *,
    denominator: int,
    top_n: int | None,
    include_examples: bool,
) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for posting in postings:
        extraction = extraction_by_hash.get(posting.description_hash)
        if extraction is None:
            continue
        required_keys = {
            skill.skill_key
            for skill in extraction.skills
            if skill.requirement == "required"
        }
        for skill in extraction.skills:
            if skill.requirement == "preferred" and skill.skill_key in required_keys:
                continue
            entry = stats.setdefault(
                skill.skill_key,
                {
                    "skill_key": skill.skill_key,
                    "skill_name": skill.skill_name,
                    "required_count": 0,
                    "preferred_count": 0,
                    "required_examples": [],
                    "preferred_examples": [],
                },
            )
            if skill.requirement == "required":
                entry["required_count"] += 1
                examples = entry["required_examples"]
            else:
                entry["preferred_count"] += 1
                examples = entry["preferred_examples"]
            if include_examples and len(examples) < 3:
                examples.append(_posting_link(posting))

    rows: list[dict[str, Any]] = []
    for entry in stats.values():
        required_count = int(entry["required_count"])
        preferred_count = int(entry["preferred_count"])
        row: dict[str, Any] = {
            "skill_key": entry["skill_key"],
            "skill_name": entry["skill_name"],
            "required_count": required_count,
            "preferred_count": preferred_count,
            "any_count": required_count + preferred_count,
            "required_share": round(required_count / denominator, 4) if denominator else 0.0,
            "preferred_share": round(preferred_count / denominator, 4) if denominator else 0.0,
            "any_share": round((required_count + preferred_count) / denominator, 4)
            if denominator
            else 0.0,
        }
        if include_examples:
            row["required_examples"] = entry["required_examples"]
            row["preferred_examples"] = entry["preferred_examples"]
        rows.append(row)
    rows.sort(
        key=lambda row: (
            -row["required_count"],
            -row["preferred_count"],
            row["skill_name"].lower(),
        )
    )
    if top_n is not None and top_n > 0:
        rows = rows[:top_n]
    return rows


@dataclass
class ReportSample:
    """Included postings for a report and their deduplicated representatives."""

    matching_total: int
    matching_active: int
    sample_postings: list[JobPosting]
    representatives: list[JobPosting]
    collapsed_groups: int
    conflicted_groups: int

    @property
    def denominator(self) -> int:
        return len(self.representatives)


def select_report_sample(
    session: Session,
    filters: ReportFilters,
    *,
    enforce_valid_regex: bool = True,
) -> ReportSample:
    """Select the deduplicated report denominator (same rules as skill counts).

    Postings matching the filters and status filter are selected; non-conflicted
    confirmed duplicate groups collapse to one representative posting, while
    conflicted groups count each member separately.
    """
    if enforce_valid_regex and filters.role_title_regex:
        try:
            re.compile(filters.role_title_regex)
        except re.error as exc:
            raise ValueError(f"invalid role title regex: {exc}") from exc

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

    matching_total = int(
        session.scalar(
            select(func.count(JobPosting.id)).where(*conditions)
        )
        or 0
    )
    matching_active = int(
        session.scalar(
            select(func.count(JobPosting.id)).where(
                *conditions, JobPosting.is_active.is_(True)
            )
        )
        or 0
    )
    sample_postings = list(
        session.scalars(
            select(JobPosting)
            .where(*included_conditions)
            .order_by(JobPosting.first_observed_at, JobPosting.id)
        ).all()
    )
    sample_by_id = {posting.id: posting for posting in sample_postings}

    all_candidates = list(
        session.scalars(select(DuplicateCandidate)).unique().all()
    )
    assigned_representative: dict[int, JobPosting] = {}
    collapsed_groups = 0
    conflicted_groups = 0
    for group in group_confirmed_duplicates(all_candidates):
        members = [
            sample_by_id[posting_id]
            for posting_id in group.posting_ids
            if posting_id in sample_by_id
        ]
        if len(members) < 2:
            continue
        if group.has_conflicts:
            conflicted_groups += 1
            continue
        collapsed_groups += 1
        if group.canonical_posting_id in sample_by_id:
            representative = sample_by_id[group.canonical_posting_id]
        else:
            representative = min(
                members, key=lambda posting: (posting.first_observed_at, posting.id)
            )
        for member in members:
            assigned_representative[member.id] = representative

    representative_by_id: dict[int, JobPosting] = {}
    for posting in sample_postings:
        representative = assigned_representative.get(posting.id, posting)
        representative_by_id[representative.id] = representative
    representatives = sorted(
        representative_by_id.values(),
        key=lambda posting: (posting.first_observed_at, posting.id),
    )
    return ReportSample(
        matching_total=matching_total,
        matching_active=matching_active,
        sample_postings=sample_postings,
        representatives=representatives,
        collapsed_groups=collapsed_groups,
        conflicted_groups=conflicted_groups,
    )


def _coverage_block(
    postings: Sequence[JobPosting],
    extraction_by_hash: dict[str, PostingExtraction],
) -> dict[str, int]:
    extracted = sum(
        1 for posting in postings if posting.description_hash in extraction_by_hash
    )
    return {
        "postings": len(postings),
        "extracted_postings": extracted,
        "missing_extractions": len(postings) - extracted,
    }


def build_skill_report(
    session: Session,
    *,
    configured_boards: Sequence[BoardConfig],
    options: SkillReportOptions,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    filters = options.filters
    if options.period not in ("month", "week"):
        raise ValueError("period must be 'month' or 'week'")
    if options.top_n is not None and options.top_n < 0:
        raise ValueError("top must be zero or greater")

    location_text = (filters.location or "").strip()
    sample = select_report_sample(session, filters)
    matching_total = sample.matching_total
    matching_active = sample.matching_active
    sample_postings = sample.sample_postings
    representatives = sample.representatives
    collapsed_groups = sample.collapsed_groups
    conflicted_groups = sample.conflicted_groups
    denominator = sample.denominator

    extractions = list(
        session.scalars(
            select(PostingExtraction)
            .options(selectinload(PostingExtraction.skills))
            .where(
                PostingExtraction.extraction_version == options.extraction_version,
                PostingExtraction.model == options.model,
            )
        ).all()
    )
    extraction_by_hash = {
        extraction.description_hash: extraction for extraction in extractions
    }

    samples_first = [posting.first_observed_at for posting in sample_postings]
    samples_last = [posting.last_observed_at for posting in sample_postings]
    overall_coverage = _coverage_block(representatives, extraction_by_hash)

    skills = _skill_table(
        representatives,
        extraction_by_hash,
        denominator=denominator,
        top_n=options.top_n,
        include_examples=True,
    )

    # Breakdowns by raw location and by extracted role.
    def _breakdown(key_fn) -> list[dict[str, Any]]:
        groups: dict[str, list[JobPosting]] = defaultdict(list)
        for posting in representatives:
            groups[key_fn(posting)].append(posting)
        result: list[dict[str, Any]] = []
        for name, group_postings in sorted(
            groups.items(), key=lambda item: (-len(item[1]), item[0].lower())
        ):
            coverage = _coverage_block(group_postings, extraction_by_hash)
            result.append(
                {
                    "name": name,
                    **coverage,
                    "skills": _skill_table(
                        group_postings,
                        extraction_by_hash,
                        denominator=len(group_postings),
                        top_n=options.top_n,
                        include_examples=False,
                    ),
                }
            )
        return result

    def _role_name(posting: JobPosting) -> str:
        extraction = extraction_by_hash.get(posting.description_hash)
        if extraction is None or not extraction.role:
            return "(unknown)"
        return extraction.role

    by_location = _breakdown(lambda posting: posting.location or "(blank)")
    by_role = _breakdown(_role_name)

    # First-observed-period trend with coverage/failure flags.
    if representatives:
        first_period = _period_start(
            min(posting.first_observed_at for posting in representatives),
            options.period,
        )
        last_period = _period_start(
            max(posting.first_observed_at for posting in representatives),
            options.period,
        )
    else:
        first_period = last_period = None
    period_starts: list[datetime] = []
    cursor = first_period
    while cursor is not None and last_period is not None and cursor <= last_period:
        period_starts.append(cursor)
        cursor = _next_period_start(cursor, options.period)

    board_fetches = list(
        session.scalars(
            select(BoardFetch).order_by(BoardFetch.started_at.desc())
        ).all()
    )
    periods_doc: list[dict[str, Any]] = []
    for start in period_starts:
        end = _next_period_start(start, options.period)
        period_postings = [
            posting
            for posting in representatives
            if start <= posting.first_observed_at.astimezone(timezone.utc) < end
        ]
        coverage = _coverage_block(period_postings, extraction_by_hash)
        fetches = [
            fetch
            for fetch in board_fetches
            if start <= fetch.started_at.astimezone(timezone.utc) < end
        ]
        successful_fetches = sum(1 for fetch in fetches if fetch.status == "succeeded")
        failed_fetches = sum(1 for fetch in fetches if fetch.status == "failed")
        periods_doc.append(
            {
                "period": _period_label(start, options.period),
                "period_start": iso_utc(start),
                "postings": len(period_postings),
                "extracted_postings": coverage["extracted_postings"],
                "missing_extractions": coverage["missing_extractions"],
                "successful_board_fetches": successful_fetches,
                "failed_board_fetches": failed_fetches,
                "collection_failures": failed_fetches,
                "sparse_coverage": successful_fetches == 0,
                "skills": _skill_table(
                    period_postings,
                    extraction_by_hash,
                    denominator=len(period_postings),
                    top_n=options.top_n,
                    include_examples=False,
                ),
            }
        )

    return {
        "generated_at": iso_utc(generated_at or datetime.now(timezone.utc)),
        "notes": list(SKILL_REPORT_NOTES),
        "filters": {
            "location": location_text or None,
            "role_title_regex": filters.role_title_regex or None,
            "include_inactive": filters.include_inactive,
            "companies": list(filters.companies),
        },
        "extraction": {
            "version": options.extraction_version,
            "model": options.model,
        },
        "sample": {
            "postings_total": matching_total,
            "postings_active": matching_active,
            "postings_inactive": matching_total - matching_active,
            "postings_included": len(sample_postings),
            "deduplicated_postings_total": denominator,
            "extracted_postings": overall_coverage["extracted_postings"],
            "missing_extractions": overall_coverage["missing_extractions"],
            "collapsed_group_count": collapsed_groups,
            "conflicted_group_count": conflicted_groups,
            "observation_period": {
                "first_observed_at": iso_utc(min(samples_first) if samples_first else None),
                "last_observed_at": iso_utc(max(samples_last) if samples_last else None),
            },
        },
        "denominator": {
            "postings": denominator,
            "note": (
                "Comparable postings matching the filters and status filter after "
                "collapsing non-conflicted confirmed duplicate groups; missing "
                "extractions are counted in the denominator."
            ),
        },
        "skills": skills,
        "breakdowns": {"by_location": by_location, "by_role": by_role},
        "trend": {"period": options.period, "periods": periods_doc},
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _render_skill_rows(skills: Sequence[dict[str, Any]], indent: str = "  ") -> list[str]:
    if not skills:
        return [f"{indent}(no extracted skills)"]
    headers = ["Skill", "Required", "Req share", "Preferred", "Pref share", "Any share"]
    rows = [
        [
            row["skill_name"],
            str(row["required_count"]),
            _pct(row["required_share"]),
            str(row["preferred_count"]),
            _pct(row["preferred_share"]),
            _pct(row["any_share"]),
        ]
        for row in skills
    ]
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(cells: Sequence[str]) -> str:
        return indent + "  ".join(
            cell.ljust(widths[index]) for index, cell in enumerate(cells)
        ).rstrip()

    lines = [fmt(headers), indent + "  ".join("-" * width for width in widths)]
    lines.extend(fmt(row) for row in rows)
    return lines


def render_skill_report_text(report: dict[str, Any]) -> str:
    lines: list[str] = [f"Skill frequency report - generated {report['generated_at']}", ""]
    filters = report["filters"]
    lines.append("Filters")
    lines.append(
        f"  Location contains: {filters['location']!r}"
        if filters["location"]
        else "  Location: any"
    )
    lines.append(
        f"  Title matches regex: {filters['role_title_regex']}"
        if filters["role_title_regex"]
        else "  Title: any"
    )
    lines.append(
        f"  Companies: {', '.join(filters['companies'])}"
        if filters["companies"]
        else "  Companies: all"
    )
    lines.append(
        "  Status: all postings"
        if filters["include_inactive"]
        else "  Status: currently listed postings only"
    )
    extraction = report["extraction"]
    lines.append(
        f"  Extraction: version {extraction['version']}, model {extraction['model']}"
    )
    lines.append("")

    sample = report["sample"]
    denominator = report["denominator"]["postings"]
    lines.append("Sample denominator")
    lines.append(
        f"  Matching postings (all statuses): {sample['postings_total']} total "
        f"({sample['postings_active']} currently listed, "
        f"{sample['postings_inactive']} no longer listed)"
    )
    lines.append(
        f"  Included in sample (status filter applied): {sample['postings_included']} postings"
    )
    lines.append(
        f"  Denominator postings after duplicate groups: {denominator} "
        f"({sample['collapsed_group_count']} confirmed group(s) collapsed; "
        f"{sample['conflicted_group_count']} conflicted group(s) counted separately)"
    )
    lines.append(
        f"  Extraction coverage: {sample['extracted_postings']} of {denominator} "
        f"denominator postings extracted; {sample['missing_extractions']} missing "
        "(counted in the denominator as unknown)"
    )
    period = sample["observation_period"]
    lines.append(
        "  Observation period: "
        f"{(period['first_observed_at'] or '-')[:10]} -> "
        f"{(period['last_observed_at'] or '-')[:10]}"
    )
    lines.append("  Notes:")
    for note in report["notes"]:
        lines.append(f"    - {note}")
    lines.append("")

    lines.append(f"Top skills (share of {denominator} denominator postings)")
    lines.extend(_render_skill_rows(report["skills"]))
    lines.append("")

    trend = report["trend"]
    lines.append(f"Trend by first-observed {trend['period']}")
    if not trend["periods"]:
        lines.append("  No postings in scope.")
    for item in trend["periods"]:
        flags: list[str] = []
        if item["collection_failures"]:
            flags.append(f"collection failures: {item['collection_failures']}")
        if item["sparse_coverage"]:
            flags.append("sparse coverage")
        flag_text = f" [{' ; '.join(flags)}]" if flags else ""
        lines.append(
            f"  {item['period']}: {item['postings']} denominator postings, "
            f"{item['extracted_postings']} extracted, "
            f"{item['missing_extractions']} missing; board fetches ok="
            f"{item['successful_board_fetches']} failed={item['failed_board_fetches']}"
            f"{flag_text}"
        )
        lines.extend(_render_skill_rows(item["skills"], indent="    "))
    lines.append("")

    for title, key in (("By location", "by_location"), ("By role", "by_role")):
        lines.append(title)
        groups = report["breakdowns"][key]
        if not groups:
            lines.append("  (none)")
        for group in groups:
            lines.append(
                f"  {group['name']}: {group['postings']} denominator postings, "
                f"{group['extracted_postings']} extracted, "
                f"{group['missing_extractions']} missing"
            )
            lines.extend(_render_skill_rows(group["skills"], indent="    "))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"

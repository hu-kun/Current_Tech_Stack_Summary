"""Evaluate cached extractions against a hand-labeled YAML set."""

from __future__ import annotations

import random
import re
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION, normalize_skill
from .models import JobPosting, PostingExtraction


class LabelError(ValueError):
    """Raised when the hand-label file is missing or malformed."""


def load_labels(path: str | Path) -> list[dict[str, Any]]:
    labels_path = Path(path)
    try:
        raw = yaml.safe_load(labels_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise LabelError(f"cannot read labels file {labels_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise LabelError(f"invalid YAML in {labels_path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("labels"), list):
        raise LabelError(f"{labels_path} must contain a 'labels' list")
    labels: list[dict[str, Any]] = []
    for index, item in enumerate(raw["labels"]):
        if not isinstance(item, dict):
            raise LabelError(f"labels[{index}] must be a mapping")
        for key in ("source", "source_posting_id"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise LabelError(f"labels[{index}] is missing a string {key!r}")
        for key in ("required_skills", "preferred_skills"):
            value = item.get(key, [])
            if not isinstance(value, list) or not all(
                isinstance(skill, str) and skill.strip() for skill in value
            ):
                raise LabelError(f"labels[{index}].{key} must be a list of strings")
        labels.append(item)
    return labels


def _skill_keys(names: list[str], vocabulary: Mapping[str, str] | None) -> set[str]:
    keys = {normalize_skill(name)[0] for name in names} - {""}
    if vocabulary is None:
        return keys
    return {vocabulary.get(key, key) for key in keys}


def _extraction_skill_keys(
    extraction: PostingExtraction, vocabulary: Mapping[str, str] | None
) -> tuple[set[str], set[str]]:
    required = [skill.skill_key for skill in extraction.skills if skill.requirement == "required"]
    preferred = [skill.skill_key for skill in extraction.skills if skill.requirement == "preferred"]
    if vocabulary is not None:
        required_keys = _skill_keys(required, vocabulary)
        return required_keys, _skill_keys(preferred, vocabulary) - required_keys
    return set(required), set(preferred) - set(required)


def _status(key: str, required: set[str], preferred: set[str]) -> str | None:
    if key in required:
        return "required"
    if key in preferred:
        return "preferred"
    return None


def evaluate_labels(
    session: Session,
    *,
    labels: list[dict[str, Any]],
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    vocabulary: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    missing_postings: list[str] = []
    missing_extractions: list[str] = []

    for item in labels:
        posting = session.scalars(
            select(JobPosting)
            .where(
                JobPosting.source == item["source"],
                JobPosting.source_posting_id == item["source_posting_id"],
            )
            .order_by(JobPosting.id.desc())
            .limit(1)
        ).first()
        if posting is None:
            missing_postings.append(item["source_posting_id"])
            continue
        label_required = _skill_keys(item.get("required_skills", []), vocabulary)
        label_preferred = _skill_keys(item.get("preferred_skills", []), vocabulary) - label_required
        extraction = session.scalars(
            select(PostingExtraction)
            .options(selectinload(PostingExtraction.skills))
            .where(
                PostingExtraction.description_hash == posting.description_hash,
                PostingExtraction.extraction_version == extraction_version,
                PostingExtraction.model == model,
            )
            .limit(1)
        ).first()
        if extraction is None:
            missing_extractions.append(item["source_posting_id"])
            continue
        model_required, model_preferred = _extraction_skill_keys(extraction, vocabulary)

        keys = sorted(label_required | label_preferred | model_required | model_preferred)
        correct: list[str] = []
        misclassified: list[dict[str, str]] = []
        missing_required: list[str] = []
        missing_preferred: list[str] = []
        extra_required: list[str] = []
        extra_preferred: list[str] = []
        for key in keys:
            expected = _status(key, label_required, label_preferred)
            actual = _status(key, model_required, model_preferred)
            if expected == actual:
                correct.append(key)
            elif expected is None:
                (extra_required if actual == "required" else extra_preferred).append(key)
            elif actual is None:
                (missing_required if expected == "required" else missing_preferred).append(key)
            else:
                misclassified.append({"skill_key": key, "label": expected, "extracted": actual})

        totals["label_total"] += len(label_required) + len(label_preferred)
        totals["label_required"] += len(label_required)
        totals["label_preferred"] += len(label_preferred)
        totals["model_total"] += len(model_required) + len(model_preferred)
        totals["model_required"] += len(model_required)
        totals["model_preferred"] += len(model_preferred)
        totals["correct"] += len(correct)
        totals["misclassified"] += len(misclassified)
        totals["missing_required"] += len(missing_required)
        totals["missing_preferred"] += len(missing_preferred)
        totals["extra_required"] += len(extra_required)
        totals["extra_preferred"] += len(extra_preferred)

        results.append(
            {
                "source_posting_id": item["source_posting_id"],
                "company": item.get("company") or posting.company,
                "title": posting.title,
                "label_required_count": len(label_required),
                "label_preferred_count": len(label_preferred),
                "model_required_count": len(model_required),
                "model_preferred_count": len(model_preferred),
                "correct": len(correct),
                "misclassified": misclassified,
                "missing_required": missing_required,
                "missing_preferred": missing_preferred,
                "extra_required": extra_required,
                "extra_preferred": extra_preferred,
            }
        )

    identified = totals["correct"] + totals["misclassified"]
    metrics = {
        "labeled_postings": len(labels),
        "evaluated_postings": len(results),
        "missing_postings": missing_postings,
        "missing_extractions": missing_extractions,
        "label_skill_total": totals["label_total"],
        "model_skill_total": totals["model_total"],
        "identified_correctly": identified,
        "classification_correct": totals["correct"],
        "misclassified": totals["misclassified"],
        "missing_required": totals["missing_required"],
        "missing_preferred": totals["missing_preferred"],
        "extra_required": totals["extra_required"],
        "extra_preferred": totals["extra_preferred"],
        "identification_precision": round(identified / totals["model_total"], 4)
        if totals["model_total"]
        else 0.0,
        "identification_recall": round(identified / totals["label_total"], 4)
        if totals["label_total"]
        else 0.0,
        "classification_accuracy": round(totals["correct"] / identified, 4)
        if identified
        else 0.0,
        "strict_match_rate": round(totals["correct"] / totals["label_total"], 4)
        if totals["label_total"]
        else 0.0,
    }
    return {
        "extraction_version": extraction_version,
        "model": model,
        "metrics": metrics,
        "postings": results,
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_evaluation_text(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        f"Hand-label evaluation (extraction {report['extraction_version']}, model {report['model']})",
        f"  Labeled postings: {metrics['labeled_postings']}; evaluated: {metrics['evaluated_postings']}; "
        f"missing postings: {len(metrics['missing_postings'])}; "
        f"missing extractions: {len(metrics['missing_extractions'])}",
        f"  Labeled skills: {metrics['label_skill_total']}; "
        f"extracted skills: {metrics['model_skill_total']}",
        f"  Identification precision: {_pct(metrics['identification_precision'])} "
        f"({metrics['identified_correctly']}/{metrics['model_skill_total']}); "
        f"recall: {_pct(metrics['identification_recall'])} "
        f"({metrics['identified_correctly']}/{metrics['label_skill_total']})",
        f"  Required/preferred classification accuracy: "
        f"{_pct(metrics['classification_accuracy'])} "
        f"({metrics['classification_correct']}/{metrics['identified_correctly']}); "
        f"strict match rate: {_pct(metrics['strict_match_rate'])}",
        f"  Errors: missing required {metrics['missing_required']}, "
        f"missing preferred {metrics['missing_preferred']}, "
        f"extra required {metrics['extra_required']}, "
        f"extra preferred {metrics['extra_preferred']}, "
        f"misclassified {metrics['misclassified']}",
        "",
        "Per-posting errors",
    ]
    if "vocabulary" in report:
        lines.insert(1, f"  Skill vocabulary: {report['vocabulary']}")
    if not report["postings"]:
        lines.append("  (none evaluated)")
    for result in report["postings"]:
        problems: list[str] = []
        if result["missing_required"]:
            problems.append("missing required: " + ", ".join(result["missing_required"]))
        if result["missing_preferred"]:
            problems.append("missing preferred: " + ", ".join(result["missing_preferred"]))
        if result["extra_required"]:
            problems.append("extra required: " + ", ".join(result["extra_required"]))
        if result["extra_preferred"]:
            problems.append("extra preferred: " + ", ".join(result["extra_preferred"]))
        for item in result["misclassified"]:
            problems.append(
                f"misclassified {item['skill_key']} (label {item['label']}, extracted {item['extracted']})"
            )
        lines.append(
            f"  [{result['source_posting_id']}] {result['company']} - {result['title']}: "
            + ("; ".join(problems) if problems else "no errors")
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class LabelWorksheetSummary:
    output_path: str
    selected_postings: int
    candidates_considered: int
    cached_extractions: int
    limit: int
    seed: int
    extraction_version: str
    model: str


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _validate_worksheet_options(
    *, limit: int, role_title_regex: str | None
) -> None:
    if limit < 1:
        raise ValueError("limit must be positive")
    if role_title_regex:
        try:
            re.compile(role_title_regex)
        except re.error as exc:
            raise ValueError(f"invalid role title regex: {exc}") from exc


def _eligible_postings(
    session: Session,
    *,
    location: str | None,
    role_title_regex: str | None,
    companies: Sequence[str],
    include_inactive: bool,
) -> list[JobPosting]:
    conditions: list[Any] = []
    location_text = (location or "").strip()
    if location_text:
        conditions.append(
            JobPosting.location.ilike(
                f"%{_escape_like(location_text)}%", escape="\\"
            )
        )
    if role_title_regex:
        conditions.append(JobPosting.title.op("~*")(role_title_regex))
    company_list = tuple(companies)
    if company_list:
        conditions.append(JobPosting.company.in_(list(company_list)))
    if not include_inactive:
        conditions.append(JobPosting.is_active.is_(True))

    stmt = select(JobPosting)
    if conditions:
        stmt = stmt.where(*conditions)
    postings = session.scalars(stmt).all()
    return [
        posting
        for posting in postings
        if (posting.description_text or "").strip()
    ]


def _posting_sort_key(posting: JobPosting) -> tuple[str, str, str, str, int]:
    return (
        posting.company or "",
        (posting.location or "").strip(),
        posting.source,
        posting.source_posting_id,
        posting.id,
    )


def _interleave_round_robin(
    queues: Sequence[deque[JobPosting]],
) -> list[JobPosting]:
    pooled: list[JobPosting] = []
    while True:
        progressed = False
        for queue in queues:
            if queue:
                pooled.append(queue.popleft())
                progressed = True
        if not progressed:
            return pooled


def _stratified_selection(
    candidates: Sequence[JobPosting], *, limit: int, seed: int
) -> list[JobPosting]:
    """Round-robin across companies, and across locations within each company."""
    grouped: dict[str, dict[str, list[JobPosting]]] = {}
    for posting in sorted(candidates, key=_posting_sort_key):
        company = posting.company or ""
        location = (posting.location or "").strip()
        grouped.setdefault(company, {}).setdefault(location, []).append(posting)

    rng = random.Random(seed)
    company_names = sorted(grouped)
    rng.shuffle(company_names)
    company_pools: list[list[JobPosting]] = []
    for company in company_names:
        locations = sorted(grouped[company])
        rng.shuffle(locations)
        queues: list[deque[JobPosting]] = []
        for location in locations:
            bucket = grouped[company][location]
            rng.shuffle(bucket)
            queues.append(deque(bucket))
        company_pools.append(_interleave_round_robin(queues))

    selected: list[JobPosting] = []
    positions = [0] * len(company_pools)
    while len(selected) < limit:
        progressed = False
        for index, pool in enumerate(company_pools):
            if positions[index] >= len(pool):
                continue
            selected.append(pool[positions[index]])
            positions[index] += 1
            progressed = True
            if len(selected) >= limit:
                break
        if not progressed:
            break
    return selected


def select_label_postings(
    session: Session,
    *,
    limit: int = 50,
    seed: int = 0,
    location: str | None = None,
    role_title_regex: str | None = None,
    companies: Sequence[str] = (),
    include_inactive: bool = False,
) -> list[JobPosting]:
    """Deterministically select varied postings for a labeling worksheet."""
    _validate_worksheet_options(limit=limit, role_title_regex=role_title_regex)
    candidates = _eligible_postings(
        session,
        location=location,
        role_title_regex=role_title_regex,
        companies=companies,
        include_inactive=include_inactive,
    )
    return _stratified_selection(candidates, limit=limit, seed=seed)


def _extraction_skill_names(
    extraction: PostingExtraction,
) -> tuple[list[str], list[str]]:
    required_keys: set[str] = set()
    required_names: list[str] = []
    for skill in extraction.skills:
        if skill.requirement == "required" and skill.skill_key not in required_keys:
            required_keys.add(skill.skill_key)
            required_names.append(skill.skill_name)

    preferred_keys: set[str] = set()
    preferred_names: list[str] = []
    for skill in extraction.skills:
        if skill.requirement != "preferred":
            continue
        if skill.skill_key in preferred_keys:
            continue
        preferred_keys.add(skill.skill_key)
        if skill.skill_key in required_keys:
            continue
        preferred_names.append(skill.skill_name)
    return required_names, preferred_names


def _fenced_code_block(text: str) -> str:
    longest_backticks = max(
        (len(match.group(0)) for match in re.finditer(r"`+", text)), default=0
    )
    fence = "`" * max(3, longest_backticks + 1)
    return f"{fence}text\n{text}\n{fence}"


def render_label_worksheet(
    postings: Sequence[JobPosting],
    *,
    cached_extractions: Mapping[str, PostingExtraction] | None = None,
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    limit: int = 50,
    seed: int = 0,
    location: str | None = None,
    role_title_regex: str | None = None,
    companies: Sequence[str] = (),
    include_inactive: bool = False,
    candidates_considered: int | None = None,
) -> str:
    """Render a deterministic Markdown hand-labeling worksheet."""
    cached = cached_extractions or {}
    candidate_count = (
        len(postings) if candidates_considered is None else candidates_considered
    )
    filters = [
        f"location={location!r}" if location else "location=any",
        f"role_regex={role_title_regex!r}" if role_title_regex else "role=any",
        "companies=" + ", ".join(companies) if companies else "companies=any",
        "include_inactive=true" if include_inactive else "include_inactive=false",
    ]
    lines = [
        "# Hand-label worksheet",
        "",
        "Generated by `techstack label-worksheet`. For each posting, fill in "
        "`required_skills`, `preferred_skills`, and `notes` from the job "
        "description. Cached extraction sections are reference only, not ground truth.",
        "",
        f"- Selection: limit {limit}, seed {seed}, selected {len(postings)} "
        f"of {candidate_count} eligible non-empty-description postings",
        f"- Filters: {'; '.join(filters)}",
        f"- Cached extraction reference: version {extraction_version}, "
        f"model {model}",
        "",
        "---",
        "",
    ]
    if not postings:
        lines.extend(
            [
                "_No eligible postings with non-empty descriptions matched the selection._",
                "",
            ]
        )
        return "\n".join(lines)

    for index, posting in enumerate(postings, start=1):
        lines.extend(
            [
                f"## {index}. {posting.company} - {posting.title}",
                "",
                f"- **source:** {posting.source}",
                f"- **source_posting_id:** {posting.source_posting_id}",
                f"- **company:** {posting.company}",
                f"- **title:** {posting.title}",
                f"- **location:** {posting.location or ''}",
                f"- **url:** {posting.url}",
                "",
                "required_skills:",
                "",
                "preferred_skills:",
                "",
                "notes:",
                "",
            ]
        )
        extraction = cached.get(posting.description_hash)
        if extraction is not None:
            required_names, preferred_names = _extraction_skill_names(extraction)
            if required_names or preferred_names:
                lines.extend(
                    [
                        "### Current cached extraction (not ground truth)",
                        "",
                        "- **required_skills:** "
                        + (", ".join(required_names) if required_names else "(none)"),
                        "- **preferred_skills:** "
                        + (", ".join(preferred_names) if preferred_names else "(none)"),
                        "",
                    ]
                )
        lines.extend(
            [
                "### Description",
                "",
                _fenced_code_block(posting.description_text or ""),
                "",
                "---",
                "",
            ]
        )
    return "\n".join(lines)


def write_label_worksheet(
    session: Session,
    output_path: str | Path,
    *,
    limit: int = 50,
    seed: int = 0,
    location: str | None = None,
    role_title_regex: str | None = None,
    companies: Sequence[str] = (),
    include_inactive: bool = False,
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
) -> LabelWorksheetSummary:
    """Select varied postings, render a Markdown worksheet, and write it.

    Read-only with respect to the database and evaluation/hand_labels.yaml.
    """
    _validate_worksheet_options(limit=limit, role_title_regex=role_title_regex)
    candidates = _eligible_postings(
        session,
        location=location,
        role_title_regex=role_title_regex,
        companies=companies,
        include_inactive=include_inactive,
    )
    selected = _stratified_selection(candidates, limit=limit, seed=seed)

    cached_by_hash: dict[str, PostingExtraction] = {}
    description_hashes = sorted(
        {posting.description_hash for posting in selected}
    )
    if description_hashes:
        extractions = session.scalars(
            select(PostingExtraction)
            .options(selectinload(PostingExtraction.skills))
            .where(
                PostingExtraction.description_hash.in_(description_hashes),
                PostingExtraction.extraction_version == extraction_version,
                PostingExtraction.model == model,
            )
        ).all()
        cached_by_hash = {
            extraction.description_hash: extraction
            for extraction in extractions
            if extraction.skills
        }

    markdown = render_label_worksheet(
        selected,
        cached_extractions=cached_by_hash,
        extraction_version=extraction_version,
        model=model,
        limit=limit,
        seed=seed,
        location=location,
        role_title_regex=role_title_regex,
        companies=companies,
        include_inactive=include_inactive,
        candidates_considered=len(candidates),
    )
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        raise LabelError(f"cannot write worksheet {target}: {exc}") from exc

    cached_count = sum(
        1
        for posting in selected
        if posting.description_hash in cached_by_hash
    )
    return LabelWorksheetSummary(
        output_path=str(target),
        selected_postings=len(selected),
        candidates_considered=len(candidates),
        cached_extractions=cached_count,
        limit=limit,
        seed=seed,
        extraction_version=extraction_version,
        model=model,
    )

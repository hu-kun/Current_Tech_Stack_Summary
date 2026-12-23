"""Evaluate cached extractions against a hand-labeled YAML set."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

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


def _skill_keys(names: list[str]) -> set[str]:
    return {normalize_skill(name)[0] for name in names if normalize_skill(name)[0]}


def _extraction_skill_keys(extraction: PostingExtraction) -> tuple[set[str], set[str]]:
    required: set[str] = set()
    preferred: set[str] = set()
    for skill in extraction.skills:
        if skill.requirement == "required":
            required.add(skill.skill_key)
    for skill in extraction.skills:
        if skill.requirement == "preferred" and skill.skill_key not in required:
            preferred.add(skill.skill_key)
    return required, preferred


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
        label_required = _skill_keys(item.get("required_skills", []))
        label_preferred = _skill_keys(item.get("preferred_skills", [])) - label_required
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
        model_required, model_preferred = _extraction_skill_keys(extraction)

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

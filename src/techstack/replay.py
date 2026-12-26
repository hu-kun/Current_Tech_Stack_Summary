"""Offline replay metrics for frozen Skill Lab labels and competing extractors.

The replay analyzes a public-safe frozen fixture that contains explicit
provenance. It never treats a synthetic fixture as human ground truth and
never claims live model improvements from simulated predictions. Labels and
all competing versions are canonicalized with the same pinned skill
vocabulary.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .extraction import normalize_skill
from .skill_vocabulary import VocabularyError, load_skill_vocabulary

DEFAULT_FIXTURE_PATH = "evaluation/replay_fixture.yaml"
DEFAULT_VOCABULARY_PATH = "evaluation/skill_vocabulary.yaml"


class ReplayError(ValueError):
    """Raised when a replay fixture or request is invalid."""


def _display_name(key: str) -> str:
    return normalize_skill(key)[1] if normalize_skill(key)[1] != key else key


def _canonical_key(value: str, vocabulary: Mapping[str, str]) -> str:
    key = normalize_skill(value)[0]
    if not key:
        return ""
    return vocabulary.get(key, key)


def _canonical_set(
    values: Sequence[str] | None, vocabulary: Mapping[str, str]
) -> frozenset[str]:
    return frozenset(
        key
        for key in (_canonical_key(str(value), vocabulary) for value in (values or ()))
        if key
    )


def _canonical_groups(
    groups: Sequence[Sequence[str]] | None,
    vocabulary: Mapping[str, str],
) -> tuple[frozenset[str], ...]:
    result: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    for group in groups or ():
        if isinstance(group, str):
            values = [group]
        else:
            values = list(group)
        canonical = _canonical_set(values, vocabulary)
        if canonical and canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return tuple(result)


def _validate_fixture(raw: Any, source: Path) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ReplayError(f"{source} must be a mapping")
    if raw.get("version") != 1:
        raise ReplayError(f"{source} must be a version 1 replay fixture")
    provenance = raw.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ReplayError(f"{source} must declare explicit provenance")
    jobs = raw.get("jobs")
    versions = raw.get("versions")
    if not isinstance(jobs, list) or len(jobs) < 1:
        raise ReplayError(f"{source} must contain at least one job")
    if not isinstance(versions, list) or len(versions) < 1:
        raise ReplayError(f"{source} must contain at least one version")
    seen_jobs: set[str] = set()
    for index, job in enumerate(jobs):
        if not isinstance(job, dict):
            raise ReplayError(f"jobs[{index}] must be a mapping")
        posting_id = job.get("posting_id")
        if not isinstance(posting_id, str) or not posting_id.strip():
            raise ReplayError(f"jobs[{index}] requires a string posting_id")
        if posting_id in seen_jobs:
            raise ReplayError(f"duplicate replay posting_id {posting_id!r}")
        seen_jobs.add(posting_id)
        for key in ("company", "title", "url", "description", "cohort"):
            if not isinstance(job.get(key), str) or not job[key].strip():
                raise ReplayError(f"job {posting_id!r} is missing string {key!r}")
        groups = job.get("required_groups", [])
        if not isinstance(groups, list) or not all(
            isinstance(group, list)
            and group
            and all(isinstance(skill, str) and skill.strip() for skill in group)
            for group in groups
        ):
            raise ReplayError(
                f"job {posting_id!r} required_groups must be a list of non-empty skill lists"
            )
        preferred = job.get("preferred_skills", [])
        if not isinstance(preferred, list) or not all(
            isinstance(skill, str) for skill in preferred
        ):
            raise ReplayError(f"job {posting_id!r} preferred_skills must be a list of strings")
    seen_versions: set[str] = set()
    for index, version in enumerate(versions):
        if not isinstance(version, dict):
            raise ReplayError(f"versions[{index}] must be a mapping")
        name = version.get("version")
        if not isinstance(name, str) or not name.strip():
            raise ReplayError(f"versions[{index}] requires a version name")
        if name in seen_versions:
            raise ReplayError(f"duplicate replay version {name!r}")
        seen_versions.add(name)
        predictions = version.get("predictions")
        if not isinstance(predictions, dict):
            raise ReplayError(f"version {name!r} predictions must be a mapping")
        for posting_id, prediction in predictions.items():
            if posting_id not in seen_jobs:
                raise ReplayError(
                    f"version {name!r} references unknown posting {posting_id!r}"
                )
            if not isinstance(prediction, dict):
                raise ReplayError(
                    f"version {name!r} prediction {posting_id!r} must be a mapping"
                )
    return raw


def load_replay_fixture(path: str | Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    source = Path(path)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ReplayError(f"cannot read replay fixture {source}: {exc}") from exc
    return _validate_fixture(raw, source)


def _resolve_vocabulary(
    fixture: Mapping[str, Any], vocabulary_path: str | Path | None
) -> tuple[Path, Mapping[str, str], str]:
    configured = vocabulary_path or fixture.get("vocabulary") or DEFAULT_VOCABULARY_PATH
    path = Path(str(configured))
    if not path.is_absolute() and not path.exists():
        candidate = Path(DEFAULT_VOCABULARY_PATH)
        if candidate.exists():
            path = candidate
    try:
        raw = path.read_bytes()
        vocabulary = load_skill_vocabulary(path)
    except OSError as exc:
        raise ReplayError(f"cannot read replay vocabulary {path}: {exc}") from exc
    except VocabularyError as exc:
        raise ReplayError(str(exc)) from exc
    return path, vocabulary, hashlib.sha256(raw).hexdigest()[:16]


def _prediction(
    version: Mapping[str, Any],
    job: Mapping[str, Any],
    vocabulary: Mapping[str, str],
) -> dict[str, Any]:
    raw = (version.get("predictions") or {}).get(job["posting_id"])
    if raw is None:
        return {
            "present": False,
            "extracted": False,
            "abstained": False,
            "abstain_reason": None,
            "required_groups": (),
            "preferred_skills": frozenset(),
            "duties": frozenset(),
            "examples": frozenset(),
            "evidence": [],
        }
    extracted = bool(raw.get("extracted", True)) and not bool(
        raw.get("abstained", False)
    )
    required_groups = _canonical_groups(raw.get("required_groups"), vocabulary)
    preferred = _canonical_set(raw.get("preferred_skills"), vocabulary)
    required_keys = frozenset(
        key for group in required_groups for key in group
    )
    if extracted and not required_groups:
        # An extracted prediction with only preferred/duty/example data cannot
        # be scored as covering a required group.
        extracted = False
    return {
        "present": True,
        "extracted": extracted,
        "abstained": bool(raw.get("abstained", False)),
        "abstain_reason": raw.get("abstain_reason"),
        "required_groups": required_groups,
        "preferred_skills": preferred - required_keys,
        "duties": _canonical_set(raw.get("duties"), vocabulary),
        "examples": _canonical_set(raw.get("examples"), vocabulary),
        "evidence": list(raw.get("evidence") or ()),
    }


def _label(job: Mapping[str, Any], vocabulary: Mapping[str, str]) -> dict[str, Any]:
    required_groups = _canonical_groups(job.get("required_groups"), vocabulary)
    preferred = _canonical_set(job.get("preferred_skills"), vocabulary)
    required_keys = frozenset(key for group in required_groups for key in group)
    return {
        "required_groups": required_groups,
        "preferred_skills": preferred - required_keys,
        "required_keys": required_keys,
    }


def _skill_status_map(
    required_groups: Sequence[frozenset[str]], preferred: frozenset[str]
) -> dict[str, str]:
    required_keys = {key for group in required_groups for key in group}
    status = {key: "required" for key in required_keys}
    for key in preferred:
        if key not in status:
            status[key] = "preferred"
    return status


def _group_signature(groups: Sequence[frozenset[str]]) -> tuple[frozenset[str], ...]:
    return tuple(sorted(groups, key=lambda group: tuple(sorted(group))))


def _covers(profile: set[str], groups: Sequence[frozenset[str]]) -> bool:
    return bool(groups) and all(bool(profile & group) for group in groups)


def _paired_metrics(
    jobs: Sequence[Mapping[str, Any]],
    labels: Mapping[str, dict[str, Any]],
    predictions: Mapping[str, dict[str, Any]],
    *,
    profile: set[str],
) -> dict[str, Any]:
    label_total = pred_total = identified = modality_errors = 0
    missing_required = missing_preferred = 0
    extra_required = extra_preferred = 0
    group_errors = 0
    false_gain_ids: list[str] = []
    false_loss_ids: list[str] = []
    per_job: list[dict[str, Any]] = []
    for job in jobs:
        posting_id = job["posting_id"]
        label = labels[posting_id]
        pred = predictions[posting_id]
        label_status = _skill_status_map(
            label["required_groups"], label["preferred_skills"]
        )
        pred_status = _skill_status_map(
            pred["required_groups"], pred["preferred_skills"]
        )
        label_total += len(label_status)
        pred_total += len(pred_status)
        common = set(label_status) & set(pred_status)
        identified += len(common)
        modality_errors += sum(
            1 for key in common if label_status[key] != pred_status[key]
        )
        missing_required += sum(
            1
            for key, status in label_status.items()
            if status == "required" and key not in pred_status
        )
        missing_preferred += sum(
            1
            for key, status in label_status.items()
            if status == "preferred" and key not in pred_status
        )
        extra_required += sum(
            1
            for key, status in pred_status.items()
            if status == "required" and key not in label_status
        )
        extra_preferred += sum(
            1
            for key, status in pred_status.items()
            if status == "preferred" and key not in label_status
        )
        group_ok = _group_signature(label["required_groups"]) == _group_signature(
            pred["required_groups"]
        )
        if not group_ok:
            group_errors += 1
        label_covered = _covers(profile, label["required_groups"])
        pred_covered = _covers(profile, pred["required_groups"])
        false_gain = pred_covered and not label_covered
        false_loss = label_covered and not pred_covered
        if false_gain:
            false_gain_ids.append(posting_id)
        if false_loss:
            false_loss_ids.append(posting_id)
        per_job.append(
            {
                "posting_id": posting_id,
                "identified": len(common),
                "modality_errors": sum(
                    1
                    for key in common
                    if label_status[key] != pred_status[key]
                ),
                "group_match": group_ok,
                "label_covered": label_covered,
                "predicted_covered": pred_covered,
                "false_gain": false_gain,
            }
        )
    precision = identified / pred_total if pred_total else 0.0
    recall = identified / label_total if label_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "posting_count": len(jobs),
        "label_skill_total": label_total,
        "predicted_skill_total": pred_total,
        "identified": identified,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "modality_errors": modality_errors,
        "modality_accuracy": round(
            (identified - modality_errors) / identified, 4
        )
        if identified
        else 0.0,
        "group_errors": group_errors,
        "group_accuracy": round(
            (len(jobs) - group_errors) / len(jobs), 4
        )
        if jobs
        else 0.0,
        "missing_required": missing_required,
        "missing_preferred": missing_preferred,
        "extra_required": extra_required,
        "extra_preferred": extra_preferred,
        "false_gain_count": len(false_gain_ids),
        "false_gain_posting_ids": false_gain_ids,
        "false_loss_count": len(false_loss_ids),
        "false_loss_posting_ids": false_loss_ids,
        "per_job": per_job,
    }


def build_replay_report(
    fixture: Mapping[str, Any],
    *,
    vocabulary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate competing frozen extractor versions on one frozen fixture."""
    jobs = list(fixture["jobs"])
    versions = list(fixture["versions"])
    vocabulary_file, vocabulary, vocabulary_hash = _resolve_vocabulary(
        fixture, vocabulary_path
    )
    profile = set(
        key
        for key in (
            _canonical_key(str(item), vocabulary)
            for item in (fixture.get("profile") or ())
        )
        if key
    )
    labels = {job["posting_id"]: _label(job, vocabulary) for job in jobs}
    predictions_by_version = {
        version["version"]: {
            job["posting_id"]: _prediction(version, job, vocabulary)
            for job in jobs
        }
        for version in versions
    }
    extracted_sets = {
        name: {
            posting_id
            for posting_id, prediction in predictions.items()
            if prediction["extracted"]
        }
        for name, predictions in predictions_by_version.items()
    }
    common_ids = set.intersection(*extracted_sets.values()) if extracted_sets else set()
    common_jobs = [job for job in jobs if job["posting_id"] in common_ids]

    version_reports: list[dict[str, Any]] = []
    for version in versions:
        name = version["version"]
        predictions = predictions_by_version[name]
        predictions_for_common = {
            pid: predictions[pid] for pid in common_ids
        }
        labels_for_common = {pid: labels[pid] for pid in common_ids}
        paired = _paired_metrics(
            common_jobs,
            labels_for_common,
            predictions_for_common,
            profile=profile,
        )
        extracted_ids = sorted(extracted_sets[name])
        abstained_ids = sorted(
            pid
            for pid, pred in predictions.items()
            if pred["abstained"]
        )
        missing_ids = sorted(
            pid for pid, pred in predictions.items() if not pred["present"]
        )
        duty_counts = {
            pid: sorted(pred["duties"])
            for pid, pred in predictions.items()
            if pred["duties"]
        }
        example_counts = {
            pid: sorted(pred["examples"])
            for pid, pred in predictions.items()
            if pred["examples"]
        }
        version_reports.append(
            {
                "version": name,
                "model": version.get("model"),
                "prompt_version": version.get("prompt_version"),
                "provenance": version.get("provenance"),
                "coverage": {
                    "sample_size": len(jobs),
                    "extracted_count": len(extracted_ids),
                    "abstained_count": len(abstained_ids),
                    "missing_count": len(missing_ids),
                    "coverage_rate": round(len(extracted_ids) / len(jobs), 4)
                    if jobs
                    else 0.0,
                    "extracted_posting_ids": extracted_ids,
                    "abstained_posting_ids": abstained_ids,
                    "missing_posting_ids": missing_ids,
                },
                "paired": paired,
                "separate_categories": {
                    "duties_by_posting": duty_counts,
                    "examples_by_posting": example_counts,
                },
            }
        )

    disagreements: list[dict[str, Any]] = []
    for job in common_jobs:
        posting_id = job["posting_id"]
        snapshots = {
            name: predictions_by_version[name][posting_id]
            for name in predictions_by_version
        }
        signatures = {
            name: (
                _group_signature(pred["required_groups"]),
                tuple(sorted(pred["preferred_skills"])),
                tuple(sorted(pred["duties"])),
                tuple(sorted(pred["examples"])),
            )
            for name, pred in snapshots.items()
        }
        if len(set(signatures.values())) <= 1:
            continue
        disagreements.append(
            {
                "posting_id": posting_id,
                "company": job["company"],
                "title": job["title"],
                "location": job.get("location"),
                "url": job["url"],
                "description": job["description"],
                "labels": {
                    "required_groups": [
                        sorted(group) for group in labels[posting_id]["required_groups"]
                    ],
                    "preferred_skills": sorted(
                        labels[posting_id]["preferred_skills"]
                    ),
                },
                "versions": [
                    {
                        "version": name,
                        "required_groups": [
                            sorted(group) for group in pred["required_groups"]
                        ],
                        "preferred_skills": sorted(pred["preferred_skills"]),
                        "duties": sorted(pred["duties"]),
                        "examples": sorted(pred["examples"]),
                        "evidence": pred["evidence"],
                    }
                    for name, pred in snapshots.items()
                ],
            }
        )
    drilldown = disagreements[0] if disagreements else None
    split_company = split_replay_fixture(fixture, group_by="company")
    split_family = split_replay_fixture(fixture, group_by="duplicate_family")

    baseline = version_reports[0] if version_reports else None
    candidate_gate = None
    if baseline is not None and len(version_reports) > 1:
        comparisons = []
        for candidate in version_reports[1:]:
            checks = {
                "coverage_not_lower": candidate["coverage"]["coverage_rate"]
                >= baseline["coverage"]["coverage_rate"],
                "paired_recall_not_lower": candidate["paired"]["recall"]
                >= baseline["paired"]["recall"],
                "paired_f1_not_lower": candidate["paired"]["f1"]
                >= baseline["paired"]["f1"],
                "false_gains_not_higher": candidate["paired"]["false_gain_count"]
                <= baseline["paired"]["false_gain_count"],
            }
            comparisons.append(
                {
                    "baseline": baseline["version"],
                    "candidate": candidate["version"],
                    "checks": checks,
                    "passes_fixture_gate": all(checks.values()),
                }
            )
        candidate_gate = {
            "note": (
                "Fixture-only diagnostic gate using the same frozen labels and "
                "vocabulary; this is not evidence of live model improvement."
            ),
            "comparisons": comparisons,
        }

    return {
        "fixture_version": fixture["version"],
        "provenance": fixture["provenance"],
        "provenance_type": fixture.get("provenance_type", "unspecified"),
        "review_status": fixture.get(
            "review_status", "synthetic_fixture_not_human_labels"
        ),
        "assistant_assisted_pilot_note": fixture.get(
            "assistant_assisted_pilot_note"
        ),
        "is_human_labeled": False,
        "vocabulary": {
            "path": str(vocabulary_file),
            "hash": vocabulary_hash,
        },
        "profile": sorted(profile),
        "sample_size": len(jobs),
        "common_comparable_posting_ids": sorted(common_ids),
        "versions": version_reports,
        "disagreements": disagreements,
        "drilldown": drilldown,
        "evaluation_split": split_company,
        "duplicate_family_split": split_family,
        "candidate_gate": candidate_gate,
        "labels_provenance": fixture["provenance"],
    }


def split_replay_fixture(
    fixture: Mapping[str, Any], *, group_by: str = "company"
) -> dict[str, Any]:
    """Split fixture jobs into development and locked sets by company/family."""
    if group_by not in ("company", "duplicate_family"):
        raise ReplayError("group_by must be 'company' or 'duplicate_family'")
    jobs = list(fixture["jobs"])
    groups: dict[str, list[str]] = defaultdict(list)
    for job in jobs:
        group_value = job.get(group_by)
        if not group_value:
            group_value = job.get("duplicate_family") or job["posting_id"]
        groups[str(group_value)].append(job["posting_id"])
    ordered_groups = sorted(groups)
    if len(ordered_groups) <= 1:
        development_groups = set(ordered_groups)
        locked_groups: set[str] = set()
    else:
        dev_count = max(1, round(len(ordered_groups) * 0.6))
        if dev_count >= len(ordered_groups):
            dev_count = len(ordered_groups) - 1
        development_groups = set(ordered_groups[:dev_count])
        locked_groups = set(ordered_groups[dev_count:])
    development_ids = sorted(
        pid
        for group in development_groups
        for pid in groups[group]
    )
    locked_ids = sorted(
        pid for group in locked_groups for pid in groups[group]
    )
    job_by_id = {job["posting_id"]: job for job in jobs}

    def balance(ids: Sequence[str]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for posting_id in ids:
            counts[str(job_by_id[posting_id].get("cohort", "unknown"))] += 1
        return dict(sorted(counts.items()))

    return {
        "group_by": group_by,
        "development_ids": development_ids,
        "locked_evaluation_ids": locked_ids,
        "development_groups": sorted(development_groups),
        "locked_evaluation_groups": sorted(locked_groups),
        "groups_disjoint": not (development_groups & locked_groups),
        "sample_size": len(jobs),
        "development_size": len(development_ids),
        "locked_evaluation_size": len(locked_ids),
        "class_balance": {
            "development": balance(development_ids),
            "locked_evaluation": balance(locked_ids),
        },
        "note": (
            "Groups (company or duplicate family) never cross the development "
            "and locked evaluation split; labels are not treated as human review."
        ),
    }


def write_blind_review_packet(
    fixture: Mapping[str, Any],
    report: Mapping[str, Any],
    output_path: str | Path,
    *,
    posting_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write a prediction-free blind worksheet for a replay disagreement."""
    job_by_id = {job["posting_id"]: job for job in fixture["jobs"]}
    if posting_ids is None:
        drilldown = report.get("drilldown")
        posting_ids = (
            [drilldown["posting_id"]] if drilldown is not None else []
        )
        if not posting_ids:
            posting_ids = [job["posting_id"] for job in fixture["jobs"][:1]]
    selected = [job_by_id[pid] for pid in posting_ids if pid in job_by_id]
    lines = [
        "# Blind replay review packet",
        "",
        "This packet is blind: no model outputs are shown. Read each posting description",
        "and fill in required_skills, preferred_skills and notes from the text.",
        "This is a synthetic demonstration fixture, not human-labeled ground truth.",
        "",
        "Instructions:",
        "- required_skills: skills explicitly required or core to the role.",
        "- preferred_skills: skills framed as preferred, plus, bonus or nice-to-have.",
        "- Notes: record ambiguity, alternative wording and evidence from the posting.",
        "- If a skill appears in both lists, keep it required only.",
        "",
        "---",
        "",
    ]
    for index, job in enumerate(selected, start=1):
        lines.extend(
            [
                f"## {index}. {job['company']} - {job['title']}",
                "",
                f"- **posting_id:** {job['posting_id']}",
                f"- **company:** {job['company']}",
                f"- **title:** {job['title']}",
                f"- **location:** {job.get('location', '')}",
                f"- **url:** {job['url']}",
                "",
                "required_skills:",
                "",
                "preferred_skills:",
                "",
                "notes:",
                "",
                "### Description",
                "",
                "```text",
                job["description"],
                "```",
                "",
                "---",
                "",
            ]
        )
    target = Path(output_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:
        raise ReplayError(f"cannot write blind review packet {target}: {exc}") from exc
    return {
        "output_path": str(target),
        "posting_ids": [job["posting_id"] for job in selected],
        "contains_model_predictions": False,
    }


def render_replay_text(report: Mapping[str, Any]) -> str:
    lines = [
        "Skill Lab extraction replay (synthetic fixture diagnostic)",
        f"  Provenance: {report['provenance']}",
        f"  Review status: {report['review_status']}; sample size: "
        f"{report['sample_size']}; vocabulary: {report['vocabulary']['hash']}",
        f"  Profile: {', '.join(report['profile'])}",
        "",
    ]
    for version in report["versions"]:
        coverage = version["coverage"]
        paired = version["paired"]
        lines.extend(
            [
                f"Version {version['version']} (model {version.get('model')}, prompt {version.get('prompt_version')})",
                f"  Coverage: {coverage['extracted_count']}/{coverage['sample_size']} "
                f"({coverage['coverage_rate'] * 100:.1f}%); abstained "
                f"{coverage['abstained_count']}; missing {coverage['missing_count']}",
                f"  Paired precision {paired['precision'] * 100:.1f}%; recall "
                f"{paired['recall'] * 100:.1f}%; F1 {paired['f1'] * 100:.1f}%",
                f"  Modality errors {paired['modality_errors']}; group errors "
                f"{paired['group_errors']}; false coverage gains "
                f"{paired['false_gain_count']}"
                + (
                    " (" + ", ".join(paired["false_gain_posting_ids"]) + ")"
                    if paired["false_gain_posting_ids"]
                    else ""
                ),
            ]
        )
    if report.get("drilldown"):
        drill = report["drilldown"]
        lines.extend(
            [
                "",
                f"Disagreement drilldown: #{drill['posting_id']} {drill['title']}",
                f"  Source: {drill['url']}",
                f"  Labels required groups: {drill['labels']['required_groups']}; "
                f"preferred: {drill['labels']['preferred_skills']}",
            ]
        )
        for version in drill["versions"]:
            lines.append(
                f"  {version['version']}: required {version['required_groups']}, "
                f"preferred {version['preferred_skills']}"
            )
    split = report["evaluation_split"]
    lines.extend(
        [
            "",
            f"Evaluation split by {split['group_by']}: development "
            f"{split['development_ids']}; locked evaluation "
            f"{split['locked_evaluation_ids']} (groups disjoint: "
            f"{split['groups_disjoint']})",
        ]
    )
    if report.get("candidate_gate"):
        lines.append(report["candidate_gate"]["note"])
        for item in report["candidate_gate"]["comparisons"]:
            lines.append(
                f"  {item['candidate']} vs {item['baseline']}: fixture gate "
                f"{'pass' if item['passes_fixture_gate'] else 'do not prefer'}"
            )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_FIXTURE_PATH",
    "ReplayError",
    "build_replay_report",
    "load_replay_fixture",
    "render_replay_text",
    "split_replay_fixture",
    "write_blind_review_packet",
]

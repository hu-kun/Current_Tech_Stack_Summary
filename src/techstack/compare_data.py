"""Read-only data adapters for the Skill Lab comparison experience.

The public sample mode uses the fixed acceptance fixture from SKILL_LAB.md and
contains no collected market data. Real snapshot adapters are added by the
snapshot milestone; this module keeps sample provenance explicit so synthetic
results are never presented as current US demand.
"""

from __future__ import annotations

from typing import Any

from .comparison import ComparisonJob, acceptance_fixture, compare_jobs
from .extraction import normalize_skill
from .provenance import (
    SAMPLE_FIXTURE_ID,
    SYNTHETIC_SAMPLE_PROVENANCE,
    sample_provenance_text,
)

SAMPLE_SNAPSHOT_ID = "sample"
SAMPLE_PROVENANCE = sample_provenance_text()


def _display_name(skill_key: str) -> str:
    display = normalize_skill(skill_key)[1]
    if display != skill_key:
        return display
    return " ".join(
        part[:1].upper() + part[1:] if part else part
        for part in skill_key.split(" ")
    )


def sample_candidate_skills() -> tuple[str, ...]:
    keys: set[str] = set()
    for job in acceptance_fixture():
        for group in job.required_groups:
            for skill in group:
                keys.add(normalize_skill(skill)[0])
        for skill in job.preferred_skills:
            keys.add(normalize_skill(skill)[0])
    ordered = sorted(keys, key=lambda key: (_display_name(key).casefold(), key))
    return tuple(_display_name(key) for key in ordered)


def sample_coverage() -> dict[str, Any]:
    jobs = acceptance_fixture()
    baseline = compare_jobs(jobs, cohorts=("DE", "AI"))
    return {
        "snapshot_id": SAMPLE_SNAPSHOT_ID,
        "data_mode": "sample",
        "fixture_identity": "in_memory_sample_fixture",
        "label": "Synthetic sample mode",
        "synthetic": True,
        "provenance": SAMPLE_PROVENANCE,
        "provenance_code": SYNTHETIC_SAMPLE_PROVENANCE,
        "fixture_id": SAMPLE_FIXTURE_ID,
        "scope_id": "sample_acceptance_fixture",
        "scope_label": "Public-safe synthetic acceptance fixture",
        "scope_version": "sample-v1",
        "extractor_version": "synthetic",
        "model": "synthetic",
        "vocabulary_hash": "synthetic",
        "dedup_version": "sample-v1",
        "observed_at_utc": None,
        "source_publication_note": (
            "No source publication or observation dates apply to the synthetic fixture."
        ),
        "freshness": "synthetic fixture (no live freshness)",
        "state": "sample",
        "cohorts": ["DE", "AI"],
        "coverage": {
            "postings_total": len(jobs),
            "members_total": len(jobs),
            "scorable_by_cohort": {
                "DE": baseline.cohort("DE").scorable_n,
                "AI": baseline.cohort("AI").scorable_n,
            },
            "combined_scorable": baseline.combined.scorable_n,
            "missing_extraction": len(
                baseline.cohort("DE").missing_extraction_posting_ids
            ),
            "unresolved": len(baseline.combined.unresolved_posting_ids),
            "preferred_only": len(
                baseline.combined.preferred_only_posting_ids
            ),
            "extraction_coverage_note": (
                "X1 intentionally lacks an extraction so incomplete data is "
                "separate from zero gain."
            ),
        },
    }


def sample_jobs() -> tuple[ComparisonJob, ...]:
    return acceptance_fixture()


def sample_posting_detail(posting_id: str) -> dict[str, Any] | None:
    job = next(
        (item for item in acceptance_fixture() if item.posting_id == posting_id),
        None,
    )
    if job is None:
        return None
    outcome = compare_jobs([job], cohorts=job.cohorts).jobs[0]
    required_groups = [
        {
            "group_id": f"required:{index}",
            "alternatives": list(group),
            "alternatives_display": [_display_name(skill) for skill in group],
            "logic": "OR within this group; all required groups are AND",
        }
        for index, group in enumerate(outcome.required_groups, start=1)
    ]
    return {
        "snapshot_id": SAMPLE_SNAPSHOT_ID,
        "data_mode": "sample",
        "fixture_identity": "in_memory_sample_fixture",
        "synthetic": True,
        "provenance": SAMPLE_PROVENANCE,
        "provenance_code": SYNTHETIC_SAMPLE_PROVENANCE,
        "fixture_id": SAMPLE_FIXTURE_ID,
        "posting_id": job.posting_id,
        "posting_version_id": None,
        "description_hash": None,
        "source": job.source,
        "source_posting_id": job.source_posting_id,
        "company": job.company,
        "title": job.title,
        "location": job.location,
        "url": job.url,
        "first_observed_at": job.first_observed_at,
        "observed_at_utc": None,
        "source_published_at": None,
        "source_updated_at": None,
        "cohorts": list(job.cohorts),
        "status": outcome.status,
        "required_groups": required_groups,
        "required_group_keys": [list(group) for group in outcome.required_groups],
        "preferred_skills": list(outcome.preferred_skills),
        "duties": list(outcome.duties),
        "examples": list(outcome.examples),
        "unresolved_groups": [
            list(group) for group in outcome.unresolved_groups
        ],
        "evidence": [],
        "description_text": None,
        "review_state": "unreviewed",
    }


def sample_dataset() -> dict[str, Any]:
    coverage = sample_coverage()
    return {
        **coverage,
        "jobs": list(acceptance_fixture()),
        "candidate_skills": list(sample_candidate_skills()),
    }

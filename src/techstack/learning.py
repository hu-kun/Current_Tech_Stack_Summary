"""Learning-priority report and local user profile.

Suggestions are ranked from the same deduplicated skill counts as
``techstack skills`` and combine four transparent signals:

- frequency: required share across comparable postings;
- preference: preferred share across comparable postings;
- role relevance: required share within postings extracted as the target role;
- adjacency and experience fit: co-occurrence with the skills the person
  reported, and how often postings naming the skill state a minimum number of
  years the person already meets.

Every suggestion lists its reasons and example postings. A skill absent from
the person's profile means it was not reported, not that the person lacks it.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import BoardConfig
from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION, normalize_skill
from .models import ExtractionSkill, PostingExtraction
from .report import ReportFilters, iso_utc
from .skills import SkillReportOptions, build_skill_report, select_report_sample

LEARNING_NOTES = [
    "A skill missing from your profile means you did not report it; it does not "
    "mean you lack it.",
    "A skill missing from these suggestions was not reported as a requirement "
    "in this sample; it does not mean the skill is unimportant.",
    "Shares divide by all comparable postings, including postings without an "
    "extraction (counted as not mentioning the skill).",
    "Score combines required share, preferred share, role relevance, "
    "co-occurrence with reported skills, and stated experience fit; weights "
    "are normalized over the signals available for the request.",
    "Experience fit uses minimum years stated in postings where the extractor "
    "found one; postings that do not state years are left out of that signal.",
]

WEIGHTS = {
    "frequency": 0.60,
    "preferred": 0.10,
    "role_relevance": 0.15,
    "adjacency": 0.15,
    "experience_fit": 0.15,
}


class ProfileError(ValueError):
    """Raised when a local profile file is invalid."""


@dataclass(frozen=True)
class LearningProfile:
    skills: tuple[str, ...] = ()
    target_role: str | None = None
    years_experience: float | None = None


def default_profile_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    env_path = os.environ.get("TECHSTACK_PROFILE")
    if env_path:
        return Path(env_path)
    return Path(".techstack") / "profile.yaml"


def load_profile(path: str | Path | None = None) -> LearningProfile:
    profile_path = default_profile_path(path)
    if not profile_path.exists():
        return LearningProfile()
    try:
        raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ProfileError(f"cannot read profile {profile_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ProfileError(f"invalid YAML in {profile_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProfileError(f"profile {profile_path} must be a mapping")
    skills_raw = raw.get("skills") or []
    if not isinstance(skills_raw, list) or not all(
        isinstance(skill, str) for skill in skills_raw
    ):
        raise ProfileError("profile 'skills' must be a list of strings")
    target_role = raw.get("target_role")
    if target_role is not None and not isinstance(target_role, str):
        raise ProfileError("profile 'target_role' must be a string")
    years = raw.get("years_experience")
    if years is not None:
        try:
            years = float(years)
        except (TypeError, ValueError) as exc:
            raise ProfileError("profile 'years_experience' must be a number") from exc
        if years < 0:
            raise ProfileError("profile 'years_experience' cannot be negative")
    return LearningProfile(
        skills=tuple(skill.strip() for skill in skills_raw if skill.strip()),
        target_role=target_role.strip() if isinstance(target_role, str) and target_role.strip() else None,
        years_experience=years,
    )


def save_profile(
    profile: LearningProfile, path: str | Path | None = None
) -> Path:
    profile_path = default_profile_path(path)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"skills": list(profile.skills)}
    if profile.target_role:
        payload["target_role"] = profile.target_role
    if profile.years_experience is not None:
        payload["years_experience"] = profile.years_experience
    profile_path.write_text(
        "# Local learning profile used by `techstack learning`. Not uploaded.\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return profile_path


def parse_skills_text(text: str | Sequence[str] | None) -> tuple[str, ...]:
    """Split a comma/semicolon/newline separated skill list, preserving order."""
    if text is None:
        return ()
    parts: list[str] = []
    if isinstance(text, str):
        sources: list[str] = [text]
    else:
        sources = [str(item) for item in text]
    for source in sources:
        for chunk in source.replace(";", ",").replace("\n", ",").split(","):
            cleaned = chunk.strip()
            if cleaned and cleaned not in parts:
                parts.append(cleaned)
    return tuple(parts)


def _skill_lookup(report: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_key = {row["skill_key"]: row for row in report["skills"]}
    by_name = {row["skill_name"].casefold(): row for row in report["skills"]}
    return by_key, by_name


def _match_profile_skills(
    user_skills: Sequence[str], report: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str], set[str]]:
    by_key, by_name = _skill_lookup(report)
    matched: list[dict[str, Any]] = []
    unmatched: list[str] = []
    matched_keys: set[str] = set()
    for raw in user_skills:
        key, name = normalize_skill(raw)
        row = by_key.get(key) or by_name.get(name.casefold())
        if row is None:
            unmatched.append(raw)
            continue
        matched_keys.add(row["skill_key"])
        matched.append(
            {
                "input": raw,
                "skill_key": row["skill_key"],
                "skill_name": row["skill_name"],
                "required_count": row["required_count"],
                "preferred_count": row["preferred_count"],
                "required_share": row["required_share"],
                "preferred_share": row["preferred_share"],
            }
        )
    return matched, unmatched, matched_keys


def _extraction_signals(
    session: Session,
    description_hashes: set[str],
    *,
    extraction_version: str,
    model: str,
) -> tuple[dict[str, set[str]], dict[str, int | None]]:
    """Per-description skill keys and stated minimum years (current extraction)."""
    skills_by_hash: dict[str, set[str]] = defaultdict(set)
    years_by_hash: dict[str, int | None] = {}
    if not description_hashes:
        return skills_by_hash, years_by_hash
    rows = session.execute(
        select(
            PostingExtraction.description_hash,
            PostingExtraction.min_years_experience,
            ExtractionSkill.skill_key,
            ExtractionSkill.requirement,
        )
        .join(ExtractionSkill, ExtractionSkill.extraction_id == PostingExtraction.id)
        .where(
            PostingExtraction.description_hash.in_(description_hashes),
            PostingExtraction.extraction_version == extraction_version,
            PostingExtraction.model == model,
        )
    ).all()
    for description_hash, min_years, skill_key, requirement in rows:
        years_by_hash.setdefault(description_hash, min_years)
        skills_by_hash[description_hash].add(skill_key)
    return skills_by_hash, years_by_hash


def _find_role_group(
    report: dict[str, Any], target_role: str | None
) -> dict[str, Any] | None:
    if not target_role:
        return None
    wanted = target_role.strip().casefold()
    groups = report["breakdowns"]["by_role"]
    exact = [group for group in groups if group["name"].casefold() == wanted]
    if exact:
        return exact[0]
    partial = [group for group in groups if wanted in group["name"].casefold()]
    if partial:
        return max(partial, key=lambda group: group["postings"])
    return None


def build_learning_report(
    session: Session,
    *,
    configured_boards: Sequence[BoardConfig],
    filters: ReportFilters,
    user_skills: Sequence[str] = (),
    target_role: str | None = None,
    years_experience: float | None = None,
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    top_n: int = 10,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    if years_experience is not None and years_experience < 0:
        raise ValueError("years_experience cannot be negative")
    if top_n < 0:
        raise ValueError("top must be zero or greater")

    report = build_skill_report(
        session,
        configured_boards=configured_boards,
        options=SkillReportOptions(
            filters=filters,
            extraction_version=extraction_version,
            model=model,
            top_n=0,
        ),
        generated_at=generated_at,
    )
    sample = select_report_sample(session, filters)
    representative_hashes = {p.description_hash for p in sample.representatives}

    matched_profile, unmatched_profile, matched_keys = _match_profile_skills(
        user_skills, report
    )
    role_group = _find_role_group(report, target_role)
    role_skills = (
        {row["skill_key"]: row for row in role_group["skills"]} if role_group else {}
    )

    skills_by_hash, years_by_hash = _extraction_signals(
        session,
        representative_hashes,
        extraction_version=extraction_version,
        model=model,
    )
    extracted_hashes = set(skills_by_hash)

    # Postings requiring each user-reported skill (for adjacency and co-occurrence).
    user_keys = matched_keys
    candidate_keys = {
        row["skill_key"]
        for row in report["skills"]
        if row["required_count"] + row["preferred_count"] > 0
        and row["skill_key"] not in matched_keys
    }

    cooccurrence_with: dict[str, dict[str, int]] = {
        key: defaultdict(int) for key in candidate_keys
    }
    if user_keys:
        for description_hash, keys in skills_by_hash.items():
            shared_user = user_keys & keys
            if not shared_user:
                continue
            for candidate in candidate_keys & keys:
                for user_key in shared_user:
                    cooccurrence_with[candidate][user_key] += 1

    denominator = report["denominator"]["postings"]
    suggestions: list[dict[str, Any]] = []
    for row in report["skills"]:
        key = row["skill_key"]
        if key not in candidate_keys:
            continue
        mentions = row["required_count"] + row["preferred_count"]
        components: dict[str, float] = {
            "frequency": float(row["required_share"]),
            "preferred": float(row["preferred_share"]),
        }
        weights: dict[str, float] = {
            "frequency": WEIGHTS["frequency"],
            "preferred": WEIGHTS["preferred"],
        }
        reasons: list[str] = [
            f"Required in {row['required_count']} of {denominator} comparable "
            f"postings ({_pct(row['required_share'])}); preferred in "
            f"{row['preferred_count']} more ({_pct(row['preferred_share'])})."
        ]

        if role_group is not None:
            role_row = role_skills.get(key)
            role_share = float(role_row["required_share"]) if role_row else 0.0
            components["role_relevance"] = role_share
            weights["role_relevance"] = WEIGHTS["role_relevance"]
            reasons.append(
                f"Target role '{role_group['name']}': required in "
                f"{role_row['required_count'] if role_row else 0} of "
                f"{role_group['postings']} postings extracted as that role "
                f"({_pct(role_share)})."
            )
        elif target_role:
            reasons.append(
                f"No postings extracted as target role '{target_role}', so role "
                "relevance was not applied."
            )

        if user_keys:
            co = cooccurrence_with[key]
            co_pairs = sorted(co.items(), key=lambda item: (-item[1], item[0]))
            adjacency = min(1.0, sum(co.values()) / mentions) if mentions else 0.0
            components["adjacency"] = adjacency
            weights["adjacency"] = WEIGHTS["adjacency"]
            if co_pairs:
                names = _display_names(report)
                parts = [
                    f"{names.get(user_key, user_key)} ({count})"
                    for user_key, count in co_pairs[:3]
                ]
                reasons.append(
                    "Co-occurs with your reported skills in postings mentioning "
                    f"it: {', '.join(parts)}."
                )
            else:
                reasons.append(
                    "Does not co-occur with your reported skills in this sample."
                )

        experience: dict[str, Any] | None = None
        if years_experience is not None:
            stated = 0
            eligible = 0
            for description_hash, keys in skills_by_hash.items():
                if key not in keys:
                    continue
                min_years = years_by_hash.get(description_hash)
                if min_years is None:
                    continue
                stated += 1
                if min_years <= years_experience:
                    eligible += 1
            if stated:
                experience = {
                    "stated_postings": stated,
                    "eligible_postings": eligible,
                    "eligible_share": round(eligible / stated, 4),
                }
                components["experience_fit"] = eligible / stated
                weights["experience_fit"] = WEIGHTS["experience_fit"]
                reasons.append(
                    f"Experience fit: {eligible} of {stated} postings naming it "
                    f"and stating minimum years accept up to {years_experience:g}."
                )
            else:
                experience = {"stated_postings": 0, "eligible_postings": 0, "eligible_share": None}
                reasons.append(
                    "Experience fit not applied: no posting naming it states "
                    "minimum years."
                )

        weight_total = sum(weights.values())
        score = (
            sum(weights[name] * components[name] for name in weights) / weight_total
            if weight_total
            else 0.0
        )
        suggestions.append(
            {
                "skill_key": key,
                "skill_name": row["skill_name"],
                "score": round(score, 4),
                "required_count": row["required_count"],
                "preferred_count": row["preferred_count"],
                "any_count": row["any_count"],
                "required_share": row["required_share"],
                "preferred_share": row["preferred_share"],
                "any_share": row["any_share"],
                "components": {name: round(value, 4) for name, value in components.items()},
                "weights": {name: weights[name] for name in weights},
                "role_relevance": components.get("role_relevance"),
                "adjacency": components.get("adjacency"),
                "experience": experience,
                "reasons": reasons,
                "required_examples": row["required_examples"],
                "preferred_examples": row["preferred_examples"],
            }
        )

    suggestions.sort(
        key=lambda item: (-item["score"], -item["required_count"], item["skill_name"].lower())
    )
    if top_n > 0:
        suggestions = suggestions[:top_n]

    role_match: dict[str, Any] | None = None
    if target_role:
        role_match = {
            "requested": target_role,
            "matched": role_group is not None,
            "role_name": role_group["name"] if role_group else None,
            "postings": role_group["postings"] if role_group else 0,
            "extracted_postings": role_group["extracted_postings"] if role_group else 0,
            "available_roles": [group["name"] for group in report["breakdowns"]["by_role"]],
        }

    return {
        "generated_at": iso_utc(generated_at or datetime.now().astimezone()),
        "notes": list(LEARNING_NOTES),
        "filters": report["filters"],
        "extraction": report["extraction"],
        "profile": {
            "skills": list(user_skills),
            "matched_skills": matched_profile,
            "unmatched_skills": unmatched_profile,
            "target_role": target_role,
            "years_experience": years_experience,
        },
        "target_role_match": role_match,
        "sample": {
            **report["sample"],
            "extracted_postings": len(extracted_hashes),
        },
        "denominator": report["denominator"],
        "suggestions": suggestions,
    }


def _display_names(report: dict[str, Any]) -> dict[str, str]:
    return {row["skill_key"]: row["skill_name"] for row in report["skills"]}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_learning_text(report: dict[str, Any]) -> str:
    profile = report["profile"]
    sample = report["sample"]
    denominator = report["denominator"]["postings"]
    lines = [
        f"Learning priorities - generated {report['generated_at']}",
        "",
        "Profile (for this request; not saved)",
        f"  Skills reported: {', '.join(profile['skills']) or '(none)'}",
    ]
    if profile["target_role"]:
        lines.append(f"  Target role: {profile['target_role']}")
    if profile["years_experience"] is not None:
        lines.append(f"  Years of experience: {profile['years_experience']:g}")
    for item in profile["matched_skills"]:
        lines.append(
            f"  Reported and seen in sample: {item['skill_name']} "
            f"(required {_pct(item['required_share'])}, "
            f"preferred {_pct(item['preferred_share'])})"
        )
    if profile["unmatched_skills"]:
        lines.append(
            "  Reported but not extracted in this sample (not the same as "
            f"lacking them): {', '.join(profile['unmatched_skills'])}"
        )
    role_match = report.get("target_role_match")
    if role_match:
        if role_match["matched"]:
            lines.append(
                f"  Target role matched extracted role '{role_match['role_name']}' "
                f"({role_match['postings']} postings, "
                f"{role_match['extracted_postings']} extracted)"
            )
        else:
            roles = ", ".join(role_match["available_roles"]) or "(none)"
            lines.append(
                f"  Target role '{role_match['requested']}' was not found among "
                f"extracted roles; available: {roles}"
            )
    lines.append("")
    lines.append("Sample")
    lines.append(
        f"  Comparable postings (after duplicate groups): {denominator}; "
        f"extraction coverage: {sample['extracted_postings']} of {denominator} "
        f"({sample['missing_extractions']} missing, counted in the denominator)"
    )
    lines.append("")
    lines.append(f"Suggested learning priorities (top {len(report['suggestions'])})")
    if not report["suggestions"]:
        lines.append("  No suggestions: no reported skills in the sample or all skills already reported.")
    for index, item in enumerate(report["suggestions"], start=1):
        lines.append(
            f"  {index}. {item['skill_name']} - score {item['score']:.2f} | "
            f"required {item['required_count']}/{denominator} "
            f"({_pct(item['required_share'])}), preferred "
            f"{item['preferred_count']}/{denominator} ({_pct(item['preferred_share'])})"
        )
        for reason in item["reasons"]:
            lines.append(f"     - {reason}")
        examples = item["required_examples"] + item["preferred_examples"]
        if examples:
            lines.append("     Examples:")
            for example in examples[:3]:
                lines.append(
                    f"       {example['company']} - {example['title']} "
                    f"({example['location'] or 'location not stated'}): {example['url']}"
                )
    lines.append("")
    lines.append("Notes")
    for note in report["notes"]:
        lines.append(f"  - {note}")
    return "\n".join(lines)

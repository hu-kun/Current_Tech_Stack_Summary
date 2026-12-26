"""Pure Skill Lab comparison engine.

The simulator answers a narrow question: given a deduplicated set of
representative postings, their required skill groups, and a reported profile,
which additional trial skills would cover more postings in each cohort?

Rules:

- A required group is an OR of interchangeable skill keys (for example Python
  or Java). Required groups combine as AND.
- A posting is *scorable* only when it has a valid extraction and at least one
  unambiguous required group. Missing extractions, unresolved alternative
  groups, preferred-only postings and conflicting duplicate representatives are
  reported separately and excluded from coverage denominators.
- Preferred skills, duties, examples and unresolved groups never affect
  coverage.
- A missing skill from the reported profile means it was not reported. It is
  never treated as proof that the person lacks the skill.

All calculations are pure functions over canonicalized inputs. Database and
web layers are responsible for loading and persisting data; this module never
writes anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from .extraction import normalize_skill
from .learning import parse_skills_text

COMPARISON_NOTES = (
    "A skill missing from the reported profile means it was not reported; it is "
    "not treated as absent or unknown.",
    "Required groups combine as AND; alternatives inside one group combine as OR.",
    "Preferred skills, duties, examples and unresolved groups are shown separately "
    "and never affect coverage.",
    "Coverage is technical skill coverage only; it does not predict hiring, "
    "seniority, sponsorship or interview outcomes.",
)

STATUS_SCORABLE = "scorable"
STATUS_MISSING_EXTRACTION = "missing_extraction"
STATUS_UNRESOLVED = "unresolved"
STATUS_PREFERRED_ONLY = "preferred_only"
STATUS_EMPTY = "empty"
STATUS_CONFLICT = "conflict"

MAX_TRIAL_SKILLS = 2


@dataclass(frozen=True)
class ComparisonJob:
    """Canonical input for one representative posting."""

    posting_id: str
    cohorts: tuple[str, ...]
    required_groups: tuple[tuple[str, ...], ...] = ()
    preferred_skills: tuple[str, ...] = ()
    duties: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    unresolved_groups: tuple[tuple[str, ...], ...] = ()
    missing_extraction: bool = False
    company: str | None = None
    title: str | None = None
    location: str | None = None
    url: str | None = None
    first_observed_at: str | None = None
    source: str | None = None
    source_posting_id: str | None = None


@dataclass(frozen=True)
class JobOutcome:
    posting_id: str
    cohorts: tuple[str, ...]
    status: str
    required_groups: tuple[tuple[str, ...], ...]
    preferred_skills: tuple[str, ...]
    duties: tuple[str, ...]
    examples: tuple[str, ...]
    unresolved_groups: tuple[tuple[str, ...], ...]
    covered_before: bool | None
    covered_after: bool | None
    changed: bool
    conflicting_duplicates: bool = False
    company: str | None = None
    title: str | None = None
    location: str | None = None
    url: str | None = None
    first_observed_at: str | None = None
    source: str | None = None
    source_posting_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "posting_id": self.posting_id,
            "cohorts": list(self.cohorts),
            "status": self.status,
            "required_groups": [list(group) for group in self.required_groups],
            "preferred_skills": list(self.preferred_skills),
            "duties": list(self.duties),
            "examples": list(self.examples),
            "unresolved_groups": [
                list(group) for group in self.unresolved_groups
            ],
            "covered_before": self.covered_before,
            "covered_after": self.covered_after,
            "changed": self.changed,
            "conflicting_duplicates": self.conflicting_duplicates,
            "company": self.company,
            "title": self.title,
            "location": self.location,
            "url": self.url,
            "first_observed_at": self.first_observed_at,
            "source": self.source,
            "source_posting_id": self.source_posting_id,
        }


@dataclass(frozen=True)
class CohortSummary:
    cohort: str
    scorable_n: int
    covered_before: int
    covered_after: int
    gain_count: int
    before_share: float | None
    after_share: float | None
    gain_percentage_points: float | None
    scorable_posting_ids: tuple[str, ...]
    changed_posting_ids: tuple[str, ...]
    missing_extraction_posting_ids: tuple[str, ...] = ()
    unresolved_posting_ids: tuple[str, ...] = ()
    preferred_only_posting_ids: tuple[str, ...] = ()
    empty_requirement_posting_ids: tuple[str, ...] = ()
    conflicting_posting_ids: tuple[str, ...] = ()
    preferred_posting_ids: tuple[str, ...] = ()
    duty_posting_ids: tuple[str, ...] = ()
    example_posting_ids: tuple[str, ...] = ()
    cohorts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort,
            "scorable_n": self.scorable_n,
            "covered_before": self.covered_before,
            "covered_after": self.covered_after,
            "gain_count": self.gain_count,
            "before_share": self.before_share,
            "after_share": self.after_share,
            "gain_percentage_points": self.gain_percentage_points,
            "scorable_posting_ids": list(self.scorable_posting_ids),
            "changed_posting_ids": list(self.changed_posting_ids),
            "missing_extraction_posting_ids": list(
                self.missing_extraction_posting_ids
            ),
            "unresolved_posting_ids": list(self.unresolved_posting_ids),
            "preferred_only_posting_ids": list(
                self.preferred_only_posting_ids
            ),
            "empty_requirement_posting_ids": list(
                self.empty_requirement_posting_ids
            ),
            "conflicting_posting_ids": list(self.conflicting_posting_ids),
            "preferred_posting_ids": list(self.preferred_posting_ids),
            "duty_posting_ids": list(self.duty_posting_ids),
            "example_posting_ids": list(self.example_posting_ids),
            "cohorts": list(self.cohorts),
        }


@dataclass(frozen=True)
class ComparisonResult:
    cohorts: tuple[str, ...]
    reported_skills: tuple[str, ...]
    trial_skills: tuple[str, ...]
    cohort_results: dict[str, CohortSummary]
    combined: CohortSummary
    jobs: tuple[JobOutcome, ...]
    notes: tuple[str, ...] = COMPARISON_NOTES

    @property
    def changed_posting_ids(self) -> tuple[str, ...]:
        return self.combined.changed_posting_ids

    def cohort(self, name: str) -> CohortSummary:
        return self.cohort_results[name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohorts": list(self.cohorts),
            "reported_skills": list(self.reported_skills),
            "trial_skills": list(self.trial_skills),
            "cohort_results": {
                name: summary.to_dict()
                for name, summary in self.cohort_results.items()
            },
            "combined": self.combined.to_dict(),
            "changed_posting_ids": list(self.changed_posting_ids),
            "jobs": [job.to_dict() for job in self.jobs],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RankedPair:
    trial_skills: tuple[str, ...]
    trial_skill_names: tuple[str, ...]
    min_gain_percentage_points: float
    distinct_new_posting_ids: tuple[str, ...]
    distinct_new_jobs: int
    cohort_gains: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_skills": list(self.trial_skills),
            "trial_skill_names": list(self.trial_skill_names),
            "min_gain_percentage_points": self.min_gain_percentage_points,
            "distinct_new_posting_ids": list(self.distinct_new_posting_ids),
            "distinct_new_jobs": self.distinct_new_jobs,
            "cohort_gains": self.cohort_gains,
        }


@dataclass(frozen=True)
class PairRankingResult:
    cohorts: tuple[str, ...]
    suppressed: bool
    reason: str | None
    pairs: tuple[RankedPair, ...]
    candidates: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohorts": list(self.cohorts),
            "suppressed": self.suppressed,
            "reason": self.reason,
            "candidates": list(self.candidates),
            "pairs": [pair.to_dict() for pair in self.pairs],
        }


def _display_name(skill_key: str) -> str:
    display = normalize_skill(skill_key)[1]
    if display != skill_key:
        return display
    return " ".join(
        part[:1].upper() + part[1:] if part else part
        for part in skill_key.split(" ")
    )


def _canonical_key(
    value: object, vocabulary: Mapping[str, str] | None
) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    key = normalize_skill(text)[0]
    if not key:
        return None
    if vocabulary is not None:
        key = vocabulary.get(key, key)
    return key


def _canonical_skill_list(
    values: object, vocabulary: Mapping[str, str] | None
) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        sources: list[object] = [values]
    elif isinstance(values, Mapping):
        sources = list(values.keys())
    elif isinstance(values, Iterable):
        sources = list(values)
    else:
        sources = [values]
    keys: list[str] = []
    for value in sources:
        key = _canonical_key(value, vocabulary)
        if key and key not in keys:
            keys.append(key)
    return tuple(keys)


def _canonical_group_list(
    values: object, vocabulary: Mapping[str, str] | None
) -> tuple[tuple[str, ...], ...]:
    if values is None:
        return ()
    groups: tuple[tuple[str, ...], ...] = ()
    if isinstance(values, str) or isinstance(values, Mapping):
        raw_groups: list[object] = [values]
    else:
        raw_groups = list(values)
    result: list[tuple[str, ...]] = []
    for group in raw_groups:
        if isinstance(group, str):
            skills = _canonical_skill_list(group, vocabulary)
        elif isinstance(group, Iterable) and not isinstance(group, Mapping):
            skills = _canonical_skill_list(list(group), vocabulary)
        else:
            skills = _canonical_skill_list(group, vocabulary)
        result.append(tuple(skills))
    return tuple(result)


def normalize_reported_profile(
    profile: object, *, vocabulary: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Parse a profile with the existing profile parser and canonicalize keys."""
    parsed = parse_skills_text(profile if profile is not None else ())
    return _canonical_skill_list(parsed, vocabulary)


def normalize_trial_skills(
    trial_skills: object, *, vocabulary: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Canonicalize up to two distinct trial skills (raising for more)."""
    parsed = parse_skills_text(trial_skills if trial_skills is not None else ())
    keys = _canonical_skill_list(parsed, vocabulary)
    if len(keys) > MAX_TRIAL_SKILLS:
        raise ValueError(
            f"at most {MAX_TRIAL_SKILLS} distinct trial skills are supported"
        )
    return keys


def _coerce_raw_job(raw: ComparisonJob | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(raw, ComparisonJob):
        return {
            "posting_id": raw.posting_id,
            "cohorts": raw.cohorts,
            "required_groups": raw.required_groups,
            "preferred_skills": raw.preferred_skills,
            "duties": raw.duties,
            "examples": raw.examples,
            "unresolved_groups": raw.unresolved_groups,
            "missing_extraction": raw.missing_extraction,
            "company": raw.company,
            "title": raw.title,
            "location": raw.location,
            "url": raw.url,
            "first_observed_at": raw.first_observed_at,
            "source": raw.source,
            "source_posting_id": raw.source_posting_id,
        }
    if isinstance(raw, Mapping):
        return raw
    raise TypeError("jobs must be ComparisonJob instances or mappings")


@dataclass(frozen=True)
class _PreparedJob:
    posting_id: str
    cohorts: tuple[str, ...]
    required_groups: tuple[tuple[str, ...], ...]
    preferred_skills: tuple[str, ...]
    duties: tuple[str, ...]
    examples: tuple[str, ...]
    unresolved_groups: tuple[tuple[str, ...], ...]
    missing_extraction: bool
    company: str | None
    title: str | None
    location: str | None
    url: str | None
    first_observed_at: str | None
    source: str | None
    source_posting_id: str | None
    conflicting_duplicates: bool = False

    @property
    def signature(self) -> tuple[Any, ...]:
        def sorted_groups(
            groups: tuple[tuple[str, ...], ...],
        ) -> tuple[tuple[str, ...], ...]:
            return tuple(sorted(tuple(sorted(group)) for group in groups))

        return (
            sorted_groups(self.required_groups),
            tuple(sorted(self.preferred_skills)),
            tuple(sorted(self.duties)),
            tuple(sorted(self.examples)),
            sorted_groups(self.unresolved_groups),
            self.missing_extraction,
        )

    @property
    def status(self) -> str:
        if self.conflicting_duplicates:
            return STATUS_CONFLICT
        if self.missing_extraction:
            return STATUS_MISSING_EXTRACTION
        if self.unresolved_groups or any(
            not group for group in self.required_groups
        ):
            return STATUS_UNRESOLVED
        if not self.required_groups:
            if self.preferred_skills:
                return STATUS_PREFERRED_ONLY
            return STATUS_EMPTY
        return STATUS_SCORABLE

    def covered(self, profile: set[str]) -> bool:
        if self.status != STATUS_SCORABLE:
            return False
        return all(
            any(skill in profile for skill in group)
            for group in self.required_groups
        )


def _prepare_jobs(
    jobs: Iterable[ComparisonJob | Mapping[str, Any]],
    vocabulary: Mapping[str, str] | None,
) -> list[_PreparedJob]:
    prepared: dict[str, _PreparedJob] = {}
    order: list[str] = []
    for raw in jobs:
        item = _coerce_raw_job(raw)
        raw_id = item.get("posting_id")
        if raw_id is None or not str(raw_id).strip():
            raise ValueError("each job requires a non-empty posting_id")
        posting_id = str(raw_id)
        raw_cohorts = item.get("cohorts")
        if raw_cohorts is None:
            raw_cohorts = item.get("roles", ())
        if isinstance(raw_cohorts, str):
            cohorts_list = [raw_cohorts]
        else:
            cohorts_list = list(raw_cohorts or ())
        cohorts = tuple(
            dict.fromkeys(str(cohort).strip() for cohort in cohorts_list if str(cohort).strip())
        )
        prepared_job = _PreparedJob(
            posting_id=posting_id,
            cohorts=cohorts,
            required_groups=_canonical_group_list(
                item.get("required_groups"), vocabulary
            ),
            preferred_skills=_canonical_skill_list(
                item.get("preferred_skills"), vocabulary
            ),
            duties=_canonical_skill_list(item.get("duties"), vocabulary),
            examples=_canonical_skill_list(item.get("examples"), vocabulary),
            unresolved_groups=_canonical_group_list(
                item.get("unresolved_groups"), vocabulary
            ),
            missing_extraction=bool(item.get("missing_extraction", False)),
            company=item.get("company"),
            title=item.get("title"),
            location=item.get("location"),
            url=item.get("url"),
            first_observed_at=item.get("first_observed_at"),
            source=item.get("source"),
            source_posting_id=item.get("source_posting_id"),
        )
        existing = prepared.get(posting_id)
        if existing is None:
            prepared[posting_id] = prepared_job
            order.append(posting_id)
            continue
        merged_cohorts = tuple(
            dict.fromkeys((*existing.cohorts, *prepared_job.cohorts))
        )
        if existing.signature != prepared_job.signature:
            # Same representative ID with contradictory requirements: keep it
            # out of scorable counts and expose the conflict separately.
            prepared[posting_id] = _PreparedJob(
                posting_id=posting_id,
                cohorts=merged_cohorts,
                required_groups=existing.required_groups,
                preferred_skills=existing.preferred_skills,
                duties=existing.duties,
                examples=existing.examples,
                unresolved_groups=existing.unresolved_groups,
                missing_extraction=existing.missing_extraction,
                company=existing.company or prepared_job.company,
                title=existing.title or prepared_job.title,
                location=existing.location or prepared_job.location,
                url=existing.url or prepared_job.url,
                first_observed_at=existing.first_observed_at
                or prepared_job.first_observed_at,
                source=existing.source or prepared_job.source,
                source_posting_id=existing.source_posting_id
                or prepared_job.source_posting_id,
                conflicting_duplicates=True,
            )
        else:
            prepared[posting_id] = _PreparedJob(
                posting_id=posting_id,
                cohorts=merged_cohorts,
                required_groups=existing.required_groups,
                preferred_skills=existing.preferred_skills,
                duties=existing.duties,
                examples=existing.examples,
                unresolved_groups=existing.unresolved_groups,
                missing_extraction=existing.missing_extraction,
                company=existing.company or prepared_job.company,
                title=existing.title or prepared_job.title,
                location=existing.location or prepared_job.location,
                url=existing.url or prepared_job.url,
                first_observed_at=existing.first_observed_at
                or prepared_job.first_observed_at,
                source=existing.source or prepared_job.source,
                source_posting_id=existing.source_posting_id
                or prepared_job.source_posting_id,
                conflicting_duplicates=existing.conflicting_duplicates,
            )
    return [prepared[posting_id] for posting_id in order]


def _outcome(
    job: _PreparedJob,
    *,
    before_profile: set[str],
    after_profile: set[str],
) -> JobOutcome:
    scorable = job.status == STATUS_SCORABLE
    before = job.covered(before_profile) if scorable else None
    after = job.covered(after_profile) if scorable else None
    return JobOutcome(
        posting_id=job.posting_id,
        cohorts=job.cohorts,
        status=job.status,
        required_groups=job.required_groups,
        preferred_skills=job.preferred_skills,
        duties=job.duties,
        examples=job.examples,
        unresolved_groups=job.unresolved_groups,
        covered_before=before,
        covered_after=after,
        changed=bool(scorable and before is False and after is True),
        conflicting_duplicates=job.conflicting_duplicates,
        company=job.company,
        title=job.title,
        location=job.location,
        url=job.url,
        first_observed_at=job.first_observed_at,
        source=job.source,
        source_posting_id=job.source_posting_id,
    )


def _summarize_cohort(
    cohort: str,
    outcomes: Sequence[JobOutcome],
    *,
    cohorts: tuple[str, ...] = (),
) -> CohortSummary:
    scorable = [o for o in outcomes if o.status == STATUS_SCORABLE]
    covered_before = sum(1 for o in scorable if o.covered_before)
    covered_after = sum(1 for o in scorable if o.covered_after)
    changed = [o for o in scorable if o.changed]
    scorable_n = len(scorable)
    if scorable_n:
        before_share: float | None = covered_before / scorable_n
        after_share: float | None = covered_after / scorable_n
        gain_pp: float | None = round(
            (covered_after - covered_before) / scorable_n * 100, 2
        )
    else:
        before_share = None
        after_share = None
        gain_pp = None
    return CohortSummary(
        cohort=cohort,
        scorable_n=scorable_n,
        covered_before=covered_before,
        covered_after=covered_after,
        gain_count=covered_after - covered_before,
        before_share=before_share,
        after_share=after_share,
        gain_percentage_points=gain_pp,
        scorable_posting_ids=tuple(o.posting_id for o in scorable),
        changed_posting_ids=tuple(o.posting_id for o in changed),
        missing_extraction_posting_ids=tuple(
            o.posting_id for o in outcomes if o.status == STATUS_MISSING_EXTRACTION
        ),
        unresolved_posting_ids=tuple(
            o.posting_id for o in outcomes if o.status == STATUS_UNRESOLVED
        ),
        preferred_only_posting_ids=tuple(
            o.posting_id for o in outcomes if o.status == STATUS_PREFERRED_ONLY
        ),
        empty_requirement_posting_ids=tuple(
            o.posting_id for o in outcomes if o.status == STATUS_EMPTY
        ),
        conflicting_posting_ids=tuple(
            o.posting_id for o in outcomes if o.status == STATUS_CONFLICT
        ),
        preferred_posting_ids=tuple(
            o.posting_id for o in outcomes if o.preferred_skills
        ),
        duty_posting_ids=tuple(o.posting_id for o in outcomes if o.duties),
        example_posting_ids=tuple(o.posting_id for o in outcomes if o.examples),
        cohorts=cohorts,
    )


def _compare_prepared(
    prepared: Sequence[_PreparedJob],
    *,
    cohorts: Sequence[str] | None,
    reported_profile: object,
    trial_skills: object,
    vocabulary: Mapping[str, str] | None,
) -> ComparisonResult:
    reported = normalize_reported_profile(
        reported_profile, vocabulary=vocabulary
    )
    trials = normalize_trial_skills(trial_skills, vocabulary=vocabulary)
    requested_cohorts = tuple(
        dict.fromkeys(str(c).strip() for c in (cohorts or ()) if str(c).strip())
    )
    if not requested_cohorts:
        requested_cohorts = tuple(
            sorted({cohort for job in prepared for cohort in job.cohorts})
        )
    requested_set = set(requested_cohorts)

    before_profile = set(reported)
    after_profile = set(reported) | set(trials)
    outcomes = [
        _outcome(
            job,
            before_profile=before_profile,
            after_profile=after_profile,
        )
        for job in prepared
    ]

    cohort_results: dict[str, CohortSummary] = {}
    for cohort in requested_cohorts:
        cohort_outcomes = [
            outcome for outcome in outcomes if cohort in outcome.cohorts
        ]
        cohort_results[cohort] = _summarize_cohort(cohort, cohort_outcomes)

    combined_outcomes = [
        outcome
        for outcome in outcomes
        if requested_set.intersection(outcome.cohorts)
    ]
    combined = _summarize_cohort(
        "combined", combined_outcomes, cohorts=requested_cohorts
    )
    return ComparisonResult(
        cohorts=requested_cohorts,
        reported_skills=reported,
        trial_skills=trials,
        cohort_results=cohort_results,
        combined=combined,
        jobs=tuple(outcomes),
    )


def compare_jobs(
    jobs: Iterable[ComparisonJob | Mapping[str, Any]],
    *,
    cohorts: Sequence[str] | None = None,
    reported_profile: object = (),
    trial_skills: object = (),
    vocabulary: Mapping[str, str] | None = None,
) -> ComparisonResult:
    """Compare coverage before and after adding up to two trial skills.

    ``jobs`` are canonical job records with role memberships and skill groups.
    The same representative posting ID is deduplicated: repeated identical
    records merge their cohorts, while conflicting duplicates are excluded from
    scorable counts and reported separately.
    """
    prepared = _prepare_jobs(jobs, vocabulary)
    return _compare_prepared(
        prepared,
        cohorts=cohorts,
        reported_profile=reported_profile,
        trial_skills=trial_skills,
        vocabulary=vocabulary,
    )


def rank_skill_pairs(
    jobs: Iterable[ComparisonJob | Mapping[str, Any]],
    *,
    cohorts: Sequence[str],
    reported_profile: object = (),
    candidate_skills: object = (),
    vocabulary: Mapping[str, str] | None = None,
    include_single_skills: bool = True,
) -> PairRankingResult:
    """Rank shortlisted one/two-skill trials for balanced cohort gains.

    Ranking key: larger smaller-of-two percentage-point gain, then more
    distinct newly covered representatives, then fewer trial skills, then
    stable skill-name order. If either cohort has no scorable postings the
    ranking is suppressed rather than dividing by an empty denominator.
    """
    requested_cohorts = tuple(dict.fromkeys(str(c) for c in cohorts))
    if len(requested_cohorts) != 2 or len(set(requested_cohorts)) != 2:
        raise ValueError("ranking requires exactly two distinct cohorts")
    prepared = _prepare_jobs(jobs, vocabulary)
    reported = normalize_reported_profile(
        reported_profile, vocabulary=vocabulary
    )
    baseline = _compare_prepared(
        prepared,
        cohorts=requested_cohorts,
        reported_profile=reported,
        trial_skills=(),
        vocabulary=vocabulary,
    )
    empty = [
        name
        for name in requested_cohorts
        if baseline.cohort_results[name].scorable_n == 0
    ]
    if empty:
        return PairRankingResult(
            cohorts=requested_cohorts,
            suppressed=True,
            reason=(
                "ranking suppressed because cohort(s) have no scorable postings: "
                + ", ".join(empty)
            ),
            pairs=(),
            candidates=(),
        )

    raw_candidates = parse_skills_text(
        candidate_skills if candidate_skills is not None else ()
    )
    candidate_keys = [
        key
        for key in _canonical_skill_list(raw_candidates, vocabulary)
        if key not in set(reported)
    ]
    candidate_keys.sort(key=lambda key: (_display_name(key).casefold(), key))

    ranked: list[tuple[tuple[Any, ...], RankedPair]] = []
    max_size = min(MAX_TRIAL_SKILLS, len(candidate_keys))
    sizes = range(1, max_size + 1) if include_single_skills else (
        [2] if max_size >= 2 else []
    )
    for size in sizes:
        for combo in combinations(candidate_keys, size):
            if len(set(combo)) != size:
                continue
            result = _compare_prepared(
                prepared,
                cohorts=requested_cohorts,
                reported_profile=reported,
                trial_skills=combo,
                vocabulary=vocabulary,
            )
            gains = [
                result.cohort_results[name].gain_percentage_points or 0.0
                for name in requested_cohorts
            ]
            min_gain = min(gains)
            new_ids = result.combined.changed_posting_ids
            names = tuple(_display_name(key) for key in combo)
            pair = RankedPair(
                trial_skills=tuple(combo),
                trial_skill_names=names,
                min_gain_percentage_points=round(float(min_gain), 2),
                distinct_new_posting_ids=new_ids,
                distinct_new_jobs=len(new_ids),
                cohort_gains={
                    name: {
                        "gain_count": result.cohort_results[name].gain_count,
                        "gain_percentage_points": result.cohort_results[
                            name
                        ].gain_percentage_points,
                    }
                    for name in requested_cohorts
                },
            )
            sort_key = (
                -float(min_gain),
                -len(new_ids),
                size,
                tuple(
                    sorted((name.casefold(), name) for name in names)
                ),
            )
            ranked.append((sort_key, pair))
    ranked.sort(key=lambda item: item[0])
    return PairRankingResult(
        cohorts=requested_cohorts,
        suppressed=False,
        reason=None,
        pairs=tuple(pair for _, pair in ranked),
        candidates=tuple(candidate_keys),
    )


def build_weekend_exercise(
    trial_skills: object = (),
    *,
    reported_profile: object = (),
) -> dict[str, Any]:
    """Return one practical weekend exercise tied to the chosen combination.

    Trial skills are explicitly hypothetical and kept separate from the
    reported profile.
    """
    trials = normalize_trial_skills(trial_skills)
    reported = normalize_reported_profile(reported_profile)
    trial_names = [_display_name(key) for key in trials]
    reported_names = [_display_name(key) for key in reported]
    if not trial_names:
        return {
            "available": False,
            "title": "Choose up to two trial skills first",
            "summary": (
                "Pick one or two hypothetical skills to receive a small "
                "weekend exercise with a deliverable, test and effort estimate."
            ),
            "deliverable": None,
            "test": None,
            "estimated_effort": None,
            "hypothetical_skills": [],
            "demonstrated_skills": reported_names,
            "note": "Trial skills are hypothetical until you build and demonstrate them.",
        }
    label = " + ".join(trial_names)
    is_docker_eval = "docker" in trials and any(
        key in trials
        for key in ("rag", "llm evaluation", "ai evaluation", "evaluation harnesses", "llm")
    )
    if is_docker_eval:
        title = f"Weekend lab: package a frozen evaluator with {label}"
        summary = (
            "Containerize the existing evaluation script against a small frozen "
            "synthetic fixture and compare two extraction versions on identical cases."
        )
        deliverable = (
            "A public-safe repository containing the evaluator, frozen fixture, "
            "Dockerfile, pinned command and a short BEFORE/AFTER results note."
        )
    else:
        title = f"Weekend lab: demonstrate {label} on a small job-requirement fixture"
        summary = (
            f"Build a tiny reproducible tool that uses {label} to classify or "
            "query a frozen synthetic set of job requirements and exposes one testable command."
        )
        deliverable = (
            f"A public-safe repository with a frozen synthetic fixture, a command "
            f"that applies {label}, a concise README and the expected result."
        )
    test = (
        "A pytest (or shell test) that changes one input, runs the documented "
        "command and asserts the before/after output matches the stated expectation."
    )
    return {
        "available": True,
        "title": title,
        "summary": summary,
        "deliverable": deliverable,
        "test": test,
        "estimated_effort": "6–8 hours",
        "hypothetical_skills": trial_names,
        "demonstrated_skills": reported_names,
        "note": (
            "Trial skills are hypothetical practice targets, not demonstrated "
            "experience; keep them separate when describing your background."
        ),
    }


def acceptance_fixture() -> tuple[ComparisonJob, ...]:
    """Fixed public-safe acceptance fixture from the Skill Lab design."""
    return (
        ComparisonJob(
            posting_id="D1",
            cohorts=("DE",),
            required_groups=(("SQL",), ("Python", "Java")),
            company="Sample Data Co",
            title="Data Engineer",
            location="Sample US city",
            url="https://example.test/sample/de-1",
            source="synthetic",
            source_posting_id="D1",
        ),
        ComparisonJob(
            posting_id="A1",
            cohorts=("AI",),
            required_groups=(("Python",), ("RAG",)),
            company="Sample AI Co",
            title="Applied AI Engineer",
            location="Sample US city",
            url="https://example.test/sample/ai-1",
            source="synthetic",
            source_posting_id="A1",
        ),
        ComparisonJob(
            posting_id="B1",
            cohorts=("DE", "AI"),
            required_groups=(("SQL",), ("Docker",), ("RAG",)),
            company="Sample Platform Co",
            title="Data Platform Engineer",
            location="Remote - US",
            url="https://example.test/sample/both-1",
            source="synthetic",
            source_posting_id="B1",
        ),
        ComparisonJob(
            posting_id="X1",
            cohorts=("DE",),
            missing_extraction=True,
            company="Sample Missing Co",
            title="Data Engineer",
            location="Sample US city",
            url="https://example.test/sample/missing-1",
            source="synthetic",
            source_posting_id="X1",
        ),
    )


__all__ = [
    "COMPARISON_NOTES",
    "ComparisonJob",
    "ComparisonResult",
    "CohortSummary",
    "JobOutcome",
    "PairRankingResult",
    "RankedPair",
    "acceptance_fixture",
    "build_weekend_exercise",
    "compare_jobs",
    "normalize_reported_profile",
    "normalize_trial_skills",
    "rank_skill_pairs",
]

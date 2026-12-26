"""Reproducible Skill Lab snapshots, rollups, publication and change views.

A snapshot pins one collection run, the posting versions observed in that run,
the extraction output used at build time, vocabulary hash and scope rules.
Claims are copied into immutable ``snapshot_claims`` rows, so later alias
re-normalization or extraction-cache updates cannot rewrite history.

Publication is a single transaction: completeness is rechecked immediately
before moving the ``published_scopes`` pointer, and an incomplete rebuild
leaves the previous pointer intact.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from .duplicates import group_confirmed_duplicates
from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION, normalize_skill
from .models import (
    AnalysisSnapshot,
    BoardFetch,
    CollectionRun,
    DuplicateCandidate,
    JobPosting,
    PostingExtraction,
    PostingObservation,
    PostingVersion,
    PublishedScope,
    ReviewEvent,
    SkillRollup,
    SnapshotClaim,
    SnapshotMember,
)
from .provenance import (
    ALLOWED_SNAPSHOT_PROVENANCE,
    APPROVED_PUBLIC_FIXTURE_IDS,
    COLLECTED_PROVENANCE,
    SYNTHETIC_DEMO_PROVENANCE,
    SYNTHETIC_NOTICE,
    classify_posting_provenance,
)
from .report import iso_utc
from .skill_vocabulary import VocabularyError, load_skill_vocabulary

SCOPE_VERSION = "scope-v1"
DEDUP_VERSION = "dedup-v1"
DEFAULT_VOCABULARY_PATH = "evaluation/skill_vocabulary.yaml"
DEFAULT_SCOPE_ID = "us_de_ai"
MAX_SCOPE_RULE_DETAILS = 250


class SnapshotError(ValueError):
    """Raised when a snapshot cannot be built, validated or published."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ScopeDefinition:
    scope_id: str
    label: str
    country: str
    cohorts: tuple[str, ...]
    aliases: tuple[str, ...] = ()


SCOPE_DEFINITIONS: dict[str, ScopeDefinition] = {
    "us_de_ai": ScopeDefinition(
        scope_id="us_de_ai",
        label="United States — Data Engineering and Applied AI",
        country="US",
        cohorts=("DE", "AI"),
        aliases=("us", "usa"),
    ),
    "singapore_de_ai": ScopeDefinition(
        scope_id="singapore_de_ai",
        label="Singapore — Data Engineering and Applied AI",
        country="SG",
        cohorts=("DE", "AI"),
        aliases=("sg", "singapore"),
    ),
}


def resolve_scope(scope_id: str) -> ScopeDefinition:
    cleaned = (scope_id or "").strip()
    if cleaned in SCOPE_DEFINITIONS:
        return SCOPE_DEFINITIONS[cleaned]
    lowered = cleaned.casefold()
    for definition in SCOPE_DEFINITIONS.values():
        if lowered in {alias.casefold() for alias in definition.aliases}:
            return definition
    known = ", ".join(SCOPE_DEFINITIONS)
    raise SnapshotError(f"unknown scope {scope_id!r}; choose one of: {known}")


@dataclass(frozen=True)
class LocationResolution:
    country: str | None
    countries: tuple[str, ...]
    rule: str | None
    unresolved_reason: str | None


_SG_RE = re.compile(r"\bsingapore\b", re.IGNORECASE)
_US_COUNTRY_RE = re.compile(
    r"\b(?:united\s+states(?:\s+of\s+america)?|u\.?s\.?a\.?|u\.?s\.?)\b",
    re.IGNORECASE,
)
_US_STATES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT",
    "delaware": "DE", "florida": "FL", "georgia": "GA", "hawaii": "HI",
    "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME",
    "maryland": "MD", "massachusetts": "MA", "michigan": "MI",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH",
    "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
    "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "south dakota": "SD",
    "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
    "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
}
_US_STATE_ABBRS = set(_US_STATES.values()) - {"US"}
_US_CITIES = (
    "san francisco", "new york", "seattle", "austin", "boston", "chicago",
    "los angeles", "denver", "atlanta", "dallas", "houston", "miami",
    "washington", "philadelphia", "phoenix", "san jose", "san diego",
    "palo alto", "mountain view", "sunnyvale", "redmond", "bellevue",
    "cambridge", "pittsburgh", "portland", "salt lake city", "raleigh",
    "charlotte", "minneapolis", "detroit", "irvine", "cupertino",
    "menlo park", "oakland", "sacramento", "boulder", "ann arbor",
)


def resolve_location(location: str | None) -> LocationResolution:
    """Resolve explicit country evidence without inferring from company/Remote."""
    text = (location or "").strip()
    if not text:
        return LocationResolution(None, (), None, "blank_location")
    lowered = text.casefold()
    countries: list[str] = []
    rules: list[str] = []
    if _SG_RE.search(text):
        countries.append("SG")
        rules.append("explicit_country:singapore")

    us_rule: str | None = None
    if _US_COUNTRY_RE.search(text):
        us_rule = "explicit_country:us"
    elif any(
        re.search(rf"\b{re.escape(state)}\b", lowered)
        for state in _US_STATES
    ):
        us_rule = "explicit_us_state"
    elif any(
        re.search(rf"\b{re.escape(city)}\b", lowered)
        for city in _US_CITIES
    ):
        us_rule = "explicit_us_city"
    else:
        upper_tokens = set(re.findall(r"\b[A-Z]{2}\b", text))
        if upper_tokens & _US_STATE_ABBRS:
            us_rule = "explicit_us_state_abbreviation"
    if us_rule:
        countries.append("US")
        rules.append(us_rule)

    if countries:
        country = countries[0] if len(countries) == 1 else None
        return LocationResolution(
            country=country,
            countries=tuple(countries),
            rule=";".join(rules),
            unresolved_reason=None,
        )
    if re.search(r"\b(remote|worldwide|anywhere|global|work from home)\b", lowered):
        reason = "global_or_ambiguous_remote"
    else:
        reason = "unrecognized_location"
    return LocationResolution(None, (), None, reason)


_COHORT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("DE", "de:data_platform_engineer", re.compile(r"\bdata\s+platform\s+engineers?\b")),
    ("DE", "de:data_engineer", re.compile(r"\bdata\s+engineers?\b")),
    ("AI", "ai:applied_ai_engineer", re.compile(r"\bapplied\s+ai\s+engineers?\b")),
    ("AI", "ai:ai_engineer", re.compile(r"\bai\s+engineers?\b")),
    ("AI", "ai:llm_engineer", re.compile(r"\bllm\s+engineers?\b")),
)


@dataclass(frozen=True)
class RoleMembership:
    cohorts: tuple[str, ...]
    rules: dict[str, str]


def role_membership(title: str | None) -> RoleMembership:
    """Match DE/AI title rules; normalize case, hyphens and plurals."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (title or "").casefold()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    cohorts: list[str] = []
    rules: dict[str, str] = {}
    for cohort, rule, pattern in _COHORT_PATTERNS:
        if pattern.search(normalized):
            if cohort not in cohorts:
                cohorts.append(cohort)
            rules.setdefault(cohort, rule)
    return RoleMembership(tuple(cohorts), rules)


def scope_location_match(
    location: str | None, scope: ScopeDefinition
) -> tuple[bool, LocationResolution]:
    resolution = resolve_location(location)
    if scope.country == "US":
        return "US" in resolution.countries, resolution
    if scope.country == "SG":
        return "SG" in resolution.countries, resolution
    return False, resolution


def _scope_rules(scope: ScopeDefinition) -> dict[str, Any]:
    return {
        "scope_id": scope.scope_id,
        "scope_label": scope.label,
        "country": scope.country,
        "cohorts": list(scope.cohorts),
        "scope_version": SCOPE_VERSION,
        "dedup_version": DEDUP_VERSION,
        "location_rule": (
            "explicit US country/state/city evidence; Remote alone is unresolved"
            if scope.country == "US"
            else "explicit Singapore evidence in location"
        ),
        "cohort_rules": {
            "DE": ["Data Engineer", "Data Platform Engineer"],
            "AI": ["AI Engineer", "Applied AI Engineer", "LLM Engineer"],
        },
    }


def _vocabulary_hash_and_map(
    vocabulary_path: str | Path | None,
) -> tuple[str, dict[str, str] | None]:
    if vocabulary_path is None:
        return "none", None
    path = Path(vocabulary_path)
    if not path.exists():
        raise SnapshotError(f"skill vocabulary not found: {path}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    try:
        mapping = load_skill_vocabulary(path)
    except VocabularyError as exc:
        raise SnapshotError(str(exc)) from exc
    return digest, mapping


def _canonical_claim_skill(
    skill_key: str, skill_name: str, vocabulary: Mapping[str, str] | None
) -> tuple[str, str]:
    key = normalize_skill(skill_key)[0] or normalize_skill(skill_name)[0]
    if vocabulary is not None:
        key = vocabulary.get(key, key)
    name = normalize_skill(skill_name)[1] if skill_name else normalize_skill(key)[1]
    if not name:
        name = normalize_skill(key)[1] or key
    return key, name


def _baseline_claims(
    extraction: PostingExtraction,
    version: PostingVersion,
    vocabulary: Mapping[str, str] | None,
) -> list[dict[str, Any]]:
    required_keys: set[str] = set()
    claims: list[dict[str, Any]] = []
    required_skills = [
        skill for skill in extraction.skills if skill.requirement == "required"
    ]
    preferred_skills = [
        skill for skill in extraction.skills if skill.requirement == "preferred"
    ]
    for index, skill in enumerate(required_skills, start=1):
        key, name = _canonical_claim_skill(skill.skill_key, skill.skill_name, vocabulary)
        if not key:
            continue
        required_keys.add(key)
        span = skill.evidence_text
        position = version.description_text.find(span) if span else -1
        claims.append(
            {
                "group_id": f"required:{index}",
                "skill_key": key,
                "skill_name": name,
                "raw_skill": skill.raw_skill,
                "kind": "required",
                "source_span": span or None,
                "source_start": position if position >= 0 else None,
                "source_end": position + len(span) if position >= 0 else None,
            }
        )
    for index, skill in enumerate(preferred_skills, start=1):
        key, name = _canonical_claim_skill(skill.skill_key, skill.skill_name, vocabulary)
        if not key or key in required_keys:
            continue
        span = skill.evidence_text
        position = version.description_text.find(span) if span else -1
        claims.append(
            {
                "group_id": f"preferred:{index}",
                "skill_key": key,
                "skill_name": name,
                "raw_skill": skill.raw_skill,
                "kind": "preferred",
                "source_span": span or None,
                "source_start": position if position >= 0 else None,
                "source_end": position + len(span) if position >= 0 else None,
            }
        )
    return claims


def _qualification_claims(
    session: Session,
    description_hash: str,
    *,
    extractor_version: str,
    model: str,
    vocabulary: Mapping[str, str] | None,
) -> tuple[int | None, str, list[dict[str, Any]]] | None:
    """Load pinned qualification claims if the qualification tables exist."""
    try:
        from .models import QualificationExtraction
    except ImportError:  # pragma: no cover - qualification milestone not built
        return None
    extraction = session.scalars(
        select(QualificationExtraction)
        .options(selectinload(QualificationExtraction.claims))
        .where(
            QualificationExtraction.description_hash == description_hash,
            QualificationExtraction.extraction_version == extractor_version,
            QualificationExtraction.model == model,
        )
        .limit(1)
    ).first()
    if extraction is None:
        return None
    required_keys: set[str] = set()
    claims: list[dict[str, Any]] = []
    for claim in extraction.claims:
        key, name = _canonical_claim_skill(
            claim.skill_key, claim.skill_name, vocabulary
        )
        if not key:
            continue
        if claim.kind == "required":
            required_keys.add(key)
        claims.append(
            {
                "group_id": claim.group_id,
                "skill_key": key,
                "skill_name": name,
                "raw_skill": claim.raw_skill,
                "kind": claim.kind,
                "source_span": claim.evidence_text,
                "source_start": claim.source_start,
                "source_end": claim.source_end,
            }
        )
    # Required wins over preferred only; duty/example claims stay separate.
    filtered = [
        claim
        for claim in claims
        if not (
            claim["kind"] == "preferred"
            and claim["skill_key"] in required_keys
        )
    ]
    status = "valid"
    if extraction.abstain_reason:
        status = "abstained" if not filtered else "valid"
    if any(claim["kind"] == "unresolved" for claim in filtered):
        status = "unresolved"
    return extraction.id, status, filtered


def _member_claim_groups(claims: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for claim in claims:
        if claim["kind"] == "required":
            groups[claim["group_id"]].append(claim)
    return groups


def _member_scorable(status: str, claims: Sequence[Mapping[str, Any]]) -> bool:
    if status != "valid":
        return False
    if any(claim["kind"] == "unresolved" for claim in claims):
        return False
    groups = _member_claim_groups(claims)
    return bool(groups) and all(
        any(claim["skill_key"] for claim in group_claims)
        for group_claims in groups.values()
    )


def _claim_signature(claims: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    return tuple(
        sorted(
            (
                claim["kind"],
                claim["group_id"],
                claim["skill_key"],
            )
            for claim in claims
        )
    )


def _pin_version(
    versions_by_posting: Mapping[int, Sequence[PostingVersion]],
    posting_id: int,
    observed_at: datetime,
) -> PostingVersion:
    versions = list(versions_by_posting.get(posting_id, ()))
    if not versions:
        raise SnapshotError(f"posting {posting_id} has no pinned version")
    eligible = [
        version
        for version in versions
        if version.first_observed_at is not None
        and version.first_observed_at <= observed_at
    ]
    chosen = max(
        eligible or versions,
        key=lambda version: (
            version.first_observed_at or datetime.min.replace(tzinfo=timezone.utc),
            version.id,
        ),
    )
    return chosen


@dataclass(frozen=True)
class SnapshotBuildSummary:
    snapshot_id: int
    snapshot_key: str
    scope_id: str
    scope_label: str
    state: str
    published: bool
    created: bool
    run_id: int | None
    observed_at_utc: str | None
    extractor_version: str
    model: str
    vocabulary_hash: str
    provenance: str
    fixture_id: str | None
    members_total: int
    posted_observed: int
    missing_extractions: int
    scorable_by_cohort: dict[str, int]
    comparable_by_cohort: dict[str, int]
    combined_scorable: int
    failed_boards: tuple[str, ...]
    error_summary: str | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failed_boards"] = list(self.failed_boards)
        return data


def _snapshot_summary_from_row(
    session: Session,
    snapshot: AnalysisSnapshot,
    *,
    created: bool,
) -> SnapshotBuildSummary:
    coverage = snapshot.coverage or {}
    published = snapshot.state == "published"
    return SnapshotBuildSummary(
        snapshot_id=snapshot.id,
        snapshot_key=snapshot.snapshot_key,
        scope_id=snapshot.scope_id,
        scope_label=snapshot.scope_label,
        state=snapshot.state,
        published=published,
        created=created,
        run_id=snapshot.run_id,
        observed_at_utc=iso_utc(snapshot.observed_at_utc),
        extractor_version=snapshot.extractor_version,
        model=snapshot.model,
        vocabulary_hash=snapshot.vocabulary_hash,
        provenance=snapshot.provenance,
        fixture_id=snapshot.fixture_id,
        members_total=int(coverage.get("members_total", 0)),
        posted_observed=int(coverage.get("postings_observed", 0)),
        missing_extractions=int(coverage.get("missing_extractions", 0)),
        scorable_by_cohort=dict(coverage.get("scorable_by_cohort", {})),
        comparable_by_cohort=dict(coverage.get("comparable_by_cohort", {})),
        combined_scorable=int(coverage.get("combined_scorable", 0)),
        failed_boards=tuple(coverage.get("failed_boards", ())),
        error_summary=snapshot.error_summary,
    )


def _failed_boards_for_run(session: Session, run: CollectionRun) -> list[str]:
    fetches = session.scalars(
        select(BoardFetch).where(BoardFetch.run_id == run.id)
    ).all()
    failed = sorted(
        fetch.board_token for fetch in fetches if fetch.status != "succeeded"
    )
    if (
        run.boards_configured
        and run.boards_succeeded < run.boards_configured
        and not failed
    ):
        failed.append("unreported_board")
    return failed


def _build_claims_for_member(
    session: Session,
    version: PostingVersion,
    *,
    extractor_version: str,
    model: str,
    vocabulary: Mapping[str, str] | None,
    baseline_by_hash: Mapping[str, PostingExtraction],
) -> tuple[int | None, str, list[dict[str, Any]]]:
    if extractor_version.startswith("qualification"):
        qualification = _qualification_claims(
            session,
            version.description_hash,
            extractor_version=extractor_version,
            model=model,
            vocabulary=vocabulary,
        )
        if qualification is not None:
            return qualification
        return None, "missing", []
    extraction = baseline_by_hash.get(version.description_hash)
    if extraction is None:
        return None, "missing", []
    return (
        extraction.id,
        "valid",
        _baseline_claims(extraction, version, vocabulary),
    )


def _compute_rollups(
    scope: ScopeDefinition,
    member_plans: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rollups: list[dict[str, Any]] = []
    for cohort in scope.cohorts:
        cohort_plans = [
            plan for plan in member_plans if cohort in plan["cohorts"]
        ]
        comparable_n = len(cohort_plans)
        extracted_plans = [
            plan for plan in cohort_plans if plan["extraction_status"] == "valid"
        ]
        extracted_n = len(extracted_plans)
        scorable_plans = [
            plan
            for plan in cohort_plans
            if _member_scorable(plan["extraction_status"], plan["claims"])
        ]
        scorable_n = len(scorable_plans)
        skill_names: dict[str, str] = {}
        required_counts: dict[str, int] = defaultdict(int)
        preferred_counts: dict[str, int] = defaultdict(int)
        alternative_counts: dict[str, int] = defaultdict(int)
        for plan in scorable_plans:
            claims = plan["claims"]
            for claim in claims:
                if claim["kind"] in ("required", "preferred"):
                    skill_names.setdefault(claim["skill_key"], claim["skill_name"])
            required_keys = {
                claim["skill_key"]
                for claim in claims
                if claim["kind"] == "required"
            }
            preferred_keys = {
                claim["skill_key"]
                for claim in claims
                if claim["kind"] == "preferred"
                and claim["skill_key"] not in required_keys
            }
            group_sizes: dict[str, set[str]] = defaultdict(set)
            for claim in claims:
                if claim["kind"] == "required":
                    group_sizes[claim["group_id"]].add(claim["skill_key"])
            for key in required_keys:
                required_counts[key] += 1
            for key in preferred_keys:
                preferred_counts[key] += 1
            alternative_keys = {
                key
                for keys in group_sizes.values()
                if len(keys) > 1
                for key in keys
            }
            for key in alternative_keys:
                alternative_counts[key] += 1
        all_keys = sorted(
            set(required_counts) | set(preferred_counts),
            key=lambda key: (-required_counts[key], -preferred_counts[key], key),
        )
        for key in all_keys:
            rollups.append(
                {
                    "cohort": cohort,
                    "skill_key": key,
                    "skill_name": skill_names.get(key) or normalize_skill(key)[1] or key,
                    "comparable_n": comparable_n,
                    "extracted_n": extracted_n,
                    "scorable_n": scorable_n,
                    "required_n": required_counts.get(key, 0),
                    "preferred_n": preferred_counts.get(key, 0),
                    "alternative_n": alternative_counts.get(key, 0),
                }
            )
    return rollups


def _recheck_complete(session: Session, snapshot: AnalysisSnapshot) -> tuple[bool, str | None]:
    run = (
        session.get(CollectionRun, snapshot.run_id)
        if snapshot.run_id is not None
        else None
    )
    if run is None:
        return False, "pinned collection run not found"
    if run.status != "succeeded":
        return False, f"collection run status is {run.status!r}, not 'succeeded'"
    if run.boards_configured and run.boards_succeeded != run.boards_configured:
        return False, "not all configured boards succeeded in the pinned run"
    failed = _failed_boards_for_run(session, run)
    if failed:
        return False, "failed boards in pinned run: " + ", ".join(failed)
    coverage = snapshot.coverage or {}
    if coverage.get("failed_boards"):
        return False, "snapshot coverage records failed boards"
    if int(coverage.get("missing_extractions", 0)) > 0:
        return False, "snapshot still has missing extractions"
    if int(coverage.get("unresolved_members", 0)) > 0:
        return False, "snapshot still has unresolved requirement groups"
    if int(coverage.get("abstained_members", 0)) > 0:
        return False, "snapshot still has abstained extractions"
    bad_members = int(
        session.scalar(
            select(func.count(SnapshotMember.id)).where(
                SnapshotMember.snapshot_id == snapshot.id,
                SnapshotMember.extraction_status != "valid",
            )
        )
        or 0
    )
    if bad_members:
        return False, f"snapshot has {bad_members} member(s) without a valid extraction"
    return True, None


def _publish_snapshot_in_session(
    session: Session,
    snapshot: AnalysisSnapshot,
    now: datetime,
) -> PublishedScope:
    complete, reason = _recheck_complete(session, snapshot)
    if not complete:
        raise SnapshotError(reason or "snapshot is not complete")
    if snapshot.state != "published":
        snapshot.state = "published"
    snapshot.completed_at = snapshot.completed_at or now
    pointer = session.get(PublishedScope, snapshot.scope_id)
    if (
        pointer is not None
        and snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE
    ):
        current = session.get(AnalysisSnapshot, pointer.snapshot_id)
        if current is not None and current.provenance != SYNTHETIC_DEMO_PROVENANCE:
            raise SnapshotError(
                "synthetic demo snapshot cannot overwrite a collected "
                "publication pointer"
            )
    if pointer is None:
        pointer = PublishedScope(
            scope_id=snapshot.scope_id,
            snapshot_id=snapshot.id,
            published_at=now,
        )
        session.add(pointer)
    else:
        pointer.snapshot_id = snapshot.id
        pointer.published_at = now
    session.flush()
    return pointer


def _resolve_run(
    session: Session, run_id: int | None
) -> CollectionRun:
    if run_id is not None:
        run = session.get(CollectionRun, run_id)
        if run is None:
            raise SnapshotError(f"collection run {run_id} not found")
        return run
    run = session.scalars(
        select(CollectionRun)
        .order_by(CollectionRun.started_at.desc(), CollectionRun.id.desc())
        .limit(1)
    ).first()
    if run is None:
        raise SnapshotError("no collection run found; run collect first")
    return run


def build_snapshot(
    session_factory: sessionmaker[Session],
    *,
    scope_id: str = DEFAULT_SCOPE_ID,
    run_id: int | None = None,
    extractor_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    vocabulary_path: str | Path | None = None,
    publish: bool = True,
    clock=utcnow,
    provenance: str | None = None,
    fixture_id: str | None = None,
) -> SnapshotBuildSummary:
    """Build (or idempotently return) a pinned snapshot for one run/scope."""
    now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    with session_factory.begin() as session:
        return build_snapshot_in_session(
            session,
            scope_id=scope_id,
            run_id=run_id,
            extractor_version=extractor_version,
            model=model,
            vocabulary_path=vocabulary_path,
            provenance=provenance,
            fixture_id=fixture_id,
            publish=publish,
            now=now,
        )


def build_snapshot_in_session(
    session: Session,
    *,
    scope_id: str = DEFAULT_SCOPE_ID,
    run_id: int | None = None,
    extractor_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    vocabulary_path: str | Path | None = None,
    provenance: str | None = None,
    fixture_id: str | None = None,
    publish: bool = True,
    now: datetime | None = None,
) -> SnapshotBuildSummary:
    """Build or idempotently return a snapshot inside the caller's transaction."""
    scope = resolve_scope(scope_id)
    if vocabulary_path is None:
        default_path = Path(DEFAULT_VOCABULARY_PATH)
        vocabulary_path = default_path if default_path.exists() else None
    vocabulary_hash, vocabulary = _vocabulary_hash_and_map(vocabulary_path)
    if now is None:
        now = utcnow()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    run = _resolve_run(session, run_id)
    key_payload = {
        "scope_id": scope.scope_id,
        "scope_version": SCOPE_VERSION,
        "dedup_version": DEDUP_VERSION,
        "run_id": run.id,
        "extractor_version": extractor_version,
        "model": model,
        "vocabulary_hash": vocabulary_hash,
        "scope_rules": _scope_rules(scope),
        "provenance_requested": provenance,
        "fixture_id_requested": fixture_id,
    }
    snapshot_key = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    existing = session.scalars(
        select(AnalysisSnapshot).where(
            AnalysisSnapshot.snapshot_key == snapshot_key
        )
    ).first()
    if existing is not None and existing.state == "published":
        return _snapshot_summary_from_row(session, existing, created=False)
    if existing is not None:
        session.execute(
            delete(SnapshotClaim).where(
                SnapshotClaim.snapshot_id == existing.id
            )
        )
        session.execute(
            delete(SkillRollup).where(
                SkillRollup.snapshot_id == existing.id
            )
        )
        session.execute(
            delete(SnapshotMember).where(
                SnapshotMember.snapshot_id == existing.id
            )
        )
        session.delete(existing)
        session.flush()

    failed_boards = _failed_boards_for_run(session, run)
    observation_rows = session.execute(
        select(
            PostingObservation.posting_id,
            PostingObservation.observed_at,
        ).where(PostingObservation.run_id == run.id)
    ).all()
    observed_at_by_posting: dict[int, datetime] = {}
    for posting_id, observed_at in observation_rows:
        current = observed_at_by_posting.get(posting_id)
        if current is None or observed_at > current:
            observed_at_by_posting[posting_id] = observed_at
    if not observed_at_by_posting:
        observed_at_utc = run.finished_at or run.started_at
    else:
        observed_at_utc = max(observed_at_by_posting.values())

    versions_rows = session.scalars(
        select(PostingVersion)
        .where(PostingVersion.posting_id.in_(list(observed_at_by_posting)))
        .order_by(PostingVersion.posting_id, PostingVersion.id)
    ).all()
    versions_by_posting: dict[int, list[PostingVersion]] = defaultdict(list)
    for version in versions_rows:
        versions_by_posting[version.posting_id].append(version)

    candidates: dict[int, dict[str, Any]] = {}
    for posting_id, observed_at in observed_at_by_posting.items():
        version = _pin_version(versions_by_posting, posting_id, observed_at)
        match, location_resolution = scope_location_match(
            version.location, scope
        )
        if not match:
            continue
        membership = role_membership(version.title)
        cohorts = [
            cohort
            for cohort in scope.cohorts
            if cohort in membership.cohorts
        ]
        if not cohorts:
            continue
        candidates[posting_id] = {
            "posting_id": posting_id,
            "version": version,
            "cohorts": cohorts,
            "role_rules": {
                cohort: membership.rules.get(cohort, "")
                for cohort in cohorts
            },
            "location_rule": location_resolution.rule,
        }

    candidate_ids = set(candidates)
    duplicate_candidates = list(
        session.scalars(select(DuplicateCandidate)).unique().all()
    )
    collapsed_groups = 0
    conflicted_groups = 0
    representative_ids = set(candidate_ids)
    for group in group_confirmed_duplicates(duplicate_candidates):
        eligible_members = [
            posting_id
            for posting_id in group.posting_ids
            if posting_id in candidates
        ]
        if len(eligible_members) < 2:
            continue
        if group.has_conflicts:
            conflicted_groups += 1
            continue
        collapsed_groups += 1
        if group.canonical_posting_id in eligible_members:
            representative = group.canonical_posting_id
        else:
            representative = min(
                eligible_members,
                key=lambda posting_id: (
                    candidates[posting_id]["version"].first_observed_at
                    or observed_at_utc,
                    posting_id,
                ),
            )
        for posting_id in eligible_members:
            if posting_id != representative:
                representative_ids.discard(posting_id)

    selected_candidates = [
        candidates[posting_id]
        for posting_id in sorted(representative_ids)
    ]

    postings_by_id = {
        posting.id: posting
        for posting in session.scalars(
            select(JobPosting).where(
                JobPosting.id.in_(
                    [item["posting_id"] for item in selected_candidates]
                )
            )
        ).all()
    }
    posting_classes = [
        classify_posting_provenance(posting.board_token, posting.url)
        for posting in postings_by_id.values()
    ]
    if "ambiguous" in posting_classes:
        raise SnapshotError(
            "ambiguous synthetic provenance marker: demo board token and "
            "example.test URL must appear together"
        )
    has_synthetic = "synthetic" in posting_classes
    has_collected = "collected" in posting_classes
    if has_synthetic and has_collected:
        raise SnapshotError(
            "mixed synthetic demo and collected postings in snapshot input"
        )
    detected_provenance = (
        SYNTHETIC_DEMO_PROVENANCE if has_synthetic else COLLECTED_PROVENANCE
    )
    if provenance is None:
        resolved_provenance = detected_provenance
    else:
        if provenance not in ALLOWED_SNAPSHOT_PROVENANCE:
            raise SnapshotError(
                f"unknown snapshot provenance {provenance!r}; choose "
                f"{', '.join(sorted(ALLOWED_SNAPSHOT_PROVENANCE))}"
            )
        if selected_candidates and provenance != detected_provenance:
            raise SnapshotError(
                f"snapshot provenance {provenance!r} does not match "
                f"detected input provenance {detected_provenance!r}"
            )
        resolved_provenance = provenance
    if resolved_provenance == SYNTHETIC_DEMO_PROVENANCE:
        if not fixture_id or not fixture_id.strip():
            raise SnapshotError(
                "synthetic demo snapshots require a non-empty fixture_id"
            )
        fixture_id = fixture_id.strip()
    elif fixture_id is not None:
        raise SnapshotError("collected snapshots must not declare a fixture_id")

    baseline_by_hash: dict[str, PostingExtraction] = {}
    if not extractor_version.startswith("qualification"):
        hashes = [item["version"].description_hash for item in selected_candidates]
        if hashes:
            extractions = session.scalars(
                select(PostingExtraction)
                .options(selectinload(PostingExtraction.skills))
                .where(
                    PostingExtraction.description_hash.in_(hashes),
                    PostingExtraction.extraction_version == extractor_version,
                    PostingExtraction.model == model,
                )
            ).all()
            baseline_by_hash = {
                extraction.description_hash: extraction
                for extraction in extractions
            }

    member_plans: list[dict[str, Any]] = []
    for item in selected_candidates:
        version = item["version"]
        extraction_id, extraction_status, claims = _build_claims_for_member(
            session,
            version,
            extractor_version=extractor_version,
            model=model,
            vocabulary=vocabulary,
            baseline_by_hash=baseline_by_hash,
        )
        member_plans.append(
            {
                **item,
                "extraction_id": extraction_id,
                "extraction_status": extraction_status,
                "claims": claims,
            }
        )

    missing_extractions = sum(
        1
        for plan in member_plans
        if plan["extraction_status"] == "missing"
    )
    abstained_members = sum(
        1
        for plan in member_plans
        if plan["extraction_status"] == "abstained"
    )
    unresolved_members = sum(
        1
        for plan in member_plans
        if plan["extraction_status"] == "unresolved"
        or any(claim["kind"] == "unresolved" for claim in plan["claims"])
    )
    comparable_by_cohort = {
        cohort: sum(
            1 for plan in member_plans if cohort in plan["cohorts"]
        )
        for cohort in scope.cohorts
    }
    extracted_by_cohort = {
        cohort: sum(
            1
            for plan in member_plans
            if cohort in plan["cohorts"]
            and plan["extraction_status"] == "valid"
        )
        for cohort in scope.cohorts
    }
    scorable_by_cohort = {
        cohort: sum(
            1
            for plan in member_plans
            if cohort in plan["cohorts"]
            and _member_scorable(plan["extraction_status"], plan["claims"])
        )
        for cohort in scope.cohorts
    }
    combined_scorable = sum(
        1
        for plan in member_plans
        if _member_scorable(plan["extraction_status"], plan["claims"])
    )
    preferred_only_members = sum(
        1
        for plan in member_plans
        if plan["extraction_status"] == "valid"
        and not _member_scorable(plan["extraction_status"], plan["claims"])
        and any(claim["kind"] == "preferred" for claim in plan["claims"])
        and not any(claim["kind"] == "required" for claim in plan["claims"])
    )
    empty_requirement_members = sum(
        1
        for plan in member_plans
        if plan["extraction_status"] == "valid"
        and not _member_scorable(plan["extraction_status"], plan["claims"])
        and not any(
            claim["kind"] in ("required", "preferred", "unresolved")
            for claim in plan["claims"]
        )
    )
    coverage = {
        "scope_id": scope.scope_id,
        "scope_label": scope.label,
        "country": scope.country,
        "cohorts": list(scope.cohorts),
        "run_id": run.id,
        "run_status": run.status,
        "failed_boards": failed_boards,
        "postings_observed": len(observed_at_by_posting),
        "eligible_raw": len(candidates),
        "postings_total": len(observed_at_by_posting),
        "members_total": len(member_plans),
        "collapsed_groups": collapsed_groups,
        "conflicted_groups": conflicted_groups,
        "missing_extractions": missing_extractions,
        "abstained_members": abstained_members,
        "unresolved_members": unresolved_members,
        "preferred_only_members": preferred_only_members,
        "empty_requirement_members": empty_requirement_members,
        "comparable_by_cohort": comparable_by_cohort,
        "extracted_by_cohort": extracted_by_cohort,
        "scorable_by_cohort": scorable_by_cohort,
        "combined_scorable": combined_scorable,
        "provenance": resolved_provenance,
        "fixture_id": fixture_id,
        "extraction_coverage_note": (
            f"{sum(extracted_by_cohort.values())} cohort extractions resolved "
            f"across {len(member_plans)} members; missing extractions are "
            "kept separate from zero gain."
        ),
    }
    complete = (
        run.status == "succeeded"
        and not failed_boards
        and run.boards_succeeded == run.boards_configured
        and missing_extractions == 0
        and abstained_members == 0
        and unresolved_members == 0
    )
    error_summary = None
    if not complete:
        reasons: list[str] = []
        if run.status != "succeeded":
            reasons.append(f"collection run status {run.status!r}")
        if failed_boards:
            reasons.append("failed boards: " + ", ".join(failed_boards))
        if missing_extractions:
            reasons.append(f"{missing_extractions} missing extraction(s)")
        if abstained_members:
            reasons.append(f"{abstained_members} abstained extraction(s)")
        if unresolved_members:
            reasons.append(f"{unresolved_members} unresolved extraction(s)")
        error_summary = "; ".join(reasons) or "snapshot incomplete"

    snapshot = AnalysisSnapshot(
        snapshot_key=snapshot_key,
        run_id=run.id,
        scope_id=scope.scope_id,
        scope_label=scope.label,
        scope_version=SCOPE_VERSION,
        observed_at_utc=observed_at_utc,
        extractor_version=extractor_version,
        model=model,
        vocabulary_hash=vocabulary_hash,
        dedup_version=DEDUP_VERSION,
        provenance=resolved_provenance,
        fixture_id=fixture_id,
        state="building",
        coverage=coverage,
        scope_rules=_scope_rules(scope),
        error_summary=error_summary,
        created_at=now,
    )
    session.add(snapshot)
    session.flush()

    for plan in member_plans:
        version = plan["version"]
        posting = postings_by_id.get(plan["posting_id"])
        member = SnapshotMember(
            snapshot_id=snapshot.id,
            posting_id=plan["posting_id"],
            posting_version_id=version.id,
            description_hash=version.description_hash,
            source=posting.source if posting is not None else "",
            source_posting_id=(
                posting.source_posting_id if posting is not None else ""
            ),
            company=posting.company if posting is not None else "",
            title=version.title,
            location=version.location,
            url=version.url,
            description_text=version.description_text,
            source_first_published_at=version.source_first_published_at,
            source_updated_at=version.source_updated_at,
            first_observed_at=version.first_observed_at,
            last_observed_at=version.last_observed_at,
            role_flags=plan["cohorts"],
            role_rules=plan["role_rules"],
            location_rule=plan["location_rule"],
            eligibility_reason=(
                f"location:{plan['location_rule']}; "
                f"cohorts:{','.join(plan['cohorts'])}"
            ),
            extraction_id=plan["extraction_id"],
            extraction_status=plan["extraction_status"],
        )
        session.add(member)
        plan["member"] = member
    session.flush()

    for plan in member_plans:
        version = plan["version"]
        member = plan["member"]
        for claim in plan["claims"]:
            session.add(
                SnapshotClaim(
                    snapshot_id=snapshot.id,
                    member_id=member.id,
                    posting_id=plan["posting_id"],
                    group_id=claim["group_id"],
                    skill_key=claim["skill_key"],
                    skill_name=claim["skill_name"],
                    raw_skill=claim.get("raw_skill"),
                    kind=claim["kind"],
                    source_span=claim.get("source_span"),
                    source_start=claim.get("source_start"),
                    source_end=claim.get("source_end"),
                    source_version=str(version.id),
                    description_hash=version.description_hash,
                    review_state="unreviewed",
                    created_at=now,
                )
            )
    for rollup in _compute_rollups(scope, member_plans):
        session.add(SkillRollup(snapshot_id=snapshot.id, **rollup))

    snapshot.state = "complete" if complete else "incomplete"
    snapshot.completed_at = now
    snapshot.error_summary = error_summary
    session.flush()
    if publish and complete:
        _publish_snapshot_in_session(session, snapshot, now)
    return _snapshot_summary_from_row(session, snapshot, created=True)

def publish_snapshot(
    session_factory: sessionmaker[Session],
    snapshot_id: int,
    *,
    clock=utcnow,
) -> dict[str, Any]:
    """Recheck completeness and move the scope pointer in one transaction."""
    now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    with session_factory.begin() as session:
        snapshot = session.get(AnalysisSnapshot, snapshot_id)
        if snapshot is None:
            raise SnapshotError(f"snapshot {snapshot_id} not found")
        pointer = _publish_snapshot_in_session(session, snapshot, now)
        return {
            "scope_id": pointer.scope_id,
            "snapshot_id": pointer.snapshot_id,
            "published_at": iso_utc(pointer.published_at),
            "state": snapshot.state,
        }


def show_snapshot(session: Session, snapshot_id: int) -> dict[str, Any]:
    snapshot = session.get(AnalysisSnapshot, snapshot_id)
    if snapshot is None:
        raise SnapshotError(f"snapshot {snapshot_id} not found")
    members = session.scalars(
        select(SnapshotMember)
        .where(SnapshotMember.snapshot_id == snapshot.id)
        .order_by(SnapshotMember.id)
    ).all()
    claims_count = int(
        session.scalar(
            select(func.count(SnapshotClaim.id)).where(
                SnapshotClaim.snapshot_id == snapshot.id
            )
        )
        or 0
    )
    rollups = session.scalars(
        select(SkillRollup)
        .where(SkillRollup.snapshot_id == snapshot.id)
        .order_by(SkillRollup.cohort, SkillRollup.skill_key)
    ).all()
    pointer = session.get(PublishedScope, snapshot.scope_id)
    return {
        "snapshot_id": snapshot.id,
        "snapshot_key": snapshot.snapshot_key,
        "run_id": snapshot.run_id,
        "scope_id": snapshot.scope_id,
        "scope_label": snapshot.scope_label,
        "scope_version": snapshot.scope_version,
        "observed_at_utc": iso_utc(snapshot.observed_at_utc),
        "extractor_version": snapshot.extractor_version,
        "model": snapshot.model,
        "vocabulary_hash": snapshot.vocabulary_hash,
        "dedup_version": snapshot.dedup_version,
        "provenance": snapshot.provenance,
        "fixture_id": snapshot.fixture_id,
        "synthetic": snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE,
        "state": snapshot.state,
        "is_published": pointer is not None and pointer.snapshot_id == snapshot.id,
        "published_at": iso_utc(pointer.published_at) if pointer else None,
        "coverage": snapshot.coverage,
        "scope_rules": snapshot.scope_rules,
        "error_summary": snapshot.error_summary,
        "members_total": len(members),
        "claims_total": claims_count,
        "members": [
            {
                "posting_id": member.posting_id,
                "posting_version_id": member.posting_version_id,
                "description_hash": member.description_hash,
                "company": member.company,
                "title": member.title,
                "location": member.location,
                "url": member.url,
                "role_flags": member.role_flags,
                "location_rule": member.location_rule,
                "extraction_status": member.extraction_status,
                "extraction_id": member.extraction_id,
            }
            for member in members
        ],
        "rollups": [
            {
                "cohort": rollup.cohort,
                "skill_key": rollup.skill_key,
                "skill_name": rollup.skill_name,
                "comparable_n": rollup.comparable_n,
                "extracted_n": rollup.extracted_n,
                "scorable_n": rollup.scorable_n,
                "required_n": rollup.required_n,
                "preferred_n": rollup.preferred_n,
                "alternative_n": rollup.alternative_n,
            }
            for rollup in rollups
        ],
    }


def latest_published_snapshot_id(
    session: Session, *, public_only: bool = False
) -> int | None:
    stmt = (
        select(PublishedScope)
        .join(AnalysisSnapshot, AnalysisSnapshot.id == PublishedScope.snapshot_id)
        .where(AnalysisSnapshot.state == "published")
    )
    if public_only:
        stmt = stmt.where(
            AnalysisSnapshot.provenance == SYNTHETIC_DEMO_PROVENANCE,
            AnalysisSnapshot.fixture_id.in_(sorted(APPROVED_PUBLIC_FIXTURE_IDS)),
        )
    pointers = list(
        session.scalars(
            stmt.order_by(
                PublishedScope.published_at.desc(),
                PublishedScope.snapshot_id.desc(),
            )
        ).all()
    )
    if not pointers:
        return None
    preferred = next(
        (pointer for pointer in pointers if pointer.scope_id == DEFAULT_SCOPE_ID),
        None,
    )
    return (preferred or pointers[0]).snapshot_id


def load_visible_snapshot(
    session: Session,
    snapshot_id: str | int,
    *,
    public_only: bool = False,
) -> AnalysisSnapshot | None:
    """Return a publicly visible snapshot: published, and synthetic if public."""
    numeric_id = _parse_snapshot_id(snapshot_id)
    if numeric_id is None:
        return None
    snapshot = session.get(AnalysisSnapshot, numeric_id)
    if snapshot is None or snapshot.state != "published":
        return None
    if public_only and not (
        snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE
        and snapshot.fixture_id in APPROVED_PUBLIC_FIXTURE_IDS
    ):
        return None
    return snapshot


def _parse_snapshot_id(snapshot_id: str | int) -> int | None:
    try:
        return int(str(snapshot_id))
    except (TypeError, ValueError):
        return None


def load_comparison_dataset(
    session: Session, snapshot_id: str | int
) -> dict[str, Any] | None:
    numeric_id = _parse_snapshot_id(snapshot_id)
    if numeric_id is None:
        return None
    snapshot = session.get(AnalysisSnapshot, numeric_id)
    if snapshot is None:
        return None
    members = session.scalars(
        select(SnapshotMember)
        .where(SnapshotMember.snapshot_id == snapshot.id)
        .order_by(SnapshotMember.posting_id)
    ).all()
    claims = session.scalars(
        select(SnapshotClaim)
        .where(SnapshotClaim.snapshot_id == snapshot.id)
        .order_by(SnapshotClaim.id)
    ).all()
    claims_by_posting: dict[int, list[SnapshotClaim]] = defaultdict(list)
    for claim in claims:
        claims_by_posting[claim.posting_id].append(claim)
    jobs = []
    for member in members:
        member_claims = claims_by_posting.get(member.posting_id, [])
        required_groups: dict[str, list[str]] = defaultdict(list)
        unresolved_groups: dict[str, list[str]] = defaultdict(list)
        preferred: list[str] = []
        duties: list[str] = []
        examples: list[str] = []
        for claim in member_claims:
            if claim.kind == "required":
                if claim.skill_key not in required_groups[claim.group_id]:
                    required_groups[claim.group_id].append(claim.skill_key)
            elif claim.kind == "unresolved":
                if claim.skill_key not in unresolved_groups[claim.group_id]:
                    unresolved_groups[claim.group_id].append(claim.skill_key)
            elif claim.kind == "preferred":
                if claim.skill_key not in preferred:
                    preferred.append(claim.skill_key)
            elif claim.kind == "duty":
                if claim.skill_key not in duties:
                    duties.append(claim.skill_key)
            elif claim.kind == "example":
                if claim.skill_key not in examples:
                    examples.append(claim.skill_key)
        jobs.append(
            {
                "posting_id": str(member.posting_id),
                "cohorts": tuple(member.role_flags or ()),
                "required_groups": tuple(
                    tuple(required_groups[key])
                    for key in sorted(
                        required_groups,
                        key=lambda group_id: (
                            int(group_id.split(":")[-1])
                            if group_id.split(":")[-1].isdigit()
                            else group_id
                        ),
                    )
                ),
                "preferred_skills": tuple(preferred),
                "duties": tuple(duties),
                "examples": tuple(examples),
                "unresolved_groups": tuple(
                    tuple(unresolved_groups[key]) for key in sorted(unresolved_groups)
                ),
                "missing_extraction": member.extraction_status
                in ("missing", "abstained"),
                "company": member.company,
                "title": member.title,
                "location": member.location,
                "url": member.url,
                "first_observed_at": iso_utc(member.first_observed_at),
                "source": member.source,
                "source_posting_id": member.source_posting_id,
            }
        )
    rollups = session.scalars(
        select(SkillRollup)
        .where(SkillRollup.snapshot_id == snapshot.id)
        .order_by(SkillRollup.cohort, SkillRollup.required_n.desc(), SkillRollup.skill_key)
    ).all()
    candidate_skills = sorted(
        {rollup.skill_name for rollup in rollups}
        or {
            name
            for job in jobs
            for group in job["required_groups"]
            for name in group
        }
    )
    coverage = dict(snapshot.coverage or {})
    coverage.setdefault("postings_total", coverage.get("postings_observed", len(members)))
    coverage.setdefault("members_total", len(members))
    coverage.setdefault(
        "scorable_by_cohort",
        {cohort: 0 for cohort in (snapshot.scope_rules or {}).get("cohorts", [])},
    )
    coverage.setdefault("combined_scorable", 0)
    coverage.setdefault("missing_extraction", coverage.get("missing_extractions", 0))
    coverage.setdefault(
        "extraction_coverage_note",
        "Counts use pinned snapshot claims; missing data stays separate from zero gain.",
    )
    cohorts = list((snapshot.scope_rules or {}).get("cohorts", ["DE", "AI"]))
    synthetic = snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE
    if synthetic:
        provenance_text = (
            f"Synthetic demo snapshot #{snapshot.id} "
            f"(fixture {snapshot.fixture_id}): {SYNTHETIC_NOTICE}"
        )
        label = (
            f"Synthetic demo snapshot #{snapshot.id} — {snapshot.scope_label}"
        )
        data_mode = "synthetic_snapshot"
    else:
        provenance_text = (
            f"Pinned local snapshot #{snapshot.id} from collection run "
            f"{snapshot.run_id}; claims copied at build time."
        )
        label = f"Published snapshot #{snapshot.id} — {snapshot.scope_label}"
        data_mode = "published_snapshot"
    coverage.setdefault("provenance", snapshot.provenance)
    coverage.setdefault("fixture_id", snapshot.fixture_id)
    return {
        "snapshot_id": str(snapshot.id),
        "data_mode": data_mode,
        "label": label,
        "synthetic": synthetic,
        "provenance": provenance_text,
        "provenance_code": snapshot.provenance,
        "fixture_id": snapshot.fixture_id,
        "scope_id": snapshot.scope_id,
        "scope_label": snapshot.scope_label,
        "scope_version": snapshot.scope_version,
        "extractor_version": snapshot.extractor_version,
        "model": snapshot.model,
        "vocabulary_hash": snapshot.vocabulary_hash,
        "dedup_version": snapshot.dedup_version,
        "observed_at_utc": iso_utc(snapshot.observed_at_utc),
        "source_publication_note": (
            "Source publication dates are separate from observation dates; "
            "check each member for its pinned version."
        ),
        "freshness": f"Observed {iso_utc(snapshot.observed_at_utc)}",
        "state": snapshot.state,
        "cohorts": cohorts,
        "coverage": coverage,
        "jobs": jobs,
        "candidate_skills": candidate_skills,
        "scope_rules": snapshot.scope_rules,
        "published": snapshot.state == "published",
    }


def load_snapshot_posting_detail(
    session: Session, snapshot_id: str | int, posting_id: str | int
) -> dict[str, Any] | None:
    numeric_snapshot = _parse_snapshot_id(snapshot_id)
    numeric_posting = _parse_snapshot_id(posting_id)
    if numeric_snapshot is None or numeric_posting is None:
        return None
    snapshot = session.get(AnalysisSnapshot, numeric_snapshot)
    member = session.scalars(
        select(SnapshotMember).where(
            SnapshotMember.snapshot_id == numeric_snapshot,
            SnapshotMember.posting_id == numeric_posting,
        )
    ).first()
    if snapshot is None or member is None:
        return None
    claims = session.scalars(
        select(SnapshotClaim)
        .where(
            SnapshotClaim.snapshot_id == snapshot.id,
            SnapshotClaim.posting_id == member.posting_id,
        )
        .order_by(SnapshotClaim.id)
    ).all()
    required_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unresolved_groups: dict[str, list[str]] = defaultdict(list)
    preferred: list[str] = []
    duties: list[str] = []
    examples: list[str] = []
    evidence: list[dict[str, Any]] = []
    for claim in claims:
        claim_doc = {
            "claim_id": claim.id,
            "group_id": claim.group_id,
            "skill_key": claim.skill_key,
            "skill_name": claim.skill_name,
            "kind": claim.kind,
            "source_span": claim.source_span,
            "source_start": claim.source_start,
            "source_end": claim.source_end,
            "source_version": claim.source_version,
            "description_hash": claim.description_hash,
            "review_state": claim.review_state,
        }
        evidence.append(claim_doc)
        if claim.kind == "required":
            required_groups[claim.group_id].append(
                {
                    "skill_key": claim.skill_key,
                    "skill_name": claim.skill_name,
                    "review_state": claim.review_state,
                }
            )
        elif claim.kind == "unresolved":
            if claim.skill_key not in unresolved_groups[claim.group_id]:
                unresolved_groups[claim.group_id].append(claim.skill_key)
        elif claim.kind == "preferred" and claim.skill_key not in preferred:
            preferred.append(claim.skill_key)
        elif claim.kind == "duty" and claim.skill_key not in duties:
            duties.append(claim.skill_key)
        elif claim.kind == "example" and claim.skill_key not in examples:
            examples.append(claim.skill_key)
    synthetic = snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE
    return {
        "snapshot_id": str(snapshot.id),
        "data_mode": (
            "synthetic_snapshot" if synthetic else "published_snapshot"
        ),
        "synthetic": synthetic,
        "provenance": (
            f"Synthetic demo snapshot #{snapshot.id} "
            f"(fixture {snapshot.fixture_id}): {SYNTHETIC_NOTICE}; fields and "
            f"evidence come from posting version {member.posting_version_id}."
            if synthetic
            else (
                f"Pinned snapshot #{snapshot.id}; fields and evidence come from "
                f"posting version {member.posting_version_id}."
            )
        ),
        "provenance_code": snapshot.provenance,
        "fixture_id": snapshot.fixture_id,
        "posting_id": member.posting_id,
        "posting_version_id": member.posting_version_id,
        "description_hash": member.description_hash,
        "source": member.source,
        "source_posting_id": member.source_posting_id,
        "company": member.company,
        "title": member.title,
        "location": member.location,
        "url": member.url,
        "first_observed_at": iso_utc(member.first_observed_at),
        "observed_at_utc": iso_utc(snapshot.observed_at_utc),
        "source_published_at": iso_utc(member.source_first_published_at),
        "source_updated_at": iso_utc(member.source_updated_at),
        "cohorts": list(member.role_flags or ()),
        "status": (
            "scorable"
            if _member_scorable(
                member.extraction_status,
                [
                    {"kind": claim.kind, "group_id": claim.group_id, "skill_key": claim.skill_key}
                    for claim in claims
                ],
            )
            else member.extraction_status
        ),
        "required_groups": [
            {
                "group_id": group_id,
                "alternatives": [item["skill_key"] for item in items],
                "alternatives_display": [item["skill_name"] for item in items],
                "logic": "OR within this group; all required groups are AND",
            }
            for group_id, items in required_groups.items()
        ],
        "required_group_keys": [
            [item["skill_key"] for item in items]
            for items in required_groups.values()
        ],
        "preferred_skills": preferred,
        "duties": duties,
        "examples": examples,
        "unresolved_groups": [
            list(group) for group in unresolved_groups.values()
        ],
        "evidence": evidence,
        "description_text": None,
        "review_state": (
            "flagged"
            if any(claim.review_state == "flagged" for claim in claims)
            else "unreviewed"
        ),
    }


def _snapshot_methodology(snapshot: AnalysisSnapshot) -> dict[str, Any]:
    return {
        "scope_version": snapshot.scope_version,
        "extractor_version": snapshot.extractor_version,
        "model": snapshot.model,
        "vocabulary_hash": snapshot.vocabulary_hash,
        "dedup_version": snapshot.dedup_version,
        "provenance": snapshot.provenance,
        "fixture_id": snapshot.fixture_id,
    }


def _member_claim_summary(
    claims: Sequence[SnapshotClaim],
) -> dict[str, Any]:
    required_groups: dict[str, list[str]] = defaultdict(list)
    preferred: list[str] = []
    duties: list[str] = []
    examples: list[str] = []
    unresolved: list[str] = []
    for claim in claims:
        if claim.kind == "required":
            required_groups[claim.group_id].append(claim.skill_key)
        elif claim.kind == "preferred" and claim.skill_key not in preferred:
            preferred.append(claim.skill_key)
        elif claim.kind == "duty" and claim.skill_key not in duties:
            duties.append(claim.skill_key)
        elif claim.kind == "example" and claim.skill_key not in examples:
            examples.append(claim.skill_key)
        elif claim.kind == "unresolved":
            unresolved.append(claim.skill_key)
    return {
        "required_groups": [
            {"group_id": group_id, "alternatives": sorted(set(keys))}
            for group_id, keys in sorted(required_groups.items())
        ],
        "preferred_skills": sorted(set(preferred)),
        "duties": sorted(set(duties)),
        "examples": sorted(set(examples)),
        "unresolved_skills": sorted(set(unresolved)),
    }


def compute_snapshot_changes(
    session: Session,
    *,
    scope_id: str,
    newer_snapshot_id: int | None = None,
    public_only: bool = False,
) -> dict[str, Any]:
    scope = resolve_scope(scope_id)
    conditions = [
        AnalysisSnapshot.scope_id == scope.scope_id,
        AnalysisSnapshot.state == "published",
    ]
    if public_only:
        conditions.extend(
            [
                AnalysisSnapshot.provenance == SYNTHETIC_DEMO_PROVENANCE,
                AnalysisSnapshot.fixture_id.in_(
                    sorted(APPROVED_PUBLIC_FIXTURE_IDS)
                ),
            ]
        )
    published = list(
        session.scalars(
            select(AnalysisSnapshot)
            .where(*conditions)
            .order_by(AnalysisSnapshot.observed_at_utc, AnalysisSnapshot.id)
        ).all()
    )
    base = {
        "scope_id": scope.scope_id,
        "scope_label": scope.label,
        "insufficient_history": False,
        "compatible": False,
        "status": "ok",
        "methodology_changes": [],
        "new_listings": [],
        "removals": [],
        "edited_requirements": [],
        "older_snapshot": None,
        "newer_snapshot": None,
        "notes": [],
        "synthetic": False,
        "provenance_code": COLLECTED_PROVENANCE,
        "fixture_id": None,
        "provenance_note": "",
    }
    if newer_snapshot_id is not None:
        newer = session.get(AnalysisSnapshot, newer_snapshot_id)
        if newer is None or newer.scope_id != scope.scope_id:
            raise SnapshotError(
                f"snapshot {newer_snapshot_id} not found in scope {scope.scope_id}"
            )
        if newer not in published:
            raise SnapshotError(f"snapshot {newer_snapshot_id} is not published")
        index = published.index(newer)
        older = published[index - 1] if index > 0 else None
    else:
        newer = published[-1] if published else None
        older = published[-2] if len(published) >= 2 else None
    if older is None or newer is None:
        base.update(
            {
                "insufficient_history": True,
                "status": "insufficient_history",
                "notes": [
                    "At least two published snapshots for this scope are required "
                    "to compare compatible observations."
                ],
                "newer_snapshot": (
                    {
                        "snapshot_id": newer.id,
                        "observed_at_utc": iso_utc(newer.observed_at_utc),
                        "provenance": newer.provenance,
                        "fixture_id": newer.fixture_id,
                        "synthetic": newer.provenance
                        == SYNTHETIC_DEMO_PROVENANCE,
                    }
                    if newer is not None
                    else None
                ),
                "synthetic": (
                    newer is not None
                    and newer.provenance == SYNTHETIC_DEMO_PROVENANCE
                ),
                "provenance_code": (
                    newer.provenance
                    if newer is not None
                    else COLLECTED_PROVENANCE
                ),
                "fixture_id": newer.fixture_id if newer is not None else None,
                "provenance_note": (
                    SYNTHETIC_NOTICE
                    if newer is not None
                    and newer.provenance == SYNTHETIC_DEMO_PROVENANCE
                    else ""
                ),
            }
        )
        return base
    both_synthetic = (
        older.provenance == SYNTHETIC_DEMO_PROVENANCE
        and newer.provenance == SYNTHETIC_DEMO_PROVENANCE
    )
    base.update(
        {
            "synthetic": both_synthetic,
            "provenance_code": (
                SYNTHETIC_DEMO_PROVENANCE
                if both_synthetic
                else (
                    COLLECTED_PROVENANCE
                    if older.provenance == newer.provenance
                    else "mixed"
                )
            ),
            "fixture_id": (
                older.fixture_id
                if both_synthetic and older.fixture_id == newer.fixture_id
                else None
            ),
            "provenance_note": SYNTHETIC_NOTICE if both_synthetic else "",
        }
    )
    base["older_snapshot"] = {
        "snapshot_id": older.id,
        "observed_at_utc": iso_utc(older.observed_at_utc),
        "provenance": older.provenance,
        "fixture_id": older.fixture_id,
        "synthetic": older.provenance == SYNTHETIC_DEMO_PROVENANCE,
        "methodology": _snapshot_methodology(older),
    }
    base["newer_snapshot"] = {
        "snapshot_id": newer.id,
        "observed_at_utc": iso_utc(newer.observed_at_utc),
        "provenance": newer.provenance,
        "fixture_id": newer.fixture_id,
        "synthetic": newer.provenance == SYNTHETIC_DEMO_PROVENANCE,
        "methodology": _snapshot_methodology(newer),
    }
    old_method = _snapshot_methodology(older)
    new_method = _snapshot_methodology(newer)
    changes = [
        {"field": field, "older": old_method[field], "newer": new_method[field]}
        for field in old_method
        if old_method[field] != new_method[field]
    ]
    if changes:
        base.update(
            {
                "compatible": False,
                "status": "methodology_change",
                "methodology_changes": changes,
                "notes": [
                    "Pinned methodology differs between adjacent snapshots; "
                    "requirement differences are not compared until replayed on "
                    "the same frozen extraction and vocabulary."
                ],
            }
        )
        return base

    old_members = {
        member.posting_id: member
        for member in session.scalars(
            select(SnapshotMember).where(SnapshotMember.snapshot_id == older.id)
        ).all()
    }
    new_members = {
        member.posting_id: member
        for member in session.scalars(
            select(SnapshotMember).where(SnapshotMember.snapshot_id == newer.id)
        ).all()
    }
    old_claims: dict[int, list[SnapshotClaim]] = defaultdict(list)
    for claim in session.scalars(
        select(SnapshotClaim).where(SnapshotClaim.snapshot_id == older.id)
    ).all():
        old_claims[claim.posting_id].append(claim)
    new_claims: dict[int, list[SnapshotClaim]] = defaultdict(list)
    for claim in session.scalars(
        select(SnapshotClaim).where(SnapshotClaim.snapshot_id == newer.id)
    ).all():
        new_claims[claim.posting_id].append(claim)

    def member_doc(member: SnapshotMember) -> dict[str, Any]:
        return {
            "posting_id": member.posting_id,
            "company": member.company,
            "title": member.title,
            "location": member.location,
            "url": member.url,
            "role_flags": list(member.role_flags or ()),
            "posting_version_id": member.posting_version_id,
            "description_hash": member.description_hash,
        }

    new_ids = sorted(set(new_members) - set(old_members))
    removed_ids = sorted(set(old_members) - set(new_members))
    edited = []
    for posting_id in sorted(set(old_members) & set(new_members)):
        before = old_claims.get(posting_id, [])
        after = new_claims.get(posting_id, [])
        if _claim_signature(
            [{"kind": c.kind, "group_id": c.group_id, "skill_key": c.skill_key} for c in before]
        ) != _claim_signature(
            [{"kind": c.kind, "group_id": c.group_id, "skill_key": c.skill_key} for c in after]
        ):
            edited.append(
                {
                    "posting_id": posting_id,
                    "company": new_members[posting_id].company,
                    "title": new_members[posting_id].title,
                    "url": new_members[posting_id].url,
                    "before": _member_claim_summary(before),
                    "after": _member_claim_summary(after),
                }
            )
    base.update(
        {
            "compatible": True,
            "status": "ok",
            "new_listings": [member_doc(new_members[pid]) for pid in new_ids],
            "removals": [member_doc(old_members[pid]) for pid in removed_ids],
            "edited_requirements": edited,
            "counts": {
                "new_listings": len(new_ids),
                "removals": len(removed_ids),
                "edited_requirements": len(edited),
            },
            "notes": [
                "Adjacent published snapshots share scope, extractor, model, "
                "vocabulary and dedup versions; changes are separated into new "
                "listings, removals and edited requirements."
            ],
        }
    )
    return base


def record_review_event(
    session_factory: sessionmaker[Session],
    *,
    snapshot_id: int,
    posting_id: int,
    claim_id: int,
    proposed_kind: str,
    reason: str = "",
    reviewer_type: str = "local_private",
    clock=utcnow,
) -> dict[str, Any]:
    """Append a private local review decision without changing the claim kind."""
    allowed = {"required", "preferred", "duty", "example", "unresolved"}
    if proposed_kind not in allowed:
        raise SnapshotError(
            f"proposed_kind must be one of {', '.join(sorted(allowed))}"
        )
    now = clock()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    with session_factory.begin() as session:
        claim = session.get(SnapshotClaim, claim_id)
        if claim is None:
            raise SnapshotError(f"claim {claim_id} not found")
        if claim.snapshot_id != snapshot_id or claim.posting_id != posting_id:
            raise SnapshotError(
                "claim does not belong to the requested snapshot and posting"
            )
        event = ReviewEvent(
            snapshot_id=snapshot_id,
            posting_id=posting_id,
            claim_id=claim_id,
            prior_kind=claim.kind,
            proposed_kind=proposed_kind,
            reason=(reason or "").strip(),
            reviewer_type=reviewer_type,
            created_at=now,
        )
        claim.review_state = "flagged"
        session.add(event)
        session.flush()
        return {
            "event_id": event.id,
            "snapshot_id": event.snapshot_id,
            "posting_id": event.posting_id,
            "claim_id": event.claim_id,
            "prior_kind": event.prior_kind,
            "proposed_kind": event.proposed_kind,
            "reason": event.reason,
            "reviewer_type": event.reviewer_type,
            "created_at": iso_utc(event.created_at),
            "claim_kind_preserved": claim.kind,
            "review_state": claim.review_state,
        }


def build_scope_inventory(
    session: Session,
    *,
    scope_id: str = DEFAULT_SCOPE_ID,
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Inventory boards, locations, cohorts and coverage without writing data."""
    scope = resolve_scope(scope_id)
    postings = list(
        session.scalars(
            select(JobPosting)
            .where(JobPosting.is_active.is_(True))
            .order_by(JobPosting.board_token, JobPosting.id)
        ).all()
    )
    board_counts: dict[str, int] = defaultdict(int)
    location_raw_counts: dict[str, int] = defaultdict(int)
    resolved_counts: dict[str, int] = defaultdict(int)
    unresolved_locations: dict[str, int] = defaultdict(int)
    cohort_counts: dict[str, int] = {cohort: 0 for cohort in scope.cohorts}
    overlap_count = 0
    in_scope_postings: list[JobPosting] = []
    for posting in postings:
        board_counts[posting.board_token] += 1
        raw_location = (posting.location or "").strip()
        location_raw_counts[raw_location or "(blank)"] += 1
        resolution = resolve_location(raw_location)
        if resolution.countries:
            for country in resolution.countries:
                resolved_counts[country] += 1
        else:
            unresolved_locations[raw_location or "(blank)"] += 1
        matched, _ = scope_location_match(raw_location, scope)
        if not matched:
            continue
        membership = role_membership(posting.title)
        cohorts = [
            cohort for cohort in scope.cohorts if cohort in membership.cohorts
        ]
        if not cohorts:
            continue
        in_scope_postings.append(posting)
        if len(cohorts) > 1:
            overlap_count += 1
        for cohort in cohorts:
            cohort_counts[cohort] += 1
    in_scope_hashes = {posting.description_hash for posting in in_scope_postings}
    extracted_hashes = set()
    if in_scope_hashes:
        extracted_hashes = set(
            session.scalars(
                select(PostingExtraction.description_hash).where(
                    PostingExtraction.description_hash.in_(in_scope_hashes),
                    PostingExtraction.extraction_version == extraction_version,
                    PostingExtraction.model == model,
                )
            ).all()
        )
    return {
        "scope_id": scope.scope_id,
        "scope_label": scope.label,
        "country": scope.country,
        "cohorts": list(scope.cohorts),
        "scope_version": SCOPE_VERSION,
        "extraction_version": extraction_version,
        "model": model,
        "boards": dict(sorted(board_counts.items())),
        "locations_raw": dict(
            sorted(location_raw_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "resolved_countries": dict(sorted(resolved_counts.items())),
        "unresolved_locations": dict(
            sorted(
                unresolved_locations.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ),
        "postings_in_scope": len(in_scope_postings),
        "cohort_counts": cohort_counts,
        "overlap_postings": overlap_count,
        "dedup_union_postings": len(in_scope_postings),
        "extraction_coverage": {
            "extracted": sum(
                1 for posting in in_scope_postings
                if posting.description_hash in extracted_hashes
            ),
            "missing": sum(
                1 for posting in in_scope_postings
                if posting.description_hash not in extracted_hashes
            ),
            "in_scope_postings": len(in_scope_postings),
        },
        "separate_markets_note": (
            "US and Singapore are separate scopes; unresolved locations "
            "including global Remote are reported, never inferred from company."
        ),
        "us_sg_separation": (
            "Only postings with explicit location evidence for this scope are "
            "counted; the other market is excluded."
        ),
    }


__all__ = [
    "DEFAULT_SCOPE_ID",
    "DEDUP_VERSION",
    "SCOPE_DEFINITIONS",
    "SCOPE_VERSION",
    "ScopeDefinition",
    "SnapshotBuildSummary",
    "SnapshotError",
    "build_scope_inventory",
    "build_snapshot",
    "compute_snapshot_changes",
    "latest_published_snapshot_id",
    "load_comparison_dataset",
    "load_snapshot_posting_detail",
    "publish_snapshot",
    "record_review_event",
    "resolve_location",
    "resolve_scope",
    "role_membership",
    "show_snapshot",
]

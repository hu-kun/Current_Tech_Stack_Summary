"""Cross-post duplicate candidate detection and review state.

Candidates are only flagged for review. Detection never changes a posting or
a review decision, and confirming a candidate never merges or deletes the
original postings or their source links.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .greenhouse import make_snapshot_hash
from .models import DuplicateCandidate, JobPosting

DEFAULT_TITLE_THRESHOLD = 0.8
DEFAULT_LOCATION_THRESHOLD = 0.5
DEFAULT_DESCRIPTION_THRESHOLD = 0.6
DESCRIPTION_SHINGLE_SIZE = 5
TITLE_WEIGHT = 0.35
LOCATION_WEIGHT = 0.25
DESCRIPTION_WEIGHT = 0.40
LIST_FILTER_STATUSES = (
    "open",
    "pending",
    "needs_review",
    "confirmed",
    "rejected",
    "all",
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Title words that do not change whether two titles name the same role.
_TITLE_STOPWORDS = frozenset(
    {"a", "an", "the", "of", "and", "or", "for", "in", "on", "to", "with", "at", "by"}
)


class DuplicateReviewError(ValueError):
    """Raised when a duplicate candidate cannot be found or reviewed."""


@dataclass(frozen=True)
class DuplicateThresholds:
    title: float = DEFAULT_TITLE_THRESHOLD
    location: float = DEFAULT_LOCATION_THRESHOLD
    description: float = DEFAULT_DESCRIPTION_THRESHOLD


DEFAULT_THRESHOLDS = DuplicateThresholds()


@dataclass(frozen=True)
class PostingSample:
    id: int
    company: str
    title: str
    location: str
    description_text: str


@dataclass(frozen=True)
class PairMatch:
    posting_a_id: int
    posting_b_id: int
    score: float
    title_similarity: float
    location_similarity: float
    description_similarity: float


@dataclass(frozen=True)
class DetectionSummary:
    postings_compared: int
    matches_found: int
    new_candidates: int
    rescored_candidates: int
    pending_total: int
    needs_review_total: int
    title_threshold: float
    location_threshold: float
    description_threshold: float


@dataclass(frozen=True)
class DuplicateGroup:
    canonical_posting_id: int
    posting_ids: tuple[int, ...]
    has_conflicts: bool
    conflict_candidate_ids: tuple[int, ...]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def posting_snapshot_hash(posting: JobPosting) -> str:
    """Hash of the posting fields that a duplicate review decision covers."""
    return make_snapshot_hash(
        title=posting.title,
        location=posting.location,
        url=posting.url,
        description_hash=posting.description_hash,
    )


def effective_status(candidate: DuplicateCandidate) -> str:
    """Return the review status that applies to the postings' current snapshots.

    A confirmed or rejected decision applies only while both postings still
    match the snapshot hashes recorded at review time. If either posting changed,
    the pair is surfaced as ``needs_review`` until a person reviews it again.
    Candidates without recorded snapshots (for example, decisions made before
    snapshots were stored) also need review.
    """
    if candidate.status == "pending":
        return "pending"
    if (
        candidate.reviewed_snapshot_a is None
        or candidate.reviewed_snapshot_b is None
        or candidate.reviewed_snapshot_a != posting_snapshot_hash(candidate.posting_a)
        or candidate.reviewed_snapshot_b != posting_snapshot_hash(candidate.posting_b)
    ):
        return "needs_review"
    return candidate.status


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def normalize_company(company: str) -> str:
    return " ".join(_tokens(company))


def title_tokens(title: str) -> frozenset[str]:
    return frozenset(token for token in _tokens(title) if token not in _TITLE_STOPWORDS)


def location_tokens(location: str) -> frozenset[str]:
    return frozenset(_tokens(location))


def word_shingles(text: str, size: int = DESCRIPTION_SHINGLE_SIZE) -> frozenset[str]:
    tokens = _tokens(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({" ".join(tokens)})
    return frozenset(
        " ".join(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    )


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    return intersection / len(left | right)


def overlap_coefficient(left: frozenset[str], right: frozenset[str]) -> float:
    """Shared fraction of the smaller set (handles one location containing another)."""
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def find_duplicate_matches(
    postings: Iterable[PostingSample],
    *,
    thresholds: DuplicateThresholds = DEFAULT_THRESHOLDS,
) -> list[PairMatch]:
    """Return likely duplicate pairs using company, title, location, and description.

    Only postings with the same normalized company are compared. A pair is
    flagged when title-token Jaccard, location overlap, and 5-word description
    shingle Jaccard all meet the thresholds. Every match is only a candidate
    for manual review; nothing is confirmed automatically.
    """
    by_company: dict[str, list[tuple[PostingSample, frozenset[str], frozenset[str]]]] = defaultdict(list)
    for posting in postings:
        company_key = normalize_company(posting.company)
        if not company_key:
            continue
        by_company[company_key].append(
            (
                posting,
                title_tokens(posting.title),
                location_tokens(posting.location),
            )
        )

    shingle_cache: dict[str, frozenset[str]] = {}

    def shingles_for(posting: PostingSample) -> frozenset[str]:
        cached = shingle_cache.get(posting.description_text)
        if cached is None:
            cached = word_shingles(posting.description_text)
            shingle_cache[posting.description_text] = cached
        return cached

    matches: list[PairMatch] = []
    for items in by_company.values():
        for (left, left_title, left_location), (
            right,
            right_title,
            right_location,
        ) in itertools.combinations(items, 2):
            title_similarity = jaccard(left_title, right_title)
            if title_similarity < thresholds.title:
                continue
            location_similarity = overlap_coefficient(left_location, right_location)
            if location_similarity < thresholds.location:
                continue
            first, second = sorted((left, right), key=lambda posting: posting.id)
            description_similarity = jaccard(
                shingles_for(first), shingles_for(second)
            )
            if description_similarity < thresholds.description:
                continue
            score = (
                TITLE_WEIGHT * title_similarity
                + LOCATION_WEIGHT * location_similarity
                + DESCRIPTION_WEIGHT * description_similarity
            )
            matches.append(
                PairMatch(
                    posting_a_id=first.id,
                    posting_b_id=second.id,
                    score=round(score, 4),
                    title_similarity=round(title_similarity, 4),
                    location_similarity=round(location_similarity, 4),
                    description_similarity=round(description_similarity, 4),
                )
            )
    matches.sort(key=lambda match: (-match.score, match.posting_a_id, match.posting_b_id))
    return matches


def detect_duplicates(
    session_factory: sessionmaker[Session],
    *,
    clock=utcnow,
    thresholds: DuplicateThresholds = DEFAULT_THRESHOLDS,
    include_inactive: bool = False,
) -> DetectionSummary:
    """Score postings and store new or rescored candidate pairs.

    Existing candidates keep their review status, note, and review timestamp.
    Pairs that no longer meet the thresholds are left as recorded so a human
    can reject them; detection never deletes or confirms anything.
    """
    now = clock()
    with session_factory() as session:
        stmt = select(
            JobPosting.id,
            JobPosting.company,
            JobPosting.title,
            JobPosting.location,
            JobPosting.description_text,
        )
        if not include_inactive:
            stmt = stmt.where(JobPosting.is_active.is_(True))
        samples = [
            PostingSample(
                id=row[0],
                company=row[1],
                title=row[2],
                location=row[3],
                description_text=row[4],
            )
            for row in session.execute(stmt).all()
        ]
        matches = find_duplicate_matches(samples, thresholds=thresholds)
        existing = {
            (candidate.posting_a_id, candidate.posting_b_id): candidate
            for candidate in session.scalars(select(DuplicateCandidate)).unique().all()
        }
        new_count = 0
        rescored_count = 0
        for match in matches:
            key = (match.posting_a_id, match.posting_b_id)
            candidate = existing.get(key)
            if candidate is None:
                session.add(
                    DuplicateCandidate(
                        posting_a_id=match.posting_a_id,
                        posting_b_id=match.posting_b_id,
                        status="pending",
                        score=match.score,
                        title_similarity=match.title_similarity,
                        location_similarity=match.location_similarity,
                        description_similarity=match.description_similarity,
                        first_flagged_at=now,
                        last_detected_at=now,
                    )
                )
                new_count += 1
            else:
                candidate.score = match.score
                candidate.title_similarity = match.title_similarity
                candidate.location_similarity = match.location_similarity
                candidate.description_similarity = match.description_similarity
                candidate.last_detected_at = now
                rescored_count += 1
        statuses = [
            effective_status(candidate)
            for candidate in session.scalars(select(DuplicateCandidate)).unique().all()
        ]
        pending_total = statuses.count("pending")
        needs_review_total = statuses.count("needs_review")
        session.commit()

    return DetectionSummary(
        postings_compared=len(samples),
        matches_found=len(matches),
        new_candidates=new_count,
        rescored_candidates=rescored_count,
        pending_total=pending_total,
        needs_review_total=needs_review_total,
        title_threshold=thresholds.title,
        location_threshold=thresholds.location,
        description_threshold=thresholds.description,
    )


def list_candidates(
    session: Session, *, status: str = "open", limit: int | None = None
) -> list[DuplicateCandidate]:
    if status not in LIST_FILTER_STATUSES:
        raise ValueError(f"unknown duplicate status {status!r}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or greater")
    candidates = list(
        session.scalars(
            select(DuplicateCandidate).order_by(
                DuplicateCandidate.score.desc(), DuplicateCandidate.id
            )
        )
        .unique()
        .all()
    )
    if status != "all":
        if status == "open":
            candidates = [
                candidate
                for candidate in candidates
                if effective_status(candidate) in ("pending", "needs_review")
            ]
        else:
            candidates = [
                candidate
                for candidate in candidates
                if effective_status(candidate) == status
            ]
    if limit is not None:
        candidates = candidates[:limit]
    return candidates


def set_candidate_status(
    session: Session,
    candidate_id: int,
    status: str,
    *,
    note: str | None = None,
    clock=utcnow,
) -> DuplicateCandidate:
    """Confirm or reject a candidate without touching the postings themselves.

    The snapshots of both postings at review time are recorded so the decision
    stops applying if either posting changes later.
    """
    if status not in ("confirmed", "rejected"):
        raise DuplicateReviewError(f"cannot set duplicate status to {status!r}")
    candidate = session.get(DuplicateCandidate, candidate_id)
    if candidate is None:
        raise DuplicateReviewError(f"duplicate candidate {candidate_id} not found")
    candidate.status = status
    candidate.reviewed_at = clock()
    candidate.reviewed_snapshot_a = posting_snapshot_hash(candidate.posting_a)
    candidate.reviewed_snapshot_b = posting_snapshot_hash(candidate.posting_b)
    cleaned_note = note.strip() if note else ""
    candidate.review_note = cleaned_note or None
    return candidate


def count_candidates(session: Session) -> dict[str, int]:
    counts = {"pending": 0, "needs_review": 0, "confirmed": 0, "rejected": 0}
    for candidate in session.scalars(select(DuplicateCandidate)).unique().all():
        counts[effective_status(candidate)] += 1
    return counts


def group_confirmed_duplicates(
    candidates: Iterable[DuplicateCandidate],
) -> list[DuplicateGroup]:
    """Group postings connected by effective confirmed duplicate decisions.

    Confirmed decisions form undirected edges; connected components are the
    duplicate groups, so A-B and B-C confirmed put A, B, and C in one group.
    Decisions count only while both postings still match their reviewed
    snapshots. A group is marked as conflicting when a rejected or needs-review
    pair links two of its members; conflicting groups must not be collapsed for
    counts until a person resolves them. Unresolved pending pairs between
    members are ignored because they add no contradiction to confirmed links.

    The canonical posting is the earliest first observed member (lowest id on
    ties). Callers keep every original posting and source link.
    """
    candidate_list = list(candidates)
    posting_by_id: dict[int, JobPosting] = {}
    status_by_candidate: dict[int, str] = {}
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            if root_left < root_right:
                parent[root_right] = root_left
            else:
                parent[root_left] = root_right

    for candidate in candidate_list:
        posting_by_id.setdefault(candidate.posting_a.id, candidate.posting_a)
        posting_by_id.setdefault(candidate.posting_b.id, candidate.posting_b)
        status = effective_status(candidate)
        status_by_candidate[candidate.id] = status
        if status == "confirmed":
            union(candidate.posting_a.id, candidate.posting_b.id)

    components: dict[int, set[int]] = {}
    for node in list(parent):
        components.setdefault(find(node), set()).add(node)

    groups: list[DuplicateGroup] = []
    for members in components.values():
        if len(members) < 2:
            continue
        member_list = sorted(members)
        canonical_posting_id = min(
            member_list,
            key=lambda posting_id: (
                posting_by_id[posting_id].first_observed_at,
                posting_id,
            ),
        )
        conflicts = sorted(
            candidate.id
            for candidate in candidate_list
            if candidate.posting_a.id in members
            and candidate.posting_b.id in members
            and status_by_candidate[candidate.id] in ("rejected", "needs_review")
        )
        groups.append(
            DuplicateGroup(
                canonical_posting_id=canonical_posting_id,
                posting_ids=tuple(member_list),
                has_conflicts=bool(conflicts),
                conflict_candidate_ids=tuple(conflicts),
            )
        )
    groups.sort(key=lambda group: group.canonical_posting_id)
    return groups

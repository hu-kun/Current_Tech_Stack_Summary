"""Scoped retrieval and grounded explanations over pinned Skill Lab snapshots.

Only snapshot members and snapshot claims for the requested snapshot are
searched. Counts in explanations come from ``skill_rollups`` SQL rows and
citations refer to pinned member versions, so later posting edits and current
market caches cannot leak into a historic answer.
"""

from __future__ import annotations

import importlib.util
import math
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from .embeddings import (
    DEFAULT_HASHING_MODEL,
    DEFAULT_SENTENCE_MODEL,
    EmbeddingError,
    Embedder,
    HashingEmbedder,
    get_embedder,
    split_passages,
)
from .models import (
    AnalysisSnapshot,
    SkillRollup,
    SnapshotClaim,
    SnapshotMember,
)
from .retrieval import expand_search_terms, extract_query_terms
from .snapshots import SnapshotError, iso_utc

RETRIEVAL_MODES = ("keyword", "hashing", "hybrid")
SEMANTIC_SNIPPET_CHARS = 420
SEMANTIC_MIN_SCORE = 0.05


def embedding_backend_availability(
    pretrained_model: str | None = None,
) -> dict[str, Any]:
    model_name = pretrained_model or DEFAULT_SENTENCE_MODEL
    available = importlib.util.find_spec("sentence_transformers") is not None
    return {
        "hashing": {
            "available": True,
            "backend": "hashing",
            "model": DEFAULT_HASHING_MODEL,
        },
        "sentence-transformers": {
            "available": available,
            "backend": "sentence-transformers",
            "model": model_name,
            "note": (
                "Optional pretrained backend is importable; measure it separately."
                if available
                else "Pretrained backend is not installed; external benchmark pending."
            ),
        },
    }


def _parse_id(value: str | int) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _load_snapshot(session: Session, snapshot_id: str | int) -> AnalysisSnapshot:
    numeric = _parse_id(snapshot_id)
    snapshot = session.get(AnalysisSnapshot, numeric) if numeric is not None else None
    if snapshot is None:
        raise SnapshotError(f"snapshot {snapshot_id!r} not found")
    return snapshot


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _snippet(text: str, terms: Sequence[str] | None = None) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    if terms:
        lowered = cleaned.lower()
        positions = [
            lowered.find(term.lower())
            for term in terms
            if term and lowered.find(term.lower()) >= 0
        ]
        if positions:
            position = min(positions)
            start = max(0, position - SEMANTIC_SNIPPET_CHARS // 3)
            end = min(
                len(cleaned), position + (2 * SEMANTIC_SNIPPET_CHARS) // 3
            )
            snippet = cleaned[start:end].strip()
            if start > 0:
                snippet = "…" + snippet
            if end < len(cleaned):
                snippet = snippet + "…"
            return snippet
    if len(cleaned) <= SEMANTIC_SNIPPET_CHARS:
        return cleaned
    return cleaned[:SEMANTIC_SNIPPET_CHARS].rstrip() + "…"


def _backend_names(embedder: Embedder | None) -> dict[str, str | None]:
    if embedder is None:
        return {
            "keyword": "keyword_terms",
            "embedding": None,
            "embedding_model": None,
        }
    class_name = embedder.__class__.__name__
    if isinstance(embedder, HashingEmbedder):
        backend = "hashing"
    elif "SentenceTransformer" in class_name:
        backend = "sentence-transformers"
    else:
        backend = class_name.casefold()
    return {
        "keyword": "keyword_terms",
        "embedding": backend,
        "embedding_model": embedder.model_name,
    }


def _citation_from_claim(
    snapshot: AnalysisSnapshot,
    member: SnapshotMember,
    claim: SnapshotClaim,
    *,
    match_type: str,
) -> dict[str, Any]:
    return {
        "evidence_id": f"claim:{claim.id}",
        "kind": "claim",
        "match_type": match_type,
        "snapshot_id": str(snapshot.id),
        "posting_id": member.posting_id,
        "posting_version_id": member.posting_version_id,
        "description_hash": member.description_hash,
        "company": member.company,
        "title": member.title,
        "location": member.location,
        "url": member.url,
        "skill_key": claim.skill_key,
        "skill_name": claim.skill_name,
        "claim_kind": claim.kind,
        "group_id": claim.group_id,
        "source_span": claim.source_span,
        "source_start": claim.source_start,
        "source_end": claim.source_end,
        "review_state": claim.review_state,
    }


def _citation_from_passage(
    snapshot: AnalysisSnapshot,
    member: SnapshotMember,
    excerpt: str,
    *,
    match_type: str,
    passage_index: int | None = None,
) -> dict[str, Any]:
    suffix = "semantic" if passage_index is not None else "keyword"
    return {
        "evidence_id": f"passage:{member.posting_id}:{passage_index if passage_index is not None else suffix}",
        "kind": "passage",
        "match_type": match_type,
        "snapshot_id": str(snapshot.id),
        "posting_id": member.posting_id,
        "posting_version_id": member.posting_version_id,
        "description_hash": member.description_hash,
        "company": member.company,
        "title": member.title,
        "location": member.location,
        "url": member.url,
        "excerpt": excerpt,
        "passage_index": passage_index,
    }


def search_snapshot(
    session: Session,
    snapshot_id: str | int,
    query: str,
    *,
    mode: str = "keyword",
    limit: int = 5,
    cohorts: Sequence[str] | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Search only pinned members/claims of one snapshot."""
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode must be one of {', '.join(RETRIEVAL_MODES)}")
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    snapshot = _load_snapshot(session, snapshot_id)
    query_text = (query or "").strip()
    requested_cohorts = tuple(dict.fromkeys(c for c in (cohorts or ()) if c))

    members = list(
        session.scalars(
            select(SnapshotMember)
            .where(SnapshotMember.snapshot_id == snapshot.id)
            .order_by(SnapshotMember.posting_id)
        ).all()
    )
    if requested_cohorts:
        cohort_set = set(requested_cohorts)
        members = [
            member
            for member in members
            if cohort_set.intersection(member.role_flags or ())
        ]
    member_ids = [member.posting_id for member in members]
    claims_by_posting: dict[int, list[SnapshotClaim]] = defaultdict(list)
    if member_ids:
        for claim in session.scalars(
            select(SnapshotClaim)
            .where(SnapshotClaim.snapshot_id == snapshot.id)
            .order_by(SnapshotClaim.id)
        ).all():
            if claim.posting_id in set(member_ids):
                claims_by_posting[claim.posting_id].append(claim)

    terms = extract_query_terms(query_text)
    expanded_terms = expand_search_terms(query_text)
    keyword_scores: dict[int, float] = {}
    keyword_evidence: dict[int, list[dict[str, Any]]] = {}
    if query_text and mode in ("keyword", "hybrid"):
        raw_scores: dict[int, float] = {}
        for member in members:
            claims = claims_by_posting.get(member.posting_id, [])
            haystack = " ".join(
                [
                    member.title,
                    member.description_text,
                    " ".join(claim.skill_name for claim in claims),
                    " ".join(claim.skill_key for claim in claims),
                ]
            ).casefold()
            matched_terms = [
                term for term in expanded_terms if term.casefold() in haystack
            ]
            if not matched_terms:
                continue
            claim_hits = [
                claim
                for claim in claims
                if any(
                    term.casefold() in claim.skill_name.casefold()
                    or term.casefold() in claim.skill_key.casefold()
                    or term.casefold() in (claim.source_span or "").casefold()
                    for term in expanded_terms
                )
            ]
            score = float(len(matched_terms)) + 0.5 * len(
                {claim.id for claim in claim_hits}
            )
            raw_scores[member.posting_id] = score
            evidence = [
                _citation_from_claim(
                    snapshot, member, claim, match_type="claim"
                )
                for claim in claim_hits[:3]
            ]
            if not evidence:
                excerpt = _snippet(member.description_text, expanded_terms)
                if excerpt:
                    evidence.append(
                        _citation_from_passage(
                            snapshot,
                            member,
                            excerpt,
                            match_type="keyword",
                        )
                    )
            keyword_evidence[member.posting_id] = evidence
        max_raw = max(raw_scores.values(), default=0.0) or 1.0
        keyword_scores = {
            posting_id: score / max_raw for posting_id, score in raw_scores.items()
        }

    embedding_scores: dict[int, float] = {}
    embedding_evidence: dict[int, list[dict[str, Any]]] = {}
    backend = _backend_names(None)
    if query_text and mode in ("hashing", "hybrid"):
        active_embedder = embedder or HashingEmbedder()
        backend = _backend_names(active_embedder)
        query_vector = active_embedder.embed_texts([query_text])[0]
        for member in members:
            passages = split_passages(member.description_text) or [
                member.title or member.description_text
            ]
            passage_vectors = active_embedder.embed_texts(passages)
            scored = [
                (_cosine(query_vector, vector), index, passage)
                for index, (vector, passage) in enumerate(
                    zip(passage_vectors, passages)
                )
            ]
            best_score, best_index, best_passage = max(
                scored, key=lambda item: (item[0], -item[1])
            )
            if best_score >= SEMANTIC_MIN_SCORE:
                embedding_scores[member.posting_id] = max(0.0, best_score)
                embedding_evidence[member.posting_id] = [
                    _citation_from_passage(
                        snapshot,
                        member,
                        _snippet(best_passage),
                        match_type="hashing"
                        if backend["embedding"] == "hashing"
                        else str(backend["embedding"]),
                        passage_index=best_index,
                    )
                ]

    candidate_ids = set()
    if mode in ("keyword", "hybrid"):
        candidate_ids |= set(keyword_scores)
    if mode in ("hashing", "hybrid"):
        candidate_ids |= set(embedding_scores)
    members_by_id = {member.posting_id: member for member in members}
    results: list[dict[str, Any]] = []
    for posting_id in candidate_ids:
        member = members_by_id[posting_id]
        keyword_score = (
            keyword_scores.get(posting_id)
            if mode in ("keyword", "hybrid")
            else None
        )
        embedding_score = (
            embedding_scores.get(posting_id)
            if mode in ("hashing", "hybrid")
            else None
        )
        if mode == "keyword":
            score = keyword_score or 0.0
        elif mode == "hashing":
            score = embedding_score or 0.0
        else:
            score = 0.5 * (keyword_score or 0.0) + 0.5 * (
                embedding_score or 0.0
            )
        if score <= 0:
            continue
        evidence: list[dict[str, Any]] = []
        chosen_sources = (
            (keyword_evidence.get(posting_id, []), embedding_evidence.get(posting_id, []))
            if mode == "hybrid"
            else (
                (keyword_evidence.get(posting_id, []), ())
                if mode == "keyword"
                else ((), embedding_evidence.get(posting_id, []))
            )
        )
        for bucket in chosen_sources:
            for item in bucket:
                if item["evidence_id"] not in {
                    existing["evidence_id"] for existing in evidence
                }:
                    evidence.append(item)
        match_types = []
        if keyword_score is not None:
            match_types.append("keyword")
        if embedding_score is not None:
            match_types.append("embedding")
        results.append(
            {
                "snapshot_id": str(snapshot.id),
                "posting_id": member.posting_id,
                "posting_version_id": member.posting_version_id,
                "description_hash": member.description_hash,
                "company": member.company,
                "title": member.title,
                "location": member.location,
                "url": member.url,
                "cohorts": list(member.role_flags or ()),
                "score": round(float(score), 4),
                "keyword_score": round(float(keyword_score), 4)
                if keyword_score is not None
                else None,
                "embedding_score": round(float(embedding_score), 4)
                if embedding_score is not None
                else None,
                "match_types": match_types,
                "evidence": evidence[:3],
            }
        )
    results.sort(key=lambda item: (-item["score"], item["posting_id"]))
    results = results[:limit]
    notes = [
        "Only pinned members, claims and versions for the requested snapshot are searched.",
        "A missing match means insufficient evidence in this snapshot, not proof the market lacks the skill.",
    ]
    if not query_text:
        notes.append("Enter a query to search the snapshot.")
    return {
        "snapshot_id": str(snapshot.id),
        "scope_id": snapshot.scope_id,
        "scope_label": snapshot.scope_label,
        "query": query_text,
        "mode": mode,
        "backend_names": backend,
        "cohorts": list(requested_cohorts),
        "coverage": {
            "snapshot_state": snapshot.state,
            "observed_at_utc": iso_utc(snapshot.observed_at_utc),
            "members_in_scope": len(members),
            "results_returned": len(results),
            "pinned_only": True,
        },
        "results": results,
        "total_candidates": len(candidate_ids),
        "notes": notes,
    }


def _match_rollup_skills(
    rollups: Sequence[SkillRollup], question: str
) -> list[SkillRollup]:
    lowered = question.casefold()
    tokens = set(re.findall(r"[a-z0-9+#.]+", lowered))
    matched: list[SkillRollup] = []
    seen: set[tuple[str, str]] = set()
    for rollup in rollups:
        key = rollup.skill_key.casefold()
        key_parts = key.split()
        if not (
            rollup.skill_name.casefold() in lowered
            or key in tokens
            or (key_parts and all(part in tokens for part in key_parts))
        ):
            continue
        marker = (rollup.cohort, rollup.skill_key)
        if marker in seen:
            continue
        seen.add(marker)
        matched.append(rollup)
    return matched


def answer_snapshot_question(
    session: Session,
    snapshot_id: str | int,
    question: str,
    *,
    mode: str = "hybrid",
    limit: int = 5,
    cohorts: Sequence[str] | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Deterministic grounded answer: SQL rollups own counts; pinned evidence cites."""
    snapshot = _load_snapshot(session, snapshot_id)
    question_text = (question or "").strip()
    requested_cohorts = tuple(dict.fromkeys(c for c in (cohorts or ()) if c))
    retrieval = None
    if question_text:
        retrieval = search_snapshot(
            session,
            snapshot.id,
            question_text,
            mode=mode,
            limit=limit,
            cohorts=requested_cohorts or None,
            embedder=embedder,
        )
    statements: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add_citation(citation: dict[str, Any]) -> None:
        if citation["evidence_id"] not in seen_ids:
            seen_ids.add(citation["evidence_id"])
            citations.append(citation)

    rollups = list(
        session.scalars(
            select(SkillRollup)
            .where(SkillRollup.snapshot_id == snapshot.id)
            .order_by(SkillRollup.cohort, SkillRollup.skill_key)
        ).all()
    )
    if requested_cohorts:
        rollups = [
            rollup for rollup in rollups if rollup.cohort in requested_cohorts
        ]
    matched_rollups = _match_rollup_skills(rollups, question_text) if question_text else []
    count_question = bool(
        re.search(
            r"\b(how many|how much|count|number of|share|percent|percentage)\b",
            question_text,
            re.IGNORECASE,
        )
    )
    insufficient = False
    intent = "evidence_search"
    answer_lines: list[str] = []
    if matched_rollups:
        intent = "skill_counts"
        for rollup in matched_rollups:
            evidence_id = f"rollup:{rollup.cohort}:{rollup.skill_key}"
            citation = {
                "evidence_id": evidence_id,
                "kind": "rollup",
                "snapshot_id": str(snapshot.id),
                "cohort": rollup.cohort,
                "skill_key": rollup.skill_key,
                "skill_name": rollup.skill_name,
                "required_n": rollup.required_n,
                "preferred_n": rollup.preferred_n,
                "alternative_n": rollup.alternative_n,
                "scorable_n": rollup.scorable_n,
                "comparable_n": rollup.comparable_n,
                "extracted_n": rollup.extracted_n,
            }
            add_citation(citation)
            text = (
                f"{rollup.cohort}: {rollup.required_n} of {rollup.scorable_n} "
                f"scorable postings require {rollup.skill_name} "
                f"({rollup.preferred_n} preferred; {rollup.comparable_n} comparable; "
                f"{rollup.alternative_n} in multi-skill alternatives)."
            )
            statements.append({"text": text, "evidence_ids": [evidence_id]})
            answer_lines.append(text)
    if (
        retrieval
        and retrieval["results"]
        and not (count_question and not matched_rollups)
    ):
        for result in retrieval["results"][:limit]:
            for evidence in result["evidence"][:1]:
                add_citation(evidence)
                excerpt = evidence.get("source_span") or evidence.get("excerpt") or ""
                text = (
                    f"{result['company']} — {result['title']}: "
                    f"{_snippet(str(excerpt))}"
                )
                statements.append(
                    {"text": text, "evidence_ids": [evidence["evidence_id"]]}
                )
                answer_lines.append(
                    f"Pinned evidence ({result['company']} — {result['title']}): "
                    f"{_snippet(str(excerpt))}"
                )
    if not statements:
        insufficient = True
        intent = "insufficient_evidence"
        answer_lines.append(
            f"Insufficient evidence in snapshot #{snapshot.id}: no matching "
            "rollup count or pinned claim/passage supports this question."
        )
    elif retrieval is not None and not retrieval["results"] and not matched_rollups:
        insufficient = True
    mode_text = (
        f"Scope: snapshot #{snapshot.id} ({snapshot.scope_label}), "
        f"{snapshot.extractor_version}/{snapshot.model}. Counts come only from "
        "pinned snapshot rollups; citations come only from pinned snapshot evidence."
    )
    return {
        "snapshot_id": str(snapshot.id),
        "question": question_text,
        "answer": "\n".join(answer_lines),
        "intent": intent,
        "mode": "deterministic_snapshot",
        "retrieval_mode": mode,
        "insufficient_evidence": insufficient,
        "statements": statements,
        "citations": citations,
        "retrieval": retrieval,
        "backend_names": (
            retrieval["backend_names"] if retrieval is not None else {}
        ),
        "coverage": {
            "snapshot_state": snapshot.state,
            "scope_id": snapshot.scope_id,
            "scope_label": snapshot.scope_label,
            "observed_at_utc": iso_utc(snapshot.observed_at_utc),
            "members_total": int(
                (snapshot.coverage or {}).get("members_total", 0)
            ),
            "mode_note": mode_text,
        },
        "notes": [
            "SQL rollups own numeric counts for the requested snapshot.",
            "No evidence from another snapshot or the live current description is joined.",
            "Insufficient evidence is reported explicitly rather than guessed.",
        ],
    }


def validate_grounded_answer(
    answer: Mapping[str, Any], *, snapshot_id: str | None = None
) -> dict[str, Any]:
    """Check every statement cites an existing citation from the requested snapshot."""
    citations = {
        citation.get("evidence_id"): citation
        for citation in answer.get("citations", ())
        if isinstance(citation, Mapping) and citation.get("evidence_id")
    }
    unsupported: list[dict[str, Any]] = []
    if snapshot_id is not None and str(answer.get("snapshot_id")) != str(snapshot_id):
        unsupported.append(
            {
                "reason": "answer_snapshot_mismatch",
                "expected": str(snapshot_id),
                "actual": str(answer.get("snapshot_id")),
            }
        )
    for statement in answer.get("statements", ()):
        ids = list(statement.get("evidence_ids") or ())
        missing = [evidence_id for evidence_id in ids if evidence_id not in citations]
        if not ids or missing:
            unsupported.append(
                {
                    "statement": statement.get("text"),
                    "missing_evidence_ids": missing,
                    "reason": "statement_not_grounded",
                }
            )
    for citation in citations.values():
        if snapshot_id is not None and str(citation.get("snapshot_id")) != str(snapshot_id):
            unsupported.append(
                {
                    "citation": citation.get("evidence_id"),
                    "citation_snapshot_id": citation.get("snapshot_id"),
                    "reason": "cross_snapshot_citation",
                }
            )
    return {
        "supported": not unsupported,
        "unsupported": unsupported,
        "citation_count": len(citations),
        "statement_count": len(answer.get("statements", ())),
    }


def _aggregate_question_metrics(
    per_question: Sequence[dict[str, Any]],
) -> dict[str, float]:
    if not per_question:
        return {"hit_rate_at_k": 0.0, "mean_recall_at_k": 0.0, "mrr_at_k": 0.0}
    count = len(per_question)
    return {
        "hit_rate_at_k": round(
            sum(1 for item in per_question if item["hit"]) / count, 4
        ),
        "mean_recall_at_k": round(
            sum(item["recall"] for item in per_question) / count, 4
        ),
        "mrr_at_k": round(sum(item["reciprocal_rank"] for item in per_question) / count, 4),
    }


def compare_snapshot_retrieval(
    session: Session,
    snapshot_id: str | int,
    questions: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str] = RETRIEVAL_MODES,
    k: int = 5,
    embedder: Embedder | None = None,
    pretrained_model: str | None = None,
    cohorts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare retrieval backends on identical questions and one snapshot."""
    for mode in modes:
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {', '.join(RETRIEVAL_MODES)}")
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not questions:
        raise ValueError("at least one question is required")
    normalized_questions = []
    for index, item in enumerate(questions):
        if not isinstance(item, Mapping) or not str(item.get("question", "")).strip():
            raise ValueError(f"question[{index}] requires a question string")
        relevant = item.get("relevant_posting_ids") or []
        normalized_questions.append(
            {
                "question": str(item["question"]).strip(),
                "relevant_posting_ids": [str(pid) for pid in relevant],
            }
        )
    active_embedder = embedder or HashingEmbedder()
    availability = embedding_backend_availability(pretrained_model)
    mode_reports: dict[str, Any] = {}
    for mode in modes:
        per_question = []
        backends = None
        for item in normalized_questions:
            result = search_snapshot(
                session,
                snapshot_id,
                item["question"],
                mode=mode,
                limit=k,
                cohorts=cohorts,
                embedder=active_embedder if mode in ("hashing", "hybrid") else None,
            )
            backends = result["backend_names"]
            ranked_ids = [str(row["posting_id"]) for row in result["results"]]
            relevant = set(item["relevant_posting_ids"])
            hits = [
                rank
                for rank, posting_id in enumerate(ranked_ids, start=1)
                if posting_id in relevant
            ]
            per_question.append(
                {
                    "question": item["question"],
                    "relevant_posting_ids": sorted(relevant),
                    "ranked_posting_ids": ranked_ids,
                    "hit": bool(hits),
                    "recall": (
                        len(set(ranked_ids) & relevant) / len(relevant)
                        if relevant
                        else 0.0
                    ),
                    "reciprocal_rank": 1.0 / hits[0] if hits else 0.0,
                }
            )
        mode_reports[mode] = {
            "backend_names": backends,
            "metrics": _aggregate_question_metrics(per_question),
            "questions": per_question,
        }
    pretrained_report: dict[str, Any]
    if pretrained_model:
        available = availability["sentence-transformers"]["available"]
        if available:
            try:
                pretrained_embedder = get_embedder(
                    backend="sentence-transformers", model=pretrained_model
                )
                comparison = compare_snapshot_retrieval(
                    session,
                    snapshot_id,
                    normalized_questions,
                    modes=("hashing", "hybrid"),
                    k=k,
                    embedder=pretrained_embedder,
                    pretrained_model=None,
                    cohorts=cohorts,
                )
                pretrained_report = {
                    "available": True,
                    "backend": "sentence-transformers",
                    "model": pretrained_embedder.model_name,
                    "modes": comparison["modes"],
                }
            except EmbeddingError as exc:
                pretrained_report = {
                    "available": False,
                    "backend": "sentence-transformers",
                    "model": pretrained_model,
                    "note": str(exc),
                }
        else:
            pretrained_report = {
                "available": False,
                "backend": "sentence-transformers",
                "model": pretrained_model,
                "note": availability["sentence-transformers"]["note"],
            }
    else:
        pretrained_report = {
            "available": availability["sentence-transformers"]["available"],
            "backend": "sentence-transformers",
            "model": DEFAULT_SENTENCE_MODEL,
            "note": (
                "Pass pretrained_model to measure it; external benchmark is "
                "documented separately when the optional dependency is installed."
                if not availability["sentence-transformers"]["available"]
                else "Optional backend available; explicit benchmark pending."
            ),
        }
    return {
        "snapshot_id": str(_load_snapshot(session, snapshot_id).id),
        "questions_count": len(normalized_questions),
        "k": k,
        "modes": mode_reports,
        "available_backends": availability,
        "pretrained_backend": pretrained_report,
        "note": (
            "All modes search the same pinned snapshot members and identical "
            "questions; backend names are recorded from the actual embedder used."
        ),
    }


__all__ = [
    "RETRIEVAL_MODES",
    "answer_snapshot_question",
    "compare_snapshot_retrieval",
    "embedding_backend_availability",
    "search_snapshot",
    "validate_grounded_answer",
]

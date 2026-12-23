"""Keyword, semantic, and hybrid search over collected postings.

Keyword search uses PostgreSQL full-text search with skill-alias expansion
(for example ``RAG`` also searches "retrieval augmented generation") plus
matches on extracted skill names, so it works before any embeddings exist.
Semantic search embeds passages from ``passage_embeddings`` and compares them
with the query embedding. When the pgvector extension is installed the
similarity is computed in SQL with the pgvector distance operator; otherwise
cosine similarity is computed in Python over the same stored vectors.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .embeddings import Embedder, get_embedder, resolve_model_name
from .extraction import (
    DEFAULT_MODEL,
    EXTRACTION_VERSION,
    SKILL_ALIASES,
    _normalize_key,
)
from .models import ExtractionSkill, JobPosting, PassageEmbedding, PostingExtraction
from .report import ReportFilters, iso_utc

SEARCH_MODES = ("hybrid", "keyword", "semantic")
SEMANTIC_SNIPPET_CHARS = 420

_SCOPE_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "for", "with", "in", "on", "to",
        "via", "using", "from", "by", "at", "as", "is", "are", "be", "we",
        "you", "your", "our", "this", "that", "will", "can", "have", "has",
        "who", "what", "which", "how", "do", "does", "it", "its", "they",
        "their", "them", "not", "but", "if", "into", "about", "than", "then",
        "also", "more", "most", "such", "all", "any", "each", "other",
        # Question and reporting words that carry no retrieval signal.
        "many", "much", "posting", "postings", "job", "jobs", "role", "roles",
        "require", "requires", "required", "requirement", "requirements",
        "mention", "mentions", "mentioning", "skill", "skills", "common",
        "commonest", "frequently", "frequent", "top", "list", "show", "find",
        "search", "compare", "trend", "trends", "over", "time", "change",
        "changes", "share", "shares", "percent", "percentage", "across",
        "collected", "sample", "samples", "employers", "company", "companies",
        "should", "learn", "next", "given", "my", "i", "me",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")


def _query_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((query or "").lower()):
        token = raw.strip("._-").rstrip(".")
        if token:
            tokens.append(token)
    return tokens


def extract_query_terms(query: str) -> list[str]:
    """Content terms of a query: normalized tokens minus stop/question words."""
    terms: list[str] = []
    for token in _query_tokens(query):
        if token in _SCOPE_WORDS or len(token) < 2:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _alias_expansions(tokens: Sequence[str]) -> list[str]:
    """Aliases sharing a canonical name with skill aliases present in the tokens."""
    joined = f" {' '.join(tokens)} "
    found: list[str] = []
    for alias_key, display_name in SKILL_ALIASES.items():
        alias_tokens = _normalize_key(alias_key).split()
        if not alias_tokens or f" {' '.join(alias_tokens)} " not in joined:
            continue
        for other_key, other_display in SKILL_ALIASES.items():
            if other_display != display_name:
                continue
            other_tokens = _normalize_key(other_key).split()
            if not other_tokens or all(token in tokens for token in other_tokens):
                continue
            expression = " ".join(other_tokens)
            if expression not in found:
                found.append(expression)
    return found


def expand_search_terms(query: str) -> list[str]:
    """Content terms plus skill alias expansions (for example rag -> RAG terms)."""
    tokens = _query_tokens(query)
    terms = extract_query_terms(query)
    for expansion in _alias_expansions(tokens):
        parts = expansion.split()
        if parts and parts not in [t.split() for t in terms]:
            terms.append(" ".join(parts))
    return terms


def _build_tsquery_text(terms: Sequence[str]) -> str:
    quoted: list[str] = []
    for term in terms:
        safe = term.replace('"', " ").strip()
        if safe and f'"{safe}"' not in quoted:
            quoted.append(f'"{safe}"')
    return " OR ".join(quoted)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _scope_conditions(filters: ReportFilters) -> list[Any]:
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
    if not filters.include_inactive:
        conditions.append(JobPosting.is_active.is_(True))
    return conditions


def pgvector_installed(session: Session) -> bool:
    try:
        return (
            session.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).first()
            is not None
        )
    except SQLAlchemyError:
        return False


@dataclass(frozen=True)
class SearchOptions:
    filters: ReportFilters
    embedding_model: str | None = None
    extraction_version: str = EXTRACTION_VERSION
    model: str = DEFAULT_MODEL
    mode: str = "hybrid"
    limit: int = 10


def detect_query_skills(
    session: Session,
    query: str,
    *,
    extraction_version: str,
    model: str,
) -> dict[str, str]:
    """Extracted skill keys named in the query, with display names."""
    tokens = _query_tokens(query)
    if not tokens:
        return {}
    token_set = set(tokens)
    alias_keys = {
        _normalize_key(alias_key)
        for alias_key in SKILL_ALIASES
        if all(part in token_set for part in _normalize_key(alias_key).split())
    }
    catalog = session.execute(
        select(ExtractionSkill.skill_key, func.min(ExtractionSkill.skill_name))
        .join(
            PostingExtraction,
            PostingExtraction.id == ExtractionSkill.extraction_id,
        )
        .where(
            PostingExtraction.extraction_version == extraction_version,
            PostingExtraction.model == model,
        )
        .group_by(ExtractionSkill.skill_key)
    ).all()
    matched: dict[str, str] = {}
    for skill_key, skill_name in catalog:
        normalized_key = _normalize_key(skill_key)
        key_tokens = normalized_key.split()
        if normalized_key in alias_keys or (
            key_tokens and all(part in token_set for part in key_tokens)
        ):
            matched[_normalize_key(skill_key)] = skill_name
    return matched


def _matched_skills_by_hash(
    session: Session,
    description_hashes: Iterable[str],
    query_skill_keys: dict[str, str],
    *,
    extraction_version: str,
    model: str,
) -> dict[str, list[dict[str, str]]]:
    hashes = list(description_hashes)
    if not hashes or not query_skill_keys:
        return {}
    rows = session.execute(
        select(
            PostingExtraction.description_hash,
            ExtractionSkill.skill_key,
            ExtractionSkill.skill_name,
            ExtractionSkill.requirement,
        )
        .join(ExtractionSkill, ExtractionSkill.extraction_id == PostingExtraction.id)
        .where(
            PostingExtraction.description_hash.in_(hashes),
            PostingExtraction.extraction_version == extraction_version,
            PostingExtraction.model == model,
        )
    ).all()
    matched: dict[str, list[dict[str, str]]] = {}
    for description_hash, skill_key, skill_name, requirement in rows:
        if _normalize_key(skill_key) in query_skill_keys:
            matched.setdefault(description_hash, []).append(
                {"skill_name": skill_name, "requirement": requirement}
            )
    for items in matched.values():
        items.sort(key=lambda item: (item["requirement"] != "required", item["skill_name"]))
    return matched


def _load_postings(
    session: Session, posting_ids: Iterable[int]
) -> dict[int, JobPosting]:
    ids = list(posting_ids)
    if not ids:
        return {}
    rows = session.scalars(select(JobPosting).where(JobPosting.id.in_(ids))).all()
    return {posting.id: posting for posting in rows}


def _keyword_candidates(
    session: Session,
    query: str,
    scope: list[Any],
    *,
    candidate_limit: int,
    query_skill_keys: dict[str, str],
    options: SearchOptions,
) -> dict[int, dict[str, Any]]:
    candidates: dict[int, dict[str, Any]] = {}
    terms = expand_search_terms(query)
    tsquery_text = _build_tsquery_text(terms)
    if tsquery_text:
        document = func.to_tsvector(
            "english",
            func.coalesce(JobPosting.title, "")
            + " "
            + func.coalesce(JobPosting.description_text, ""),
        )
        tsquery = func.websearch_to_tsquery("english", tsquery_text)
        rank = func.ts_rank_cd(document, tsquery)
        stmt = (
            select(JobPosting.id, rank.label("rank"))
            .where(*scope)
            .where(document.op("@@")(tsquery))
            .order_by(rank.desc(), JobPosting.id)
            .limit(candidate_limit)
        )
        rows = session.execute(stmt).all()
        if rows:
            top_rank = max(float(row.rank or 0.0) for row in rows) or 1.0
            for row in rows:
                candidates[row.id] = {
                    "keyword_score": max(0.0, float(row.rank or 0.0)) / top_rank,
                    "keyword_source": "full_text",
                }
        if not rows:
            # Fallback for queries PostgreSQL stemming cannot match: substring OR.
            conditions = [
                JobPosting.title.ilike(f"%{_escape_like(term)}%", escape="\\")
                | JobPosting.description_text.ilike(
                    f"%{_escape_like(term)}%", escape="\\"
                )
                for term in terms
            ]
            if conditions:
                combined = conditions[0]
                for condition in conditions[1:]:
                    combined = combined | condition
                stmt = (
                    select(JobPosting.id, JobPosting.title, JobPosting.description_text)
                    .where(*scope)
                    .where(combined)
                    .order_by(JobPosting.id)
                    .limit(candidate_limit)
                )
                for row in session.execute(stmt).all():
                    haystack = f"{row.title or ''} {row.description_text or ''}".lower()
                    hits = sum(haystack.count(term.lower()) for term in terms)
                    candidates[row.id] = {
                        "keyword_score": min(1.0, hits / (len(terms) + 1)),
                        "keyword_source": "substring",
                    }

    # Postings whose extracted skills match the query even if the wording differs.
    if query_skill_keys:
        rows = session.execute(
            select(JobPosting.id, JobPosting.description_hash)
            .join(
                PostingExtraction,
                PostingExtraction.description_hash == JobPosting.description_hash,
            )
            .join(
                ExtractionSkill,
                ExtractionSkill.extraction_id == PostingExtraction.id,
            )
            .where(*scope)
            .where(
                PostingExtraction.extraction_version == options.extraction_version,
                PostingExtraction.model == options.model,
                ExtractionSkill.skill_key.in_(list(query_skill_keys)),
            )
            .distinct()
            .order_by(JobPosting.id)
            .limit(candidate_limit)
        ).all()
        for row in rows:
            entry = candidates.setdefault(
                row.id, {"keyword_score": 0.0, "keyword_source": "skill"}
            )
            entry["keyword_score"] = max(entry["keyword_score"], 0.5)
            if entry["keyword_score"] == 0.5:
                entry["keyword_source"] = "skill"
    return candidates


def _semantic_candidates(
    session: Session,
    query: str,
    scope: list[Any],
    *,
    embedder: Embedder,
    candidate_limit: int,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Semantic matches keyed by posting id plus a status block."""
    model_name = embedder.model_name
    scope_description_count = int(
        session.scalar(
            select(func.count(func.distinct(JobPosting.description_hash)))
            .join(
                PassageEmbedding,
                PassageEmbedding.description_hash == JobPosting.description_hash,
            )
            .where(PassageEmbedding.embedding_model == model_name, *scope)
        )
        or 0
    )
    status: dict[str, Any] = {
        "model": model_name,
        "dim": embedder.dim,
        "embedded_descriptions_in_scope": scope_description_count,
        "pgvector": pgvector_installed(session),
        "available": False,
        "note": None,
    }
    if scope_description_count == 0:
        status["note"] = (
            f"No passage embeddings for model {model_name!r} in this scope; "
            "run `techstack embed` to index descriptions. Keyword search remains available."
        )
        return {}, status

    query_vector = embedder.embed_texts([query])[0]
    if not any(query_vector):
        status["note"] = "Query produced an empty embedding; semantic search skipped."
        return {}, status
    status["available"] = True

    # Prefer SQL/pgvector when the extension is installed; fall back to Python.
    if status["pgvector"]:
        try:
            results = _semantic_via_pgvector(
                session, query_vector, scope, model_name, candidate_limit
            )
            status["computed_with"] = "pgvector"
            return results, status
        except SQLAlchemyError:
            status["pgvector_fallback"] = (
                "pgvector query failed; computed cosine similarity in Python."
            )
    status["computed_with"] = "python"
    results = _semantic_via_python(
        session, query_vector, scope, model_name, candidate_limit
    )
    return results, status


def _semantic_via_pgvector(
    session: Session,
    query_vector: Sequence[float],
    scope: list[Any],
    model_name: str,
    candidate_limit: int,
) -> dict[int, dict[str, Any]]:
    # The raw SQL path needs scope conditions rendered with named parameters.
    clauses = ["pe.embedding_model = :embedding_model"]
    params: dict[str, Any] = {
        "embedding_model": model_name,
        "qvec": "[" + ",".join(f"{value:.8f}" for value in query_vector) + "]",
        "candidate_limit": candidate_limit,
    }
    # Rebuild scope from the ORM conditions' compiled SQL is brittle; instead
    # pass the allowed posting ids selected by the ORM in the same transaction.
    scope_ids = [
        row[0]
        for row in session.execute(
            select(JobPosting.id).where(*scope).limit(200000)
        ).all()
    ]
    if not scope_ids:
        return {}
    clauses.append("jp.id = ANY(:scope_ids)")
    params["scope_ids"] = scope_ids
    sql = text(
        "SELECT pe.description_hash, pe.passage_index, pe.passage_text, "
        "jp.id AS posting_id, "
        "1 - (pe.embedding::vector <=> CAST(CAST(:qvec AS text) AS vector)) "
        "AS similarity "
        "FROM passage_embeddings pe "
        "JOIN job_postings jp ON jp.description_hash = pe.description_hash "
        "WHERE " + " AND ".join(clauses) + " "
        "ORDER BY pe.embedding::vector <=> CAST(CAST(:qvec AS text) AS vector) "
        "LIMIT :candidate_limit"
    )
    with session.begin_nested():
        rows = session.execute(sql, params).all()
    results: dict[int, dict[str, Any]] = {}
    for row in rows:
        similarity = float(row.similarity or 0.0)
        current = results.get(row.posting_id)
        if current is None or similarity > current["semantic_score"]:
            results[row.posting_id] = {
                "semantic_score": similarity,
                "passage_index": row.passage_index,
                "passage_text": row.passage_text,
            }
    return results


def _semantic_via_python(
    session: Session,
    query_vector: Sequence[float],
    scope: list[Any],
    model_name: str,
    candidate_limit: int,
) -> dict[int, dict[str, Any]]:
    scope_rows = session.execute(
        select(JobPosting.id, JobPosting.description_hash).where(*scope)
    ).all()
    if not scope_rows:
        return {}
    hash_to_postings: dict[str, list[int]] = {}
    for posting_id, description_hash in scope_rows:
        hash_to_postings.setdefault(description_hash, []).append(posting_id)

    rows = session.execute(
        select(
            PassageEmbedding.description_hash,
            PassageEmbedding.passage_index,
            PassageEmbedding.passage_text,
            PassageEmbedding.embedding,
        ).where(
            PassageEmbedding.embedding_model == model_name,
            PassageEmbedding.description_hash.in_(list(hash_to_postings)),
        )
    ).all()

    best_by_hash: dict[str, tuple[float, int, str]] = {}
    try:
        import numpy as np

        if rows:
            matrix = np.asarray([row.embedding for row in rows], dtype=np.float64)
            query = np.asarray(query_vector, dtype=np.float64)
            query_norm = float(np.linalg.norm(query)) or 1.0
            norms = np.linalg.norm(matrix, axis=1)
            norms[norms == 0] = 1.0
            similarities = (matrix @ query) / (norms * query_norm)
            for row, similarity in zip(rows, similarities.tolist()):
                current = best_by_hash.get(row.description_hash)
                if current is None or similarity > current[0]:
                    best_by_hash[row.description_hash] = (
                        similarity,
                        row.passage_index,
                        row.passage_text,
                    )
    except ImportError:  # pragma: no cover - numpy is a project dependency
        query_norm = math.sqrt(sum(v * v for v in query_vector)) or 1.0
        for row in rows:
            embedding = row.embedding
            norm = math.sqrt(sum(v * v for v in embedding)) or 1.0
            similarity = sum(a * b for a, b in zip(embedding, query_vector)) / (
                norm * query_norm
            )
            current = best_by_hash.get(row.description_hash)
            if current is None or similarity > current[0]:
                best_by_hash[row.description_hash] = (
                    similarity,
                    row.passage_index,
                    row.passage_text,
                )

    ranked_hashes = sorted(
        best_by_hash.items(), key=lambda item: (-item[1][0], item[0])
    )[:candidate_limit]
    results: dict[int, dict[str, Any]] = {}
    for description_hash, (similarity, passage_index, passage_text) in ranked_hashes:
        for posting_id in hash_to_postings.get(description_hash, []):
            results[posting_id] = {
                "semantic_score": float(similarity),
                "passage_index": passage_index,
                "passage_text": passage_text,
            }
    return results


def _snippet(passage_text: str) -> str:
    cleaned = " ".join((passage_text or "").split())
    if len(cleaned) <= SEMANTIC_SNIPPET_CHARS:
        return cleaned
    return cleaned[: SEMANTIC_SNIPPET_CHARS - 1].rstrip() + "…"


def _keyword_snippet(text: str, terms: Sequence[str]) -> str | None:
    """Excerpt of the description around the first query term match."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return None
    lowered = cleaned.lower()
    positions = [lowered.find(term.lower()) for term in terms if term]
    positions = [position for position in positions if position >= 0]
    if not positions:
        return None
    position = min(positions)
    start = max(0, position - SEMANTIC_SNIPPET_CHARS // 3)
    end = min(len(cleaned), position + (2 * SEMANTIC_SNIPPET_CHARS) // 3)
    snippet = cleaned[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(cleaned):
        snippet = snippet + "…"
    return snippet


def search_postings(
    session: Session,
    query: str,
    *,
    options: SearchOptions,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    if options.mode not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
    if options.filters.role_title_regex:
        try:
            re.compile(options.filters.role_title_regex)
        except re.error as exc:
            raise ValueError(f"invalid role title regex: {exc}") from exc
    if options.limit <= 0:
        raise ValueError("limit must be greater than zero")
    query = (query or "").strip()
    scope = _scope_conditions(options.filters)
    candidate_limit = max(options.limit * 5, 50)

    postings_in_scope = int(
        session.scalar(select(func.count(JobPosting.id)).where(*scope)) or 0
    )
    postings_with_extraction = int(
        session.scalar(
            select(func.count(func.distinct(JobPosting.id)))
            .join(
                PostingExtraction,
                PostingExtraction.description_hash == JobPosting.description_hash,
            )
            .where(
                PostingExtraction.extraction_version == options.extraction_version,
                PostingExtraction.model == options.model,
                *scope,
            )
        )
        or 0
    )
    coverage_model = options.embedding_model or resolve_model_name(None, None)
    embedded_in_scope = int(
        session.scalar(
            select(func.count(func.distinct(PassageEmbedding.description_hash)))
            .join(
                JobPosting,
                JobPosting.description_hash == PassageEmbedding.description_hash,
            )
            .where(PassageEmbedding.embedding_model == coverage_model, *scope)
        )
        or 0
    )

    keyword: dict[int, dict[str, Any]] = {}
    semantic: dict[int, dict[str, Any]] = {}
    semantic_status: dict[str, Any] = {
        "model": options.embedding_model,
        "available": False,
        "note": "Semantic search was not requested.",
        "embedded_descriptions_in_scope": 0,
        "pgvector": pgvector_installed(session),
    }
    notes: list[str] = []

    query_skill_keys = detect_query_skills(
        session,
        query,
        extraction_version=options.extraction_version,
        model=options.model,
    )
    if query and options.mode in ("hybrid", "keyword"):
        keyword = _keyword_candidates(
            session,
            query,
            scope,
            candidate_limit=candidate_limit,
            query_skill_keys=query_skill_keys,
            options=options,
        )
    if query and options.mode in ("hybrid", "semantic"):
        if embedder is None:
            embedder = get_embedder(model=options.embedding_model)
        semantic, semantic_status = _semantic_candidates(
            session,
            query,
            scope,
            embedder=embedder,
            candidate_limit=candidate_limit,
        )
        if semantic_status.get("note"):
            notes.append(semantic_status["note"])
        if semantic_status.get("pgvector_fallback"):
            notes.append(semantic_status["pgvector_fallback"])
    elif options.mode == "semantic" and not query:
        notes.append("Enter a query to run semantic search.")

    query_terms = expand_search_terms(query) if query else []
    candidate_ids = set(keyword) | set(semantic)
    postings = _load_postings(session, candidate_ids)
    matched_skills = _matched_skills_by_hash(
        session,
        {posting.description_hash for posting in postings.values()},
        query_skill_keys,
        extraction_version=options.extraction_version,
        model=options.model,
    )

    use_keyword = options.mode in ("hybrid", "keyword")
    use_semantic = options.mode in ("hybrid", "semantic") and semantic_status.get(
        "available", False
    ) and options.mode != "keyword"
    # Semantic scores are cosines; negative similarity adds no evidence.
    semantic_available = bool(semantic_status.get("available"))

    rows: list[dict[str, Any]] = []
    for posting_id in candidate_ids:
        posting = postings.get(posting_id)
        if posting is None:
            continue
        kw_entry = keyword.get(posting_id)
        sem_entry = semantic.get(posting_id)
        kw_score = float(kw_entry["keyword_score"]) if (kw_entry and use_keyword) else None
        sem_score = (
            float(sem_entry["semantic_score"])
            if (sem_entry and use_semantic)
            else None
        )
        if options.mode == "keyword":
            score = kw_score or 0.0
        elif options.mode == "semantic":
            score = max(0.0, sem_score or 0.0)
        else:
            kw_part = kw_score if kw_score is not None else 0.0
            sem_part = max(0.0, sem_score) if (sem_score is not None and semantic_available) else None
            if sem_part is None:
                score = kw_part
            else:
                score = 0.5 * kw_part + 0.5 * sem_part
        matched = matched_skills.get(posting.description_hash, [])
        if sem_entry and use_semantic:
            matched_passage: dict[str, Any] | None = {
                "passage_index": sem_entry["passage_index"],
                "text": _snippet(sem_entry["passage_text"]),
                "source": "passage",
            }
        elif kw_entry and use_keyword:
            snippet = _keyword_snippet(posting.description_text, query_terms)
            matched_passage = (
                {"passage_index": None, "text": snippet, "source": "keyword"}
                if snippet
                else None
            )
        else:
            matched_passage = None
        rows.append(
            {
                "posting_id": posting.id,
                "company": posting.company,
                "title": posting.title,
                "location": posting.location,
                "url": posting.url,
                "is_active": posting.is_active,
                "first_observed_at": iso_utc(posting.first_observed_at),
                "score": round(score, 4),
                "keyword_score": round(kw_score, 4) if kw_score is not None else None,
                "semantic_score": round(sem_score, 4) if sem_score is not None else None,
                "keyword_source": kw_entry["keyword_source"] if kw_entry else None,
                "match_types": [
                    name
                    for name, present in (
                        ("keyword", kw_score is not None),
                        ("semantic", sem_score is not None),
                    )
                    if present
                ],
                "matched_passage": matched_passage,
                "matched_skills": matched,
            }
        )
    rows.sort(
        key=lambda row: (
            -row["score"],
            -(row["keyword_score"] or 0.0),
            row["posting_id"],
        )
    )
    results = rows[: options.limit]

    modes_used: list[str] = []
    if options.mode == "keyword" and keyword:
        modes_used.append("keyword")
    elif options.mode == "semantic" and semantic:
        modes_used.append("semantic")
    elif options.mode == "hybrid":
        if keyword:
            modes_used.append("keyword")
        if semantic:
            modes_used.append("semantic")
    if options.mode == "keyword" and query and not keyword:
        modes_used.append("keyword")
    if options.mode == "semantic" and query and not semantic and semantic_available:
        modes_used.append("semantic")

    return {
        "query": query,
        "mode": options.mode,
        "modes_used": modes_used,
        "notes": notes,
        "filters": {
            "location": (options.filters.location or "").strip() or None,
            "role_title_regex": options.filters.role_title_regex or None,
            "include_inactive": options.filters.include_inactive,
            "companies": list(options.filters.companies),
        },
        "coverage": {
            "postings_in_scope": postings_in_scope,
            "postings_with_extraction": postings_with_extraction,
            "embedded_descriptions_in_scope": (
                semantic_status.get("embedded_descriptions_in_scope")
                if semantic_status.get("available")
                or semantic_status.get("embedded_descriptions_in_scope")
                else embedded_in_scope
            ),
            "embedding_model": semantic_status.get("model") or coverage_model,
            "embedding_dim": semantic_status.get("dim"),
            "pgvector": semantic_status.get("pgvector"),
            "computed_with": semantic_status.get("computed_with"),
        },
        "semantic": semantic_status,
        "missing_skills_note": (
            "A skill missing from a posting means the extractor did not report "
            "it; it does not mean the posting does not mention it."
        ),
        "query_skills": sorted(query_skill_keys.values()),
        "results": results,
        "total_candidates": len(candidate_ids),
    }


def render_search_text(result: dict[str, Any]) -> str:
    lines = [
        f"Search: {result['query']!r} (mode {result['mode']}, used "
        f"{', '.join(result['modes_used']) or 'none'})"
    ]
    coverage = result["coverage"]
    lines.append(
        f"  Scope: {coverage['postings_in_scope']} postings; "
        f"{coverage['postings_with_extraction']} with extractions; "
        f"{coverage['embedded_descriptions_in_scope']} descriptions embedded "
        f"({coverage['embedding_model'] or 'no model'})"
    )
    if result.get("query_skills"):
        lines.append(f"  Skills named in query: {', '.join(result['query_skills'])}")
    for note in result["notes"]:
        lines.append(f"  Note: {note}")
    if not result["results"]:
        lines.append("  No matching postings.")
    for index, row in enumerate(result["results"], start=1):
        lines.append(
            f"  {index}. [{row['posting_id']}] {row['company']} - {row['title']} "
            f"({row['location'] or 'location not stated'}) score {row['score']:.2f} "
            f"[{', '.join(row['match_types']) or 'no match type'}]"
        )
        lines.append(f"     {row['url']}")
        if row["matched_skills"]:
            skills = ", ".join(
                f"{item['skill_name']} ({item['requirement']})"
                for item in row["matched_skills"]
            )
            lines.append(f"     Matched skills: {skills}")
        if row["matched_passage"]:
            lines.append(f"     Passage: {row['matched_passage']['text']}")
    return "\n".join(lines)

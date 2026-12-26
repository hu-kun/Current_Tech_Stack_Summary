"""Evaluate retrieval (and optional answer citations) against known postings.

A question file lists questions and the postings judged relevant for each.
Questions without ``relevant_postings`` are reported as unlabeled and do not
affect metrics, so the prepared 20-question file can be filled in as postings
become available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from .extraction import DEFAULT_MODEL, EXTRACTION_VERSION
from .models import JobPosting
from .questions import QuestionOptions, answer_question
from .report import ReportFilters
from .retrieval import SearchOptions, search_postings

DEFAULT_QUESTIONS_PATH = "evaluation/search_questions.yaml"


class SearchEvalError(ValueError):
    """Raised when the search-evaluation question file is invalid."""


def load_search_questions(path: str | Path) -> list[dict[str, Any]]:
    questions_path = Path(path)
    try:
        raw = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SearchEvalError(f"cannot read questions file {questions_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise SearchEvalError(f"invalid YAML in {questions_path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise SearchEvalError(f"{questions_path} must contain a 'questions' list")
    questions: list[dict[str, Any]] = []
    for index, item in enumerate(raw["questions"]):
        if not isinstance(item, dict):
            raise SearchEvalError(f"questions[{index}] must be a mapping")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise SearchEvalError(f"questions[{index}] is missing a string 'question'")
        relevant = item.get("relevant_postings", [])
        if relevant is None:
            relevant = []
        if not isinstance(relevant, list):
            raise SearchEvalError(f"questions[{index}].relevant_postings must be a list")
        for rel_index, ref in enumerate(relevant):
            if not isinstance(ref, dict):
                raise SearchEvalError(
                    f"questions[{index}].relevant_postings[{rel_index}] must be a mapping"
                )
            has_id = bool(str(ref.get("source") or "").strip()) and bool(
                str(ref.get("source_posting_id") or "").strip()
            )
            has_url = bool(str(ref.get("url") or "").strip())
            if not has_id and not has_url:
                raise SearchEvalError(
                    f"questions[{index}].relevant_postings[{rel_index}] needs "
                    "'source' and 'source_posting_id', or 'url'"
                )
        questions.append(item)
    return questions


def _resolve_relevant_ids(
    session: Session, relevant: Sequence[dict[str, Any]]
) -> tuple[set[int], list[dict[str, Any]]]:
    found: set[int] = set()
    missing: list[dict[str, Any]] = []
    for ref in relevant:
        posting = None
        if ref.get("source") and ref.get("source_posting_id"):
            posting = session.scalars(
                select(JobPosting)
                .where(
                    JobPosting.source == str(ref["source"]),
                    JobPosting.source_posting_id == str(ref["source_posting_id"]),
                )
                .order_by(JobPosting.id.desc())
                .limit(1)
            ).first()
        if posting is None and ref.get("url"):
            posting = session.scalars(
                select(JobPosting)
                .where(JobPosting.url == str(ref["url"]))
                .order_by(JobPosting.id.desc())
                .limit(1)
            ).first()
        if posting is None:
            missing.append(ref)
        else:
            found.add(posting.id)
    return found, missing


def evaluate_search(
    session: Session,
    *,
    questions: Sequence[dict[str, Any]],
    filters: ReportFilters,
    k: int = 5,
    mode: str = "hybrid",
    extraction_version: str = EXTRACTION_VERSION,
    model: str = DEFAULT_MODEL,
    embedding_model: str | None = None,
    embedder: Any = None,
    check_answers: bool = False,
    configured_boards: Sequence[Any] = (),
) -> dict[str, Any]:
    if k <= 0:
        raise ValueError("k must be greater than zero")
    results: list[dict[str, Any]] = []
    labeled = 0
    unlabeled = 0
    unresolved = 0
    hits = 0
    recall_sum = 0.0
    rr_sum = 0.0
    answer_checked = 0
    answer_supported = 0

    for index, item in enumerate(questions, start=1):
        question_id = str(item.get("id") or f"q{index:02d}")
        question = item["question"]
        query = str(item.get("query") or question)
        question_mode = str(item.get("mode") or mode)
        relevant_refs = item.get("relevant_postings") or []
        entry: dict[str, Any] = {
            "id": question_id,
            "question": question,
            "query": query,
            "mode": question_mode,
        }
        if not relevant_refs:
            entry["status"] = "unlabeled"
            unlabeled += 1
            results.append(entry)
            continue
        relevant_ids, missing_refs = _resolve_relevant_ids(session, relevant_refs)
        if not relevant_ids:
            entry["status"] = "no_relevant_postings_found"
            entry["missing_relevant"] = missing_refs
            unresolved += 1
            results.append(entry)
            continue

        search = search_postings(
            session,
            query,
            options=SearchOptions(
                filters=filters,
                embedding_model=embedding_model,
                extraction_version=extraction_version,
                model=model,
                mode=question_mode,
                limit=k,
            ),
            embedder=embedder,
        )
        retrieved_ids = [row["posting_id"] for row in search["results"]]
        matched_ranks = [
            rank
            for rank, posting_id in enumerate(retrieved_ids, start=1)
            if posting_id in relevant_ids
        ]
        hit = bool(matched_ranks)
        reciprocal_rank = 1.0 / matched_ranks[0] if matched_ranks else 0.0
        recall = len(set(retrieved_ids) & relevant_ids) / len(relevant_ids)

        labeled += 1
        hits += 1 if hit else 0
        recall_sum += recall
        rr_sum += reciprocal_rank

        entry.update(
            {
                "status": "evaluated",
                "relevant_count": len(relevant_ids),
                "missing_relevant": missing_refs,
                "retrieved": [
                    {
                        "posting_id": row["posting_id"],
                        "url": row["url"],
                        "company": row["company"],
                        "title": row["title"],
                    }
                    for row in search["results"]
                ],
                "hit_at_k": hit,
                "recall_at_k": round(recall, 4),
                "reciprocal_rank": round(reciprocal_rank, 4),
                "relevant_found_at_rank": matched_ranks[0] if matched_ranks else None,
            }
        )
        if check_answers:
            answer = answer_question(
                session,
                question,
                configured_boards=configured_boards,
                options=QuestionOptions(
                    filters=filters,
                    extraction_version=extraction_version,
                    model=model,
                    embedding_model=embedding_model,
                    search_limit=k,
                ),
                embedder=embedder,
            )
            # Support is judged against every resolved relevant posting, even
            # ones outside the retrieval top-k (for example postings cited as
            # skill-count examples by the question handler).
            relevant_urls = set(
                session.scalars(
                    select(JobPosting.url).where(JobPosting.id.in_(relevant_ids))
                ).all()
            )
            relevant_urls |= {
                str(ref["url"])
                for ref in item.get("relevant_postings", [])
                if ref.get("url")
            }
            cited_urls = {citation["url"] for citation in answer["citations"]}
            supported = bool(cited_urls & relevant_urls)
            answer_checked += 1
            answer_supported += 1 if supported else 0
            entry["answer"] = {
                "intent": answer["intent"],
                "answer_source": answer["answer_source"],
                "citations": sorted(cited_urls),
                "cites_relevant_posting": supported,
                "insufficient_evidence": answer["insufficient_evidence"],
            }
        results.append(entry)

    report: dict[str, Any] = {
        "k": k,
        "mode": mode,
        "filters": {
            "location": filters.location,
            "role_title_regex": filters.role_title_regex,
            "include_inactive": filters.include_inactive,
            "companies": list(filters.companies),
        },
        "extraction": {"version": extraction_version, "model": model},
        "embedding_model": embedding_model,
        "questions_total": len(questions),
        "labeled_questions": labeled,
        "unlabeled_questions": unlabeled,
        "unresolved_label_questions": unresolved,
        "metrics": {
            "hit_rate_at_k": round(hits / labeled, 4) if labeled else 0.0,
            "mean_recall_at_k": round(recall_sum / labeled, 4) if labeled else 0.0,
            "mrr_at_k": round(rr_sum / labeled, 4) if labeled else 0.0,
        },
        "questions": results,
    }
    if check_answers:
        report["answer_check"] = {
            "checked_questions": answer_checked,
            "supported_citations": answer_supported,
            "citation_support_rate": round(answer_supported / answer_checked, 4)
            if answer_checked
            else 0.0,
        }
    return report


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_search_eval_text(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        f"Search evaluation (k={report['k']}, mode {report['mode']})",
        f"  Questions: {report['questions_total']}; labeled: {report['labeled_questions']}; "
        f"unlabeled: {report['unlabeled_questions']}; unresolved labels: "
        f"{report.get('unresolved_label_questions', 0)}",
    ]
    if report["labeled_questions"] == 0:
        lines.append(
            "  No labeled questions yet: add relevant_postings (source + "
            "source_posting_id, or url) to the question file to measure retrieval."
        )
    else:
        lines.append(
            f"  Hit rate@{report['k']}: {_pct(metrics['hit_rate_at_k'])}; "
            f"mean recall@{report['k']}: {_pct(metrics['mean_recall_at_k'])}; "
            f"MRR@{report['k']}: {metrics['mrr_at_k']:.3f}"
        )
    if "answer_check" in report:
        check = report["answer_check"]
        lines.append(
            f"  Answer citation support: {check['supported_citations']}/"
            f"{check['checked_questions']} "
            f"({_pct(check['citation_support_rate'])})"
        )
    lines.append("")
    lines.append("Per question")
    for item in report["questions"]:
        if item["status"] == "unlabeled":
            lines.append(f"  [{item['id']}] unlabeled: {item['question']}")
        elif item["status"] == "no_relevant_postings_found":
            lines.append(
                f"  [{item['id']}] no labeled relevant postings found in the database: "
                f"{item['question']}"
            )
        else:
            rank = item["relevant_found_at_rank"]
            found = f"first relevant at rank {rank}" if rank else "no relevant posting in top results"
            lines.append(
                f"  [{item['id']}] hit={item['hit_at_k']} recall={item['recall_at_k']:.2f} "
                f"rr={item['reciprocal_rank']:.2f} ({found}): {item['question']}"
            )
            if item.get("answer"):
                lines.append(
                    f"      answer cites relevant posting: "
                    f"{item['answer']['cites_relevant_posting']}"
                )
    return "\n".join(lines)

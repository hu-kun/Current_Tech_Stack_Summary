"""Question handler: chooses analysis tools, then answers with evidence.

The handler routes a question to a small set of tools:

- skill counts from the deduplicated skill report (SQL-backed counts/shares);
- first-observed-period trends for skills;
- hybrid posting search for supporting passages and source links.

The deterministic answer is built from tool output. When a DeepSeek answer
client is supplied (``--llm``), it summarizes the same evidence and is
instructed to cite postings and admit insufficient coverage; otherwise no
model call is made. If the available evidence cannot support an answer, the
handler says so and shows the coverage.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import httpx
from sqlalchemy.orm import Session

from .config import BoardConfig
from .extraction import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    EXTRACTION_VERSION,
    RETRYABLE_FINISH_REASONS,
    RETRYABLE_STATUS_CODES,
    normalize_skill,
)
from .report import ReportFilters
from .retrieval import (
    SearchOptions,
    detect_query_skills,
    extract_query_terms,
    search_postings,
)
from .skills import SkillReportOptions, build_skill_report

_TREND_RE = re.compile(
    r"\b(trend|trends|over time|change[sd]?|increas\w*|decreas\w*|grow\w*|"
    r"declin\w*|history|by month|by week|month over month|period)\b",
    re.IGNORECASE,
)
_COUNT_RE = re.compile(
    r"\b(how many|what skills|which skills|most common|top|share|percentage|"
    r"percent|require[sd]?|requested|demand|mentioned|common)\b",
    re.IGNORECASE,
)

ANSWER_SYSTEM_PROMPT = (
    "You answer questions about a collection of job postings using ONLY the "
    "evidence provided. Use the computed counts and shares exactly as given "
    "and do not invent numbers. Cite supporting postings with their [n] "
    "marker and URL. If the evidence is insufficient or coverage is partial, "
    "say so and state the sample size and extraction coverage. Keep the "
    "answer under 150 words."
)


class QuestionError(RuntimeError):
    """Raised when a question cannot be processed."""


@dataclass(frozen=True)
class QuestionOptions:
    filters: ReportFilters
    extraction_version: str = EXTRACTION_VERSION
    model: str = DEFAULT_MODEL
    embedding_model: str | None = None
    search_limit: int = 5
    top_n: int = 5


class AnswerSynthesizer(Protocol):
    model_name: str

    def answer(self, question: str, evidence_text: str) -> str: ...


class DeepSeekAnswerClient:
    """Call DeepSeek chat completions to summarize retrieved evidence."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 90.0,
        max_attempts: int = 3,
        backoff_seconds: float = 1.0,
        max_tokens: int = 800,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(DEFAULT_API_KEY_ENV)
        if not key:
            raise QuestionError(
                f"{DEFAULT_API_KEY_ENV} is not set; omit --llm or set the key"
            )
        self.model_name = model
        self._max_attempts = max(1, max_attempts)
        self._backoff_seconds = backoff_seconds
        self._max_tokens = max_tokens
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> DeepSeekAnswerClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def answer(self, question: str, evidence_text: str) -> str:
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nEvidence:\n{evidence_text}",
                },
            ],
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": self._max_tokens,
        }
        last_error: QuestionError | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.post("/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = QuestionError(
                    f"DeepSeek request failed: {exc.__class__.__name__}: {exc}"
                )
            else:
                status = response.status_code
                if status == 200:
                    try:
                        payload = response.json()
                        choice = payload["choices"][0]
                        content = choice["message"]["content"]
                        finish_reason = choice.get("finish_reason")
                    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                        raise QuestionError(
                            f"unexpected DeepSeek response: {exc.__class__.__name__}"
                        ) from exc
                    if finish_reason == "length":
                        raise QuestionError(
                            "DeepSeek answer was truncated (finish_reason=length)"
                        )
                    if finish_reason in ("content_filter", "tool_calls"):
                        raise QuestionError(
                            f"DeepSeek answer stopped (finish_reason={finish_reason})"
                        )
                    if finish_reason in RETRYABLE_FINISH_REASONS or not isinstance(
                        content, str
                    ) or not content.strip():
                        last_error = QuestionError(
                            f"DeepSeek returned unusable content (finish_reason={finish_reason})"
                        )
                    elif finish_reason not in (None, "stop"):
                        raise QuestionError(
                            f"DeepSeek answer incomplete (finish_reason={finish_reason})"
                        )
                    else:
                        return content.strip()
                elif status in RETRYABLE_STATUS_CODES:
                    last_error = QuestionError(f"DeepSeek returned HTTP {status}")
                else:
                    detail = response.text.strip()[:200]
                    suffix = f": {detail}" if detail else ""
                    raise QuestionError(f"DeepSeek returned HTTP {status}{suffix}")
            if attempt < self._max_attempts:
                self._sleep(self._backoff_seconds * (2 ** (attempt - 1)))
        assert last_error is not None
        raise last_error


def classify_intent(question: str, named_skills: dict[str, str]) -> str:
    if _TREND_RE.search(question):
        return "trend"
    if _COUNT_RE.search(question) or named_skills:
        return "skill_counts"
    return "posting_search"


def _citation_from_posting(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "posting_id": row.get("posting_id"),
        "company": row.get("company"),
        "title": row.get("title"),
        "location": row.get("location"),
        "url": row.get("url"),
    }


def _dedupe_citations(citations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in citations:
        url = item.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append(item)
    return unique


def _build_evidence_text(
    question: str,
    *,
    skill_rows: Sequence[dict[str, Any]],
    denominator: int,
    extracted: int,
    missing: int,
    trend_rows: Sequence[dict[str, Any]],
    trend_periods: Sequence[dict[str, Any]],
    search_results: Sequence[dict[str, Any]],
) -> str:
    lines = [
        f"Question: {question}",
        f"Coverage: {denominator} comparable postings in scope; {extracted} with "
        f"extracted skills; {missing} missing (counted as not mentioning a skill).",
        "",
        "Computed skill counts (required / preferred out of the denominator):",
    ]
    if skill_rows:
        for row in skill_rows:
            lines.append(
                f"- {row['skill_name']}: required in {row['required_count']}/{denominator} "
                f"({row['required_share'] * 100:.1f}%), preferred in "
                f"{row['preferred_count']}/{denominator} "
                f"({row['preferred_share'] * 100:.1f}%)."
            )
    else:
        lines.append("- (no matching skill counts)")
    if trend_rows:
        lines.append("")
        lines.append("Computed first-observed-period trend:")
        for item in trend_rows:
            lines.append(
                f"- {item['period']}: {item['skill_name']} required in "
                f"{item['required_count']}/{item['postings']} "
                f"({item['required_share'] * 100:.1f}%)."
            )
        if len(trend_periods) <= 1:
            lines.append(
                "- Only one observed period exists; collection history began when "
                "the service started observing boards, so no change over time can "
                "be measured yet."
            )
        for period in trend_periods:
            if period.get("sparse_coverage") or period.get("collection_failures"):
                lines.append(
                    f"- Period {period['period']} flags: sparse_coverage="
                    f"{period['sparse_coverage']}, collection_failures="
                    f"{period['collection_failures']}."
                )
    lines.append("")
    lines.append("Retrieved posting evidence:")
    if not search_results:
        lines.append("- (no matching postings)")
    for index, row in enumerate(search_results, start=1):
        lines.append(
            f"[{index}] {row['company']} - {row['title']} "
            f"({row['location'] or 'location not stated'}) {row['url']}"
        )
        if row.get("matched_skills"):
            skills = ", ".join(
                f"{item['skill_name']} ({item['requirement']})"
                for item in row["matched_skills"]
            )
            lines.append(f"    Extracted skills matched: {skills}")
        if row.get("matched_passage"):
            lines.append(f"    Passage: {row['matched_passage']['text']}")
    return "\n".join(lines)


def answer_question(
    session: Session,
    question: str,
    *,
    configured_boards: Sequence[BoardConfig],
    options: QuestionOptions,
    embedder: Any = None,
    synthesizer: AnswerSynthesizer | None = None,
) -> dict[str, Any]:
    question = (question or "").strip()
    if not question:
        raise ValueError("question cannot be empty")
    if options.search_limit <= 0:
        raise ValueError("search_limit must be greater than zero")

    report = build_skill_report(
        session,
        configured_boards=configured_boards,
        options=SkillReportOptions(
            filters=options.filters,
            extraction_version=options.extraction_version,
            model=options.model,
            top_n=0,
        ),
        generated_at=None,
    )
    sample = report["sample"]
    denominator = report["denominator"]["postings"]
    extracted = sample["extracted_postings"]
    missing = sample["missing_extractions"]
    observation = sample["observation_period"]

    named = detect_query_skills(
        session,
        question,
        extraction_version=options.extraction_version,
        model=options.model,
    )
    intent = classify_intent(question, named)
    if not named and intent in ("skill_counts", "trend"):
        # A single content term outside the extracted catalog (for example a
        # skill the sample never reports) is treated as the requested skill so
        # the answer can say it was not found instead of listing top skills.
        remaining_terms = extract_query_terms(question)
        if len(remaining_terms) == 1:
            term = remaining_terms[0]
            raw_word = next(
                (
                    match.group(0)
                    for match in re.finditer(r"[A-Za-z0-9][A-Za-z0-9+#._-]*", question)
                    if match.group(0).lower().rstrip(".") == term
                ),
                term,
            )
            key, _ = normalize_skill(raw_word)
            if key:
                named = {key: raw_word}
    all_rows = {row["skill_key"]: row for row in report["skills"]}
    target_keys: list[str] = list(named.keys())
    if not target_keys:
        target_keys = [row["skill_key"] for row in report["skills"][: options.top_n]]

    skill_rows = [all_rows[key] for key in target_keys if key in all_rows]
    zero_rows = [
        {
            "skill_key": key,
            "skill_name": display,
            "required_count": 0,
            "preferred_count": 0,
            "any_count": 0,
            "required_share": 0.0,
            "preferred_share": 0.0,
            "any_share": 0.0,
            "required_examples": [],
            "preferred_examples": [],
        }
        for key, display in named.items()
        if key not in all_rows
    ]
    skill_rows = zero_rows + skill_rows

    # Trend rows for the target skills from first-observed periods.
    trend_periods = report["trend"]["periods"]
    trend_rows: list[dict[str, Any]] = []
    if intent == "trend":
        for period in trend_periods:
            period_skills = {row["skill_key"]: row for row in period["skills"]}
            for key in target_keys:
                row = period_skills.get(key)
                if row is None:
                    continue
                trend_rows.append(
                    {
                        "period": period["period"],
                        "skill_key": row["skill_key"],
                        "skill_name": row["skill_name"],
                        "required_count": row["required_count"],
                        "preferred_count": row["preferred_count"],
                        "postings": period["postings"],
                        "required_share": row["required_share"],
                    }
                )

    search = search_postings(
        session,
        question,
        options=SearchOptions(
            filters=options.filters,
            embedding_model=options.embedding_model,
            extraction_version=options.extraction_version,
            model=options.model,
            mode="hybrid",
            limit=options.search_limit,
        ),
        embedder=embedder,
    )
    search_results = search["results"]

    # Citations from skill examples and search results.
    example_citations: list[dict[str, Any]] = []
    for row in skill_rows:
        for example in row.get("required_examples", []) + row.get("preferred_examples", []):
            example_citations.append(_citation_from_posting(example))
    search_citations = [
        _citation_from_posting({**row, "location": row.get("location")})
        for row in search_results
    ]
    citations = _dedupe_citations(search_citations + example_citations)[:10]

    insufficient = False
    notes: list[str] = [
        "A skill missing from a posting means the extractor did not report it; "
        "it does not mean the posting does not mention it.",
        "Counts use first_observed_at periods; collection history begins when "
        "the service started observing boards.",
    ]
    if denominator == 0:
        insufficient = True
        notes.append("No postings match the current filters; no evidence is available.")
    elif extracted == 0 and intent in ("skill_counts", "trend"):
        insufficient = True
        notes.append(
            f"{denominator} comparable postings are in scope but none have "
            "extracted skills yet; run `techstack extract` before asking skill "
            "questions."
        )
    if intent in ("skill_counts", "trend") and named and skill_rows:
        if all(row["required_count"] + row["preferred_count"] == 0 for row in skill_rows):
            insufficient = True
            notes.append(
                "No posting in the extracted sample reports "
                + ", ".join(display for display in named.values())
                + " as a required or preferred skill."
            )

    template_answer = _template_answer(
        intent=intent,
        question=question,
        named=named,
        skill_rows=skill_rows,
        denominator=denominator,
        extracted=extracted,
        missing=missing,
        trend_rows=trend_rows,
        trend_periods=trend_periods,
        search_results=search_results,
        search_notes=search["notes"],
        observation=observation,
        insufficient=insufficient,
    )

    evidence_text = _build_evidence_text(
        question,
        skill_rows=skill_rows,
        denominator=denominator,
        extracted=extracted,
        missing=missing,
        trend_rows=trend_rows,
        trend_periods=trend_periods,
        search_results=search_results,
    )
    answer_text = template_answer
    answer_source = "template"
    if synthesizer is not None:
        try:
            synthesized = synthesizer.answer(question, evidence_text)
        except Exception as exc:  # fall back to the grounded template answer
            notes.append(
                f"LLM synthesis failed ({exc.__class__.__name__}: {exc}); "
                "showing the evidence-based template answer."
            )
        else:
            if synthesized and synthesized.strip():
                answer_text = synthesized.strip()
                answer_source = getattr(synthesizer, "model_name", "llm")

    return {
        "question": question,
        "intent": intent,
        "answer": answer_text,
        "template_answer": template_answer,
        "answer_source": answer_source,
        "evidence": {
            "skill_counts": {
                "denominator": denominator,
                "extracted_postings": extracted,
                "missing_extractions": missing,
                "skills": [
                    {
                        "skill_key": row["skill_key"],
                        "skill_name": row["skill_name"],
                        "required_count": row["required_count"],
                        "preferred_count": row["preferred_count"],
                        "required_share": row["required_share"],
                        "preferred_share": row["preferred_share"],
                        "required_examples": row.get("required_examples", []),
                        "preferred_examples": row.get("preferred_examples", []),
                    }
                    for row in skill_rows
                ],
            },
            "trend": {
                "periods": [
                    {
                        "period": period["period"],
                        "postings": period["postings"],
                        "extracted_postings": period["extracted_postings"],
                        "missing_extractions": period["missing_extractions"],
                        "sparse_coverage": period["sparse_coverage"],
                        "collection_failures": period["collection_failures"],
                    }
                    for period in trend_periods
                ],
                "skill_rows": trend_rows,
            },
            "postings": search_results,
        },
        "citations": citations,
        "coverage": {
            "denominator_postings": denominator,
            "extracted_postings": extracted,
            "missing_extractions": missing,
            "observation_period": observation,
            "trend_periods": len(trend_periods),
            "postings_in_scope": search["coverage"]["postings_in_scope"],
            "postings_with_extraction": search["coverage"]["postings_with_extraction"],
            "embedded_descriptions_in_scope": search["coverage"]["embedded_descriptions_in_scope"],
            "semantic_available": search["semantic"].get("available", False),
        },
        "filters": report["filters"],
        "insufficient_evidence": insufficient,
        "notes": notes + list(search["notes"]),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _template_answer(
    *,
    intent: str,
    question: str,
    named: dict[str, str],
    skill_rows: Sequence[dict[str, Any]],
    denominator: int,
    extracted: int,
    missing: int,
    trend_rows: Sequence[dict[str, Any]],
    trend_periods: Sequence[dict[str, Any]],
    search_results: Sequence[dict[str, Any]],
    search_notes: Sequence[str],
    observation: dict[str, str | None],
    insufficient: bool,
) -> str:
    parts: list[str] = []
    if denominator == 0:
        return (
            f"No postings match the current filters, so the collected sample "
            f"has no evidence to answer this question. Observation period: "
            f"{(observation.get('first_observed_at') or '-')[:10]} to "
            f"{(observation.get('last_observed_at') or '-')[:10]}."
        )
    if intent == "trend":
        if extracted == 0:
            parts.append(
                f"{denominator} comparable postings are in scope but none have "
                "extracted skills yet, so no trend can be computed."
            )
        elif not trend_rows:
            parts.append(
                f"No matching skill counts were found in the sample of "
                f"{denominator} comparable postings."
            )
        else:
            by_skill: dict[str, list[dict[str, Any]]] = {}
            for row in trend_rows:
                by_skill.setdefault(row["skill_name"], []).append(row)
            for skill_name, rows in by_skill.items():
                if len(rows) == 1:
                    row = rows[0]
                    parts.append(
                        f"In {row['period']}, {skill_name} appears in a required skill group (including alternatives) in "
                        f"{row['required_count']} of {row['postings']} comparable "
                        f"postings ({_pct(row['required_share'])}); preferred in "
                        f"{row['preferred_count']}."
                    )
                else:
                    pieces = [
                        f"{row['period']}: {row['required_count']}/{row['postings']} "
                        f"({_pct(row['required_share'])})"
                        for row in rows
                    ]
                    parts.append(f"{skill_name} required share — " + "; ".join(pieces) + ".")
            if len(trend_periods) <= 1:
                first = (observation.get("first_observed_at") or "")[:10]
                parts.append(
                    f"Only one period has been observed (first observed {first or 'unknown'}), "
                    "because collection history began when the service started "
                    "observing boards; no change over time can be measured yet."
                )
            for period in trend_periods:
                if period.get("sparse_coverage") or period.get("collection_failures"):
                    parts.append(
                        f"Caution: period {period['period']} has sparse coverage="
                        f"{period['sparse_coverage']} and collection failures="
                        f"{period['collection_failures']}."
                    )
    elif intent == "skill_counts":
        if extracted == 0:
            parts.append(
                f"{denominator} comparable postings are in scope but none have "
                "extracted skills yet, so skill counts are unavailable."
            )
        elif named:
            for row in skill_rows:
                if row["required_count"] + row["preferred_count"] == 0:
                    parts.append(
                        f"No posting in the extracted sample reports {row['skill_name']} "
                        "as a required or preferred skill."
                    )
                    continue
                sentence = (
                    f"{row['skill_name']} appears in a required skill group (including alternatives) in {row['required_count']} of "
                    f"{denominator} comparable postings ({_pct(row['required_share'])})"
                )
                if row["preferred_count"]:
                    sentence += (
                        f" and preferred in {row['preferred_count']} more "
                        f"({_pct(row['preferred_share'])})"
                    )
                parts.append(sentence + ".")
        else:
            listed = "; ".join(
                f"{row['skill_name']} {_pct(row['required_share'])} in required groups"
                for row in skill_rows
            )
            parts.append(
                f"Most requested skills among {denominator} comparable postings: {listed}."
            )
        parts.append(
            f"Coverage: {extracted} of {denominator} postings have extracted skills; "
            f"{missing} missing extractions are counted as not mentioning the skill."
        )
    else:
        if search_results:
            top = search_results[0]
            parts.append(
                f"The closest matching posting is {top['company']} — {top['title']} "
                f"({top['location'] or 'location not stated'}), {top['url']}."
            )
            if len(search_results) > 1:
                others = "; ".join(
                    f"{row['company']} — {row['title']} ({row['url']})"
                    for row in search_results[1:4]
                )
                parts.append(f"Other matches: {others}.")
        else:
            parts.append(
                f"No postings matched this question among {denominator} comparable "
                f"postings in scope."
            )
        if search_notes:
            parts.extend(note for note in search_notes if note)
    if insufficient:
        parts.append(
            "The available evidence is not sufficient to give a complete answer; "
            "see the coverage information above."
        )
    return " ".join(parts)


def render_answer_text(result: dict[str, Any]) -> str:
    lines = [
        f"Question: {result['question']}",
        f"Intent: {result['intent']} | answer source: {result['answer_source']}",
        "",
        result["answer"],
        "",
        "Sources:",
    ]
    if not result["citations"]:
        lines.append("  (none)")
    for index, citation in enumerate(result["citations"], start=1):
        lines.append(
            f"  [{index}] {citation['company']} — {citation['title']} "
            f"({citation['location'] or 'location not stated'}): {citation['url']}"
        )
    coverage = result["coverage"]
    period = coverage["observation_period"]
    lines.extend(
        [
            "",
            "Coverage:",
            f"  Comparable postings: {coverage['denominator_postings']}; extracted: "
            f"{coverage['extracted_postings']}; missing: {coverage['missing_extractions']}",
            f"  Observation period: {(period.get('first_observed_at') or '-')[:10]} -> "
            f"{(period.get('last_observed_at') or '-')[:10]}; trend periods: "
            f"{coverage['trend_periods']}",
            f"  Postings in scope: {coverage['postings_in_scope']}; with extractions: "
            f"{coverage['postings_with_extraction']}; embedded descriptions: "
            f"{coverage['embedded_descriptions_in_scope']}; semantic search available: "
            f"{coverage['semantic_available']}",
        ]
    )
    if result.get("notes"):
        lines.append("")
        lines.append("Notes:")
        for note in result["notes"]:
            lines.append(f"  - {note}")
    return "\n".join(lines)

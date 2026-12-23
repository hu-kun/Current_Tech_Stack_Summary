from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.extraction import EXTRACTION_VERSION
from techstack.models import ExtractionSkill, JobPosting, PostingExtraction
from techstack.report import ReportFilters
from techstack.search_eval import (
    SearchEvalError,
    evaluate_search,
    load_search_questions,
    render_search_eval_text,
)

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
DESCRIPTIONS = {
    20: "Build retrieval augmented generation pipelines with Python and vector databases.",
    21: "Deploy large language models with Kubernetes and Docker on cloud infrastructure.",
    22: "Analyze experiments with SQL and dashboards for growth teams.",
}


def _seed(session_factory):
    jobs = [
        make_job(posting_id=pid, title=title, location="Singapore", company="Alpha", content=f"<p>{text}</p>", url=f"https://example.test/jobs/{pid}")
        for pid, title, text in (
            (20, "AI Engineer", DESCRIPTIONS[20]),
            (21, "ML Engineer", DESCRIPTIONS[21]),
            (22, "Data Scientist", DESCRIPTIONS[22]),
        )
    ]
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", make_payload("alpha", jobs))
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        for source_id, role, required in (
            ("20", "AI Engineer", [("rag", "RAG"), ("python", "Python")]),
            ("21", "ML Engineer", [("llm", "LLM"), ("kubernetes", "Kubernetes")]),
            ("22", "Data Scientist", [("sql", "SQL")]),
        ):
            posting = postings[source_id]
            extraction = PostingExtraction(
                description_hash=posting.description_hash,
                extraction_version=EXTRACTION_VERSION,
                model="deepseek-flash",
                extracted_at=BASE_TIME,
                role=role,
            )
            extraction.skills = [
                ExtractionSkill(
                    skill_key=key,
                    skill_name=name,
                    raw_skill=name,
                    requirement="required",
                    evidence_text=posting.description_text[:25],
                )
                for key, name in required
            ]
            session.add(extraction)


def _questions(**overrides):
    base = [
        {
            "id": "q1",
            "question": "Which postings require RAG?",
            "query": "RAG",
            "relevant_postings": [{"url": "https://example.test/jobs/20"}],
        },
        {
            "id": "q2",
            "question": "Which roles mention Kubernetes?",
            "query": "Kubernetes",
            "relevant_postings": [
                {"source": "greenhouse", "source_posting_id": "21"}
            ],
        },
        {"id": "q3", "question": "Unlabeled question", "relevant_postings": []},
        {
            "id": "q4",
            "question": "Missing posting reference",
            "query": "RAG",
            "relevant_postings": [{"url": "https://example.test/jobs/999"}],
        },
    ]
    if overrides.get("only_first"):
        return base[:1]
    return base


def test_prepared_questions_file_is_valid():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "search_questions.yaml"
    questions = load_search_questions(path)
    assert len(questions) == 20
    ids = [item["id"] for item in questions]
    assert len(set(ids)) == 20
    assert all(item["question"].strip() for item in questions)
    assert all(len(item["relevant_postings"]) > 0 for item in questions)
    assert any("RAG" in item["query"] for item in questions)


def test_evaluate_search_scores_labeled_and_skips_unlabeled(session_factory):
    _seed(session_factory)
    filters = ReportFilters(location="Singapore")
    with session_factory() as session:
        report = evaluate_search(
            session,
            questions=_questions(),
            filters=filters,
            k=5,
            configured_boards=[BOARD],
        )
    assert report["questions_total"] == 4
    assert report["labeled_questions"] == 2
    assert report["unlabeled_questions"] == 1
    assert report["unresolved_label_questions"] == 1
    assert report["metrics"]["hit_rate_at_k"] == 1.0
    assert report["metrics"]["mean_recall_at_k"] == 1.0
    assert report["metrics"]["mrr_at_k"] == 1.0
    by_id = {item["id"]: item for item in report["questions"]}
    assert by_id["q1"]["status"] == "evaluated"
    assert by_id["q1"]["retrieved"][0]["url"].endswith("/20")
    assert by_id["q1"]["relevant_found_at_rank"] == 1
    assert by_id["q2"]["hit_at_k"] is True
    assert by_id["q3"]["status"] == "unlabeled"
    assert by_id["q4"]["status"] == "no_relevant_postings_found"
    assert by_id["q4"]["missing_relevant"] == [{"url": "https://example.test/jobs/999"}]

    text = render_search_eval_text(report)
    assert "Hit rate@5: 100.0%" in text
    assert "[q3] unlabeled" in text
    assert "[q4] no labeled relevant postings found" in text


def test_evaluate_search_penalizes_misses(session_factory):
    _seed(session_factory)
    questions = [
        {
            "id": "miss",
            "question": "RAG question",
            "query": "RAG",
            "relevant_postings": [{"url": "https://example.test/jobs/21"}],
        }
    ]
    with session_factory() as session:
        report = evaluate_search(
            session,
            questions=questions,
            filters=ReportFilters(location="Singapore"),
            k=5,
        )
    assert report["metrics"]["hit_rate_at_k"] == 0.0
    assert report["metrics"]["mean_recall_at_k"] == 0.0
    assert report["metrics"]["mrr_at_k"] == 0.0
    assert report["questions"][0]["relevant_found_at_rank"] is None


def test_evaluate_search_checks_answer_citations(session_factory):
    _seed(session_factory)
    with session_factory() as session:
        report = evaluate_search(
            session,
            questions=_questions(only_first=True),
            filters=ReportFilters(location="Singapore"),
            configured_boards=[BOARD],
            check_answers=True,
        )
    check = report["answer_check"]
    assert check["checked_questions"] == 1
    assert check["supported_citations"] == 1
    assert check["citation_support_rate"] == 1.0
    answer = report["questions"][0]["answer"]
    assert answer["cites_relevant_posting"] is True
    assert "https://example.test/jobs/20" in answer["citations"]


def test_load_search_questions_rejects_invalid_files(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("questions:\n  - id: q1\n    question: ''\n", encoding="utf-8")
    try:
        load_search_questions(bad)
    except SearchEvalError as exc:
        assert "missing a string 'question'" in str(exc)
    else:
        raise AssertionError("expected SearchEvalError")

    bad_ref = tmp_path / "bad_ref.yaml"
    bad_ref.write_text(
        "questions:\n  - question: valid\n    relevant_postings:\n      - {}\n",
        encoding="utf-8",
    )
    try:
        load_search_questions(bad_ref)
    except SearchEvalError as exc:
        assert "source_posting_id" in str(exc)
    else:
        raise AssertionError("expected SearchEvalError")


def test_cli_evaluate_search(session_factory, database_url, tmp_path, capsys):
    _seed(session_factory)
    config_path = tmp_path / "boards.yaml"
    config_path.write_text("boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8")
    questions_path = tmp_path / "questions.yaml"
    questions_path.write_text(
        yaml.safe_dump({"questions": _questions()}), encoding="utf-8"
    )

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "evaluate-search",
            "--questions", str(questions_path),
            "--all-locations", "--all-roles",
            "--check-answers",
            "--format", "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["labeled_questions"] == 2
    assert report["metrics"]["hit_rate_at_k"] == 1.0
    assert report["answer_check"]["checked_questions"] == 2

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "evaluate-search",
            "--questions", str(questions_path),
            "--all-locations", "--all-roles",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Search evaluation (k=5, mode hybrid)" in output
    assert "hit=True" in output

    # The prepared file loads even when its labeled postings are absent from a
    # test database; they are reported as unresolved, not as an error.
    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "evaluate-search",
            "--all-locations", "--all-roles",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Questions: 20; labeled: 0; unlabeled: 0; unresolved labels: 20" in output
    assert "No labeled questions yet" in output


def test_answer_check_counts_relevant_postings_cited_outside_top_k(session_factory):
    from techstack.retrieval import SearchOptions, search_postings

    jobs = [
        make_job(posting_id=30, title="AI Engineer", location="Singapore", company="Alpha", content="<p>Build Python services for analytics.</p>", url="https://example.test/jobs/30"),
        make_job(posting_id=31, title="ML Engineer", location="Singapore", company="Alpha", content="<p>Python analysis and dashboards for operations.</p>", url="https://example.test/jobs/31"),
    ]
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", make_payload("alpha", jobs))
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        for source_id in ("30", "31"):
            posting = postings[source_id]
            extraction = PostingExtraction(
                description_hash=posting.description_hash,
                extraction_version=EXTRACTION_VERSION,
                model="deepseek-flash",
                extracted_at=BASE_TIME,
                role="AI Engineer",
            )
            extraction.skills = [
                ExtractionSkill(
                    skill_key="python",
                    skill_name="Python",
                    raw_skill="Python",
                    requirement="required",
                    evidence_text="Python",
                )
            ]
            session.add(extraction)

    filters = ReportFilters(location="Singapore")
    question_text = "How many postings require Python?"
    with session_factory() as session:
        top = search_postings(
            session,
            question_text,
            options=SearchOptions(
                filters=filters, mode="hybrid", limit=1
            ),
        )["results"][0]
        top_source = (
            "30" if top["url"].endswith("/30") else "31"
        )
    relevant_source = "31" if top_source == "30" else "30"
    question = {
        "id": "python-count",
        "question": question_text,
        "relevant_postings": [
            {"source": "greenhouse", "source_posting_id": relevant_source}
        ],
    }
    with session_factory() as session:
        report = evaluate_search(
            session,
            questions=[question],
            filters=filters,
            k=1,
            configured_boards=[BOARD],
            check_answers=True,
        )
    answer = report["questions"][0]["answer"]
    assert answer["cites_relevant_posting"] is True
    assert any(url.endswith("/" + relevant_source) for url in answer["citations"])
    assert report["answer_check"]["citation_support_rate"] == 1.0

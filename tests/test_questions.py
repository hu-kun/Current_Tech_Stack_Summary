from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.extraction import EXTRACTION_VERSION
from techstack.models import ExtractionSkill, JobPosting, PostingExtraction
from techstack.questions import (
    DeepSeekAnswerClient,
    QuestionOptions,
    answer_question,
    classify_intent,
    render_answer_text,
)
from techstack.report import ReportFilters

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
DESCRIPTIONS = {
    20: "Build retrieval augmented generation pipelines with Python and vector databases.",
    21: "Deploy large language models with Kubernetes and Docker on cloud infrastructure.",
    22: "Analyze experiments with SQL and dashboards for growth teams.",
    23: "Build backend APIs with PostgreSQL services.",
}


def _seed(session_factory, *, store_extractions: bool = True):
    jobs = [
        make_job(posting_id=pid, title=title, location="Singapore", company="Alpha", content=f"<p>{text}</p>", url=f"https://example.test/jobs/{pid}")
        for pid, title, text in (
            (20, "AI Engineer", DESCRIPTIONS[20]),
            (21, "ML Engineer", DESCRIPTIONS[21]),
            (22, "Data Scientist", DESCRIPTIONS[22]),
            (23, "Backend Engineer", DESCRIPTIONS[23]),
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
    if not store_extractions:
        return
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }

        def store(posting, role, required, preferred=()):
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
            ] + [
                ExtractionSkill(
                    skill_key=key,
                    skill_name=name,
                    raw_skill=name,
                    requirement="preferred",
                    evidence_text=posting.description_text[:25],
                )
                for key, name in preferred
            ]
            session.add(extraction)

        store(postings["20"], "AI Engineer", [("rag", "RAG"), ("python", "Python")])
        store(postings["21"], "ML Engineer", [("llm", "LLM"), ("kubernetes", "Kubernetes")])
        store(postings["22"], "Data Scientist", [("sql", "SQL")], [("python", "Python")])


def _answer(session_factory, question, **kwargs):
    filters = kwargs.pop("filters", ReportFilters(location="Singapore"))
    synthesizer = kwargs.pop("synthesizer", None)
    with session_factory() as session:
        return answer_question(
            session,
            question,
            configured_boards=[BOARD],
            options=QuestionOptions(filters=filters, **kwargs),
            synthesizer=synthesizer,
        )


def test_classify_intent():
    assert classify_intent("How has Python demand changed over time?", {}) == "trend"
    assert classify_intent("How many postings require Python?", {"python": "Python"}) == "skill_counts"
    assert classify_intent("What are the most common skills?", {}) == "skill_counts"
    assert classify_intent("Show me postings about retrieval pipelines", {}) == "posting_search"


def test_skill_count_question_answers_with_counts_and_citations(session_factory):
    _seed(session_factory)
    result = _answer(session_factory, "How many postings require Python?")
    assert result["intent"] == "skill_counts"
    assert result["answer_source"] == "template"
    assert result["insufficient_evidence"] is False
    assert "Python is required in 1 of 4 comparable postings (25.0%)" in result["answer"]
    assert "preferred in 1 more (25.0%)" in result["answer"]
    assert "3 of 4 postings have extracted skills" in result["answer"]
    coverage = result["coverage"]
    assert coverage["denominator_postings"] == 4
    assert coverage["extracted_postings"] == 3
    assert coverage["missing_extractions"] == 1
    assert coverage["trend_periods"] == 1
    urls = {citation["url"] for citation in result["citations"]}
    assert "https://example.test/jobs/20" in urls
    assert "https://example.test/jobs/22" in urls
    skill = result["evidence"]["skill_counts"]["skills"][0]
    assert skill["skill_key"] == "python"
    assert skill["required_count"] == 1
    assert skill["preferred_count"] == 1
    text = render_answer_text(result)
    assert "Question: How many postings require Python?" in text
    assert "Sources:" in text
    assert "Coverage:" in text


def test_question_names_unreported_skill_and_admits_insufficient_evidence(session_factory):
    _seed(session_factory)
    result = _answer(session_factory, "How many postings require Terraform?")
    assert result["insufficient_evidence"] is True
    assert "Terraform" in result["answer"]
    assert "No posting in the extracted sample reports Terraform" in result["answer"]
    assert any("Terraform" in note for note in result["notes"])
    assert result["evidence"]["skill_counts"]["skills"][0]["required_count"] == 0


def test_top_skills_question_without_named_skill(session_factory):
    _seed(session_factory)
    result = _answer(session_factory, "What are the most common skills?")
    assert result["intent"] == "skill_counts"
    assert "Most requested skills among 4 comparable postings" in result["answer"]
    assert "Python 25.0% required" in result["answer"]
    names = [row["skill_name"] for row in result["evidence"]["skill_counts"]["skills"]]
    assert names[0] == "Python"


def test_trend_question_reports_single_period_limitation(session_factory):
    _seed(session_factory)
    result = _answer(session_factory, "How has the required share of Python changed over time?")
    assert result["intent"] == "trend"
    assert result["coverage"]["trend_periods"] == 1
    assert "In 2026-12, Python is required in 1 of 4 comparable postings (25.0%)" in result["answer"]
    assert "Only one period has been observed" in result["answer"]
    assert "no change over time can be measured yet" in result["answer"]
    rows = result["evidence"]["trend"]["skill_rows"]
    assert rows[0]["period"] == "2026-12"
    assert rows[0]["required_count"] == 1


def test_posting_search_question_returns_passages_and_links(session_factory):
    _seed(session_factory)
    result = _answer(session_factory, "Show me postings about retrieval pipelines")
    assert result["intent"] == "posting_search"
    assert result["evidence"]["postings"]
    top = result["evidence"]["postings"][0]
    assert top["url"] == "https://example.test/jobs/20"
    assert "retrieval" in top["matched_passage"]["text"].lower()
    assert result["citations"][0]["url"] == "https://example.test/jobs/20"
    assert "closest matching posting is Alpha — AI Engineer" in result["answer"]
    assert any("techstack embed" in note for note in result["notes"])


def test_answer_reports_when_no_extractions_exist(session_factory):
    _seed(session_factory, store_extractions=False)
    result = _answer(session_factory, "How many postings require Python?")
    assert result["insufficient_evidence"] is True
    assert "none have extracted skills yet" in result["answer"]
    assert result["coverage"]["extracted_postings"] == 0


def test_answer_with_fake_llm_synthesizer_and_fallback(session_factory):
    _seed(session_factory)

    class FakeSynth:
        model_name = "fake-llm"

        def __init__(self):
            self.evidence_text = ""

        def answer(self, question, evidence_text):
            self.evidence_text = evidence_text
            return "Synthesized answer citing [1]."

    synth = FakeSynth()
    result = _answer(session_factory, "How many postings require Python?", synthesizer=synth)
    assert result["answer"] == "Synthesized answer citing [1]."
    assert result["answer_source"] == "fake-llm"
    assert "Python: required in 1/4 (25.0%)" in synth.evidence_text
    assert "https://example.test/jobs/20" in synth.evidence_text
    assert result["template_answer"].startswith("Python is required")

    class FailingSynth:
        model_name = "fake-llm"

        def answer(self, question, evidence_text):
            raise RuntimeError("boom")

    fallback = _answer(session_factory, "How many postings require Python?", synthesizer=FailingSynth())
    assert fallback["answer_source"] == "template"
    assert fallback["answer"].startswith("Python is required")
    assert any("LLM synthesis failed" in note for note in fallback["notes"])


def test_deepseek_answer_client_request_and_retry():
    requests = []
    responses = [
        httpx.Response(429, json={"error": "rate limited"}),
        httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Grounded answer [1]."}, "finish_reason": "stop"}
                ]
            },
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses.pop(0)

    sleeps = []
    with DeepSeekAnswerClient(
        model="deepseek-flash",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        backoff_seconds=0.5,
    ) as client:
        answer = client.answer("Which postings require Python?", "Evidence text")

    assert answer == "Grounded answer [1]."
    assert len(requests) == 2
    assert sleeps == [0.5]
    sent = json.loads(requests[0].content)
    assert sent["model"] == "deepseek-flash"
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["temperature"] == 0
    assert sent["messages"][0]["role"] == "system"
    assert "Which postings require Python?" in sent["messages"][1]["content"]
    assert requests[0].headers["Authorization"] == "Bearer test-key"


def test_cli_ask_text_json_and_llm_requires_key(
    session_factory, database_url, tmp_path, capsys, monkeypatch
):
    _seed(session_factory)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    config_path = tmp_path / "boards.yaml"
    config_path.write_text("boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8")

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "ask", "How many postings require Python?",
            "--all-locations", "--all-roles", "--format", "json",
        ]
    )
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["intent"] == "skill_counts"
    assert result["coverage"]["denominator_postings"] == 4

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "ask", "Show me postings about retrieval pipelines",
            "--all-locations", "--all-roles",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Question: Show me postings about retrieval pipelines" in output
    assert "https://example.test/jobs/20" in output

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "ask", "How many postings require Python?",
            "--all-locations", "--all-roles", "--llm",
        ]
    )
    assert exit_code == 1
    assert "DEEPSEEK_API_KEY is not set" in capsys.readouterr().err

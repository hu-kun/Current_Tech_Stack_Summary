from __future__ import annotations

import json
from datetime import datetime, timezone

from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.duplicates import detect_duplicates, set_candidate_status
from techstack.extraction import EXTRACTION_VERSION
from techstack.learning import (
    LearningProfile,
    build_learning_report,
    load_profile,
    parse_skills_text,
    render_learning_text,
    save_profile,
)
from techstack.models import (
    DuplicateCandidate,
    ExtractionSkill,
    JobPosting,
    PostingExtraction,
)
from techstack.report import ReportFilters

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
AI_DESCRIPTION = (
    "<p>AI Engineer building retrieval augmented generation pipelines with Python "
    "and PostgreSQL. Docker is a nice to have.</p>"
)
DS_DESCRIPTION = (
    "<p>Data Scientist designing experiments with SQL and Python dashboards for "
    "growth teams.</p>"
)
MISSING_DESCRIPTION = "<p>AI Engineer role with no extraction cached yet.</p>"


def _seed(session_factory):
    jobs = [
        make_job(posting_id=10, title="AI Engineer", location="Singapore", company="Alpha", content=AI_DESCRIPTION, url="https://example.test/jobs/10"),
        make_job(posting_id=11, title="AI Engineer", location="Singapore", company="Alpha", content=AI_DESCRIPTION, url="https://example.test/jobs/11"),
        make_job(posting_id=12, title="Data Scientist", location="Singapore", company="Alpha", content=DS_DESCRIPTION, url="https://example.test/jobs/12"),
        make_job(posting_id=13, title="AI Engineer", location="Singapore", company="Alpha", content=MISSING_DESCRIPTION, url="https://example.test/jobs/13"),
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
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        candidate = session.scalars(select(DuplicateCandidate)).first()
        candidate_id = candidate.id
    with session_factory.begin() as session:
        set_candidate_status(session, candidate_id, "confirmed")
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }

        def store(posting, role, required, preferred, years):
            extraction = PostingExtraction(
                description_hash=posting.description_hash,
                extraction_version=EXTRACTION_VERSION,
                model="deepseek-flash",
                extracted_at=BASE_TIME,
                role=role,
                min_years_experience=years,
            )
            extraction.skills = [
                ExtractionSkill(
                    skill_key=key,
                    skill_name=name,
                    raw_skill=name,
                    requirement="required",
                    evidence_text=posting.description_text[:20],
                )
                for key, name in required
            ] + [
                ExtractionSkill(
                    skill_key=key,
                    skill_name=name,
                    raw_skill=name,
                    requirement="preferred",
                    evidence_text=posting.description_text[:20],
                )
                for key, name in preferred
            ]
            session.add(extraction)

        store(postings["10"], "AI Engineer", [("python", "Python"), ("rag", "RAG")], [("docker", "Docker")], 3)
        store(postings["12"], "Data Scientist", [("sql", "SQL")], [("python", "Python")], 5)


def _build(session_factory, **kwargs):
    filters = kwargs.pop("filters", ReportFilters(location="Singapore"))
    with session_factory() as session:
        return build_learning_report(
            session,
            configured_boards=[BOARD],
            filters=filters,
            generated_at=BASE_TIME,
            **kwargs,
        )


def test_learning_report_ranks_and_explains_suggestions(session_factory):
    _seed(session_factory)
    report = _build(
        session_factory,
        user_skills=("Python", "Haskell"),
        target_role="AI Engineer",
        years_experience=3,
    )
    assert report["denominator"]["postings"] == 3
    assert report["profile"]["matched_skills"][0]["skill_key"] == "python"
    assert report["profile"]["unmatched_skills"] == ["Haskell"]
    assert report["target_role_match"]["matched"] is True
    assert report["target_role_match"]["role_name"] == "AI Engineer"

    suggestions = report["suggestions"]
    keys = [item["skill_key"] for item in suggestions]
    assert "python" not in keys  # already reported
    assert keys[0] == "rag"
    assert set(keys) == {"rag", "docker", "sql"}
    rag = suggestions[0]
    assert rag["required_count"] == 1
    assert rag["required_share"] == 0.3333
    assert rag["components"]["role_relevance"] == 1.0
    assert rag["components"]["adjacency"] == 1.0
    assert rag["components"]["experience_fit"] == 1.0
    assert any("Required in 1 of 3 comparable postings" in reason for reason in rag["reasons"])
    assert any("Target role 'AI Engineer'" in reason for reason in rag["reasons"])
    assert any("Co-occurs with your reported skills" in reason for reason in rag["reasons"])
    assert any("Experience fit: 1 of 1 postings" in reason for reason in rag["reasons"])
    assert rag["required_examples"][0]["url"] == "https://example.test/jobs/10"
    sql = {item["skill_key"]: item for item in suggestions}["sql"]
    assert sql["components"]["experience_fit"] == 0.0
    assert sql["score"] < rag["score"]

    text = render_learning_text(report)
    assert "Learning priorities - generated" in text
    assert "A skill missing from your profile means you did not report it" in text
    assert "Reported but not extracted in this sample" in text
    assert "Haskell" in text
    assert "Suggested learning priorities" in text
    assert "https://example.test/jobs/10" in text


def test_learning_report_without_profile_uses_frequency(session_factory):
    _seed(session_factory)
    report = _build(session_factory)
    assert report["profile"]["skills"] == []
    assert report["target_role_match"] is None
    keys = [item["skill_key"] for item in report["suggestions"]]
    assert keys[0] == "python"  # highest required share, no adjacency/role filters
    assert all(item["adjacency"] is None and item["role_relevance"] is None for item in report["suggestions"])
    for item in report["suggestions"]:
        assert "adjacency" not in item["components"]
        assert "role_relevance" not in item["components"]

    unknown_role = _build(session_factory, target_role="Wizard")
    assert unknown_role["target_role_match"]["matched"] is False
    assert "was not found" in render_learning_text(unknown_role)


def test_profile_roundtrip_and_parsing(tmp_path):
    path = tmp_path / "profile.yaml"
    assert load_profile(path) == LearningProfile()
    saved = save_profile(
        LearningProfile(skills=("Python", "SQL"), target_role="AI Engineer", years_experience=3),
        path,
    )
    assert saved == path
    loaded = load_profile(path)
    assert loaded.skills == ("Python", "SQL")
    assert loaded.target_role == "AI Engineer"
    assert loaded.years_experience == 3.0
    assert parse_skills_text("Python, SQL; RAG\nDocker, Python") == ("Python", "SQL", "RAG", "Docker")
    assert parse_skills_text(["Python, SQL", "Go"]) == ("Python", "SQL", "Go")


def test_cli_learning_and_profile(session_factory, database_url, tmp_path, capsys):
    _seed(session_factory)
    config_path = tmp_path / "boards.yaml"
    config_path.write_text("boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8")
    profile_path = tmp_path / "profile.yaml"

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "profile", "set",
            "--profile", str(profile_path),
            "--skills", "Python",
            "--role", "AI Engineer",
            "--years", "3",
        ]
    )
    assert exit_code == 0
    assert profile_path.exists()
    capsys.readouterr()

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "profile", "show",
            "--profile", str(profile_path),
            "--format", "json",
        ]
    )
    assert exit_code == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["skills"] == ["Python"]
    assert shown["years_experience"] == 3.0

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "learning",
            "--profile", str(profile_path),
            "--location", "Singapore",
            "--all-roles",
            "--format", "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["denominator"]["postings"] == 3
    assert report["profile"]["skills"] == ["Python"]
    assert report["profile"]["target_role"] == "AI Engineer"
    assert report["suggestions"][0]["skill_key"] == "rag"

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "learning",
            "--profile", str(profile_path),
            "--location", "Singapore",
            "--all-roles",
            "--skills", "SQL",
        ]
    )
    assert exit_code == 0
    text = capsys.readouterr().out
    assert "Skills reported: SQL" in text

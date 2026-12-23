from __future__ import annotations

from datetime import datetime, timezone

from conftest import FakeClock, FakeFetcher, make_job, make_payload
from fastapi.testclient import TestClient
from sqlalchemy import select

from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.embeddings import HashingEmbedder, embed_pending_descriptions
from techstack.extraction import EXTRACTION_VERSION
from techstack.learning import LearningProfile, save_profile
from techstack.models import ExtractionSkill, JobPosting, PostingExtraction
from techstack.web import create_app

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
DESCRIPTIONS = {
    20: "Build retrieval augmented generation pipelines with Python and vector databases.",
    21: "Deploy large language models with Kubernetes and Docker on cloud infrastructure.",
    22: "Analyze experiments with SQL and dashboards for growth teams.",
    23: "Build backend APIs with PostgreSQL services.",
}
CONFIG_TEXT = (
    "boards:\n"
    "  - token: alpha\n"
    "    company: Alpha\n"
    "report_defaults:\n"
    "  location: Singapore\n"
    "  role_title_regex: '(?i)(ai|ml)'\n"
)


def _seed(session_factory):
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
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }

        def store(posting, role, required, preferred=(), years=None):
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

        store(postings["20"], "AI Engineer", [("rag", "RAG"), ("python", "Python")], years=3)
        store(postings["21"], "ML Engineer", [("llm", "LLM"), ("kubernetes", "Kubernetes")], years=5)
        store(postings["22"], "Data Scientist", [("sql", "SQL")], [("python", "Python")], years=2)


def _client(tmp_path, database_url):
    config_path = tmp_path / "boards.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    app = create_app(database_url=database_url, config_path=str(config_path))
    return TestClient(app)


def test_portal_pages_render(session_factory, database_url, tmp_path, monkeypatch):
    _seed(session_factory)
    monkeypatch.setenv("TECHSTACK_PROFILE", str(tmp_path / "profile.yaml"))
    with _client(tmp_path, database_url) as client:
        overview = client.get("/")
        assert overview.status_code == 200
        assert "Top requested skills" in overview.text
        assert "Python" in overview.text
        assert "Comparable postings (denominator after duplicate groups)" in overview.text
        assert "2026-12" in overview.text
        assert "Latest collection run" in overview.text

        trends = client.get("/trends")
        assert trends.status_code == 200
        assert "Skill trends by first-observed period" in trends.text
        assert "Breakdown by extracted role" in trends.text
        assert "Python" in trends.text

        weekly = client.get("/trends?period=week")
        assert weekly.status_code == 200

        jobs = client.get("/jobs")
        assert jobs.status_code == 200
        assert "Recently first-observed postings" in jobs.text
        assert "AI Engineer" in jobs.text

        search = client.get("/jobs", params={"q": "RAG"})
        assert search.status_code == 200
        assert "https://example.test/jobs/20" in search.text
        assert "retrieval augmented generation" in search.text
        assert "keyword" in search.text

        semantic_only = client.get("/jobs", params={"q": "retrieval pipelines", "mode": "semantic"})
        assert semantic_only.status_code == 200
        assert "No passage embeddings" in semantic_only.text

        learning_form = client.get("/learning")
        assert learning_form.status_code == 200
        assert "How suggestions are ranked" in learning_form.text

        learning_result = client.get(
            "/learning",
            params={"skills": "Python", "role": "AI Engineer", "years": "3", "run": "on"},
        )
        assert learning_result.status_code == 200
        assert "Priority 1" in learning_result.text
        assert "RAG" in learning_result.text
        assert "Why this suggestion" in learning_result.text
        assert "AI Engineer" in learning_result.text

        bad_years = client.get("/learning", params={"skills": "Python", "years": "abc", "run": "on"})
        assert bad_years.status_code == 200
        assert "years must be a number" in bad_years.text

        ask = client.get("/ask", params={"q": "How many postings require Python?"})
        assert ask.status_code == 200
        # Default portal filters: AI/ML titles in Singapore (postings 20 and 21).
        assert "Python is required in 1 of 2 comparable postings (50.0%)" in ask.text
        assert "Sources" in ask.text
        assert "https://example.test/jobs/20" in ask.text

        asked_with_llm_unavailable = client.get(
            "/ask", params={"q": "How many postings require Python?", "llm": "on"}
        )
        assert asked_with_llm_unavailable.status_code == 200
        assert "DEEPSEEK_API_KEY is not configured" in asked_with_llm_unavailable.text

        sample = client.get("/sample")
        assert sample.status_code == 200
        assert "Sample report for visitors" in sample.text
        assert "Example learning priorities" in sample.text
        assert "Python" in sample.text

    # Visitor input is never saved as a profile.
    assert not (tmp_path / "profile.yaml").exists()


def test_portal_prefills_local_profile_without_saving(session_factory, database_url, tmp_path, monkeypatch):
    _seed(session_factory)
    profile_path = tmp_path / "profile.yaml"
    save_profile(
        LearningProfile(skills=("Python", "SQL"), target_role="AI Engineer", years_experience=3),
        profile_path,
    )
    monkeypatch.setenv("TECHSTACK_PROFILE", str(profile_path))
    before = profile_path.read_text(encoding="utf-8")
    with _client(tmp_path, database_url) as client:
        response = client.get("/learning")
        assert response.status_code == 200
        assert "Python, SQL" in response.text
        assert "Prefilled from your local profile file" in response.text
        # A visitor request with different skills must not overwrite the local file.
        client.get("/learning", params={"skills": "Go", "run": "on"})
    assert profile_path.read_text(encoding="utf-8") == before


def test_portal_json_api_and_errors(session_factory, database_url, tmp_path):
    _seed(session_factory)
    with _client(tmp_path, database_url) as client:
        skills = client.get("/api/skills")
        assert skills.status_code == 200
        payload = skills.json()
        assert payload["denominator"]["postings"] == 2
        assert payload["sample"]["extracted_postings"] == 2

        search = client.get("/api/search", params={"q": "RAG"})
        assert search.status_code == 200
        body = search.json()
        assert body["results"][0]["url"].endswith("/20")

        learning = client.get("/api/learning", params={"skills": "Python", "role": "AI Engineer"})
        assert learning.status_code == 200
        body = learning.json()
        assert body["profile"]["matched_skills"][0]["skill_key"] == "python"
        assert body["suggestions"][0]["skill_key"] == "rag"

        ask = client.get("/api/ask", params={"q": "How many postings require Python?"})
        assert ask.status_code == 200
        assert ask.json()["intent"] == "skill_counts"

        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        invalid_api = client.get("/api/skills", params={"role_regex": "["})
        assert invalid_api.status_code == 400
        invalid_page = client.get("/trends", params={"role_regex": "["})
        assert invalid_page.status_code == 400


def test_portal_search_uses_embeddings_when_indexed(session_factory, database_url, tmp_path):
    _seed(session_factory)
    embed_pending_descriptions(
        session_factory, embedder=HashingEmbedder(), clock=lambda: BASE_TIME
    )
    with _client(tmp_path, database_url) as client:
        response = client.get("/jobs", params={"q": "retrieval pipelines with vector databases"})
        assert response.status_code == 200
        assert "https://example.test/jobs/20" in response.text
        assert "semantic" in response.text
        assert "Modes used: keyword, semantic" in response.text

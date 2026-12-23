from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
import yaml
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import func, select

from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    DeepSeekClient,
    ExtractionError,
    ExtractionValidationError,
    ValidatedExtraction,
    extract_pending_descriptions,
    normalize_skill,
    parse_extraction,
    renormalize_cached_skills,
    skill_evidence_supported,
    skill_name_issue,
)
from techstack.models import (
    ExtractionFailure,
    ExtractionSkill,
    JobPosting,
    PostingExtraction,
)
from techstack.text import html_to_text

BOARD = BoardConfig(token="ext", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)

DESC_A = (
    "<p>We are hiring a Senior Machine Learning Engineer. You will build "
    "retrieval-augmented generation pipelines with Python and Large Language "
    "Models. 3+ years of experience required. Docker is preferred.</p>"
)
DESC_B = (
    "<p>Join our team as a Data Analyst to build SQL dashboards and weekly "
    "reports for operations. Python is required.</p>"
)
DESC_C = (
    "<p>Platform Engineer role focused on Kubernetes clusters, Terraform, and "
    "cloud networking. Kubernetes is required.</p>"
)
TEXT_A = html_to_text(DESC_A)
TEXT_B = html_to_text(DESC_B)
TEXT_C = html_to_text(DESC_C)


def _model_json(**overrides) -> dict:
    payload = {
        "role": {
            "role": "Machine Learning Engineer",
            "evidence": "Senior Machine Learning Engineer",
        },
        "seniority": {
            "seniority": "Senior",
            "evidence": "Senior Machine Learning Engineer",
        },
        "experience": {
            "min_years": 3,
            "requirement": "3+ years of experience",
            "evidence": "3+ years of experience required",
        },
        "required_skills": [
            {
                "skill": "retrieval-augmented generation",
                "evidence": "retrieval-augmented generation pipelines",
            },
            {"skill": "RAG", "evidence": "retrieval-augmented generation pipelines"},
            {"skill": "Python", "evidence": "Python and Large Language Models"},
            {"skill": "Large Language Models", "evidence": "Large Language Models"},
        ],
        "preferred_skills": [
            {"skill": "Docker", "evidence": "Docker is preferred"},
        ],
    }
    payload.update(overrides)
    return payload


def _extraction_a() -> ValidatedExtraction:
    return parse_extraction(json.dumps(_model_json()), TEXT_A)


def _extraction_b() -> ValidatedExtraction:
    raw = json.dumps(
        {
            "role": {"role": "Data Analyst", "evidence": "Data Analyst"},
            "seniority": None,
            "experience": None,
            "required_skills": [
                {"skill": "SQL", "evidence": "build SQL dashboards"},
                {"skill": "Python", "evidence": "Python is required"},
            ],
            "preferred_skills": [],
        }
    )
    return parse_extraction(raw, TEXT_B)


def _extraction_c() -> ValidatedExtraction:
    raw = json.dumps(
        {
            "role": {"role": "Platform Engineer", "evidence": "Platform Engineer"},
            "seniority": None,
            "experience": None,
            "required_skills": [
                {"skill": "k8s", "evidence": "Kubernetes clusters"},
            ],
            "preferred_skills": [],
        }
    )
    return parse_extraction(raw, TEXT_C)


class FakeExtractor:
    def __init__(self, responses):
        self.responses = dict(responses)
        self.calls: list[str] = []

    def extract(self, description_text: str) -> ValidatedExtraction:
        self.calls.append(description_text)
        response = self.responses[description_text]
        if isinstance(response, Exception):
            raise response
        return response


def _seed(session_factory, jobs):
    payload = make_payload("ext", jobs)
    fetcher = FakeFetcher()
    fetcher.set_payload("ext", payload)
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )


def _sample_jobs():
    return [
        make_job(posting_id=1, title="Machine Learning Engineer", location="Singapore", company="Alpha", content=DESC_A, url="https://example.test/jobs/1"),
        make_job(posting_id=2, title="ML Engineer", location="Singapore", company="Alpha", content=DESC_A, url="https://example.test/jobs/2"),
        make_job(posting_id=3, title="Data Analyst", location="Singapore", company="Alpha", content=DESC_B, url="https://example.test/jobs/3"),
        make_job(posting_id=4, title="Platform Engineer", location="Singapore", company="Alpha", content=DESC_C, url="https://example.test/jobs/4"),
    ]


def test_normalize_skill_aliases():
    assert normalize_skill("RAG") == ("rag", "RAG")
    assert normalize_skill("retrieval-augmented generation") == ("rag", "RAG")
    assert normalize_skill("Retrieval Augmented Generation (RAG)") == ("rag", "RAG")
    assert normalize_skill("Large Language Models") == ("llm", "LLM")
    assert normalize_skill("k8s") == ("kubernetes", "Kubernetes")
    assert normalize_skill("Postgres") == ("postgresql", "PostgreSQL")
    assert normalize_skill("continuous integration and delivery") == ("ci cd", "CI/CD")
    assert normalize_skill("Continuous Integration/Continuous Delivery") == ("ci cd", "CI/CD")
    assert normalize_skill("CI/CD pipelines") == ("ci cd", "CI/CD")
    assert normalize_skill("A/B testing frameworks") == ("a b testing", "A/B testing")
    assert normalize_skill("AI/LLM-powered applications") == ("llm applications", "LLM applications")
    assert normalize_skill("LLM application development") == ("llm applications", "LLM applications")
    assert normalize_skill("multi-agent system design") == ("multi agent systems", "multi-agent systems")
    assert normalize_skill("troubleshooting techniques") == ("troubleshooting", "Troubleshooting")
    assert normalize_skill("  Custom   Skill ") == ("custom skill", "Custom Skill")


def test_parse_extraction_validates_evidence_and_normalizes_duplicates():
    result = parse_extraction(json.dumps(_model_json()), TEXT_A)
    assert result.role == "Machine Learning Engineer"
    assert result.role_evidence == "Senior Machine Learning Engineer"
    assert result.seniority == "Senior"
    assert result.min_years_experience == 3
    assert result.experience_requirement == "3+ years of experience"
    assert result.experience_evidence == "3+ years of experience required"
    assert [(s.skill_key, s.skill_name) for s in result.required_skills] == [
        ("rag", "RAG"),
        ("python", "Python"),
        ("llm", "LLM"),
    ]
    rag = result.required_skills[0]
    assert rag.raw_skill == "retrieval-augmented generation"
    assert rag.evidence_text == "retrieval-augmented generation pipelines"
    assert [(s.skill_key, s.skill_name) for s in result.preferred_skills] == [
        ("docker", "Docker")
    ]


def test_parse_extraction_dedupes_alias_variants_within_a_list():
    description = (
        "Build AI/LLM-powered applications and LLM applications with CI/CD "
        "pipelines and A/B testing frameworks."
    )
    payload = {
        "role": None,
        "seniority": None,
        "experience": None,
        "required_skills": [
            {
                "skill": "AI/LLM-powered applications",
                "evidence": "AI/LLM-powered applications",
            },
            {"skill": "LLM applications", "evidence": "LLM applications"},
            {"skill": "CI/CD pipelines", "evidence": "CI/CD pipelines"},
        ],
        "preferred_skills": [
            {
                "skill": "A/B testing frameworks",
                "evidence": "A/B testing frameworks",
            }
        ],
    }
    result = parse_extraction(json.dumps(payload), description)
    assert [(s.skill_key, s.skill_name) for s in result.required_skills] == [
        ("llm applications", "LLM applications"),
        ("ci cd", "CI/CD"),
    ]
    assert [(s.skill_key, s.skill_name) for s in result.preferred_skills] == [
        ("a b testing", "A/B testing")
    ]


def test_parse_extraction_requires_all_keys_and_rejects_empty_extraction():
    explicit_unknowns = json.dumps(
        {
            "role": None,
            "seniority": None,
            "experience": None,
            "required_skills": [],
            "preferred_skills": [],
        }
    )
    with pytest.raises(ExtractionValidationError, match="extraction is empty"):
        parse_extraction(explicit_unknowns, TEXT_A)
    with pytest.raises(ExtractionValidationError, match="schema validation failed"):
        parse_extraction("{}", TEXT_A)
    for missing_key in (
        "role",
        "seniority",
        "experience",
        "required_skills",
        "preferred_skills",
    ):
        payload = _model_json()
        payload.pop(missing_key)
        with pytest.raises(ExtractionValidationError, match="schema validation failed"):
            parse_extraction(json.dumps(payload), TEXT_A)

    role_only = json.dumps(
        {
            "role": {"role": "Machine Learning Engineer", "evidence": "Senior Machine Learning Engineer"},
            "seniority": None,
            "experience": None,
            "required_skills": [],
            "preferred_skills": [],
        }
    )
    result = parse_extraction(role_only, TEXT_A)
    assert result.role == "Machine Learning Engineer"
    assert result.seniority is None
    assert result.experience_requirement is None
    assert result.min_years_experience is None
    assert result.required_skills == ()
    assert result.preferred_skills == ()


def test_parse_extraction_evidence_is_case_and_whitespace_insensitive():
    payload = _model_json(
        role={
            "role": "Machine Learning Engineer",
            "evidence": "  senior   machine learning\nengineer ",
        },
        required_skills=[
            {"skill": "Python", "evidence": "python and large language models"}
        ],
        preferred_skills=[],
        seniority=None,
        experience=None,
    )
    result = parse_extraction(json.dumps(payload), TEXT_A)
    assert result.role_evidence == "senior machine learning engineer"
    assert result.required_skills[0].evidence_text == "python and large language models"


@pytest.mark.parametrize(
    "raw_text",
    [
        "not json",
        "[]",
        json.dumps({"unexpected": []}),
        json.dumps(
            {
                "role": {"role": "x", "evidence": "Senior Machine Learning Engineer"},
                "extra": True,
            }
        ),
        json.dumps({"required_skills": {"skill": "Python"}}),
        json.dumps(
            {"required_skills": [{"skill": "Python", "evidence": 123}]}
        ),
        json.dumps({"experience": {"min_years": -1, "evidence": "experience"}}),
        json.dumps({"role": {"role": "", "evidence": "x"}}),
    ],
)
def test_parse_extraction_rejects_invalid_schema(raw_text):
    with pytest.raises(ExtractionValidationError):
        parse_extraction(raw_text, TEXT_A)


def test_parse_extraction_rejects_evidence_not_in_description():
    bad_role = _model_json(
        role={"role": "ML Engineer", "evidence": "not stated in the description"}
    )
    with pytest.raises(ExtractionValidationError, match="role evidence"):
        parse_extraction(json.dumps(bad_role), TEXT_A)

    bad_skill = _model_json(
        required_skills=[
            {"skill": "Rust", "evidence": "Rust programming language"}
        ]
    )
    with pytest.raises(ExtractionValidationError, match="required skill evidence"):
        parse_extraction(json.dumps(bad_skill), TEXT_A)

    bad_experience = _model_json(
        experience={"min_years": 5, "evidence": "5 years of experience"}
    )
    with pytest.raises(ExtractionValidationError, match="experience evidence"):
        parse_extraction(json.dumps(bad_experience), TEXT_A)


def _client(handler, **kwargs) -> DeepSeekClient:
    return DeepSeekClient(
        api_key="test-key",
        base_url="https://api.deepseek.test",
        transport=httpx.MockTransport(handler),
        sleep=kwargs.pop("sleep", lambda _: None),
        **kwargs,
    )


def test_deepseek_client_sends_json_mode_request_and_parses_output():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(_model_json())}}
                ]
            },
        )

    with _client(handler) as client:
        result = client.extract(TEXT_A)
    assert result.role == "Machine Learning Engineer"
    assert len(result.required_skills) == 3

    request = seen[0]
    assert request.url.path == "/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["response_format"] == {"type": "json_object"}
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == 4096
    assert body["temperature"] == 0
    assert body["messages"][0]["role"] == "system"
    assert "json" in body["messages"][0]["content"].lower()
    assert TEXT_A in body["messages"][1]["content"]


def test_deepseek_client_uses_default_base_url_and_retries_transient_errors():
    seen: list[httpx.Request] = []
    sleeps: list[float] = []
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        seen.append(request)
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        if attempts["count"] == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(_model_json())}}]},
        )

    client = DeepSeekClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        max_attempts=3,
    )
    with client:
        result = client.extract(TEXT_A)
    assert result.seniority == "Senior"
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]
    assert str(seen[0].url) == "https://api.deepseek.com/chat/completions"


def test_deepseek_client_errors():
    def unauthorized(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid api key")

    with _client(unauthorized, max_attempts=3) as client:
        with pytest.raises(ExtractionError, match="HTTP 401"):
            client.extract(TEXT_A)

    def malformed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "not json"}}]}
        )

    with _client(malformed) as client:
        with pytest.raises(ExtractionValidationError, match="not valid JSON"):
            client.extract(TEXT_A)

    def bad_envelope(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with _client(bad_envelope) as client:
        with pytest.raises(ExtractionError, match="unexpected DeepSeek response"):
            client.extract(TEXT_A)

    sleeps: list[float] = []

    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limited"})

    with _client(rate_limited, sleep=sleeps.append, max_attempts=2) as client:
        with pytest.raises(ExtractionError, match="HTTP 429"):
            client.extract(TEXT_A)
    assert sleeps == [1.0]


def test_deepseek_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ExtractionError, match="DEEPSEEK_API_KEY"):
        DeepSeekClient()


def test_extract_pending_descriptions_caches_and_retries_failures(
    session_factory,
):
    _seed(session_factory, _sample_jobs())
    extractor = FakeExtractor(
        {
            TEXT_A: _extraction_a(),
            TEXT_B: _extraction_b(),
            TEXT_C: ExtractionValidationError("evidence not found"),
        }
    )
    first = extract_pending_descriptions(
        session_factory, extractor=extractor, clock=lambda: BASE_TIME
    )
    assert first.postings_considered == 4
    assert first.descriptions_considered == 3
    assert first.already_cached == 0
    assert first.descriptions_pending == 3
    assert first.descriptions_requested == 3
    assert first.extracted == 2
    assert first.failed == 1
    assert first.skills_stored == 6
    assert len(extractor.calls) == 3
    assert first.errors and "evidence not found" in first.errors[0]
    assert first.dry_run is False

    with session_factory() as session:
        extractions = session.scalars(select(PostingExtraction)).all()
        assert len(extractions) == 2
        a_row = next(ext for ext in extractions if ext.role == "Machine Learning Engineer")
        assert a_row.extraction_version == "skills-v3"
        assert a_row.seniority == "Senior"
        assert a_row.min_years_experience == 3
        assert a_row.role_evidence == "Senior Machine Learning Engineer"
        assert a_row.experience_evidence == "3+ years of experience required"
        skills = session.scalars(
            select(ExtractionSkill)
            .where(ExtractionSkill.extraction_id == a_row.id)
            .order_by(ExtractionSkill.id)
        ).all()
        assert [(s.skill_key, s.skill_name, s.requirement) for s in skills] == [
            ("rag", "RAG", "required"),
            ("python", "Python", "required"),
            ("llm", "LLM", "required"),
            ("docker", "Docker", "preferred"),
        ]
        assert all(s.evidence_text for s in skills)
        # Two postings share one description; one extraction covers both.
        assert (
            session.scalar(
                select(func.count(PostingExtraction.id)).join(
                    JobPosting,
                    JobPosting.description_hash
                    == PostingExtraction.description_hash,
                )
            )
            == 3
        )

    second = extract_pending_descriptions(session_factory, extractor=extractor)
    assert second.already_cached == 2
    assert second.descriptions_pending == 1
    assert second.descriptions_requested == 0
    assert second.extracted == 0
    assert second.failed == 0
    assert second.previously_failed == 1
    assert second.skipped_failed == 1
    assert len(second.recorded_failures) == 1
    assert second.recorded_failures[0].attempts == 1
    assert "evidence not found" in second.recorded_failures[0].last_error
    assert len(extractor.calls) == 3

    extractor.responses[TEXT_C] = ExtractionError("transient api failure")
    third = extract_pending_descriptions(
        session_factory, extractor=extractor, retry_failed=True
    )
    assert third.extracted == 0
    assert third.failed == 1
    assert third.previously_failed == 1
    assert third.skipped_failed == 0
    assert len(extractor.calls) == 4
    with session_factory() as session:
        failure = session.scalars(select(ExtractionFailure)).one()
        assert failure.attempts == 2
        assert "transient api failure" in failure.last_error
    extractor.responses[TEXT_C] = _extraction_c()
    fourth = extract_pending_descriptions(
        session_factory, extractor=extractor, retry_failed=True, clock=lambda: BASE_TIME
    )
    assert fourth.extracted == 1
    assert fourth.failed == 0
    assert fourth.skills_stored == 1
    with session_factory() as session:
        assert session.scalar(select(func.count(ExtractionFailure.id))) == 0
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 3
        c_row = session.scalars(
            select(PostingExtraction).where(PostingExtraction.role == "Platform Engineer")
        ).one()
        skill = session.scalars(
            select(ExtractionSkill).where(ExtractionSkill.extraction_id == c_row.id)
        ).one()
        assert skill.skill_key == "kubernetes"
        assert skill.skill_name == "Kubernetes"
        assert skill.evidence_text == "Kubernetes clusters"


def test_extract_pending_descriptions_picks_up_changed_and_new_versions(
    session_factory,
):
    _seed(session_factory, _sample_jobs())
    extractor = FakeExtractor(
        {TEXT_A: _extraction_a(), TEXT_B: _extraction_b(), TEXT_C: _extraction_c()}
    )
    assert extract_pending_descriptions(session_factory, extractor=extractor).extracted == 3

    changed_text = (
        "We are hiring a Principal Machine Learning Engineer to lead retrieval "
        "augmented generation work with Python."
    )
    changed_html = f"<p>{changed_text}</p>"
    changed_response = parse_extraction(
        json.dumps(
            {
                "role": {"role": "Machine Learning Engineer", "evidence": "Machine Learning Engineer"},
                "seniority": {"seniority": "Principal", "evidence": "Principal"},
                "experience": None,
                "required_skills": [
                    {"skill": "RAG", "evidence": "retrieval augmented generation work"},
                    {"skill": "Python", "evidence": "Python"},
                ],
                "preferred_skills": [],
            }
        ),
        changed_text,
    )
    extractor.responses[changed_text] = changed_response
    _seed(
        session_factory,
        [
            make_job(posting_id=1, title="ML Engineer", location="Singapore", company="Alpha", content=changed_html, url="https://example.test/jobs/1"),
            *_sample_jobs()[1:],
        ],
    )
    summary = extract_pending_descriptions(session_factory, extractor=extractor)
    assert summary.descriptions_considered == 4
    assert summary.already_cached == 3
    assert summary.descriptions_pending == 1
    assert summary.extracted == 1
    assert summary.skills_stored == 2
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 4

    version_two = extract_pending_descriptions(
        session_factory, extractor=extractor, extraction_version="skills-v4"
    )
    assert version_two.already_cached == 0
    assert version_two.descriptions_pending == 4
    assert version_two.descriptions_requested == 4
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 8
        assert sorted(
            session.scalars(
                select(PostingExtraction.extraction_version).distinct()
            ).all()
        ) == ["skills-v3", "skills-v4"]


def test_extract_pending_descriptions_dry_run_limit_and_inactive(session_factory):
    _seed(session_factory, _sample_jobs())
    plan = extract_pending_descriptions(session_factory, dry_run=True)
    assert plan.dry_run is True
    assert plan.descriptions_pending == 3
    assert plan.descriptions_requested == 3
    assert plan.extracted == 0

    extractor = FakeExtractor(
        {TEXT_A: _extraction_a(), TEXT_B: _extraction_b(), TEXT_C: _extraction_c()}
    )
    limited = extract_pending_descriptions(session_factory, extractor=extractor, limit=1)
    assert limited.descriptions_requested == 1
    assert limited.extracted == 1
    assert len(extractor.calls) == 1
    remaining = extract_pending_descriptions(session_factory, dry_run=True)
    assert remaining.descriptions_pending == 2

    with pytest.raises(ValueError, match="limit"):
        extract_pending_descriptions(session_factory, dry_run=True, limit=-1)
    with pytest.raises(ExtractionError, match="extractor is required"):
        extract_pending_descriptions(session_factory)

    # Inactive postings are excluded unless requested.
    _seed(
        session_factory,
        [
            make_job(posting_id=2, title="ML Engineer", location="Singapore", company="Alpha", content=DESC_A, url="https://example.test/jobs/2"),
            make_job(posting_id=3, title="Data Analyst", location="Singapore", company="Alpha", content=DESC_B, url="https://example.test/jobs/3"),
            make_job(posting_id=4, title="Platform Engineer", location="Singapore", company="Alpha", content=DESC_C, url="https://example.test/jobs/4"),
        ],
    )
    active_plan = extract_pending_descriptions(session_factory, dry_run=True)
    assert active_plan.postings_considered == 3
    assert active_plan.descriptions_considered == 3
    # One of the active descriptions was extracted by the limited run.
    assert active_plan.descriptions_pending == 2
    all_plan = extract_pending_descriptions(
        session_factory, dry_run=True, include_inactive=True
    )
    assert all_plan.postings_considered == 4
    assert all_plan.descriptions_considered == 3


def test_parse_extraction_requires_skill_name_or_alias_in_evidence():
    base = {
        "role": {"role": "Machine Learning Engineer", "evidence": "Senior Machine Learning Engineer"},
        "seniority": None,
        "experience": None,
        "preferred_skills": [],
    }
    unsupported = {
        **base,
        "required_skills": [
            {"skill": "Rust", "evidence": "Python and Large Language Models"}
        ],
    }
    with pytest.raises(
        ExtractionValidationError, match="not supported by its evidence quote"
    ):
        parse_extraction(json.dumps(unsupported), TEXT_A)
    from techstack.extraction import skill_evidence_supported

    assert skill_evidence_supported(
        "production LLM applications",
        "Experience building production LLM or AI-enabled applications.",
    )
    assert skill_evidence_supported(
        "open-source contributions",
        "Experience contributing to open-source projects related to AI Agents.",
    )
    assert skill_evidence_supported(
        "Content domain experience",
        "experience in the content domain is preferred",
    )
    assert skill_evidence_supported(
        "Model performance optimization",
        "Hands-on experience optimizing production model performance, supported by measurable improvements.",
    )
    assert skill_evidence_supported(
        "Multi-agent systems",
        "Familiarity with multi-agent system design — task decomposition, tool use via MCP.",
    )
    assert skill_evidence_supported(
        "AI/LLM application development",
        "Demonstrated experience building and deploying AI/LLM-powered applications, agents, or automation systems.",
    )
    assert not skill_evidence_supported(
        "ML model deployment", "Experience optimizing model performance."
    )

    alias_supported = {
        **base,
        "required_skills": [
            {"skill": "LLM", "evidence": "Large Language Models"},
            {"skill": "RAG", "evidence": "retrieval-augmented generation pipelines"},
        ],
    }
    result = parse_extraction(json.dumps(alias_supported), TEXT_A)
    assert [skill.skill_name for skill in result.required_skills] == ["LLM", "RAG"]

    k8s_output = {
        "role": {"role": "Platform Engineer", "evidence": "Platform Engineer"},
        "seniority": None,
        "experience": None,
        "required_skills": [{"skill": "k8s", "evidence": "Kubernetes clusters"}],
        "preferred_skills": [],
    }
    result = parse_extraction(json.dumps(k8s_output), TEXT_C)
    assert result.required_skills[0].skill_key == "kubernetes"
    assert result.required_skills[0].skill_name == "Kubernetes"


def test_deepseek_client_handles_incomplete_and_blank_responses():
    def truncated(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"role": {"role": "ML"'},
                    }
                ]
            },
        )

    with _client(truncated) as client:
        with pytest.raises(ExtractionError, match="truncated"):
            client.extract(TEXT_A)

    def filtered(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "content_filter", "message": {"content": ""}}
                ]
            },
        )

    with _client(filtered) as client:
        with pytest.raises(ExtractionError, match="content_filter"):
            client.extract(TEXT_A)

    attempts = {"count": 0}
    sleeps: list[float] = []

    def blank_then_valid(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "   "}}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(_model_json())},
                    }
                ]
            },
        )

    with _client(blank_then_valid, sleep=sleeps.append, max_attempts=2) as client:
        result = client.extract(TEXT_A)
    assert result.role == "Machine Learning Engineer"
    assert attempts["count"] == 2
    assert sleeps == [1.0]

    def insufficient(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "insufficient_system_resource",
                        "message": {"content": None},
                    }
                ]
            },
        )

    with _client(insufficient, max_attempts=2) as client:
        with pytest.raises(ExtractionError, match="insufficient_system_resource"):
            client.extract(TEXT_A)

    def always_blank(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": ""}}
                ]
            },
        )

    with _client(always_blank, max_attempts=2) as client:
        with pytest.raises(ExtractionError, match="blank content"):
            client.extract(TEXT_A)


def test_extract_pending_descriptions_cache_identity_includes_model(
    session_factory,
):
    _seed(session_factory, _sample_jobs())
    extractor = FakeExtractor(
        {TEXT_A: _extraction_a(), TEXT_B: _extraction_b(), TEXT_C: _extraction_c()}
    )
    first = extract_pending_descriptions(
        session_factory, extractor=extractor, model="deepseek-flash"
    )
    assert first.extracted == 3
    assert len(extractor.calls) == 3

    cached = extract_pending_descriptions(
        session_factory, extractor=extractor, model="deepseek-flash"
    )
    assert cached.already_cached == 3
    assert cached.descriptions_requested == 0
    assert len(extractor.calls) == 3

    other_model = extract_pending_descriptions(
        session_factory, extractor=extractor, model="deepseek-v4-pro"
    )
    assert other_model.model == "deepseek-v4-pro"
    assert other_model.already_cached == 0
    assert other_model.descriptions_requested == 3
    assert other_model.extracted == 3
    assert len(extractor.calls) == 6
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 6
        models = sorted(
            session.scalars(select(PostingExtraction.model).distinct()).all()
        )
        assert models == ["deepseek-flash", "deepseek-v4-pro"]


def test_extract_pending_descriptions_filters_select_target_sample(session_factory):
    desc_d = (
        "<p>Senior Data Analyst role in Hong Kong building SQL reports and weekly "
        "dashboards. SQL is required.</p>"
    )
    text_d = html_to_text(desc_d)
    _seed(
        session_factory,
        [
            make_job(posting_id=1, title="Data Analyst", location="Singapore", company="Alpha", content=DESC_B, url="https://example.test/jobs/1"),
            make_job(posting_id=2, title="Platform Engineer", location="Singapore", company="Alpha", content=DESC_C, url="https://example.test/jobs/2"),
            make_job(posting_id=3, title="Senior Data Analyst", location="Hong Kong", company="Beta", content=desc_d, url="https://example.test/jobs/3"),
        ],
    )
    everything = extract_pending_descriptions(session_factory, dry_run=True)
    assert everything.postings_considered == 3
    assert everything.descriptions_considered == 3

    singapore = extract_pending_descriptions(
        session_factory, dry_run=True, location="singapore"
    )
    assert singapore.location == "singapore"
    assert singapore.postings_considered == 2
    assert singapore.descriptions_considered == 2
    assert singapore.descriptions_pending == 2

    senior_only = extract_pending_descriptions(
        session_factory, dry_run=True, role_title_regex="senior"
    )
    assert senior_only.role_title_regex == "senior"
    assert senior_only.postings_considered == 1
    assert senior_only.descriptions_considered == 1

    beta_only = extract_pending_descriptions(
        session_factory, dry_run=True, companies=("Beta",)
    )
    assert beta_only.companies == ("Beta",)
    assert beta_only.postings_considered == 1

    combined = extract_pending_descriptions(
        session_factory,
        dry_run=True,
        location="singapore",
        role_title_regex="data analyst",
    )
    assert combined.postings_considered == 1
    assert combined.descriptions_considered == 1

    with pytest.raises(ValueError, match="invalid role title regex"):
        extract_pending_descriptions(
            session_factory, dry_run=True, role_title_regex="("
        )

    extractor = FakeExtractor(
        {
            TEXT_B: _extraction_b(),
            TEXT_C: _extraction_c(),
            text_d: parse_extraction(
                json.dumps(
                    {
                        "role": {"role": "Data Analyst", "evidence": "Senior Data Analyst"},
                        "seniority": {"seniority": "Senior", "evidence": "Senior Data Analyst"},
                        "experience": None,
                        "required_skills": [{"skill": "SQL", "evidence": "SQL reports"}],
                        "preferred_skills": [],
                    }
                ),
                text_d,
            ),
        }
    )
    limited = extract_pending_descriptions(
        session_factory, extractor=extractor, location="Singapore", limit=1
    )
    assert limited.descriptions_requested == 1
    assert limited.extracted == 1
    assert len(extractor.calls) == 1
    remaining = extract_pending_descriptions(
        session_factory, dry_run=True, location="Singapore"
    )
    assert remaining.descriptions_pending == 1
    # Posting outside the location filter was not extracted.
    assert extract_pending_descriptions(
        session_factory, dry_run=True, companies=("Beta",)
    ).descriptions_pending == 1


def test_skill_evidence_tokenization_ignores_sentence_periods_but_keeps_names():
    from techstack.extraction import skill_evidence_supported

    assert skill_evidence_supported("Python", "Experience with Python.")
    assert skill_evidence_supported("Python.", "Experience with Python.")
    assert skill_evidence_supported("Node.js", "Build APIs with Node.js.")
    assert skill_evidence_supported(".NET", "Services run on .NET.")
    assert skill_evidence_supported("SQL", "Requirements: SQL, Python, and Docker.")
    assert not skill_evidence_supported("Rust", "Experience with Python.")

    description = (
        "Experience with Python. Node.js and .NET are used for backend services."
    )
    result = parse_extraction(
        json.dumps(
            {
                "role": None,
                "seniority": None,
                "experience": None,
                "required_skills": [
                    {"skill": "Python", "evidence": "Experience with Python."},
                    {
                        "skill": "Node.js",
                        "evidence": "Node.js and .NET are used for backend services.",
                    },
                    {"skill": ".NET", "evidence": "Node.js and .NET are used for backend services."},
                ],
                "preferred_skills": [],
            }
        ),
        description,
    )
    assert [(s.skill_key, s.skill_name) for s in result.required_skills] == [
        ("python", "Python"),
        ("node.js", "Node.js"),
        (".net", ".NET"),
    ]
    assert result.required_skills[0].evidence_text == "Experience with Python."


def test_skill_name_validation_rejects_overbroad_phrases_but_accepts_labels():
    accepted = [
        "RAG",
        "LLM",
        "Python",
        "system design",
        "CI/CD",
        "A/B testing",
        "Alibaba Cloud PAI/EAS",
        "model performance optimization",
        "MCP server authoring",
        "infrastructure as code",
        "low-latency data stores",
        "agentic development tools",
        "knowledge graph",
        "LLM applications",
        "insecure tool usage",
        "LoRA/QLoRA",
        "AI/LLM-powered applications",
        "human-in-the-loop approval",
        "query understanding",
        "continuous integration and delivery",
    ]
    for name in accepted:
        assert skill_name_issue(name) is None, name

    rejected = {
        "production LLM applications": "requirement wording",
        "hands-on experience optimizing model performance": "characters",
        "Content domain experience": "ends with non-skill word",
        "open-source contributions": "requirement wording",
        "education": "ends with non-skill word",
        "publication record": "ends with non-skill word",
        "content-related user-facing applications": "characters",
        "RAG/memory": "with '/'",
        "middleware/hook systems": "with '/'",
        "prompt/context engineering": "with '/'",
        "government/cloud-restricted environments": "characters",
        "large-scale application development": "requirement wording",
        "Python and SQL": "with 'and'",
        "prompt eval models train infer run": "more than 5 words",
        "internationalization localization orchestration frameworks": "characters",
    }
    for name, reason in rejected.items():
        issue = skill_name_issue(name)
        assert issue is not None and reason in issue, name

    labels_path = (
        Path(__file__).resolve().parents[1] / "evaluation" / "hand_labels.yaml"
    )
    raw = yaml.safe_load(labels_path.read_text(encoding="utf-8"))
    for item in raw["labels"]:
        for key in ("required_skills", "preferred_skills"):
            for name in item.get(key, []):
                assert skill_name_issue(name) is None, name


def test_parse_extraction_filters_overbroad_skill_names_and_reports_them():
    description = (
        "You will build production LLM applications with Python and large-scale "
        "application development for internal teams."
    )
    payload = {
        "role": None,
        "seniority": None,
        "experience": None,
        "required_skills": [
            {
                "skill": "production LLM applications",
                "evidence": "production LLM applications",
            },
            {"skill": "Python", "evidence": "Python"},
        ],
        "preferred_skills": [],
    }
    result = parse_extraction(json.dumps(payload), description)
    assert [skill.skill_name for skill in result.required_skills] == ["Python"]
    assert [(item.raw_skill, item.requirement) for item in result.rejected_skills] == [
        ("production LLM applications", "required skill")
    ]
    assert "requirement wording" in result.rejected_skills[0].reason

    # Shape filtering must not hide evidence failures for accepted skill names.
    payload["required_skills"] = [
        {"skill": "Python", "evidence": "Python"},
        {"skill": "RAG", "evidence": "Python"},
    ]
    with pytest.raises(
        ExtractionValidationError, match="not supported by its evidence quote"
    ):
        parse_extraction(json.dumps(payload), description)

    # Filtering every skill still refuses to cache an empty extraction.
    payload["required_skills"] = [payload["required_skills"][0]]
    payload["required_skills"] = [
        {
            "skill": "production LLM applications",
            "evidence": "production LLM applications",
        }
    ]
    with pytest.raises(ExtractionValidationError, match="extraction is empty"):
        parse_extraction(json.dumps(payload), description)


def test_extraction_prompt_requires_grounded_short_single_skills():
    prompt = EXTRACTION_SYSTEM_PROMPT.lower()
    assert "one to four words" in prompt
    assert "must be grounded in its evidence quote" in prompt
    assert "do not paraphrase" in prompt
    assert "one skill per item" in prompt
    assert "open-source projects" in prompt
    assert "vague umbrella phrases" in prompt
    assert "conversational chatbots" in prompt
    assert "do not infer" in prompt


def test_evidence_support_rejects_three_pilot_paraphrases():
    assert not skill_evidence_supported(
        "conversational AI",
        "Lead the design, development, and lifecycle management for conversational "
        "Chatbots products for enterprise and consumer use cases.",
    )
    assert not skill_evidence_supported(
        "attack attribution",
        "Hands-on delivery of LLM-agent-based automated alert triage, attribution, "
        "or an intelligent SOC.",
    )
    assert not skill_evidence_supported(
        "agentic AI",
        "Hands-on experience building and shipping at least one agentic or "
        "LLM-powered application.",
    )
    assert skill_evidence_supported(
        "conversational chatbots",
        "Lead the design, development, and lifecycle management for conversational "
        "Chatbots products for enterprise and consumer use cases.",
    )
    assert skill_evidence_supported(
        "alert triage",
        "Hands-on delivery of LLM-agent-based automated alert triage, attribution, "
        "or an intelligent SOC.",
    )
    assert skill_evidence_supported(
        "agentic applications",
        "Hands-on experience building and shipping at least one agentic or "
        "LLM-powered application.",
    )
    assert skill_evidence_supported(
        "LLM pretraining dynamics",
        "Deep understanding of transformer architectures, large language model "
        "pretraining dynamics, and post-training methodology",
    )
    assert skill_evidence_supported(
        "RAG pipelines",
        "Build retrieval-augmented generation pipelines.",
    )
    assert skill_evidence_supported(
        "continuous delivery",
        "Use automated testing, continuous integration and delivery, monitoring "
        "and secure development practices.",
    )


def test_required_skill_wins_when_listed_in_both_requirement_lists():
    description = (
        "Python is required for the role. PostgreSQL is a plus. Python is also "
        "preferred for this team."
    )
    result = parse_extraction(
        json.dumps(
            {
                "role": None,
                "seniority": None,
                "experience": None,
                "required_skills": [
                    {"skill": "Python", "evidence": "Python is required for the role."}
                ],
                "preferred_skills": [
                    {"skill": "Python", "evidence": "Python is also preferred for this team."},
                    {"skill": "PostgreSQL", "evidence": "PostgreSQL is a plus."},
                ],
            }
        ),
        description,
    )
    assert [s.skill_key for s in result.required_skills] == ["python"]
    assert [s.skill_key for s in result.preferred_skills] == ["postgresql"]
    assert result.required_skills[0].evidence_text == "Python is required for the role."
    assert result.preferred_skills[0].evidence_text == "PostgreSQL is a plus."


def test_limited_extraction_advances_past_failed_descriptions(session_factory):
    _seed(session_factory, _sample_jobs())
    extractor = FakeExtractor(
        {
            TEXT_A: _extraction_a(),
            TEXT_B: _extraction_b(),
            TEXT_C: ExtractionValidationError("permanent validation failure"),
        }
    )
    totals = {"extracted": 0, "failed": 0}
    for _ in range(3):
        summary = extract_pending_descriptions(
            session_factory, extractor=extractor, limit=1
        )
        totals["extracted"] += summary.extracted
        totals["failed"] += summary.failed
    assert totals == {"extracted": 2, "failed": 1}
    assert len(extractor.calls) == 3

    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 2
        failure = session.scalars(select(ExtractionFailure)).one()
        assert failure.attempts == 1
        assert "permanent validation failure" in failure.last_error

    plan = extract_pending_descriptions(
        session_factory, dry_run=True, limit=1
    )
    assert plan.descriptions_pending == 1
    assert plan.previously_failed == 1
    assert plan.skipped_failed == 1
    assert plan.descriptions_requested == 0
    assert plan.recorded_failures[0].attempts == 1

    skipped = extract_pending_descriptions(
        session_factory, extractor=extractor, limit=1
    )
    assert skipped.descriptions_requested == 0
    assert skipped.previously_failed == 1
    assert skipped.skipped_failed == 1
    assert len(extractor.calls) == 3

    extractor.responses[TEXT_C] = _extraction_c()
    retried = extract_pending_descriptions(
        session_factory, extractor=extractor, limit=1, retry_failed=True
    )
    assert retried.descriptions_requested == 1
    assert retried.extracted == 1
    assert retried.failed == 0
    assert retried.previously_failed == 0
    assert retried.recorded_failures == ()
    assert len(extractor.calls) == 4
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 3
        assert session.scalar(select(func.count(ExtractionFailure.id))) == 0


def _seed_cached_skills(
    session_factory,
    *,
    description_hash: str,
    extraction_version: str = "skills-v3",
    model: str = "deepseek-flash",
    required=(),
    preferred=(),
):
    with session_factory.begin() as session:
        extraction = PostingExtraction(
            description_hash=description_hash,
            extraction_version=extraction_version,
            model=model,
            extracted_at=BASE_TIME,
        )
        extraction.skills = [
            ExtractionSkill(
                skill_key=skill_key,
                skill_name=skill_name,
                raw_skill=raw_skill,
                requirement="required",
                evidence_text=evidence_text,
            )
            for skill_key, skill_name, raw_skill, evidence_text in required
        ] + [
            ExtractionSkill(
                skill_key=skill_key,
                skill_name=skill_name,
                raw_skill=raw_skill,
                requirement="preferred",
                evidence_text=evidence_text,
            )
            for skill_key, skill_name, raw_skill, evidence_text in preferred
        ]
        session.add(extraction)


def _skill_rows(session_factory):
    with session_factory() as session:
        rows = session.scalars(
            select(ExtractionSkill).order_by(ExtractionSkill.id)
        ).all()
        return [
            (
                row.requirement,
                row.skill_key,
                row.skill_name,
                row.raw_skill,
                row.evidence_text,
            )
            for row in rows
        ]


def test_renormalize_cached_skills_rekeys_aliases_and_preserves_raw_evidence(
    session_factory,
):
    _seed_cached_skills(
        session_factory,
        description_hash="rekey",
        required=[
            (
                "llm application development",
                "LLM application development",
                "LLM application development",
                "Build LLM application development",
            )
        ],
        preferred=[("k8s", "k8s", "k8s", "k8s clusters")],
    )

    summary = renormalize_cached_skills(session_factory)
    assert (
        summary.scanned,
        summary.updated,
        summary.duplicate_rows_deleted,
        summary.preferred_rows_deleted,
        summary.unchanged,
    ) == (2, 2, 0, 0, 0)
    assert _skill_rows(session_factory) == [
        (
            "required",
            "llm applications",
            "LLM applications",
            "LLM application development",
            "Build LLM application development",
        ),
        ("preferred", "kubernetes", "Kubernetes", "k8s", "k8s clusters"),
    ]


def test_renormalize_cached_skills_merges_duplicate_rows(session_factory):
    _seed_cached_skills(
        session_factory,
        description_hash="dup",
        required=[
            (
                "ai llm powered applications",
                "AI/LLM-powered applications",
                "AI/LLM-powered applications",
                "Build AI/LLM-powered applications",
            ),
            (
                "llm applications",
                "LLM applications",
                "LLM applications",
                "LLM applications",
            ),
        ],
    )

    summary = renormalize_cached_skills(session_factory)
    assert (
        summary.scanned,
        summary.updated,
        summary.duplicate_rows_deleted,
        summary.preferred_rows_deleted,
        summary.unchanged,
    ) == (2, 1, 1, 0, 0)
    assert _skill_rows(session_factory) == [
        (
            "required",
            "llm applications",
            "LLM applications",
            "AI/LLM-powered applications",
            "Build AI/LLM-powered applications",
        )
    ]


def test_renormalize_cached_skills_required_wins_over_preferred(
    session_factory,
):
    _seed_cached_skills(
        session_factory,
        description_hash="conflict",
        required=[("k8s", "k8s", "k8s", "Kubernetes clusters")],
        preferred=[
            ("kubernetes", "Kubernetes", "Kubernetes", "Kubernetes is preferred")
        ],
    )

    summary = renormalize_cached_skills(session_factory)
    assert (
        summary.scanned,
        summary.updated,
        summary.duplicate_rows_deleted,
        summary.preferred_rows_deleted,
        summary.unchanged,
    ) == (2, 1, 0, 1, 0)
    assert _skill_rows(session_factory) == [
        ("required", "kubernetes", "Kubernetes", "k8s", "Kubernetes clusters")
    ]


def test_renormalize_cached_skills_dry_run_leaves_database_unchanged(
    session_factory,
):
    _seed_cached_skills(
        session_factory,
        description_hash="dry",
        required=[
            ("k8s", "k8s", "k8s", "k8s clusters"),
            ("kubernetes", "Kubernetes", "Kubernetes", "Kubernetes clusters"),
        ],
        preferred=[
            ("kubernetes", "Kubernetes", "Kubernetes", "Kubernetes is preferred")
        ],
    )
    before = _skill_rows(session_factory)

    dry = renormalize_cached_skills(session_factory, dry_run=True)
    assert (
        dry.scanned,
        dry.updated,
        dry.duplicate_rows_deleted,
        dry.preferred_rows_deleted,
        dry.unchanged,
    ) == (3, 1, 1, 1, 0)
    assert dry.dry_run is True
    assert _skill_rows(session_factory) == before

    applied = renormalize_cached_skills(session_factory)
    assert (
        applied.scanned,
        applied.updated,
        applied.duplicate_rows_deleted,
        applied.preferred_rows_deleted,
        applied.unchanged,
    ) == (3, 1, 1, 1, 0)
    assert applied.dry_run is False
    assert _skill_rows(session_factory) == [
        ("required", "kubernetes", "Kubernetes", "k8s", "k8s clusters")
    ]


def test_renormalize_cached_skills_is_idempotent(session_factory):
    _seed_cached_skills(
        session_factory,
        description_hash="idempotent",
        required=[
            ("k8s", "k8s", "k8s", "k8s clusters"),
            ("python", "Python", "Python", "Python required"),
        ],
    )
    first = renormalize_cached_skills(session_factory)
    assert (
        first.scanned,
        first.updated,
        first.unchanged,
    ) == (2, 1, 1)
    after_first = _skill_rows(session_factory)

    second = renormalize_cached_skills(session_factory)
    assert (
        second.scanned,
        second.updated,
        second.duplicate_rows_deleted,
        second.preferred_rows_deleted,
        second.unchanged,
    ) == (2, 0, 0, 0, 2)
    assert _skill_rows(session_factory) == after_first


def test_renormalize_cached_skills_filters_by_version_and_model(
    session_factory,
):
    _seed_cached_skills(
        session_factory,
        description_hash="a-v3-flash",
        extraction_version="skills-v3",
        model="deepseek-flash",
        required=[("k8s", "k8s", "k8s", "k8s clusters")],
    )
    _seed_cached_skills(
        session_factory,
        description_hash="b-v3-pro",
        extraction_version="skills-v3",
        model="deepseek-v4-pro",
        required=[("k8s", "k8s", "k8s", "k8s clusters")],
    )
    _seed_cached_skills(
        session_factory,
        description_hash="c-v4-flash",
        extraction_version="skills-v4",
        model="deepseek-flash",
        required=[("k8s", "k8s", "k8s", "k8s clusters")],
    )

    summary = renormalize_cached_skills(
        session_factory,
        extraction_version="skills-v3",
        model="deepseek-flash",
    )
    assert (
        summary.scanned,
        summary.updated,
        summary.unchanged,
    ) == (1, 1, 0)
    with session_factory() as session:
        result = session.execute(
            select(
                PostingExtraction.description_hash,
                ExtractionSkill.skill_key,
                ExtractionSkill.skill_name,
            )
            .join(
                ExtractionSkill,
                ExtractionSkill.extraction_id == PostingExtraction.id,
            )
            .order_by(PostingExtraction.description_hash)
        ).all()
    assert result == [
        ("a-v3-flash", "kubernetes", "Kubernetes"),
        ("b-v3-pro", "k8s", "k8s"),
        ("c-v4-flash", "k8s", "k8s"),
    ]

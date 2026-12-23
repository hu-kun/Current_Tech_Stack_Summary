from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.duplicates import detect_duplicates, set_candidate_status
from techstack.extraction import EXTRACTION_VERSION
from techstack.greenhouse import FetchError
from techstack.models import (
    DuplicateCandidate,
    ExtractionSkill,
    JobPosting,
    PostingExtraction,
)
from techstack.report import ReportFilters
from techstack.skills import (
    SkillReportOptions,
    build_skill_report,
    render_skill_report_text,
)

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
MISSING_DESCRIPTION = (
    "<p>AI Engineer role with no extraction cached yet, focused on evaluations "
    "and data tooling.</p>"
)


def _seed(session_factory, jobs, start_time=BASE_TIME):
    payload = make_payload("alpha", jobs)
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", payload)
    return collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(start_time),
    )


def _base_jobs():
    return [
        make_job(posting_id=10, title="AI Engineer", location="Singapore", company="Alpha", content=AI_DESCRIPTION, url="https://example.test/jobs/10"),
        make_job(posting_id=11, title="AI Engineer", location="Singapore", company="Alpha", content=AI_DESCRIPTION, url="https://example.test/jobs/11"),
        make_job(posting_id=12, title="Data Scientist", location="Singapore", company="Alpha", content=DS_DESCRIPTION, url="https://example.test/jobs/12"),
        make_job(posting_id=13, title="AI Engineer", location="Singapore", company="Alpha", content=MISSING_DESCRIPTION, url="https://example.test/jobs/13"),
    ]


def _store_extraction(
    session,
    posting: JobPosting,
    *,
    role: str,
    required: list[tuple[str, str]],
    preferred: list[tuple[str, str]],
):
    extraction = PostingExtraction(
        description_hash=posting.description_hash,
        extraction_version=EXTRACTION_VERSION,
        model="deepseek-flash",
        extracted_at=BASE_TIME,
        role=role,
        role_evidence=posting.description_text[:20],
    )
    extraction.skills = [
        ExtractionSkill(
            skill_key=skill_key,
            skill_name=skill_name,
            raw_skill=skill_name,
            requirement="required",
            evidence_text=posting.description_text[:15],
        )
        for skill_key, skill_name in required
    ] + [
        ExtractionSkill(
            skill_key=skill_key,
            skill_name=skill_name,
            raw_skill=skill_name,
            requirement="preferred",
            evidence_text=posting.description_text[:15],
        )
        for skill_key, skill_name in preferred
    ]
    session.add(extraction)


def _seed_scenario(session_factory, jobs=None):
    jobs = jobs or _base_jobs()
    _seed(session_factory, jobs)
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        by_source = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        candidate = session.scalars(select(DuplicateCandidate)).first()
        if candidate is not None:
            with session_factory.begin() as write_session:
                set_candidate_status(write_session, candidate.id, "confirmed")
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        _store_extraction(
            session,
            postings["10"],
            role="AI Engineer",
            required=[("python", "Python"), ("rag", "RAG")],
            preferred=[("docker", "Docker")],
        )
        _store_extraction(
            session,
            postings["12"],
            role="Data Scientist",
            required=[("sql", "SQL")],
            preferred=[("python", "Python")],
        )
    return by_source


def _build(session_factory, **options):
    filters = options.pop("filters", ReportFilters(location="Singapore"))
    with session_factory() as session:
        return build_skill_report(
            session,
            configured_boards=[BOARD],
            options=SkillReportOptions(filters=filters, **options),
            generated_at=BASE_TIME,
        )


def _skills_by_key(report_or_section) -> dict[str, dict]:
    return {row["skill_key"]: row for row in report_or_section["skills"]}


def test_skill_report_uses_active_denominator_and_confirmed_groups(session_factory):
    _seed_scenario(session_factory)
    report = _build(session_factory)
    sample = report["sample"]
    assert sample["postings_total"] == 4
    assert sample["postings_included"] == 4
    assert sample["deduplicated_postings_total"] == 3
    assert sample["collapsed_group_count"] == 1
    assert sample["conflicted_group_count"] == 0
    assert sample["extracted_postings"] == 2
    assert sample["missing_extractions"] == 1
    assert report["denominator"]["postings"] == 3

    skills = _skills_by_key(report)
    assert set(skills) == {"python", "rag", "sql", "docker"}
    assert report["skills"][0]["skill_key"] == "python"
    assert skills["python"]["required_count"] == 1
    assert skills["python"]["preferred_count"] == 1
    assert skills["python"]["any_count"] == 2
    assert skills["python"]["required_share"] == 0.3333
    assert skills["python"]["preferred_share"] == 0.3333
    assert skills["python"]["any_share"] == 0.6667
    assert skills["python"]["required_examples"][0]["url"] == "https://example.test/jobs/10"
    assert skills["python"]["preferred_examples"][0]["url"] == "https://example.test/jobs/12"
    assert skills["rag"]["required_count"] == 1
    assert skills["docker"]["preferred_count"] == 1
    assert skills["docker"]["required_count"] == 0

    trend = report["trend"]
    assert trend["period"] == "month"
    assert len(trend["periods"]) == 1
    period = trend["periods"][0]
    assert period["period"] == "2026-12"
    assert period["postings"] == 3
    assert period["extracted_postings"] == 2
    assert period["missing_extractions"] == 1
    assert period["successful_board_fetches"] == 1
    assert period["failed_board_fetches"] == 0
    assert period["collection_failures"] == 0
    assert period["sparse_coverage"] is False
    assert _skills_by_key(period)["python"]["required_count"] == 1

    by_location = {group["name"]: group for group in report["breakdowns"]["by_location"]}
    assert by_location["Singapore"]["postings"] == 3
    assert by_location["Singapore"]["extracted_postings"] == 2
    by_role = {group["name"]: group for group in report["breakdowns"]["by_role"]}
    assert set(by_role) == {"AI Engineer", "Data Scientist", "(unknown)"}
    assert by_role["AI Engineer"]["postings"] == 1
    assert _skills_by_key(by_role["AI Engineer"])["python"]["required_count"] == 1
    assert by_role["Data Scientist"]["postings"] == 1
    assert by_role["(unknown)"]["missing_extractions"] == 1
    assert by_role["(unknown)"]["skills"] == []

    text = render_skill_report_text(report)
    assert "Skill frequency report - generated" in text
    assert "Denominator postings after duplicate groups: 3 (1 confirmed group(s) collapsed; 0 conflicted group(s) counted separately)" in text
    assert "Extraction coverage: 2 of 3 denominator postings extracted; 1 missing" in text
    assert "Trend by first-observed month" in text
    assert "2026-12: 3 denominator postings, 2 extracted, 1 missing; board fetches ok=1 failed=0" in text
    assert "By location" in text and "By role" in text
    assert "Python" in text


def test_skill_report_counts_conflicted_groups_separately(session_factory):
    jobs = _base_jobs() + [
        make_job(posting_id=14, title="AI Engineer", location="Singapore", company="Alpha", content=AI_DESCRIPTION, url="https://example.test/jobs/14")
    ]
    _seed(session_factory, jobs)
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        by_source = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        candidates = {
            (candidate.posting_a.source_posting_id, candidate.posting_b.source_posting_id): candidate.id
            for candidate in session.scalars(select(DuplicateCandidate)).all()
        }
    pair_10_11 = candidates[("10", "11")]
    pair_10_14 = candidates[("10", "14")]
    pair_11_14 = candidates[("11", "14")]
    with session_factory.begin() as session:
        set_candidate_status(session, pair_10_11, "confirmed")
        set_candidate_status(session, pair_10_14, "confirmed")
        set_candidate_status(session, pair_11_14, "rejected")
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }
        _store_extraction(
            session,
            postings["10"],
            role="AI Engineer",
            required=[("python", "Python")],
            preferred=[],
        )
        _store_extraction(
            session,
            postings["12"],
            role="Data Scientist",
            required=[("sql", "SQL")],
            preferred=[],
        )
    report = _build(session_factory)
    sample = report["sample"]
    assert sample["postings_included"] == 5
    assert sample["deduplicated_postings_total"] == 5
    assert sample["collapsed_group_count"] == 0
    assert sample["conflicted_group_count"] == 1
    assert sample["extracted_postings"] == 4
    python = _skills_by_key(report)["python"]
    assert python["required_count"] == 3  # postings 10, 11, 14 counted individually
    assert python["required_share"] == 0.6


def test_skill_report_marks_failed_collection_periods(session_factory):
    _seed_scenario(session_factory)
    fetcher = FakeFetcher()
    fetcher.set_error("alpha", FetchError("board 'alpha' returned HTTP 503", http_status=503))
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME + timedelta(days=1)),
    )
    report = _build(session_factory)
    period = report["trend"]["periods"][0]
    assert period["failed_board_fetches"] == 1
    assert period["collection_failures"] == 1
    assert period["successful_board_fetches"] == 1
    assert period["sparse_coverage"] is False
    text = render_skill_report_text(report)
    assert "collection failures: 1" in text


def test_skill_report_options_and_validation(session_factory):
    _seed_scenario(session_factory)
    report = _build(session_factory, top_n=1)
    assert len(report["skills"]) == 1
    report_all = _build(session_factory, top_n=0)
    assert len(report_all["skills"]) == 4
    weekly = _build(session_factory, period="week")
    assert weekly["trend"]["period"] == "week"
    with session_factory() as session:
        for kwargs, message in (
            ({"top_n": -1}, "top"),
            ({"period": "day"}, "period"),
        ):
            try:
                build_skill_report(
                    session,
                    configured_boards=[BOARD],
                    options=SkillReportOptions(
                        filters=ReportFilters(location="Singapore"), **kwargs
                    ),
                )
            except ValueError as exc:
                assert message in str(exc)
            else:
                raise AssertionError("expected ValueError")
    with session_factory() as session:
        try:
            build_skill_report(
                session,
                configured_boards=[BOARD],
                options=SkillReportOptions(
                    filters=ReportFilters(role_title_regex="("),
                ),
            )
        except ValueError as exc:
            assert "invalid role title regex" in str(exc)
        else:
            raise AssertionError("expected ValueError")


def test_cli_skills_text_and_json(session_factory, database_url, tmp_path, capsys):
    _seed_scenario(session_factory)
    config_path = tmp_path / "boards.yaml"
    config_path.write_text(
        "boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8"
    )
    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "skills",
            "--location",
            "Singapore",
            "--all-roles",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sample"]["deduplicated_postings_total"] == 3
    assert _skills_by_key(report)["python"]["required_count"] == 1
    assert report["filters"]["location"] == "Singapore"
    assert report["filters"]["role_title_regex"] is None

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "skills",
            "--location",
            "Singapore",
            "--all-roles",
            "--top",
            "2",
        ]
    )
    assert exit_code == 0
    text = capsys.readouterr().out
    assert "Skill frequency report - generated" in text
    assert "Denominator postings after duplicate groups: 3" in text
    assert "Trend by first-observed month" in text

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "skills",
            "--role-regex",
            "(",
        ]
    )
    assert exit_code == 1
    assert "invalid role title regex" in capsys.readouterr().err

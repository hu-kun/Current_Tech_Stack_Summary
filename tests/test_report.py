from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import func, select

from techstack.collector import collect
from techstack.config import BoardConfig, load_config
from techstack.greenhouse import FetchError
from techstack.models import JobPosting
from techstack.report import ReportFilters, build_report, render_text_report

BOARDS = [BoardConfig(token="alpha", company="Alpha"), BoardConfig(token="beta", company="Beta")]
CONFIGURED = [*BOARDS, BoardConfig(token="gamma", company="Gamma")]
ROLE_REGEX = r"(?<![a-z0-9])(ai|ml|machine learning|data scien(ce|tist))(?![a-z0-9])"
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
GENERATED_AT = datetime(2026, 12, 23, 6, 0, 0, tzinfo=timezone.utc)


def _payloads() -> dict[str, object]:
    return {
        "alpha": make_payload(
            "alpha",
            [
                make_job(posting_id=1, title="AI Engineer", location="Singapore", company="Alpha", url="https://example.test/alpha/1"),
                make_job(posting_id=2, title="Senior Machine Learning Engineer", location="Singapore, Singapore", company="Alpha", url="https://example.test/alpha/2"),
                make_job(posting_id=3, title="Account Executive", location="Singapore", company="Alpha", url="https://example.test/alpha/3"),
                make_job(posting_id=4, title="Data Scientist", location="Remote - APAC", company="Alpha", url="https://example.test/alpha/4", first_published=None, updated_at=None),
                make_job(posting_id=5, title="AI Programme Manager", location="Singapore", company="Alpha", url="https://example.test/alpha/5"),
            ],
        ),
        "beta": make_payload(
            "beta",
            [
                make_job(posting_id=10, title="ML Engineer", location="Hong Kong; Singapore", company="Beta", url="https://example.test/beta/10"),
                make_job(posting_id=11, title="Backend Engineer", location="Hong Kong; Singapore", company="Beta", url="https://example.test/beta/11"),
                make_job(posting_id=12, title="Data Scientist", location="Hong Kong", company="Beta", url="https://example.test/beta/12"),
            ],
        ),
    }


def _seed(session_factory, payloads=None, *, start_time=BASE_TIME, boards=BOARDS):
    fetcher = FakeFetcher()
    for token, payload in (payloads or _payloads()).items():
        fetcher.set_payload(token, payload)  # type: ignore[arg-type]
    return collect(
        source="greenhouse",
        boards=boards,
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(start_time),
    )


def _report(session_factory, filters: ReportFilters, configured=CONFIGURED):
    with session_factory() as session:
        return build_report(
            session,
            configured_boards=configured,
            filters=filters,
            generated_at=GENERATED_AT,
        )


def test_report_default_filters_and_sample_counts(session_factory):
    _seed(session_factory)
    report = _report(
        session_factory,
        ReportFilters(location="Singapore", role_title_regex=ROLE_REGEX),
    )

    assert report["generated_at"] == "2026-12-23T06:00:00Z"
    assert report["filters"] == {
        "location": "Singapore",
        "role_title_regex": ROLE_REGEX,
        "include_inactive": False,
        "companies": [],
        "limit": None,
    }
    assert any("may differ from publication dates" in note for note in report["notes"])

    coverage = report["coverage"]
    assert coverage["runs_total"] == 1
    assert coverage["latest_run"]["status"] == "succeeded"
    assert coverage["latest_run"]["boards_configured"] == 2
    assert coverage["latest_run"]["boards_succeeded"] == 2
    boards = {board["board_token"]: board for board in coverage["boards"]}
    assert set(boards) == {"alpha", "beta", "gamma"}
    assert boards["alpha"]["postings_total"] == 5
    assert boards["alpha"]["postings_active"] == 5
    assert boards["alpha"]["latest_attempt_status"] == "succeeded"
    assert boards["beta"]["postings_total"] == 3
    assert boards["gamma"]["latest_attempt_status"] is None
    assert boards["gamma"]["last_success_observed_at"] is None
    assert boards["gamma"]["postings_total"] == 0
    assert coverage["observation_period"]["first_observed_at"] is not None
    assert coverage["observation_period"]["last_observed_at"] is not None

    assert report["database"] == {
        "postings_total": 8,
        "postings_active": 8,
        "postings_not_listed": 0,
    }

    sample = report["sample"]
    assert sample["postings_total"] == 4
    assert sample["postings_active"] == 4
    assert sample["postings_inactive"] == 0
    assert sample["listings_shown"] == 4
    assert sample["by_company"] == [
        {"company": "Alpha", "count": 3, "active_count": 3},
        {"company": "Beta", "count": 1, "active_count": 1},
    ]
    locations = {item["location"]: item["count"] for item in sample["by_location"]}
    assert locations == {"Singapore": 2, "Singapore, Singapore": 1, "Hong Kong; Singapore": 1}
    assert sample["observation_period"]["first_observed_at"] is not None
    assert sample["observation_period"]["last_observed_at"] is not None

    titles = [posting["title"] for posting in report["postings"]]
    assert titles == [
        "AI Engineer",
        "AI Programme Manager",
        "Senior Machine Learning Engineer",
        "ML Engineer",
    ]
    first = report["postings"][0]
    assert first["company"] == "Alpha"
    assert first["url"] == "https://example.test/alpha/1"
    assert first["source_first_published_at"] == "2026-01-10T14:00:00Z"
    assert first["source_updated_at"] == "2026-02-01T15:00:00Z"
    assert first["first_observed_at"] == first["last_observed_at"]
    assert first["is_active"] is True
    assert first["observation_count"] == 1
    assert len(first["description_hash"]) == 64

    text = render_text_report(report)
    assert "Collection coverage" in text
    assert "Runs recorded: 1; latest run #1 succeeded (2/2 boards succeeded)" in text
    assert "LATEST FETCH FAILED" not in text
    assert "gamma" in text and "never fetched" in text
    assert "Postings: 8 total, 8 currently listed, 0 no longer listed" in text
    assert "Matching postings (all statuses): 4 total (4 currently listed, 0 no longer listed)" in text
    assert "Included in sample (status filter applied): 4 postings" in text
    assert "By company: Alpha: 3 (3 listed); Beta: 1 (1 listed)" in text
    assert "Listings (4 shown of 4 matching postings)" in text
    assert "Senior Machine Learning Engineer" in text
    assert "https://example.test/alpha/1" in text
    assert "may differ from publication dates" in text


def test_report_excludes_unlisted_by_default_and_can_include_them(session_factory):
    payloads = _payloads()
    _seed(session_factory, payloads)
    alpha = payloads["alpha"]
    reduced_alpha = make_payload(
        "alpha",
        [
            make_job(posting_id=2, title="Senior Machine Learning Engineer", location="Singapore, Singapore", company="Alpha"),
            make_job(posting_id=3, title="Account Executive", location="Singapore", company="Alpha"),
            make_job(posting_id=4, title="Data Scientist", location="Remote - APAC", company="Alpha", first_published=None, updated_at=None),
            make_job(posting_id=5, title="AI Programme Manager", location="Singapore", company="Alpha"),
        ],
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", reduced_alpha)
    fetcher.set_payload("beta", payloads["beta"])
    collect(
        source="greenhouse",
        boards=BOARDS,
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME + timedelta(days=1)),
    )
    assert alpha is not None

    active_report = _report(
        session_factory,
        ReportFilters(location="Singapore", role_title_regex=ROLE_REGEX),
    )
    assert active_report["sample"]["postings_total"] == 4
    assert active_report["sample"]["postings_active"] == 3
    assert active_report["sample"]["postings_inactive"] == 1
    assert active_report["sample"]["listings_shown"] == 3
    assert "AI Engineer" not in [p["title"] for p in active_report["postings"]]

    all_report = _report(
        session_factory,
        ReportFilters(
            location="Singapore",
            role_title_regex=ROLE_REGEX,
            include_inactive=True,
        ),
    )
    assert all_report["sample"]["postings_total"] == 4
    assert all_report["sample"]["postings_active"] == 3
    assert all_report["sample"]["postings_inactive"] == 1
    rows = {posting["title"]: posting for posting in all_report["postings"]}
    assert rows["AI Engineer"]["is_active"] is False
    assert rows["AI Engineer"]["observation_count"] == 1
    assert "Listed" in render_text_report(all_report)
    assert "no " in render_text_report(all_report)


def test_report_limit_and_company_filter(session_factory):
    _seed(session_factory)
    limited = _report(
        session_factory,
        ReportFilters(location="Singapore", role_title_regex=ROLE_REGEX, limit=2),
    )
    assert limited["sample"]["postings_total"] == 4
    assert limited["sample"]["listings_shown"] == 2
    assert len(limited["postings"]) == 2
    assert limited["filters"]["limit"] == 2

    company = _report(
        session_factory,
        ReportFilters(
            location="Singapore",
            role_title_regex=ROLE_REGEX,
            companies=("Beta",),
        ),
    )
    assert company["sample"]["postings_total"] == 1
    assert company["sample"]["by_company"] == [
        {"company": "Beta", "count": 1, "active_count": 1}
    ]
    assert company["postings"][0]["title"] == "ML Engineer"


def test_report_location_none_and_literal_substring_matching(session_factory):
    _seed(session_factory)
    all_locations = _report(
        session_factory,
        ReportFilters(location=None, role_title_regex=ROLE_REGEX),
    )
    assert all_locations["sample"]["postings_total"] == 6
    titles = {posting["title"] for posting in all_locations["postings"]}
    assert "Data Scientist" in titles
    assert "Account Executive" not in titles

    wildcard = _report(
        session_factory,
        ReportFilters(location="Sing_pore", role_title_regex=ROLE_REGEX),
    )
    assert wildcard["sample"]["postings_total"] == 0
    percent = _report(
        session_factory,
        ReportFilters(location="%", role_title_regex=ROLE_REGEX),
    )
    assert percent["sample"]["postings_total"] == 0
    remote = _report(
        session_factory,
        ReportFilters(location="remote", role_title_regex=ROLE_REGEX),
    )
    assert remote["sample"]["postings_total"] == 1
    assert remote["postings"][0]["source_first_published_at"] is None
    assert "Remote - APAC" in render_text_report(remote)


def test_default_config_regex_requires_ai_keyword_and_engineering_role(session_factory):
    config = load_config()
    assert config.report_defaults.location == "Singapore"
    regex = config.report_defaults.role_title_regex
    assert regex
    payload = make_payload(
        "alpha",
        [
            make_job(posting_id=1, title="AI Agent Engineer", company="Alpha"),
            make_job(posting_id=2, title="AI Agent Product Manager", company="Alpha"),
            make_job(posting_id=3, title="Senior Machine Learning Engineer", company="Alpha"),
            make_job(posting_id=4, title="Applied AI Architect", company="Alpha"),
            make_job(posting_id=5, title="Thai Market Account Executive", company="Alpha"),
            make_job(posting_id=6, title="MLOps Developer", company="Alpha"),
            make_job(posting_id=7, title="Data Scientist", company="Alpha"),
            make_job(posting_id=8, title="Designer, AI Programme", company="Alpha"),
            make_job(posting_id=9, title="Principal AI Engineer, Chatbot Development", company="Alpha"),
            make_job(posting_id=10, title="Senior Software Engineer, Platform", company="Alpha"),
        ],
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", payload)
    collect(
        source="greenhouse",
        boards=[BoardConfig(token="alpha", company="Alpha")],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )
    report = _report(
        session_factory,
        ReportFilters(
            location=config.report_defaults.location,
            role_title_regex=regex,
        ),
    )
    assert {posting["title"] for posting in report["postings"]} == {
        "AI Agent Engineer",
        "Senior Machine Learning Engineer",
        "Applied AI Architect",
        "MLOps Developer",
        "Data Scientist",
        "Principal AI Engineer, Chatbot Development",
    }


def test_report_validates_filters(session_factory):
    with pytest.raises(ValueError, match="invalid role title regex"):
        _report(session_factory, ReportFilters(role_title_regex="("))
    with pytest.raises(ValueError, match="limit"):
        _report(session_factory, ReportFilters(limit=-1))


def test_empty_database_report(session_factory):
    report = _report(
        session_factory,
        ReportFilters(location="Singapore", role_title_regex=ROLE_REGEX),
    )
    assert report["coverage"]["runs_total"] == 0
    assert report["coverage"]["latest_run"] is None
    assert report["coverage"]["observation_period"] == {
        "first_observed_at": None,
        "last_observed_at": None,
    }
    assert report["database"] == {
        "postings_total": 0,
        "postings_active": 0,
        "postings_not_listed": 0,
    }
    assert report["sample"]["postings_total"] == 0
    assert report["sample"]["by_company"] == []
    assert report["postings"] == []
    text = render_text_report(report)
    assert "No collection runs recorded yet." in text
    assert "No postings match the current filters." in text


def test_report_flags_failed_latest_board_fetch(session_factory):
    _seed(session_factory)
    first_observed = None
    with session_factory() as session:
        first_observed = session.scalar(select(func.max(JobPosting.last_observed_at)))

    failed_fetcher = FakeFetcher()
    failed_fetcher.set_error(
        "alpha", FetchError("board 'alpha' returned HTTP 503", http_status=503)
    )
    failed_fetcher.set_payload("beta", _payloads()["beta"])  # type: ignore[arg-type]
    collect(
        source="greenhouse",
        boards=BOARDS,
        session_factory=session_factory,
        fetcher=failed_fetcher,
        clock=FakeClock(BASE_TIME + timedelta(days=1)),
    )

    report = _report(
        session_factory,
        ReportFilters(location="Singapore", role_title_regex=ROLE_REGEX),
    )
    assert report["coverage"]["latest_run"]["status"] == "partial"
    assert "alpha" in report["coverage"]["latest_run"]["error_summary"]
    boards = {board["board_token"]: board for board in report["coverage"]["boards"]}
    assert boards["alpha"]["latest_attempt_status"] == "failed"
    assert "503" in boards["alpha"]["latest_attempt_error"]
    assert boards["alpha"]["last_success_observed_at"] is not None
    assert boards["alpha"]["postings_active"] == 5
    assert boards["beta"]["latest_attempt_status"] == "succeeded"
    assert first_observed is not None

    text = render_text_report(report)
    assert "LATEST FETCH FAILED" in text
    assert "! alpha: latest fetch failed" in text
    assert "Latest run errors:" in text

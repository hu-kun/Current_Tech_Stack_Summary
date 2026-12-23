from __future__ import annotations

from datetime import datetime, timezone

import pytest
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import func, select

from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.duplicates import (
    DEFAULT_THRESHOLDS,
    DuplicateReviewError,
    DuplicateThresholds,
    PostingSample,
    count_candidates,
    detect_duplicates,
    effective_status,
    find_duplicate_matches,
    group_confirmed_duplicates,
    jaccard,
    list_candidates,
    location_tokens,
    normalize_company,
    overlap_coefficient,
    posting_snapshot_hash,
    set_candidate_status,
    title_tokens,
    word_shingles,
)
from techstack.models import (
    DuplicateCandidate,
    JobPosting,
    PostingObservation,
    PostingVersion,
)
from techstack.report import ReportFilters, build_report, render_text_report

BOARD = BoardConfig(token="dup", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
ML_DESCRIPTION = (
    "<p>Build retrieval augmented generation pipelines with Python and PostgreSQL "
    "for customer support search. Evaluate answers with offline metrics and prompt "
    "tuning experiments.</p>"
)
ML_DESCRIPTION_EDITED = (
    "<p>Build retrieval augmented generation pipelines with Python and PostgreSQL "
    "for customer support search. Evaluate answers with offline metrics and prompt "
    "tuning experiments. Kubernetes experience is a plus.</p>"
)
PAYROLL_DESCRIPTION = (
    "<p>Manage regional payroll operations, statutory reporting, and vendor "
    "invoices for the Asia Pacific month-end close process.</p>"
)


def _seed(session_factory, jobs):
    payload = make_payload("dup", jobs)
    fetcher = FakeFetcher()
    fetcher.set_payload("dup", payload)
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )


def _posting_ids(session) -> dict[str, int]:
    return {
        posting.source_posting_id: posting.id
        for posting in session.scalars(select(JobPosting)).all()
    }


def _duplicate_jobs():
    return [
        make_job(
            posting_id=1,
            title="Machine Learning Engineer",
            location="Singapore",
            company="Alpha",
            content=ML_DESCRIPTION,
            url="https://example.test/jobs/1",
        ),
        make_job(
            posting_id=2,
            title="Machine Learning Engineer",
            location="Singapore",
            company="Alpha",
            content=ML_DESCRIPTION_EDITED,
            url="https://example.test/jobs/2",
        ),
        make_job(
            posting_id=3,
            title="Machine Learning Engineer",
            location="Singapore",
            company="Alpha",
            content=PAYROLL_DESCRIPTION,
            url="https://example.test/jobs/3",
        ),
        make_job(
            posting_id=4,
            title="Machine Learning Engineer",
            location="Hong Kong",
            company="Alpha",
            content=ML_DESCRIPTION,
            url="https://example.test/jobs/4",
        ),
        make_job(
            posting_id=5,
            title="Machine Learning Engineer",
            location="Singapore",
            company="Beta",
            content=ML_DESCRIPTION,
            url="https://example.test/jobs/5",
        ),
    ]


def test_text_normalization_and_similarity_helpers():
    assert normalize_company("  Acme, Inc. ") == "acme inc"
    assert title_tokens("Senior Machine-Learning Engineer!") == frozenset(
        {"senior", "machine", "learning", "engineer"}
    )
    assert title_tokens("Engineer for AI") == frozenset({"engineer", "ai"})
    assert location_tokens("Hong Kong, Hong Kong SAR; Singapore, Singapore") == frozenset(
        {"hong", "kong", "sar", "singapore"}
    )
    assert word_shingles("a b c", size=2) == frozenset({"a b", "b c"})
    assert word_shingles("a b c", size=5) == frozenset({"a b c"})
    assert word_shingles("a b c d e", size=5) == frozenset({"a b c d e"})
    assert word_shingles("") == frozenset()
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)
    assert jaccard(frozenset(), frozenset({"a"})) == 0.0
    assert overlap_coefficient(
        frozenset({"singapore"}), frozenset({"hong", "kong", "singapore"})
    ) == 1.0
    assert overlap_coefficient(
        frozenset({"a", "b"}), frozenset({"b", "c", "d"})
    ) == pytest.approx(0.5)
    assert overlap_coefficient(frozenset(), frozenset({"a"})) == 0.0


def test_find_duplicate_matches_requires_all_four_signals():
    samples = [
        PostingSample(1, "Alpha", "Machine Learning Engineer", "Singapore", ML_DESCRIPTION),
        PostingSample(2, "Alpha", "Machine Learning Engineer", "Singapore", ML_DESCRIPTION_EDITED),
        PostingSample(3, "Alpha", "Machine Learning Engineer", "Singapore", PAYROLL_DESCRIPTION),
        PostingSample(4, "Alpha", "Machine Learning Engineer", "Hong Kong", ML_DESCRIPTION),
        PostingSample(5, "Beta", "Machine Learning Engineer", "Singapore", ML_DESCRIPTION),
    ]
    matches = find_duplicate_matches(samples)
    assert [(match.posting_a_id, match.posting_b_id) for match in matches] == [(1, 2)]
    match = matches[0]
    assert match.title_similarity == 1.0
    assert match.location_similarity == 1.0
    assert 0.6 <= match.description_similarity < 1.0
    assert match.score == round(
        0.35 * match.title_similarity
        + 0.25 * match.location_similarity
        + 0.40 * match.description_similarity,
        4,
    )

    assert find_duplicate_matches(
        samples,
        thresholds=DuplicateThresholds(description=1.0),
    ) == []


def test_find_duplicate_matches_normalizes_company_title_and_location_overlap():
    samples = [
        PostingSample(
            10,
            "Acme, Inc.",
            "Staff Machine Learning Engineer",
            "Hong Kong; Singapore",
            ML_DESCRIPTION,
        ),
        PostingSample(
            11,
            "acme inc",
            "Senior Staff Machine Learning Engineer",
            "Hong Kong; Singapore; Taiwan",
            ML_DESCRIPTION,
        ),
    ]
    matches = find_duplicate_matches(samples)
    assert len(matches) == 1
    match = matches[0]
    assert (match.posting_a_id, match.posting_b_id) == (10, 11)
    assert match.title_similarity == 0.8
    assert match.location_similarity == 1.0
    assert match.description_similarity == 1.0
    assert match.score == 0.93


def test_find_duplicate_matches_is_conservative_for_missing_description_or_location():
    same_but_empty_description = [
        PostingSample(1, "Alpha", "ML Engineer", "Singapore", ""),
        PostingSample(2, "Alpha", "ML Engineer", "Singapore", ""),
    ]
    assert find_duplicate_matches(same_but_empty_description) == []
    same_but_blank_location = [
        PostingSample(1, "Alpha", "ML Engineer", "", ML_DESCRIPTION),
        PostingSample(2, "Alpha", "ML Engineer", "", ML_DESCRIPTION),
    ]
    assert find_duplicate_matches(same_but_blank_location) == []


def test_detect_duplicates_records_pending_candidates(session_factory):
    _seed(session_factory, _duplicate_jobs())
    summary = detect_duplicates(session_factory, clock=lambda: BASE_TIME)

    assert summary.postings_compared == 5
    assert summary.matches_found == 1
    assert summary.new_candidates == 1
    assert summary.rescored_candidates == 0
    assert summary.pending_total == 1
    assert summary.needs_review_total == 0
    assert summary.title_threshold == DEFAULT_THRESHOLDS.title
    assert summary.location_threshold == DEFAULT_THRESHOLDS.location
    assert summary.description_threshold == DEFAULT_THRESHOLDS.description

    with session_factory() as session:
        ids = _posting_ids(session)
        candidate = session.scalars(select(DuplicateCandidate)).one()
        assert candidate.posting_a_id == ids["1"]
        assert candidate.posting_b_id == ids["2"]
        assert candidate.posting_a_id < candidate.posting_b_id
        assert candidate.status == "pending"
        assert candidate.title_similarity == 1.0
        assert candidate.location_similarity == 1.0
        assert 0.6 <= candidate.description_similarity < 1.0
        assert candidate.first_flagged_at == BASE_TIME
        assert candidate.last_detected_at == BASE_TIME
        assert candidate.reviewed_at is None
        assert candidate.review_note is None
        assert count_candidates(session) == {
            "pending": 1,
            "needs_review": 0,
            "confirmed": 0,
            "rejected": 0,
        }


def test_detect_duplicates_preserves_review_decisions_and_adds_new_pairs(session_factory):
    _seed(session_factory, _duplicate_jobs())
    first_summary = detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    assert first_summary.pending_total == 1
    with session_factory() as session:
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()
        review_time = BASE_TIME
        with session_factory.begin() as open_session:
            set_candidate_status(
                open_session,
                candidate_id,
                "confirmed",
                note="same role",
                clock=lambda: review_time,
            )

    added_jobs = _duplicate_jobs() + [
        make_job(
            posting_id=20,
            title="Data Scientist",
            location="Singapore",
            company="Alpha",
            content=PAYROLL_DESCRIPTION,
            url="https://example.test/jobs/20",
        ),
        make_job(
            posting_id=21,
            title="Data Scientist",
            location="Singapore",
            company="Alpha",
            content=PAYROLL_DESCRIPTION,
            url="https://example.test/jobs/21",
        ),
    ]
    _seed(session_factory, added_jobs)
    second_time = datetime(2026, 12, 24, 5, 0, 0, tzinfo=timezone.utc)
    second_summary = detect_duplicates(session_factory, clock=lambda: second_time)
    assert second_summary.postings_compared == 7
    assert second_summary.matches_found == 2
    assert second_summary.new_candidates == 1
    assert second_summary.rescored_candidates == 1
    assert second_summary.pending_total == 1

    with session_factory() as session:
        ids = _posting_ids(session)
        candidates = {
            (c.posting_a_id, c.posting_b_id): c
            for c in session.scalars(select(DuplicateCandidate)).all()
        }
        confirmed = candidates[(ids["1"], ids["2"])]
        assert confirmed.status == "confirmed"
        assert confirmed.review_note == "same role"
        assert confirmed.reviewed_at == review_time
        assert confirmed.last_detected_at == second_time
        new_candidate = candidates[(ids["20"], ids["21"])]
        assert new_candidate.status == "pending"
        assert new_candidate.first_flagged_at == second_time
        assert new_candidate.last_detected_at == second_time

    detect_duplicates(session_factory, clock=lambda: second_time)
    with session_factory() as session:
        assert count_candidates(session) == {
            "pending": 1,
            "needs_review": 0,
            "confirmed": 1,
            "rejected": 0,
        }


def test_review_confirm_and_reject_preserve_postings_and_source_links(session_factory):
    _seed(session_factory, _duplicate_jobs())
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        posting_snapshot = [
            tuple(row)
            for row in session.execute(
                select(
                    JobPosting.id,
                    JobPosting.source,
                    JobPosting.source_posting_id,
                    JobPosting.board_token,
                    JobPosting.company,
                    JobPosting.title,
                    JobPosting.location,
                    JobPosting.url,
                    JobPosting.description_hash,
                    JobPosting.description_text,
                    JobPosting.source_first_published_at,
                    JobPosting.source_updated_at,
                    JobPosting.first_observed_at,
                    JobPosting.last_observed_at,
                    JobPosting.is_active,
                    JobPosting.first_seen_run_id,
                    JobPosting.last_seen_run_id,
                ).order_by(JobPosting.id)
            ).all()
        ]
        version_count = session.scalar(select(func.count(PostingVersion.id)))
        observation_count = session.scalar(select(func.count(PostingObservation.id)))
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()

    review_time = datetime(2026, 12, 23, 6, 0, 0, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        confirmed = set_candidate_status(
            session,
            candidate_id,
            "confirmed",
            note="  same role  ",
            clock=lambda: review_time,
        )
        assert confirmed.status == "confirmed"
        assert confirmed.review_note == "same role"
        assert confirmed.reviewed_at == review_time
        assert confirmed.posting_a.url == "https://example.test/jobs/1"
        assert confirmed.posting_b.url == "https://example.test/jobs/2"

    with session_factory() as session:
        assert list_candidates(session, status="confirmed")[0].id == candidate_id
        assert list_candidates(session, status="pending") == []
        assert list_candidates(session, status="all")[0].id == candidate_id
        assert list_candidates(session, status="all", limit=0) == []

    with session_factory() as session:
        after_snapshot = [
            tuple(row)
            for row in session.execute(
                select(
                    JobPosting.id,
                    JobPosting.source,
                    JobPosting.source_posting_id,
                    JobPosting.board_token,
                    JobPosting.company,
                    JobPosting.title,
                    JobPosting.location,
                    JobPosting.url,
                    JobPosting.description_hash,
                    JobPosting.description_text,
                    JobPosting.source_first_published_at,
                    JobPosting.source_updated_at,
                    JobPosting.first_observed_at,
                    JobPosting.last_observed_at,
                    JobPosting.is_active,
                    JobPosting.first_seen_run_id,
                    JobPosting.last_seen_run_id,
                ).order_by(JobPosting.id)
            ).all()
        ]
        assert after_snapshot == posting_snapshot
        assert session.scalar(select(func.count(PostingVersion.id))) == version_count
        assert (
            session.scalar(select(func.count(PostingObservation.id)))
            == observation_count
        )

    reject_time = datetime(2026, 12, 23, 7, 0, 0, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        rejected = set_candidate_status(
            session, candidate_id, "rejected", clock=lambda: reject_time
        )
        assert rejected.status == "rejected"
        assert rejected.reviewed_at == reject_time
        assert rejected.review_note is None
        assert rejected.posting_b.url == "https://example.test/jobs/2"

    with session_factory() as session:
        assert count_candidates(session) == {
            "pending": 0,
            "needs_review": 0,
            "confirmed": 0,
            "rejected": 1,
        }
        with pytest.raises(DuplicateReviewError, match="not found"):
            set_candidate_status(session, 99999, "confirmed")
        with pytest.raises(DuplicateReviewError, match="cannot set"):
            set_candidate_status(session, candidate_id, "pending")
        with pytest.raises(ValueError, match="unknown duplicate status"):
            list_candidates(session, status="bogus")
        with pytest.raises(ValueError, match="limit"):
            list_candidates(session, limit=-1)


def test_report_annotates_confirmed_duplicates_and_keeps_both_links(session_factory):
    _seed(session_factory, _duplicate_jobs())
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        ids = _posting_ids(session)
    with session_factory.begin() as session:
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()
        set_candidate_status(session, candidate_id, "confirmed", note="same role")

    role_regex = r"(?<![a-z0-9])machine learning(?![a-z0-9])"
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(
                location="Singapore", role_title_regex=role_regex
            ),
            generated_at=BASE_TIME,
        )
    assert report["duplicates"]["database_counts"] == {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 1,
        "rejected": 0,
    }
    sample_duplicates = report["duplicates"]["sample"]
    assert sample_duplicates["counts"] == {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 1,
        "rejected": 0,
    }
    pair = sample_duplicates["confirmed_pairs"][0]
    assert pair["posting_a"]["url"] == "https://example.test/jobs/1"
    assert pair["posting_b"]["url"] == "https://example.test/jobs/2"
    assert sample_duplicates["collapsed_group_count"] == 1
    assert sample_duplicates["conflicted_group_count"] == 0
    assert sample_duplicates["groups"] == [
        {
            "canonical_posting_id": ids["1"],
            "posting_ids": [ids["1"], ids["2"]],
            "in_sample_posting_ids": [ids["1"], ids["2"]],
            "has_conflicts": False,
            "conflict_candidate_ids": [],
        }
    ]
    assert len(report["postings"]) == 4
    assert report["sample"]["deduplicated_postings_total"] == 3
    rows = {posting["url"]: posting for posting in report["postings"]}
    assert rows["https://example.test/jobs/1"]["confirmed_duplicates"][0]["url"] == (
        "https://example.test/jobs/2"
    )
    assert rows["https://example.test/jobs/2"]["confirmed_duplicates"][0]["url"] == (
        "https://example.test/jobs/1"
    )
    assert rows["https://example.test/jobs/3"]["confirmed_duplicates"] == []
    assert rows["https://example.test/jobs/5"]["confirmed_duplicates"] == []

    text = render_text_report(report)
    assert (
        "Duplicate candidates (database-wide): 0 pending, 0 needs re-review, "
        "1 confirmed, 0 rejected"
    ) in text
    assert (
        "Duplicate candidates (both postings in sample): 0 pending, "
        "0 needs re-review, 1 confirmed, 0 rejected"
    ) in text
    assert (
        "Deduplicated matching postings: 3 of 4 "
        "(1 confirmed group(s) collapsed; 0 conflicted group(s) counted separately)"
    ) in text
    assert "Confirmed duplicate links involving listed postings" in text
    assert "https://example.test/jobs/1" in text
    assert "https://example.test/jobs/2" in text

    with session_factory.begin() as session:
        set_candidate_status(session, candidate_id, "rejected")
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(
                location="Singapore", role_title_regex=role_regex
            ),
            generated_at=BASE_TIME,
        )
    assert report["duplicates"]["database_counts"] == {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 0,
        "rejected": 1,
    }
    assert report["duplicates"]["sample"]["counts"]["rejected"] == 1
    assert report["duplicates"]["sample"]["confirmed_pairs"] == []
    assert report["sample"]["deduplicated_postings_total"] == 4
    assert "Confirmed duplicate links" not in render_text_report(report)


def test_review_decisions_are_bound_to_posting_snapshots_and_need_re_review(
    session_factory,
):
    _seed(session_factory, _duplicate_jobs())
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        ids = _posting_ids(session)
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()
        posting_a = session.get(JobPosting, ids["1"])
        posting_b = session.get(JobPosting, ids["2"])
        snapshot_a = posting_snapshot_hash(posting_a)
        snapshot_b = posting_snapshot_hash(posting_b)

    review_time = datetime(2026, 12, 23, 6, 0, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        confirmed = set_candidate_status(
            session, candidate_id, "confirmed", note="same role", clock=lambda: review_time
        )
        assert confirmed.reviewed_snapshot_a == snapshot_a
        assert confirmed.reviewed_snapshot_b == snapshot_b

    with session_factory() as session:
        candidate = session.get(DuplicateCandidate, candidate_id)
        assert effective_status(candidate) == "confirmed"
        assert [c.id for c in list_candidates(session, status="confirmed")] == [
            candidate_id
        ]
        assert list_candidates(session, status="open") == []
        assert count_candidates(session) == {
            "pending": 0,
            "needs_review": 0,
            "confirmed": 1,
            "rejected": 0,
        }

    # A description update creates a new posting snapshot; the recorded
    # decision no longer applies and the pair is surfaced for re-review.
    changed_jobs = _duplicate_jobs()
    changed_jobs[0]["content"] = (
        ML_DESCRIPTION_EDITED + " Now with an on-call rotation note."
    )
    _seed(session_factory, changed_jobs)
    with session_factory() as session:
        candidate = session.get(DuplicateCandidate, candidate_id)
        assert candidate.status == "confirmed"
        assert effective_status(candidate) == "needs_review"
        assert [c.id for c in list_candidates(session, status="open")] == [
            candidate_id
        ]
        assert [c.id for c in list_candidates(session, status="needs_review")] == [
            candidate_id
        ]
        assert list_candidates(session, status="confirmed") == []
        assert count_candidates(session) == {
            "pending": 0,
            "needs_review": 1,
            "confirmed": 0,
            "rejected": 0,
        }
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(
                location="Singapore",
                role_title_regex=r"(?<![a-z0-9])machine learning(?![a-z0-9])",
            ),
            generated_at=BASE_TIME,
        )
        assert report["duplicates"]["database_counts"]["needs_review"] == 1
        assert report["duplicates"]["database_counts"]["confirmed"] == 0
        assert report["duplicates"]["sample"]["counts"]["confirmed"] == 0
        assert report["duplicates"]["sample"]["confirmed_pairs"] == []
        row1 = next(
            posting
            for posting in report["postings"]
            if posting["url"] == "https://example.test/jobs/1"
        )
        assert row1["confirmed_duplicates"] == []
        assert (
            report["sample"]["deduplicated_postings_total"]
            == report["sample"]["postings_total"]
        )

    # Re-confirming binds the decision to the new snapshots.
    re_review_time = datetime(2026, 12, 23, 7, 0, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        reconfirmed = set_candidate_status(
            session,
            candidate_id,
            "confirmed",
            note="still the same role",
            clock=lambda: re_review_time,
        )
        assert reconfirmed.reviewed_snapshot_a != snapshot_a
        assert reconfirmed.reviewed_at == re_review_time
    with session_factory() as session:
        candidate = session.get(DuplicateCandidate, candidate_id)
        assert effective_status(candidate) == "confirmed"
        assert [c.id for c in list_candidates(session, status="confirmed")] == [
            candidate_id
        ]

    # Decisions recorded without snapshot hashes (legacy rows) need review too.
    with session_factory.begin() as session:
        candidate = session.get(DuplicateCandidate, candidate_id)
        candidate.reviewed_snapshot_a = None
    with session_factory() as session:
        candidate = session.get(DuplicateCandidate, candidate_id)
        assert effective_status(candidate) == "needs_review"


def test_report_scopes_duplicate_counts_and_pairs_to_filtered_sample(session_factory):
    description = (
        "<p>Own pricing analytics models and forecasting dashboards with SQL and "
        "Python for regional sales teams.</p>"
    )
    _seed(
        session_factory,
        [
            make_job(
                posting_id=1,
                title="Staff Machine Learning Engineer",
                location="Singapore",
                company="Alpha",
                content=description,
                url="https://example.test/jobs/1",
            ),
            make_job(
                posting_id=2,
                title="Senior Staff Machine Learning Engineer",
                location="Singapore",
                company="Alpha",
                content=description,
                url="https://example.test/jobs/2",
            ),
        ],
    )
    summary = detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    assert summary.matches_found == 1
    with session_factory.begin() as session:
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()
        set_candidate_status(session, candidate_id, "confirmed")

    senior_regex = r"(?<![a-z0-9])senior(?![a-z0-9])"
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(
                location="Singapore", role_title_regex=senior_regex
            ),
            generated_at=BASE_TIME,
        )
    assert report["sample"]["postings_total"] == 1
    assert report["duplicates"]["database_counts"] == {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 1,
        "rejected": 0,
    }
    sample_duplicates = report["duplicates"]["sample"]
    assert sample_duplicates["counts"] == {
        "pending": 0,
        "needs_review": 0,
        "confirmed": 0,
        "rejected": 0,
    }
    assert sample_duplicates["confirmed_pairs"] == []
    assert sample_duplicates["groups"] == []
    assert sample_duplicates["collapsed_group_count"] == 0
    assert report["sample"]["deduplicated_postings_total"] == 1
    assert len(report["postings"]) == 1
    shown = report["postings"][0]
    assert shown["title"] == "Senior Staff Machine Learning Engineer"
    assert shown["confirmed_duplicates"][0]["url"] == "https://example.test/jobs/1"

    text = render_text_report(report)
    assert (
        "Duplicate candidates (database-wide): 0 pending, 0 needs re-review, "
        "1 confirmed, 0 rejected"
    ) in text
    assert (
        "Duplicate candidates (both postings in sample): 0 pending, "
        "0 needs re-review, 0 confirmed, 0 rejected"
    ) in text
    assert "Deduplicated matching postings: 1 of 1" in text
    assert "Confirmed duplicate links involving listed postings" in text
    assert "https://example.test/jobs/1" in text

    with session_factory() as session:
        unfiltered = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(location="Singapore", role_title_regex=None),
            generated_at=BASE_TIME,
        )
    assert unfiltered["sample"]["postings_total"] == 2
    assert unfiltered["duplicates"]["sample"]["counts"]["confirmed"] == 1
    assert len(unfiltered["duplicates"]["sample"]["confirmed_pairs"]) == 1
    assert unfiltered["sample"]["deduplicated_postings_total"] == 1


def test_group_confirmed_duplicates_handles_chains_and_conflicts(session_factory):
    description = (
        "<p>Develop backend services and data pipelines with Python, PostgreSQL, "
        "and Kubernetes for payments reporting.</p>"
    )
    _seed(
        session_factory,
        [
            make_job(
                posting_id=index,
                title="Data Engineer",
                location="Singapore",
                company="Alpha",
                content=description,
                url=f"https://example.test/jobs/{index}",
            )
            for index in (1, 2, 3)
        ],
    )
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory() as session:
        ids = _posting_ids(session)
        candidate_ids = {
            (candidate.posting_a_id, candidate.posting_b_id): candidate.id
            for candidate in session.scalars(select(DuplicateCandidate)).all()
        }
    pair_12 = candidate_ids[(ids["1"], ids["2"])]
    pair_13 = candidate_ids[(ids["1"], ids["3"])]
    pair_23 = candidate_ids[(ids["2"], ids["3"])]
    filters = ReportFilters(
        location="Singapore",
        role_title_regex=r"(?<![a-z0-9])data engineer(?![a-z0-9])",
    )

    # Confirmed chain A-B and B-C: one non-conflicted group; the pending A-C
    # pair adds no contradiction and is ignored for collapsing.
    with session_factory.begin() as session:
        set_candidate_status(session, pair_12, "confirmed")
        set_candidate_status(session, pair_23, "confirmed")
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=filters,
            generated_at=BASE_TIME,
        )
    assert report["sample"]["postings_total"] == 3
    assert report["sample"]["deduplicated_postings_total"] == 1
    assert report["duplicates"]["sample"]["collapsed_group_count"] == 1
    assert report["duplicates"]["sample"]["conflicted_group_count"] == 0
    group = report["duplicates"]["sample"]["groups"][0]
    assert group["posting_ids"] == sorted(ids.values())
    assert group["canonical_posting_id"] == ids["1"]
    assert group["has_conflicts"] is False

    # Rejecting A-C contradicts the confirmed chain: the group is not collapsed.
    with session_factory.begin() as session:
        set_candidate_status(session, pair_13, "rejected")
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=filters,
            generated_at=BASE_TIME,
        )
    assert report["sample"]["deduplicated_postings_total"] == 3
    assert report["duplicates"]["sample"]["collapsed_group_count"] == 0
    assert report["duplicates"]["sample"]["conflicted_group_count"] == 1
    group = report["duplicates"]["sample"]["groups"][0]
    assert group["has_conflicts"] is True
    assert group["conflict_candidate_ids"] == [pair_13]
    assert "1 conflicted group(s) counted separately" in render_text_report(report)

    # Confirming A-C resolves the conflict.
    with session_factory.begin() as session:
        set_candidate_status(session, pair_13, "confirmed")
    with session_factory() as session:
        report = build_report(
            session,
            configured_boards=[BOARD],
            filters=filters,
            generated_at=BASE_TIME,
        )
    assert report["sample"]["deduplicated_postings_total"] == 1
    assert report["duplicates"]["sample"]["conflicted_group_count"] == 0


def test_group_confirmed_duplicates_canonical_is_earliest_first_observed():
    earlier = datetime(2026, 1, 1, tzinfo=timezone.utc)
    later = datetime(2026, 1, 2, tzinfo=timezone.utc)

    def posting(posting_id: int, first_observed: datetime) -> JobPosting:
        return JobPosting(
            id=posting_id,
            source="greenhouse",
            source_posting_id=str(posting_id),
            board_token="beta",
            company="Alpha",
            title="Data Engineer",
            location="Singapore",
            url=f"https://example.test/jobs/{posting_id}",
            description_hash="hash",
            description_text="text",
            first_observed_at=first_observed,
            last_observed_at=first_observed,
            is_active=True,
        )

    early = posting(2, earlier)
    late = posting(1, later)
    candidate = DuplicateCandidate(
        id=7,
        posting_a=late,
        posting_b=early,
        status="confirmed",
        score=1.0,
        title_similarity=1.0,
        location_similarity=1.0,
        description_similarity=1.0,
        first_flagged_at=earlier,
        last_detected_at=earlier,
        reviewed_snapshot_a=posting_snapshot_hash(late),
        reviewed_snapshot_b=posting_snapshot_hash(early),
    )
    groups = group_confirmed_duplicates([candidate])
    assert len(groups) == 1
    assert groups[0].canonical_posting_id == 2
    assert groups[0].posting_ids == (1, 2)
    assert groups[0].has_conflicts is False


def test_report_sample_denominator_applies_status_filter(session_factory):
    description = (
        "<p>Build data pipelines for analytics reporting with Python, dbt, and "
        "PostgreSQL.</p>"
    )
    jobs = [
        make_job(
            posting_id=index,
            title="Data Engineer",
            location="Singapore",
            company="Alpha",
            content=description,
            url=f"https://example.test/jobs/{index}",
        )
        for index in (1, 2)
    ]
    _seed(session_factory, jobs)
    detect_duplicates(session_factory, clock=lambda: BASE_TIME)
    with session_factory.begin() as session:
        candidate_id = session.scalars(select(DuplicateCandidate.id)).one()
        set_candidate_status(session, candidate_id, "confirmed")

    # Second collection drops posting 1 from the board, so it is no longer listed.
    _seed(session_factory, [jobs[1]])
    role_regex = r"(?<![a-z0-9])data engineer(?![a-z0-9])"
    filters = ReportFilters(location="Singapore", role_title_regex=role_regex)

    with session_factory() as session:
        active_report = build_report(
            session,
            configured_boards=[BOARD],
            filters=filters,
            generated_at=BASE_TIME,
        )
    sample = active_report["sample"]
    assert sample["postings_total"] == 2
    assert sample["postings_active"] == 1
    assert sample["postings_inactive"] == 1
    assert sample["postings_included"] == 1
    assert sample["deduplicated_postings_total"] == 1
    assert active_report["duplicates"]["database_counts"]["confirmed"] == 1
    sample_duplicates = active_report["duplicates"]["sample"]
    assert sample_duplicates["scope"] == (
        "Both postings match the report filters and status filter "
        "(limit is not applied)."
    )
    assert sample_duplicates["counts"]["confirmed"] == 0
    assert sample_duplicates["confirmed_pairs"] == []
    assert sample_duplicates["groups"] == []
    assert len(active_report["postings"]) == 1
    assert active_report["postings"][0]["confirmed_duplicates"][0]["url"] == (
        "https://example.test/jobs/1"
    )
    assert any("postings_included" in note for note in active_report["notes"])
    text = render_text_report(active_report)
    assert (
        "Matching postings (all statuses): 2 total "
        "(1 currently listed, 1 no longer listed)"
    ) in text
    assert "Included in sample (status filter applied): 1 postings" in text
    assert (
        "Duplicate candidates (both postings in sample): 0 pending, "
        "0 needs re-review, 0 confirmed, 0 rejected"
    ) in text
    assert "Deduplicated matching postings: 1 of 1" in text

    with session_factory() as session:
        all_report = build_report(
            session,
            configured_boards=[BOARD],
            filters=ReportFilters(
                location="Singapore",
                role_title_regex=role_regex,
                include_inactive=True,
            ),
            generated_at=BASE_TIME,
        )
    assert all_report["sample"]["postings_total"] == 2
    assert all_report["sample"]["postings_included"] == 2
    assert all_report["sample"]["deduplicated_postings_total"] == 1
    assert all_report["duplicates"]["sample"]["counts"]["confirmed"] == 1
    assert all_report["duplicates"]["sample"]["collapsed_group_count"] == 1
    assert len(all_report["postings"]) == 2

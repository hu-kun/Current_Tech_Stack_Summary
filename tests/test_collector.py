from __future__ import annotations

from datetime import datetime, timedelta, timezone

from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import func, select

import techstack.collector as collector_module
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.greenhouse import FetchError, parse_board_payload
from techstack.models import (
    BoardFetch,
    CollectionRun,
    JobPosting,
    PostingObservation,
    PostingVersion,
)

BOARDS = [BoardConfig(token="alpha", company="Alpha"), BoardConfig(token="beta", company="Beta")]
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)


def _payloads() -> dict[str, object]:
    return {
        "alpha": make_payload("alpha", [make_job(posting_id=1, company="Alpha"), make_job(posting_id=2, title="Data Scientist", location="Singapore, Singapore", company="Alpha")]),
        "beta": make_payload("beta", [make_job(posting_id=10, title="ML Engineer", location="Hong Kong; Singapore", company="Beta")]),
    }


def _fetcher(payloads: dict[str, object]) -> FakeFetcher:
    fetcher = FakeFetcher()
    for token, payload in payloads.items():
        fetcher.set_payload(token, payload)  # type: ignore[arg-type]
    return fetcher


def _collect(session_factory, fetcher, *, start_time=BASE_TIME, boards=BOARDS):
    return collect(
        source="greenhouse",
        boards=boards,
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(start_time),
    )


def _postings(session) -> dict[str, JobPosting]:
    return {
        posting.source_posting_id: posting
        for posting in session.scalars(select(JobPosting)).all()
    }


def test_first_collection_stores_postings_versions_and_observations(session_factory):
    summary = _collect(session_factory, _fetcher(_payloads()))

    assert summary.status == "succeeded"
    assert summary.boards_configured == 2
    assert summary.boards_succeeded == 2
    assert summary.boards_failed == 0
    assert summary.postings_fetched == 3
    assert summary.postings_new == 3
    assert summary.postings_changed == 0
    assert summary.postings_unlisted == 0
    assert [result.status for result in summary.results] == ["succeeded", "succeeded"]

    with session_factory() as session:
        postings = _postings(session)
        assert set(postings) == {"1", "2", "10"}
        job1 = postings["1"]
        assert job1.source == "greenhouse"
        assert job1.board_token == "alpha"
        assert job1.company == "Alpha"
        assert job1.title == "AI Engineer"
        assert job1.location == "Singapore"
        assert job1.url == "https://boards.greenhouse.io/acme/jobs/1"
        assert job1.description_text == "Build RAG systems with Python."
        assert len(job1.description_hash) == 64
        assert job1.source_first_published_at == datetime(
            2026, 1, 10, 14, 0, tzinfo=timezone.utc
        )
        assert job1.source_updated_at == datetime(2026, 2, 1, 15, 0, tzinfo=timezone.utc)
        assert job1.first_observed_at == job1.last_observed_at
        assert job1.is_active is True
        assert job1.first_seen_run_id == summary.run_id
        assert job1.last_seen_run_id == summary.run_id

        assert session.scalar(select(func.count(JobPosting.id))) == 3
        assert session.scalar(select(func.count(PostingVersion.id))) == 3
        assert session.scalar(select(func.count(PostingObservation.id))) == 3

        versions = session.scalars(
            select(PostingVersion).where(PostingVersion.posting_id == job1.id)
        ).all()
        assert len(versions) == 1
        assert versions[0].description_text == "Build RAG systems with Python."
        assert versions[0].description_html == "<p>Build RAG systems with Python.</p>"
        assert versions[0].first_observed_at == job1.first_observed_at

        observation = session.scalars(
            select(PostingObservation).where(PostingObservation.posting_id == job1.id)
        ).one()
        assert observation.run_id == summary.run_id
        assert observation.board_token == "alpha"
        assert observation.observed_at == job1.first_observed_at

        run = session.get(CollectionRun, summary.run_id)
        assert run is not None
        assert run.status == "succeeded"
        assert run.finished_at is not None
        assert run.boards_configured == 2
        assert run.postings_new == 3

        fetches = session.scalars(select(BoardFetch).order_by(BoardFetch.board_token)).all()
        assert [(f.board_token, f.status, f.postings_fetched, f.postings_new) for f in fetches] == [
            ("alpha", "succeeded", 2, 2),
            ("beta", "succeeded", 1, 1),
        ]
        assert all(f.observed_at is not None for f in fetches)


def test_repeat_collection_does_not_duplicate_postings_or_versions(session_factory):
    fetcher = _fetcher(_payloads())
    first = _collect(session_factory, fetcher)
    with session_factory() as session:
        job1 = _postings(session)["1"]
        first_observed = job1.first_observed_at
        first_version_id = session.scalars(
            select(PostingVersion.id).where(PostingVersion.posting_id == job1.id)
        ).one()

    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.run_id != first.run_id
    assert second.status == "succeeded"
    assert second.postings_fetched == 3
    assert second.postings_new == 0
    assert second.postings_changed == 0
    assert second.postings_unchanged == 3
    assert second.postings_unlisted == 0

    with session_factory() as session:
        assert session.scalar(select(func.count(JobPosting.id))) == 3
        assert session.scalar(select(func.count(PostingVersion.id))) == 3
        assert session.scalar(select(func.count(PostingObservation.id))) == 6
        job1 = _postings(session)["1"]
        assert job1.first_observed_at == first_observed
        assert job1.last_observed_at == first_observed + timedelta(days=1)
        version = session.get(PostingVersion, first_version_id)
        assert version is not None
        assert version.last_observed_at == job1.last_observed_at
        observation_runs = set(
            session.scalars(
                select(PostingObservation.run_id).where(
                    PostingObservation.posting_id == job1.id
                )
            ).all()
        )
        assert observation_runs == {first.run_id, second.run_id}


def test_description_change_creates_new_version_and_revert_creates_another(session_factory):
    payloads = _payloads()
    fetcher = _fetcher(payloads)
    first = _collect(session_factory, fetcher)

    with session_factory() as session:
        job1 = _postings(session)["1"]
        job1_id = job1.id
        first_observed = job1.first_observed_at
        old_hash = job1.description_hash

    changed_payload = make_payload(
        "alpha",
        [
            make_job(
                posting_id=1,
                company="Alpha",
                content="<p>Build agentic AI systems with Python and SQL.</p>",
                updated_at="2026-03-01T10:00:00-05:00",
            ),
            make_job(
                posting_id=2,
                title="Data Scientist",
                location="Singapore, Singapore",
                company="Alpha",
            ),
        ],
    )
    fetcher.set_payload("alpha", changed_payload)
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.postings_changed == 1
    assert second.postings_unchanged == 2
    assert second.postings_new == 0

    with session_factory() as session:
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.description_text == "Build agentic AI systems with Python and SQL."
        assert job1.description_hash != old_hash
        assert job1.first_observed_at == first_observed
        assert job1.source_updated_at == datetime(2026, 3, 1, 15, 0, tzinfo=timezone.utc)
        versions = session.scalars(
            select(PostingVersion)
            .where(PostingVersion.posting_id == job1_id)
            .order_by(PostingVersion.id)
        ).all()
        assert len(versions) == 2
        assert versions[0].description_text == "Build RAG systems with Python."
        assert versions[0].last_observed_at == first_observed
        assert versions[1].description_text == "Build agentic AI systems with Python and SQL."
        assert versions[1].description_hash == job1.description_hash
        assert versions[1].first_observed_at == job1.last_observed_at

    fetcher.set_payload("alpha", payloads["alpha"])
    third = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=2))
    assert third.postings_changed == 1
    with session_factory() as session:
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.description_hash == old_hash
        versions = session.scalars(
            select(PostingVersion)
            .where(PostingVersion.posting_id == job1_id)
            .order_by(PostingVersion.id)
        ).all()
        assert len(versions) == 3
        assert versions[2].description_hash == versions[0].description_hash
        assert versions[2].snapshot_hash == versions[0].snapshot_hash


def test_title_only_change_creates_new_version(session_factory):
    fetcher = _fetcher(_payloads())
    _collect(session_factory, fetcher)
    with session_factory() as session:
        job1_id = _postings(session)["1"].id

    fetcher.set_payload(
        "alpha",
        make_payload(
            "alpha",
            [
                make_job(posting_id=1, title="Senior AI Engineer", company="Alpha"),
                make_job(
                    posting_id=2,
                    title="Data Scientist",
                    location="Singapore, Singapore",
                    company="Alpha",
                ),
            ],
        ),
    )
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.postings_changed == 1
    with session_factory() as session:
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.title == "Senior AI Engineer"
        versions = session.scalars(
            select(PostingVersion)
            .where(PostingVersion.posting_id == job1_id)
            .order_by(PostingVersion.id)
        ).all()
        assert [v.title for v in versions] == ["AI Engineer", "Senior AI Engineer"]
        assert versions[0].description_hash == versions[1].description_hash
        assert versions[0].snapshot_hash != versions[1].snapshot_hash


def test_missing_posting_is_unlisted_then_relisted(session_factory):
    payloads = _payloads()
    fetcher = _fetcher(payloads)
    first = _collect(session_factory, fetcher)
    with session_factory() as session:
        job1 = _postings(session)["1"]
        job1_id = job1.id
        first_observed = job1.last_observed_at

    fetcher.set_payload(
        "alpha",
        make_payload(
            "alpha",
            [
                make_job(
                    posting_id=2,
                    title="Data Scientist",
                    location="Singapore, Singapore",
                    company="Alpha",
                )
            ],
        ),
    )
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.status == "succeeded"
    assert second.postings_unlisted == 1
    assert second.postings_unchanged == 2
    assert second.postings_new == 0
    alpha_result = next(r for r in second.results if r.board_token == "alpha")
    assert alpha_result.postings_unlisted == 1

    with session_factory() as session:
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.is_active is False
        assert job1.last_observed_at == first_observed
        assert job1.last_seen_run_id == first.run_id
        assert (
            session.scalar(
                select(func.count(PostingObservation.id)).where(
                    PostingObservation.posting_id == job1_id
                )
            )
            == 1
        )
        fetch = session.scalars(
            select(BoardFetch).where(
                BoardFetch.run_id == second.run_id,
                BoardFetch.board_token == "alpha",
            )
        ).one()
        assert fetch.postings_unlisted == 1
        assert fetch.postings_fetched == 1

    fetcher.set_payload("alpha", payloads["alpha"])
    third = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=2))
    assert third.postings_relisted == 1
    assert third.postings_unchanged == 3
    alpha_third = next(r for r in third.results if r.board_token == "alpha")
    with session_factory() as session:
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.is_active is True
        assert job1.last_observed_at == alpha_third.observed_at
        assert job1.last_seen_run_id == third.run_id
        assert (
            session.scalar(
                select(func.count(PostingObservation.id)).where(
                    PostingObservation.posting_id == job1_id
                )
            )
            == 2
        )
        run = session.get(CollectionRun, third.run_id)
        assert run is not None and run.postings_relisted == 1


def test_failed_board_fetch_leaves_previous_state_intact(session_factory):
    fetcher = _fetcher(_payloads())
    first = _collect(session_factory, fetcher)
    with session_factory() as session:
        before = {
            sid: (p.id, p.last_observed_at, p.last_seen_run_id)
            for sid, p in _postings(session).items()
        }

    fetcher.set_error(
        "alpha", FetchError("board 'alpha' returned HTTP 503", http_status=503)
    )
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.status == "partial"
    assert second.boards_succeeded == 1
    assert second.boards_failed == 1
    assert second.error_summary is not None
    assert "alpha" in second.error_summary and "503" in second.error_summary
    alpha_result = next(r for r in second.results if r.board_token == "alpha")
    assert alpha_result.status == "failed"
    assert alpha_result.http_status == 503
    beta_result = next(r for r in second.results if r.board_token == "beta")
    assert beta_result.status == "succeeded"

    with session_factory() as session:
        postings = _postings(session)
        for sid in ("1", "2"):
            posting = postings[sid]
            posting_id, last_observed, last_seen_run = before[sid]
            assert posting.is_active is True
            assert posting.last_observed_at == last_observed
            assert posting.last_seen_run_id == last_seen_run
            assert posting.first_observed_at == last_observed
            assert (
                session.scalar(
                    select(func.count(PostingObservation.id)).where(
                        PostingObservation.posting_id == posting_id
                    )
                )
                == 1
            )
        beta_posting = postings["10"]
        assert beta_posting.last_observed_at == beta_result.observed_at
        assert beta_posting.last_seen_run_id == second.run_id

        alpha_fetch = session.scalars(
            select(BoardFetch).where(
                BoardFetch.run_id == second.run_id,
                BoardFetch.board_token == "alpha",
            )
        ).one()
        assert alpha_fetch.status == "failed"
        assert alpha_fetch.http_status == 503
        assert alpha_fetch.error is not None and "503" in alpha_fetch.error
        assert alpha_fetch.observed_at is None
        run = session.get(CollectionRun, second.run_id)
        assert run is not None
        assert run.status == "partial"
        assert run.boards_failed == 1

    fetcher.set_error("alpha", FetchError("still failing"))
    fetcher.set_error("beta", RuntimeError("unexpected network failure"))
    third = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=2))
    assert third.status == "failed"
    assert third.boards_succeeded == 0
    assert third.boards_failed == 2
    with session_factory() as session:
        postings = _postings(session)
        assert postings["10"].is_active is True
        assert postings["10"].last_observed_at == beta_result.observed_at
        assert postings["10"].last_seen_run_id == second.run_id
        assert session.scalar(select(func.count(PostingObservation.id))) == 4


def test_database_save_failure_rolls_back_board_and_keeps_previous_state(
    session_factory, monkeypatch
):
    fetcher = _fetcher(_payloads())
    _collect(session_factory, fetcher)
    with session_factory() as session:
        job1_before = _postings(session)["1"]
        job1_id = job1_before.id
        job1_last_observed = job1_before.last_observed_at
        job1_hash = job1_before.description_hash

    fetcher.set_payload(
        "alpha",
        make_payload(
            "alpha",
            [
                make_job(posting_id=1, company="Alpha", content="<p>Changed description</p>"),
                make_job(posting_id=3, title="New AI Job", company="Alpha"),
            ],
        ),
    )
    real_apply = collector_module.apply_board_fetch

    def failing_apply(session, **kwargs):
        # Write inside the transaction, then fail so the whole board rolls back.
        stats = real_apply(session, **kwargs)
        if kwargs["board"].token == "alpha":
            raise RuntimeError("simulated save failure")
        return stats

    monkeypatch.setattr(collector_module, "apply_board_fetch", failing_apply)
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    monkeypatch.undo()

    assert second.status == "partial"
    alpha_result = next(r for r in second.results if r.board_token == "alpha")
    assert alpha_result.status == "failed"
    assert "simulated save failure" in (alpha_result.error or "")
    with session_factory() as session:
        postings = _postings(session)
        assert set(postings) == {"1", "2", "10"}
        job1 = session.get(JobPosting, job1_id)
        assert job1 is not None
        assert job1.is_active is True
        assert job1.description_hash == job1_hash
        assert job1.description_text == "Build RAG systems with Python."
        assert job1.last_observed_at == job1_last_observed
        assert job1.last_seen_run_id == job1.first_seen_run_id
        versions = session.scalars(
            select(PostingVersion).where(PostingVersion.posting_id == job1_id)
        ).all()
        assert len(versions) == 1
        alpha_fetch = session.scalars(
            select(BoardFetch).where(
                BoardFetch.run_id == second.run_id,
                BoardFetch.board_token == "alpha",
            )
        ).one()
        assert alpha_fetch.status == "failed"
        assert alpha_fetch.observed_at is None
        assert "simulated save failure" in (alpha_fetch.error or "")
        beta_fetch = session.scalars(
            select(BoardFetch).where(
                BoardFetch.run_id == second.run_id,
                BoardFetch.board_token == "beta",
            )
        ).one()
        assert beta_fetch.status == "succeeded"


def test_malformed_jobs_are_skipped_with_warning(session_factory):
    payload = parse_board_payload(
        {
            "jobs": [
                make_job(posting_id=1, company="Alpha"),
                {"id": 2, "title": "Broken posting without url"},
            ]
        },
        board_token="alpha",
        http_status=200,
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", payload)
    summary = _collect(
        session_factory, fetcher, boards=[BoardConfig(token="alpha", company="Alpha")]
    )
    assert summary.status == "succeeded"
    assert summary.postings_fetched == 1
    result = summary.results[0]
    assert result.skipped == 1
    assert result.postings_new == 1
    with session_factory() as session:
        fetch = session.scalars(select(BoardFetch)).one()
        assert fetch.skipped_count == 1
        assert fetch.warnings is not None
        assert "skipped job at index 1" in fetch.warnings
        assert session.scalar(select(func.count(JobPosting.id))) == 1


def test_successful_empty_board_fetch_unlists_existing_postings(session_factory):
    fetcher = _fetcher(_payloads())
    _collect(session_factory, fetcher)
    with session_factory() as session:
        before = {
            sid: p.last_observed_at
            for sid, p in _postings(session).items()
            if p.board_token == "alpha"
        }

    fetcher.set_payload("alpha", make_payload("alpha", []))
    second = _collect(session_factory, fetcher, start_time=BASE_TIME + timedelta(days=1))
    assert second.status == "succeeded"
    assert second.postings_unlisted == 2
    with session_factory() as session:
        postings = _postings(session)
        for sid, last_observed in before.items():
            assert postings[sid].is_active is False
            assert postings[sid].last_observed_at == last_observed
        fetch = session.scalars(
            select(BoardFetch).where(
                BoardFetch.run_id == second.run_id,
                BoardFetch.board_token == "alpha",
            )
        ).one()
        assert fetch.status == "succeeded"
        assert fetch.postings_fetched == 0
        assert fetch.postings_unlisted == 2

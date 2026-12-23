from __future__ import annotations

import json
from datetime import timezone

import httpx
import pytest

from techstack.greenhouse import (
    FetchError,
    GreenhouseClient,
    JobParseError,
    normalize_job,
    parse_board_payload,
    parse_source_datetime,
)

RAW_JOB = {
    "id": 7699598003,
    "title": "  Senior/Staff Engineer, AI Agent Development ",
    "location": {"name": "Singapore, Singapore"},
    "company_name": "OKX",
    "content": "&lt;div&gt;&lt;p&gt;Build &amp;amp; ship AI agents.&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;&lt;/div&gt;",
    "absolute_url": "https://job-boards.greenhouse.io/okx/jobs/7699598003",
    "first_published": "2026-04-14T01:40:09-04:00",
    "updated_at": "2026-08-10T21:53:13-04:00",
}


def test_normalize_job_decodes_escaped_html_and_dates():
    job = normalize_job(RAW_JOB, board_token="okx")
    assert job.source_posting_id == "7699598003"
    assert job.title == "Senior/Staff Engineer, AI Agent Development"
    assert job.location == "Singapore, Singapore"
    assert job.company == "OKX"
    assert job.description_html.startswith("<div><p>Build &amp; ship AI agents.</p>")
    assert job.description_text == "Build & ship AI agents.\n- Python"
    assert len(job.description_hash) == 64
    assert job.source_first_published_at is not None
    assert job.source_first_published_at.tzinfo is not None
    assert job.source_first_published_at.astimezone(timezone.utc).hour == 5
    assert job.source_updated_at is not None
    assert job.source_updated_at.astimezone(timezone.utc).day == 11


def test_normalize_job_fallbacks():
    raw = {
        "id": "42",
        "title": "ML Engineer",
        "absolute_url": "https://example.test/jobs/42",
        "location": None,
        "content": None,
    }
    job = normalize_job(raw, board_token="acme", fallback_company="Acme Corp")
    assert job.location == ""
    assert job.description_html == ""
    assert job.description_text == ""
    assert job.company == "Acme Corp"
    assert job.source_first_published_at is None
    assert job.source_updated_at is None


@pytest.mark.parametrize(
    "bad",
    [
        {"title": "Missing id", "absolute_url": "https://example.test/1"},
        {"id": 1, "absolute_url": "https://example.test/1"},
        {"id": 1, "title": "No url"},
        {"id": 1, "title": "Bad date", "absolute_url": "u", "updated_at": "not-a-date"},
        {"id": 1, "title": "Bad content", "absolute_url": "u", "content": 123},
    ],
)
def test_normalize_job_rejects_malformed_entries(bad):
    with pytest.raises(JobParseError):
        normalize_job(bad, board_token="acme")


def test_parse_source_datetime_handles_naive_and_zulu_values():
    assert parse_source_datetime(None) is None
    assert parse_source_datetime("") is None
    zulu = parse_source_datetime("2026-01-01T00:00:00Z")
    assert zulu is not None and zulu.tzinfo is not None
    naive = parse_source_datetime("2026-01-01T00:00:00")
    assert naive is not None and naive.tzinfo == timezone.utc


def test_parse_board_payload_skips_malformed_jobs_and_duplicates():
    payload = {
        "jobs": [
            RAW_JOB,
            {"id": 1, "title": "Missing url"},
            {**RAW_JOB, "title": "Duplicate wins"},
        ]
    }
    result = parse_board_payload(payload, board_token="okx", http_status=200)
    assert len(result.jobs) == 1
    assert result.jobs[0].title == "Duplicate wins"
    assert result.skipped_count == 1
    assert len(result.warnings) == 2
    assert result.http_status == 200


def test_parse_board_payload_rejects_missing_jobs_list():
    with pytest.raises(FetchError):
        parse_board_payload({"error": "nope"}, board_token="okx")
    with pytest.raises(FetchError):
        parse_board_payload([], board_token="okx")


def _client_with_handler(handler, **kwargs) -> GreenhouseClient:
    transport = httpx.MockTransport(handler)
    return GreenhouseClient(
        base_url="https://boards.test",
        transport=transport,
        sleep=kwargs.pop("sleep", lambda _: None),
        **kwargs,
    )


def test_client_fetches_board_and_sends_content_param():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"jobs": [RAW_JOB]})

    with _client_with_handler(handler) as client:
        payload = client.fetch_board("okx", company="OKX")
    assert len(payload.jobs) == 1
    assert payload.jobs[0].title.strip() == "Senior/Staff Engineer, AI Agent Development"
    assert payload.http_status == 200
    assert seen[0].url.path == "/v1/boards/okx/jobs"
    assert seen[0].url.params["content"] == "true"


def test_client_retries_transient_errors_then_succeeds():
    attempts = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        if attempts["count"] == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json={"jobs": []})

    with _client_with_handler(handler, sleep=sleeps.append, max_attempts=3) as client:
        payload = client.fetch_board("okx")
    assert payload.jobs == ()
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]


def test_client_gives_up_after_max_attempts():
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limited"})

    with _client_with_handler(handler, sleep=sleeps.append, max_attempts=2) as client:
        with pytest.raises(FetchError) as excinfo:
            client.fetch_board("okx")
    assert excinfo.value.http_status == 429
    assert "429" in str(excinfo.value)
    assert sleeps == [1.0]


def test_client_does_not_retry_not_found():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(404, json={"error": "not found"})

    with _client_with_handler(handler) as client:
        with pytest.raises(FetchError) as excinfo:
            client.fetch_board("missing-board")
    assert attempts["count"] == 1
    assert excinfo.value.http_status == 404
    assert "not found" in str(excinfo.value)


def test_client_rejects_invalid_json():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    with _client_with_handler(handler) as client:
        with pytest.raises(FetchError) as excinfo:
            client.fetch_board("okx")
    assert "invalid JSON" in str(excinfo.value)
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}

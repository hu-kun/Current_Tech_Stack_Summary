from __future__ import annotations

import hashlib
import html as html_lib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping
from urllib.parse import quote

import httpx

from .text import html_to_text

GREENHOUSE_BASE_URL = "https://boards-api.greenhouse.io"
DEFAULT_USER_AGENT = "techstack-portal/0.1 (job posting collector)"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when a Greenhouse board cannot be fetched or parsed."""

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class JobParseError(ValueError):
    """Raised when one posting in a board response is malformed."""


@dataclass(frozen=True)
class GreenhouseJob:
    source_posting_id: str
    board_token: str
    company: str
    title: str
    location: str
    url: str
    description_html: str
    description_text: str
    description_hash: str
    source_first_published_at: datetime | None
    source_updated_at: datetime | None


@dataclass(frozen=True)
class BoardPayload:
    board_token: str
    jobs: tuple[GreenhouseJob, ...]
    warnings: tuple[str, ...] = ()
    skipped_count: int = 0
    http_status: int | None = None


def hash_description(raw_content: str) -> str:
    """Hash the description exactly as received, for change detection and caching."""
    return hashlib.sha256(raw_content.encode("utf-8")).hexdigest()


def make_snapshot_hash(
    *, title: str, location: str, url: str, description_hash: str
) -> str:
    payload = json.dumps(
        [title, location, url, description_hash],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_source_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise JobParseError(f"expected ISO datetime string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise JobParseError(f"invalid ISO datetime {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def normalize_job(
    raw: Mapping[str, Any],
    *,
    board_token: str,
    fallback_company: str | None = None,
) -> GreenhouseJob:
    if not isinstance(raw, Mapping):
        raise JobParseError("job entry is not an object")

    raw_id = raw.get("id")
    if raw_id is None or isinstance(raw_id, bool):
        raise JobParseError("missing posting id")
    source_posting_id = str(raw_id).strip()
    if not source_posting_id:
        raise JobParseError("missing posting id")

    title_raw = raw.get("title")
    if not isinstance(title_raw, str) or not title_raw.strip():
        raise JobParseError(f"job {source_posting_id}: missing title")
    title = title_raw.strip()

    url_raw = raw.get("absolute_url")
    if not isinstance(url_raw, str) or not url_raw.strip():
        raise JobParseError(f"job {source_posting_id}: missing absolute_url")
    url = url_raw.strip()

    location_raw = raw.get("location")
    location = ""
    if isinstance(location_raw, Mapping):
        name = location_raw.get("name")
        if isinstance(name, str):
            location = name.strip()
    elif isinstance(location_raw, str):
        location = location_raw.strip()

    content_raw = raw.get("content")
    if content_raw is None:
        content_raw = ""
    if not isinstance(content_raw, str):
        raise JobParseError(f"job {source_posting_id}: content is not a string")
    # Greenhouse returns HTML-escaped HTML in the content field.
    description_html = html_lib.unescape(content_raw)
    description_text = html_to_text(description_html)

    company_raw = raw.get("company_name")
    if isinstance(company_raw, str) and company_raw.strip():
        company = company_raw.strip()
    else:
        company = fallback_company or board_token

    first_published = parse_source_datetime(raw.get("first_published"))
    updated_at = parse_source_datetime(raw.get("updated_at"))

    return GreenhouseJob(
        source_posting_id=source_posting_id,
        board_token=board_token,
        company=company,
        title=title,
        location=location,
        url=url,
        description_html=description_html,
        description_text=description_text,
        description_hash=hash_description(content_raw),
        source_first_published_at=first_published,
        source_updated_at=updated_at,
    )


def parse_board_payload(
    payload: Any,
    *,
    board_token: str,
    fallback_company: str | None = None,
    http_status: int | None = None,
) -> BoardPayload:
    if not isinstance(payload, Mapping):
        raise FetchError(
            f"unexpected Greenhouse response for board {board_token!r}: not an object"
        )
    raw_jobs = payload.get("jobs")
    if not isinstance(raw_jobs, list):
        raise FetchError(
            f"unexpected Greenhouse response for board {board_token!r}: missing 'jobs' list"
        )
    jobs_by_id: dict[str, GreenhouseJob] = {}
    warnings: list[str] = []
    skipped_count = 0
    for index, raw_job in enumerate(raw_jobs):
        try:
            job = normalize_job(
                raw_job, board_token=board_token, fallback_company=fallback_company
            )
        except JobParseError as exc:
            skipped_count += 1
            warnings.append(f"skipped job at index {index}: {exc}")
            continue
        if job.source_posting_id in jobs_by_id:
            warnings.append(
                f"duplicate posting id {job.source_posting_id} in board "
                f"{board_token}; kept the last occurrence"
            )
        jobs_by_id[job.source_posting_id] = job
    return BoardPayload(
        board_token=board_token,
        jobs=tuple(jobs_by_id.values()),
        warnings=tuple(warnings),
        skipped_count=skipped_count,
        http_status=http_status,
    )


class GreenhouseClient:
    """Fetch public job board data from the Greenhouse Job Board API."""

    def __init__(
        self,
        *,
        base_url: str = GREENHOUSE_BASE_URL,
        timeout: float = 90.0,
        max_attempts: int = 3,
        backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        transport: httpx.BaseTransport | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            transport=transport,
            follow_redirects=True,
        )
        self._max_attempts = max(1, max_attempts)
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> GreenhouseClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def fetch_board(self, token: str, company: str | None = None) -> BoardPayload:
        path = f"/v1/boards/{quote(token, safe='')}/jobs"
        last_error: FetchError | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.get(path, params={"content": "true"})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = FetchError(
                    f"request failed for board {token!r}: "
                    f"{exc.__class__.__name__}: {exc}"
                )
            else:
                status = response.status_code
                if status == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise FetchError(
                            f"board {token!r} returned invalid JSON: {exc}",
                            http_status=status,
                        ) from exc
                    return parse_board_payload(
                        payload,
                        board_token=token,
                        fallback_company=company,
                        http_status=status,
                    )
                if status in RETRYABLE_STATUS_CODES:
                    last_error = FetchError(
                        f"board {token!r} returned HTTP {status}", http_status=status
                    )
                elif status == 404:
                    raise FetchError(
                        f"board {token!r} was not found (HTTP 404)", http_status=status
                    )
                else:
                    raise FetchError(
                        f"board {token!r} returned HTTP {status}", http_status=status
                    )
            if attempt < self._max_attempts:
                self._sleep(self._backoff_seconds * (2 ** (attempt - 1)))
        assert last_error is not None
        raise last_error

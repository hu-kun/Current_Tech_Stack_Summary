from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from techstack.db import create_db_engine, create_session_factory, normalize_database_url
from techstack.greenhouse import BoardPayload, FetchError, GreenhouseJob, parse_board_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES = (
    "passage_embeddings",
    "extraction_failures",
    "extraction_skills",
    "posting_extractions",
    "duplicate_candidates",
    "posting_observations",
    "posting_versions",
    "job_postings",
    "board_fetches",
    "collection_runs",
)


def _run_migrations(database_url: str) -> None:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")


def _start_embedded_postgres() -> tuple[object, str]:
    import fasteners
    import pgserver
    from pgserver import postgres_server

    runtime_dir = Path(tempfile.mkdtemp(prefix="techstack-pg-runtime-"))
    postgres_server.PostgresServer.runtime_path = runtime_dir
    postgres_server.PostgresServer.lock_path = runtime_dir / ".lockfile"
    postgres_server.PostgresServer._lock = fasteners.InterProcessLock(
        postgres_server.PostgresServer.lock_path
    )
    data_dir = Path(tempfile.mkdtemp(prefix="techstack-pgdata-"))
    server = pgserver.get_server(data_dir, cleanup_mode="delete")
    return server, normalize_database_url(server.get_uri())


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    override = os.environ.get("TEST_DATABASE_URL")
    if override:
        url = normalize_database_url(override)
        _run_migrations(url)
        yield url
        return
    server, url = _start_embedded_postgres()
    try:
        _run_migrations(url)
        yield url
    finally:
        server.cleanup()


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    eng = create_db_engine(database_url)
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture
def session_factory(engine: Engine) -> Iterator[sessionmaker[Session]]:
    with engine.begin() as connection:
        connection.execute(
            text(f"TRUNCATE TABLE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
        )
    yield create_session_factory(engine)


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        value = self.current
        self.current += timedelta(seconds=1)
        return value


@dataclass
class FakeFetcher:
    responses: dict[str, BoardPayload | Exception | Callable[[], BoardPayload]] = field(
        default_factory=dict
    )
    calls: list[str] = field(default_factory=list)

    def set_payload(self, token: str, payload: BoardPayload) -> None:
        self.responses[token] = payload

    def set_error(self, token: str, error: Exception) -> None:
        self.responses[token] = error

    def fetch_board(self, token: str, company: str | None = None) -> BoardPayload:
        self.calls.append(token)
        if token not in self.responses:
            raise FetchError(f"no fake response configured for board {token!r}")
        response = self.responses[token]
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response()
        return response


def make_job(
    *,
    posting_id: int | str,
    title: str = "AI Engineer",
    location: str = "Singapore",
    company: str = "Acme",
    content: str = "<p>Build RAG systems with Python.</p>",
    url: str | None = None,
    first_published: str | None = "2026-01-10T09:00:00-05:00",
    updated_at: str | None = "2026-02-01T10:00:00-05:00",
) -> dict:
    return {
        "id": posting_id,
        "title": title,
        "location": {"name": location},
        "company_name": company,
        "content": content,
        "absolute_url": url or f"https://boards.greenhouse.io/acme/jobs/{posting_id}",
        "first_published": first_published,
        "updated_at": updated_at,
    }


def make_payload(
    token: str, raw_jobs: list[dict], *, company: str | None = None
) -> BoardPayload:
    payload = parse_board_payload(
        {"jobs": raw_jobs}, board_token=token, fallback_company=company, http_status=200
    )
    return payload

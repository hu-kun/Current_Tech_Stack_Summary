from __future__ import annotations

import json
from pathlib import Path

import yaml
from conftest import FakeFetcher, make_job, make_payload

from techstack.cli import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_cli_refresh_collects_detects_and_embeds(
    session_factory, database_url, tmp_path, capsys, monkeypatch
):
    fetcher = FakeFetcher()
    fetcher.set_payload(
        "alpha",
        make_payload(
            "alpha",
            [
                make_job(posting_id=1, title="AI Engineer", content="<p>Build RAG with Python.</p>"),
                make_job(posting_id=2, title="ML Engineer", content="<p>Deploy models on Kubernetes.</p>"),
            ],
        ),
    )

    class FetcherContext:
        def __enter__(self):
            return fetcher

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr("techstack.cli.GreenhouseClient", lambda: FetcherContext())
    config_path = tmp_path / "boards.yaml"
    config_path.write_text("boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8")

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "refresh", "--json",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["collection"]["status"] == "succeeded"
    assert summary["collection"]["postings_new"] == 2
    assert summary["duplicates"]["matches_found"] == 0
    assert summary["embeddings"]["descriptions_embedded"] == 2
    assert summary["embeddings"]["passages_stored"] >= 2

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "refresh", "--no-embed",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "2 fetched, 0 new" in output
    assert "Duplicate detection:" in output
    assert "Embeddings: skipped (--no-embed)." in output


def test_container_packaging_files():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "alembic upgrade head" in dockerfile
    assert "uvicorn techstack.web:app" in dockerfile

    compose = yaml.safe_load((PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8"))
    assert set(compose["services"]) >= {"db", "app"}
    assert "db:5432" in compose["services"]["app"]["environment"]["TECHSTACK_DATABASE_URL"]
    assert "pgvector" in compose["services"]["db"]["image"]

    # Template files are part of the package data so the portal works when installed.
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.setuptools.package-data]" in pyproject
    templates = PROJECT_ROOT / "src" / "techstack" / "templates"
    assert (templates / "base.html").exists()
    assert (templates / "index.html").exists()

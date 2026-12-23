from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import func, select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig, load_config
from techstack.extraction import ExtractionError, parse_extraction
from techstack.greenhouse import FetchError
from techstack.models import (
    DuplicateCandidate,
    ExtractionFailure,
    ExtractionSkill,
    JobPosting,
    PostingExtraction,
)

ROLE_REGEX = r"(?<![a-z0-9])(ai|ml|data scien(ce|tist))(?![a-z0-9])"


def _write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "boards.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "source": "greenhouse",
                "boards": [
                    {"token": "alpha", "company": "Alpha"},
                    {"token": "beta", "company": "Beta"},
                ],
                "report_defaults": {
                    "location": "Singapore",
                    "role_title_regex": ROLE_REGEX,
                },
            }
        ),
        encoding="utf-8",
    )
    return config_path


def _payloads():
    return {
        "alpha": make_payload(
            "alpha",
            [
                make_job(posting_id=1, title="AI Engineer", company="Alpha"),
                make_job(posting_id=2, title="Account Executive", company="Alpha"),
            ],
        ),
        "beta": make_payload(
            "beta",
            [make_job(posting_id=10, title="Data Scientist", location="Hong Kong", company="Beta")],
        ),
    }


def _fake_client_factory(payloads, errors=None):
    errors = errors or {}

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def fetch_board(self, token, company=None):
            if token in errors:
                raise errors[token]
            return payloads[token]

    return FakeClient


def test_cli_collect_and_report_roundtrip(tmp_path, session_factory, database_url, monkeypatch, capsys):
    config_path = _write_config(tmp_path)
    monkeypatch.setattr(
        "techstack.cli.GreenhouseClient", _fake_client_factory(_payloads())
    )

    exit_code = main(
        ["--config", str(config_path), "--database-url", database_url, "collect"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Collection run #1 - succeeded (2/2 boards succeeded)" in out
    assert "Totals: 3 fetched, 3 new" in out

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "report",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["filters"]["location"] == "Singapore"
    assert report["filters"]["role_title_regex"] == ROLE_REGEX
    assert report["sample"]["postings_total"] == 1
    assert report["postings"][0]["title"] == "AI Engineer"

    exit_code = main(
        ["--config", str(config_path), "--database-url", database_url, "report"]
    )
    assert exit_code == 0
    text_out = capsys.readouterr().out
    assert "Job posting report - generated" in text_out
    assert "AI Engineer" in text_out
    assert "Account Executive" not in text_out

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "report",
            "--all-locations",
            "--all-roles",
            "--company",
            "Alpha",
            "--limit",
            "1",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sample"]["postings_total"] == 2
    assert report["sample"]["listings_shown"] == 1
    assert report["filters"]["companies"] == ["Alpha"]


def test_cli_collect_json_and_board_selection(tmp_path, session_factory, database_url, monkeypatch, capsys):
    config_path = _write_config(tmp_path)
    monkeypatch.setattr(
        "techstack.cli.GreenhouseClient", _fake_client_factory(_payloads())
    )
    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "collect",
            "--board",
            "alpha",
            "--json",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "succeeded"
    assert summary["boards_configured"] == 1
    assert summary["boards_succeeded"] == 1
    assert summary["postings_fetched"] == 2
    assert summary["results"][0]["board_token"] == "alpha"
    with session_factory() as session:
        assert session.scalar(select(func.count(JobPosting.id))) == 2


def test_cli_exit_codes_for_partial_and_failed_runs(tmp_path, session_factory, database_url, monkeypatch, capsys):
    config_path = _write_config(tmp_path)
    payloads = _payloads()
    errors = {"beta": FetchError("board 'beta' returned HTTP 503", http_status=503)}
    monkeypatch.setattr(
        "techstack.cli.GreenhouseClient", _fake_client_factory(payloads, errors)
    )
    exit_code = main(
        ["--config", str(config_path), "--database-url", database_url, "collect"]
    )
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "- partial (1/2 boards succeeded)" in out
    assert "beta: FAILED" in out
    assert "previously saved postings left unchanged" in out

    errors["alpha"] = FetchError("board 'alpha' returned HTTP 500", http_status=500)
    exit_code = main(
        ["--config", str(config_path), "--database-url", database_url, "collect"]
    )
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "- failed (0/2 boards succeeded)" in out


def test_cli_friendly_errors(tmp_path, database_url, monkeypatch, capsys):
    config_path = _write_config(tmp_path)
    monkeypatch.setattr(
        "techstack.cli.GreenhouseClient", _fake_client_factory(_payloads())
    )
    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "collect",
            "--board",
            "missing",
        ]
    )
    assert exit_code == 1
    assert "unknown board token(s): missing" in capsys.readouterr().err

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--database-url",
            database_url,
            "report",
            "--role-regex",
            "(",
        ]
    )
    assert exit_code == 1
    assert "invalid role title regex" in capsys.readouterr().err

    exit_code = main(
        ["--config", str(tmp_path / "missing.yaml"), "--database-url", database_url, "report"]
    )
    assert exit_code == 1
    assert "cannot read config file" in capsys.readouterr().err


def test_load_config_validation(tmp_path):
    good = load_config(_write_config(tmp_path))
    assert [board.token for board in good.boards] == ["alpha", "beta"]
    assert good.report_defaults.location == "Singapore"
    assert good.report_defaults.role_title_regex == ROLE_REGEX

    bad_source = tmp_path / "bad_source.yaml"
    bad_source.write_text("source: lever\nboards:\n  - token: a\n", encoding="utf-8")
    try:
        load_config(bad_source)
    except ValueError as exc:
        assert "unsupported source" in str(exc)
    else:
        raise AssertionError("expected ConfigError")

    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text(
        "boards:\n  - token: a\n  - token: a\n", encoding="utf-8"
    )
    try:
        load_config(duplicate)
    except ValueError as exc:
        assert "duplicate board token" in str(exc)
    else:
        raise AssertionError("expected ConfigError")


DUP_CONTENT = (
    "<p>Build retrieval augmented generation pipelines with Python and PostgreSQL "
    "for customer support search. Evaluate answers with offline metrics and prompt "
    "tuning experiments.</p>"
)
DATA_CONTENT = (
    "<p>Design experiments and causal analyses for growth teams using SQL, Python, "
    "and dashboard reporting.</p>"
)


def _seed_duplicates(session_factory, *, job3_content=DATA_CONTENT):
    payload = make_payload(
        "dup",
        [
            make_job(
                posting_id=1,
                title="Machine Learning Engineer",
                location="Singapore",
                company="Alpha",
                content=DUP_CONTENT,
                url="https://example.test/jobs/1",
            ),
            make_job(
                posting_id=2,
                title="Machine Learning Engineer",
                location="Singapore",
                company="Alpha",
                content=DUP_CONTENT + " Kubernetes experience is a plus.",
                url="https://example.test/jobs/2",
            ),
            make_job(
                posting_id=3,
                title="Data Scientist",
                location="Singapore",
                company="Alpha",
                content=job3_content,
                url="https://example.test/jobs/3",
            ),
            make_job(
                posting_id=4,
                title="Data Scientist",
                location="Singapore",
                company="Alpha",
                content=DATA_CONTENT,
                url="https://example.test/jobs/4",
            ),
            make_job(
                posting_id=5,
                title="Payroll Manager",
                location="Singapore",
                company="Alpha",
                content="<p>Manage monthly payroll and statutory reporting for the region.</p>",
                url="https://example.test/jobs/5",
            ),
        ],
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("dup", payload)
    collect(
        source="greenhouse",
        boards=[BoardConfig(token="dup", company="Alpha")],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(),
    )


def test_duplicates_cli_detect_list_confirm_reject(session_factory, database_url, capsys):
    _seed_duplicates(session_factory)

    exit_code = main(
        ["--database-url", database_url, "duplicates", "detect", "--json"]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["postings_compared"] == 5
    assert summary["matches_found"] == 2
    assert summary["new_candidates"] == 2
    assert summary["pending_total"] == 2
    assert summary["needs_review_total"] == 0

    exit_code = main(
        ["--database-url", database_url, "duplicates", "detect"]
    )
    assert exit_code == 0
    detect_out = capsys.readouterr().out
    assert "5 postings compared" in detect_out
    assert "Candidate pairs found: 2" in detect_out
    assert "New candidates: 0; rescored existing: 2" in detect_out
    assert "Pending review: 2; needs re-review after posting changes: 0" in detect_out

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "list",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    candidates = json.loads(capsys.readouterr().out)
    assert len(candidates) == 2
    first = candidates[0]
    assert first["status"] == "pending"
    assert first["effective_status"] == "pending"
    assert first["needs_re_review"] is False
    assert first["posting_a"]["company"] == "Alpha"
    assert first["posting_a"]["url"].startswith("https://example.test/jobs/")
    assert first["posting_b"]["url"].startswith("https://example.test/jobs/")
    second = candidates[1]

    exit_code = main(["--database-url", database_url, "duplicates", "list"])
    assert exit_code == 0
    list_out = capsys.readouterr().out
    assert "Duplicate candidates (open: pending or needs re-review): 2" in list_out
    assert first["posting_a"]["url"] in list_out
    assert second["posting_b"]["url"] in list_out
    assert "score" in list_out

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "confirm",
            str(first["id"]),
            "--note",
            "same role",
        ]
    )
    assert exit_code == 0
    confirm_out = capsys.readouterr().out
    assert f"Candidate {first['id']} marked confirmed." in confirm_out
    assert "preserved" in confirm_out
    assert first["posting_a"]["url"] in confirm_out
    assert first["posting_b"]["url"] in confirm_out

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "reject",
            str(second["id"]),
            "--note",
            "different team",
        ]
    )
    assert exit_code == 0
    assert f"Candidate {second['id']} marked rejected." in capsys.readouterr().out

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "list",
            "--status",
            "confirmed",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    confirmed = json.loads(capsys.readouterr().out)
    assert [candidate["id"] for candidate in confirmed] == [first["id"]]
    assert confirmed[0]["review_note"] == "same role"
    assert confirmed[0]["reviewed_at"] is not None

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "list",
            "--status",
            "rejected",
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    rejected = json.loads(capsys.readouterr().out)
    assert [candidate["id"] for candidate in rejected] == [second["id"]]
    assert rejected[0]["review_note"] == "different team"

    exit_code = main(["--database-url", database_url, "duplicates", "list"])
    assert exit_code == 0
    assert (
        "No duplicate candidates (open: pending or needs re-review)."
        in capsys.readouterr().out
    )

    exit_code = main(
        [
            "--database-url",
            database_url,
            "duplicates",
            "detect",
            "--json",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["matches_found"] == 2
    assert summary["rescored_candidates"] == 2
    assert summary["pending_total"] == 0

    exit_code = main(
        ["--database-url", database_url, "duplicates", "confirm", "9999"]
    )
    assert exit_code == 1
    assert "not found" in capsys.readouterr().err

    with session_factory() as session:
        assert session.scalar(select(func.count(JobPosting.id))) == 5
        assert session.scalar(select(func.count(DuplicateCandidate.id))) == 2
        assert list(
            session.scalars(select(JobPosting.url).order_by(JobPosting.id))
        ) == [f"https://example.test/jobs/{index}" for index in range(1, 6)]


def test_duplicates_cli_review_interactive(session_factory, database_url, monkeypatch, capsys):
    _seed_duplicates(session_factory)
    assert main(["--database-url", database_url, "duplicates", "detect"]) == 0
    capsys.readouterr()

    answers = iter(["c", "r"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    exit_code = main(["--database-url", database_url, "duplicates", "review"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Reviewing 2 open duplicate candidate(s)." in out
    assert "-> confirmed (both postings and source links kept)" in out
    assert "-> rejected" in out
    assert (
        "Review finished: 1 confirmed, 1 rejected, 0 skipped; "
        "0 open candidate(s) remain."
    ) in out

    with session_factory() as session:
        candidates = {}
        for candidate in session.scalars(select(DuplicateCandidate)).all():
            key = (candidate.posting_a.title, candidate.posting_b.title)
            candidates[key] = candidate.status
        assert candidates[("Data Scientist", "Data Scientist")] == "confirmed"
        assert candidates[("Machine Learning Engineer", "Machine Learning Engineer")] == "rejected"
        assert list(
            session.scalars(select(JobPosting.url).order_by(JobPosting.id))
        ) == [f"https://example.test/jobs/{index}" for index in range(1, 6)]


def test_duplicates_cli_review_skip_and_quit(session_factory, database_url, monkeypatch, capsys):
    _seed_duplicates(session_factory)
    assert main(["--database-url", database_url, "duplicates", "detect"]) == 0
    capsys.readouterr()

    answers = iter(["s", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    exit_code = main(["--database-url", database_url, "duplicates", "review"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert (
        "Review finished: 0 confirmed, 0 rejected, 1 skipped; "
        "2 open candidate(s) remain."
    ) in out
    with session_factory() as session:
        statuses = set(session.scalars(select(DuplicateCandidate.status)).all())
        assert statuses == {"pending"}


def test_duplicates_cli_surfaces_changed_pairs_for_re_review(
    session_factory, database_url, capsys
):
    _seed_duplicates(session_factory)
    assert main(["--database-url", database_url, "duplicates", "detect"]) == 0
    capsys.readouterr()
    # Candidate 1 is the exact duplicate pair and has the highest score.
    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "confirm",
                "1",
                "--note",
                "same role",
            ]
        )
        == 0
    )
    capsys.readouterr()

    _seed_duplicates(
        session_factory,
        job3_content=DATA_CONTENT + " Also mentor analysts on experiment design.",
    )

    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "list",
                "--format",
                "json",
            ]
        )
        == 0
    )
    open_docs = json.loads(capsys.readouterr().out)
    by_id = {doc["id"]: doc for doc in open_docs}
    assert by_id[1]["status"] == "confirmed"
    assert by_id[1]["effective_status"] == "needs_review"
    assert by_id[1]["needs_re_review"] is True

    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "list",
                "--status",
                "confirmed",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == []

    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "list",
                "--status",
                "needs_review",
            ]
        )
        == 0
    )
    re_review_out = capsys.readouterr().out
    assert (
        "needs_review (recorded status: confirmed; a posting changed since review)"
        in re_review_out
    )

    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "confirm",
                "1",
                "--note",
                "still same role after edit",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "--database-url",
                database_url,
                "duplicates",
                "list",
                "--status",
                "confirmed",
                "--format",
                "json",
            ]
        )
        == 0
    )
    confirmed = json.loads(capsys.readouterr().out)
    assert [doc["id"] for doc in confirmed] == [1]
    assert confirmed[0]["effective_status"] == "confirmed"
    assert confirmed[0]["needs_re_review"] is False


EXTRACT_A_HTML = (
    "<p>We are hiring a Senior Machine Learning Engineer. Build retrieval augmented "
    "generation pipelines with Python. Docker is preferred.</p>"
)
EXTRACT_B_HTML = (
    "<p>Join as a Data Analyst to build SQL dashboards. Python is required.</p>"
)


def _seed_extraction_postings(session_factory):
    payload = make_payload(
        "ext",
        [
            make_job(
                posting_id=1,
                title="Machine Learning Engineer",
                location="Singapore",
                company="Alpha",
                content=EXTRACT_A_HTML,
                url="https://example.test/jobs/1",
            ),
            make_job(
                posting_id=2,
                title="Data Analyst",
                location="Singapore",
                company="Alpha",
                content=EXTRACT_B_HTML,
                url="https://example.test/jobs/2",
            ),
            make_job(
                posting_id=3,
                title="ML Engineer",
                location="Singapore",
                company="Alpha",
                content=EXTRACT_A_HTML,
                url="https://example.test/jobs/3",
            ),
        ],
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("ext", payload)
    collect(
        source="greenhouse",
        boards=[BoardConfig(token="ext", company="Alpha")],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(),
    )


def _fake_extract_client(fail_markers=()):
    instances = []

    class FakeDeepSeekClient:
        def __init__(self, *args, **kwargs):
            self.model = kwargs.get("model")
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def extract(self, description_text):
            for marker in fail_markers:
                if marker in description_text:
                    raise ExtractionError("simulated API failure")
            if "Data Analyst" in description_text:
                raw = json.dumps(
                    {
                        "role": {"role": "Data Analyst", "evidence": "Data Analyst"},
                        "seniority": None,
                        "experience": None,
                        "required_skills": [
                            {"skill": "SQL", "evidence": "SQL dashboards"}
                        ],
                        "preferred_skills": [],
                    }
                )
            else:
                raw = json.dumps(
                    {
                        "role": {
                            "role": "Machine Learning Engineer",
                            "evidence": "Senior Machine Learning Engineer",
                        },
                        "seniority": {
                            "seniority": "Senior",
                            "evidence": "Senior Machine Learning Engineer",
                        },
                        "experience": None,
                        "required_skills": [
                            {
                                "skill": "RAG",
                                "evidence": "retrieval augmented generation pipelines",
                            },
                            {"skill": "Python", "evidence": "Python"},
                        ],
                        "preferred_skills": [
                            {"skill": "Docker", "evidence": "Docker is preferred"}
                        ],
                    }
                )
            return parse_extraction(raw, description_text)

    return FakeDeepSeekClient, instances


def test_cli_extract_dry_run_and_missing_key(
    session_factory, database_url, monkeypatch, capsys
):
    _seed_extraction_postings(session_factory)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    exit_code = main(
        ["--database-url", database_url, "extract", "--dry-run", "--json"]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["postings_considered"] == 3
    assert summary["descriptions_considered"] == 2
    assert summary["descriptions_pending"] == 2
    assert summary["descriptions_requested"] == 2
    assert summary["extracted"] == 0
    assert summary["dry_run"] is True

    exit_code = main(["--database-url", database_url, "extract"])
    assert exit_code == 1
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err


def test_cli_extract_with_fake_client_and_cache(
    session_factory, database_url, monkeypatch, capsys
):
    _seed_extraction_postings(session_factory)
    fake_client, instances = _fake_extract_client()
    monkeypatch.setattr("techstack.cli.DeepSeekClient", fake_client)

    exit_code = main(["--database-url", database_url, "extract", "--json"])
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["descriptions_considered"] == 2
    assert summary["descriptions_requested"] == 2
    assert summary["extracted"] == 2
    assert summary["failed"] == 0
    assert summary["skills_stored"] == 4
    assert summary["dry_run"] is False
    assert len(instances) == 1
    assert instances[0].model == "deepseek-flash"

    exit_code = main(["--database-url", database_url, "extract"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Already extracted: 2; pending: 0; requested this run: 0" in out
    assert "Extracted: 0; failed: 0" in out
    assert "Dry run" not in out
    assert len(instances) == 1

    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 2
        assert session.scalar(select(func.count(ExtractionSkill.id))) == 4


def test_cli_extract_partial_and_failed_exit_codes(
    session_factory, database_url, monkeypatch, capsys
):
    _seed_extraction_postings(session_factory)
    fake_client, instances = _fake_extract_client(fail_markers=("Data Analyst",))
    monkeypatch.setattr("techstack.cli.DeepSeekClient", fake_client)

    exit_code = main(["--database-url", database_url, "extract"])
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "Extracted: 1; failed: 1; skills stored: 3" in out
    assert "! " in out and "simulated API failure" in out

    # Failed descriptions are skipped by default so limited/full runs advance.
    exit_code = main(["--database-url", database_url, "extract"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "requested this run: 0" in out
    assert "Previously failed descriptions in scope: 1" in out
    assert "skipped; use --retry-failed to retry" in out
    assert "recorded failure" in out
    assert len(instances) == 1

    exit_code = main(
        ["--database-url", database_url, "extract", "--retry-failed"]
    )
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "Extracted: 0; failed: 1" in out
    assert "included for retry" in out
    assert "attempts 2" in out
    assert len(instances) == 2
    with session_factory() as session:
        assert session.scalar(select(func.count(PostingExtraction.id))) == 1
        failure = session.scalars(
            select(ExtractionFailure)
        ).one()
        assert failure.attempts == 2


def test_cli_extract_empty_database_needs_no_key(
    session_factory, database_url, monkeypatch, capsys
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    exit_code = main(["--database-url", database_url, "extract"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Extracted: 0; failed: 0" in out
    assert "requested this run: 0" in out


def test_cli_extract_selection_filters_and_model_identity(
    session_factory, database_url, monkeypatch, capsys
):
    _seed_extraction_postings(session_factory)
    fake_client, instances = _fake_extract_client()
    monkeypatch.setattr("techstack.cli.DeepSeekClient", fake_client)

    exit_code = main(
        [
            "--database-url",
            database_url,
            "extract",
            "--dry-run",
            "--location",
            "Singapore",
            "--role-regex",
            "data analyst",
            "--json",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["postings_considered"] == 1
    assert summary["descriptions_considered"] == 1
    assert summary["descriptions_requested"] == 1
    assert summary["location"] == "Singapore"
    assert summary["role_title_regex"] == "data analyst"

    exit_code = main(
        [
            "--database-url",
            database_url,
            "extract",
            "--location",
            "Singapore",
            "--role-regex",
            "data analyst",
            "--model",
            "deepseek-v4-pro",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Extraction (version skills-v3, model deepseek-v4-pro)" in out
    assert "Selection: location contains 'Singapore'; title matches 'data analyst'" in out
    assert "Postings in scope: 1; distinct descriptions: 1" in out
    assert "Extracted: 1; failed: 0; skills stored: 1" in out
    assert len(instances) == 1
    assert instances[0].model == "deepseek-v4-pro"
    with session_factory() as session:
        extraction = session.scalars(select(PostingExtraction)).one()
        assert extraction.model == "deepseek-v4-pro"
        assert extraction.role == "Data Analyst"

    exit_code = main(
        [
            "--database-url",
            database_url,
            "extract",
            "--dry-run",
            "--role-regex",
            "(",
        ]
    )
    assert exit_code == 1
    assert "invalid role title regex" in capsys.readouterr().err


def _seed_renormalize_rows(session_factory):
    extracted_at = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        extraction = PostingExtraction(
            description_hash="stale-default",
            extraction_version="skills-v3",
            model="deepseek-flash",
            extracted_at=extracted_at,
        )
        extraction.skills = [
            ExtractionSkill(
                skill_key="ai llm powered applications",
                skill_name="AI/LLM-powered applications",
                raw_skill="AI/LLM-powered applications",
                requirement="required",
                evidence_text="Build AI/LLM-powered applications",
            ),
            ExtractionSkill(
                skill_key="llm applications",
                skill_name="LLM applications",
                raw_skill="LLM applications",
                requirement="required",
                evidence_text="LLM applications",
            ),
            ExtractionSkill(
                skill_key="kubernetes",
                skill_name="Kubernetes",
                raw_skill="Kubernetes",
                requirement="preferred",
                evidence_text="Kubernetes is preferred",
            ),
        ]
        other = PostingExtraction(
            description_hash="stale-other",
            extraction_version="skills-v4",
            model="deepseek-v4-pro",
            extracted_at=extracted_at,
        )
        other.skills = [
            ExtractionSkill(
                skill_key="k8s",
                skill_name="k8s",
                raw_skill="k8s",
                requirement="required",
                evidence_text="k8s clusters",
            )
        ]
        session.add_all([extraction, other])


def test_cli_renormalize_skills_output_and_exit_codes(
    session_factory, database_url, capsys
):
    _seed_renormalize_rows(session_factory)

    exit_code = main(
        [
            "--database-url",
            database_url,
            "renormalize-skills",
            "--dry-run",
            "--json",
        ]
    )
    assert exit_code == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry == {
        "extraction_version": "skills-v3",
        "model": "deepseek-flash",
        "dry_run": True,
        "scanned": 3,
        "updated": 1,
        "duplicate_rows_deleted": 1,
        "preferred_rows_deleted": 0,
        "unchanged": 1,
    }

    exit_code = main(
        ["--database-url", database_url, "renormalize-skills"]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Skill re-normalization (version skills-v3, model deepseek-flash)" in out
    assert (
        "Scanned: 3; updated: 1; duplicate rows deleted: 1; "
        "preferred rows deleted by required-wins: 0; unchanged: 1"
    ) in out
    assert "Dry run" not in out

    exit_code = main(
        ["--database-url", database_url, "renormalize-skills", "--json"]
    )
    assert exit_code == 0
    second = json.loads(capsys.readouterr().out)
    assert second["scanned"] == 2
    assert second["updated"] == 0
    assert second["duplicate_rows_deleted"] == 0
    assert second["preferred_rows_deleted"] == 0
    assert second["unchanged"] == 2

    exit_code = main(
        [
            "--database-url",
            database_url,
            "renormalize-skills",
            "--extraction-version",
            "skills-v4",
            "--model",
            "deepseek-v4-pro",
            "--dry-run",
            "--json",
        ]
    )
    assert exit_code == 0
    filtered = json.loads(capsys.readouterr().out)
    assert filtered["extraction_version"] == "skills-v4"
    assert filtered["model"] == "deepseek-v4-pro"
    assert filtered["scanned"] == 1
    assert filtered["updated"] == 1

    exit_code = main(
        [
            "--database-url",
            database_url,
            "renormalize-skills",
            "--model",
            "",
        ]
    )
    assert exit_code == 1
    assert "model must not be empty" in capsys.readouterr().err

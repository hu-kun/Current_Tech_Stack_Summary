"""Explicit data provenance markers for Skill Lab fixtures and snapshots."""

from __future__ import annotations

from typing import Any

SYNTHETIC_DEMO_PROVENANCE = "synthetic_demo"
COLLECTED_PROVENANCE = "collected"
SYNTHETIC_SAMPLE_PROVENANCE = "synthetic_sample_fixture"

SAMPLE_FIXTURE_ID = "skilllab-acceptance-fixture-v1"
DEMO_FIXTURE_ID = "skilllab-demo-v1"
DEMO_BOARD_TOKEN = "skilllab-demo"
SYNTHETIC_URL_PREFIX = "https://example.test/"
APPROVED_PUBLIC_FIXTURE_IDS = frozenset({DEMO_FIXTURE_ID})
ALLOWED_SNAPSHOT_PROVENANCE = frozenset(
    {SYNTHETIC_DEMO_PROVENANCE, COLLECTED_PROVENANCE}
)

SYNTHETIC_NOTICE = (
    "Synthetic demo data for local testing; not collected market data and "
    "not current US demand."
)
SAMPLE_NOTICE = (
    "Sample mode uses a synthetic acceptance fixture; not current US demand."
)


def classify_posting_provenance(board_token: str | None, url: str | None) -> str:
    """Classify one posting as synthetic, collected, or ambiguous.

    The demo board token is the authoritative synthetic source marker. A demo
    token with a non-fixture URL is ambiguous and rejected; other boards are
    collected postings even when local tests use example.test URLs.
    """
    has_demo_token = (board_token or "") == DEMO_BOARD_TOKEN
    has_demo_url = (url or "").startswith(SYNTHETIC_URL_PREFIX)
    if has_demo_token and has_demo_url:
        return "synthetic"
    if has_demo_token:
        return "ambiguous"
    return "collected"


def is_synthetic_demo_posting(posting: Any) -> bool:
    return (
        classify_posting_provenance(
            getattr(posting, "board_token", None),
            getattr(posting, "url", None),
        )
        == "synthetic"
    )


def is_approved_public_snapshot(snapshot: Any) -> bool:
    return (
        getattr(snapshot, "state", None) == "published"
        and getattr(snapshot, "provenance", None) == SYNTHETIC_DEMO_PROVENANCE
        and getattr(snapshot, "fixture_id", None) in APPROVED_PUBLIC_FIXTURE_IDS
    )


def snapshot_synthetic_notice(provenance: str | None) -> str:
    if provenance == SYNTHETIC_DEMO_PROVENANCE:
        return SYNTHETIC_NOTICE
    return ""


def sample_provenance_text() -> str:
    return (
        "Synthetic public-safe acceptance fixture from SKILL_LAB.md; "
        "not collected market data and not current US demand."
    )


__all__ = [
    "ALLOWED_SNAPSHOT_PROVENANCE",
    "APPROVED_PUBLIC_FIXTURE_IDS",
    "COLLECTED_PROVENANCE",
    "DEMO_BOARD_TOKEN",
    "DEMO_FIXTURE_ID",
    "SAMPLE_FIXTURE_ID",
    "SAMPLE_NOTICE",
    "SYNTHETIC_DEMO_PROVENANCE",
    "SYNTHETIC_NOTICE",
    "SYNTHETIC_SAMPLE_PROVENANCE",
    "SYNTHETIC_URL_PREFIX",
    "classify_posting_provenance",
    "is_approved_public_snapshot",
    "is_synthetic_demo_posting",
    "sample_provenance_text",
    "snapshot_synthetic_notice",
]

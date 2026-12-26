from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime
from typing import Any, Sequence

from sqlalchemy.exc import SQLAlchemyError

from .collector import CollectionSummary, collect
from .config import ConfigError, get_database_url, load_config
from .db import create_db_engine, create_session_factory
from .demo_data import seed_demo_data
from .duplicates import (
    detect_duplicates,
    effective_status,
    list_candidates,
    set_candidate_status,
)
from .evaluation import (
    evaluate_labels,
    load_labels,
    render_evaluation_text,
    write_label_worksheet,
)
from .extraction import (
    DEFAULT_MODEL,
    EXTRACTION_VERSION,
    DeepSeekClient,
    ExtractionError,
    ExtractionRunSummary,
    SkillRenormalizationSummary,
    extract_pending_descriptions,
    renormalize_cached_skills,
)
from .greenhouse import GreenhouseClient
from .embeddings import EMBED_BATCH_SIZE, EmbeddingError, embed_pending_descriptions
from .learning import (
    ProfileError,
    LearningProfile,
    build_learning_report,
    default_profile_path,
    load_profile,
    parse_skills_text,
    render_learning_text,
    save_profile,
)
from .models import DuplicateCandidate, JobPosting
from .questions import (
    DeepSeekAnswerClient,
    QuestionError,
    QuestionOptions,
    answer_question,
    render_answer_text,
)
from .retrieval import (
    SEARCH_MODES,
    SearchOptions,
    render_search_text,
    search_postings,
)
from .search_eval import (
    DEFAULT_QUESTIONS_PATH,
    SearchEvalError,
    evaluate_search,
    load_search_questions,
    render_search_eval_text,
)
from .qualification import (
    QUALIFICATION_VERSION,
    QualificationDeepSeekClient,
    extract_pending_qualifications,
)
from .replay import (
    DEFAULT_FIXTURE_PATH as DEFAULT_REPLAY_FIXTURE,
    ReplayError,
    build_replay_report,
    load_replay_fixture,
    render_replay_text,
    split_replay_fixture,
    write_blind_review_packet,
)
from .report import ReportFilters, build_report, iso_utc, render_text_report
from .skill_vocabulary import load_skill_vocabulary
from .snapshots import (
    DEFAULT_SCOPE_ID as DEFAULT_SNAPSHOT_SCOPE,
    SnapshotError,
    build_scope_inventory,
    build_snapshot,
    compute_snapshot_changes,
    publish_snapshot,
    record_review_event,
    show_snapshot,
)
from .skills import (
    SkillReportOptions,
    build_skill_report,
    render_skill_report_text,
)

EXIT_CODES = {"succeeded": 0, "partial": 2, "failed": 1}


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return iso_utc(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="techstack",
        description=(
            "Collect public Greenhouse job postings into PostgreSQL and "
            "report on the collected postings."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to boards YAML config (default: config/boards.yaml).",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="SQLAlchemy database URL (default: TECHSTACK_DATABASE_URL or .env).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser(
        "collect",
        help="Fetch configured Greenhouse boards and store postings and observations.",
    )
    collect_parser.add_argument(
        "--board",
        action="append",
        dest="boards",
        metavar="TOKEN",
        help="Collect only this configured board token (repeatable).",
    )
    collect_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the collection summary as JSON.",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Print a listing report of collected postings.",
    )
    report_parser.add_argument(
        "--location",
        default=None,
        help=(
            "Case-insensitive location substring "
            "(default: config report_defaults.location)."
        ),
    )
    report_parser.add_argument(
        "--all-locations",
        action="store_true",
        help="Do not filter by location.",
    )
    report_parser.add_argument(
        "--role-regex",
        default=None,
        help=(
            "Case-insensitive regular expression for posting titles "
            "(default: config report_defaults.role_title_regex)."
        ),
    )
    report_parser.add_argument(
        "--all-roles",
        action="store_true",
        help="Do not filter posting titles by role.",
    )
    report_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    report_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed on their board.",
    )
    report_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of listing rows to print.",
    )
    report_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text).",
    )

    skills_parser = subparsers.add_parser(
        "skills",
        help="Report skill frequencies and first-observed-period trends.",
    )
    skills_parser.add_argument(
        "--location",
        default=None,
        help=(
            "Case-insensitive location substring "
            "(default: config report_defaults.location)."
        ),
    )
    skills_parser.add_argument(
        "--all-locations", action="store_true", help="Do not filter by location."
    )
    skills_parser.add_argument(
        "--role-regex",
        default=None,
        help=(
            "Case-insensitive title regular expression "
            "(default: config report_defaults.role_title_regex)."
        ),
    )
    skills_parser.add_argument(
        "--all-roles", action="store_true", help="Do not filter posting titles."
    )
    skills_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    skills_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed.",
    )
    skills_parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Maximum skills per table; 0 shows all (default: 20).",
    )
    skills_parser.add_argument(
        "--period",
        choices=["month", "week"],
        default="month",
        help="Trend period based on first_observed_at (default: month).",
    )
    skills_parser.add_argument(
        "--extraction-version", default=EXTRACTION_VERSION
    )
    skills_parser.add_argument("--model", default=DEFAULT_MODEL)
    skills_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Compare cached extractions with a hand-labeled YAML set.",
    )
    evaluate_parser.add_argument(
        "--labels",
        default="evaluation/hand_labels.yaml",
        help="Path to labels YAML (default: evaluation/hand_labels.yaml).",
    )
    evaluate_parser.add_argument(
        "--vocabulary", default=None, help="Use the explicit aliases in this skill vocabulary YAML."
    )
    evaluate_parser.add_argument(
        "--extraction-version", default=EXTRACTION_VERSION
    )
    evaluate_parser.add_argument("--model", default=DEFAULT_MODEL)
    evaluate_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="Evaluate competing frozen extractors on a public-safe replay fixture.",
    )
    replay_parser.add_argument(
        "--fixture",
        default=DEFAULT_REPLAY_FIXTURE,
        help=f"Replay fixture YAML (default: {DEFAULT_REPLAY_FIXTURE}).",
    )
    replay_parser.add_argument(
        "--vocabulary",
        default=None,
        help="Skill vocabulary YAML (default: fixture vocabulary).",
    )
    replay_parser.add_argument(
        "--split-by",
        choices=["company", "duplicate_family"],
        default="company",
        help="Group-aware development/locked evaluation split (default: company).",
    )
    replay_parser.add_argument(
        "--blind-output",
        default=None,
        help="Write a prediction-free blind review packet for the drilldown.",
    )
    replay_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    qualification_parser = subparsers.add_parser(
        "qualification",
        help="Versioned qualification extraction experiment (no automatic paid calls).",
    )
    qualification_sub = qualification_parser.add_subparsers(
        dest="qualification_command", required=True
    )
    qualification_extract = qualification_sub.add_parser(
        "extract",
        help="Extract qualification claims into the separate versioned cache.",
    )
    qualification_extract.add_argument(
        "--extraction-version", default=QUALIFICATION_VERSION
    )
    qualification_extract.add_argument("--model", default=DEFAULT_MODEL)
    qualification_extract.add_argument("--limit", type=int, default=None)
    qualification_extract.add_argument("--include-inactive", action="store_true")
    qualification_extract.add_argument("--retry-failed", action="store_true")
    qualification_extract.add_argument("--dry-run", action="store_true")
    qualification_extract.add_argument("--json", action="store_true")

    demo_seed_parser = subparsers.add_parser(
        "demo-seed",
        help="Seed a public-safe synthetic Skill Lab demo snapshot (no network or model calls).",
    )
    demo_seed_parser.add_argument("--model", default=DEFAULT_MODEL)
    demo_seed_parser.add_argument("--json", action="store_true")

    worksheet_parser = subparsers.add_parser(
        "label-worksheet",
        help="Generate a Markdown worksheet for human skill labeling.",
    )
    worksheet_parser.add_argument(
        "--output",
        required=True,
        help="Path to write the Markdown labeling worksheet.",
    )
    worksheet_parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of postings to include (default: 50).",
    )
    worksheet_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic selection (default: 0).",
    )
    worksheet_parser.add_argument(
        "--location",
        default=None,
        help="Only include postings whose location contains this text (case-insensitive).",
    )
    worksheet_parser.add_argument(
        "--role-regex",
        default=None,
        help=(
            "Only include postings whose title matches this PostgreSQL "
            "case-insensitive regular expression."
        ),
    )
    worksheet_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    worksheet_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Also include postings no longer listed.",
    )
    worksheet_parser.add_argument(
        "--extraction-version",
        default=EXTRACTION_VERSION,
        help=(
            "Extraction version shown as cached reference "
            f"(default: {EXTRACTION_VERSION})."
        ),
    )
    worksheet_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Extraction model shown as cached reference "
            f"(default: {DEFAULT_MODEL})."
        ),
    )

    learning_parser = subparsers.add_parser(
        "learning",
        help="Suggest learning priorities from extracted skills and your profile.",
    )
    learning_parser.add_argument(
        "--skills",
        default=None,
        help="Comma-separated skills you already have (overrides profile skills).",
    )
    learning_parser.add_argument(
        "--profile",
        default=None,
        help=(
            "Path to a local profile YAML "
            "(default: TECHSTACK_PROFILE or .techstack/profile.yaml)."
        ),
    )
    learning_parser.add_argument(
        "--role",
        default=None,
        help="Target role, matched against extracted role values.",
    )
    learning_parser.add_argument(
        "--years",
        type=float,
        default=None,
        help="Years of experience, used for the experience-fit signal.",
    )
    learning_parser.add_argument(
        "--location",
        default=None,
        help=(
            "Case-insensitive location substring "
            "(default: config report_defaults.location)."
        ),
    )
    learning_parser.add_argument(
        "--all-locations", action="store_true", help="Do not filter by location."
    )
    learning_parser.add_argument(
        "--role-regex",
        default=None,
        help=(
            "Case-insensitive title regular expression "
            "(default: config report_defaults.role_title_regex)."
        ),
    )
    learning_parser.add_argument(
        "--all-roles", action="store_true", help="Do not filter posting titles."
    )
    learning_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    learning_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed.",
    )
    learning_parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum suggestions to show; 0 shows all (default: 10).",
    )
    learning_parser.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    learning_parser.add_argument("--model", default=DEFAULT_MODEL)
    learning_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    profile_parser = subparsers.add_parser(
        "profile",
        help="Show or update the local learning profile (never uploaded).",
    )
    profile_sub = profile_parser.add_subparsers(
        dest="profile_command", required=True
    )
    profile_show = profile_sub.add_parser("show", help="Show the local profile.")
    profile_show.add_argument("--profile", default=None)
    profile_show.add_argument(
        "--format", choices=["text", "json"], default="text"
    )
    profile_set = profile_sub.add_parser("set", help="Update the local profile.")
    profile_set.add_argument("--profile", default=None)
    profile_set.add_argument(
        "--skills",
        default=None,
        help="Comma-separated skills; pass an empty string to clear.",
    )
    profile_set.add_argument(
        "--role", default=None, help="Target role; pass an empty string to clear."
    )
    profile_set.add_argument(
        "--years",
        type=float,
        default=None,
        help="Years of experience (must be zero or greater).",
    )

    embed_parser = subparsers.add_parser(
        "embed",
        help="Index description passages with a local embedding model (no DeepSeek calls).",
    )
    embed_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of unindexed descriptions to embed.",
    )
    embed_parser.add_argument(
        "--backend",
        choices=["hashing", "sentence-transformers"],
        default=None,
        help=(
            "Embedding backend (default: TECHSTACK_EMBEDDING_BACKEND or "
            "'hashing', which needs no download)."
        ),
    )
    embed_parser.add_argument(
        "--model",
        default=None,
        help="Embedding model name (default from the backend or TECHSTACK_EMBEDDING_MODEL).",
    )
    embed_parser.add_argument(
        "--batch-size", type=int, default=EMBED_BATCH_SIZE
    )
    embed_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be embedded without computing vectors.",
    )
    embed_parser.add_argument(
        "--json", action="store_true", help="Print the summary as JSON."
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Search collected postings with keyword, semantic, or hybrid retrieval.",
    )
    search_parser.add_argument("query", help="Keywords or a question to search for.")
    search_parser.add_argument(
        "--mode", choices=list(SEARCH_MODES), default="hybrid"
    )
    search_parser.add_argument(
        "--limit", type=int, default=10, help="Maximum results (default: 10)."
    )
    search_parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model to use for semantic search (default from config).",
    )
    search_parser.add_argument(
        "--location",
        default=None,
        help="Case-insensitive location substring (default: config report_defaults.location).",
    )
    search_parser.add_argument(
        "--all-locations", action="store_true", help="Do not filter by location."
    )
    search_parser.add_argument(
        "--role-regex",
        default=None,
        help="Case-insensitive title regex (default: config report_defaults.role_title_regex).",
    )
    search_parser.add_argument(
        "--all-roles", action="store_true", help="Do not filter posting titles."
    )
    search_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    search_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed.",
    )
    search_parser.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    search_parser.add_argument("--model", default=DEFAULT_MODEL)
    search_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Answer a question from skill counts, trends, and posting retrieval.",
    )
    ask_parser.add_argument("question", help="Plain-language question about the postings.")
    ask_parser.add_argument(
        "--limit", type=int, default=5, help="Posting search results to retrieve (default: 5)."
    )
    ask_parser.add_argument(
        "--top", type=int, default=5, help="Top skills shown when none are named (default: 5)."
    )
    ask_parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model for semantic retrieval (default from config).",
    )
    ask_parser.add_argument(
        "--location",
        default=None,
        help="Case-insensitive location substring (default: config report_defaults.location).",
    )
    ask_parser.add_argument(
        "--all-locations", action="store_true", help="Do not filter by location."
    )
    ask_parser.add_argument(
        "--role-regex",
        default=None,
        help="Case-insensitive title regex (default: config report_defaults.role_title_regex).",
    )
    ask_parser.add_argument(
        "--all-roles", action="store_true", help="Do not filter posting titles."
    )
    ask_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    ask_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed.",
    )
    ask_parser.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    ask_parser.add_argument("--model", default=DEFAULT_MODEL)
    ask_parser.add_argument(
        "--llm",
        action="store_true",
        help=(
            "Summarize the retrieved evidence with DeepSeek (requires "
            "DEEPSEEK_API_KEY; off by default, no model call is made without it)."
        ),
    )
    ask_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run the FastAPI portal (dashboard, search, learning, ask).",
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--public-demo",
        action="store_true",
        default=None,
        help=(
            "Serve only approved synthetic demo sources and disable local "
            "profile prefill (also enabled by TECHSTACK_PUBLIC_DEMO=1)."
        ),
    )

    refresh_parser = subparsers.add_parser(
        "refresh",
        help=(
            "Scheduled refresh: collect boards, detect duplicates, and embed new "
            "descriptions with the local embedding model (no DeepSeek calls)."
        ),
    )
    refresh_parser.add_argument(
        "--board",
        action="append",
        dest="boards",
        metavar="TOKEN",
        help="Collect only this configured board token (repeatable).",
    )
    refresh_parser.add_argument(
        "--no-embed",
        action="store_true",
        help="Skip embedding pending descriptions.",
    )
    refresh_parser.add_argument(
        "--embedding-backend",
        choices=["hashing", "sentence-transformers"],
        default=None,
    )
    refresh_parser.add_argument("--embedding-model", default=None)
    refresh_parser.add_argument("--embed-limit", type=int, default=None)
    refresh_parser.add_argument(
        "--json", action="store_true", help="Print the refresh summary as JSON."
    )

    eval_search_parser = subparsers.add_parser(
        "evaluate-search",
        help="Measure retrieval (and optional answer citations) on labeled questions.",
    )
    eval_search_parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help=f"Path to questions YAML (default: {DEFAULT_QUESTIONS_PATH}).",
    )
    eval_search_parser.add_argument("--k", type=int, default=5, help="Results to check (default: 5).")
    eval_search_parser.add_argument("--mode", choices=list(SEARCH_MODES), default="hybrid")
    eval_search_parser.add_argument("--embedding-model", default=None)
    eval_search_parser.add_argument(
        "--check-answers",
        action="store_true",
        help="Also run the question handler and check whether answers cite relevant postings.",
    )
    eval_search_parser.add_argument(
        "--location",
        default=None,
        help="Case-insensitive location substring (default: config report_defaults.location).",
    )
    eval_search_parser.add_argument(
        "--all-locations", action="store_true", help="Do not filter by location."
    )
    eval_search_parser.add_argument(
        "--role-regex",
        default=None,
        help="Case-insensitive title regex (default: config report_defaults.role_title_regex).",
    )
    eval_search_parser.add_argument(
        "--all-roles", action="store_true", help="Do not filter posting titles."
    )
    eval_search_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only include postings from this company (repeatable).",
    )
    eval_search_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings no longer listed.",
    )
    eval_search_parser.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    eval_search_parser.add_argument("--model", default=DEFAULT_MODEL)
    eval_search_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract skills and supporting evidence from descriptions with DeepSeek.",
    )
    extract_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of uncached descriptions to send to the API.",
    )
    extract_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"DeepSeek model name (default: {DEFAULT_MODEL}).",
    )
    extract_parser.add_argument(
        "--extraction-version",
        default=EXTRACTION_VERSION,
        help=(
            "Cache/prompt version key stored with each extraction "
            f"(default: {EXTRACTION_VERSION})."
        ),
    )
    extract_parser.add_argument(
        "--location",
        default=None,
        help="Only extract postings whose location contains this text (case-insensitive).",
    )
    extract_parser.add_argument(
        "--role-regex",
        default=None,
        help=(
            "Only extract postings whose title matches this PostgreSQL "
            "case-insensitive regular expression."
        ),
    )
    extract_parser.add_argument(
        "--company",
        action="append",
        default=None,
        metavar="NAME",
        help="Only extract postings from this company (repeatable).",
    )
    extract_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Also include descriptions of postings no longer listed.",
    )
    extract_parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Retry descriptions whose previous extraction attempt failed "
            "(failed descriptions are skipped by default so limited runs advance)."
        ),
    )
    extract_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be extracted without calling DeepSeek.",
    )
    extract_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the extraction summary as JSON.",
    )

    renormalize_parser = subparsers.add_parser(
        "renormalize-skills",
        help="Re-apply the current skill alias table to cached extraction skills.",
    )
    renormalize_parser.add_argument(
        "--extraction-version",
        default=EXTRACTION_VERSION,
        help=(
            "Only re-normalize extractions stored under this version "
            f"(default: {EXTRACTION_VERSION})."
        ),
    )
    renormalize_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Only re-normalize extractions produced by this model "
            f"(default: {DEFAULT_MODEL})."
        ),
    )
    renormalize_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing to the database.",
    )
    renormalize_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the re-normalization summary as JSON.",
    )

    snapshot_parser = subparsers.add_parser(
        "snapshot",
        help="Build, inspect and publish reproducible Skill Lab snapshots.",
    )
    snapshot_sub = snapshot_parser.add_subparsers(
        dest="snapshot_command", required=True
    )
    inventory_parser = snapshot_sub.add_parser(
        "inventory",
        help=(
            "Inventory boards, locations, cohort counts, extraction coverage "
            "and unresolved locations without writing."
        ),
    )
    inventory_parser.add_argument(
        "--scope", default=DEFAULT_SNAPSHOT_SCOPE,
        help=f"Configured scope preset (default: {DEFAULT_SNAPSHOT_SCOPE}).",
    )
    inventory_parser.add_argument("--extraction-version", default=EXTRACTION_VERSION)
    inventory_parser.add_argument("--model", default=DEFAULT_MODEL)
    inventory_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    snapshot_build_parser = snapshot_sub.add_parser(
        "build",
        help="Build a pinned snapshot from one collection run (no model calls).",
    )
    snapshot_build_parser.add_argument(
        "--scope", default=DEFAULT_SNAPSHOT_SCOPE,
        help=f"Configured scope preset (default: {DEFAULT_SNAPSHOT_SCOPE}).",
    )
    snapshot_build_parser.add_argument(
        "--run-id", type=int, default=None,
        help="Collection run to pin (default: latest run).",
    )
    snapshot_build_parser.add_argument(
        "--extraction-version", default=EXTRACTION_VERSION,
        help="Pinned extractor version to read from the local cache.",
    )
    snapshot_build_parser.add_argument("--model", default=DEFAULT_MODEL)
    snapshot_build_parser.add_argument(
        "--vocabulary", default=None,
        help=(
            "Skill vocabulary YAML to pin; defaults to "
            "evaluation/skill_vocabulary.yaml when present."
        ),
    )
    snapshot_build_parser.add_argument(
        "--no-publish", action="store_true",
        help="Build the snapshot without moving the published scope pointer.",
    )
    snapshot_build_parser.add_argument(
        "--json", action="store_true",
        help="Print the build summary as JSON.",
    )

    snapshot_show_parser = snapshot_sub.add_parser(
        "show", help="Show a snapshot's pins, coverage, members and rollups."
    )
    snapshot_show_parser.add_argument("--snapshot-id", type=int, required=True)
    snapshot_show_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    snapshot_publish_parser = snapshot_sub.add_parser(
        "publish",
        help="Recheck completeness and publish a completed snapshot atomically.",
    )
    snapshot_publish_parser.add_argument("--snapshot-id", type=int, required=True)
    snapshot_publish_parser.add_argument("--json", action="store_true")

    snapshot_changes_parser = snapshot_sub.add_parser(
        "changes",
        help="Show weekly changes between adjacent compatible published snapshots.",
    )
    snapshot_changes_parser.add_argument("--scope", default=DEFAULT_SNAPSHOT_SCOPE)
    snapshot_changes_parser.add_argument(
        "--newer-snapshot-id", type=int, default=None
    )
    snapshot_changes_parser.add_argument(
        "--format", choices=["text", "json"], default="text"
    )

    snapshot_review_parser = snapshot_sub.add_parser(
        "review",
        help="Record a private local review of a requirement claim.",
    )
    snapshot_review_parser.add_argument("--snapshot-id", type=int, required=True)
    snapshot_review_parser.add_argument("--posting-id", type=int, required=True)
    snapshot_review_parser.add_argument("--claim-id", type=int, required=True)
    snapshot_review_parser.add_argument(
        "--proposed-kind",
        choices=["required", "preferred", "duty", "example", "unresolved"],
        required=True,
    )
    snapshot_review_parser.add_argument("--reason", default="")
    snapshot_review_parser.add_argument("--json", action="store_true")

    duplicates_parser = subparsers.add_parser(
        "duplicates",
        help="Find and review likely duplicate (cross-posted) postings.",
    )
    duplicates_sub = duplicates_parser.add_subparsers(
        dest="duplicates_command", required=True
    )

    detect_parser = duplicates_sub.add_parser(
        "detect",
        help="Score postings and record candidate duplicate pairs for review.",
    )
    detect_parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include postings that are no longer listed when scoring.",
    )
    detect_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the detection summary as JSON.",
    )

    list_parser = duplicates_sub.add_parser(
        "list", help="List recorded duplicate candidates."
    )
    list_parser.add_argument(
        "--status",
        choices=[
            "open",
            "pending",
            "needs_review",
            "confirmed",
            "rejected",
            "all",
        ],
        default="open",
        help=(
            "Review status to include; 'open' is pending plus pairs whose "
            "postings changed since review (default: open)."
        ),
    )
    list_parser.add_argument(
        "--limit", type=int, default=None, help="Maximum number of candidates to show."
    )
    list_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text).",
    )

    for decision_name, decision_help in (
        ("confirm", "Mark a candidate as a confirmed duplicate."),
        ("reject", "Mark a candidate as not a duplicate."),
    ):
        decision_parser = duplicates_sub.add_parser(
            decision_name, help=decision_help
        )
        decision_parser.add_argument("id", type=int, help="Duplicate candidate ID.")
        decision_parser.add_argument(
            "--note", default=None, help="Optional review note."
        )

    review_parser = duplicates_sub.add_parser(
        "review",
        help="Interactively confirm or reject pending candidates.",
    )
    review_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of pending candidates to review.",
    )
    return parser


def _format_collect_summary(summary: CollectionSummary) -> str:
    lines = [
        f"Collection run #{summary.run_id} - {summary.status} "
        f"({summary.boards_succeeded}/{summary.boards_configured} boards succeeded)"
    ]
    for result in summary.results:
        if result.status == "succeeded":
            line = (
                f"  {result.board_token}: succeeded - {result.postings_fetched} fetched, "
                f"{result.postings_new} new, {result.postings_changed} changed, "
                f"{result.postings_unchanged} unchanged, "
                f"{result.postings_relisted} relisted, "
                f"{result.postings_unlisted} no longer listed"
            )
            if result.skipped:
                line += f", {result.skipped} malformed skipped"
            line += f" ({result.duration_seconds:.1f}s)"
            lines.append(line)
        else:
            lines.append(
                f"  {result.board_token}: FAILED - {result.error} "
                "(previously saved postings left unchanged)"
            )
    lines.append(
        f"  Totals: {summary.postings_fetched} fetched, {summary.postings_new} new, "
        f"{summary.postings_changed} changed, {summary.postings_unchanged} unchanged, "
        f"{summary.postings_relisted} relisted, "
        f"{summary.postings_unlisted} no longer listed"
    )
    if summary.error_summary:
        lines.append(f"  Errors: {summary.error_summary}")
    return "\n".join(lines)


def _run_collect(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    boards = list(config.boards)
    if args.boards:
        wanted = list(dict.fromkeys(args.boards))
        known = [board.token for board in boards]
        unknown = [token for token in wanted if token not in known]
        if unknown:
            raise ConfigError(
                f"unknown board token(s): {', '.join(unknown)}; "
                f"configured: {', '.join(known)}"
            )
        boards = [board for board in boards if board.token in wanted]

    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with GreenhouseClient() as fetcher:
            summary = collect(
                source=config.source,
                boards=boards,
                session_factory=session_factory,
                fetcher=fetcher,
            )
    finally:
        engine.dispose()

    if args.json:
        print(
            json.dumps(
                asdict(summary),
                indent=2,
                default=_json_default,
                ensure_ascii=False,
            )
        )
    else:
        print(_format_collect_summary(summary))
    return EXIT_CODES.get(summary.status, 1)


def _run_report(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex

    filters = ReportFilters(
        location=location,
        role_title_regex=role_title_regex,
        include_inactive=args.include_inactive,
        companies=tuple(args.company or ()),
        limit=args.limit,
    )
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            report = build_report(
                session,
                configured_boards=config.boards,
                filters=filters,
            )
    finally:
        engine.dispose()

    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_text_report(report))
    return 0


def _run_skills(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex

    options = SkillReportOptions(
        filters=ReportFilters(
            location=location,
            role_title_regex=role_title_regex,
            include_inactive=args.include_inactive,
            companies=tuple(args.company or ()),
        ),
        extraction_version=args.extraction_version,
        model=args.model,
        period=args.period,
        top_n=args.top,
    )
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            report = build_skill_report(
                session,
                configured_boards=config.boards,
                options=options,
            )
    finally:
        engine.dispose()

    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_skill_report_text(report), end="")
    return 0


def _run_learning(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    profile = load_profile(args.profile)
    user_skills = (
        parse_skills_text(args.skills)
        if args.skills is not None
        else profile.skills
    )
    target_role = args.role if args.role is not None else profile.target_role
    years = args.years if args.years is not None else profile.years_experience

    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex

    filters = ReportFilters(
        location=location,
        role_title_regex=role_title_regex,
        include_inactive=args.include_inactive,
        companies=tuple(args.company or ()),
    )
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            report = build_learning_report(
                session,
                configured_boards=config.boards,
                filters=filters,
                user_skills=user_skills,
                target_role=target_role,
                years_experience=years,
                extraction_version=args.extraction_version,
                model=args.model,
                top_n=args.top,
            )
    finally:
        engine.dispose()

    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_learning_text(report))
    return 0


def _profile_to_dict(profile: LearningProfile, path) -> dict[str, Any]:
    return {
        "path": str(path),
        "skills": list(profile.skills),
        "target_role": profile.target_role,
        "years_experience": profile.years_experience,
    }


def _run_profile(args: argparse.Namespace) -> int:
    path = default_profile_path(args.profile)
    if args.profile_command == "show":
        profile = load_profile(args.profile)
        if args.format == "json":
            print(json.dumps(_profile_to_dict(profile, path), indent=2))
        else:
            print(f"Profile: {path}")
            print(f"  Skills: {', '.join(profile.skills) or '(none)'}")
            print(f"  Target role: {profile.target_role or '(none)'}")
            years = profile.years_experience
            print(f"  Years of experience: {years:g}" if years is not None else "  Years of experience: (none)")
        return 0

    current = load_profile(args.profile)
    skills = current.skills
    if args.skills is not None:
        skills = parse_skills_text(args.skills)
    target_role = current.target_role
    if args.role is not None:
        target_role = args.role.strip() or None
    years = args.years if args.years is not None else current.years_experience
    if years is not None and years < 0:
        raise ProfileError("years cannot be negative")
    updated = LearningProfile(
        skills=skills, target_role=target_role, years_experience=years
    )
    saved_path = save_profile(updated, args.profile)
    print(f"Saved local profile to {saved_path}")
    print(f"  Skills: {', '.join(updated.skills) or '(none)'}")
    print(f"  Target role: {updated.target_role or '(none)'}")
    print(
        f"  Years of experience: {updated.years_experience:g}"
        if updated.years_experience is not None
        else "  Years of experience: (none)"
    )
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    labels = load_labels(args.labels)
    vocabulary = load_skill_vocabulary(args.vocabulary) if args.vocabulary is not None else None
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            report = evaluate_labels(
                session,
                labels=labels,
                extraction_version=args.extraction_version,
                model=args.model,
                vocabulary=vocabulary,
            )
    finally:
        engine.dispose()
    if args.vocabulary is not None:
        report["vocabulary"] = args.vocabulary
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_evaluation_text(report))
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    fixture = load_replay_fixture(args.fixture)
    report = build_replay_report(fixture, vocabulary_path=args.vocabulary)
    if args.split_by != "company":
        report["evaluation_split"] = split_replay_fixture(
            fixture, group_by=args.split_by
        )
    if args.blind_output:
        report["blind_review_packet"] = write_blind_review_packet(
            fixture, report, args.blind_output
        )
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_replay_text(report))
        if args.blind_output:
            print(
                f"Blind review packet written to {args.blind_output} "
                "(no model predictions)."
            )
    return 0


def _run_qualification_extract(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        options = {
            "model": args.model,
            "extraction_version": args.extraction_version,
            "limit": args.limit,
            "include_inactive": args.include_inactive,
            "retry_failed": args.retry_failed,
        }
        if args.dry_run:
            summary = extract_pending_qualifications(
                session_factory, dry_run=True, **options
            )
        else:
            plan = extract_pending_qualifications(
                session_factory, dry_run=True, **options
            )
            if plan.descriptions_requested == 0:
                summary = replace(plan, dry_run=False)
            else:
                with QualificationDeepSeekClient(model=args.model) as extractor:
                    summary = extract_pending_qualifications(
                        session_factory, extractor=extractor, **options
                    )
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    else:
        print(
            f"Qualification extraction (version {summary.extraction_version}, "
            f"model {summary.model})"
        )
        print(
            f"  Postings: {summary.postings_considered}; descriptions: "
            f"{summary.descriptions_considered}; cached: "
            f"{summary.already_cached}; pending: {summary.descriptions_pending}; "
            f"requested: {summary.descriptions_requested}"
        )
        print(
            f"  Extracted: {summary.extracted}; abstained: {summary.abstained}; "
            f"failed: {summary.failed}; claims: {summary.claims_stored}; "
            f"latency: {summary.latency_ms_total} ms; tokens: "
            f"{summary.total_tokens}"
        )
        if summary.dry_run:
            print("  Dry run: no DeepSeek requests were made.")
            if summary.pending_hashes:
                print(
                    "  Pending hashes: " + ", ".join(summary.pending_hashes[:50])
                )
        if summary.errors:
            for error in summary.errors:
                print(f"  ! {error}")
    if summary.failed == 0:
        return 0
    return 2 if summary.extracted > 0 else 1


def _run_demo_seed(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        result = seed_demo_data(session_factory, model=args.model)
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        snapshot = result["snapshot"]
        print("Seeded public-safe Skill Lab demo data.")
        print(f"  Provenance: {result['provenance']}")
        print(
            f"  Run #{result['run_id']} ({result['collection_status']}): "
            f"{result['postings_seeded']} synthetic postings; "
            f"{result['baseline_extractions']} baseline extractions"
        )
        print(
            f"  Snapshot #{snapshot['snapshot_id']}: {snapshot['state']} "
            f"(members {snapshot['members_total']}, scorable "
            f"{snapshot['scorable_by_cohort']})"
        )
        print("  Open /compare and /replay after starting `techstack serve`.")
    return 0


def _run_label_worksheet(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            summary = write_label_worksheet(
                session,
                args.output,
                limit=args.limit,
                seed=args.seed,
                location=args.location,
                role_title_regex=args.role_regex,
                companies=tuple(args.company or ()),
                include_inactive=args.include_inactive,
                extraction_version=args.extraction_version,
                model=args.model,
            )
    finally:
        engine.dispose()
    print(f"Label worksheet written to {summary.output_path}")
    print(
        f"  Selected postings: {summary.selected_postings} "
        f"(eligible: {summary.candidates_considered}; "
        f"limit: {summary.limit}; seed: {summary.seed})"
    )
    print(
        f"  Cached extractions included: {summary.cached_extractions} "
        f"(version {summary.extraction_version}, model {summary.model})"
    )
    return 0


def _run_snapshot_inventory(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            inventory = build_scope_inventory(
                session,
                scope_id=args.scope,
                extraction_version=args.extraction_version,
                model=args.model,
            )
    finally:
        engine.dispose()
    if args.format == "json":
        print(json.dumps(inventory, indent=2, ensure_ascii=False))
        return 0
    print(
        f"Snapshot inventory: {inventory['scope_label']} "
        f"({inventory['scope_id']}, {inventory['scope_version']})"
    )
    print(
        "  Boards: "
        + (", ".join(f"{k} {v}" for k, v in inventory["boards"].items()) or "none")
    )
    print(
        f"  Postings in scope: {inventory['postings_in_scope']}; "
        f"cohorts: "
        + ", ".join(
            f"{name} {count}" for name, count in inventory["cohort_counts"].items()
        )
        + f"; overlap: {inventory['overlap_postings']}"
    )
    coverage = inventory["extraction_coverage"]
    print(
        f"  Extraction coverage: {coverage['extracted']} extracted / "
        f"{coverage['in_scope_postings']} in-scope postings; "
        f"{coverage['missing']} missing"
    )
    print(
        "  Resolved countries: "
        + (
            ", ".join(
                f"{k} {v}" for k, v in inventory["resolved_countries"].items()
            )
            or "none"
        )
    )
    unresolved = inventory["unresolved_locations"]
    print(
        "  Unresolved locations: "
        + (
            ", ".join(f"{k!r} ({v})" for k, v in unresolved.items())
            or "none"
        )
    )
    print("  " + inventory["separate_markets_note"])
    return 0


def _run_snapshot_build(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        summary = build_snapshot(
            session_factory,
            scope_id=args.scope,
            run_id=args.run_id,
            extractor_version=args.extraction_version,
            model=args.model,
            vocabulary_path=args.vocabulary,
            publish=not args.no_publish,
        )
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(
        f"Snapshot #{summary.snapshot_id} ({summary.state}; "
        f"{'published' if summary.published else 'not published'}) "
        f"scope {summary.scope_id} / run {summary.run_id}"
    )
    print(
        f"  Observed: {summary.observed_at_utc}; extractor "
        f"{summary.extractor_version} / {summary.model}; vocab "
        f"{summary.vocabulary_hash}"
    )
    print(
        f"  Members: {summary.members_total} of "
        f"{summary.posted_observed} observed postings; "
        f"missing extractions: {summary.missing_extractions}; "
        f"scorable: "
        + ", ".join(
            f"{name} {count}"
            for name, count in summary.scorable_by_cohort.items()
        )
        + f"; combined {summary.combined_scorable}"
    )
    if summary.failed_boards:
        print("  Failed boards: " + ", ".join(summary.failed_boards))
    if summary.error_summary:
        print("  Incomplete: " + summary.error_summary)
    return 0


def _format_snapshot_show(doc: dict[str, Any]) -> str:
    lines = [
        f"Snapshot #{doc['snapshot_id']} scope {doc['scope_id']} "
        f"({doc['scope_label']}) state={doc['state']} "
        f"published={doc['is_published']}",
        f"  Run: {doc['run_id']}; observed {doc['observed_at_utc']}; "
        f"extractor {doc['extractor_version']} / {doc['model']}; "
        f"vocab {doc['vocabulary_hash']}; dedup {doc['dedup_version']}",
        f"  Members: {doc['members_total']}; claims: {doc['claims_total']}",
    ]
    if doc.get("error_summary"):
        lines.append("  Incomplete: " + doc["error_summary"])
    for rollup in doc["rollups"][:20]:
        lines.append(
            f"  {rollup['cohort']} {rollup['skill_name']}: "
            f"required {rollup['required_n']}/{rollup['scorable_n']} "
            f"(preferred {rollup['preferred_n']}, alternative "
            f"{rollup['alternative_n']})"
        )
    if len(doc["rollups"]) > 20:
        lines.append(f"  ... and {len(doc['rollups']) - 20} more rollup rows")
    return "\n".join(lines)


def _run_snapshot_show(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            doc = show_snapshot(session, args.snapshot_id)
    finally:
        engine.dispose()
    if args.format == "json":
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(_format_snapshot_show(doc))
    return 0


def _run_snapshot_publish(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        doc = publish_snapshot(session_factory, args.snapshot_id)
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(
            f"Published snapshot #{doc['snapshot_id']} for scope "
            f"{doc['scope_id']} at {doc['published_at']}."
        )
    return 0


def _format_snapshot_changes(doc: dict[str, Any]) -> str:
    lines = [
        f"Snapshot changes for {doc['scope_label']} ({doc['scope_id']}): "
        f"{doc['status']}"
    ]
    if doc["insufficient_history"]:
        for note in doc["notes"]:
            lines.append("  " + note)
        return "\n".join(lines)
    older = doc["older_snapshot"]
    newer = doc["newer_snapshot"]
    lines.append(
        f"  Comparing snapshot #{older['snapshot_id']} "
        f"({older['observed_at_utc']}) → #{newer['snapshot_id']} "
        f"({newer['observed_at_utc']})"
    )
    if doc["methodology_changes"]:
        for change in doc["methodology_changes"]:
            lines.append(
                f"  Methodology change: {change['field']}: "
                f"{change['older']} → {change['newer']}"
            )
        for note in doc["notes"]:
            lines.append("  " + note)
        return "\n".join(lines)
    counts = doc.get("counts", {})
    lines.append(
        f"  New listings: {counts.get('new_listings', 0)}; "
        f"removals: {counts.get('removals', 0)}; "
        f"edited requirements: {counts.get('edited_requirements', 0)}"
    )
    for item in doc["new_listings"][:10]:
        lines.append(f"  + #{item['posting_id']} {item['company']} - {item['title']}")
    for item in doc["removals"][:10]:
        lines.append(f"  - #{item['posting_id']} {item['company']} - {item['title']}")
    for item in doc["edited_requirements"][:10]:
        lines.append(
            f"  ~ #{item['posting_id']} {item['company']} - {item['title']}"
        )
    return "\n".join(lines)


def _run_snapshot_changes(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            doc = compute_snapshot_changes(
                session,
                scope_id=args.scope,
                newer_snapshot_id=args.newer_snapshot_id,
            )
    finally:
        engine.dispose()
    if args.format == "json":
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(_format_snapshot_changes(doc))
    return 0


def _run_snapshot_review(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        event = record_review_event(
            session_factory,
            snapshot_id=args.snapshot_id,
            posting_id=args.posting_id,
            claim_id=args.claim_id,
            proposed_kind=args.proposed_kind,
            reason=args.reason,
        )
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(event, indent=2, ensure_ascii=False))
    else:
        print(
            f"Recorded private review event #{event['event_id']}: claim "
            f"#{event['claim_id']} kept original kind {event['prior_kind']} "
            f"(proposed {event['proposed_kind']}); state="
            f"{event['review_state']}."
        )
    return 0


def _format_renormalize_summary(summary: SkillRenormalizationSummary) -> str:
    lines = [
        f"Skill re-normalization (version {summary.extraction_version}, "
        f"model {summary.model})",
        (
            f"  Scanned: {summary.scanned}; updated: {summary.updated}; "
            f"duplicate rows deleted: {summary.duplicate_rows_deleted}; "
            "preferred rows deleted by required-wins: "
            f"{summary.preferred_rows_deleted}; unchanged: {summary.unchanged}"
        ),
    ]
    if summary.dry_run:
        lines.append("  Dry run: no changes were written.")
    return "\n".join(lines)


def _format_extract_summary(summary: ExtractionRunSummary) -> str:
    lines = [
        f"Extraction (version {summary.extraction_version}, model {summary.model})",
    ]
    scope_parts: list[str] = []
    if summary.location:
        scope_parts.append(f"location contains {summary.location!r}")
    if summary.role_title_regex:
        scope_parts.append(f"title matches {summary.role_title_regex!r}")
    if summary.companies:
        scope_parts.append(f"companies: {', '.join(summary.companies)}")
    if scope_parts:
        lines.append("  Selection: " + "; ".join(scope_parts))
    lines.extend(
        [
            f"  Postings in scope: {summary.postings_considered}; "
            f"distinct descriptions: {summary.descriptions_considered}",
            f"  Already extracted: {summary.already_cached}; "
            f"pending: {summary.descriptions_pending}; "
            f"requested this run: {summary.descriptions_requested}",
            f"  Extracted: {summary.extracted}; failed: {summary.failed}; "
            f"skills stored: {summary.skills_stored}",
        ]
    )
    if summary.skills_rejected:
        lines.append(
            "  Skill names filtered out as over-broad/non-skill: "
            f"{summary.skills_rejected}"
        )
        for example in summary.rejected_skill_examples[:10]:
            lines.append(f"    - {example}")
        if summary.skills_rejected > 10:
            lines.append(f"    ... and {summary.skills_rejected - 10} more")
    if summary.dry_run:
        coverage = (
            summary.already_cached / summary.descriptions_considered * 100
            if summary.descriptions_considered
            else 0.0
        )
        lines.append(
            "  Dry-run coverage: "
            f"{summary.already_cached}/{summary.descriptions_considered} distinct "
            f"descriptions cached ({coverage:.1f}%); missing descriptions: "
            f"{summary.postings_without_descriptions} posting(s) without text"
        )
        lines.append("  Dry run: no DeepSeek requests were made.")
        if summary.pending_hashes:
            preview = list(summary.pending_hashes[:50])
            lines.append(
                "  New description hashes pending ("
                f"{len(summary.pending_hashes)}): " + ", ".join(preview)
            )
            if len(summary.pending_hashes) > len(preview):
                lines.append(
                    f"    ... and {len(summary.pending_hashes) - len(preview)} more"
                )
    if summary.previously_failed or summary.retry_failed:
        action = (
            "included for retry"
            if summary.retry_failed
            else "skipped; use --retry-failed to retry"
        )
        lines.append(
            f"  Previously failed descriptions in scope: "
            f"{summary.previously_failed} ({action})"
        )
    for error in summary.errors:
        lines.append(f"  ! {error}")
    for failure in summary.recorded_failures[:10]:
        lines.append(
            f"  ! recorded failure {failure.description_hash[:12]} "
            f"(attempts {failure.attempts}, last {failure.last_failed_at}): "
            f"{failure.last_error[:160]}"
        )
    if len(summary.recorded_failures) > 10:
        lines.append(
            f"  ... and {len(summary.recorded_failures) - 10} more recorded failures"
        )
    return "\n".join(lines)


def _run_embed(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        summary = embed_pending_descriptions(
            session_factory,
            backend=args.backend,
            model=args.model,
            limit=args.limit,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
        )
    finally:
        engine.dispose()

    if args.json:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    else:
        lines = [
            f"Passage embeddings (model {summary.model}, dim {summary.dim or 'unknown'})",
            f"  Descriptions considered: {summary.descriptions_considered}; "
            f"already indexed: {summary.already_indexed}; "
            f"pending: {summary.descriptions_pending}; "
            f"requested this run: {summary.descriptions_requested}",
            f"  Embedded: {summary.descriptions_embedded} descriptions, "
            f"{summary.passages_stored} passages stored",
        ]
        if summary.skipped_empty:
            lines.append(f"  Skipped empty descriptions: {summary.skipped_empty}")
        if summary.dry_run:
            lines.append("  Dry run: no embeddings were computed or stored.")
        print("\n".join(lines))
    return 0


def _run_search(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex
    options = SearchOptions(
        filters=ReportFilters(
            location=location,
            role_title_regex=role_title_regex,
            include_inactive=args.include_inactive,
            companies=tuple(args.company or ()),
        ),
        embedding_model=args.embedding_model,
        extraction_version=args.extraction_version,
        model=args.model,
        mode=args.mode,
        limit=args.limit,
    )
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            result = search_postings(session, args.query, options=options)
    finally:
        engine.dispose()

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render_search_text(result))
    return 0


def _run_ask(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex
    options = QuestionOptions(
        filters=ReportFilters(
            location=location,
            role_title_regex=role_title_regex,
            include_inactive=args.include_inactive,
            companies=tuple(args.company or ()),
        ),
        extraction_version=args.extraction_version,
        model=args.model,
        embedding_model=args.embedding_model,
        search_limit=args.limit,
        top_n=args.top,
    )
    synthesizer = DeepSeekAnswerClient(model=args.model) if args.llm else None
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            result = answer_question(
                session,
                args.question,
                configured_boards=config.boards,
                options=options,
                synthesizer=synthesizer,
            )
    finally:
        if synthesizer is not None:
            synthesizer.close()
        engine.dispose()

    if args.format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(render_answer_text(result))
    return 0


def _run_refresh(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    boards = list(config.boards)
    if args.boards:
        wanted = list(dict.fromkeys(args.boards))
        known = [board.token for board in boards]
        unknown = [token for token in wanted if token not in known]
        if unknown:
            raise ConfigError(
                f"unknown board token(s): {', '.join(unknown)}; "
                f"configured: {', '.join(known)}"
            )
        boards = [board for board in boards if board.token in wanted]

    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with GreenhouseClient() as fetcher:
            collection = collect(
                source=config.source,
                boards=boards,
                session_factory=session_factory,
                fetcher=fetcher,
            )
        duplicates = detect_duplicates(session_factory)
        embeddings = None
        if not args.no_embed:
            embeddings = embed_pending_descriptions(
                session_factory,
                backend=args.embedding_backend,
                model=args.embedding_model,
                limit=args.embed_limit,
            )
    finally:
        engine.dispose()

    if args.json:
        print(
            json.dumps(
                {
                    "collection": asdict(collection),
                    "duplicates": asdict(duplicates),
                    "embeddings": asdict(embeddings) if embeddings else None,
                },
                indent=2,
                default=_json_default,
                ensure_ascii=False,
            )
        )
    else:
        print(_format_collect_summary(collection))
        print(
            f"Duplicate detection: {duplicates.matches_found} candidate pair(s); "
            f"{duplicates.pending_total} pending review; "
            f"{duplicates.needs_review_total} need re-review."
        )
        if embeddings is None:
            print("Embeddings: skipped (--no-embed).")
        else:
            print(
                f"Embeddings ({embeddings.model}): "
                f"{embeddings.descriptions_embedded} descriptions embedded this run, "
                f"{embeddings.passages_stored} passages stored; "
                f"{embeddings.descriptions_pending} pending before the run."
            )
    return EXIT_CODES.get(collection.status, 1)


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .web import create_app

    application = create_app(
        database_url=args.database_url,
        config_path=args.config,
        public_demo=getattr(args, "public_demo", None),
    )
    uvicorn.run(application, host=args.host, port=args.port)
    return 0


def _run_evaluate_search(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    questions = load_search_questions(args.questions)
    if args.all_locations:
        location = None
    elif args.location is not None:
        location = args.location
    else:
        location = config.report_defaults.location
    if args.all_roles:
        role_title_regex = None
    elif args.role_regex is not None:
        role_title_regex = args.role_regex
    else:
        role_title_regex = config.report_defaults.role_title_regex
    filters = ReportFilters(
        location=location,
        role_title_regex=role_title_regex,
        include_inactive=args.include_inactive,
        companies=tuple(args.company or ()),
    )
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            report = evaluate_search(
                session,
                questions=questions,
                filters=filters,
                k=args.k,
                mode=args.mode,
                extraction_version=args.extraction_version,
                model=args.model,
                embedding_model=args.embedding_model,
                check_answers=args.check_answers,
                configured_boards=config.boards,
            )
    finally:
        engine.dispose()
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_search_eval_text(report))
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        options = {
            "model": args.model,
            "extraction_version": args.extraction_version,
            "limit": args.limit,
            "location": args.location,
            "role_title_regex": args.role_regex,
            "companies": tuple(args.company or ()),
            "include_inactive": args.include_inactive,
            "retry_failed": args.retry_failed,
        }
        if args.dry_run:
            summary = extract_pending_descriptions(
                session_factory, dry_run=True, **options
            )
        else:
            plan = extract_pending_descriptions(
                session_factory, dry_run=True, **options
            )
            if plan.descriptions_requested == 0:
                summary = replace(plan, dry_run=False)
            else:
                with DeepSeekClient(model=args.model) as extractor:
                    summary = extract_pending_descriptions(
                        session_factory, extractor=extractor, **options
                    )
    finally:
        engine.dispose()

    if args.json:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    else:
        print(_format_extract_summary(summary))
    if summary.failed == 0:
        return 0
    return 2 if summary.extracted > 0 else 1


def _run_renormalize_skills(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        summary = renormalize_cached_skills(
            session_factory,
            extraction_version=args.extraction_version,
            model=args.model,
            dry_run=args.dry_run,
        )
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    else:
        print(_format_renormalize_summary(summary))
    return 0


def _candidate_to_dict(candidate: DuplicateCandidate) -> dict[str, Any]:
    def posting_dict(posting: JobPosting) -> dict[str, Any]:
        return {
            "id": posting.id,
            "source": posting.source,
            "source_posting_id": posting.source_posting_id,
            "board_token": posting.board_token,
            "company": posting.company,
            "title": posting.title,
            "location": posting.location,
            "url": posting.url,
            "is_active": posting.is_active,
        }

    status = effective_status(candidate)
    return {
        "id": candidate.id,
        "status": candidate.status,
        "effective_status": status,
        "needs_re_review": status == "needs_review",
        "score": candidate.score,
        "title_similarity": candidate.title_similarity,
        "location_similarity": candidate.location_similarity,
        "description_similarity": candidate.description_similarity,
        "first_flagged_at": iso_utc(candidate.first_flagged_at),
        "last_detected_at": iso_utc(candidate.last_detected_at),
        "reviewed_at": iso_utc(candidate.reviewed_at),
        "review_note": candidate.review_note,
        "reviewed_snapshot_a": candidate.reviewed_snapshot_a,
        "reviewed_snapshot_b": candidate.reviewed_snapshot_b,
        "posting_a": posting_dict(candidate.posting_a),
        "posting_b": posting_dict(candidate.posting_b),
    }


def _format_candidate(candidate: DuplicateCandidate) -> str:
    a = candidate.posting_a
    b = candidate.posting_b
    status = effective_status(candidate)
    if status == "needs_review":
        status_text = (
            f"needs_review (recorded status: {candidate.status}; "
            "a posting changed since review)"
        )
    else:
        status_text = status
    lines = [
        f"[{candidate.id}] {status_text}  score {candidate.score:.2f}  "
        f"(title {candidate.title_similarity:.2f}, location "
        f"{candidate.location_similarity:.2f}, description "
        f"{candidate.description_similarity:.2f})  company {a.company}",
        f"    A: #{a.id} {a.source}:{a.source_posting_id} | {a.title} | {a.location or '-'}",
        f"       {a.url}",
        f"    B: #{b.id} {b.source}:{b.source_posting_id} | {b.title} | {b.location or '-'}",
        f"       {b.url}",
    ]
    if candidate.review_note:
        lines.append(f"    note: {candidate.review_note}")
    if candidate.reviewed_at:
        lines.append(f"    reviewed {iso_utc(candidate.reviewed_at)}")
    return "\n".join(lines)


def _run_duplicates_detect(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        summary = detect_duplicates(
            session_factory, include_inactive=args.include_inactive
        )
    finally:
        engine.dispose()

    if args.json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        print(
            f"Duplicate detection - {summary.postings_compared} postings compared "
            f"(same company, title >= {summary.title_threshold:.2f}, "
            f"location >= {summary.location_threshold:.2f}, "
            f"description >= {summary.description_threshold:.2f})"
        )
        print(f"  Candidate pairs found: {summary.matches_found}")
        print(
            f"  New candidates: {summary.new_candidates}; "
            f"rescored existing: {summary.rescored_candidates}"
        )
        print(
            f"  Pending review: {summary.pending_total}; "
            f"needs re-review after posting changes: {summary.needs_review_total}"
        )
        print(
            "  Run `techstack duplicates list` or "
            "`techstack duplicates review` to review open candidates"
        )
    return 0


def _run_duplicates_list(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            candidates = list_candidates(
                session, status=args.status, limit=args.limit
            )
            docs = [_candidate_to_dict(candidate) for candidate in candidates]
            blocks = [_format_candidate(candidate) for candidate in candidates]
    finally:
        engine.dispose()

    if args.format == "json":
        print(json.dumps(docs, indent=2, ensure_ascii=False))
    else:
        if args.status == "open":
            label = "open: pending or needs re-review"
        elif args.status == "all":
            label = "all statuses"
        else:
            label = f"status {args.status}"
        if not docs:
            print(f"No duplicate candidates ({label}).")
        else:
            print(f"Duplicate candidates ({label}): {len(docs)}")
            for block in blocks:
                print()
                print(block)
    return 0


def _run_duplicates_decision(args: argparse.Namespace) -> int:
    status = "confirmed" if args.duplicates_command == "confirm" else "rejected"
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory.begin() as session:
            candidate = set_candidate_status(
                session, args.id, status, note=args.note
            )
            block = _format_candidate(candidate)
        print(
            f"Candidate {candidate.id} marked {candidate.status}. "
            "Both postings remain stored; original postings and source links are preserved."
        )
        print(block)
    finally:
        engine.dispose()
    return 0


def _run_duplicates_review(args: argparse.Namespace) -> int:
    engine = create_db_engine(get_database_url(args.database_url))
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as session:
            pending_ids = [
                candidate.id
                for candidate in list_candidates(
                    session, status="open", limit=args.limit
                )
            ]
        if not pending_ids:
            print("No open duplicate candidates to review.")
            return 0

        print(f"Reviewing {len(pending_ids)} open duplicate candidate(s).")
        counts = {"confirmed": 0, "rejected": 0, "skipped": 0}
        try:
            for candidate_id in pending_ids:
                with session_factory() as session:
                    candidate = session.get(DuplicateCandidate, candidate_id)
                    if candidate is None or effective_status(candidate) not in (
                        "pending",
                        "needs_review",
                    ):
                        continue
                    block = _format_candidate(candidate)
                print()
                print(block)
                try:
                    answer = input(
                        "Decision [c]onfirm / [r]eject / [s]kip / [q]uit: "
                    ).strip().lower()
                except EOFError:
                    answer = "q"
                if answer in ("q", "quit"):
                    break
                if answer in ("c", "confirm"):
                    with session_factory.begin() as session:
                        set_candidate_status(session, candidate_id, "confirmed")
                    counts["confirmed"] += 1
                    print("  -> confirmed (both postings and source links kept)")
                elif answer in ("r", "reject"):
                    with session_factory.begin() as session:
                        set_candidate_status(session, candidate_id, "rejected")
                    counts["rejected"] += 1
                    print("  -> rejected")
                else:
                    counts["skipped"] += 1
                    print("  -> skipped")
        except KeyboardInterrupt:
            print("\nReview interrupted.")

        with session_factory() as session:
            remaining = len(list_candidates(session, status="open"))
        print(
            f"Review finished: {counts['confirmed']} confirmed, "
            f"{counts['rejected']} rejected, {counts['skipped']} skipped; "
            f"{remaining} open candidate(s) remain."
        )
        return 0
    finally:
        engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "collect":
            return _run_collect(args)
        if args.command == "report":
            return _run_report(args)
        if args.command == "skills":
            return _run_skills(args)
        if args.command == "learning":
            return _run_learning(args)
        if args.command == "profile":
            return _run_profile(args)
        if args.command == "embed":
            return _run_embed(args)
        if args.command == "search":
            return _run_search(args)
        if args.command == "ask":
            return _run_ask(args)
        if args.command == "serve":
            return _run_serve(args)
        if args.command == "refresh":
            return _run_refresh(args)
        if args.command == "evaluate-search":
            return _run_evaluate_search(args)
        if args.command == "evaluate":
            return _run_evaluate(args)
        if args.command == "replay":
            return _run_replay(args)
        if args.command == "qualification":
            if args.qualification_command == "extract":
                return _run_qualification_extract(args)
        if args.command == "demo-seed":
            return _run_demo_seed(args)
        if args.command == "label-worksheet":
            return _run_label_worksheet(args)
        if args.command == "extract":
            return _run_extract(args)
        if args.command == "renormalize-skills":
            return _run_renormalize_skills(args)
        if args.command == "snapshot":
            if args.snapshot_command == "inventory":
                return _run_snapshot_inventory(args)
            if args.snapshot_command == "build":
                return _run_snapshot_build(args)
            if args.snapshot_command == "show":
                return _run_snapshot_show(args)
            if args.snapshot_command == "publish":
                return _run_snapshot_publish(args)
            if args.snapshot_command == "changes":
                return _run_snapshot_changes(args)
            if args.snapshot_command == "review":
                return _run_snapshot_review(args)
        if args.command == "duplicates":
            if args.duplicates_command == "detect":
                return _run_duplicates_detect(args)
            if args.duplicates_command == "list":
                return _run_duplicates_list(args)
            if args.duplicates_command in ("confirm", "reject"):
                return _run_duplicates_decision(args)
            if args.duplicates_command == "review":
                return _run_duplicates_review(args)
    except (
        ConfigError,
        ValueError,
        ExtractionError,
        QuestionError,
        EmbeddingError,
        SearchEvalError,
        SQLAlchemyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2

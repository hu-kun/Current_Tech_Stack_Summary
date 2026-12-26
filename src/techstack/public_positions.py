"""Build one isolated release from source-linked facts. Never read a pilot database."""
from __future__ import annotations

from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import select, text
from sqlalchemy.engine import make_url

from .collector import apply_board_fetch
from .config import load_config
from .db import create_db_engine, create_session_factory
from .embeddings import embed_pending_descriptions
from .extraction import normalize_skill
from .greenhouse import normalize_job
from .models import (
    AnalysisSnapshot, BoardFetch, CollectionRun, ExtractionSkill, JobPosting,
    PostingExtraction, QualificationClaim, QualificationExtraction, ReviewEvent,
)
from .skill_vocabulary import load_skill_vocabulary
from .snapshots import build_snapshot_in_session

VERSION = "qualification-curated-v1"
MODEL = "assistant-curated"
REPORT_OPTIONS = dict(extraction_version=VERSION, model=MODEL)
FACTS = Path("config/us_positions.json")
CONFIG = "config/us_boards.yaml"


def check(condition):
    if not condition:
        raise ValueError("Public facts or database do not match the approved release")


def check_database_url(url):
    parsed = make_url(url)
    check(not parsed.host and parsed.database == "postgres"
          and str(parsed.query.get("host", "")).startswith("/tmp/skill-lab."))


def positions():
    rows = json.loads(FACTS.read_text())
    vocabulary = load_skill_vocabulary("evaluation/skill_vocabulary.yaml")
    check(len(rows) == len({r["id"] for r in rows}) == 16)
    check(len({(r["board"], r["internal_id"]) for r in rows}) == len(rows))
    check(len({r["source_hash"] for r in rows}) == len(rows))
    for r in rows:
        url = urlparse(r["url"])
        check(url.scheme == "https" and url.hostname in {
            "job-boards.greenhouse.io", "boards.greenhouse.io", "databricks.com",
            "www.brex.com", "www.coinbase.com", "sofi.com", "careers.withwaymo.com"
        } and r["id"].isdigit() and r["id"] in r["url"])
        check(set(r) == {"board", "id", "internal_id", "title", "location", "url",
                         "publication", "updated", "source_hash", "observed", "years",
                         "years_line", "groups"})
        seen = set()
        for group in r["groups"]:
            check(set(group) == {"line", "kind", "skills"} and group["skills"]
                  and group["line"] > 0 and group["kind"] in ("required", "preferred"))
            for name in group["skills"]:
                key = normalize_skill(name)[0]
                check(key in vocabulary and key not in seen)
                seen.add(key)
    return rows


def summary_lines(row):
    # Offsets in the DB refer to this summary. Original text stays offline.
    for group in row["groups"]:
        yield group["kind"].capitalize() + " · " + " or ".join(group["skills"])


def make_job(row, board):
    lines = [f'{board.company} · {row["title"]} · Greenhouse {row["id"]}']
    if row["years"] is not None:
        lines.append(f'{row["years"]}+ years')
    lines.extend(summary_lines(row))
    return normalize_job({
        "id": row["id"], "title": row["title"], "location": {"name": row["location"]},
        "absolute_url": row["url"], "first_published": row["publication"],
        "updated_at": row["updated"], "content": "".join(f"<p>{escape(s)}</p>" for s in lines)
    }, board_token=board.token, fallback_company=board.company)


def add_labels(session, row, job, stamp):
    raw = job.description_text
    attrs = dict(description_hash=job.description_hash, **REPORT_OPTIONS, extracted_at=stamp)
    flat = PostingExtraction(**attrs, role=job.title, min_years_experience=row["years"])
    grouped = QualificationExtraction(**attrs)
    for index, (g, line) in enumerate(zip(row["groups"], summary_lines(row)), start=1):
        start = raw.index(line)
        for name in g["skills"]:
            skill = dict(skill_key=normalize_skill(name)[0], skill_name=name, raw_skill=name,
                         evidence_text=line)
            flat.skills.append(ExtractionSkill(**skill, requirement=g["kind"]))
            grouped.claims.append(QualificationClaim(
                **skill, kind=g["kind"], group_id=f'{g["kind"]}:{index}',
                source_start=start, source_end=start+len(line)))
    session.add_all([flat, grouped])


def verify_public_database(session, rows):
    boards = {b.token: b for b in load_config(CONFIG).boards}
    expected = {r["id"]: make_job(r, boards[r["board"]]) for r in rows}
    stored = session.scalars(select(JobPosting)).all()
    check(len(stored) == len(expected))
    for p in stored:
        j = expected[p.source_posting_id]
        check(all(getattr(p, key) == getattr(j, key) for key in
                  ("board_token", "company", "title", "location", "url",
                   "description_hash", "description_text")))
    snapshot = session.scalars(select(AnalysisSnapshot)).one()
    check(snapshot.provenance == "collected" and snapshot.state == "published"
          and snapshot.model == MODEL and snapshot.extractor_version == VERSION
          and snapshot.fixture_id is None and snapshot.scope_id == "us_de_ai")
    check(session.scalar(select(ReviewEvent.id).limit(1)) is None)


def seed():
    url = os.environ["TECHSTACK_DATABASE_URL"]
    check_database_url(url)
    rows = positions()
    boards = load_config(CONFIG).boards
    check({r["board"] for r in rows} == {b.token for b in boards})
    times = [datetime.fromisoformat(r["observed"]) for r in rows]
    factory = create_session_factory(create_db_engine(url))
    with factory.begin() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(728193646)"))
        for table in (CollectionRun, JobPosting, AnalysisSnapshot, PostingExtraction,
                      QualificationExtraction, ReviewEvent):
            check(session.scalar(select(table.id).limit(1)) is None)
        run = CollectionRun(source="greenhouse", status="succeeded", started_at=min(times),
                            finished_at=max(times), boards_configured=len(boards),
                            boards_succeeded=len(boards), boards_failed=0,
                            postings_fetched=len(rows), postings_new=len(rows))
        session.add(run)
        session.flush()
        for board in boards:
            selected = [r for r in rows if r["board"] == board.token]
            observed = datetime.fromisoformat(selected[0]["observed"])
            jobs = [make_job(r, board) for r in selected]
            apply_board_fetch(session, run_id=run.id, source="greenhouse", board=board,
                              jobs=jobs, observed_at=observed)
            session.add(BoardFetch(run_id=run.id, board_token=board.token, company=board.company,
                                   status="succeeded", started_at=observed, observed_at=observed,
                                   finished_at=observed, http_status=200,
                                   postings_fetched=len(jobs), postings_new=len(jobs)))
            for row, job in zip(selected, jobs):
                add_labels(session, row, job, FACTS_REVIEWED)
        session.flush()
        result = build_snapshot_in_session(session, run_id=run.id, scope_id="us_de_ai",
                    extractor_version=VERSION, model=MODEL, provenance="collected", publish=True)
        check(result.published and result.combined_scorable == len(rows)
              and result.scorable_by_cohort == {"DE": 8, "AI": 8})
        verify_public_database(session, rows)
    embed_pending_descriptions(factory, backend="hashing")
    print("Published selected US postings", len(rows), result.scorable_by_cohort)


FACTS_REVIEWED = datetime.fromisoformat("2026-12-26T03:35:02+00:00")
if __name__ == "__main__":
    seed()

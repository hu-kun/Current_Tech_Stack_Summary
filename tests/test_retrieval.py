from __future__ import annotations

import json
import math
from datetime import datetime, timezone

from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.embeddings import (
    HashingEmbedder,
    cosine_similarity,
    embed_pending_descriptions,
    split_passages,
)
from techstack.extraction import EXTRACTION_VERSION
from techstack.models import (
    ExtractionSkill,
    JobPosting,
    PassageEmbedding,
    PostingExtraction,
)
from techstack.report import ReportFilters
from techstack.retrieval import (
    SearchOptions,
    expand_search_terms,
    search_postings,
)

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
DESCRIPTIONS = {
    20: "Build retrieval augmented generation pipelines with Python and vector databases.",
    21: "Deploy large language models with Kubernetes and Docker on cloud infrastructure.",
    22: "Analyze experiments with SQL and dashboards for growth teams.",
    23: "Build backend APIs with Python and PostgreSQL services.",
}


def _seed(session_factory):
    jobs = [
        make_job(posting_id=pid, title=title, location="Singapore", company="Alpha", content=f"<p>{text}</p>", url=f"https://example.test/jobs/{pid}")
        for pid, title, text in (
            (20, "AI Engineer", DESCRIPTIONS[20]),
            (21, "ML Engineer", DESCRIPTIONS[21]),
            (22, "Data Scientist", DESCRIPTIONS[22]),
            (23, "Backend Engineer", DESCRIPTIONS[23]),
        )
    ]
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", make_payload("alpha", jobs))
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )
    with session_factory.begin() as session:
        postings = {
            posting.source_posting_id: posting
            for posting in session.scalars(select(JobPosting)).all()
        }

        def store(posting, role, required):
            extraction = PostingExtraction(
                description_hash=posting.description_hash,
                extraction_version=EXTRACTION_VERSION,
                model="deepseek-flash",
                extracted_at=BASE_TIME,
                role=role,
            )
            extraction.skills = [
                ExtractionSkill(
                    skill_key=key,
                    skill_name=name,
                    raw_skill=name,
                    requirement="required",
                    evidence_text=posting.description_text[:25],
                )
                for key, name in required
            ]
            session.add(extraction)

        store(postings["20"], "AI Engineer", [("rag", "RAG"), ("python", "Python")])
        store(postings["21"], "ML Engineer", [("llm", "LLM"), ("kubernetes", "Kubernetes")])


def _ids(result):
    """Source posting IDs (from the seeded URLs) in result order."""
    return [int(row["url"].rsplit("/", 1)[-1]) for row in result["results"]]


def test_split_passages_handles_short_long_and_empty_text():
    assert split_passages("") == []
    assert split_passages("   \n ") == []
    assert split_passages("Build RAG systems with Python.") == [
        "Build RAG systems with Python."
    ]

    sentences = [f"Sentence number {i} explains requirement {i} in detail." for i in range(40)]
    passages = split_passages(" ".join(sentences), max_words=25, overlap_words=8)
    assert len(passages) > 1
    assert all(len(passage.split()) <= 25 for passage in passages)
    # Consecutive passages overlap so context is not lost at boundaries.
    first_words = set(passages[0].split())
    assert first_words & set(passages[1].split())

    long_unit = " ".join(f"word{i}" for i in range(60))
    windows = split_passages(long_unit, max_words=20, overlap_words=5)
    assert all(len(window.split()) <= 20 for window in windows)
    assert windows[-1].endswith("word59")


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder()
    vector = embedder.embed_text("Build RAG pipelines with Python")
    assert embedder.model_name == "local-hash-384-v1"
    assert len(vector) == 384
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)
    assert vector == embedder.embed_text("Build RAG pipelines with Python")

    related = "RAG pipelines built with Python and retrieval systems"
    unrelated = "Oversee payroll, office leases, and catering vendors"
    assert cosine_similarity(vector, embedder.embed_text(related)) > cosine_similarity(
        vector, embedder.embed_text(unrelated)
    )
    assert embedder.embed_text("") == [0.0] * 384


def test_embed_pending_descriptions_advances_and_skips_indexed(session_factory):
    _seed(session_factory)
    embedder = HashingEmbedder()

    dry = embed_pending_descriptions(session_factory, embedder=embedder, dry_run=True)
    assert dry.descriptions_considered == 4
    assert dry.descriptions_pending == 4
    assert dry.descriptions_requested == 4
    assert dry.passages_stored == 0

    first = embed_pending_descriptions(session_factory, embedder=embedder, limit=2, clock=lambda: BASE_TIME)
    assert first.descriptions_embedded == 2
    assert first.passages_stored >= 2
    assert first.dim == 384

    second = embed_pending_descriptions(session_factory, embedder=embedder, clock=lambda: BASE_TIME)
    assert second.already_indexed == 2
    assert second.descriptions_pending == 2
    assert second.descriptions_embedded == 2

    third = embed_pending_descriptions(session_factory, embedder=embedder)
    assert third.already_indexed == 4
    assert third.descriptions_pending == 0
    assert third.descriptions_embedded == 0

    with session_factory() as session:
        rows = session.scalars(select(PassageEmbedding)).all()
        assert len(rows) == first.passages_stored + second.passages_stored
        assert all(row.embedding_model == "local-hash-384-v1" for row in rows)
        assert all(row.dim == 384 and len(row.embedding) == 384 for row in rows)
        assert all(row.embedded_at == BASE_TIME for row in rows)


def test_search_uses_keyword_before_embeddings_are_indexed(session_factory):
    _seed(session_factory)
    filters = ReportFilters(location="Singapore", role_title_regex="(?i)(ai|ml)")

    # "RAG" expands to "retrieval augmented generation" in the description.
    assert "retrieval augmented generation" in expand_search_terms("RAG pipelines")
    with session_factory() as session:
        rag = search_postings(
            session,
            "RAG",
            options=SearchOptions(filters=filters, mode="keyword"),
        )
    assert rag["modes_used"] == ["keyword"]
    assert _ids(rag)[0] == 20
    top = rag["results"][0]
    assert top["url"] == "https://example.test/jobs/20"
    assert top["keyword_score"] is not None
    assert top["semantic_score"] is None
    assert {"skill_name": "RAG", "requirement": "required"} in top["matched_skills"]
    assert rag["coverage"]["embedded_descriptions_in_scope"] == 0
    assert rag["semantic"]["available"] is False

    with session_factory() as session:
        kubernetes = search_postings(
            session,
            "deploy containers",
            options=SearchOptions(filters=filters, mode="keyword"),
        )
    assert _ids(kubernetes)[0] == 21
    assert kubernetes["results"][0]["matched_skills"] == []  # query did not name the skill

    with session_factory() as session:
        no_hits = search_postings(
            session,
            "zebra gardening",
            options=SearchOptions(filters=filters, mode="keyword"),
        )
    assert no_hits["results"] == []

    # Role/location filters apply to search as well: posting 23 is excluded.
    with session_factory() as session:
        python = search_postings(
            session,
            "Python",
            options=SearchOptions(
                filters=ReportFilters(location="Singapore", role_title_regex="engineer|scientist"),
                mode="keyword",
            ),
        )
    assert set(_ids(python)) == {20, 23}
    with session_factory() as session:
        python_ai = search_postings(
            session,
            "Python",
            options=SearchOptions(filters=filters, mode="keyword"),
        )
    assert _ids(python_ai) == [20]


def test_semantic_and_hybrid_search_after_indexing(session_factory):
    _seed(session_factory)
    filters = ReportFilters(location="Singapore", role_title_regex="(?i)(ai|ml)")
    embedder = HashingEmbedder()

    with session_factory() as session:
        before = search_postings(
            session,
            "retrieval pipelines",
            options=SearchOptions(filters=filters, mode="semantic"),
        )
    assert before["results"] == []
    assert before["semantic"]["available"] is False
    assert any("techstack embed" in note for note in before["notes"])

    embed_pending_descriptions(session_factory, embedder=embedder, clock=lambda: BASE_TIME)

    with session_factory() as session:
        semantic = search_postings(
            session,
            "retrieval pipelines with vector databases",
            options=SearchOptions(filters=filters, mode="semantic"),
            embedder=embedder,
        )
    assert semantic["semantic"]["available"] is True
    # Embedded/test PostgreSQL may or may not ship pgvector; either path is valid.
    if semantic["semantic"]["pgvector"]:
        assert semantic["semantic"]["computed_with"] == "pgvector"
    else:
        assert semantic["semantic"]["computed_with"] == "python"
    assert semantic["coverage"]["embedded_descriptions_in_scope"] == 2
    assert _ids(semantic)[0] == 20
    top = semantic["results"][0]
    assert top["semantic_score"] is not None and top["semantic_score"] > 0
    assert top["keyword_score"] is None
    assert top["matched_passage"]["text"].startswith("Build retrieval augmented generation")

    with session_factory() as session:
        hybrid = search_postings(
            session,
            "RAG retrieval pipelines",
            options=SearchOptions(filters=filters, mode="hybrid"),
            embedder=embedder,
        )
    assert _ids(hybrid)[0] == 20
    hybrid_top = hybrid["results"][0]
    assert hybrid_top["keyword_score"] is not None
    assert hybrid_top["semantic_score"] is not None
    assert hybrid_top["match_types"] == ["keyword", "semantic"]

    with session_factory() as session:
        keyword_only = search_postings(
            session,
            "RAG",
            options=SearchOptions(filters=filters, mode="keyword"),
        )
    assert keyword_only["coverage"]["embedded_descriptions_in_scope"] == 2


def test_cli_embed_and_search(session_factory, database_url, tmp_path, capsys):
    _seed(session_factory)
    config_path = tmp_path / "boards.yaml"
    config_path.write_text("boards:\n  - token: alpha\n    company: Alpha\n", encoding="utf-8")

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "embed", "--dry-run", "--json",
        ]
    )
    assert exit_code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["descriptions_pending"] == 4
    assert plan["dry_run"] is True

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "embed", "--json",
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["descriptions_embedded"] == 4
    assert summary["passages_stored"] >= 4

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "search", "RAG retrieval pipelines",
            "--all-locations",
            "--all-roles",
            "--format", "json",
        ]
    )
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["results"][0]["url"].endswith("/20")
    assert result["results"][0]["matched_passage"] is not None

    exit_code = main(
        [
            "--config", str(config_path),
            "--database-url", database_url,
            "search", "RAG",
            "--all-locations",
            "--all-roles",
            "--mode", "keyword",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Search: 'RAG'" in output
    assert "https://example.test/jobs/20" in output

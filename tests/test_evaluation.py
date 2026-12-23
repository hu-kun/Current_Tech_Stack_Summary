from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
import yaml
from conftest import FakeClock, FakeFetcher, make_job, make_payload
from sqlalchemy import select

from techstack.cli import main
from techstack.collector import collect
from techstack.config import BoardConfig
from techstack.evaluation import (
    LabelError,
    evaluate_labels,
    load_labels,
    render_evaluation_text,
)
from techstack.extraction import EXTRACTION_VERSION, DEFAULT_MODEL
from techstack.models import ExtractionSkill, JobPosting, PostingExtraction

BOARD = BoardConfig(token="alpha", company="Alpha")
BASE_TIME = datetime(2026, 12, 23, 5, 0, 0, tzinfo=timezone.utc)
DESC_1 = "<p>Build retrieval augmented generation pipelines with Python and Docker.</p>"
DESC_2 = "<p>Another role description that has not been extracted yet.</p>"


def _seed(session_factory):
    payload = make_payload(
        "alpha",
        [
            make_job(posting_id=1, title="AI Engineer", location="Singapore", company="Alpha", content=DESC_1, url="https://example.test/jobs/1"),
            make_job(posting_id=2, title="AI Engineer", location="Singapore", company="Alpha", content=DESC_2, url="https://example.test/jobs/2"),
        ],
    )
    fetcher = FakeFetcher()
    fetcher.set_payload("alpha", payload)
    collect(
        source="greenhouse",
        boards=[BOARD],
        session_factory=session_factory,
        fetcher=fetcher,
        clock=FakeClock(BASE_TIME),
    )
    with session_factory.begin() as session:
        posting = session.scalars(
            select(JobPosting).where(JobPosting.source_posting_id == "1")
        ).one()
        extraction = PostingExtraction(
            description_hash=posting.description_hash,
            extraction_version=EXTRACTION_VERSION,
            model=DEFAULT_MODEL,
            extracted_at=BASE_TIME,
            role="AI Engineer",
        )
        extraction.skills = [
            ExtractionSkill(skill_key="python", skill_name="Python", raw_skill="Python", requirement="required", evidence_text="Python"),
            ExtractionSkill(skill_key="rag", skill_name="RAG", raw_skill="RAG", requirement="required", evidence_text="retrieval augmented generation"),
            ExtractionSkill(skill_key="docker", skill_name="Docker", raw_skill="Docker", requirement="preferred", evidence_text="Docker"),
            ExtractionSkill(skill_key="kafka", skill_name="Kafka", raw_skill="Kafka", requirement="required", evidence_text="Kafka"),
        ]
        session.add(extraction)


def test_load_labels_validation(tmp_path):
    with pytest.raises(LabelError, match="cannot read"):
        load_labels(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("not: labels\n", encoding="utf-8")
    with pytest.raises(LabelError, match="labels"):
        load_labels(bad)
    bad.write_text(
        yaml.safe_dump({"labels": [{"source": "greenhouse", "source_posting_id": "1", "required_skills": "Python"}]}),
        encoding="utf-8",
    )
    with pytest.raises(LabelError, match="required_skills"):
        load_labels(bad)
    good = tmp_path / "good.yaml"
    good.write_text(
        yaml.safe_dump({"labels": [{"source": "greenhouse", "source_posting_id": "1", "required_skills": [], "preferred_skills": []}]}),
        encoding="utf-8",
    )
    assert load_labels(good)[0]["source_posting_id"] == "1"


def test_evaluate_labels_metrics_and_errors(session_factory):
    _seed(session_factory)
    labels = [
        {
            "source": "greenhouse",
            "source_posting_id": "1",
            "company": "Alpha",
            "required_skills": ["Python", "SQL"],
            "preferred_skills": ["Docker", "RAG"],
        },
        {
            "source": "greenhouse",
            "source_posting_id": "2",
            "required_skills": ["Python"],
            "preferred_skills": [],
        },
        {
            "source": "greenhouse",
            "source_posting_id": "999",
            "required_skills": ["Python"],
            "preferred_skills": [],
        },
    ]
    with session_factory() as session:
        report = evaluate_labels(session, labels=labels)
    metrics = report["metrics"]
    assert metrics["labeled_postings"] == 3
    assert metrics["evaluated_postings"] == 1
    assert metrics["missing_postings"] == ["999"]
    assert metrics["missing_extractions"] == ["2"]
    assert metrics["label_skill_total"] == 4
    assert metrics["model_skill_total"] == 4
    assert metrics["identification_precision"] == 0.75
    assert metrics["identification_recall"] == 0.75
    assert metrics["classification_accuracy"] == 0.6667
    assert metrics["strict_match_rate"] == 0.5
    assert metrics["missing_required"] == 1
    assert metrics["extra_required"] == 1
    assert metrics["misclassified"] == 1
    result = report["postings"][0]
    assert result["missing_required"] == ["sql"]
    assert result["extra_required"] == ["kafka"]
    assert result["misclassified"] == [
        {"skill_key": "rag", "label": "preferred", "extracted": "required"}
    ]
    assert result["missing_preferred"] == []
    text = render_evaluation_text(report)
    assert "Hand-label evaluation" in text
    assert "Identification precision: 75.0%" in text
    assert "missing required: sql" in text


def test_cli_evaluate_and_bundled_labels(session_factory, database_url, tmp_path, capsys):
    _seed(session_factory)
    labels_path = tmp_path / "labels.yaml"
    labels_path.write_text(
        yaml.safe_dump(
            {
                "labels": [
                    {
                        "source": "greenhouse",
                        "source_posting_id": "1",
                        "required_skills": ["Python", "RAG"],
                        "preferred_skills": ["Docker"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    exit_code = main(
        [
            "--database-url",
            database_url,
            "evaluate",
            "--labels",
            str(labels_path),
            "--format",
            "json",
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["identification_precision"] == 0.75
    assert report["metrics"]["missing_extractions"] == []

    exit_code = main(
        [
            "--database-url",
            database_url,
            "evaluate",
            "--labels",
            str(labels_path),
        ]
    )
    assert exit_code == 0
    assert "Hand-label evaluation" in capsys.readouterr().out

    exit_code = main(
        [
            "--database-url",
            database_url,
            "evaluate",
            "--labels",
            str(tmp_path / "missing.yaml"),
        ]
    )
    assert exit_code == 1
    assert "cannot read labels" in capsys.readouterr().err

    bundled = load_labels("evaluation/hand_labels.yaml")
    assert len(bundled) == 4

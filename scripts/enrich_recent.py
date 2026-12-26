"""Recheck board membership, keeping only factual metadata and short text signals."""
import concurrent.futures
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import sys
import time

import httpx
from techstack.text import html_to_text

TOOLS = "Python SQL Airflow dbt Databricks Snowflake Kafka Redshift Azure BigQuery Java Scala Kubernetes Docker Flink PyTorch TensorFlow LangChain pandas NumPy Terraform Hadoop Tableau Looker Rust TypeScript JavaScript PostgreSQL Redis Elasticsearch React Go".split()
patterns = {k: re.escape(k) for k in TOOLS}
patterns.update({"Spark": "(?:Py)?Spark", "AWS": "AWS|Amazon Web Services",
                 "GCP": "GCP|Google Cloud", "LLM": "LLMs?|large language models?",
                 "RAG": "RAG|retrieval.augmented generation", "Power BI": "Power BI",
                 "Go": "Golang", "C++": r"C\+\+"})
tech = {k: re.compile(r"(?<!\w)(?:" + v + r")(?!\w)", re.I) for k, v in patterns.items()}
experience = re.compile(
    r"(?<![\d.])(\d{1,2})(?:\s*[-–—]\s*\d{1,2})?\s*\+?\s*years?['’]?\s+"
    r"(?:of\s+)?(?:[\w/-]+\s+){0,5}experience\b", re.I)


def enrich(board, rows, root):
    path = root / (board + ".facts")
    if path.exists():
        return
    wanted = {r["id"]: r for r in rows}
    for retry in range(3):
        try:
            time.sleep(0.4 + 2 * retry)
            result = httpx.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs",
                               params={"content": "true"}, timeout=45,
                               headers={"User-Agent": "skill-lab/1.0 (public listings)"})
            result.raise_for_status()
            signals = {}
            for job in result.json()["jobs"]:
                r = wanted.get(job["id"])
                if not r or not job.get("content"):
                    continue
                if (r["url"] != job["absolute_url"] or r["published"] != job["first_published"]
                        or r["title"] != " ".join(job["title"].split())
                        or r["company"] != " ".join((job.get("company_name") or "").split())
                        or r["location"] != " ".join(job["location"]["name"].split())):
                    continue
                body = html_to_text(html.unescape(job["content"]))
                cue = experience.search(body)
                signals[r["id"]] = dict(mentions=sorted(k for k, p in tech.items() if p.search(body)),
                                        years=int(cue[1]) if cue else None,
                                        checked=datetime.now(timezone.utc).isoformat())
            path.write_text(json.dumps(signals))
            print(board, len(signals), len(rows), flush=True)
            return
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            if retry == 2:
                print(board, type(exc).__name__, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    catalog = json.loads(Path(sys.argv[2]).read_text())
    rows = catalog["jobs"]
    boards = sorted({r["board"] for r in rows})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda b: enrich(b, [r for r in rows if r["board"] == b], root), boards))
    missing = []
    for board in boards:
        path = root / (board + ".facts")
        found = json.loads(path.read_text()) if path.exists() else {}
        for r in rows:
            if r["board"] == board:
                if str(r["id"]) not in found:
                    missing.append((board, r["id"]))
                else:
                    r.update(found[str(r["id"])])
    if missing or len(rows) != 500:
        raise ValueError(f"Incomplete second check, preserve previous release. Missing {missing}")
    dest = Path(sys.argv[3]) / (catalog["end"][:10] + ".json")
    with dest.open("x") as out:
        json.dump(catalog, out, ensure_ascii=False, separators=(",", ":"))
        out.write("\n")

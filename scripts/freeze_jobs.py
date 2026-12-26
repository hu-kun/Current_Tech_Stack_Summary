"""Fetch only the pinned postings. Store normalized descriptions outside the checkout."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import sys
import time

import httpx

from techstack.recent import load_catalog
from techstack.text import html_to_text


def fingerprint(body):
    return sha256(body.encode()).hexdigest()


def verify(row, src):
    return (src["id"] == row["id"] and src["internal_job_id"] == row["internal"]
            and src["absolute_url"] == row["url"] and src["first_published"] == row["published"]
            and " ".join(src["title"].split()) == row["title"]
            and " ".join(src["company_name"].split()) == row["company"]
            and " ".join(src["location"]["name"].split()) == row["location"])


def fetch(board, rows, root):
    pending = {r["id"]: r for r in rows if r["board"] == board and not (root / f'{r["id"]}.json').exists()}
    if not pending:
        return
    for retry in range(3):
        try:
            time.sleep(.35 + 2 * retry)
            result = httpx.get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs",
                               params={"content": "true"}, timeout=45,
                               headers={"User-Agent": "skill-lab/1.0 (public listings)"})
            result.raise_for_status()
            for src in result.json()["jobs"]:
                row = pending.get(src["id"])
                if not row or not verify(row, src):
                    continue
                body = html_to_text(unescape(src.get("content") or ""))
                if not body:
                    continue
                doc = dict(id=row["id"], board=board, url=row["url"], updated=src["updated_at"],
                           observed=datetime.now(timezone.utc).isoformat(), digest=fingerprint(body), text=body)
                target = root / f'{row["id"]}.json'
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(doc, ensure_ascii=False))
                tmp.replace(target)
                pending.pop(row["id"])
            if not pending:
                return
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
    print("Unresolved", board, sorted(pending), flush=True)


if __name__ == "__main__":
    catalog, root = map(Path, sys.argv[1:])
    if root.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("Keep full texts outside the checkout")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = load_catalog(catalog)["jobs"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda b: fetch(b, rows, root), sorted({r["board"] for r in rows})))
    for row in rows:
        doc = json.loads((root / f'{row["id"]}.json').read_text())
        if (doc["id"] != row["id"] or doc["board"] != row["board"] or doc["url"] != row["url"]
                or not doc["text"] or fingerprint(doc["text"]) != doc["digest"]):
            raise ValueError("Invalid frozen source")
    print("Verified", len(rows), "documents")

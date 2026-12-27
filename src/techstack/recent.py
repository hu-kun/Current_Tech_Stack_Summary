"""Dated public metadata catalogs, isolated from the qualification comparison."""
import csv
from collections import Counter
from hashlib import sha256
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Response

FIELDS = ("posted", "company", "title", "location", "family", "level", "years", "mentions", "url", "id")
KEYS = set(FIELDS) | {"board", "published", "checked", "internal"}


def load_catalog(path):
    data = json.loads(path.read_text())
    rows = data["jobs"]
    start, end = (datetime.fromisoformat(data[k]) for k in ("start", "end"))
    if (end - start != timedelta(days=30) or path.stem != end.date().isoformat()
            or len(rows) != 500 or set(data) != {"start", "end", "jobs", "boards"}):
        raise ValueError("Invalid catalog window or size")
    seen = set()
    for r in rows:
        url = urlsplit(r["url"])
        posted = datetime.fromisoformat(r["posted"])
        keys = {("url", r["url"]), ("id", r["id"]), ("job", r["board"], r["internal"]),
                ("title", r["company"].casefold(), re.sub("[^a-z0-9]", "", r["title"].casefold()))}
        if (keys & seen or set(r) != KEYS or not start < posted <= end
                or posted != datetime.fromisoformat(r["published"])
                or posted.utcoffset() != timedelta(0)
                or datetime.fromisoformat(r["checked"]) < end
                or url.scheme != "https" or not url.hostname or url.username or url.password
                or str(r["id"]) not in r["url"]
                or any(re.match(r"\s*[=+@-]", str(r[k])) for k in FIELDS)
                or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9 +]*", s) for s in r["mentions"])):
            raise ValueError("Invalid or duplicate job")
        seen.update(keys)
    return data


def register(app, templates, context):
    catalogs = {p.stem: p for p in sorted(Path("config/recent").glob("????-??-??.json"))}
    if not catalogs:
        return
    latest = next(reversed(catalogs))
    load_catalog(catalogs[latest])
    analysis_file = sorted(Path("config/analysis").glob("????-??-??.json"))[-1]
    day_ai = analysis_file.stem
    analysis = json.loads(analysis_file.read_text())
    baseline = load_catalog(catalogs[day_ai])
    jobs = baseline["jobs"]
    mapped = {r["id"]:r["claims"] for r in analysis["jobs"]}
    if (analysis["catalog"] != sha256(catalogs[day_ai].read_bytes()).hexdigest()
            or len(analysis["jobs"]) != 500 or set(mapped) != {j["id"] for j in jobs}
            or any(len({c["skill"] for c in claims}) != len(claims)
                   or any(c["skill"] not in analysis["tools"] or not 0 <= c["start"] < c["end"]
                          for c in claims) for claims in mapped.values())):
        raise ValueError("Model output and catalog do not match")

    # Reuse the same verified job-to-claim join for the primary dashboard.
    app.state.baseline = {
        "start": datetime.fromisoformat(baseline["start"]),
        "end": datetime.fromisoformat(baseline["end"]),
        "jobs": [
            dict(id=j["id"], company=j["company"], title=j["title"], location=j["location"],
                 url=j["url"], country="US", date=j["posted"], model="MiniLM",
                 claims=mapped[j["id"]], status="classified" if mapped[j["id"]] else "no_hits")
            for j in jobs
        ],
    }

    @app.get("/api/analysis")
    def api_analysis():
        return analysis

    @app.get("/analysis")
    def analysis_page(request: Request):
        stats = {s: Counter() for s in analysis["tools"]}
        required = 0
        for claims in mapped.values():
            required += any(c["kind"]=="required" for c in claims)
            for c in claims:
                stats[c["skill"]][c["kind"]] += 1
        ranking = sorted(stats.items(), key=lambda pair: (-pair[1]["required"], pair[0]))
        return templates.TemplateResponse(request, "analysis.html", context(
            request, active_nav="analysis", release=None, data=analysis, day=day_ai,
            ranking=ranking, required=required, covered=sum(bool(v) for v in mapped.values()),
            notes=[
                "Each job contributes once per tool. Required takes priority over preferred, duty, example, uncertain and other mentions, in that order.",
                "A requirement can be one of several alternatives. Source lines refer to normalized descriptions captured for this snapshot. Live postings may change.",
                "The 16 comparison jobs and the synthetic replay keep their own labels. The weekly batch uses a different model and sampling method.",
            ]))

    def read(day):
        if day not in catalogs:
            raise HTTPException(404, "Snapshot unavailable")
        return load_catalog(catalogs[day])

    @app.get("/recent")
    def recent(request: Request, day: str = latest):
        data = read(day)
        rows = data["jobs"]
        return templates.TemplateResponse(request, "recent.html", context(
            request, active_nav="recent", release=None, catalog=data, day=day, tools=analysis["tools"], analysis=mapped if day==day_ai else {},
            days=list(reversed(catalogs)), companies=len({j["company"] for j in rows}),
            families=sorted({j["family"] for j in rows}), levels=sorted({j["level"] for j in rows}),
            notes=[
                "Source: public employer boards on Greenhouse. Each employer contributes up to 20 postings. "
                "We prioritize data engineering, AI and analytics, then earlier career titles within each group.",
                "We count unique posting IDs, links, internal jobs and normalized titles per employer. "
                "Some postings offer locations outside the US as well. Employers may close or revise listings.",
                "The main dashboard combines this catalog with weekly releases and counts overlapping IDs or URLs once.",
            ]))

    @app.get("/api/recent")
    def api_recent(day: str = latest):
        return read(day)

    @app.get("/recent.csv")
    def download(day: str = latest):
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["First posted UTC", "Employer", "Title", "Location", "Family", "Title level",
                         "First years cue", "Technology mentions", "Employer link", "Greenhouse ID"])
        for r in read(day)["jobs"]:
            writer.writerow([", ".join(r[k]) if k == "mentions" else r[k] for k in FIELDS])
        return Response("\ufeff" + out.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="us-tech-jobs-{day}.csv"'})

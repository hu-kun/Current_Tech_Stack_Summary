"""Dated public metadata catalogs, isolated from the qualification comparison."""
import csv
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

    def read(day):
        if day not in catalogs:
            raise HTTPException(404, "Snapshot unavailable")
        return load_catalog(catalogs[day])

    @app.get("/recent")
    def recent(request: Request, day: str = latest):
        data = read(day)
        rows = data["jobs"]
        return templates.TemplateResponse(request, "recent.html", context(
            request, active_nav="recent", release=None, catalog=data, day=day,
            days=list(reversed(catalogs)), companies=len({j["company"] for j in rows}),
            families=sorted({j["family"] for j in rows}), levels=sorted({j["level"] for j in rows}),
            notes=[
                "Source: public employer boards on Greenhouse. Each employer contributes up to 20 postings. "
                "We prioritize data engineering, AI and analytics, then earlier career titles within each group.",
                "We count unique posting IDs, links, internal jobs and normalized titles per employer. "
                "Some postings offer locations outside the US as well. Employers may close or revise listings.",
                "Compare and the skills reports use a separate set of 16 jobs with labeled qualification groups.",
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

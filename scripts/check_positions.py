"""Smoke-test a public release with only example inputs. Run from the project root."""
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

base = sys.argv[1].rstrip("/")
rows = json.loads(Path("config/us_positions.json").read_text())
requests = 0


def fetch(path, data=None):
    global requests
    request = Request(base + path)
    if data is not None:
        if path.startswith("/api/"):
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(data).encode()
        else:
            request.data = urlencode(data, doseq=True).encode()
    with urlopen(request, timeout=90) as response:
        assert response.status == 200 and response.url == base + path, path
        if data is not None:
            assert "no-store" in response.headers["Cache-Control"]
        body = response.read().decode()
        assert "review_state" not in body and "claim_id" not in body
        assert 'href="https://example.test/' not in body
        if response.headers.get_content_type()=="text/html":
            assert re.search(r"© 20[0-9]{2} Kun Hu · Skill Lab",body)
        requests += 1
        print("PASS", request.get_method(), path, flush=True)
        return json.loads(body) if path.startswith("/api/") else body


assert json.loads(fetch("/healthz"))["status"] == "ok"
landing = fetch("/")
assert "Skill demand over time" in landing and 'href="/?mode=study"' in landing
home = fetch("/?mode=study")
assert "16 selected US postings" in home and "five fictional jobs" not in home
assert "16 / 16" in home
jobs = fetch("/jobs")
compare = fetch("/compare?mode=study")
for r in rows:
    assert r["url"] in jobs and r["url"] in compare
for path in ["/trends?mode=study", "/learning", "/compare/changes?mode=study", "/ask", "/sample"]:
    assert "16 selected US postings" in fetch(path)
for path in ["/replay", "/replay/blind-review", "/compare?mode=sample"]:
    html = fetch(path)
    assert "synthetic" in html.lower() and "16 selected US postings" not in html
coverage = fetch("/api/snapshots/1/coverage")
assert coverage["synthetic"] is False and coverage["provenance_code"] == "collected"
assert coverage["coverage"]["scorable_by_cohort"] == {"AI":8, "DE":8}
assert coverage["coverage"]["combined_scorable"] == 16
assert coverage["observed_at_utc"][:10] == rows[0]["observed"][:10]
report = fetch("/api/skills")
assert report["sample"]["extracted_postings"] == 16 and report["synthetic"] is False
python_count = sum(any(g["kind"] == "required" and "Python" in g["skills"]
                       for g in r["groups"]) for r in rows)
assert next(x["required_count"] for x in report["skills"] if x["skill_name"] == "Python") == python_count
assert fetch("/api/skills?company=Discord")["sample"]["extracted_postings"] == 2
profile = re.search('name="reported" value="([^"]+)"', home)[1]
trials = re.findall('name="trial" value="([^"]+)"', home)
page = fetch("/compare", dict(reported=profile, trial=trials))
assert "2 of 16" in page and "Employer posting" in page
result = fetch("/api/compare", dict(snapshot_id=1, reported_profile=profile, trial_skills=trials))
assert len(result["changed_representative_ids"]) == 2 and not result["synthetic"]
changed = set()
for posting_id in result["changed_representative_ids"]:
    detail = fetch(f"/api/snapshots/1/postings/{posting_id}")
    changed.add(detail["company"])
    source = next(r for r in rows if r["url"] == detail["url"])
    assert detail["fact_source"]["original_greenhouse_hash"] == source["source_hash"]
assert changed == {"Discord", "Figma"}
assert fetch("/api/compare", dict(sample=True))["synthetic"] is True
assert fetch("/api/search", dict(q="SQL"))["results"]
assert fetch("/api/learning", dict(skills="SQL, sampledummyzz", years=2))["sample"]["extracted_postings"] == 16
answer = fetch("/api/ask", dict(q="How many postings require Python?"))
print("Python count", python_count, answer["answer"][:180])
assert f"{python_count} of 16" in answer["answer"] and "including alternatives" in answer["answer"]
assert not answer["synthetic"]
import csv
import io
from html import unescape

snapshot = sorted(Path("config/recent").glob("????-??-??.json"))[-1]
expected = json.loads(snapshot.read_text())
assert 'href="/openings' in landing and "Job explorer" in fetch("/openings")
assert fetch("/api/recent") == expected
recent = unescape(fetch("/recent"))
assert recent.count('<article class="job-entry"') == 500 and "16 selected US postings" not in recent
csv_rows = list(csv.reader(io.StringIO(fetch("/recent.csv"))))
assert len(csv_rows) == 501
for source, exported in zip(expected["jobs"], csv_rows[1:], strict=True):
    assert f'href="{source["url"]}"' in recent
    assert [source["posted"], source["company"], source["title"]] == exported[:3]
    assert source["url"] == exported[8]
analysis = fetch("/api/analysis")
assert analysis == json.loads((Path("config/analysis") / snapshot.name).read_text())
assert len(analysis["jobs"]) == 500
assert "MiniLM context classifier" in fetch("/analysis")
assert "Weekly tech jobs across six countries" in fetch("/weekly")
assert sum(fetch("/api/weekly")["quotas"].values()) == 300
for path, heading in [("/trends","Skill demand over time"),("/compare","Compare skill demand"),("/compare/changes","Skill demand over time")]:
    html = fetch(path)
    assert heading in html and "16 selected US postings" not in html
planner=fetch("/compare?country=US&job_type=data-engineering")
assert "What should I learn next?" in planner and 'id="skill-input"' in planner
assert 'name="skill-input"' not in planner and 'id="plan-evidence"' in planner
assert 'id="page-heading">Compare skill demand' in fetch("/compare?panel=demand")
snap=fetch("/api/weekly")["snapshot"]
assert snap, "Wait for archive sync"
weekly=fetch("/api/weekly/demand")["report"]
usable=[r for r in snap["jobs"] if r["status"] in ("classified","no_hits")]
assert len(weekly["jobs"])==len(usable)==sum(d["total"] for d in weekly["daily"])
for entry in weekly["ranking"]:
    assert entry["count"]==sum(any(c["skill"]==entry["skill"] and c["kind"]=="required" for c in j["claims"]) for j in usable)
filtered=fetch("/api/weekly/demand?country=US&job_type=data-engineering&metric=either")["report"]
assert all(x["country"]=="US" and x["job_type"]=="data-engineering" for x in filtered["jobs"])
assert fetch("/api/demand?week=latest")["report"]["jobs"]==weekly["jobs"]
pool=fetch("/api/demand")["report"]
assert pool["combined"] and len(pool["jobs"])==pool["current"]["total"]
assert len({j["url"] for j in pool["jobs"]})==len(pool["jobs"])
assert sum(w["total"] or 0 for w in pool["weeks"])==len(pool["jobs"])
assert sum(d["total"] or 0 for d in pool["daily"])==len(pool["jobs"])
if pool["available"]==["2026-12-27"]:
    assert pool["sources"]=={"DeepSeek":299,"MiniLM":432} and pool["overlap"]==68
    assert pool["current"]["counts"]["Python"]==286
    assert pool["current"]["counts"]["SQL"]==129
print("Checks passed", requests)

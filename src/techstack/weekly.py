"""Read the public weekly branch into an isolated Postgres table, including earlier cutoffs after restarts."""
import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx
import psycopg
from psycopg.types.json import Jsonb
from sqlalchemy import text
from sqlalchemy.engine import make_url

FIRST = datetime(2026,12,26,22,tzinfo=timezone.utc)
TOOLS = tuple(sorted(("Python|SQL|Java|Go|Scala|JavaScript|TypeScript|C++|Rust|React|PyTorch|TensorFlow|LLM|RAG|"
         "Airflow|dbt|Spark|Databricks|Snowflake|Flink|Kafka|Hadoop|BigQuery|Redshift|Docker|Kubernetes|"
         "Terraform|AWS|Azure|GCP|PostgreSQL|Redis|Elasticsearch|LangChain|Looker|Tableau|pandas|NumPy|Power BI").split("|"), key=str.lower))
URL = "https://raw.githubusercontent.com/hu-kun/Current_Tech_Stack_Summary/weekly-data/latest.json"
PLAN = json.loads(Path("config/weekly_plan.json").read_text())
COUNTRIES = {"US":"United States", "GB":"United Kingdom", "DE":"Germany", "CA":"Canada",
             "SG":"Singapore", "AU":"Australia"}
KINDS = {"required","preferred","example","duty","other","uncertain"}


def check(ok):
    if not ok:
        raise ValueError("Invalid weekly artifact")


def validate(data):
    check(set(data)=={"version","end","quotas","failed_boards","model","calls","reserved_units","jobs"})
    check(data["version"]==1 and data["model"]=="deepseek-flash" and data["quotas"]==PLAN["quotas"])
    check(0<=data["reserved_units"]<=10_000_000 and 0<=data["calls"]<=300 and 0<=data["failed_boards"]<=1000)
    end=datetime.fromisoformat(data["end"])
    check(end.utcoffset()==timedelta(0) and end.weekday()==5 and end.hour==22
          and not (end.minute or end.second or end.microsecond) and end<=datetime.now(timezone.utc))
    jobs=data["jobs"]
    check(0<len(jobs)<=300)
    counts=Counter(j["country"] for j in jobs)
    check(all(n<=PLAN["quotas"][c] for c,n in counts.items()))
    check(len({j["url"] for j in jobs})==len(jobs)==len({j["digest"] for j in jobs}))
    check(sum(j["status"]!="no_hits" for j in jobs)==data["calls"])
    for j in jobs:
        check(set(j)=={"source","id","company","title","location","country","date","url","digest","status","claims"})
        check(j["source"] in PLAN["boards"] and j["status"] in {"no_hits","classified","partial","failed"})
        check(end-timedelta(days=7)<datetime.fromisoformat(j["date"])<=end)
        check(re.fullmatch("[0-9a-f]{64}",j["digest"]) and re.fullmatch(r"[\w-]+",j["id"]))
        link=urlsplit(j["url"])
        check(link.scheme=="https" and link.hostname and not link.username and not link.password
              and j["id"] in j["url"] and all(isinstance(j[k],str) and 0<len(j[k])<=1400 and
              not re.search(r"@|[\x00-\x1f]",j[k]) for k in ["title","company","location","url"]))
        check(len(j["claims"])<=39 and len({c["skill"] for c in j["claims"]})==len(j["claims"]))
        for c in j["claims"]:
            check(set(c)=={"kind","line","skill"} and c["kind"] in KINDS and type(c["line"]) is int
                  and c["line"]>0 and c["skill"] in TOOLS)
    return end


def writer(database_url):
    url=make_url(database_url)
    path=str(url.query.get("host",""))
    check(not url.host and url.database=="postgres" and path.startswith("/tmp/skill-lab."))
    return psycopg.connect(host=path,dbname="postgres",user="postgres",
                           options="-c default_transaction_read_only=off -c statement_timeout=5000")


def initialize(database_url):
    with writer(database_url) as db:
        db.execute("CREATE TABLE IF NOT EXISTS weekly_catalog (cutoff timestamptz PRIMARY KEY, payload jsonb NOT NULL)")


def save(database_url, data, expected=None):
    end=validate(data)
    check(end >= FIRST and (expected is None or end==expected))
    with writer(database_url) as db:
        db.execute("INSERT INTO weekly_catalog VALUES (%s,%s) ON CONFLICT DO NOTHING",(end,Jsonb(data)))
    return end


def missing_dates(end, existing):
    day=end-timedelta(days=7)
    while day>=FIRST:
        if day not in existing:
            yield day
        day-=timedelta(days=7)


def sync(database_url):
    with httpx.Client(timeout=10,follow_redirects=False) as client:
        response=client.get(URL)
        if response.status_code==404:
            return "pending"
        response.raise_for_status()
        check(len(response.content)<3_000_000)
        end=save(database_url,response.json())
        # Make the newest release available before backfilling. Never invent an
        # observation for an absent week or accept a file for the wrong cutoff.
        with writer(database_url) as db:
            known={row[0] for row in db.execute("SELECT cutoff FROM weekly_catalog")}
        status="ready"
        for day in missing_dates(end, known):
            stamp=(day+timedelta(hours=8)).date().isoformat()
            try:
                earlier=client.get(URL.replace("latest.json",f"archive/{stamp}.json"))
                if earlier.status_code==404:
                    continue
                earlier.raise_for_status()
                check(len(earlier.content)<3_000_000)
                save(database_url,earlier.json(),day)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                status="retry"
        return status


async def monitor(app, database_url):
    while True:
        try:
            app.state.weekly_status=await asyncio.to_thread(sync,database_url)
        except Exception:
            app.state.weekly_status="retry"
        await asyncio.sleep(900 if app.state.weekly_status!="retry" else 120)


def register(app, templates, context):
    from fastapi import Request

    def latest():
        with app.state.session_factory() as session:
            data=session.scalar(text("SELECT payload FROM weekly_catalog ORDER BY cutoff DESC LIMIT 1"))
        return dict(status=app.state.weekly_status, quotas=PLAN["quotas"], snapshot=data)

    @app.get("/api/weekly")
    def weekly_api():
        return latest()

    @app.get("/weekly")
    def weekly_page(request: Request):
        result=latest()
        rows=(result["snapshot"] or {}).get("jobs",[])
        return templates.TemplateResponse(request,"weekly.html",context(
            request,active_nav="weekly",release=None, countries=COUNTRIES, **result,
            counts=Counter(j["country"] for j in rows),
            notes=["We fixed the country quotas from 322 deduplicated postings in a seven-day sample ending December 26, 2026 UTC. The employer mix affects each share.",
                   "Greenhouse uses first publication, Ashby uses publication and SmartRecruiters uses release dates. Posts may be republished or closed.",
                   "DeepSeek classifies short excerpts containing tracked terms. Verify each qualification with the employer. Trends and Compare use this weekly series."]))

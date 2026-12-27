"""Weekly skill demand from public release dates. No profile data enters this report."""
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
import re
from urllib.parse import urlencode

from fastapi import HTTPException, Request
from sqlalchemy import text

from .weekly import COUNTRIES, TOOLS

# One family per title, in priority order. Apply the same taxonomy to every archive.
RULES = [
    ("data-engineering", "Data engineering", r"data (?:analytics |platform |infrastructure |pipeline |warehouse |systems |reliability |operations )?engineer(?:ing)?|analytics engineer(?:ing)?|etl|database (?:engineer|systems)|data (?:architect|pipelines?|platform|infrastructure|warehouse|lake|integration|storage|ingestion|streaming|quality|governance)|big data|engineer data in|database reliability"),
    ("security", "Security", r"cyber ?security|security|devsecops|detection engineer|threat detection|iam|identity and access"),
    ("ai-ml", "AI & machine learning", r"ai|genai|ml|llms?|mlops|mle|machine learning|deep learning|artificial intelligence|generative ai|inference|research (?:scientist|engineer)|applied scientist|model development|nlp|computer vision|autonomy|perception|reinforcement learning|robotics|algorithm|recommendation systems?|embedding[s]?"),
    ("analytics", "Data science & analytics", r"data scien(?:ce|tist)|data analy(?:st|tics)|business intelligence|analyt(?:ics|ical)|quantitative|bi (?:analyst|developer|engineer)|product analyst|decision science|data visualization|data insights"),
    ("cloud", "Cloud & infrastructure", r"sre|site reliability|devops|cloud|systems administrator|database administrator|network engineer|infrastructure|platform engineer|engineer(?:ing)? manager platform|kubernetes|distributed systems|linux|storage engineer|hpc|high performance systems"),
    ("solutions", "Solutions & support", r"solutions? (?:architect|engineer|consultant)|technical services|support engineer|customer engineer|implementation engineer|integration engineer|presales|pre sales|helpdesk|deskside"),
    ("software", "Software engineering", r"software|developer|backend|back end|frontend|front end|fullstack|full stack|swe|sde|mobile engineer|ios engineer|android engineer|firmware|forward deployed|product engineer|web engineer|api engineer|embedded engineer|developer productivity"),
    ("testing", "Testing & automation", r"test(?:ing)? engineer|automation|qa engineer|validation engineer|sdet"),
    ("systems", "IT & systems", r"it|systems|administrator"),
]
PATTERNS = [(key, re.compile(r"\b(?:" + pattern + r")\b")) for key, _, pattern in RULES]
TYPES = {**{k:label for k,label,_ in RULES}, "other":"Other technical roles"}
METRICS = {"required":"Required", "preferred":"Preferred", "either":"Required or preferred"}


@lru_cache(maxsize=4096)
def job_type(title):
    cleaned = re.sub("[^a-z0-9]+", " ", title.casefold()).strip()
    return next((key for key, regex in PATTERNS if regex.search(cleaned)), "other")


def stamp(cutoff):
    return (cutoff + timedelta(hours=8)).date().isoformat()


def period(cutoff, rows, index=None):
    label = stamp(cutoff) if index is None else (cutoff.date()-timedelta(days=6-index)).isoformat()
    # Daily bins start just after 22:00 UTC on the preceding date.
    if rows is None:
        return dict(date=label, total=None, counts={}, missing=True)
    counts = Counter(skill for r in rows for skill in set(r["skills"]))
    return dict(date=label, total=len(rows), counts=dict(counts), missing=False)


def share(point, skill):
    if point and point["total"]:
        return point["counts"].get(skill, 0) * 100 / point["total"]


def change(current, previous, skill):
    a, b = share(current, skill), share(previous, skill)
    if a is None or b is None:
        return None
    return round(a-b, 1)


def analyze(snapshots, country="", role="", metric="required"):
    """snapshots is a consecutive series of (cutoff, payload or None) pairs."""
    weeks, daily, selected = [], [], []
    for cutoff, data in snapshots:
        selected, excluded = [], 0
        if data is None:
            weeks.append(period(cutoff, None))
            continue
        bins = [[] for _ in range(7)]
        for job in data["jobs"]:
            if country and country != job["country"]:
                continue
            key = job_type(job["title"])
            if role and role != key:
                continue
            if job["status"] in {"partial","failed"}:
                excluded += 1
                continue
            tags = {c["skill"]:c["kind"] for c in job["claims"] if c["kind"] in {"required","preferred"}}
            record = {k:job[k] for k in ("title","company","country","url","location","date")}
            record.update(job_type=key, skills=sorted(k for k,v in tags.items() if metric=="either" or v==metric),
                          required=sorted(k for k,v in tags.items() if v=="required"))
            selected.append(record)
            age = (cutoff-datetime.fromisoformat(job["date"])).days
            bins[6-age].append(record)
        point = period(cutoff, selected)
        point.update(excluded=excluded, failed_boards=data["failed_boards"])
        weeks.append(point)
        daily = [period(cutoff, bucket, i) for i,bucket in enumerate(bins)]
    current = weeks[-1]
    previous = weeks[-2] if len(weeks)>1 else None
    ranked = [dict(skill=name, count=current["counts"].get(name,0), share=share(current,name),
                   delta=change(current,previous,name)) for name in TOOLS]
    ranked.sort(key=lambda r:(-r["count"],r["skill"].lower()))
    return dict(weeks=weeks, daily=daily, ranking=ranked, jobs=selected)


def report(app, params):
    def choice(name, allowed, default=""):
        value = params.get(name, default)
        if value not in allowed:
            raise HTTPException(400, "Unknown weekly filter")
        return value
    country = choice("country", ["", *COUNTRIES])
    role = choice("job_type", ["", *TYPES])
    metric = choice("metric", METRICS, "required")
    with app.state.session_factory() as session:
        cutoffs = session.scalars(text("SELECT cutoff FROM weekly_catalog ORDER BY cutoff DESC")).all()
        if not cutoffs:
            return None
        by_date = {stamp(d):d for d in cutoffs}
        day = choice("week", ["", *by_date]) or stamp(cutoffs[0])
        end = by_date[day]
        start = max(cutoffs[-1], end - timedelta(weeks=11))
        records = session.execute(text("SELECT cutoff,payload FROM weekly_catalog "
                                       "WHERE cutoff BETWEEN :start AND :end ORDER BY cutoff"),
                                  {"start":start, "end":end})
        values = {r.cutoff:r.payload for r in records}
    dates = [start+timedelta(weeks=i) for i in range((end-start).days//7+1)]
    result = analyze([(d,values.get(d)) for d in dates], country, role, metric)
    state = dict(country=country, job_type=role, metric=metric, week=day)
    result.update(filters=state, available=list(by_date))
    return result


def register(app, templates, context):
    @app.get("/api/weekly/demand")
    def api(request: Request):
        return dict(status=app.state.weekly_status, report=report(app,request.query_params))

    def page(request, tab):
        data = report(app, request.query_params)
        args = {}
        if data:
            state = dict(data["filters"])
            if not request.query_params.get("week"):
                state.pop("week")
            for name, allowed in [("skill",TOOLS),("against",TOOLS),("view",("daily","weekly"))]:
                val = request.query_params.get(name)
                if val in allowed:
                    state[name] = val
            args["state"] = state
            args["suffix"] = "?" + urlencode({k:v for k,v in state.items() if v})
        return templates.TemplateResponse(request,"demand.html",context(
            request, active_nav=tab, release=None, market=True, report=data,
            countries=COUNTRIES, types=TYPES, metrics=METRICS, status=app.state.weekly_status,
            notes=[
                "Job types are inferred from titles. Each posting has one type. Each tool counts at most once per posting.",
                "Demand is the share of filtered postings with a matching DeepSeek label. Jobs with no tracked terms stay in the denominator. Failed and partial classifications are excluded.",
                "A listed requirement can be one of several alternatives. These samples reflect fixed country quotas and selected employer boards. Small samples can change sharply.",
                "Weeks end Sunday at 06:00 Beijing time. Daily bins end at that hour the next morning. Publication dates may reflect reposting.",
            ], **args))
    return page

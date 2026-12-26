"""Select one dated 500-posting catalog. Run with PYTHONPATH=src and a fresh fetch directory."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import re
import sys
from urllib.parse import urlsplit

from techstack.snapshots import resolve_location


def match(pattern, value):
    return re.search(r"\b(?:" + pattern + r")\b", value, re.I)


def family(title):
    t = re.sub("[^a-z0-9]+", " ", title.lower()).strip()
    if match("financial analyst|electrical safety|learning architect|reliability and sustainment|physical security|data infrastructure operations|project engineer|talent pool|talent community|open application|manager|directors?|interns?|internship|counsel|vice president|head of|recruiter|evangelist|account executive|co op|sales engineer|vp|technician|executive assistant|program manager|business development|new grad intern|designer|general interest|expression of interest|future opportunities", t):
        return
    if not match("engineers?|engineering|scientists?|developer|programmer|analyst|architect|sre|researcher|administrator|devops|specialist|swe|analysts", t):
        return
    if match("data (platform |infrastructure |pipeline |warehouse |systems |reliability )?engineer(ing)?|analytics engineer(ing)?|etl|database engineer|data architect|big data|data pipelines?|data platform|data infrastructure|data warehouse|data lake|data integration|data engineering|data storage|data ingestion|data streaming|data quality|database reliability", t):
        return "Data engineering"
    if match("machine learning|deep learning|mle|ai|genai|ml|llms?|mlops|aiops|artificial intelligence|nlp|generative ai|model inference|inference|recommendation systems?|reinforcement learning|language models?|computer vision|agents?|model training|applied scientist|research scientist|research engineer|ranking|embeddings|autonomy|perception", t):
        if not match("accounting|marketing operations|recruiting|mechanical|sales development|real estate", t):
            return "AI and research"
    if match("analytics|data science|data scientist|data analyst|business intelligence|quantitative|quant developer|statistical|bi developer|bi engineer|product analyst|data insights|decision scientist|decision science", t):
        return "Data science and analytics"
    if match("cybersecurity|security (engineer|architect|analyst|research)|detection engineer|application security|infrastructure security|network security|identity and access|product security|security software", t):
        return "Security"
    if match("devops|sre|site reliability|cloud engineer|systems administrator|network (reliability |automation |software )?engineer|production engineer|infrastructure|platform engineer|kubernetes|distributed systems|comput(e|ing) platform|linux engineer|cloud architect|database administrator|systems software|storage engineer", t) and not match("facilities|construction|structural|mechanical|power systems|physical security|civil|electrical|substation|manufacturing|mechanical|power infrastructure|building|real estate", t):
        return "Cloud and infrastructure"
    if match("software|backend|back end|front end|frontend|full stack|fullstack|swe|web developer|ios engineer|android engineer|mobile engineer|embedded firmware|firmware engineer|developer experience|developer productivity|api engineer|test automation|sdet|application developer|applications developer|forward deployed engineer|product engineer", t):
        return "Software engineering"
    if match("solutions? architect|solutions? engineer|customer engineer|implementation engineer|integration engineer|cloud solutions", t):
        return "Solutions engineering"


def level(t):
    if match("senior|sr|staff|principal|lead|distinguished|fellow|iv|l[5-9]|[4-9]", t):
        return "Senior or lead"
    if match("entry|junior|jr|associate|early career|new grad(uate)?|university grad(uate)?|graduate|i|l1", t):
        return "Early career"
    if match("ii|iii|[23]|l[23]|mid level", t):
        return "Level 2 or 3"
    return "Unspecified"


def select(directory):
    files = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    cutoff = min(datetime.fromisoformat(f["observed"]) for f in files).astimezone(timezone.utc)
    start = cutoff - timedelta(days=30)
    pool = []
    for f in files:
        for r in f["jobs"]:
            if not all(r.get(k) for k in ("published", "internal", "company", "location", "title", "url")):
                continue
            date = datetime.fromisoformat(r["published"]).astimezone(timezone.utc)
            if not start < date <= cutoff:
                continue
            if resolve_location(r["location"]).countries != ("US",):
                continue
            if match("Hanoi|Chi Minh|Update Location|Canada|Ontario|United Kingdom|England|Poland|Germany|Australia|India|Georgia, Georgia|Netherlands|Mexico City|United Arab Emirates|France|Israel|British Columbia|Vancouver|London|UAE", r["location"]):
                continue
            role = family(r["title"])
            if not role:
                continue
            url = urlsplit(r["url"])
            if url.scheme != "https" or url.username or url.password or str(r["id"]) not in r["url"]:
                continue
            if any(re.match(r"[\s]*[=+@-]", r[k]) for k in ("company", "title", "location")):
                continue
            for k in ["company", "location", "title"]:
                r[k] = " ".join(r[k].split())
            pool.append(dict(r, board=f["board"], family=role, level=level(r["title"]),
                             posted=date.isoformat(), checked=f["observed"]))

    def priority(j):
        return ({"Data engineering":0, "AI and research":1, "Data science and analytics":2}.get(j["family"], 3),
                {"Early career":0,"Level 2 or 3":1,"Unspecified":2,"Senior or lead":3}[j["level"]],
                -datetime.fromisoformat(j["posted"]).timestamp(), j["id"])

    selected = []
    seen = set()
    counts = Counter()
    for j in sorted(pool, key=priority):
        employer = j["company"].casefold()
        keys = {("url",j["url"]),("posting",j["id"]),("job",j["board"],j["internal"]),
                ("title",employer,re.sub("[^a-z0-9]", "", j["title"].casefold()))}
        if keys & seen or counts[employer] >= 20:
            continue
        counts[employer] += 1
        seen.update(keys)
        selected.append(j)
        if len(selected) == 500:
            break
    return dict(start=start.isoformat(), end=cutoff.isoformat(), boards=len(files), jobs=selected)


if __name__ == "__main__":
    catalog = select(Path(sys.argv[1]))
    rows = catalog["jobs"]
    print(catalog["start"], catalog["end"], len(rows), len(set(j["company"] for j in rows)))
    print(Counter(j["family"] for j in rows), Counter(j["level"] for j in rows))
    if len(rows) != 500:
        raise ValueError("Insufficient distinct roles. Preserve the prior snapshot.")
    Path(sys.argv[2]).write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")

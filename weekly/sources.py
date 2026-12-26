"""Public employer sources. Frozen quota inputs and weekly selection share these filters."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
import time
import httpx


def smart(board, since):
    rows = []
    for page in range(8):
        time.sleep(.5)
        resp = httpx.get(f"https://api.smartrecruiters.com/v1/companies/{board}/postings",
                         params={"limit":100, "offset":page*100}, timeout=25)
        resp.raise_for_status()
        data = resp.json()
        batch = data["content"]
        rows.extend(r for r in batch if r.get("releasedDate") and str(r.get("visibility")).upper()=="PUBLIC")
        if (not batch or (page+1)*100 >= data["totalFound"] or
                all(r.get("releasedDate", "") < since.isoformat()[:10] for r in batch)):
            break
    return rows


HERE = Path(__file__).parent
CODES = ("US", "GB", "DE", "CA", "SG", "AU")
PLACES = {
    "GB": "United Kingdom|UK|England|London|Manchester|Bristol|Scotland|Edinburgh|Glasgow|Belfast|Wales|Leeds",
    "DE": "Germany|Deutschland|Berlin|Munich|München|Hamburg|Frankfurt|Cologne|Köln|Stuttgart|Düsseldorf",
    "CA": "Canada|Toronto|Vancouver|Montréal|Montreal|Ottawa|Québec|Quebec|Calgary|Waterloo|Ontario|British Columbia",
    "AU": "Australia|Sydney|Melbourne|Brisbane|Adelaide|Perth|Canberra|New South Wales|Queensland",
    "SG": "Singapore|SG",
    "US": r"United States|U\.?S\.?A?|San Francisco|Seattle|Los Angeles|Boston|New York|Chicago|Austin|Denver|Atlanta|Dallas|San Jose|Bellevue|Houston|Sunnyvale|San Diego|Palo Alto|Washington|Mountain View|Menlo Park|California|Texas|Colorado|Massachusetts|Virginia|Pennsylvania|Florida|Illinois|Miami|Portland|San Mateo|Detroit|Oakland|Redmond|Las Vegas|Nashville|San Diego|Raleigh|Philadelphia|Phoenix|New Jersey|Arizona|Maryland|Utah",
}
STATES = r",\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)\b"


def country(location, explicit=""):
    explicit = str(explicit or "").strip().upper()
    if explicit in CODES:
        return explicit
    value = explicit or location or ""
    if re.search(r"\b(?:India|Hong Kong|China|Japan|France|Spain|Netherlands|Ireland|Mexico|Poland|Portugal|Vietnam|Ontario, CA|London, ON|Vancouver, WA)\b", value, re.I):
        return None
    found = {code for code, names in PLACES.items() if re.search(r"\b(?:"+names+r")\b", value, re.I)}
    if not explicit and re.search(STATES, value):
        found.add("US")
    return next(iter(found)) if len(found) == 1 else None


def technical(title):
    t = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    if re.search(r"\b(propulsion|thermal control systems|structures test|structural test|payload engineering|regulatory reporting|counsel|regulatory affairs|client director|content producer|deal ops|technology audit|security guard|intern|internship|talent community|open application|sales manager|recruiter|account executive|talent pool|security guard|physical security|electrical|mechanical|construction|civil engineer|account manager|design intern|general application|future opportunities)\b", t):
        return False
    return bool(re.search(r"\b(data engineering|ai engineering|ml engineering|analytics engineering|security engineering|it automation|high performance systems|helpdesk|deskside support|computer systems|technology systems|engineering manager.*(?:ai|model|data|platform|product)|engineer.*(?:ai product|inference|deep learning|robotics|autonomy|algorithm|data in)|information systems|network engineering|asic validation|ai tooling|applied ai|ai architect|ai applications|ai operations|ai developer|applied ml|generative ai|algorithm engineer|ml infrastructure|ml platform|machine intelligence|ml scientist|application security|security operations|security automation|security researcher|cloud security|information security|automation engineer|technical services engineer|help desk|support engineer|systems integration|systems analyst|it systems|it specialist|devops engineer|solution consultant|programmer analyst|hpc|computer scientist|data operations|analytic engineer|data visualization|product analyst|product analytics|analytics analyst|sql|business systems|bi engineer|network administrator|software|developer|programmer|backend|back end|full stack|fullstack|front end|frontend|mobile engineer|ios engineer|android engineer|sde|swe|test engineer|qa engineer|systems engineer|site reliability|devops|sre|cloud|infrastructure engineer|database|data engineer|analytics engineer|data scientist|data science|data analyst|data architect|data platform|data analytics|data infrastructure|data governance|etl|business intelligence|machine learning|deep learning|applied scientist|mlops|ml engineer|artificial intelligence|ai engineer|llm|ai research|ai platform|research engineer|research scientist|computer vision|cyber security|cybersecurity|security engineer|security analyst|security architect|threat detection|network engineer|systems administrator|solutions architect|solution architect|solution engineer|solutions engineer|technical support engineer|systems analyst|it engineer|it support|platform engineer|production engineer|embedded engineer|firmware|quantitative developer|quantitative researcher|product engineer|forward deployed engineer|devsecops)\b", t))


def fetch(source, board, start):
    if source == "smart":
        return smart(board, start)
    url = (f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs" if source == "greenhouse"
           else f"https://api.ashbyhq.com/posting-api/job-board/{board}")
    time.sleep(.4)
    res = httpx.get(url, timeout=30)
    res.raise_for_status()
    return res.json()["jobs"]


def clean(value):
    return " ".join((value or "").split())


def normalize(source, board, raw):
    if source == "greenhouse":
        uid, title = str(raw["id"]), raw["title"]
        firm = raw.get("company") or raw.get("company_name") or board
        url = raw.get("url") or raw["absolute_url"]
        date = raw.get("published") or raw.get("first_published")
        loc = raw.get("location") or ""
        loc = loc.get("name") if isinstance(loc, dict) else loc
        code = country(loc)
        text = ""
    elif source == "ash":
        if not raw["isListed"]:
            return
        uid, title, date = raw["id"], raw["title"], raw["publishedAt"]
        firm, loc, url = board, raw["location"], raw["jobUrl"]
        code = country(loc, ((raw.get("address") or {}).get("postalAddress") or {}).get("addressCountry"))
        text = raw.get("descriptionPlain") or ""
    else:
        uid, title, date = raw["id"], raw["name"], raw["releasedDate"]
        firm = raw["company"]["name"]
        loc = raw["location"].get("fullLocation") or raw["location"].get("country")
        code = country(loc, raw["location"].get("country"))
        url = f"https://jobs.smartrecruiters.com/{board}/{uid}"
        text = ""
    if not code or not date or not loc or not technical(title) or not re.fullmatch(r"[\w-]+", uid):
        return
    link = urlsplit(url)
    if link.scheme != "https" or not link.hostname or link.username or link.password or uid not in url:
        return
    if re.search(r"(?:token|secret|password|api.key|email)=|@", url, re.I):
        return
    when = datetime.fromisoformat(date.replace("Z","+00:00"))
    if when.tzinfo is None:
        return
    return dict(source=source, board=board, id=uid, company=clean(firm), title=clean(title),
                location=clean(loc), country=code, url=url, date=when.astimezone(timezone.utc).isoformat(),
                body=text)


def distinct(rows, start, end):
    seen = set()
    for r in sorted(rows, key=lambda j:(j["date"], j["id"]), reverse=True):
        if not start < datetime.fromisoformat(r["date"]) <= end:
            continue
        norm = lambda s: re.sub(r"\W+", "", s.casefold())
        keys = {("url",r["url"]), ("id",r["source"],r["id"]),
                ("title",norm(r["company"]),norm(r["title"]),r["country"],norm(r["location"]))}
        if not keys & seen:
            seen.update(keys)
            yield r


def allocate(counts):
    """Largest remainders with stable ties. Run once on the calibration inventory."""
    total = sum(counts[c] for c in CODES)
    quotas = {c:300*counts[c]//total for c in CODES}
    for c in sorted(CODES, key=lambda c:-(300*counts[c] % total))[:300-sum(quotas.values())]:
        quotas[c] += 1
    if min(quotas.values()) < 1:
        raise ValueError("Missing market coverage")
    return quotas


def read_boards(cache, start, end):
    entries, boards = [], {}
    for source, folder in cache.items():
        boards[source] = []
        for file in sorted(Path(folder).glob("*.json")):
            raw = json.loads(file.read_text())
            if source == "greenhouse":
                raw = raw["jobs"]
            if not raw:
                continue
            candidates = [j for item in raw if (j:=normalize(source,file.stem,item))]
            if candidates:
                boards[source].append(file.stem)
                entries.extend(candidates)
    return list(distinct(entries,start,end)), boards


def detail(row):
    item = row.copy()
    b, uid = item["board"], item["id"]
    if item["source"] != "ash":
        url = (f"https://boards-api.greenhouse.io/v1/boards/{b}/jobs/{uid}"
               if item["source"] == "greenhouse" else
               f"https://api.smartrecruiters.com/v1/companies/{b}/postings/{uid}")
        time.sleep(.35)
        response = httpx.get(url, timeout=25)
        response.raise_for_status()
        raw = response.json()
        if str(raw["id"]) != uid:
            return
        if item["source"] == "smart":
            if not raw.get("active") or raw["visibility"] != "PUBLIC":
                return
            sections = raw["jobAd"]["sections"]
            body = "\n".join(k+"\n"+(sections.get(k) or {}).get("text", "") for k in
                             ("qualifications","jobDescription"))
        else:
            if raw["absolute_url"] != item["url"] or clean(raw["title"]) != item["title"]:
                return
            body = unescape(raw.get("content") or "")
        item["body"] = unescape(re.sub(r"<[^>]{1,1000}>", "\n", body))
    if len(item["body"].strip()) >= 80:
        return item


def collect(config, end, cache=None):
    start = end-timedelta(days=7)
    missing = []
    def board_jobs(pair):
        s, b = pair
        try:
            if cache:
                raw = json.loads((Path(cache[s])/(b+".json")).read_text())
                if s == "greenhouse":
                    raw = raw["jobs"]
            else:
                raw = fetch(s,b,start)
            return [r for entry in raw if (r:=normalize(s,b,entry))]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError, AttributeError):
            missing.append(pair)
            return []
    def details(row):
        try:
            return detail(row)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return None
    quotas = config["quotas"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = pool.map(board_jobs, [(s,b) for s,boards in config["boards"].items() for b in boards])
        rows = list(distinct((r for batch in batches for r in batch),start,end))
        selected, seen, counts = [], set(), Counter()
        choices = {c:iter([r for r in rows if r["country"] == c]) for c in CODES}
        while True:
            needed = [row for c in CODES for _ in range(quotas[c]-counts[c])
                      if (row:=next(choices[c],None))]
            if not needed:
                break
            for row in pool.map(details,needed):
                if not row:
                    continue
                text = clean(row["body"]).casefold()
                if text in seen:
                    continue
                seen.add(text)
                selected.append(row)
                counts[row["country"]] += 1
    return selected, len(missing)

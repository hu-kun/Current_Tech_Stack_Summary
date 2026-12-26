"""Download public job metadata for local processing. No credentials or descriptions."""
import concurrent.futures
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import httpx

def fetch(token):
    target = Path(sys.argv[1]) / (token + '.json')
    if target.exists():
        return
    try:
        time.sleep(0.35)
        response = httpx.get(f'https://boards-api.greenhouse.io/v1/boards/{token}/jobs',
                             timeout=30, headers={'User-Agent':'skill-lab/1.0 (public listings)'})
        response.raise_for_status()
        payload = response.json()['jobs']
        records = [dict(id=j['id'], internal=j.get('internal_job_id'), title=j['title'],
                        company=j.get('company_name'), url=j['absolute_url'],
                        location=(j.get('location') or {}).get('name'),
                        published=j.get('first_published')) for j in payload]
        data = dict(board=token, observed=datetime.now(timezone.utc).isoformat(), jobs=records)
        target.write_text(json.dumps(data))
        print(token, len(records), sum(bool(j['published']) for j in records), flush=True)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        print(token, 'skipped', getattr(getattr(e,'response',None),'status_code',type(e).__name__),flush=True)

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, dict.fromkeys(sys.argv[2:])))

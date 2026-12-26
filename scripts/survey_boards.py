"""Create a local shortlist for fact review. Keep the output outside the repository."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from techstack.greenhouse import GREENHOUSE_BASE_URL, DEFAULT_USER_AGENT, normalize_job
from techstack.snapshots import role_membership, resolve_scope, scope_location_match


def survey(directory, boards):
    scope = resolve_scope('us_de_ai')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with httpx.Client(base_url=GREENHOUSE_BASE_URL, timeout=40,
                      headers={'User-Agent': DEFAULT_USER_AGENT}) as client:
        for board in boards:
            time.sleep(.5)
            try:
                response = client.get(f'/v1/boards/{board}/jobs', params={'content':'true'})
                response.raise_for_status()
                rows = response.json()['jobs']
                observed = datetime.now(timezone.utc).isoformat()
                matches = []
                for row in rows:
                    if not role_membership(row.get('title')).cohorts:
                        continue
                    job = normalize_job(row, board_token=board)
                    if not scope_location_match(job.location, scope)[0]:
                        continue
                    matches.append(dict(id=job.source_posting_id, title=job.title,
                                        location=job.location, url=job.url,
                                        publication=row.get('first_published'), updated=row.get('updated_at'),
                                        internal_id=row.get('internal_job_id'),
                                        source_hash=job.description_hash, text=job.description_text))
                data = dict(board=board, observed=observed, total=len(rows), jobs=matches)
                with (directory / f'{board}.json').open('x') as out:
                    json.dump(data, out, indent=2)
                print(board, len(rows), len(matches), flush=True)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                print(board, 'skipped', type(exc).__name__, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('boards', nargs='+')
    args = parser.parse_args()
    if not all(b.isalnum() for b in args.boards):
        parser.error('use alphanumeric Greenhouse board tokens')
    survey(args.directory, args.boards)

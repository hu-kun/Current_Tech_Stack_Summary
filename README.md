# Skill Lab · US engineering jobs

[Open the app](https://skill-lab-demo.onrender.com/) · [Browse 500 US tech jobs](https://skill-lab-demo.onrender.com/recent) · [View 16 comparison jobs](https://skill-lab-demo.onrender.com/jobs) · [Compare skills](https://skill-lab-demo.onrender.com/compare)

## Recent postings

The December 26, 2026 catalog contains 500 public postings at 111 employers. The rolling window uses the first publication timestamp from Greenhouse, strictly after the start through the first board observation in UTC. The public JSON records both publication and verification times. Each listing appeared in two board responses with the same ID, title, employer, location, link and publication timestamp. A listing may close afterwards.

Selection requires a US location and a technical title. The script prioritizes data, AI and analytics roles, then earlier career title markers within each group. It caps each employer at 20 jobs and removes repeated IDs, links, internal jobs and normalized titles at a company. This selection cannot measure market share. Some roles include other countries. The title categories are heuristics. We label technology mentions and the first detected numeric years-of-experience phrase. The 1–3 year filter excludes senior title markers. Employers may require additional experience or restrict eligibility.

Use `/recent`, `/api/recent` or `/recent.csv`. Each accepts an optional `?day=YYYY-MM-DD` for an included snapshot. The broader catalog is separate from skill comparison.

## Comparison sample

The comparison covers **16 US postings at nine employers**, observed on **December 26, 2026 UTC** through the [Greenhouse Job Board API](https://developers.greenhouse.io/job-board.html). We selected eight data engineering and eight AI engineering jobs for comparison. This is a dated, nonrandom sample across experience levels. It cannot measure national demand, trends, personal eligibility or interview probabilities. Follow the source links to check for edits and closures.

The survey found 27 matching titles and locations among 11,394 listings from 31 responding boards. Five more board requests failed and were excluded. We chose a balanced subset with explicit technical qualifications and at most two jobs per employer. We deduplicated the selection by posting ID, employer and internal job ID, and source description hash.

An AI assistant selected technical skills from the qualifications in each posting. These labels are partial and have no independent human validation. The [facts](config/us_positions.json) include original URLs, timestamps, hashes of Greenhouse content, and one-based line references into the source normalized by `techstack.greenhouse.normalize_job`. Raw descriptions are excluded. Public search indexes generated summaries. API evidence offsets refer to those summaries.

Counts include alternatives in required groups. A posting with Python or TypeScript contributes to both counts. In Compare, one option satisfies that group and all required groups must be satisfied. Preferred skills and numeric years are outside the coverage score. An unspecified numeric minimum does not imply zero experience.

The [replay](https://skill-lab-demo.onrender.com/replay) and [four-job example](https://skill-lab-demo.onrender.com/compare?mode=sample) use separate synthetic fixtures.

## Run and check

```sh
docker build -f Dockerfile.render -t skill-lab-us .
docker run --rm -d -p 127.0.0.1:10000:10000 skill-lab-us
# Once /healthz responds
python3 scripts/check_positions.py http://127.0.0.1:10000
```

Each boot creates a fresh PostgreSQL database on a private Unix socket. The loader validates the manifest, builds the snapshot, indexes summaries with a local hashing embedder and starts FastAPI in read-only mode. Reboots preserve the original observation dates. This release uses no remote model calls, personal profiles or persistent database. Please enter skill names only.

## Refresh the 500 jobs

Use a fresh directory per run and keep the raw responses local. Start from the release branch with its dependencies installed.

```sh
work=$(mktemp -d)
PYTHONPATH=src python scripts/fetch_recent.py "$work" $(cat config/recent_boards.txt)
PYTHONPATH=src python scripts/select_recent.py "$work" "$work/shortlist.data"
PYTHONPATH=src python scripts/enrich_recent.py "$work" "$work/shortlist.data" config/recent
```

Keep previous snapshots. Review dates, locations, board failures and public links before adding the new dated file. If either check fails, preserve the existing deployment. Run the container checks for every release. The site reads approved files without fetching job descriptions at request time.

## Refresh the comparison sample

This snapshot does not update automatically. To review the nine included employers again, run the following from the repository root with the project dependencies installed. Keep the temporary survey directory private because it contains source text.

```sh
work=$(mktemp -d)
PYTHONPATH=src python scripts/survey_boards.py "$work" anthropic sofi waymo brex discord figma spacex coinbase databricks
```

Review the shortlist against the employer postings. Recheck the qualification groups, years, source hashes and lines whenever text changes. Update the facts and vocabulary and adjust release checks for the new sample. Run the container and HTTPS checks before and after the manual Render deployment. Automatic deployments are disabled. The prior synthetic Docker check remains available on the `ci/skill-lab-smoke` branch.

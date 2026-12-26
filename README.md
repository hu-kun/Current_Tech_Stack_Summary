# Skill Lab · US engineering jobs

[Open the app](https://skill-lab-demo.onrender.com/) · [Browse the jobs](https://skill-lab-demo.onrender.com/jobs) · [Compare skills](https://skill-lab-demo.onrender.com/compare)

## What the data means

This release covers **16 US postings at nine employers**, observed on **December 26, 2026 UTC** through the [Greenhouse Job Board API](https://developers.greenhouse.io/job-board.html). We selected eight data engineering and eight AI engineering jobs for comparison. This is a dated, nonrandom sample across experience levels. It cannot measure national demand, trends, personal eligibility or interview probabilities. Follow the source links to check for edits and closures.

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

## Refresh process

This snapshot does not update automatically. To review the nine included employers again, run the following from the repository root with the project dependencies installed. Keep the temporary survey directory private because it contains source text.

```sh
work=$(mktemp -d)
PYTHONPATH=src python scripts/survey_boards.py "$work" anthropic sofi waymo brex discord figma spacex coinbase databricks
```

Review the shortlist against the employer postings. Recheck the qualification groups, years, source hashes and lines whenever text changes. Update the facts and vocabulary and adjust release checks for the new sample. Run the container and HTTPS checks before and after the manual Render deployment. Automatic deployments are disabled. The prior synthetic Docker check remains available on the `ci/skill-lab-smoke` branch.

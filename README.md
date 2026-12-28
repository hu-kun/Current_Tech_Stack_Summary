# Skill Lab · Engineering jobs across six countries

[Open the app](https://skill-lab-demo.onrender.com/) · [Browse job postings](https://skill-lab-demo.onrender.com/openings) · [View 16 comparison jobs](https://skill-lab-demo.onrender.com/jobs) · [Compare skills](https://skill-lab-demo.onrender.com/compare)

[Model evaluation](https://skill-lab-demo.onrender.com/analysis) · [Weekly six-country feed](https://skill-lab-demo.onrender.com/weekly)

## Weekly updates

The [weekly scheduler on main](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/main/weekly) collects public openings each Sunday at 06:00 Beijing time. It keeps a dated archive on the weekly-data branch. It makes budgeted calls to DeepSeek for tracked mentions. This Docker service holds no model credentials. Every 15 minutes while awake and on startup, the sync worker checks the fixed public URL, validates the latest snapshot and inserts it into a dedicated PostgreSQL table keyed by cutoff. Repeated imports have no effect. A failed fetch preserves existing rows. On restart it restores the latest batch first and then checks the dated archive for missing weeks. Read-only routes serve /weekly, /api/weekly and /api/weekly/demand.

### Skill demand

[Trends](https://skill-lab-demo.onrender.com/trends) ranks 39 tools. [Compare](https://skill-lab-demo.onrender.com/compare?country=US&job_type=data-engineering&skill=Python&against=SQL) shows two tools, their overlap and the underlying postings. Both pages filter by country, title-based job family, week and required or preferred labels. The homepage opens Trends. Full sample combines up to 12 weeks through the latest release. Latest weekly run follows the newest weekly collection. Choosing a specific weekly run pins the date. The [learning plan](https://skill-lab-demo.onrender.com/compare) ranks individual skills and pairs using the same filtered jobs. Add a comma-separated list or choose from 39 technologies. The page holds selections in memory across filter changes and clears them on reload. Only public filter choices go to the server.

A match covers all skills labeled required in a posting. The planner excludes jobs with no tracked requirements. Each option adds the postings for which it covers the full remaining gap. A pair must outperform each member alone. Ties favor more individual missing requirements covered, then alphabetical order. The planner counts every required label even when an employer accepts alternatives. Experience and work authorization are outside this estimate. The demand tab retains the original skill-by-skill charts. Run `node scripts/test_skill_plan.mjs` to check the browser scoring logic.

Each tool counts once per posting. The denominator includes jobs without tracked terms and excludes incomplete or failed classifications. The charts use posting dates. A partial first week stays in the total and daily chart but is omitted from the weekly plot. Change is the difference in percentage points from the previous calendar week. Missing snapshots and empty samples have no measured share. Country quotas and the mix of employers limit how far these results generalize.

The dashboard and /api/demand include the 500-job MiniLM baseline when its posting dates fall in the selected window. Deduplication uses provider and posting ID or exact URL, with the newest complete weekly label taking precedence. Different job IDs can represent similar roles. The first merged release had 731 distinct postings after 68 overlaps. The chart marks when sampling expanded beyond the US. Country coverage, employer mix and model differences affect the trend. Use /api/weekly/demand or ?week=latest for weekly collection data alone.

The [16-job simulator](https://skill-lab-demo.onrender.com/compare?mode=study) and [study overview](https://skill-lab-demo.onrender.com/?mode=study) remain under Research.

## MiniLM study

The separate December 26 US study uses 500 frozen descriptions and 39 technology names. We find candidate spans, encode masked contexts with a pinned MiniLM ONNX encoder, add section and phrase features and train a multinomial logistic classifier offline. A score below 0.50 or a gap below 0.12 between the two highest scores produces an uncertain result. Scores are uncalibrated. A choice cue only indicates that a line contains wording such as “or”. It does not resolve the logic of a complete qualification.

The provisional study uses 30 training and 20 evaluation jobs, disjoint by employer and source fingerprint, with seven job families and no posting from the earlier comparison sample. The assistant assigned 160 evaluation mention labels before model inference. It also built the classifier. The scores measure agreement on candidate tools, so they omit any missed concepts or tools outside the list. They do not establish independent human accuracy. See /api/analysis for results, confusion counts, fingerprints, normalized source line numbers and Unicode offsets. Private text, review packets, annotations, model cache and disagreements stay outside the repository.

### Repeat offline

Use the project dependencies plus onnxruntime 1.23.2 and tokenizers 0.22.1. The encoder revision, artifact paths and expected hashes are in scripts/context_model.py. Download the tokenizer and quantized ONNX file from the pinned [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) into the private model directory using their base filenames.

```sh
export PYTHONPATH=src
private=$(mktemp -d)
catalog=config/recent/2026-12-26.json
python scripts/freeze_jobs.py "$catalog" "$private/docs"
python scripts/analyze_jobs.py packet "$catalog" "$private"
# Supply the reviewed labels and pinned encoder files under the private directory.
python scripts/analyze_jobs.py build "$catalog" "$private" "$private/output.json"
python -m unittest discover -s scripts -p test_analysis.py
```

A new fetch can fail or produce new fingerprints if postings close or change. Reuse the private frozen documents to reproduce the original experiment. For a fresh review, each blind JSONL contains source lines without predicted labels. Store labels.json with a records map indexed by string posting ID, each containing digest, split (train or test) and labels. Each entry in labels has skill, start, end and kind in source order, aligned with context_model.mentions. Kinds include required, preferred, duty, example and other. Check missing candidates separately. Reviewers must keep test labels out of model selection. Compare a candidate result against the pinned catalog before release.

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

Each boot creates a fresh PostgreSQL database on a private Unix socket. The loader validates the manifest, builds the snapshot, indexes summaries with a local hashing embedder and starts FastAPI in read-only mode. Reboots preserve the original observation dates. The web process uses no remote model calls or personal profiles. Git stores the weekly archive. Please enter skill names only.

## Refresh the dated US study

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

# Skill Lab

**Which skill would help you meet the requirements of more jobs?** Skill Lab compares the tools you already know with the requirements in public tech job postings. Choose a country and job type to see which skills are in demand, how that demand changes over time, and which postings you could cover by learning one or two more tools.

[**Open Skill Lab on Render**](https://skill-lab-demo.onrender.com/) · [Build a learning plan](https://skill-lab-demo.onrender.com/compare) · [Browse jobs](https://skill-lab-demo.onrender.com/openings) · [Review the model evaluation](https://skill-lab-demo.onrender.com/analysis)

[![Skill Lab trends dashboard with a weekly Python chart, a ranking of 39 skills, and breakdowns by job type and co-occurring skills](docs/skill-lab-trends.png)](https://skill-lab-demo.onrender.com/trends)

*Dashboard snapshot from December 27, 2026. The live sample changes with each weekly release.*

## Try it with Python and SQL

1. Open the [US data engineering learning plan](https://skill-lab-demo.onrender.com/compare?country=US&job_type=data-engineering). Add `Python, SQL` under **Your current skills**.
2. Compare **One skill** and **Two skills**. Select a recommendation to see the individual postings it adds and the requirements you were missing.
3. Switch to [Compare skill demand](https://skill-lab-demo.onrender.com/compare?country=US&job_type=data-engineering&skill=Python&against=SQL) to see how often employers list Python and SQL together. Change the country or job type to compare a different sample.

Your skill list stays in the browser tab. Changing filters keeps it, and reloading clears it. The public app needs no account or API key. If the service is waking up, allow a moment for the latest snapshot to load.

### How recommendations work

For each job, the planner subtracts your skills from its set of tracked requirements. A new skill earns one match only when it closes the entire remaining gap. A pair earns credit for jobs missing either skill alone or both together. Each job counts once.

In the December 27 sample, 27 of 32 US data engineering postings had at least one tracked requirement. With Python and SQL selected, the planner produced these results.

| Skills added | Additional matches | Total covered |
| --- | ---: | ---: |
| None | 0 | 5 of 27 |
| dbt | 2 | 7 of 27 |
| Airflow and Spark | 3 | 8 of 27 |

Seven pairs tied at three additional matches. The planner used how often each skill appeared in the remaining gaps to break the tie. [Read the scoring function](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/src/techstack/templates/_skill_score.html) or [inspect its tests](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/scripts/test_skill_plan.mjs).

A match covers the tracked tools only. A posting may list alternatives, ask for specific experience or impose other qualifications. Check the linked job description before applying.

## Data pipeline

| Stage | Implementation |
| --- | --- |
| Collect | [GitHub Actions](.github/workflows/weekly-jobs.yml) runs Sundays at 06:00 Beijing time. The [collector](weekly/sources.py) reads public Greenhouse, Ashby and SmartRecruiters boards for the preceding seven days and removes duplicates. |
| Classify | [Python and DeepSeek](weekly/run.py) classify short excerpts around 39 tracked skills as required, preferred, duties, examples, other or uncertain. The workflow reserves a weekly spending slot and checks a US$1 application budget before each request. |
| Publish | Validated job metadata and labels go to a [dated archive](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/weekly-data/archive). Full descriptions, private review files and API credentials stay out of the public feed. |
| Serve | The [Docker app](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/demo/render) imports releases into PostgreSQL by cutoff. FastAPI and Jinja serve filtered reports. JavaScript renders charts and scores skill choices in the browser. |

The weekly target is **300 postings**. A [fixed allocation](weekly/plan.json) from an initial sample of 322 postings assigns 232 places to the US, 20 to the UK, 11 to Germany, 20 to Canada, 10 to Singapore and 7 to Australia. A country can finish below target. The sample reflects selected employers and the fixed allocation limits what country comparisons can tell us about the wider market.

### Reading the charts

- **Full sample** combines up to 12 weeks of releases with a 500-posting US study when their dates overlap the reporting window. The [merge logic](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/src/techstack/demand.py) prefers complete weekly records and resolves overlaps by provider ID or exact URL. On December 27, 500 study postings plus 299 weekly postings minus 68 overlaps yielded 731 distinct postings.
- **Skill demand** is the share of eligible filtered postings that list a skill under the selected label. A job with no tracked terms stays in the denominator. Failed or partial classifications are excluded. The planner separately requires at least one tracked required skill to score a job.
- **Weekly changes** can reflect employer mix, country coverage, reposts or a change in extraction method. Use the [weekly feed](https://skill-lab-demo.onrender.com/weekly) to inspect a release. Job families are inferred from titles.

## Model evaluation

The [offline US study](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/scripts/context_model.py) combines frozen MiniLM embeddings with section and phrase features. A five-class logistic regression implemented in NumPy classifies each mention and abstains when confidence is low.

The study used 30 training jobs and 20 held-out jobs with 160 candidate mentions. The [evaluation](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/scripts/analyze_jobs.py) counts distinct job–skill pairs labeled as required.

| Method | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Keyword baseline | 0.516 | 0.942 | 0.667 |
| MiniLM and logistic regression | 0.833 | 0.962 | 0.893 |

The same AI assistant developed the classifier and supplied provisional reference labels before inference. These scores measure agreement on detected candidates. Independent human review, missed tools and the weekly DeepSeek model require separate evaluation.

## Run the public app locally

With Git and Docker installed, clone the web branch into a new directory and start the container.

```bash
git clone --branch demo/render --single-branch https://github.com/hu-kun/Current_Tech_Stack_Summary.git skill-lab
cd skill-lab
docker build -f Dockerfile.render -t skill-lab .
docker run --rm -p 127.0.0.1:10000:10000 skill-lab
```

Open [localhost:10000](http://127.0.0.1:10000/). The container starts its own temporary PostgreSQL database and downloads public snapshots from GitHub. It needs network access for the feed. Stopping the container discards the local database. The next start rebuilds it from published data.

## Repository guide

| Branch | What to open |
| --- | --- |
| [main](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/main) | [Weekly scheduler and recovery guide](weekly/README.md) · [Original local CLI and research portal](LOCAL_DEVELOPMENT.md) |
| [demo/render](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/demo/render) | [Web application](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/demo/render/src/techstack) · [Deployment configuration](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/render.yaml) · [Study methodology](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/README.md) |
| [weekly-data](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/weekly-data) | [Latest release](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/weekly-data/latest.json) · [Historical snapshots](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/weekly-data/archive) |

**Public JSON** · [Combined demand](https://skill-lab-demo.onrender.com/api/demand) · [Weekly demand](https://skill-lab-demo.onrender.com/api/weekly/demand) · [US evaluation](https://skill-lab-demo.onrender.com/api/analysis)

© 2026 Kun Hu

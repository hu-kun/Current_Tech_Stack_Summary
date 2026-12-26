# Skill Lab

Which job requirements would you cover by learning two more skills? Try a fixed example across five fictional data engineering and AI engineering jobs, then inspect the requirement groups that changed. The figures describe the fixture only. They cannot establish market demand or interview odds.

## Try it

1. On the home page, click **Run the example**. Python and SQL cover three postings. Adding Docker and RAG covers all five. Open the two changed jobs to inspect the underlying requirements.
2. On `/compare`, change the skills or use **Find balanced pair**. A separate four-job acceptance fixture is available at `/compare?mode=sample`.
3. Visit `/replay` to inspect extraction errors against fixed synthetic labels. The blind review page hides predictions. No live model requests or independent human evaluation are implied.

## How it works

FastAPI renders the comparison with Jinja. PostgreSQL stores versioned job descriptions, extracted claims and a published snapshot. The comparison evaluates required skill groups and counts each qualifying job once across cohorts. Preferred skills are shown separately. The replay uses saved predictions. Search uses a local hashing backend.

## Run the cloud image locally

```sh
docker build -f Dockerfile.render -t skill-lab-demo .
docker run --rm -p 127.0.0.1:10000:10000 skill-lab-demo
```

Open [the app](http://127.0.0.1:10000/) when [the health check](http://127.0.0.1:10000/healthz) returns OK. The container initializes PostgreSQL on a private Unix socket, applies migrations and seeds the fixture on every start. Its contents are disposable. Do not use this image for persistent data. The app keeps profile inputs in the current request and disables Uvicorn access logs. Please enter skill names only.

## Deployment

The `demo/render` branch is an isolated release based on the synthetic container check. Use a free Render Docker web service with `Dockerfile.render`, health check `/healthz` and automatic deployments disabled. The service can take about a minute to wake after inactivity. No database add-on, API key, real job feed or profile file is needed. The separate two-container smoke test runs with `bash scripts/ci_smoke.sh`.

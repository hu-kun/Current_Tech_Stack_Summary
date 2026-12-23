# Operating instructions

This runbook covers running the portal locally, refreshing the data on a schedule,
and deploying the app and PostgreSQL database. Live DeepSeek calls are optional and
never part of the scheduled refresh.

## Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `TECHSTACK_DATABASE_URL` | SQLAlchemy PostgreSQL URL (psycopg v3) | `postgresql+psycopg://techstack:techstack@localhost:5432/techstack` |
| `TECHSTACK_CONFIG` | Board configuration YAML | `config/boards.yaml` |
| `DEEPSEEK_API_KEY` | Extraction (`techstack extract`) and optional answer summaries (`techstack ask --llm`) | unset — no API calls are made |
| `TECHSTACK_EMBEDDING_BACKEND` | `hashing` (no download) or `sentence-transformers` | `hashing` |
| `TECHSTACK_EMBEDDING_MODEL` | Embedding model name | `local-hash-384-v1` (hashing) or `BAAI/bge-small-en-v1.5` (sentence-transformers) |
| `TECHSTACK_PROFILE` | Local learning profile YAML | `.techstack/profile.yaml` |
| `PORT` | Port for the container's uvicorn process | `8000` |

`.env` is read automatically by the CLI (python-dotenv). Never commit `.env` or the profile file.

## Local workflow

```bash
cp .env.example .env
docker compose up -d db          # PostgreSQL 16 with pgvector
uv sync                          # main + dev dependencies
uv run alembic upgrade head
uv run techstack collect         # fetch configured boards
uv run techstack duplicates detect
uv run techstack embed           # local passage embeddings (no DeepSeek)
uv run techstack skills
uv run techstack learning --skills "Python, SQL" --role "AI Engineer" --years 3
uv run techstack search "RAG pipelines"
uv run techstack ask "How many postings require Python?"
uv run techstack serve --host 127.0.0.1 --port 8000
```

`techstack extract` is a separate, paid step that requires `DEEPSEEK_API_KEY`; see the
extraction section of the README. Nothing else calls DeepSeek unless `--llm` is passed to
`ask` (the portal checkbox does the same and falls back to the evidence-based answer when no
key is configured).

The local learning profile is stored at `.techstack/profile.yaml` (git-ignored):

```bash
uv run techstack profile set --skills "Python, SQL, Docker" --role "AI Engineer" --years 3
uv run techstack profile show
```

The portal reads the profile only to prefill the learning form. Visitor skill lists are
used for the current request and are never saved.

## Embedding model choice

The default `hashing` backend is deterministic and dependency-free, which keeps semantic
search usable before a pretrained model is chosen. For better semantic recall, install the
optional extra and benchmark on a small sample before committing to a model:

```bash
uv pip install -e ".[embeddings]"
export TECHSTACK_EMBEDDING_BACKEND=sentence-transformers
export TECHSTACK_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5   # 384-dim, CPU-friendly
time uv run techstack embed --limit 20 --dry-run           # plan
time uv run techstack embed --limit 20                     # measure on a small sample
```

Check available GPU capacity, available memory, and runtime before choosing a larger model.
Embeddings are stored per `(description_hash, passage_index, embedding_model)`, so switching
models does not delete the previous model's vectors; run `techstack embed` with the new model
to index descriptions for it, and pass the same model to `search`/`ask`/the portal via
`TECHSTACK_EMBEDDING_MODEL` (or `--embedding-model`). Keep DeepSeek text generation separate:
the embedding step never calls DeepSeek.

## Local container run

```bash
docker compose build
docker compose up -d db
docker compose run --rm app alembic upgrade head
docker compose run --rm app techstack collect
docker compose run --rm app techstack embed
docker compose up -d app        # http://localhost:8000  (health: /healthz)
```

To include the pretrained embedding backend in the image:

```bash
docker build --build-arg INSTALL_EMBEDDINGS=1 -t techstack-portal .
```

## Scheduled refresh

`techstack refresh` runs, in order:

1. `collect` configured Greenhouse boards (per-board transactions; failures leave prior state intact);
2. `duplicates detect` (scores cross-post candidates without changing review decisions);
3. `embed` pending descriptions with the configured local embedding backend.

It makes **no DeepSeek calls**. Exit codes match `collect`: `0` all boards succeeded,
`2` partial success, `1` failed.

Local cron example (daily at 06:15):

```cron
15 6 * * * cd /path/to/Current_Tech_Stack_Summary && uv run techstack refresh >> /var/log/techstack-refresh.log 2>&1
```

Container cron:

```cron
15 6 * * * cd /srv/techstack && docker compose run --rm app techstack refresh >> /var/log/techstack-refresh.log 2>&1
```

On a cloud scheduler, run the same image/command as a scheduled job (for example a
platform cron job, ECS scheduled task, Cloud Run job, or GitHub Actions workflow with a
repository secret for `TECHSTACK_DATABASE_URL`). Keep `--no-embed` if you do not want the
job to compute embeddings.

Paid extraction is not scheduled by default. When ready, add a separate periodic command
such as `uv run techstack extract --limit 50` with `DEEPSEEK_API_KEY` configured, and
monitor `extraction_failures` and usage/cost.

## Cloud deployment outline

Choose a cloud provider after comparing cost and pgvector support. The app is a single
container and needs only a PostgreSQL 14+ database (use a pgvector-enabled PostgreSQL image
or managed instance so semantic similarity runs in SQL; without pgvector the app falls back
to Python cosine similarity over the same stored vectors).

1. Provision managed PostgreSQL. Note the connection URL; prefer TLS (`sslmode=require`).
   The `compose.yaml` database uses `pgvector/pgvector:pg16`; on managed services enable the
   `vector` extension (the migration enables it best-effort when available).
2. Deploy the `Dockerfile` image (it runs `alembic upgrade head` and then
   `uvicorn techstack.web:app --host 0.0.0.0 --port $PORT`).
3. Set environment variables: `TECHSTACK_DATABASE_URL`, `TECHSTACK_CONFIG`,
   `TECHSTACK_EMBEDDING_BACKEND`, `TECHSTACK_EMBEDDING_MODEL`, and optionally
   `DEEPSEEK_API_KEY`. Do not set a shared `TECHSTACK_PROFILE` on a public deployment.
4. Run a one-time `techstack collect` and `techstack embed` job, then schedule
   `techstack refresh`.
5. Point health checks at `/healthz`. Connect a domain and TLS after the hosted portal
   works.

### Runbook

- **Collection failures:** see the latest run in the portal overview or
  `techstack report`; failed boards keep their previous postings, and failures are listed
  under `board_fetches`. After fixing the cause, rerun `techstack refresh`.
- **New or changed descriptions:** collection stores a new `description_hash`. Run
  `techstack extract` (paid) to extract skills for new descriptions and `techstack embed`
  (local) to index them. Old extraction/embedding rows remain keyed by their hash.
- **Re-index after an embedding model change:** run `techstack embed` with the new
  `TECHSTACK_EMBEDDING_MODEL`; then restart the app so search uses the new model.
- **Duplicate reviews:** `techstack duplicates list` / `review` remain manual and
  non-destructive; decisions are bound to posting snapshots and become `needs_review` when
  a posting changes.
- **Backups:** snapshot the managed database or run `pg_dump` on a schedule. The database
  holds postings, versions, observations, extractions, embeddings, and duplicate reviews.
- **Secrets:** keep `DEEPSEEK_API_KEY` in the platform secret store or `.env` (never in the
  repository). Rotate by updating the secret and restarting the app.
- **Source terms:** the portal shows short excerpts from public job descriptions. Review
  each source board's terms before publishing descriptions or excerpts widely.
- **Evaluation:** `techstack evaluate` (hand labels) and `techstack evaluate-search`
  (retrieval and answer-citation support; `evaluation/search_questions.yaml` has pilot
  assistant-created labels for the default sample — refine them with a human reviewer).

# Current_Tech_Stack_Summary

A web portal that collects public job descriptions, summarizes requested skills, tracks changes over time, and recommends what to learn next. The first release focuses on AI engineering roles in Singapore; role and location filters are configurable.

**Current state:** Milestones 1 and 2 are complete and Milestone 3 is implemented locally. The collection command fetches configured Greenhouse boards into PostgreSQL, stores posting observations and description versions, prints a listing report, flags likely cross-post duplicates for manual review, and an extraction command validates and caches DeepSeek skill extractions with supporting evidence. The local product adds a learning-priority report and local profile, passage embeddings with hybrid keyword/semantic retrieval, a question handler that answers from SQL-backed counts, trends, and retrieved passages with source links, a FastAPI/Jinja2 portal (overview, trends, job search, learning priorities, ask, visitor sample report), a search-quality evaluation harness, and Docker packaging with a scheduled `refresh` command. Hosting, a domain, and the larger hand-labeled evaluation sets are still pending; see [OPERATIONS.md](OPERATIONS.md) for the deployment runbook.

## Project documents

- [Project brief](PROJECT_BRIEF.md) covers the scope, architecture, milestones, evaluation, and cloud launch.
- [Operations](OPERATIONS.md) covers environment variables, embeddings, scheduled refresh, container/cloud deployment, and the runbook.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (or another way to install `pyproject.toml` into a virtual environment)
- PostgreSQL 14+ (the provided `compose.yaml` runs PostgreSQL 16 with pgvector; retrieval also works without pgvector via a Python cosine fallback)

## Quick start

```bash
cp .env.example .env
docker compose up -d db
uv sync
uv run alembic upgrade head
uv run techstack collect
uv run techstack duplicates detect
uv run techstack duplicates review
uv run techstack extract --dry-run       # count pending descriptions without API calls
uv run techstack extract --limit 5      # needs DEEPSEEK_API_KEY in the environment/.env
uv run techstack renormalize-skills --dry-run  # preview applying current skill aliases to cached rows
uv run techstack skills                 # skill frequencies and first-observed trends
uv run techstack evaluate               # compare cached extractions with evaluation/hand_labels.yaml
uv run techstack embed                  # local passage embeddings (no DeepSeek calls)
uv run techstack learning --skills "Python, SQL" --role "AI Engineer" --years 3
uv run techstack search "RAG pipelines"
uv run techstack ask "How many postings require Python?"
uv run techstack serve                  # portal at http://127.0.0.1:8000
uv run techstack report
```

If you do not use `uv`, activate a virtual environment, run `pip install -e .`, and call `alembic` / `techstack` from that environment.

`.env` supplies `TECHSTACK_DATABASE_URL` (default when unset: `postgresql+psycopg://techstack:techstack@localhost:5432/techstack`). `TECHSTACK_CONFIG` selects the board configuration (default: `config/boards.yaml`).

## Example boards

The example configuration in [`config/boards.yaml`](config/boards.yaml) targets AI engineering roles in Singapore. The collector downloads every active posting on each board; the role and location filters are applied in the report so that denominators stay accurate.

Verified live on 2026-12-23 (counts are a point-in-time observation and will change):

| Board token | Company | Why it is included | Postings observed | Matching default report filter |
| --- | --- | --- | ---: | ---: |
| `okx` | OKX | Singapore hub with AI engineering roles (AI agent development, chatbot development, ML/data infrastructure) | 419 | 7 |
| `binance` | Binance | Singapore/Hong Kong listings for AI engineers, LLM data scientists, and search/recommendation algorithm engineers | 234 | 14 |
| `govtech` | GovTech Singapore | Public-sector digital agency hiring software engineers and data scientists for applied AI and its AI Programme | 272 | 10 |
| `databricks` | Databricks | Data and AI platform with Singapore AI/ML solutions architecture and forward-deployed engineering roles | 727 | 1 |
| `anthropic` | Anthropic | AI lab with a Singapore office; local roles are mostly applied-AI and go-to-market | 737 | 1 |
| **Total** | | | **2,389** | **33** |

## Commands

### Collect

```bash
uv run techstack collect                          # all configured boards
uv run techstack collect --board okx              # one configured board (repeatable)
uv run techstack collect --json                   # machine-readable summary
```

Exit codes: `0` all boards succeeded, `2` partial success (some boards failed), `1` failed (no board succeeded or an error occurred). A failed board fetch or save is recorded in `board_fetches` with its error and leaves that board's previously stored postings, versions, and observations untouched.

### Report

```bash
uv run techstack report                           # default filters from config/boards.yaml
uv run techstack report --format json
uv run techstack report --location Singapore --role-regex '(?<![a-z0-9])(ai|ml|llm)(?![a-z0-9])'
uv run techstack report --all-locations --all-roles
uv run techstack report --company Binance --limit 10
uv run techstack report --include-inactive
```

The default report shows:

- Collection coverage: runs recorded, latest run status, per-board last attempt and last success, active/total postings per board, and any board whose latest fetch failed.
- Database totals and the active filter definition.
- Sample size (matching postings), observation period, source-reported date range, counts by company, and raw location distribution.
- A listing table with company, title, location, source first-published and updated dates, first/last observed dates, times observed, and the original URL.

The example `report_defaults` in `config/boards.yaml` filter title by an AI/ML keyword **and** an engineering-role word (`engineer`, `scientist`, `developer`, `architect`, `programmer`) and location by the substring `Singapore`. The role regex is applied with PostgreSQL `~*` (case-insensitive) and validated with Python's `re` module, so use syntax valid in both (lookarounds work; PostgreSQL-only escapes such as `\y` do not). Override it with `--role-regex`, or disable filters with `--all-roles` / `--all-locations`.

### Duplicate candidates

Cross-post detection flags pairs of postings that look like the same role so a person can confirm or reject them. It never confirms or merges a pair automatically.

```bash
uv run techstack duplicates detect                    # score current postings, record new/rescored pairs
uv run techstack duplicates list                     # open candidates: pending or needs re-review (text)
uv run techstack duplicates list --status confirmed  # also: pending, needs_review, rejected, all, open
uv run techstack duplicates list --format json
uv run techstack duplicates confirm 12 --note "same role, two locations"
uv run techstack duplicates reject 13
uv run techstack duplicates review                   # interactive: [c]onfirm / [r]eject / [s]kip / [q]uit
```

A pair is flagged as a candidate when all of these hold:

- **Company:** the postings share the same normalized company name (letters and digits, lowercased). Pairs across different companies are not compared.
- **Normalized title:** token-set Jaccard similarity is at least `0.80` (punctuation and small stopwords are ignored).
- **Location:** token overlap coefficient is at least `0.50`, so overlapping location lists such as "Hong Kong; Singapore" and "Hong Kong; Singapore; Taiwan" match, while unrelated cities do not. Blank locations are not flagged.
- **Description:** 5-word shingle Jaccard similarity is at least `0.60`; empty descriptions are not flagged.

The stored `score` is `0.35 * title + 0.25 * location + 0.40 * description` and is used for ordering the review queue. Thresholds are constants in `src/techstack/duplicates.py`.

Reviewing is non-destructive: `confirm` and `reject` only update the candidate row's status, timestamp, optional note, and the snapshot hashes of both postings at review time. Original postings, versions, observations, and source URLs are never changed or deleted. `duplicates detect` can be re-run after new collections; existing candidates are rescored but keep their review status and note, and pairs that no longer meet the thresholds stay recorded for manual rejection.

**Decisions cover snapshots.** A posting's snapshot is the hash of its title, location, URL, and description hash. If either posting changes after review, the recorded decision no longer applies: the candidate is reported as `needs_review` (previously confirmed or rejected, shown in the default `list`/`review` open queue) and is excluded from confirmed links and counts until a person confirms or rejects it again against the new snapshots. Legacy decisions without recorded snapshots also show as `needs_review`.

**Report scope and sample denominators.** `sample.postings_total` counts every posting matching the location/title/company filters regardless of listing status; `sample.postings_active` and `sample.postings_inactive` split that total. `sample.postings_included` applies the status filter (currently listed postings only unless `--include-inactive` is set) and is the explicit sample denominator for listings, duplicate-sample scoping, `deduplicated_postings_total`, and future skill statistics. The report shows two differently scoped duplicate summaries: `duplicates.database_counts` (text: "database-wide") covers all candidates in the database, while `duplicates.sample.counts`, `duplicates.sample.confirmed_pairs`, and `duplicates.sample.groups` only include candidates where both postings are in the included sample (filters and status filter applied; limit not applied). Per-posting `confirmed_duplicates` links include any effective confirmed counterpart even if it falls outside the sample; the text section labels these as involving listed postings. Confirmed duplicates are annotated with both source URLs, not removed from listings.

**Confirmed groups and counts.** Effective confirmed pairs form undirected groups (chains such as A-B and B-C put A, B, and C in one group; the canonical posting is the earliest first-observed member, lowest ID on ties). For the included sample, `sample.deduplicated_postings_total` collapses each non-conflicted group inside the sample to one posting. A group is **conflicted** when a rejected or needs-review pair links two of its members; conflicted groups are not collapsed and every member is counted separately until resolved. Pending pairs between confirmed members add no contradiction and are ignored for collapsing.

On 2026-12-23 the live 2,389-posting database produced 78 candidate pairs (15 involving Singapore), kept as pending until reviewed; 2 pairs (Binance and GovTech) have both postings inside the default report sample.

### Skill extraction

```bash
uv run techstack extract --dry-run              # pending counts only, no API calls
uv run techstack extract --location Singapore --role-regex '(?<![a-z0-9])(ai|ml|llm)(?![a-z0-9])' --limit 20
uv run techstack extract --company Binance --limit 10
uv run techstack extract --json
uv run techstack extract --model deepseek-v4-pro
uv run techstack extract --extraction-version skills-v4   # re-extract with a new cache key
uv run techstack renormalize-skills --dry-run             # report alias drift without writing
uv run techstack renormalize-skills                       # apply current SKILL_ALIASES to cached rows
```

**Applying alias changes to cached rows.** After changing `SKILL_ALIASES`, run `techstack renormalize-skills` (optionally scoped with `--extraction-version` and `--model`, defaulting to the current version and `deepseek-flash`) to recompute `skill_key`/`skill_name` from each stored `raw_skill` without new DeepSeek calls. It preserves `raw_skill` and evidence, applies the same within-list dedupe and required-wins rule as parsing, reports scanned/updated/duplicate-deleted/preferred-deleted/unchanged counts, and is idempotent. `--dry-run` reports the same counts without writing. It does not change extraction prompts, validation, or the extraction version.

`extract` sends each unique current description that has no cached extraction for the chosen `(extraction_version, model)` to the DeepSeek chat completions API in JSON mode (`DEEPSEEK_API_KEY` must be set; base URL `https://api.deepseek.com`). The default model is `deepseek-flash` (served by DeepSeek-V4.1-Flash-1214 as of the 2026-12-23 API docs); `deepseek-v4-pro` is the other documented model and the legacy `deepseek-chat` name is retired. Requests use non-thinking mode (`thinking: {"type": "disabled"}`), `temperature: 0`, `max_tokens: 4096`, and `response_format: {"type": "json_object"}` with a prompt that contains the word "json", a format example, and rules for short concrete skill names. The current extraction version is `skills-v3`.

**Selecting a sample before a paid run.** By default extraction covers every active posting description. Use `--location` (case-insensitive substring), `--role-regex` (PostgreSQL `~*` title regex), and `--company` (repeatable; matches the company name stored from the board payload, for example `GovTech` rather than the config label `GovTech Singapore`) to scope the target roles/locations, then `--dry-run` to see the counts and `--limit N` to send the first N uncached descriptions. Pending descriptions are processed in description-hash order, so `--limit` takes a deterministic pseudo-random slice of the filtered set. Shared descriptions are sent once. `--include-inactive` includes postings no longer listed.

**Validation.** Every response is parsed as JSON and validated with Pydantic against a strict schema: all five top-level keys (`role`, `seniority`, `experience`, `required_skills`, `preferred_skills`) are required, unknown keys are rejected, and a completely empty result (all unknown, no skills) is rejected and not cached. Missing role, seniority, or experience is stored as unknown (`NULL`), and required and preferred skills are kept separate. Every evidence quote must appear in the posting description (case- and whitespace-insensitive). Each skill must be supported by its own evidence quote: the normalized skill name or a known alias appears as an exact token sequence, or at least 75% of the skill's meaningful tokens occur in the quote (word order ignored, simple word-form prefixes of 5+ characters accepted). Tokenization strips sentence-ending periods but preserves internal/leading dots so names such as `Node.js` and `.NET` still match `Python.`-style sentences. When a skill appears in both lists, **required wins**: it is stored once as required and dropped from preferred. Skill names are normalized through an alias table (for example `retrieval-augmented generation`, `Retrieval Augmented Generation (RAG)` → `RAG`; `Large Language Models` → `LLM`; `k8s` → `Kubernetes`) and deduplicated within each requirement list. The `skills-v3` prompt and validator also tighten skill-name shape: the prompt asks for one to four words grounded in the quote, and the validator filters names longer than five tokens or 36 characters, names starting with requirement wording (`production`, `hands-on`, `open-source`, `large-scale`, `experience`, etc.), names ending in non-skill words (`experience`, `skills`, `projects`, `record`, `education`, `domain`, `environments`, etc.), `and`/`or` compounds, and slash compounds whose parts are not cased technical terms (allowed: `CI/CD`, `PAI/EAS`, `A/B testing`, `LoRA/QLoRA`; filtered: `RAG/memory`, `prompt/context engineering`). Aliases are normalized first (e.g. `continuous integration and delivery`/`CI/CD pipelines` → `CI/CD`; `A/B testing frameworks` → `A/B testing`; `AI/LLM-powered applications` and `LLM application development` → `LLM applications`; `multi-agent system design` → `multi-agent systems`; `troubleshooting techniques` → `Troubleshooting`). Shape-invalid names are **filtered out and reported** in the extraction summary (`skills_rejected`, `rejected_skill_examples`) rather than failing the whole posting; unsupported evidence still fails the extraction and is recorded in `extraction_failures`. Evidence-support token coverage checks both the original quote tokens and alias-expanded tokens (e.g. `large language model` → `llm`).

**Responses, failures, and caching.** Truncated responses (`finish_reason=length`), content-filter or tool-call stops raise clear errors. Blank JSON-mode content and `insufficient_system_resource`/`aborted` stops are retried with backoff; after the last attempt the extraction fails. Successful extractions are cached in `posting_extractions` keyed by `(description_hash, extraction_version, model)` with per-skill rows in `extraction_skills` (canonical key/name, raw model term, `required`/`preferred`, verified evidence quote). Invalid JSON, schema failures, empty results, unsupported skill evidence, API errors, and storage failures are counted and reported and are not cached. Each failed description is recorded in `extraction_failures` (attempt count, last error, timestamps) and **skipped by default on later runs**, so `--limit` runs advance past permanently failing descriptions; pass `--retry-failed` to retry them, and a successful retry clears the failure row. Summaries include `previously_failed`, `skipped_failed`, `retry_failed`, and `recorded_failures`. `extract` exit codes: `0` all requested extractions succeeded or nothing was selected, `2` partial failure, `1` every requested extraction failed. Changing descriptions are picked up automatically because lookups use the current `description_hash`; bump `--extraction-version` when the prompt or schema changes. Migration `0004` refuses to downgrade when multiple models share an extraction for the same description/version rather than deleting those rows.

## Data model and measurement

Tables (see `src/techstack/models.py` and the Alembic migration in `alembic/versions/`):

- `collection_runs` — one row per `collect` invocation: status (`running`, `succeeded`, `partial`, `failed`), timings, board counts, and posting totals.
- `board_fetches` — one row per board per run with HTTP status, counts (fetched, new, changed, unchanged, relisted, no longer listed), skipped malformed jobs, warnings, and error text.
- `job_postings` — current state of each posting, unique on `(source, source_posting_id)`: source, source posting ID, board, company, title, location, URL, description hash and plain text, source-reported dates, first/last observed dates, and whether it is currently listed.
- `posting_versions` — snapshots of description HTML/plain text, title, location, and URL. A new version is stored whenever the description, title, location, or URL changes; reverting to an earlier description creates another version row. `description_hash` is the SHA-256 of the description exactly as received, ready for extraction caching.
- `posting_observations` — evidence that a posting was listed when a board was collected, one row per posting per successful run.
- `duplicate_candidates` — ordered posting pairs (`posting_a_id < posting_b_id`) with title/location/description similarity scores, status (`pending`, `confirmed`, `rejected`), detection timestamps, review timestamp/note, and the `reviewed_snapshot_a` / `reviewed_snapshot_b` hashes covered by the decision. The unique pair constraint prevents duplicate candidate rows.
- `posting_extractions` — one validated extraction per `(description_hash, extraction_version, model)`: model, extraction time, role/seniority/experience values and evidence quotes, and minimum years when stated.
- `extraction_skills` — required/preferred skills for an extraction with canonical `skill_key`/`skill_name`, raw model term, requirement (`required`, `preferred`), and the verified supporting evidence quote.
- `extraction_failures` — most recent failed attempt per `(description_hash, extraction_version, model)`: attempt count, last error, first/last failed timestamps. Rows are removed when a retry succeeds.
- `passage_embeddings` — one embedding per description passage, keyed by `(description_hash, passage_index, embedding_model)` with `passage_text`, `dim`, and the vector (`double precision[]`, cast to `vector` for SQL similarity when pgvector is installed). Migration `0006` enables pgvector on a best-effort basis; retrieval computes cosine similarity in Python otherwise.

### Skill frequency and trend report

```bash
uv run techstack skills
uv run techstack skills --format json
uv run techstack skills --top 10 --period week
uv run techstack skills --company GovTech --location Singapore
```

`skills` uses the same report filters and defaults (`report_defaults` in `config/boards.yaml`, overridable with `--location`/`--all-locations`, `--role-regex`/`--all-roles`, `--company`, `--include-inactive`). Its denominator is the included sample (filters plus status filter) after collapsing non-conflicted confirmed duplicate groups to one representative posting; conflicted groups count each member separately. Shares divide each skill count by **all** denominator postings, so postings without an extraction count as not mentioning the skill and are shown as missing coverage. Required and preferred counts/shares are listed separately (a skill in both lists was resolved to required during extraction). The report includes:

- top skills overall with required/preferred/any counts and shares, and up to three example posting URLs per skill in JSON;
- breakdowns by raw location and by extracted role;
- a trend by `first_observed_at` period (`--period month|week`) with the per-period denominator, extraction coverage, successful/failed board fetches, `collection_failures`, and `sparse_coverage` flags. Trend periods use first observation dates, not source update dates; collection history begins when the service started observing boards.

### Hand-label evaluation

```bash
uv run techstack evaluate
uv run techstack evaluate --labels evaluation/hand_labels.yaml --format json
```

`evaluate` compares cached extractions (default extraction version and model) with a YAML label set containing `source`, `source_posting_id`, `required_skills`, and `preferred_skills` per posting. It reports identification precision/recall, required-vs-preferred classification accuracy, strict match rate, and per-posting missing/extra/misclassified skills. `evaluation/hand_labels.yaml` contains the 4-posting pilot labels; expand toward about 50 varied postings for a fuller evaluation.

### Learning priorities and local profile

```bash
uv run techstack learning --skills "Python, SQL" --role "AI Engineer" --years 3
uv run techstack learning --format json
uv run techstack profile set --skills "Python, SQL, Docker" --role "AI Engineer" --years 3
uv run techstack profile show
```

`learning` uses the same filters and deduplicated denominator as `skills`. Skills already in the profile are matched (via the alias table) and reported with their sample shares; reported skills not seen in the sample are listed separately. Remaining skills are ranked by a transparent score combining required share (0.60), preferred share (0.10), role relevance within postings extracted as the target role (0.15), adjacency/co-occurrence with reported skills (0.15), and stated experience fit (0.15); weights are normalized over the signals available for the request. Each suggestion lists its numeric reasons and up to three example postings (required then preferred). The output states that a skill missing from the profile means it was not reported, not that the person lacks it. `--profile` defaults to `TECHSTACK_PROFILE` or `.techstack/profile.yaml` (git-ignored, never uploaded).

### Passage embeddings and semantic search

```bash
uv run techstack embed --dry-run                 # plan without computing vectors
uv run techstack embed --limit 20                # embed pending descriptions
uv run techstack embed --backend sentence-transformers --model BAAI/bge-small-en-v1.5
uv run techstack search "RAG pipelines" --mode hybrid
uv run techstack search "retrieval pipelines" --mode semantic --format json
```

Embedding generation is separate from DeepSeek: `embed` chunks each description into sentence-aligned overlapping passages (120 words, 20-word overlap) and stores vectors in `passage_embeddings` keyed by `(description_hash, passage_index, embedding_model)`, so only new/changed descriptions are embedded. The default `hashing` backend is deterministic and needs no download (keeps search usable before a pretrained model is chosen); `sentence-transformers` uses a pretrained model from the optional `embeddings` extra (see [OPERATIONS.md](OPERATIONS.md) for choosing and benchmarking a model). `search` supports `hybrid` (equal weight keyword + semantic), `keyword`, and `semantic`:

- keyword search uses PostgreSQL full-text search with skill-alias expansion (for example `RAG` also searches "retrieval augmented generation") and matches extracted skill names, so it works before embeddings exist; a substring fallback covers terms stemming cannot match;
- semantic search ranks passages by cosine similarity, using the pgvector distance operator in SQL when the extension is installed and a NumPy cosine fallback otherwise;
- results include scores, match types, matched skills, a matched passage or keyword excerpt, the posting URL, and a scope/coverage block (postings in scope, with extractions, descriptions embedded). Missing semantic coverage is reported as a note rather than a failure.

### Question handler

```bash
uv run techstack ask "How many postings require Python?"
uv run techstack ask "How has the share of RAG changed over time?" --format json
uv run techstack ask "Show me postings about retrieval pipelines"
uv run techstack ask "Which postings require Python?" --llm   # optional; needs DEEPSEEK_API_KEY
```

`ask` routes the question to skill counts (the same SQL-backed deduplicated skill report), first-observed-period trends, and hybrid posting retrieval. The deterministic answer is built from the tool output with citations to example/retrieved postings, coverage numbers (denominator, extracted, missing, observation period, trend periods, embedded descriptions), and explicit notes when the evidence is insufficient (no postings in scope, no extractions yet, single trend period, or a named skill absent from the extracted sample). `--llm` sends the same evidence to DeepSeek for a summary that must cite sources and admit incomplete coverage; without the flag (or without `DEEPSEEK_API_KEY`) no model is called.

### Web portal

```bash
uv run techstack serve --host 127.0.0.1 --port 8000
```

A FastAPI app with Jinja2 pages: `/` overview (denominator, coverage, observation period, top skills, trend and breakdown summaries), `/trends` (per-period shares and location/role breakdowns with coverage flags), `/jobs` (job search with hybrid/keyword/semantic modes), `/learning` (learning priorities from a per-request skill list; never saved), `/ask` (question handler with sources, evidence, and coverage), and `/sample` (visitor sample report with an illustrative profile). JSON endpoints: `/api/skills`, `/api/search`, `/api/learning`, `/api/ask`; health check at `/healthz`. All pages use the same configurable filters as the CLI and note that results describe the collected sample, that a missing skill means it was not reported, and that source terms should be reviewed before publishing excerpts.

### Search-quality evaluation

```bash
uv run techstack evaluate-search
uv run techstack evaluate-search --check-answers --format json
```

`evaluation/search_questions.yaml` contains 20 questions (RAG, LLMs, PyTorch, vector databases, agents, MLOps, evaluation, security, seniority, and more). Pilot `relevant_postings` labels were added on 2026-12-23 by the assistant after reading the default-sample posting descriptions and extracted skills (Singapore + default AI-engineering title regex, 33 active postings); they are pilot labels, not independent human judgments. `evaluate-search` reports hit rate@k, mean recall@k, and MRR@k; unlabeled questions are listed but excluded, and labels that do not resolve against the database are reported as unresolved. `--check-answers` also runs the question handler and measures how often its citations include a resolved relevant posting (any relevant posting URL, including examples cited outside the retrieval top-k). On the live temp database (30/33 extractions, all 2,321 descriptions embedded with the hashing backend, k=5): hybrid hit@5 100%, mean recall@5 38.5%, MRR@5 0.925; keyword 40.8% recall / 0.917 MRR; semantic 31.1% recall / 0.807 MRR; answer citation support 20/20 (100.0%). Recall@5 is bounded by five results against 3–25 relevant postings per question.

### Scheduled refresh and deployment

```bash
uv run techstack refresh               # collect + duplicates detect + embed pending (no DeepSeek calls)
uv run techstack refresh --no-embed
docker compose build && docker compose up -d
```

The `Dockerfile` installs the locked dependencies with uv, applies migrations, and serves the portal with uvicorn on `$PORT`. `compose.yaml` runs the app beside `pgvector/pgvector:pg16`. See [OPERATIONS.md](OPERATIONS.md) for cron/scheduler examples, cloud deployment steps, embedding model benchmarking, and the operating runbook.

Guarantees:

- **Deduplicate by source ID first:** repeating a collection updates the same `job_postings` row, adds an observation per run, and creates no new version when nothing changed.
- **Cross-posts are reviewed, not auto-merged:** likely duplicates are stored as pending candidates; confirming a pair records the link while both postings and source links remain intact.
- **Failed runs leave previous state intact:** each board is fetched over the network first and saved in its own transaction. A failed fetch, parse, or save records a failed `board_fetches` row and does not change that board's postings, versions, or observations.
- **Unlisted postings:** if a successful board fetch no longer returns a previously listed posting, it is marked not currently listed. Its `last_observed_at` remains the time of the last successful fetch that saw it.
- **Observed dates vs. source dates:** `first_observed_at` / `last_observed_at` record when this service fetched the board. `source_first_published_at` / `source_updated_at` come from Greenhouse's `first_published` and `updated_at` fields and may differ from the true publication date. Collection history begins when the service starts observing boards.
- **Malformed jobs:** postings missing an ID, title, or URL are skipped with a warning recorded on the board fetch; the rest of the board is still collected.

Live extraction status (2026-12-23, `deepseek-flash`, scoped default sample: Singapore + AI-engineering title regex, 33 postings / 33 distinct descriptions). The earlier `skills-v2` pilot extracted 30/33 (819 skill rows) and failed 3 evidence checks (`conversational AI`, `attack attribution`, `agentic AI` not supported by their quotes). `skills-v3` was run live on the same sample: the first pass with an over-strict 4-word/48-char shape rule failed 22/33 because the model still emits legitimate compounds such as `LoRA/QLoRA` and `continuous integration and delivery`; shape checks were therefore changed to filter offending names instead of failing postings and the limits/rules were relaxed. The rerun extracted 31/33 with 35 skill names filtered out as over-broad/non-skill (examples: `middleware/hook systems`, `plan/execute loops`, `open-source projects`, `content domain`, `content-related user-facing applications`, `publication record`), and retrying the 2 evidence failures left 1 recorded failure (`source code analysis` vs quote `reading source code…`, attempts 2). Final `skills-v3` coverage is 32/33 with 896 extracted skill rows; after applying the expanded alias table and re-normalizing cached rows, 10 rows were re-keyed and 2 duplicate rows removed (894 stored): top required shares are Python 63.6%, LLM 33.3%, RAG 30.3%, CI/CD 24.2%, Java 24.2%, Prompt Engineering 18.2%, PyTorch 18.2%, Go 15.2%, LLM applications 15.2%, Machine Learning 15.2%, multi-agent systems 15.2%, observability 15.2%, SQL 15.2%. On the 4-posting pilot hand-label set (assistant-created labels), `skills-v3` after the alias fixes gives identification precision 91.7% (110/120, vs 100% for v2), recall 97.4% (110/113), required/preferred classification accuracy 100%, strict match 97.4%; errors are missing 2 required (`data handling`, `cloud-native AI infrastructure`) and 1 preferred (`public sector work`), plus 10 extra required terms on the AI Security posting (`adversarial evaluations`, `agents`, `attack simulations`, `automation systems`, `data exfiltration`, `incident response`, `security reviews`, `threat detection`, `threat hunting`, `vulnerability management`) and 0 extra preferred. These are assistant-created pilot labels; expand and independently review them before relying on frequencies. The trend has one observed period because collection history began 2026-12-23.

Retrieval/answer evaluation (2026-12-23, live temp database with 30/33 extracted postings and hashing embeddings): 20/20 questions labeled with pilot relevance labels; hybrid hit@5 100%, mean recall@5 38.5%, MRR@5 0.925; keyword recall 40.8% / MRR 0.917; semantic recall 31.1% / MRR 0.807; `--check-answers` citation support 20/20 (100%). The optional `ask --llm` path was verified live once with `deepseek-flash` and returned a grounded answer citing six postings; the API key was not stored in the repository.

Not yet deployed: a larger independently reviewed hand-labeled extraction set (~50 postings) and human-reviewed retrieval labels, follow-up on the 1 remaining `skills-v3` evidence failure (`source code analysis`), granular extra terms and 2 missing labeled skills, a chosen pretrained embedding model measured on target hardware, multi-period trend history, cloud hosting with a domain, and recording DeepSeek token usage/cost/latency metrics.

## Tests

```bash
uv run pytest
```

Tests use a real PostgreSQL instance. By default the suite starts the embedded PostgreSQL bundled with `pgserver` in a temporary directory and runs `alembic upgrade head`; set `TEST_DATABASE_URL` to use an existing disposable database instead (tests truncate all application tables between tests).

# Current_Tech_Stack_Summary project brief

## Goal

Build a public web portal that answers three questions with links to the underlying job postings.

1. What skills do employers request for the roles I care about?
2. How does the share of postings requesting each skill change over time?
3. Which skills should I learn next, given my current experience?

Start with AI engineering roles in Singapore. Keep role and location filters configurable. Results describe the employers and postings collected by the service.

## First release

- Collect public postings from a small list of company Greenhouse boards. Start with a few boards, then expand toward 10–20 companies. Add Lever and Ashby later if coverage warrants it.
- Extract required and preferred skills, role, seniority, and experience requirements when stated. Store the supporting text and original URL for each extraction.
- Show skill counts and shares by role and location, with sample sizes and the observation period.
- Answer questions about the collected postings using retrieved passages and links. Calculate numeric results with SQL.
- Compare a user-entered skill list with the sampled requirements and explain the suggested learning priorities. Keep a local profile for personal use. The public portal can accept a skill list for the current request without saving it.
- Serve a simple dashboard and search page from the web app. Include a sample report for visitors.

## Collection and measurement

Keep the source, source posting ID, company, title, location, URL, description, source dates where available, first observed date, and last observed date. Store changes to descriptions and observations over time. A failed collection run must leave the previous status intact.

Deduplicate by source ID first. Flag likely cross-posts using company, title, location, and description similarity for review. Keep source links when merging records.

For the first trend view, count distinct postings first observed in each period. Divide the count mentioning a skill by all comparable postings first observed in that period. Show the denominator and filters. A source update date can differ from a publication date. Collecting history begins when the service starts observing boards. Mark periods with sparse coverage or collection failures.

The portal should link to original postings and show summaries. Review source terms before publishing descriptions or excerpts.

## Simple architecture

Use one Python codebase and one PostgreSQL database.

1. A collection command fetches configured boards and saves posting observations.
2. An extraction command sends new or changed descriptions to the DeepSeek API. Validate the returned JSON against a schema and preserve source evidence. Cache results by description and extraction version.
3. SQL computes skill frequencies and trends. Use PostgreSQL with pgvector for semantic retrieval when the search feature is added.
4. A FastAPI app serves the API and simple HTML pages with Jinja2. Use a scheduled command for refreshes. Begin with a manual command during development.
5. A question handler selects from a small set of analysis tools for skill counts, trends, and posting search. The LLM summarizes the returned evidence and links to sources.

Use a pretrained embedding model for retrieval. Keep embedding generation separate from DeepSeek text generation. Choose the embedding model after checking deployment hardware and measuring a small sample. Start with Docker Compose for the database and a Python environment for the app.

Suggested components include SQLAlchemy for database access, Alembic for schema changes, and Pytest for automated checks. Add a separate queue or orchestration platform only if the scheduled command becomes inadequate.

## Data and answers

Keep posting observations, extracted skills, evidence passages, and embeddings linked to the same posting. Record the extraction version so results can be reproduced or refreshed.

Normalize aliases such as RAG and retrieval augmented generation. Keep required and preferred skills separate. Leave missing fields unknown. Check model output against the source text.

Rank learning suggestions using skill frequency, role relevance, and the user's stated experience. Show why each suggestion was made and link to example postings. Explain that a missing skill in a profile means it was not reported.

Use retrieval to find passages for questions. Use SQL results for counts and percentages. If the available evidence is insufficient, say so and show the relevant coverage.

## Milestones

### 1. Collect and report

Configure a few Greenhouse boards, collect postings, deduplicate, and produce a table of common skills. A repeat collection should not duplicate records. Save observations so future comparisons are possible.

### 2. Extract and compare

Add DeepSeek extraction with schema validation and evidence. Produce a learning report from a sample skill profile. Review a hand-labeled set of postings and record extraction errors.

### 3. Search and answer

Add embeddings and pgvector retrieval. Build the question handler with posting search and SQL analysis tools. Show source links in answers. Evaluate retrieval and answer support on a small set of questions.

### 4. Publish the portal

Add HTML pages for trends, job search, learning priorities, and questions. Make the collection schedule work in the cloud. Deploy the app and a compatible managed PostgreSQL instance. Choose a cloud provider after comparing cost and pgvector support. Connect a domain after the hosted portal works.

## Evaluation

- Manually label about 50 varied postings. Measure how often the extractor identifies skills and distinguishes required from preferred.
- Prepare about 20 questions with known relevant postings. Check retrieval at the top results and whether answers are supported by their links.
- Check trend calculations against a small hand-calculated example and check repeated imports for duplicates.
- Record response time, collection time, model usage, and estimated API cost. Use these measurements to guide improvements.

## Model training

Begin with the DeepSeek API for extraction and summaries, plus a pretrained embedding model for search. Training is optional. Consider fine-tuning only if the labeled examples show a repeated problem that simpler prompts or rules do not solve. Before choosing a local model, check available GPU capacity, available memory, and runtime. Compare quality and cost against the initial approach.

## Reference documentation

- [Greenhouse Job Board API](https://docs.greenhouse.io/job-board.html)
- [Lever Postings API](https://github.com/lever/postings-api)
- [Ashby public job posting API](https://developers.ashbyhq.com/docs/public-job-posting-api)
- [DeepSeek JSON output](https://api-docs.deepseek.com/guides/json_mode/)
- [pgvector](https://github.com/pgvector/pgvector)

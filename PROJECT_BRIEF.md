# Skill Lab architecture and methodology

[Skill Lab](https://skill-lab-demo.onrender.com/) measures how often employers mention specific technologies and how those frequencies change over time. The learning planner identifies which additional skills would cover the outstanding requirements of the most postings in a selected sample.

## System components

| Component | Responsibility | Source |
| --- | --- | --- |
| Weekly collection | Schedule collection, classify skill mentions and validate releases | [GitHub Actions workflow](.github/workflows/weekly-jobs.yml) and [Python scheduler](weekly/run.py) on `main` |
| Publication | Retain dated releases, the latest snapshot and spending reservations | [weekly-data](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/weekly-data) |
| Application | Import snapshots, combine datasets, calculate demand and serve reports | [Docker application](https://github.com/hu-kun/Current_Tech_Stack_Summary/tree/demo/render) on Render |
| Research | Support local extraction, search, duplicate review and evaluation | [Research portal and CLI](LOCAL_DEVELOPMENT.md) on `main` |

The web application reads published snapshots. It can rebuild the reporting database without repeating collection or incurring inference charges.

## Sampling and coverage

The [collector](weekly/sources.py) reads public Greenhouse, Ashby and SmartRecruiters boards. Each reporting period ends on Sunday at 06:00 Beijing time. It includes postings published after the previous cutoff and through the current cutoff, even if collection starts late.

The initial seven-day sample ended on December 26, 2026 at 11:06 UTC. The largest-remainder method allocated the 300 weekly places in proportion to the 322 eligible postings in that sample.

| Country | Initial sample | Fixed weekly target |
| --- | ---: | ---: |
| United States | 249 | 232 |
| United Kingdom | 21 | 20 |
| Germany | 12 | 11 |
| Canada | 22 | 20 |
| Singapore | 11 | 10 |
| Australia | 7 | 7 |
| **Total** | **322** | **300** |

The collector applies title and location filters, prioritizes recent postings and rejects repeated descriptions. If a country has fewer eligible postings than its [allocation](weekly/plan.json), the remaining places stay unfilled. Board selection, location rules and fixed quotas limit comparisons across national markets. Changes in the sample may reflect a different employer mix or reposting activity.

## Weekly classification and publication

1. **Reserve the reporting period.** The workflow records a dated reservation before inference. An unfinished reservation prevents a second paid attempt for the same period. A subsequent check of a published period compares source records without replacing the release.
2. **Identify skill mentions.** The scheduler searches for 39 tracked technologies. It submits short numbered excerpts to DeepSeek only when it detects a candidate term. Each request must fall within the configured off-peak window and the US$1 weekly application budget.
3. **Validate classifications.** The parser accepts one category code per mention. It distinguishes required and preferred skills, duties, examples, other contexts and uncertain classifications. A posting without any candidates remains distinguishable from a partial or failed classification.
4. **Publish a snapshot.** The workflow writes approved metadata and classification results to the dated archive and the latest release. Full descriptions, credentials and free-form model responses remain outside the public feed.

The [weekly operating guide](weekly/README.md) describes the pricing assumptions, spending controls and recovery procedure.

## Reporting and skill comparison

The [snapshot importer](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/src/techstack/weekly.py) validates releases and stores each payload as PostgreSQL JSONB. The cutoff is the primary key. A repeated import leaves the existing row unchanged.

The [demand calculation](https://github.com/hu-kun/Current_Tech_Stack_Summary/blob/demo/render/src/techstack/demand.py) combines up to 12 weeks of observations with eligible records from the 500-posting US study. It resolves duplicate provider identifiers or exact URLs and gives precedence to complete weekly classifications. Job families derive from titles.

FastAPI serves the data and Jinja renders the pages. JavaScript displays the charts and calculates recommendations in the browser. The two reports use different denominators.

- **[Skill trends](https://skill-lab-demo.onrender.com/trends)** reports the share of eligible postings that mention a skill under the selected classification. Postings without tracked terms remain in the denominator. Partial and failed classifications are excluded.
- **[Skill comparison](https://skill-lab-demo.onrender.com/compare)** scores postings with at least one tracked requirement. A proposed skill or pair adds a match when the expanded profile covers all outstanding tracked requirements. Each posting contributes at most one additional match.

For example, a profile containing Python and SQL lacks two skills for a posting that also requires Spark and Airflow. Adding Spark alone does not cover the posting. Adding both technologies increases coverage by one. This calculation cannot determine eligibility for a role with alternative requirements or additional experience criteria.

## Evaluation boundaries

The [US study](https://skill-lab-demo.onrender.com/analysis) used a frozen MiniLM encoder through ONNX Runtime. A NumPy logistic regression classifier combined context embeddings with section and phrase features. Training covered 30 postings and evaluation covered 20 separate postings. The reported metrics measure agreement with provisional AI-generated labels on detected candidates.

The weekly DeepSeek process uses a different classifier and a six-country sample. Its performance requires separate validation. The [local Singapore pilot](LOCAL_DEVELOPMENT.md#historical-pilot-results) evaluated extraction and retrieval on a third dataset. Results from these studies are not interchangeable.

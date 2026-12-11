# AI Signal Trail: Startup News Digest Pipeline

[![Demo video](https://img.shields.io/badge/demo-watch%20on%20YouTube-red?logo=youtube)](https://www.youtube.com/watch?v=CMIpzhWbazY)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-1003%20passing%2C%20offline-brightgreen)
![Lint and types](https://img.shields.io/badge/ruff%20%2B%20mypy-clean-brightgreen)

Collects startup news from three sources, merges duplicate stories, extracts structured items with an LLM, checks
every fact against the source text (plain code first, then a second LLM), ranks the items, and publishes a digest
as `edition.md` and `edition.json`. A small FastAPI app backed by SQLite serves the editions.

**Demo video (4:54):** https://www.youtube.com/watch?v=CMIpzhWbazY: a full run, deduplication, both fact-check
layers, the API and the tests. The terminal parts are screen recordings of the project running locally.

| Look at | Where |
|---|---|
| Sample output from a real (live) run | [examples/edition.md](examples/edition.md), [examples/edition.json](examples/edition.json) |
| Evaluation: dedup P/R/F1 sweep, seeded-error catch rates | [evals/report.md](evals/report.md) |
| Tests (all offline, no API key) | [tests/](tests/) |
| Design decisions and API smoke test | [docs/decisions.md](docs/decisions.md) |
| Review findings, each FIXED or REJECTED with a reason | [docs/review_log.md](docs/review_log.md) |

**At a glance (live run in `examples/`):** 40 articles fetched, 40 story clusters, 11 judged irrelevant, 2 flagged
by the fact checks (neither is in the published 13). 67 model calls (40 extract, 27 verify), estimated cost $0.0133,
runtime 166 s.

## Contents

- [Data flow](#data-flow)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API](#api)
- [Tests, lint and evals](#tests-lint-and-evals)
- [Sources](#sources)
- [How deduplication works](#how-deduplication-works)
- [Extraction (LLM)](#extraction-llm)
- [Two-layer fact check (anti-hallucination)](#two-layer-fact-check-anti-hallucination)
- [Filter and rank](#filter-and-rank)
- [Output](#output)
- [Project layout](#project-layout)
- [Dependencies](#dependencies-why-each)
- [Troubleshooting](#troubleshooting)
- [How it was built](#how-it-was-built)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)

## Data flow

```
 Crunchbase News RSS ─┐
 EU-Startups RSS ─────┼─ fetch (robots.txt, timeouts, retries; one failing source never stops the run)
 HN Jobs HTML ────────┘        │  list[Article]          debug/01_articles.json
                               ▼
                    clean (trafilatura → clean_text, URL normalize, date fallback)
                               ▼
                    dedup (exact URL + similarity → story clusters)   debug/02_clusters.json
                               ▼
                    extract (muse-ember-1.1, strict JSON schema, 1 call per cluster)   debug/03_extracted.json
                               ▼
                    Layer 1: code grounding (URLs, quote, facts → needs_review)   debug/04_grounded.json
                               ▼
                    Layer 2: LLM verifier (muse-spark-1.3-contributor, can only ADD flags)   debug/04b_verified.json
                               ▼
                    filter + rank (drop irrelevant/old, score, caps)   debug/05_ranked.json
                               ▼
                    digest → edition.md + edition.json → SQLite → GET /editions/latest
```

The pipeline is one plain function (`newsdigest/pipeline.py: run_pipeline`). Every stage writes its output to
`debug/`, so any item can be traced from raw article to published card.

## Quick start

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). No API key is needed for the offline mode, the tests or
the evals without the verifier.

```bash
git clone https://github.com/sumitjadhav1703/AI_Signal_Trail.git && cd AI_Signal_Trail
uv venv -p 3.13 && source .venv/bin/activate && uv pip install -r requirements-dev.txt
```

**Offline (no key, no network):** reads the saved feeds in `tests/fixtures/` and replays recorded real LLM answers.
Prints an `OFFLINE / FAKE LLM` banner.

```bash
python -m newsdigest.cli run --offline
```

```
OFFLINE / FAKE LLM
Fetched Crunchbase News: 10 articles
Fetched EU-Startups: 10 articles
Fetched HN Jobs: 20 articles
Duplicates merged: 0
Clusters: 40
Extracted: 40
Irrelevant: 11
Verify flags added: 0
Verifier failures: 0
Needs review (before rank): 3
Published: 13
...
```

The edition is written to `output/edition.md` and `output/edition.json` and saved to `editions.db`. Every stage's
output is in `debug/`.

| CLI option | Default | Meaning |
|---|---|---|
| `--offline` / `--online` | online | read saved fixtures and replay recorded answers, or fetch and call the models |
| `--until dedup\|extract\|ground\|verify\|rank` | `rank` | stop after this stage (writes `debug/` up to it) |
| `--out-dir PATH` | `output/` | where `edition.md` and `edition.json` go |
| `--debug-dir PATH` | `debug/` | where the per-stage JSON goes |
| `--db PATH` | `editions.db` | SQLite file the edition is saved to |

`debug/02_clusters.json` shows the clusters (today's feeds merge 0 stories); the pair scores, merges and near-misses
are in the per-pair table of `evals/report.md`.

**Live run:**

```bash
cp .env.example .env    # then set MODEL_API_KEY; never commit .env
python -m newsdigest.cli run                    # writes output/edition.md|json, saves to editions.db
python -m newsdigest.cli run --out-dir examples # how examples/ was made
```

## Configuration

All settings come from environment variables or `.env` (see `.env.example`). Tunable numbers (thresholds, caps,
weights, prices) are constants in `newsdigest/config.py`.

| Variable | Meaning |
|---|---|
| `LLM_BASE_URL` | OpenAI-compatible endpoint, `https://api.meta.ai/v1` |
| `MODEL_API_KEY` | your key (the only secret) |
| `LLM_MODEL` | extractor, `muse-ember-1.1` |
| `LLM_REASONING_EFFORT` | `minimal` (cheapest; extraction needs no long reasoning) |
| `VERIFIER_MODEL` | Layer 2 verifier, must differ from the extractor: `muse-spark-1.3-contributor` |

## API

```bash
uvicorn newsdigest.api:app --reload
curl -X POST 'localhost:8000/editions/generate?offline=true'   # or without ?offline=true for a live run
curl 'localhost:8000/editions/latest'                          # edition.json
curl 'localhost:8000/editions/latest?format=md'                # edition.md
```

| Endpoint | Result |
|---|---|
| `POST /editions/generate[?offline=true]` | runs the pipeline, saves the edition, returns `edition_id`, `mode`, `run_stats` |
| `GET /editions/latest[?format=md]` | the newest saved edition (JSON by default) |
| `GET /health` | `{"status": "ok"}` |

Errors: `404` no edition yet; `409` a run is already in progress; `422` bad parameter; `503` live run without a key
(checked before any work); `502` the run published 0 items (bad key / no network): it is **not saved**, so a good edition is never replaced by an
empty one. The CLI exits 1 in the same case.

Interactive docs (Swagger UI) are at `http://localhost:8000/docs` while the server runs.

## Tests, lint and evals

Offline, no keys: `conftest.py` blanks `MODEL_API_KEY` for every test.

```bash
pytest -q                                            # 1003 tests
ruff check . && ruff format --check . && mypy newsdigest evals
python -m evals.run --offline --out /tmp/report.md   # evals (verifier not measured offline)
# without --offline it calls the verifier live and, by default, overwrites evals/report.md
```

## Sources

| Source | Type | Why |
|---|---|---|
| Crunchbase News `news.crunchbase.com/feed/` | RSS | full article in `content:encoded`, funding-heavy |
| EU-Startups `eu-startups.com/feed/` | RSS | full article in the feed, European rounds |
| HN Jobs `news.ycombinator.com/jobs` | HTML | startups hiring; `Crawl-delay: 30`, fetched once per run |

All were checked on 2026-12-09: the feeds are live and `robots.txt` allows them. TechCrunch was dropped: its feed only
has ~80-character summaries, and its `robots.txt` blocks AI crawlers. Fetching uses a real User-Agent, httpx timeouts,
tenacity retries, a `robots.txt` check per URL and a cap of 20 articles per source. A missing date falls back to the
fetch time and is flagged (`published_at_is_estimate`). A missing title, empty text or bad encoding is handled, and an
unsafe URL is dropped.

## How deduplication works

1. **URL normalization** (`urls.py`): lower-case scheme and host, drop the default port, `utm_*`/`fbclid`/`gclid`/...
   params, fragments and trailing slashes. Same normalized URL = same article.
2. **Similarity** (`dedup.py`) for every pair of articles from **different** sources published within **72 h**:
   `0.3 × title overlap (rapidfuzz) + 0.7 × TF-IDF cosine (title + first 800 chars)`, plus small boosts. Each
   company name or money amount both articles mention adds +0.1 (max +0.3), and +0.2 if both titles name the same
   company. Amounts are compared in normalized form, so "$25M" equals "$25 million".
3. **Clustering**: complete-link (every pair in a cluster must pass, so A≈B and B≈C does not merge A with C), max 5
   articles per cluster.

**Threshold trade-off.** The threshold is `0.75`. A wrong merge publishes two companies under one headline, which is
a false fact. A missed merge only lists the same story twice. So the threshold favours precision. On the hand-made
Phase 1 pairs, the true duplicates scored 0.84–1.00 and the hardest "same company, different event" pairs scored up
to 0.70 (table in `docs/decisions.md`). The Phase 4 eval sweeps 0.30–0.90 on 16 labelled pairs (5 same, 11
different), with true duplicates taken from other outlets:

| threshold | precision | recall | F1 |
|---|---|---|---|
| 0.30–0.35 | 1.00 | 1.00 | 1.00 |
| 0.40–0.75 (production 0.75) | 1.00 | 0.80 | 0.89 |
| 0.80 | 1.00 | 0.60 | 0.75 |

That set cannot justify 0.75 by itself (see Limitations). Every negative the score decides is easy, and the one
hard negative (pair 6: the same company's two different rounds) scores 0.83, above the threshold. Only the 72 h time
window keeps it apart, so the time window is a real part of the rule, not a detail. The one miss at 0.75 is a
Crunchbase headline that does not name the company ("Ex-Meta Engineers Raise $6.5M"). The eval also found a real bug:
the words "Labs" and "Industries" made two different companies look like the same title subject. Both words are now
stop words.

## Extraction (LLM)

One call per story cluster to `muse-ember-1.1` through the **OpenAI SDK pointed at Meta's endpoint**:
`client.chat.completions.parse(..., response_format=LLMExtraction, temperature=0, reasoning_effort="minimal",
max_completion_tokens=4000)`. Only `llm.py` talks to the model.

- **Schema:** one flat Pydantic model (`models.py: LLMExtraction`): `section` (`fundraising | talent_move | hiring |
  spotlight | irrelevant`), `headline`, `summary`, the per-section fields (`company, round, amount, investors,
  person, previous_role, new_role, stage, notable_roles, apply_or_source_url, what_they_do, why_it_matters`), and
  `source_urls`, `evidence_quote`, `confidence`. Missing facts are `null`, never guessed. Why flat: Meta's strict
  schema mode rejects discriminated unions (`'oneOf' is not permitted`, found in the Phase 0 smoke test), and a flat
  model is easier to read anyway. Required fields are then checked per section (e.g. fundraising needs company +
  amount).
- **Prompt:** static instructions first and article text last, so the provider can cache the prefix. The prompt
  lists the cluster's URLs explicitly, includes the main article (up to 6,000 chars) and the leads of other outlets
  (1,500 chars). The prompt version (`v2`) is recorded in the run stats.
- **Failures:** invalid output is retried once with the validation error appended. A second failure is logged and
  the cluster skipped; the run never crashes.
- **Cache:** JSON files in `.cache/llm/`, keyed by `sha256(model, effort, system, user, schema)`. A corrupt file is a
  miss; writes are atomic.

Why the OpenAI SDK and not LangChain: Meta's API is OpenAI-compatible, so the SDK's `.parse()` gives typed Pydantic
output in one call. That is one layer instead of three, and every line can be explained. No agent framework is used:
the pipeline is a straight line.

## Two-layer fact check (anti-hallucination)

**Layer 1: code** (`grounding.py`, pure functions, no LLM):

| Check | Rule |
|---|---|
| source URLs | must be a subset of the cluster's real (normalized) URLs; invented ones are removed, none left → item dropped |
| evidence quote | ≥ 20 chars and found verbatim in one source article (whitespace, case and quote marks normalized) |
| facts | company, amount, round, stage, person, roles, investors, notable roles: each must appear as whole words in the sources; amounts are compared normalized, and **every** amount in the card, headline and summary must be stated in the source. A money mention the checker cannot read (a range like "$30–40M", "A$900M") counts as unverified and flags the item |
| required fields | per section (above) |
| confidence | the model's self-rated confidence `< 0.5` |

`grounding_score = facts found / facts checked`. Any failure sets `needs_review: true` and records the reasons.

**Layer 2: LLM verifier** (`verify_llm.py`, a **different** model, `muse-spark-1.3-contributor`). It runs only on
items Layer 1 passed. It gets the claims Layer 1 checked plus the source sentences that contain them, and answers
`supported | unsupported | unclear` per claim, with a quote. It catches what string matching cannot: the words are all
in the text, but the meaning is wrong (a round "being sought" reported as raised, an earlier round's amount, a
rival's investor).

- **One-way:** the verifier can only **add** `needs_review`, never clear a Layer 1 flag.
- A "supported" verdict counts only if its quote passes the same substring check and contains the claim's value.
  A missing claim counts as unclear, and the worst verdict wins.
- **Fail-open:** if a verifier call fails (API error, invalid answer), the item keeps its Layer 1 status. The failure
  is counted in `verify_failures`, and the CLI prints a WARNING if every verifier call failed. Reason: the verifier is
  a second opinion. An outage must not empty the edition, and the code layer has already passed the item.

**What happens to flagged items:** they are demoted (always ranked after verified ones, at most 1 per section) and
shown with `"status": "needs_review"` and their reasons in JSON, and a visible marker in Markdown. They are never
published as fact. Both layers' results are in each item's `checks.code` and `checks.llm`.

**Seeded-error eval** (`evals/report.md`, live verifier): errors injected into 26 correct cards.

| Error | Layer 1 (code) | Layer 2 (LLM) |
|---|---|---|
| wrong amount / wrong company / invented investor / wrong round / invented role | 100% | 100% |
| real amount from elsewhere in the article (e.g. an earlier round) | 0/8 | 8/8 |
| sources say the round is only being sought ("seeking") | 0/8 | 8/8 |
| correct cards wrongly flagged | 0/26 | 0/26 |

Layer 1's 100% is by construction: those errors insert values the source never states, which is exactly what it
checks. The last two rows are why Layer 2 exists. The offline fixtures also carry one seeded error, Dotfile's amount
changed to "€15 million", and it shows up in the offline edition as a needs-review card.

## Filter and rank

Dropped: `irrelevant` items, items older than 7 days, and items with no valid source URL. Score:
`1.0 × recency (half-life 48 h) + 0.5 × outlets (max 3) + 0.5 × grounding_score + small section weight` (funding /
talent moves +0.2, spotlight +0.1, hiring 0). Order: verified before flagged, then score. At most 8 verified + 1
flagged item per section, 20 items in total. **Spotlight** is only for stories covered by 2+ different outlets.

## Output

`edition.json` (excerpt from `examples/`):

```json
{
  "edition_id": "20261210T052246Z-live",
  "mode": "live",
  "sections": {
    "fundraising": [{
      "section": "fundraising", "status": "verified",
      "headline": "Citizens of Soil raises €3.5 million to fuel UK and US expansion",
      "company": "Citizens of Soil", "amount": "€3.5 million (£3 million)",
      "investors": ["Growth Partner", "FIGR Ventures", "..."],
      "source_names": ["EU-Startups"], "source_urls": ["https://www.eu-startups.com/2026/12/..."],
      "evidence_quote": "...has raised €3.5 million (£3 million) to accelerate its UK growth...",
      "grounding_score": 1.0, "review_reasons": [],
      "checks": {"code": {"facts_checked": ["company: Citizens of Soil", "..."], "facts_missing": []},
                 "llm": {"model": "muse-spark-1.3-contributor", "verdicts": ["..."]}}
    }],
    "talent_moves": [], "hiring": ["..."], "spotlight": []
  },
  "run_stats": {"...": "see below"}
}
```

`source_urls` lists every real outlet of the story (all of the cluster's normalized URLs); the LLM's own URL list is
only used to catch invented links. Section keys are always `fundraising`, `talent_moves`, `hiring`, `spotlight` (empty lists included), so a frontend can
rely on them. `edition.md` is a readable newsletter: headline, summary, key facts and source links per item.

**Run stats** (logged and saved in every edition; real run of `examples/`):

```
fetched: Crunchbase News 10, EU-Startups 10, HN Jobs 20   fetch errors: none
clusters 40, duplicates merged 0, irrelevant 11, needs_review 2, published 13
LLM calls: extract 40, verify 27; cache hits 0; extraction failures 0; verifier failures 0
tokens: extract 66,721 in / 12,882 out; verify 20,178 in / 11,718 out
estimated cost: $0.013277   runtime: 165.7 s
```

The cost uses per-model prices in `config.py: PRICES_PER_MILLION`, with cached input tokens at the cached rate. The
prices are **estimates** entered on 2026-12-09; check the provider's pricing page before relying on them. Tokens of
answers that failed validation are not counted. `llm_calls` counts calls **attempted** (a call that failed before
reaching the API still counts; the SDK's own HTTP retries count as one).

## Project layout

```
newsdigest/   connectors/{base,rss,html_page}.py, cleaning, urls, dedup, llm, llm_calls, prompts, extract,
              grounding, verify_llm, rank, digest, stats, storage, publish, pipeline, api, cli, config, models, fake_llm
tests/        unit + offline pipeline/API tests; fixtures/ (saved feeds + recorded real LLM answers)
evals/        dedup P/R/F1 sweep, seeded-error eval, report.md (not imported by the pipeline)
scripts/      smoke_llm.py (provider check), record_llm_fixtures.py (re-record the offline answers)
examples/     edition.md + edition.json from a real run
docs/         decisions, per-phase interface contracts, review log
demo/         demo video: narration script, local TTS script, Remotion scenes (see demo/README.md)
```

Every module starts with a WHAT / INPUT / OUTPUT / WHY docstring. All Pydantic models are in `models.py` and all
tunable numbers in `config.py`.

## Dependencies (why each)

| Package | Why |
|---|---|
| fastapi, uvicorn | the two endpoints |
| pydantic, pydantic-settings | one schema for LLM output, edition and stats; `.env` loading |
| httpx, tenacity | HTTP with timeouts; retries with backoff |
| feedparser | RSS parsing (handles the format variants) |
| beautifulsoup4, lxml | HN Jobs HTML table |
| trafilatura | main-text extraction, strips nav/ads/boilerplate |
| scikit-learn | TF-IDF cosine only (no embeddings, no vector DB) |
| rapidfuzz | fast title word-overlap score |
| openai | OpenAI-compatible client for Meta's API, `.parse()` structured output |
| typer | the CLI |
| pytest, ruff, mypy | tests, lint/format, types (dev only) |

SQLite is the standard-library `sqlite3`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `503` from `POST /editions/generate` | no `MODEL_API_KEY` for a live run: set it in `.env`, or use `?offline=true` |
| `409` from `POST /editions/generate` | a run is already in progress: wait for it to finish |
| `502`, or the CLI exits 1 with "Run published nothing" | the live run produced nothing (bad key, no network, every source blocked). The previous edition is kept |
| a source is missing from the edition | see `fetch_errors` in the run stats: the site was down, or `robots.txt` refused (e.g. a `403`). Other sources still publish |
| `404` from `GET /editions/latest` | no edition saved yet: run the CLI or `POST /editions/generate` first |
| results did not change after editing the prompt or model | answers are cached in `.cache/llm/`: delete it |
| `WARNING: every verifier call failed` | the verifier model is unreachable; items keep their Layer 1 status (fail-open) |

## How it was built

Phases with test-first development (failing tests first, then the minimum code), a "break-it" check per phase (break a
rule on purpose and confirm a test fails), and an independent read-only reviewer at the end of each phase. Every
finding was answered FIXED or REJECTED with a reason in [docs/review_log.md](docs/review_log.md). AI coding assistants
(Claude Code) were used for this. Tests always run offline: saved fixtures plus recorded real model answers replayed
by a `FakeLLM`, keyed by article URL.

Privacy: only public news text and public URLs are sent to the models. The verifier model's "contributor" tier may
use inputs for training, which was acceptable for public news.

## Known limitations

- **Demo data gaps:** today's real feeds contained 0 cross-outlet duplicates, 0 talent moves and 0 multi-source
  stories. So the real edition has no merged story, no Talent and no Spotlight section. Unit tests and the eval cover
  those paths with hand-made and other-outlet articles.
- **Sources can block us:** in a later run on 2026-12-10, EU-Startups answered `403` on `robots.txt`. The pipeline
  treats that as "not allowed", skips the source, reports it in `fetch_errors` and publishes the rest. It does not try
  to get around the block.
- **Dedup is lexical:** TF-IDF + title overlap. Different wording or currencies (e.g. "£5.01M" vs "$6.5M") can be
  missed. A headline without the company name is the typical miss.
- **Eval size and labels:** 16 dedup pairs, labelled by an independent Claude model at the user's request (not human
  labels; the same model family picked the stories). The positives pair an outlet the pipeline never fetches, using
  only headline + 15 words. All 26 seeded cards come from single-article stories. One pair moves recall by 20 points.
  The annotator prompt and input are in `evals/dedup/`.
- **Layer 1 is literal:** it proves a value is *in* the source, not that it means what the card says. Layer 2 covers
  meaning, but only for the claims Layer 1 checked, and it is fail-open.
- **Not checked:** names that appear only in the headline or summary (e.g. an invented board member), and amounts
  written without a currency symbol there ("90 million euros", "EUR 90M"). The key-fact fields are checked; the free
  text only for amounts with `$ € £`.
- **Cost** is an estimate (prices above), and it excludes tokens of answers that failed validation.
- Headline and summary are not HTML/Markdown-escaped in `edition.md` / `edition.json` (link URLs are wrapped in
  `<...>`). A website frontend must escape them before rendering.
- `editions.db` holds offline and live editions together (`mode` tells them apart). After changing the model or the
  prompt, delete `.cache/llm/` (and `editions.db` for a clean history).
- Amount parsing knows `$ € £` (plus `US$`) with units k/m/mn/mm/b/bn/tn/million/billion/trillion. European comma
  decimals ("€1,5 million") are read as €15 million, and other currencies (A$, C$, HK$) are not compared.
- The dedup name boost also counts generic capitalized pairs ("Series A", "New York") as shared names.
- An article with no date gets the fetch time, so it looks brand new and ranks high. It is marked
  `published_at_is_estimate` / "(date estimated)".
- No scheduler: a run is started by the CLI or the API.

## Future improvements

- Embeddings (or entity linking) for dedup across wording and currencies; a larger, human-labelled pair set with hard
  negatives.
- Source-reputation weights in ranking; more sources (with full text or article fetching).
- Scheduled runs (cron) and an edition history endpoint.
- A larger golden set for extraction quality, plus a prompt/model comparison table.
- A status claim (raised vs sought) checked directly by the verifier.

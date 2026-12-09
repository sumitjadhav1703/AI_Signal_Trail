# AGENT_PLAN.md — AI Engineer Trial: News Gathering & Digest Pipeline

> Paste this file into the repo root. Read it fully before writing any code.

## Priority cut line and time budget (read first)

Total time is about 12-18 hours (3 days x 4-6h). This plan is bigger than that if everything is built, so the cut line is explicit:

- **MUST (this is the brief; never cut):** ingestion (2 RSS + 1 HTML), cleaning, URL normalization + dedup, LLM structured extraction (4 sections), Layer 1 code grounding, filter + rank, `edition.md` + `edition.json`, the two API endpoints with SQLite, offline tests, run stats, README, `.env.example`, `examples/`, demo video.
- **SHOULD (differentiators, only if MUST is green):** Layer 2 LLM verifier (Phase 2b), deterministic evals (dedup F1, section accuracy, seeded-error test).
- **COULD (only with leftover time):** DeepEval LLM-judged metrics, model comparison table, prompt v1 vs v2 comparison.
- **Budget:** Day 1 = Phases 0-1. Day 2 = Phase 2 (+2b if green). Day 3 = Phase 3 + Phase 5; Phase 4 only with leftover time. Reserve the last 1.5h for README + video with NO new features.
- **If any phase overruns by more than 30 minutes, cut from SHOULD/COULD, never from MUST.**

**Agent reading guide:** read sections 0, 1, 1A and this section fully now. For each phase, re-read the sections that phase references before starting it.

## 0. Rules for the agent (non-negotiable)

1. **I must understand every line.** Prefer simple, boring, readable code over clever code. No metaprogramming, no unnecessary abstractions, no frameworks beyond the allowed stack.
2. **Explain data flow in the code.** Every module starts with a docstring in this format:
   ```
   """
   WHAT: one-line purpose
   INPUT:  <type> — where it comes from
   OUTPUT: <type> — where it goes next
   WHY:    the design decision in one or two lines
   """
   ```
   Comment the *why*, not the *what*. Add `# DATA: ...` comments wherever data changes shape.
3. **Work in phases (section 6). Stop after each phase**, show what was built, run the tests, and explain the key decisions in plain language. Wait for my "continue".
4. **Commit after every phase** with a clear message.
5. **Out of scope (do NOT build):** auth, multi-tenant, React/Next.js, vector DB clusters, message queues, multi-agent frameworks.
6. **Verify instead of assuming.** Use web search to confirm feed URLs, robots.txt, and current LLM SDK usage. Use the Context7 MCP (if available) for current FastAPI / Pydantic / httpx / SDK docs. Never invent API signatures.
7. **Tests must run offline** with no API keys: saved RSS/HTML fixtures and a mocked LLM.
8. If something is ambiguous, **ask me** instead of guessing.
9. **Test-driven development is mandatory** (section 6A). Tests first, then code.
10. **Every step goes through the independent reviewer agent** (section 6A). No phase is "done" until review findings are fixed or rejected with a written reason.
11. **Follow the code standards in section 6B.** Less code is better, but never at the cost of readability.

## 1. Stack

Python 3.11+. Use well-known libraries to write less code, but only where they replace code we would otherwise hand-write.

| Job | Use | Why |
|---|---|---|
| API | `fastapi`, `uvicorn` | required |
| Models / validation | `pydantic` v2, `pydantic-settings` | schemas + typed config from `.env` |
| HTTP | `httpx` + `tenacity` | timeouts; retries with 3 lines instead of a hand-written loop |
| RSS/Atom | `feedparser` | required |
| HTML parsing | `beautifulsoup4` + `lxml` | listing-page connector |
| Article text cleaning | `trafilatura` | strips navbars/ads/boilerplate; replaces most of `cleaning.py` |
| Similarity | `scikit-learn` (TF-IDF only), `rapidfuzz` | dedup |
| LLM calls | `langchain-core` + `langchain-openai` (pointed at Meta's OpenAI-compatible base URL; see 1A for the direct-SDK fallback) | `with_structured_output(PydanticModel)`, provider-agnostic, token usage in response metadata (tests use our own `FakeLLM`; cache is hand-written, see 4.4) |
| CLI | `typer` | tiny CLI, auto `--help` |
| Storage | stdlib `sqlite3` | no ORM needed for 1 table |
| Tests | `pytest`, `respx` (mock httpx), `hypothesis` (URL normalization only) | |
| Quality | `ruff` (lint + format), `mypy` | |

**Framework decisions (explain these in the README and the video):**
- **Use LangChain narrowly**: only for the chat model and `with_structured_output`, hidden behind `llm.py`. No chains-of-chains, no agents, no memory, no vector stores, no retrievers.
- **Do NOT use LangGraph.** The pipeline is a linear sequence of plain functions (`fetch → clean → dedup → extract → ground → rank → digest`). A graph framework adds hidden state and abstraction, and the brief lists complex orchestration frameworks as out of scope. `pipeline.py` should stay a ~40-line function anyone can read top to bottom.
- Do not add a library for something a 10-line function does clearly (e.g. URL normalization stays hand-written with `urllib.parse`, because I must be able to explain it).
- Pin versions in `requirements.txt`. Before using any LangChain API, check current docs (Context7 MCP / web search): its API changes often.

## 1A. LLM provider: Meta Model API (Muse models) and cost strategy

**Provider:** Meta Model API (https://dev.meta.ai). Facts seen on its docs/pricing page; the agent must re-verify them before coding because this API is new and changes:
- Base URL `https://api.meta.ai/v1`, bearer auth with `MODEL_API_KEY`, drop-in compatible with the OpenAI SDK.
- Meta recommends the **Responses API**; Chat Completions is reportedly also supported. Test which one works with structured output.
- Model catalog: https://dev.meta.ai/docs/models (list models via the API too; do not guess names).

**Model prices per 1M tokens (input / cached input / output), from the pricing page:**
| Model | Price | Notes |
|---|---|---|
| `muse-ember-1.1` | $0.07 / $0.002 / $0.35 | cheapest; "efficient execution model"; **default candidate for extraction** |
| `muse-ember-1.0` | $0.10 / $0.004 / $0.50 | older |
| `muse-spark-1.3-contributor` | $0.10 / $0.002 / $0.20 | stronger model, cheap, but inputs/outputs are **used to improve Meta's products** |
| `muse-spark-1.3` | $1.25 / $0.15 / $4.25 | stronger, not used for training; **default candidate for the eval judge** |
| `muse-wonder-1.0` | $4.00 / $0.20 / $20.00 | do not use |

**Data rule:** only public news text and public URLs are ever sent to any model. Never send private data (keys, personal info, my files). **I approve using the `-contributor` models** (`muse-spark-1.3-contributor` is the cheap strong option); include them in the model comparison.

**Model selection = cheapest model that passes, measured, not guessed:**
1. Run the same ~10 saved clusters (later the golden set from 6C) through `muse-ember-1.1` and `muse-spark-1.3` (and optionally a `-contributor` model).
2. Compare: schema-valid rate, section accuracy, grounding pass rate, cost per cluster.
3. Choose the cheapest model meeting the thresholds in `config.py` (e.g. schema-valid >= 95%). Record the comparison table in the README.
4. Rough cost: ~2,000 input + ~300 output tokens per cluster is about $0.0003 on Ember. A 100-cluster run costs cents. **Cost is not the constraint; reliability is.** Do not spend hours optimizing price.

**Cost-saving habits that matter:**
- Reasoning models bill reasoning tokens as output. Extraction is a simple task: set the **lowest reasoning effort** (check the docs for the exact parameter, e.g. `minimal`) and set `max_output_tokens`.
- Put the static system prompt and schema instructions FIRST and the variable article text LAST so implicit prompt caching (cached-input price) applies.
- Use the response cache in `llm.py` and `--offline` fixtures during development, so most runs cost nothing.

**Do NOT use** Meta's built-in **web search grounding** tool in the pipeline. Our facts must come only from the fetched source text so `grounding.py` can verify them; a search tool would let the model add outside facts. Also do not use Muse Code or the multi-agent cookbook (out of scope).

**Phase 0 smoke test (agent must do this and report):**
1. Call the models endpoint; list available model IDs.
2. One structured-output call to `muse-ember-1.1` with a tiny Pydantic model, via LangChain `ChatOpenAI(base_url=..., api_key=MODEL_API_KEY)`. Try `use_responses_api=True` and plain Chat Completions; try `method="json_schema"`, then JSON mode + Pydantic validation + one retry.
3. If LangChain cannot drive Meta's endpoint cleanly, call the OpenAI SDK directly from `llm.py` (e.g. `responses.parse` / `chat.completions.parse` with the Pydantic class). The rest of the pipeline only sees `llm.py`, so this swap is local.
4. Check `usage` in the response so `stats.py` can compute tokens and cost.
5. Write down in the README exactly which combination works.

**Known risk:** third-party listings claim `muse-ember-1.0` does NOT support structured outputs while `muse-ember-1.1` does. Verify per model with the smoke test; never assume.

**Schema-compatibility fallback:** if the nested `anyOf`/`oneOf` discriminated union fails or quality is poor, use ONE flat model (`section` enum + optional fields) and convert it to the proper union class in plain Python right after parsing. The rest of the pipeline stays unchanged.

**Free fallbacks** if credit runs out: Groq free tier, Gemini free tier, or local Ollama (verify current limits first). The provider is selected in `.env`, so code does not change.

**`.env.example`:** `LLM_BASE_URL=https://api.meta.ai/v1`, `MODEL_API_KEY=`, `LLM_MODEL=muse-ember-1.1`, `LLM_REASONING_EFFORT=minimal`, `JUDGE_MODEL=muse-spark-1.3`, `DEEPEVAL_TELEMETRY_OPT_OUT=1`. Never commit real keys. Keep a price table in `config.py` for the cost estimate and label it an estimate.

## 2. Folder layout

```
newsdigest/
  config.py        # sources list, thresholds, prices, paths (single place to tune)
  models.py        # ALL Pydantic models (the "dictionary" of the project)
  connectors/
    base.py        # Connector interface: fetch() -> list[RawArticle]
    rss.py         # RSS/Atom connector
    html_page.py   # HTML listing-page connector
  cleaning.py      # HTML -> clean_text (thin wrapper around trafilatura)
  urls.py          # URL normalization
  dedup.py         # cluster duplicate stories
  llm.py           # extract_structured() (wraps LangChain chat model), JSON-file cache, token/cost tracking
  prompts.py       # system/user prompt templates
  extract.py       # cluster -> ExtractedItem (structured output)
  grounding.py     # LAYER 1: deterministic code checks against source text
  verify_llm.py    # LAYER 2: second-opinion LLM verifier (can only add flags)
  rank.py          # filter + score + pick top items
  digest.py        # build edition.md + edition.json
  storage.py       # SQLite: save/load editions
  stats.py         # RunStats counters + cost estimate
  pipeline.py      # orchestrates all stages, writes debug dumps
  api.py           # FastAPI app
  cli.py           # python -m newsdigest.cli run [--offline] [--dry-run] [--until STAGE]
                   # --offline = saved HTTP fixtures + cached/fake LLM; prints a loud
                   # 'OFFLINE / FAKE LLM' banner so mock output is never mistaken for a real run
tests/
  fixtures/        # saved rss xml, html pages, mocked llm json
  test_*.py
examples/          # edition.md, edition.json (committed)
debug/             # per-stage JSON dumps (gitignored)
evals/             # OPTIONAL quality evaluation (see 6C): golden set, metrics, judge, run.py, report.md
docs/              # review_log.md
README.md  .env.example  .gitignore  requirements.txt  requirements-dev.txt  pyproject.toml (ruff/mypy/pytest config)
```

## 3. Data flow (the whole system on one screen)

```
Sources (2+ RSS, 1 HTML)
   │ connectors.fetch()
   ▼
RawArticle[]            title, url, published_at, source_name, raw_html
   │ cleaning + urls.normalize()
   ▼
Article[]               + clean_text, normalized_url        → debug/01_articles.json
   │ dedup.cluster()
   ▼
StoryCluster[]          1 story = N articles, source_urls[]  → debug/02_clusters.json
   │ extract (LLM, JSON schema)
   ▼
ExtractedItem[]         section + fields + evidence_quote    → debug/03_extracted.json
   │ grounding.verify()            (Layer 1: code checks)
   ▼
ExtractedItem[]         + grounding_score, needs_review      → debug/04_grounded.json
   │ verify_llm.check()            (Layer 2: optional, can only ADD flags)
   ▼
ExtractedItem[]         + checks.llm, status                 → debug/04b_verified.json
   │ rank.filter_and_rank()
   ▼
RankedItem[] (top N)                                         → debug/05_ranked.json
   │ digest.build()
   ▼
edition.md + edition.json + RunStats → SQLite → GET /editions/latest
```

Each item keeps `cluster_id` and `article_ids` so any published line can be traced back to its raw source (data lineage).

## 4. Key design decisions (I must be able to defend these)

### 4.1 URL normalization (`urls.py`)
Lowercase scheme+host, drop fragment, strip tracking params (`utm_*`, `fbclid`, `gclid`, `mc_cid`, `mc_eid`, `ref`, `ref_src`, `source`), sort remaining params, remove trailing slash, drop default ports. Pure function, heavily unit-tested. Exact-URL duplicates are merged here before similarity clustering.

### 4.2 Deduplication (`dedup.py`)
- Stage 1: same normalized URL → merge.
- Stage 2: similarity clustering for "same event, different outlet":
  - Compare within a time window (default 72h).
  - Score = weighted combo of title similarity (`rapidfuzz.token_set_ratio`) and TF-IDF cosine on `title + first ~800 chars of clean_text`.
  - Plus a cheap **entity/number overlap** boost (shared capitalized names, shared amounts like `$25M`) — this catches funding stories that are worded differently.
  - Cluster with union-find (single-link) above a threshold in `config.py`. **Known risk:** single-link can chain unrelated stories (A~B, B~C, so A and C merge). Mitigate with the time window, a maximum cluster size in `config.py`, and a fixture that proves a chain case stays split (or log + split oversized clusters).
- Output: cluster with `primary_article` (longest clean_text or most reputable source) and all `source_urls`.
- Include a fixture with known duplicate pairs and known near-misses (same company, different event) to prove the threshold. Document the false-positive vs false-negative trade-off in the README.
- Optional upgrade (README "future work" only, don't build): embeddings.

### 4.3 Models (`models.py`)
- `RawArticle`, `Article`, `StoryCluster`.
- Extraction output is a **discriminated union on `section`**:
  - `FundraisingItem`: company, round, amount, investors[], summary
  - `TalentMoveItem`: person, previous_role, new_role, summary
  - `HiringItem`: company, stage, notable_roles[], apply_or_source_url, summary
  - `SpotlightItem`: company, what_they_do, why_it_matters (only for rich multi-source stories, see 4.11)
  - `IrrelevantItem`: reason  ← lets the LLM drop off-topic stories explicitly
- Common fields on every item: `headline`, `source_urls` (non-empty), `evidence_quote`, `confidence` (0–1), `needs_review: bool = False`, `cluster_id`.
- Missing facts are `None`, never guessed. Validators reject empty `source_urls`.

### 4.4 LLM extraction (`llm.py`, `prompts.py`, `extract.py`)
- `llm.py` builds the LangChain chat model (provider chosen via `.env`) and exposes `extract_structured(prompt, schema)`, which internally uses `with_structured_output(ExtractionResult)` where `ExtractionResult` wraps the discriminated union. `extract.py` and `verify_llm.py` only call `extract_structured`, never LangChain directly. **Test boundary:** `llm.py` exposes ONE small function/class method, e.g. `extract_structured(prompt, schema) -> (parsed_model, usage)`. Tests inject a hand-written `FakeLLM` with the same method that returns canned fixture output. Do not rely on LangChain's built-in fake chat models for this: they may not support `with_structured_output` (verify before using any).
- Structured output via LangChain `with_structured_output` (uses the provider's native JSON-schema / tool-calling underneath). temperature=0.
- Prompt rules: use ONLY the provided source text; if a field isn't stated, return null; never infer amounts or investors; copy one short **verbatim** `evidence_quote` from the source supporting the key fact; if off-topic, return `irrelevant`.
- On Pydantic validation failure: retry once with the error message appended; if it still fails, log + skip the cluster (never crash the run).
- Truncate each cluster's text to a token budget (primary article + short snippets of others).
- Cache LLM responses with a tiny hand-written JSON-file cache in `llm.py` (key = hash of model + prompt + schema name; ~15 lines; easy to explain; no extra dependency like `langchain-community`). Read token usage from the response metadata for `stats.py`.

### 4.5 Grounding / anti-hallucination (`grounding.py`)
Layer 1 = deterministic code checks, no LLM call:
1. `source_urls` must be a subset of the cluster's real URLs; strip any URL the LLM invented. Empty → drop item.
2. `evidence_quote` must appear in the source text (whitespace/case/quote-normalized). Fail → needs_review.
3. Key facts must appear in source text: amount (normalize `$25M` / `25 million` / `$25,000,000`), company, person, each investor. Compute `grounding_score = facts_found / facts_checked`.
4. Hiring: `apply_or_source_url` must be one of the source URLs or a link found in the source page.
5. `needs_review = True` if score < threshold, evidence missing, or `confidence` low (the LLM's self-reported confidence is poorly calibrated; treat it as a weak signal only). Needs-review items are **demoted in ranking, flagged in the output, not silently published as fact**.
Unit tests for amount normalization and each failure mode.

### 4.5b Layer 2: LLM verifier (second opinion, build AFTER Layer 1 works)
Layer 1 (code) is strict but literal: it cannot tell that "raised $20M" and "is seeking $20M" differ, or that a number belongs to a different company. Layer 2 covers meaning.
- **Different model from the extractor, whichever models won the comparison in 1A** (e.g. extractor `muse-ember-1.1`, verifier `muse-spark-1.3-contributor`; if the extractor ends up being a Spark model, use Ember or another Spark variant for verification). Same model = same blind spots. Record both model names in `edition.json` run info.
- **Input is small:** the item's claims (company, amount, round, investors, person, roles) plus only the relevant source snippets (sentences around matched facts), not the whole article.
- **Output is a strict schema:** per claim `supported | unsupported | unclear`, a short reason, and a verbatim `evidence_quote`. temperature 0.
- **The verifier's own quote must pass the same substring check** from Layer 1, so the verifier cannot invent evidence either.
- **One-way rule:** Layer 2 can only ADD `needs_review`; it can never clear a flag set by Layer 1. "Both agree" is not proof of truth, it just means two checks found no problem.
- Skip items Layer 1 already hard-failed (no wasted calls). Mock the verifier LLM in unit tests.
- Final per-item record in `edition.json`: `checks: {code: {...}, llm: {...}}`, `status: verified | needs_review`, so the demo can show both layers.
- **Measure it (seeded-error test, in `evals/`):** take ~20 correct cards, create corrupted copies (wrong amount, swapped company, invented investor, wrong round, "seeking" turned into "raised"). Report catch rate for code only, LLM only, and both, plus the false-flag rate on the correct cards. Report honestly where each layer misses.

### 4.6 Filter & rank (`rank.py`)
Drop `irrelevant`, items older than N days, and items with empty source_urls. Score = recency decay + number of independent sources + grounding_score + small section weight − needs_review penalty. Keep top N overall with a per-section cap so one section doesn't dominate. Weights live in `config.py`.

### 4.7 Digest (`digest.py`)
- `edition.json`: `{edition_id, generated_at, sections: {fundraising:[], talent_moves:[], hiring:[], spotlight:[]}, run_stats}` — stable, documented keys for a frontend.
- `edition.md`: title, date, short intro, one heading per section, each item = bold headline, 1–3 sentence summary, key facts, source links; `⚠ needs review` marker where flagged. Deterministic (no extra LLM call needed).

### 4.8 API + storage (`api.py`, `storage.py`)
- `POST /editions/generate` → runs pipeline (query param `offline=true` to use fixtures), stores edition in SQLite, returns edition_id + run_stats.
- `GET /editions/latest` → latest stored edition (json), `?format=md` returns markdown. 404 with clear message if none.
- `GET /health` (optional, trivial).
- `generate` runs synchronously (a real run may take about a minute: fine for a local demo; say so in the README).

### 4.9 Stats (`stats.py`)
Counters: articles_fetched (per source), fetch_errors, duplicates_merged, clusters, items_extracted, irrelevant_dropped, needs_review, items_published, llm_calls and tokens_in/out (per role: extract / verify), estimated_cost_usd (price table in config), runtime_seconds. Logged at end of run, saved in edition.json and SQLite.

### 4.10 Resilience
Per-source try/except (one failing source never kills the run), httpx timeouts + 1–2 retries, a real User-Agent, respect robots.txt for the HTML source, graceful handling of missing `published_at` (fallback: fetch time, flagged), missing title, empty text, non-UTF8, and malformed feeds.

### 4.11 Fetch policy (keeps runtime and cost bounded)
- RSS items often carry only a short summary. Use `content:encoded`/summary if it is long enough (threshold in `config.py`, e.g. 500 chars); otherwise fetch the article page and clean it with `trafilatura`. Respect robots.txt (`urllib.robotparser`), send a User-Agent, sleep briefly between requests, and cache fetched pages for development.
- Cap `MAX_ARTICLES_PER_SOURCE` (e.g. 20) so a run stays fast and cheap.
- Hiring source: the YC jobs page lists short posts that link to external company pages. Fetch the linked page under the same rules to get roles/stage. If it cannot be fetched, extract from the listing text only and mark the item low confidence.
- `SpotlightItem` is only for rich stories (cluster has 2+ sources or long text), as the brief says; the prompt and `rank.py` must enforce this.

## 5. Sources (agent: VERIFY each is live; save fixtures)

- RSS/Atom ×2+: a major tech/startup news feed (e.g. TechCrunch), a funding-focused feed (e.g. Crunchbase News), optionally Hacker News frontpage RSS. Confirm current URLs by fetching them.
- HTML ×1: `https://news.ycombinator.com/jobs` (YC startups hiring — feeds the Hiring section). If unsuitable or disallowed, pick another stable public startup-jobs/blog page and tell me why.
- Save one real sample of each as `tests/fixtures/` so tests never touch the network.

## 6. Phases (stop after each; each phase follows the TDD + reviewer loop in 6A)

**Phase 0 — Setup (~30 min):** repo, venv, deps, `.env.example`, `.gitignore`, folder skeleton, `config.py`, `models.py`. LLM provider is decided (Meta Model API, section 1A): run the smoke test and report which API style and structured-output method works.
**Phase 1 — Ingestion (Day 1):** connectors, cleaning, url normalization, dedup, debug dumps 01/02. *Done when:* `cli run --offline --until dedup` prints fetched/merged/cluster counts and tests pass.
**Phase 2 — Extraction & grounding (Day 2):** llm.py, prompts, extract, grounding, rank, debug dumps 03–05. *Done when:* mocked run yields ranked items; a hallucinated amount in a fixture gets `needs_review`.
**Phase 2b — Layer 2 LLM verifier (SHOULD; only if Phase 2 is green by the end of Day 2):** section 4.5b, `verify_llm.py`, debug dump 04b, mocked-verifier tests.
**Phase 3 — Digest, API, tests (Day 3):** digest, storage, API, stats, full test suite, `examples/` outputs generated from a real run.
**Phase 4 — Evaluation (~2-3h, ONLY if Phases 1-3 are green and tests pass):** section 6C. If time is short, do the deterministic metrics (Step 2) and skip DeepEval.
**Phase 5 — Polish (last ~2h):** README, final real run for `examples/`, demo rehearsal.

## 6A. Working method: TDD + independent reviewer loop

### Test-driven development (per unit of work, not per phase)
1. **RED:** write tests from this spec first (not from the implementation). Run them. They must fail for the right reason. Commit as `test: ...`.
2. **GREEN:** write the minimum code to pass. No extras.
3. **REFACTOR:** clean up with tests green. Run `ruff` and `mypy`.
4. **Edge-case pass:** for each function list inputs that could break it (empty, None, huge, unicode, malformed, duplicate, out-of-order dates) and add a test for each.
5. **Sanity-check the tests:** deliberately break the code once (e.g. flip a threshold or remove utm stripping) and confirm a test fails. A test that can't fail is worthless.
6. Bugs found later → write the failing regression test first, then fix.

### Independent reviewer agent (fresh context, read-only, adversarial)
Create a separate reviewer (e.g. Claude Code subagent in `.claude/agents/reviewer.md` with read-only tools, or a separate session, ideally a different model than the builder). It must NOT share the builder's reasoning, only the files, the spec, and the diff.

**Reviewer prompt core:** "You are a skeptical senior engineer. Your job is to find bugs, wrong assumptions, hidden complexity, and anything a beginner could not explain. Do not praise. Do not rewrite code. For each finding give: severity (blocker/major/minor), location, why it is wrong, and a minimal repro or failing test idea. If you claim a bug, try to demonstrate it by running code or tests. If you find nothing, list exactly what you checked."

**Review gates (every phase and every major module):**
| Gate | When | Reviewer checks |
|---|---|---|
| G1 Design | before writing tests/code | interfaces, data shapes, thresholds, missed edge cases, over-engineering, conflicts with the brief or scope guardrails |
| G2 Tests | after RED | do tests reflect the spec? missing edge cases? tests that cannot fail? over-mocking? |
| G3 Code | after GREEN/REFACTOR | bugs, error handling, hallucination/grounding holes, readability, missing `WHAT/INPUT/OUTPUT/WHY` docstrings, dead code |
| G4 Phase end | before I say "continue" | adversarial pass: feed weird/malformed fixtures through the whole phase; try to make it crash or publish a wrong fact |

**Loop rules:**
- Builder answers every finding with **FIXED** (plus the commit/test) or **REJECTED** (plus a concrete reason). No silent ignoring.
- Time-box each gate to about 15 minutes; for small modules combine G2 and G3 into one review. Max **2 review rounds** per gate. Anything still disputed goes to me with both sides stated briefly. I decide.
- Log everything in `docs/review_log.md` (gate, findings, resolution). This is evidence for the review call and the README.
- The reviewer is also an LLM and can be wrong or share the builder's blind spots. Findings are leads to verify, not truth. Reproduce before fixing.

## 6B. Code standards

- Format and lint with `ruff`; type hints on every function; `mypy` clean on `newsdigest/`.
- Small functions (aim for under ~30 lines), one job each. Pure functions wherever possible (`urls`, `dedup` scoring, `grounding` checks, `rank`) so they are trivial to test.
- Clear names over short names. No single-letter variables outside comprehensions.
- Google-style docstrings on public functions; the `WHAT/INPUT/OUTPUT/WHY` header on every module.
- No bare `except`, no `print` (use `logging`), no global mutable state, no magic numbers (put them in `config.py`), no dead or commented-out code.
- Explicit data shapes: functions take and return Pydantic models or typed dicts, never loose tuples.
- Prefer the standard library and the libraries in section 1. Every new dependency needs a one-line justification in the README.
- Comments explain *why* and *where the data goes next*, written for a beginner.

## 6C. Evaluation (DeepEval + deterministic metrics) — OPTIONAL, after Phases 1-3 are green

**Purpose:** prove the pipeline is good with numbers, and show I can measure and improve LLM output. This is an extra, not a replacement for unit tests.

**Hard rules:**
- Unit tests (`tests/`) stay offline, with no keys. Evals live in `evals/`, run manually (`python -m evals.run`), and may call real LLMs.
- DeepEval goes in a separate dev/eval requirements file. The pipeline code must never import it.
- Pin the DeepEval version and verify its current API in the docs before coding. Set `DEEPEVAL_TELEMETRY_OPT_OUT=1`.
- **DeepEval defaults to an OpenAI judge and needs an OpenAI key.** Do not use the default. Write a small custom judge class (subclass `DeepEvalBaseLLM`, wrapping `muse-spark-1.3` on Meta Model API, or a free Groq/Gemini model for a more independent judge) and pass `model=judge` to every metric.
- **The judge model must be different from the extraction model** (a model grades its own output too kindly). State which models were used in the report.
- Cap eval spend: run on the golden set only, with the cache on.

**Step 1 — Golden set (the most valuable part, I do it by hand with agent help):**
`evals/golden/` with ~20-30 story clusters from saved fixtures, each labelled by me: expected `section` (or `irrelevant`), key facts (company, amount, person, etc.), and for dedup a list of article pairs labelled `same_story` / `different_story`. The agent must not auto-generate labels with an LLM and then grade against them (that is circular); it may only prepare the template for me to fill.

**Step 2 — Deterministic metrics (no LLM, primary evidence):**
- Dedup: precision / recall / F1 on labelled pairs, per threshold (a small sweep table that justifies the chosen threshold).
- Classification: section accuracy + confusion matrix.
- Field accuracy: exact/normalized match on amount, company, person.
- Schema-valid rate, `needs_review` rate, grounding pass rate, URL-validity rate (all source_urls belong to the cluster).

**Step 3 — DeepEval LLM-judged metrics (keep to 3-4):**
- `FaithfulnessMetric` or `HallucinationMetric`: item summary vs the source text as context.
- `GEval` "Editorial quality": concise, neutral tone, no hype, headline matches the facts.
- `GEval` "Completeness": key facts present in the summary.

**Step 4 — Meta-check the judge:** hand-check ~10 judged cases and report how often I agree with the judge. Also compare: do the deterministic grounding flags and DeepEval faithfulness scores agree? Report disagreements honestly.

**Step 5 — Iterate with evidence:** version the prompt (`PROMPT_VERSION` in `prompts.py`). Run evals for v1 and v2 and put a before/after table in `evals/report.md` and the README. One real improvement with numbers is worth more than ten metrics.

**Report must be honest:** small golden set, one judge model, no statistical significance claims. State limits in the README.

**Review gates:** the reviewer agent also checks the evals (label leakage, same-model judging, cherry-picked examples, circular metrics).

## 7. Tests (all offline)

`test_urls` (utm stripping, fragments, ordering) · `test_cleaning` (nav/ads removed, missing fields) · `test_dedup` (true duplicates merge, near-miss stays separate, threshold boundary) · `test_models` (valid/invalid LLM JSON, empty source_urls rejected, union discrimination) · `test_extract` (mock LLM, retry-on-invalid) · `test_grounding` (amount normalization, invented URL stripped, fake amount flagged) · `test_rank` · `test_digest` (md/json shape) · `test_api` (FastAPI TestClient: generate then latest, 404 case) · `test_pipeline_offline` (end-to-end with fixtures).

## 8. README must contain

Overview + the data-flow diagram · setup/run (`.env.example` explained, `--offline` mode) · how dedup works + threshold trade-off · how the two-layer fact-check works + its limits · schema reference · API examples (curl) · sample output pointers · stats example · known limitations · future improvements (embeddings, source-reputation weights, scheduled runs, more sources, larger golden set).

## 9. Demo video outline (3–5 min)

0:00 problem + architecture (30s) → 0:30 live run, show stats (60s) → 1:30 open `debug/02_clusters.json`, show a merged story and a near-miss kept apart (60s) → 2:30 show a flagged `needs_review` item and explain the two fact-check layers, code then LLM (60s) → 3:30 hit `GET /editions/latest`, show edition.md (30s) → 4:00 tests passing + eval report table (before/after prompt, dedup F1) + limitations (30s).

## 10. Final checklist

- [ ] README + `.env.example`
- [ ] `examples/edition.md` and `examples/edition.json` committed
- [ ] `pytest` passes with no API keys
- [ ] `POST /editions/generate` and `GET /editions/latest` work
- [ ] Stats logged: fetched / duplicates merged / published / tokens / cost
- [ ] Two-layer fact-check: code (Layer 1) + LLM verifier (Layer 2, one-way flags only), both shown in `edition.json`
- [ ] `ruff` and `mypy` clean
- [ ] `docs/review_log.md` shows review gates G1-G4 for each phase
- [ ] No LangGraph / agents / vector DB in the code; LangChain used only as described in section 1
- [ ] LLM provider verified with a smoke test; working structured-output method documented
- [ ] (If done) `evals/report.md` with deterministic metrics, DeepEval metrics, judge model != extraction model, honest limitations
- [ ] DeepEval not imported anywhere in `newsdigest/`
- [ ] No secrets in git: `.env` ignored and history scanned before pushing
- [ ] `--offline` runs print the OFFLINE / FAKE LLM banner; `examples/` come from a real run
- [ ] I can explain every file without reading it

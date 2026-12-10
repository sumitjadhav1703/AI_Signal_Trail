# News Digest Pipeline — rules for every agent

Brief: `AI Engineer Intern — 3-Day Trial Task.pdf`. Full spec: `AGENT_PLAN.md` (read ONLY the sections the current phase names).
Progress tracker: `PROGRESS.md` — read at phase start, update at phase end.
Where this file and AGENT_PLAN.md disagree, THIS file wins (decisions made with the user).

## Scope (never cut MUST)
- MUST: 2 RSS + 1 HTML connectors, clean_text, URL normalize + dedup clusters, LLM structured extraction
  (4 sections + irrelevant), Layer 1 code grounding (needs_review), filter + rank, edition.md + edition.json,
  POST /editions/generate + GET /editions/latest (SQLite), run stats (fetched, merged, published, tokens, cost),
  offline tests, README, .env.example, examples/, demo video.
- SHOULD: Layer 2 LLM verifier (only ADDS needs_review), dedup P/R/F1 sweep, seeded-error test.
- OUT: auth, multi-tenant, React, vector DB, queues, LangChain/LangGraph/agent frameworks, DeepEval, web-search grounding.
- Phase overruns > 30 min: cut SHOULD, never MUST.

## Stack
Python 3.13 (uv venv). fastapi, uvicorn, pydantic v2, pydantic-settings, httpx + tenacity, feedparser,
beautifulsoup4 + lxml, trafilatura, scikit-learn (TF-IDF only), rapidfuzz, openai SDK (Meta base URL), typer,
stdlib sqlite3, pytest, ruff, mypy. Any new dependency needs a one-line reason in README.

## Decided with the user (Phase 0)
- Sources: Crunchbase News RSS + EU-Startups RSS (both carry full article text in the feed) + HN Jobs HTML (`news.ycombinator.com/jobs`). No TechCrunch.
- Schema: ONE flat Pydantic model for extraction (`section` enum + optional per-section fields), used end to end.
  Meta rejects discriminated unions (`'oneOf' is not permitted`). See docs/decisions.md.
- LLM call style that works: `client.chat.completions.parse(..., response_format=Model, reasoning_effort="minimal", max_completion_tokens=N)`.

## LLM
- Base URL `https://api.meta.ai/v1`, key `MODEL_API_KEY` in `.env`. Never read, print, log or commit the key.
- Extractor `muse-ember-1.1`; verifier must be a DIFFERENT model. temperature 0, lowest reasoning effort, max output tokens set.
- Only `llm.py` talks to the model, via the OpenAI SDK directly (no LangChain):
  `extract_structured(prompt, schema) -> parsed model + usage`. Tests inject a hand-written `FakeLLM`.
- Static instructions first, article text last (prompt caching). Tiny JSON-file response cache.
- Validation fails: retry once with the error appended; still fails: log + skip the cluster. Never crash the run.
- Only public news text and public URLs are sent to the model.
- Missing facts are null, never guessed or inferred. `temperature=0` is accepted by both models (verified live).

## Fetching
- Real User-Agent, httpx timeouts + 1-2 retries (tenacity), check robots.txt (`urllib.robotparser`), `MAX_ARTICLES_PER_SOURCE` cap.
- One failing source never kills the run. Missing date -> fetch time + flag; missing title / empty text / bad encoding handled.
- HN has Crawl-delay 30: fetch it once per run. Development uses `--offline` (saved fixtures), so no HTTP disk cache.

## Code rules
- Simple, boring, readable. A beginner must be able to explain every line. No metaprogramming, no clever abstractions.
- Every module starts with this docstring:
  ```
  """
  WHAT: one-line purpose
  INPUT:  <type> — where it comes from
  OUTPUT: <type> — where it goes next
  WHY:    the design decision in one or two lines
  """
  ```
- Add `# DATA: ...` comments where data changes shape. Comment the why, not the what.
- Functions under ~30 lines, type hints everywhere, all Pydantic models in `models.py`, no loose tuples.
- No bare `except`, no `print` (use `logging`), no global mutable state, no magic numbers (put in `config.py`), no dead code.
- Pure functions for urls, dedup scoring, grounding checks, rank.
- Pipeline = one plain linear function: fetch -> clean -> dedup -> extract -> ground -> verify -> rank -> digest.

## Grounding (anti-hallucination)
- `source_urls` must be a subset of the cluster's real URLs (compare NORMALIZED urls; publish normalized): strip invented ones; empty -> drop the item.
- `evidence_quote` must appear in source text (whitespace/case/quote normalized), else needs_review.
- amount / company / person / investors must appear in source text -> `grounding_score = found / checked`.
- needs_review if score low, evidence missing, or confidence low. Flagged items are demoted + marked, never published as fact.
- Layer 2 verifier can only ADD flags, never clear them. Its own quote must pass the same substring check.
- Spotlight only for rich MULTI-SOURCE stories (2+ outlets; brief wording). "Long text" was dropped in Phase 2 review: every RSS article passed it. edition.json section keys: fundraising, talent_moves, hiring, spotlight
  (map enum `talent_move` -> key `talent_moves` in digest). `status` is derived from needs_review in the digest.

## Workflow (every phase)
1. Main agent: re-read this file, PROGRESS.md and the named AGENT_PLAN sections; write a ~10-line phase brief.
2. `tester` agent: tests + fixtures first (RED). Commit `test: ...`.
3. `coder` agent: minimum code to GREEN; ruff + mypy + pytest clean.
4. Break-it check: break one rule on purpose, confirm a test fails, revert.
5. `reviewer` agent: end-of-phase review -> `docs/review_log.md`. Every finding answered FIXED or REJECTED + reason. Max 2 rounds.
6. Update PROGRESS.md, commit `feat(phaseN): ...`, STOP and explain to the user; wait for "continue".
- Tests always offline: fixtures in `tests/fixtures/`, FakeLLM, no keys. `--offline` CLI prints an `OFFLINE / FAKE LLM` banner.
- Verify, don't assume: check feed URLs, robots.txt and API docs on the web before coding. Ambiguous -> ask the user.

## Commands
```
uv venv -p 3.13 && source .venv/bin/activate && uv pip install -r requirements-dev.txt
pytest -q
ruff check . && ruff format --check . && mypy newsdigest
python -m newsdigest.cli run --offline [--until dedup]
uvicorn newsdigest.api:app --reload
```

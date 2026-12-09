# PROGRESS.md — "nothing forgotten" tracker

Tick a box only with evidence (test name, command, or file). Reviewer reports any unticked MUST item of a finished phase.

## Phase 0 — Setup
- [ ] git repo, .gitignore (.env, debug/, .venv, caches ignored)
- [ ] CLAUDE.md, PROGRESS.md, .claude/agents/{tester,coder,reviewer}.md, docs/review_log.md
- [ ] uv venv (Python 3.13), requirements.txt, requirements-dev.txt, pyproject.toml (ruff/mypy/pytest)
- [ ] .env.example (no real key)
- [ ] Feed URLs + robots.txt verified; one real fixture per source saved in tests/fixtures/
- [ ] Meta API smoke test: models listed, structured-output call works, usage read; result written in README notes
- [ ] config.py + models.py with tests (test_models)

## Phase 1 — Ingestion (MUST)
- [ ] RSS connector x2, HTML connector x1 (one failing source never kills the run)
- [ ] clean_text via trafilatura; missing title / date / empty text handled
- [ ] urls.normalize (utm_*, fbclid, gclid, ref, fragment, port, trailing slash, sorted params)
- [ ] dedup: exact URL merge + similarity clusters (time window, max cluster size, entity/number boost)
- [ ] fixtures: true duplicate pair, near-miss (same company, different event), chain case
- [ ] debug/01_articles.json, debug/02_clusters.json
- [ ] `cli run --offline --until dedup` prints fetched / merged / cluster counts

## Phase 2 — Extraction & grounding (MUST)
- [ ] llm.py (OpenAI SDK, FakeLLM injectable, JSON cache, usage), prompts.py (PROMPT_VERSION)
- [ ] extract.py: retry once on invalid output, then skip
- [ ] grounding.py: URL subset, evidence substring, amount normalization, fact checks, grounding_score, needs_review
- [ ] rank.py: drop irrelevant/old/empty, score, per-section cap, Spotlight only for rich stories
- [ ] fixture with hallucinated amount -> needs_review
- [ ] debug/03, 04, 05 dumps

## Phase 2b — Layer 2 verifier (SHOULD)
- [ ] verify_llm.py, different model, one-way flags, quote substring check, mocked tests, debug/04b

## Phase 3 — Digest, API, stats (MUST)
- [ ] digest.py -> edition.md + edition.json (stable keys, needs-review marker)
- [ ] storage.py (SQLite), api.py (POST /editions/generate, GET /editions/latest, ?format=md, 404)
- [ ] stats.py: fetched per source, errors, merged, clusters, extracted, irrelevant, needs_review, published, tokens, cost, runtime
- [ ] test_api, test_pipeline_offline
- [ ] examples/edition.md + examples/edition.json from a REAL run

## Phase 4 — Small evals (SHOULD)
- [ ] dedup pairs labelled by USER; P/R/F1 threshold sweep
- [ ] seeded-error catch rate (code only / LLM only / both) + false-flag rate

## Phase 5 — Polish (MUST)
- [ ] README: overview + data flow, setup, .env, --offline, dedup + trade-off, two-layer check + limits, schema, curl examples, stats example, limitations, future work, dependency reasons, why OpenAI SDK not LangChain
- [ ] ruff + mypy clean, pytest green with no keys
- [ ] secrets scan of git history
- [ ] final reviewer audit against PDF brief + AGENT_PLAN §10
- [ ] demo video recorded (user)

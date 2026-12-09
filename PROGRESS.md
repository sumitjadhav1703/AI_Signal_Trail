# PROGRESS.md — "nothing forgotten" tracker

Tick a box only with evidence (test name, command, or file). Reviewer reports any unticked MUST item of a finished phase.

## Phase 0 — Setup
- [x] git repo, .gitignore (.env, debug/, .venv, caches ignored)
- [x] CLAUDE.md, PROGRESS.md, .claude/agents/{tester,coder,reviewer}.md, docs/review_log.md
- [x] uv venv (Python 3.13), requirements.txt, requirements-dev.txt, pyproject.toml (ruff/mypy/pytest)
- [x] .env.example (no real key)
- [x] Feed URLs + robots.txt verified; one real fixture per source saved in tests/fixtures/
- [x] Meta API smoke test: models listed, structured-output call works, usage read; result in docs/decisions.md (copy into README in Phase 5)
- [x] config.py + models.py with tests (79 passed: test_models, test_config; conftest env guard)

## Phase 1 — Ingestion (MUST)
- [x] RSS connector x2, HTML connector x1 (one failing source never kills the run) — test_connectors, test_one_failing_source_does_not_stop_the_others, live fetch 10/10/20
- [x] clean_text via trafilatura (favor_recall); missing title / date / empty text / unsafe URL handled — test_cleaning
- [x] urls.normalize — test_urls (break-it: removing utm_ fails 3 tests)
- [x] dedup: exact URL merge + similarity (time window, same-source rule, complete-link, size cap, entity/amount + title-subject boost) — test_dedup
- [x] fixtures: duplicates (Acme, Kyutai, Helix), near-misses (CFO, Trame/Burger, Nvidia-backed, Seed), chain case, all also scored in a realistic run
- [x] debug/01_articles.json, debug/02_clusters.json — test_pipeline_offline
- [x] `cli run --offline --until dedup` prints fetched / merged / cluster counts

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

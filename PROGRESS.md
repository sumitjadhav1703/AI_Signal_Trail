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
- [x] llm.py (OpenAI SDK, FakeLLM injectable, JSON cache, usage), prompts.py (PROMPT_VERSION) — test_llm, test_prompts; PROMPT_VERSION v2 recorded in RunStats
- [x] extract.py: retry once on invalid output, then skip — test_invalid_first_answer_is_retried_once_with_the_error, test_two_invalid_answers_skip_the_cluster
- [x] grounding.py: URL subset, evidence substring, amount normalization, fact checks, grounding_score, needs_review — test_grounding (whole-word facts, every amount must match, roles, headline amounts)
- [x] rank.py: drop irrelevant/old/empty, score, per-section cap, Spotlight only for 2+ source stories, flagged after verified — test_rank
- [x] fixture with hallucinated amount -> needs_review — test_seeded_dotfile_amount_is_flagged_not_dropped
- [x] debug/03, 04, 05 dumps — test_full_run_debug_files_match_each_stage
- Evidence: 571 passed; offline run 40 clusters -> 11 irrelevant, 3 needs review, 9 published. Fixtures re-recorded live with prompt v2 (40 calls, 67.9k in / 13.0k out tokens).
- Review round 1 done (docs/review_log.md): 15 FIXED, 6 REJECTED with reasons.
- Known gap: real feeds had 0 talent_move and 0 multi-source stories -> Talent + Spotlight empty on fixtures (unit tests cover them).

## Phase 2b — Layer 2 verifier (SHOULD)
- [x] verify_llm.py, different model, one-way flags, quote substring check, mocked tests, debug/04b — tests/test_verify.py, test_verifier_never_clears_a_layer1_flag, test_cli_until_verify_stops_before_rank
- Evidence: 648 passed. Real verifier answers recorded (26 calls, spark-contributor, prompt v2): 100/100 claims supported on real data, 0 false flags.
- Live probe (not in tests): verifier caught "seeking" vs raised, earlier-round investor, swapped previous/new role; passed the correct talent item. Layer 1 passes all 3.
- Review round 1 done: 4 major + 5 minor FIXED, 4 REJECTED with reasons. Break-it: removing the one-way rule fails 6 tests.

## Phase 3 — Digest, API, stats (MUST)
- [x] digest.py -> edition.md + edition.json (stable keys, needs-review marker) — test_digest (escaping, 4 section keys, UTC id)
- [x] storage.py (SQLite), api.py (POST /editions/generate, GET /editions/latest, ?format=md, 404) — test_storage, test_api (404/422/502/503)
- [x] stats.py: fetched per source, errors, merged, clusters, extracted, irrelevant, needs_review, published, tokens, cost, runtime — test_stats
- [x] test_api, test_pipeline_offline — 739 passed
- [x] examples/edition.md + examples/edition.json from a REAL run — 2026-12-10, cold LLM cache: 40 fetched, 13 published (8 fundraising, 5 hiring), 67 LLM calls, 86.9k in / 24.6k out tokens, est. $0.013277, 166 s
- Review round 1 done: 2 major + 9 minor FIXED, 3 REJECTED. Break-it: forcing status "verified" fails 6 tests.
- Known gap (demo): real feeds today have 0 cross-outlet duplicates, 0 talent moves, 0 multi-source spotlights. Offline demo shows the marked Dotfile needs-review card.

## Phase 4 — Small evals (SHOULD)
- [x] dedup pairs MODEL-labelled (Claude Opus annotator, user decision; prompt + input in evals/dedup/); P/R/F1 threshold sweep: at 0.75 P 1.00 / R 0.80 / F1 0.89 (16 pairs, evals/report.md); set too easy to pick the threshold — 0.75 kept from the Phase 1 near-miss table
- [x] seeded-error catch rate (code / LLM / either) + false-flag rate, LIVE verifier muse-spark-1.3-contributor: literal kinds caught 100% by both layers; misattributed_amount code 0/8, LLM 8/8; seeking code 0/8, LLM 8/8; false flags 0/26 (evals/report.md; tests/test_evals.py, 844 passed)
- [x] eval found + fixed a production dedup bug: "labs"/"industries" gave a false title-subject boost (test_company_suffixes_labs_and_industries_are_filler)

## Phase 5 — Polish (MUST)
- [x] README: evals section (numbers + limits from evals/report.md, model labels)
- [x] README: verifier is fail-open (a verifier failure keeps the Layer 1 status; counted + CLI WARNING when every call fails); cost excludes tokens of invalid answers
- [x] README: overview + data flow, setup, .env, --offline, dedup + trade-off, two-layer check + limits, schema, curl examples, stats example, limitations, future work, dependency reasons, why OpenAI SDK not LangChain
- [x] ruff + mypy clean, pytest green with no keys (848 passed)
- [x] secrets scan of git history (git log -p: only empty MODEL_API_KEY= and a fake test key; .env never committed)
- [x] final reviewer audit against PDF brief + AGENT_PLAN §10 (docs/review_log.md: 3 code fixes, docs fixed)
- [x] line-by-line audit of the whole codebase (3 parallel auditors, 2026-12-11): ~35 bugs + ~25 edge cases fixed test-first (eb0216d tests, 61953ce + follow-up fixes); reviewer round found 5 more (fail-closed free-text amounts, US$, unit ranges, debug-dir cleanup, markdown fences): fixed. 1003 passed; offline output and eval numbers unchanged
- [x] demo video (2026-12-11): 4:54 narrated explainer made with Remotion + local Kokoro voice, real VHS screen recordings of CLI / API / pytest in scenes 3, 7, 8, every number from real outputs (demo/README.md). Not in git: render with `cd demo/video && npm run render` -> demo/video/out/news-digest-demo.mp4. Reviewer pass found 4 content issues (score boosts called small, 0 real merges not said, 'this round' ambiguity, 29 -> 13 unexplained) + loudness: fixed, re-rendered. Script in demo/script.md to re-record in own voice
- Final real run 2026-12-10 (afternoon): EU-Startups answered 403 on robots.txt -> skipped by design; examples/ kept from the morning run with all 3 sources (README limitation).
- [x] brief PDF + AGENT_PLAN.md untracked + gitignored (a32edd7); user chose to keep git history (both remain in old commits)

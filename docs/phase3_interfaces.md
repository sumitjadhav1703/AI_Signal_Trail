> Historical contract written before the phase was coded. Where it differs from the code, the code (and README) wins.

# Phase 3 — Digest, storage, API, stats: contract

Spec: brief Day 3 + AGENT_PLAN 4.7-4.9, 7. Pipeline already returns `PipelineResult(stats, ranked)`; Phase 3 turns it
into an edition, stores it, serves it.

## config.py
- `REPO_DIR = Path(__file__).resolve().parent.parent` (reuse it for FIXTURES_DIR / LLM_CACHE_DIR), `DB_PATH = REPO_DIR / "editions.db"`,
  `OUTPUT_DIR = REPO_DIR / "output"`, `DEBUG_DIR = REPO_DIR / "debug"` (all gitignored), `COST_DECIMALS = 6`.

## models.py
- `EditionItem` — one card for a frontend (flat, stable keys):
  `id` (cluster_id), `section` (edition key: fundraising | talent_moves | hiring | spotlight), `status` ("verified" |
  "needs_review", derived from needs_review), `headline`, `summary`, `published_at`, `source_names`, `source_urls`,
  `company`, `round`, `amount`, `investors`, `person`, `previous_role`, `new_role`, `stage`, `notable_roles`,
  `apply_url` (= apply_or_source_url), `what_they_do`, `why_it_matters`, `evidence_quote`, `confidence`,
  `grounding_score`, `review_reasons: list[str]` (Layer 1 reasons + Layer 2 reasons; empty when verified),
  `checks: ItemChecks` (both layers, for the demo).
- `EditionSections(fundraising, talent_moves, hiring, spotlight: list[EditionItem])` — all four keys always present.
- `Edition(edition_id, generated_at: AwareDatetime, mode: Literal["offline","live"], sections, run_stats: RunStats)`.
- `RunStats` += `estimated_cost_usd: float = 0.0`, `runtime_seconds: float = 0.0`.
- `StoredEdition(edition: Edition, markdown: str)`.

## stats.py (pure)
- `estimate_cost_usd(stats) -> float`: per role (extract -> stats.extractor_model, verify -> stats.verifier_model),
  price from `config.PRICES_PER_MILLION`: `(input - cached) * input + cached * cached_input + output * output`, per 1M.
  (OpenAI-style `prompt_tokens` already include cached tokens.) Unknown model (e.g. "fake-llm") -> 0 for that role,
  logged once. Rounded to `config.COST_DECIMALS` (6).
- `log_run_summary(stats) -> None`: one INFO log line at the end of a run (fetched, merged, published, tokens, cost).

## digest.py (pure, deterministic)
- `SECTION_KEYS = {"fundraising": "fundraising", "talent_move": "talent_moves", "hiring": "hiring", "spotlight": "spotlight"}`.
- `to_edition_item(ranked: RankedItem) -> EditionItem`.
- `build_edition(result, generated_at, mode) -> Edition`: items keep rank order inside each section;
  `edition_id = f"{generated_at:%Y%m%dT%H%M%SZ}-{mode}"`.
- `render_markdown(edition) -> str`: `# Startup News Digest — YYYY-MM-DD`, one intro line (published counts per section,
  how many need review), `## Fundraising`, `## Talent moves`, `## Hiring`, `## Spotlight` (always, in this order; empty ->
  `_No items in this edition._`). Item: `### <headline>` (+ ` ⚠ needs review` when flagged), summary, key facts as
  bullets (only non-null / non-empty fields of that section), `Sources: [host](url), ...` (host = netloc without
  `www.`), and for flagged items `_Needs review: <reasons joined by "; ">_`. Footer: run stats line (fetched, merged,
  published, LLM calls, tokens in/out, est. cost USD) and the two model names. Offline mode adds the line
  `> OFFLINE / FAKE LLM — replayed fixtures, not a live run.` under the title.
- `edition_to_json(edition) -> str`: `model_dump_json(indent=2)`.

## storage.py (stdlib sqlite3)
- Table `editions(id INTEGER PRIMARY KEY AUTOINCREMENT, edition_id TEXT, generated_at TEXT, mode TEXT, json TEXT, markdown TEXT)`.
- `save_edition(db_path, edition, markdown) -> None` (creates the table if missing), `latest_edition(db_path) -> StoredEdition | None`
  (last inserted row). Close connections (`contextlib.closing`). `config.DB_PATH = REPO_DIR / "editions.db"` (gitignored).

## publish.py — shared by CLI and API
- `generate_edition(offline: bool, debug_dir: Path) -> StoredEdition`: offline = fixture_get_text + offline_llm() +
  offline_verifier_llm() + `config.OFFLINE_FETCHED_AT`; live = http_get_text + MetaLLM(extractor) + MetaLLM(verifier) +
  now UTC. Times the run (`time.monotonic`), runs `run_pipeline(..., until="rank")`, sets cost + runtime, logs the
  summary, builds the edition + markdown. Does NOT save (caller decides).
- `write_edition_files(stored, out_dir) -> None`: `edition.md` + `edition.json`.

## api.py (FastAPI)
- `create_app(db_path: Path, debug_dir: Path) -> FastAPI`; module-level `app = create_app(config.DB_PATH, config.DEBUG_DIR)` for uvicorn.
- `POST /editions/generate?offline=true|false` (default false) -> runs `generate_edition`, saves, returns
  `{"edition_id", "mode", "run_stats"}`. Live without a key -> 503 `{"detail": "MODEL_API_KEY is not set; use ?offline=true"}`.
- `GET /editions/latest` -> Edition JSON; `?format=md` -> `text/markdown` body. None stored -> 404
  `{"detail": "No edition yet. POST /editions/generate first."}`. Unknown format -> 422/400.
- `GET /health` -> `{"status": "ok"}`.
- Synchronous: a live run takes about a minute (README says so).

## cli.py
- `run` with until="rank" (default) also: writes `edition.md` + `edition.json` to `--out-dir` (default `config.OUTPUT_DIR`
  = REPO_DIR / "output", gitignored) and saves to SQLite (`--db`, default config.DB_PATH). `--until` earlier stages:
  unchanged (debug only). Prints cost and runtime.
- Real run for the submission: `python -m newsdigest.cli run --out-dir examples`.

# Phase 4 — Small evals: contract

Spec: AGENT_PLAN 6C step 2 (deterministic metrics only; DeepEval is OUT per CLAUDE.md) + 4.5b "measure it".
Evals live in `evals/`, run by hand (`python -m evals.run`), may call the real verifier. Unit tests of the eval code
stay offline in `tests/test_evals.py` (FakeLLM, no keys). The pipeline (`newsdigest/`) never imports `evals/`.

## Data
- `evals/dedup/extra_articles.json` — 7 articles from OTHER outlets about fixture stories (headline + first 15 words,
  verbatim, URL, date). `RawArticle`-shaped (`source_name, title, url, published_at, raw_html`).
- `evals/dedup/pairs.json` — 16 labelled pairs `{"pair", "a", "b", "label": "same"|"different", "why"}`, a/b = article
  URLs (fixture or extra). Labels by an independent Claude Opus annotator (the user asked for a strong model instead of
  hand labels); it saw only the article texts, never scores. Dedup itself uses no LLM, so this is not circular.
  README states it: model labels, not human labels.

## Dedup eval (`evals/dedup_eval.py`, pure apart from file loading)
- Article set = offline fixture articles (`ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT)`) +
  extra articles cleaned with `cleaning.clean_article(raw, fetched_at=config.OFFLINE_FETCHED_AT)`.
- ONE TF-IDF fit over the whole set (`dedup.text_cosines`), like a production run.
- `predict_same(a, b, cosine, threshold) -> bool` = the pipeline's rule: different source AND `within_time_window`
  AND `pair_score >= threshold`.
- `pair_metrics(labels: list[bool], predictions: list[bool]) -> PairMetrics(tp, fp, fn, tn, precision, recall, f1)`;
  precision/recall/f1 are `None` when undefined (no predicted / no actual positives).
- `sweep(scored: list[ScoredPair], thresholds) -> list[SweepRow(threshold, metrics)]`, thresholds
  `config`-free: `EVAL_THRESHOLDS = [0.30, 0.35, ..., 0.90]` in `evals/dedup_eval.py`.
- Report rows also list every pair: score, label, predicted at `config.DEDUP_THRESHOLD`, a one-line reason for misses.

## Seeded-error eval (`evals/seeded_eval.py`)
- Correct cards = offline run items after verify that are relevant and NOT flagged (Layer 1 passed) — built from the
  recorded fixtures (`offline_llm`, `offline_verifier_llm`), with their clusters.
- Corruptions (pure, each returns a corrupted `(item, cluster)` or None when not applicable):
  - `wrong_amount`: amount number changed (e.g. ×3), same currency/format.
  - `swapped_company`: company replaced by another card's company (also in headline/summary if present there).
  - `invented_investor`: one investor name added that is not in the source text.
  - `wrong_round`: round changed to a different round name not in the text.
  - `seeking`: SOURCE text changed from done to planned ("has raised" -> "is seeking to raise", "raises" -> "seeks",
    "secures" -> "seeks", "closed" -> "is raising") in every article of the cluster; the card is unchanged.
    Only when at least one replacement happened.
    Also rewrites article TITLES and the card's `evidence_quote` the same way (agreed in RED): the extractor would have
    quoted the changed text, and a leftover "raised" in a title would hand the verifier the answer. Every other card
    field is unchanged.
  - `invented_role`: hiring `notable_roles` gets one role not in the text.
- For every correct card and every corrupted copy: run Layer 1 (`grounding.ground_item` on the item as extracted,
  i.e. reset checks) -> `code_flag`; run the verifier on the Layer-1 result with `needs_review` forced False so the
  two layers are measured independently -> `llm_flag`. Pipeline result = `code_flag or llm_flag` (L2 only adds).
- Report: per corruption type: n, caught by code, caught by LLM, caught by either; false-flag rate on the correct cards
  (code, LLM, either). Per-case table with the reasons. Honest note: small n, one verifier model, one run.
- `run_seeded(verifier: StructuredLLM) -> SeededReport`. Live run uses `MetaLLM(settings, settings.verifier_model,
  config.LLM_CACHE_DIR)`; the offline tests use FakeLLM.

## Runner (`evals/run.py`)
- `python -m evals.run [--offline]`: runs both evals, writes `evals/report.md` (dedup sweep table + per-pair table,
  seeded catch-rate table + false-flag rates + per-case table, models used, date).
- Live (default): verifier = MetaLLM(settings.verifier_model). `--offline`: verifier = FakeLLM with default None, so every
  verifier call fails and the LLM column reads "not measured"; the report header says OFFLINE. The committed report
  must come from a live run.
- Eval-only Pydantic models live in `evals/models.py` (the pipeline's models stay in `newsdigest/models.py`).

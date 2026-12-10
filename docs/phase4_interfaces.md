> Historical contract written before the phase was coded. Where it differs from the code, the code (and README) wins.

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
- `predicted(scored_pair, threshold) -> bool` = the pipeline's rule: different source AND `within_time_window`
  AND `pair_score >= threshold` (`predict_same` removed: only the tests used it).
- `pair_metrics(labels: list[bool], predictions: list[bool]) -> PairMetrics(tp, fp, fn, tn, precision, recall, f1)`;
  precision/recall/f1 are `None` when undefined (no predicted / no actual positives).
- `sweep(scored: list[ScoredPair], thresholds) -> list[SweepRow(threshold, metrics)]`, thresholds
  `config`-free: `EVAL_THRESHOLDS = [0.30, 0.35, ..., 0.90]` in `evals/dedup_eval.py`.
- Report rows also list every pair: score, label, predicted at `config.DEDUP_THRESHOLD`, "decided by" (the first rule
  that settles it: same source / time window / score), a one-line reason for misses.

## Seeded-error eval (`evals/seeded_eval.py`)
- Correct cards = offline run items after Layer 1 only (no verifier) that are relevant and NOT flagged — built from
  the recorded fixtures (`offline_llm`), with their clusters. A verifier false flag stays a counted false flag.
- Corruptions (pure, each returns a corrupted `(item, cluster)` or None when not applicable):
  - `wrong_amount`: every number in the amount changed (×3), same currency/format.
  - `misattributed_amount`: amount replaced by another money mention from the cluster text whose `money_amounts` do
    not overlap the card's amount (e.g. a rival's round). Only `item.amount` changes. Layer 1 cannot see it.
  - `swapped_company`: company replaced by the next card's company (rotating, so not always the same stand-in), also
    in headline/summary if present there.
  - `invented_investor`: one investor name added that is not in the source text.
  - `wrong_round`: round changed to a different round name not in the text.
  - `seeking`: SOURCE text changed from done to planned in every article of the cluster by an ordered rewrite map
    (longest phrase first, case-insensitive, whole words): "has (now|just) raised/secured" -> "is seeking to raise",
    "has closed/completed", "completed/completes" -> "plans to complete", "announced a/the/its" -> "announced plans
    for ...", "was/were led by" -> "is expected to be led by", "led the" -> "plans to lead the", "participated" ->
    "plan to join", "invested" -> "plans to invest", "raises/secures/lands/closes" -> "seeks", bare "raise" -> "seek",
    "raised/secured/closed/landed" -> "is seeking". Only when at least one replacement happened.
    LEAK guard: a separate `LEAK` regex of done wording is run on every rewritten title and text; if it still
    matches, the case returns None (skipped, not counted), so the verifier is never handed the answer.
    Also rewrites article TITLES and the card's `evidence_quote` the same way (agreed in RED): the extractor would have
    quoted the changed text, and a leftover "raised" in a title would hand the verifier the answer. Every other card
    field is unchanged.
  - `invented_role`: hiring `notable_roles` gets one role not in the text.
- For every correct card and every corrupted copy: run Layer 1 (`grounding.ground_item` on the item as extracted,
  i.e. reset checks) -> `code_flag`; run the verifier on the Layer-1 result with `needs_review` forced False so the
  two layers are measured independently -> `llm_flag`. Pipeline result = `code_flag or llm_flag` (L2 only adds).
  `llm_failed` = a fresh `RunStats().verify_failures > 0` for the case (not parsed from a message).
- Report: per corruption type: n, caught by code, caught by LLM, caught by either; false-flag rate on the correct cards
  (code, LLM, either). Per-case table with the reasons. Honest note: small n, one verifier model, one run.
- `run_seeded(verifier: StructuredLLM) -> SeededReport`. Live run uses `MetaLLM(settings, settings.verifier_model,
  config.LLM_CACHE_DIR)`; the offline tests use FakeLLM.

## Runner (`evals/run.py`)
- `python -m evals.run [--offline]`: runs both evals, writes `evals/report.md` (dedup sweep table + per-pair table
  with "decided by", seeded catch-rate table + card mix line + false-flag rates + per-case table, Interpretation and
  Limits sections, extractor and verifier models, date).
- Live (default): verifier = MetaLLM(settings.verifier_model). `--offline`: verifier = FakeLLM with default None, so every
  verifier call fails and the LLM column reads "not measured"; the report header says OFFLINE. The committed report
  must come from a live run.
- Eval-only Pydantic models live in `evals/models.py` (the pipeline's models stay in `newsdigest/models.py`).

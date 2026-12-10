# Test fixtures

- `crunchbase.xml`, `eu_startups.xml`, `hn_jobs.html`: real responses saved on 2026-12-09 (see docs/decisions.md).
- `llm_responses.json`: REAL `muse-ember-1.1` extraction answers (prompt v2) for every offline fixture cluster, keyed by
  the cluster's primary article URL. `--offline` replays them via FakeLLM.
- `verifier_responses.json`: REAL `muse-spark-1.3-contributor` verifier answers, keyed the same way, only for items the
  verifier actually checks (relevant, not flagged by Layer 1). Built from `llm_responses.json` as it is (seeded error included).
- **One seeded error, on purpose:** the Dotfile answer's `amount` was changed from the real `€11.04 million ($12 million)`
  to `€15 million`, so the offline run shows Layer 1 grounding catching a hallucinated amount (`needs_review`).
  `examples/` are generated from a real run, never from these fixtures.

## Re-recording (needs MODEL_API_KEY, makes live calls)
- Verifier prompt changed: `PYTHONPATH=. python scripts/record_llm_fixtures.py --verifier-only` (keeps the seeded error).
- Extraction prompt changed: `PYTHONPATH=. python scripts/record_llm_fixtures.py` — this OVERWRITES `llm_responses.json`
  and removes the seeded error. Re-apply it by hand (Dotfile `amount` -> `€15 million`), then run `--verifier-only`.
  `test_seeded_dotfile_amount_is_flagged_not_dropped` fails if you forget.

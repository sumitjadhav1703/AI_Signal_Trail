# Test fixtures

- `crunchbase.xml`, `eu_startups.xml`, `hn_jobs.html`: real responses saved on 2026-12-09 (see docs/decisions.md).
- `llm_responses.json`: REAL `muse-ember-1.1` answers (prompt v1) for every offline fixture cluster, keyed by the
  cluster's primary article URL. Recorded with `scripts/record_llm_fixtures.py`. `--offline` replays them via FakeLLM.
- **One seeded error, on purpose:** the Dotfile answer's `amount` was changed from the real `€11.04 million ($12 million)`
  to `€15 million`, so the offline run shows Layer 1 grounding catching a hallucinated amount (`needs_review`).
  `examples/` are generated from a real run, never from these fixtures.

# Decisions log (feeds README)

## LLM provider smoke test (Phase 0, 2026-12-09) — `scripts/smoke_llm.py`
- `GET /v1/models` works. Chat models available: muse-ember-1.0/1.1, muse-spark-1.1/1.2/1.3, muse-spark-1.2/1.3-contributor, muse-wonder-1.0.
- WORKS: OpenAI SDK `client.chat.completions.parse(model, messages, response_format=PydanticModel, reasoning_effort="minimal", max_completion_tokens=...)`
  on both `muse-ember-1.1` and `muse-spark-1.3-contributor`, with a FLAT Pydantic model.
- FAILS: Pydantic discriminated union -> HTTP 400 `'oneOf' is not permitted.` (Meta strict subset bans oneOf.)
  -> Decision: ONE flat extraction model (`section` enum + optional fields). Simpler to read too.
- Usage: `resp.usage.prompt_tokens`, `completion_tokens` (includes reasoning tokens, billed as output),
  `completion_tokens_details.reasoning_tokens`, `prompt_tokens_details.cached_tokens`.
- Tiny call: ember 181 in / 123 out (66 reasoning); spark-contributor 181 in / 211 out (154 reasoning).
- Extractor `muse-ember-1.1` (standard mode, not used for training; free until 2026-12-15).
  Verifier `muse-spark-1.3-contributor` (different model family; contributor = inputs may train Meta models; only public news text is sent; user approved).
- Rate limit ember-1.1 and spark contributor: 150 RPM -> keep calls sequential.

## Sources (verified 2026-12-09)
- Crunchbase News RSS `https://news.crunchbase.com/feed/` — full article in `content:encoded` (~7k chars). robots.txt allows.
- HN Jobs HTML `https://news.ycombinator.com/jobs` — 30 `tr.athing` rows, `span.age[title]` gives ISO date. robots.txt allows /jobs, Crawl-delay 30 (we fetch it once per run).
- TechCrunch RSS `https://techcrunch.com/feed/` — summary only (~80 chars), needs article page fetch. robots.txt disallows AI crawlers (GPTBot, ClaudeBot, ...) but allows `*`.
- EU-Startups RSS `https://www.eu-startups.com/feed/` — full article content (~7k chars), funding-heavy. robots.txt allows all.

## User decisions (2026-12-09)
- RSS = Crunchbase News + EU-Startups (full text in feed, no page fetching). TechCrunch dropped (summary-only + robots grey zone).
- One flat extraction model end to end (no union conversion).

## Phase 0 review follow-ups
- Real `LLMExtraction` (19 fields, arrays, number, nullable anyOf) parsed live on muse-ember-1.1 (632 in / 331 out tokens)
  and muse-spark-1.3-contributor (632 in / 627 out). Smoke script now includes it.
- `temperature=0` accepted on both models (live check).
- Published source links = normalized URLs (no tracking params).
- Smoke prompt without any URL -> model returned `source_urls=[]` -> `.parse()` raised pydantic `ValidationError`
  locally (not an HTTP error). So llm.py must catch `ValidationError` (retry once with the error text) as well as
  `APIStatusError`, and the prompt must list the cluster's URLs explicitly.

## Dedup scores (Phase 1, for README "threshold trade-off")
Production scores pairs with ONE TF-IDF fit per run, so labelled pairs are scored inside the 40-article offline run:

| pair | want | alone (2-article fit) | in-run |
|---|---|---|---|
| Acme $25M, two outlets | merge | 1.000 | 1.000 |
| Kyutai $110M / €100M, Title vs sentence case | merge | 0.939 | 1.000 |
| Helix, "a16z" vs "Andreessen Horowitz" | merge | 0.759 | 0.839 |
| Acme funding vs Acme CFO (near-miss) | apart | 0.557 | 0.598 |
| chain A (funding) vs C (CFO) | apart | 0.616 | 0.702 |
| Trame vs Burger Index (same €3.6M template) | apart | 0.631 | 0.639 |
| Nvidia-backed Lambda vs Nscale | apart | 0.529 | 0.618 |
| Foo vs Bar seed rounds | apart | 0.564 | 0.537 |

Threshold 0.75 sits between 0.702 and 0.839. Trade-off: higher threshold = fewer wrong merges (two companies
under one headline = wrong published fact) but more missed duplicates (same story listed twice = cosmetic).
We prefer missed duplicates. Small hand-made set; Phase 4 sweeps the threshold on model-labelled pairs (user decision).
Today's real fixtures contain no true cross-outlet duplicate (0 merges).

## Phase 4: dedup labels by a model (user decision, 2026-12-10)
AGENT_PLAN 6C says the labels must come from the user. Asked to label 16 pairs, the user answered "use strong model and
test this out do not ask me". So an independent Claude Opus annotator labelled them (prompt + exact input stored in
evals/dedup/). Dedup uses no LLM, so the metric is not circular, but labels are model labels, not human labels, and
the same model family chose the stories. The README and evals/report.md say so.

> Historical contract written before the phase was coded. Where it differs from the code, the code (and README) wins.

# Phase 2b — Layer 2 LLM verifier: contract

Spec: AGENT_PLAN 4.5b. Layer 1 (code) is literal; Layer 2 checks MEANING ("is seeking $20M" vs "raised $20M",
a number that belongs to another company, a role that is the previous one, not the new one).

## Rules
- Verifier model = `Settings.verifier_model` (`muse-spark-1.3-contributor`), must differ from the extractor (already validated in config).
- **One-way:** Layer 2 can only set `needs_review` True, never clear it.
- **Skip (no call):** irrelevant items, items Layer 1 already flagged (`needs_review` True: a call cannot change them),
  items with no claims. `LLMCheck.skipped_reason` says why.
- **Claims** = Layer 1's `checks.code.facts_checked` labels (company, person, round, amount, investor, roles), the same "field: value" strings.
- **Input is small:** claims + source snippets = sentences of the cluster's articles (titles + texts) that contain
  any claim value (case-insensitive, normalized), in source order, max `config.VERIFY_MAX_SNIPPETS` sentences.
  The prompt also starts with `STORY: <primary article normalized URL>` (FakeLLM needle; offline replay).
- **Output schema** (strict, flat, no unions): `VerifierAnswer(verdicts: list[ClaimVerdict])`,
  `ClaimVerdict(claim: str, verdict: Literal["supported","unsupported","unclear"], reason: str, evidence_quote: str)`.
- **The verifier cannot invent evidence:** a `supported` verdict whose `evidence_quote` fails the Layer 1 quote check
  (`grounding.quote_found`, min length included) counts as `unclear`.
- A claim with no verdict in the answer counts as `unclear`. Verdicts for unknown claims are ignored (logged).
- Flag (needs_review True) if any claim ends `unsupported` or `unclear`. Reasons list each flagged claim.
- **Verifier failure** (API error, twice-invalid answer, refusal): never crash; item keeps its Layer 1 status,
  `LLMCheck.skipped_reason = "verifier failed: <ErrorType>"`, counted in `RunStats.verify_failures`. (Layer 2 is a
  second opinion; Layer 1 is the gate. README states this.)
- Same retry rule as extraction: one retry on an invalid answer. Reuse extract.py's call helpers (generalized with
  system prompt, schema and role), do not copy them.

## Code
- `models.py`: `ClaimVerdict`, `VerifierAnswer`, `LLMCheck(model: str, verdicts: list[ClaimVerdict],
  flagged_claims: list[str], reasons: list[str], skipped_reason: str | None)`; `ItemChecks.llm: LLMCheck | None`;
  `RunStats.verify_flags_added: int`, `RunStats.verify_failures: int`, `RunStats.verifier_model: str`.
- `prompts.py`: `VERIFY_SYSTEM_PROMPT`, `build_verify_prompt(item, cluster) -> str`, `source_snippets(item, cluster) -> list[str]`.
- `verify_llm.py`: `verify_item(item, cluster, llm, stats) -> ExtractedItem` (pure apart from the LLM call: returns a copy),
  `verify_all(items, clusters_by_id, llm, stats) -> list[ExtractedItem]` (same order, same length). Role key `"verify"`
  in `llm_calls` / `llm_usage`.
- `pipeline.py`: stage `"verify"` between ground and rank; `run_pipeline(..., verifier: StructuredLLM, ...)`;
  debug `04b_verified.json`; `stats.needs_review` counted AFTER verify; ranked = `filter_and_rank(04b, ...)`.
- `fake_llm.py`: `offline_verifier_llm()` replays `tests/fixtures/verifier_responses.json` (key = primary article URL), default None.
- `cli.py`: `--until verify`; offline uses `offline_verifier_llm()`; online `MetaLLM(settings, settings.verifier_model, ...)`.
  Prints "verify flags added" and verifier calls/tokens.
- `scripts/record_llm_fixtures.py`: also records real verifier answers for grounded, unflagged, relevant items.

## Prompt lesson (live check, 2026-12-10)
`muse-spark-1.3-contributor` accepts the `VerifierAnswer` schema (list of objects + Literal). With a naive prompt it
marked "amount: $20M" **supported** by "Acme is seeking $20M". So `VERIFY_SYSTEM_PROMPT` must:
- give the item's section and headline (the claim is "Acme RAISED $20M", not "the text mentions $20M");
- say a claim is supported only if the snippets state it as done for THIS company in THIS event
  (raised / joined as / is hiring); planned, sought, rumoured, earlier-round or other-company facts are `unsupported`;
- say `unclear` when the snippets do not settle it; quote one sentence verbatim from the snippets.

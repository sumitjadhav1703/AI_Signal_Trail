# Annotator prompt (dedup pair labels)

Model: Claude Opus (independent subagent, fresh context), 2026-12-10. The user asked for a strong model instead of hand
labels (overrides AGENT_PLAN 6C "agent must not auto-generate labels"; recorded in docs/decisions.md).
Input: `annotator_input.txt` (exactly what the annotator saw). It never saw dedup scores or project code.

Prompt, verbatim:

> You are an independent annotator for a news-deduplication evaluation. Read ONLY this file: pairs_for_labelling.txt
> (16 article pairs; each shows outlet, date, headline, and the start of the body). Do not read any other file, do not
> run code, do not look at any dedup scores or project code.
>
> For each pair decide: "same" = both articles report the SAME news event about the SAME company (e.g. the same funding
> round, even if amounts are written in different currencies or rounded differently, or the headline does not name the
> company but the body does). "different" = different events, different companies, a roundup/analysis vs a
> single-company story, or the same company but a different (earlier/later) round.
>
> Output a JSON array only, one object per pair, in order: {"pair": N, "label": "same" | "different", "why": "<one
> short sentence>"}. Then one line with your confidence and any pair you found ambiguous.

Annotator's note: confidence ~95%; pair 4 slightly ambiguous (£5.01M vs $6.5M; same company and lead investor).
The reviewer (Phase 4) spot-checked all 16 labels and agreed with each.

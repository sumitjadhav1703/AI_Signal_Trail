# Review log

Each phase: reviewer findings (severity, location, why) and the builder's answer (FIXED + test/commit, or REJECTED + reason).

## Phase 0 — reviewer round 1 (G3+G4 merged)
No blockers. Baseline green (22 passed, ruff/mypy clean).

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | Blank strings pass validation; `"" in text` is always True, so grounding would accept empty quotes/facts | FIXED: strip validators; blank facts -> None; blank required text / empty urls rejected (tests: test_blank_*, test_text_fields_stripped) |
| M2 | major | `Article.published_at` accepts naive datetimes (HN gives naive ISO) -> crash when subtracting | FIXED: `AwareDatetime` (test_article_naive_published_at_rejected) |
| M3 | major | Real `LLMExtraction` never sent to Meta | FIXED: ran live on both models (OK), smoke script now includes it; found that a prompt without URLs makes `.parse()` raise ValidationError -> llm.py must catch it (docs/decisions.md) |
| M4 | major | `temperature=0` untested | FIXED: live check, accepted on both models |
| M5 | major | `source_urls()` publishes raw URLs with utm params, duplicates | FIXED: dedup + publish normalized URLs; grounding compares normalized URLs (CLAUDE.md) |
| m1 | minor | `needs_review` and `status` can disagree | FIXED: `status` removed, derived in digest |
| m2 | minor | `checks` is a loose dict | DEFERRED to Phase 2: typed model once grounding defines its fields |
| m3 | minor | `grounding_score=7`, `article_ids=[]` accepted | REJECTED: set only by our own code (grounding/dedup), covered by those modules' tests |
| m4 | minor | `primary_article_id` not checked | REJECTED: built only by dedup.py; tested there |
| m5 | minor | no section/field cross checks | DEFERRED to Phase 2: grounding + rank handle per-section requirements |
| m6 | minor | ExtractedItem has no published_at / source names | DEFERRED to Phase 2: rank joins items to clusters by cluster_id |
| m7 | minor | verifier may equal extractor; price missing for overrides | FIXED validator (test_verifier_must_differ_from_extractor); price fallback DEFERRED to stats.py |
| m8 | minor | reasoning effort typo accepted; empty key silently | FIXED Literal; empty-key fail-fast DEFERRED to llm.py (Phase 2) |
| m9 | minor | tests that cannot fail | FIXED: removed checks_not_shared; exact price asserts |
| m10 | minor | no env guard for tests | FIXED: tests/conftest.py autouse env cleanup |
| m11 | minor | `.env.local` not ignored; smoke logs raw error body | FIXED: `.env*` + `!.env.example`; smoke logs status + message only, 401 masked |
| m12 | minor | Python version mismatch | FIXED: 3.13 everywhere |
| m13 | minor | mypy not on tests/scripts | REJECTED: CLAUDE.md scope is `mypy newsdigest`; time budget |
| m14 | minor | Source docstring, empty __init__ docstrings | FIXED Source docstring; empty `__init__.py` REJECTED (no code) |
| m15 | minor | CLAUDE.md missing fetch rules, null-never-guess, spotlight, talent_moves key | FIXED in CLAUDE.md |

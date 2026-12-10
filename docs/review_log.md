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

## Phase 1 — reviewer round 1 (G3+G4 merged)
No blockers. Baseline green (244 passed). CLI prints fetched / merged / clusters.

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | Threshold overfit: realistic cross-outlet duplicates (Kyutai $110M vs €100M, a16z vs Andreessen Horowitz) score 0.52-0.64 < 0.7. Per-pair TF-IDF without stop words; rapidfuzz case-sensitive | FIXED: one TF-IDF fit per run with English stop words, rapidfuzz `default_process`, re-tuned; realistic pairs added as tests |
| M2 | major | Different HN companies' job posts score 0.83-0.97 -> false merges; cluster URLs would mix companies | FIXED: never similarity-merge articles from the same source |
| M3 | major | Single-link chaining A~B~C merges A and C; size cap does not help | FIXED: complete-link (every cross pair must pass threshold); chain test added |
| M4 | major | trafilatura drops `<li>` content (lost "Axiom raised $200M") | FIXED: `favor_recall=True`; test on real fixture item |
| M5 | major | javascript:/mailto:/data:/relative URLs reach output | FIXED: clean_article drops non-http(s) URLs |
| M6 | major | Fetch rules (UA, timeout, retry, robots) untested | FIXED: tests with monkeypatched httpx |
| m1 | minor | HN row without href becomes listing URL, silently exact-merges | FIXED: skip row |
| m2 | minor | Atom `<updated>` ignored | FIXED: fall back to updated |
| m3 | minor | Future dates accepted | FIXED: clamp to fetch time + flag |
| m4 | minor | Feed returning HTML yields 0 items silently | FIXED: recorded in fetch_errors |
| m5 | minor | clean_article outside per-source try | REJECTED: reviewer could not reach it through the parsers; keeping our own bugs loud |
| m6 | minor | http/https, www, %2f case not unified | REJECTED: different schemes/hosts can be different resources; spec rules implemented |
| m7 | minor | cluster-id comment claims cross-run stability | FIXED comment (id is stable only for identical membership) |
| m8 | minor | nested HN title tags lose space | FIXED: `get_text(" ", strip=True)` |
| m9 | minor | robots + page back to back on HN | REJECTED: 1 run = 2 requests, low risk |
| m10 | minor | two near-trivial connector config tests | REJECTED: cheap guards that fixtures map every source |
| m11 | minor | HN row without age span untested | FIXED: test added |
| m12 | minor | no offline end-to-end merge | DEFERRED: merge arithmetic covered by dedup unit tests; Phase 4 labelled pairs |
| m13 | minor | CLI only runs from repo root | REJECTED: documented in README (run from repo root) |
| m14 | minor | module-level dict/list constants | REJECTED: treated as constants, never mutated by pipeline code |
| m15 | minor | live decode via response.text | REJECTED: not reproduced; offline encodings parse correctly |
| — | process | CLAUDE.md dropped HTTP disk cache | Main agent decision under "less code": `--offline` fixtures serve as the dev cache. Reported to user. |

## Phase 1 — reviewer round 2 (final round)
Round-1 fixes confirmed (M1-M6, m1, m2, m8, m11 rerun with reviewer scripts). 277 passed.

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| R2-M1 | major | Title-subject boost merges different companies sharing a non-name title word: "Nvidia-Backed Lambda" vs "Nvidia-backed Nscale" (0.82 in a 40-article run), "Foo Lands $5M Seed Round" vs "Bar raises €5M Seed round" (0.74) | FIXED: hyphenated title words never count as subjects; funding filler words (seed, round, lands, ...) added to stop list; both cases + Helix/Kyutai scored inside a realistic run as regression tests |
| R2-m1 | minor | Tests score pairs with a 2-article TF-IDF fit; production fits per run (shifts 0.03-0.09) | FIXED for the key pairs: new tests score inside a realistic 40-article run |
| R2-m2 | minor | DEDUP_MAX_CLUSTER_SIZE cannot trigger in production (complete-link + same-source -> max 1 article per source) | FIXED comment; cap kept as a cheap safety net if more sources are added |
| R2-m3 | minor | No direct tests for title_subjects | FIXED |
| R2-m4 | minor | clean_article stores unstripped URL | FIXED |
| R2-m5 | minor | truly empty feed reported as fetch error | REJECTED: an empty startup-news feed is suspicious enough to surface |
| R2-m6 | minor | future-date clamp has no clock tolerance | REJECTED: a few-seconds-fast clock only sets the fallback flag; no wrong ranking |
| R2-fix-check | major | (main agent, verifying the coder) Coder claimed complete-link keeps chain A/C apart in a real run; reproduced the opposite: inside the 40-article fixture run A~C = 0.702 >= 0.70, so A (funding), B, C (CFO hire) merged into ONE cluster | FIXED: regression test `test_chain_a_and_c_stay_apart_inside_a_realistic_run` (RED first), DEDUP_THRESHOLD 0.70 -> 0.75. In-run: merges >= 0.839, apart <= 0.702 |

## Phase 2 — reviewer round 1 (G3+G4 merged)
No blockers. 497 passed; offline run publishes 12 of 40 clusters. 3 needs_review in 04_grounded, all correct flags (seeded Dotfile amount, 2 junk spotlights).

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | headline/summary/new_role/previous_role/stage/notable_roles never grounded (invented $99M in headline, invented role pass at 1.0) | FIXED: roles + notable_roles checked as facts; every money amount in headline+summary must be in source. what_they_do/why_it_matters/stage are free text -> Layer 2 (README limitation) |
| M2 | major | amount passes if ANY one amount matches ("$25M (€80M)" invented conversion) | FIXED: every LLM amount must be in the source (subset) |
| M3 | major | no-currency fallback lets wrong currency pass; valuation can pass as round amount | FIXED fallback removed (amount without currency -> not found -> flag). Valuation vs round REJECTED for Layer 1: needs meaning, not string match -> Layer 2 + prompt rule "round size only, not valuation" |
| M4 | major | substring match without word boundaries ("Ann" in "announced", "Acm") | FIXED: whole-word match on normalized text + MIN_FACT_CHARS |
| M5 | major | invented apply_or_source_url survives outside hiring | FIXED: nulled for non-hiring sections |
| M6 | major | prompt: sections lack field mapping, no rule for roundups/analysis/opinion/sponsored/events, amount/round/stage undefined, "left" vs required new_role, lists vs null | FIXED: prompt v2; talent_move requires person only; fixtures re-recorded |
| M7 | major | spotlight "rich" rule never filters (all RSS >= 1500 chars) | FIXED: spotlight requires 2+ sources (brief: "rich multi-source stories"); SPOTLIGHT_MIN_CHARS deleted |
| M8 | major | flagged item can outrank verified | FIXED: sort key (needs_review, -score, cluster_id); penalty constant deleted |
| M9 | major | corrupt cache file skips its cluster forever | FIXED: unreadable/invalid cache file = miss |
| m1 | minor | cache key ignores schema fields and reasoning effort | FIXED: key includes reasoning effort + full JSON schema |
| m2 | minor | usage of failed attempts lost; length retry same budget | REJECTED: SDK raises before usage is exposed; documented as cost underestimate on retries |
| m3 | minor | llm_calls counts cache hits | FIXED: calls = real API calls only |
| m4 | minor | reasons non-empty while needs_review False | FIXED docstring: reasons = notes; status comes only from needs_review |
| m5 | minor | false flags (ellipsis quotes, "Inc.", initials, "USD 25 million") | REJECTED: false flags are the safe direction (demoted, not dropped); README limitation |
| m6 | minor | MIN_CONFIDENCE never triggers on real data | REJECTED: kept as weak signal; README says self-reported confidence is poorly calibrated |
| m7 | minor | TOP_N never binds | REJECTED: guard if sections/cap change |
| m8 | minor | PROMPT_VERSION unused | FIXED: recorded in RunStats |
| m9 | minor | extract_cluster optional stats | FIXED: required |
| m10 | minor | hiring from title only keeps high confidence | REJECTED: HN title holds company + role verbatim and both are grounded |
| m11 | minor | api key plain str; raw SDK error logged | FIXED: SecretStr; log error type + status only |
| m12 | minor | refusal path untested | FIXED: test |
| m14 | minor | "field: value" strings re-parsed | FIXED: small Fact model |

Round 1 result: all FIXED rows implemented (571 passed). Fixtures re-recorded with prompt v2: irrelevant 5 -> 11 (all 11 checked by hand: roundups, analysis, opinion, sponsored event, HN non-job), spotlight 3 -> 0. Offline run: 3 needs_review = seeded Dotfile amount (correct) + Mbodi/Weave hiring where the model split "Research and Robotic Engineers" into role names not in the text verbatim (strict flag, safe direction; m5 class). One stale test (headline $20M vs source $5M) updated to match its source. No round 2 needed.

## Phase 2b — reviewer round 1
No blockers. One-way rule: no hole found (mutation-tested: 8 tests catch clearing a Layer 1 flag). 622 passed.

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | "supported" passes with ANY real 20+ char sentence, even one unrelated to the claim | FIXED: a supported quote must also contain the claim value (amounts via amount_in_text, other facts whole-word) |
| M2 | major | snippets: raw substring misses "$25M" vs "$25 million"; first-12 cap can drop the deciding sentence; "Seed" matches "seeded" | FIXED: first matching sentence per claim first (amounts via money_amounts, facts whole-word), then fill to the cap in source order |
| M3 | major | NOX Metals false flag: verifier not told the snippet is from a job board | FIXED: SOURCES line in verify prompt + hiring rule "a post on a job board naming a role means the company is hiring"; verifier answers re-recorded live |
| M4 | major | prompt calls a previous role "unsupported", contradicting the previous_role claim | FIXED: prompt explains previous_role (before the move) vs new_role (after) |
| m1 | minor | claim echo matched exactly (case change -> unclear -> false flag) | FIXED: match on normalize_for_match |
| m2 | minor | two skip branches unreachable from the pipeline | REJECTED: kept as defense for hand-built items; why-comment added |
| m3 | minor | fail-open invisible per item; full outage publishes all as verified | FIXED: CLI warning when every verifier call failed; README note added to Phase 5 checklist |
| m4 | minor | usage of invalid answers not counted | REJECTED: SDK raises before usage is exposed (same as Phase 2 m2); README cost caveat |
| m5 | minor | run info lacks extractor model and verifier prompt version | FIXED: RunStats.extractor_model + verify_prompt_version |
| m6 | minor | tests/fixtures/README.md stale | FIXED (main agent) |
| m7 | minor | sentence splitter cuts after "Inc."/"U.S." | REJECTED: low impact (only a shorter snippet); shortcut comment added |
| m8 | minor | verifier never sees summary; headline may anchor | REJECTED: headline needed so the claim has a meaning (who raised what); summary amounts are checked by Layer 1 |
| m9 | minor | missing docstrings (ask_with_one_retry, empty_check, with_llm_check) | FIXED |

Round 1 result: all FIXED rows implemented (648 passed). Verifier answers re-recorded with VERIFY prompt v2: 100/100 supported, NOX Metals false flag gone. Live probe: verifier flags "seeking $20M", an earlier-round investor and swapped roles; passes the correct item. Known limit of the m3 warning (coder note): it compares failures to real calls, so a total outage where every answer was invalid twice (2 calls per failure) prints no WARNING; the failure counter still shows it. Accepted. No round 2 needed.

## Phase 3 — reviewer round 1
No blockers. 708 passed; all endpoints checked under uvicorn (404 / 422 / 200 / json / text/markdown).

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | failed live run (bad key / network down) returns 200 and saves an EMPTY edition as latest | FIXED: a run that publishes 0 items is not saved; API 502 "Run published nothing ...; latest edition unchanged"; CLI exit 1 |
| M2 | major | flagged items can never be published (sorted last + cap 5) -> demo never shows "⚠ needs review"; test passed trivially | FIXED: FLAGGED_PER_SECTION_CAP=1 (flagged still last, marked); test asserts exactly one Dotfile card, status needs_review; CLI label "Needs review (before rank)" |
| m1 | minor | API path never logs the run summary | FIXED: logging.basicConfig(INFO) in api.py |
| m2 | minor | .env read relative to cwd | FIXED: env_file = REPO_DIR / ".env" |
| m3 | minor | markdown not escaped: newline in headline injects a heading; URLs with ")" or spaces break links; netloc label | FIXED: whitespace collapsed in headline/summary/facts, links as [label](<url>), label from hostname. Raw HTML passthrough -> README note |
| m4 | minor | "date unknown" fallback flag lost on publish | FIXED: published_at_is_estimate on RankedItem + EditionItem, "(date estimated)" in markdown |
| m5 | minor | "No price for model" logged twice | FIXED: logged once per run for the set of unpriced models |
| m6 | minor | stored rows break after a model change (500) | FIXED docstring + README: delete editions.db after a model change; latest_edition logs and returns None on an unreadable row |
| m7 | minor | offline and live editions share one db; offline id constant | REJECTED: README note (local demo tool) |
| m8 | minor | cap 5 hides both Crunchbase stories while 11 of 20 slots are empty; Apply bullet duplicates Sources; footer lacks flagged count/runtime/fetch errors | FIXED: PER_SECTION_CAP 8; Apply bullet only when it differs from every source URL; footer adds needs-review count, fetch errors, runtime. Hiring summary = headline: REJECTED (source is a one-line HN title; nothing more to say, not invented) |
| m9 | minor | spotlight rule "2+ sources or long text" in CLAUDE.md vs sources only | REJECTED: brief says "rich multi-source stories"; CLAUDE.md line updated to match (long text filtered nothing, Phase 2 M7) |
| m10 | minor | reduce in total_usage; ESTIMATE comment misplaced; "Z" hard-coded; empty reasons render "_Needs review: _" | FIXED: plain loop; comment moved + price date; generated_at converted to UTC; empty reasons -> "_Needs review_" |
| m11 | minor | determinism test cannot fail; missing tests (escaping, 0-published not saved, api logging, .env location) | FIXED: new tests for each; determinism test kept (cheap guard against e.g. set ordering) |

Round 1 result: all FIXED rows implemented (739 passed). One stale Phase 2 test (one cap for all items) updated to count verified and flagged against their own caps. Real run for examples/: 0 flagged published (both flagged HN posts older than MAX_AGE_DAYS); offline edition shows the Dotfile card marked. No round 2 needed.

## Phase 4 — reviewer round 1
No blockers. 802 passed; scope clean; one TF-IDF fit verified equivalent to a per-pair production fit (<0.005).

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | `seeking` leaks: done-verbs remain (Rivan claim sentence untouched, Fly Media "has now raised", Burger Index "announced a ... led by", ContextPath "Raise"); LIVE 4/8 measured the leak; DONE_VERBS test tautological | FIXED: ordered longest-first rewrite map + independent LEAK guard (leaky case -> None, not counted) + test with the LEAK regex over every real case; side effects (lower-case in titles, other companies' facts changed, past rounds made planned, verb-less done-meaning) stated in report |
| M2 | major | "code caught 100%" circular; missing "number belongs to another fact" error (4.5b) | FIXED: `misattributed_amount` corruption (another money mention from the same cluster); report says literal kinds are caught by construction and either == code there |
| M3 | major | report: no interpretation, extractor model missing, card mix, narrow seeding, untracked | FIXED: interpretation + limits section, both models, card mix (sections, single-article), seeding values; committed from a live run |
| m1 | minor/major | 0.75 not justified by the table (plateau 0.45-0.75); precision rests on few hard negatives; "labs"/"industries" give false subject boost (production bug); gates decide 4 negatives; config comment "true dups >= 0.84" stale; decisions.md "user-labelled" stale | FIXED: "labs", "industries" added to DEDUP_TITLE_STOP_WORDS (+test); per-pair "decided by" column (score / same source / time window); report text: 0.75 = strict end of the plateau, kept for precision per Phase 1 near-miss table; comments/docs corrected |
| m2 | minor | positives not production-like (other outlets, headline + 15 words, company-name search) | FIXED in report limits (no code change possible without full texts) |
| labels | minor | annotator prompt/input not stored; user override of 6C not recorded | FIXED: evals/dedup/annotator_prompt.md + annotator_input.txt; docs/decisions.md entry |
| m3 | minor | wrong_amount multiplies only the first number ("€10.8 million ($4 million)") | FIXED: every number in the amount multiplied |
| m4 | minor | swapped_company leaves a short name in the headline | REJECTED: the card still claims the wrong company, which is the error under test; noted in report |
| m5 | minor | correct_cards filters after verify (verifier false flags would vanish) | FIXED: filter on Layer 1 only |
| m6 | minor | predict_same dead (only tests use it); `predicted` untested | FIXED: predict_same removed, tests target `predicted` |
| m7 | minor | llm_failed via message-prefix string | FIXED: from RunStats.verify_failures |
| m8 | minor | tests that cannot fail (monotone recall, fixed counts) | REJECTED except DONE_VERBS (replaced by the LEAK test): cheap regression guards |
| variety | minor | swapped_company always "Bild AI"; fixed investor/role | FIXED: company taken from the next card (rotating); fixed investor/role noted in report |

## Phase 4 — reviewer round 2 (last)
Round-1 FIXED rows confirmed (M2, m1, m3, m5, m6, m7, variety, labels storage). LIVE report prose matches tables.

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M-A | major | `seeking` on helloBill was a no-op: the card's own sentence has no done verb, only another company's sentence changed; verifier rightly said supported (8/9 was really 8/8) | FIXED: seeking returns None when the evidence quote is not rewritten; test_seeking_always_rewrites_the_cards_own_sentence. Live: 8/8 |
| M-B | major | `misattributed_amount` on helloBill picked "£3.5 million", the bracketed conversion of the same round (card still true) | FIXED: skip mentions inside the card's evidence quote (now picks another company's €920.6k); test_misattributed_amount_never_picks_the_same_money_in_another_currency. Live: 8/8 |
| report | major | report did not explain the two helloBill "misses" | FIXED by M-A/M-B (no misses left); re-run live and committed |
| m-A | minor | threshold wording too soft: set has only easy score-decided negatives, best F1 is at 0.30-0.35; hard-coded "0.40-0.75" and "0.83" go stale | FIXED: report says the set does NOT justify the threshold, 0.75 kept from the Phase 1 near-miss table; hard-coded range/score removed |
| m-B | minor | test LEAK regex near-copy of code LEAK, so leak asserts cannot fail; shared blind spot | REJECTED (partly): the TITLE_LEAK, n>=6 and code_flag asserts still bite, and the new "card's own sentence rewritten" test covers the blind spot that let helloBill through; a fully independent detector would need an LLM judge (out of scope) |
| m-C | minor | evals/report.md untracked; correct_cards built twice | FIXED: committed from the live run. Double build REJECTED: deterministic, offline, < 1 s |

## Phase 5 — final audit (brief + AGENT_PLAN §10)
Brief + §10: all PASS except video (user) — 848 passed, ruff/mypy clean, offline CLI + API (TestClient) checked, history secret-free.

| ID | Sev | Finding | Resolution |
|---|---|---|---|
| M1 | major | a malformed feed link (`http://[broken`) raised ValueError in cleaning and crashed the run | FIXED: is_web_url returns False on ValueError; test_malformed_link_is_not_a_web_url_and_does_not_raise |
| M2 | major | merged card showed 2 outlet names but only the URL(s) the LLM copied | FIXED: publish every cluster URL; LLM list only detects invented URLs; test_merged_story_publishes_a_link_for_every_outlet |
| M3a | major | `stage` rendered as a key fact but never checked | FIXED: stage in facts_to_check; test_invented_stage_is_flagged (no eval/example card has a stage, so report + examples stay valid) |
| M3b/c | major | names only in headline/summary, and amounts without a currency symbol there, are unchecked | REJECTED as code change (needs NER, out of scope); stated in README Known limitations |
| M4 | major | README claimed Markdown output escapes text | FIXED: README says headline/summary are not escaped; frontend must escape |
| M5 | major | threshold defended with stale "near-misses <= 0.70" | FIXED: README + config comment mention pair 6 (0.83) stopped only by the time window |
| M6 | major | demo §9 merged story / near-miss not visible offline | FIXED (docs): README points to the evals/report.md per-pair table; video uses it |
| m1 | minor | README offline sample missing two lines | FIXED |
| m2 | minor | README lacks the evals command | FIXED (+ warning that live overwrites the report) |
| m3 | minor | stale docs (llm.py docstring, phase*_interfaces.md) | FIXED: docstring; "historical contract, code wins" header on each interface doc |
| m4 | minor | dedup.similarity used only by tests | FIXED: moved into tests/test_dedup.py |
| m5 | minor | 5 functions over ~30 lines | REJECTED: each is a flat linear sequence (pipeline stages, endpoint defs, CLI prints); splitting adds jumps without making a line easier to explain |
| m6 | minor | live CLI without a key prints a traceback | REJECTED: the API returns a clean 503; the CLI is a developer tool and the error names the missing key; no key leaks (show_locals off) |
| m7 | minor | "1 need review" | FIXED: review_count_text |
| m8 | minor | undated article ranks first | FIXED in README limitations (already marked "(date estimated)") |
| m9 | minor | feedparser DeprecationWarning from updated_parsed fallback | REJECTED for now: works in the pinned feedparser 6.0.14; noted as future work |
| m10 | minor | brief PDF + AGENT_PLAN.md committed | OPEN: user decides before pushing anywhere public |

## Line-by-line audit (2026-12-11, after Phase 5)
Three read-only auditors (ingest+dedup, LLM+grounding, output+API+evals) read every line; fixes test-first in two
parallel batches (tests eb0216d, fixes 61953ce). Highlights FIXED: verifier outage warning never fired (compared
per-item failures with per-call counts); a failed cache write threw away a paid answer; amount ranges / foreign
dollars / trillion / MM; unicode variants (NFD, soft hyphen, U+2010); case-colliding verifier claims; snippet cap
dropping a claim's only sentence; FakeLLM prefix match; HN age offsets; robots BOM; relative RSS links; entities and
tags in titles; URL query re-encoding; input-order-dependent exact-URL merge; stale debug files; markdown markers
and `<`/`>` in links; storage fallback past a corrupt row; not-SQLite db -> 404/500 with a clear message; concurrent
POST -> 409; negative cost; record script refusing partial fixtures; smoke script key handling; eval table cells.
NOT CHANGED (README limitations): comma decimals, generic-name dedup boost, download size cap, claim_in_text refactor.

| ID | Sev | Reviewer finding on the fix round | Resolution |
|---|---|---|---|
| R1 | major | new AMOUNT regex skipped `US$`/`A$`/ranges in headline/summary, so invented amounts there passed | FIXED: fail closed — any currency sign + number AMOUNT cannot read counts as unverified (test_amount_the_checker_cannot_read_in_the_summary_is_flagged) |
| R2 | major | `US$` treated as foreign, so correct US$ amounts flagged | FIXED: `(?:US)?` before the symbol; test row corrected |
| R3 | minor | range with units on both ends ("$30M–40M") still parsed | FIXED: optional unit inside the range lookahead |
| R4 | major | clear_debug_json deleted every *.json in a user-supplied --debug-dir | FIXED: deletes only the 6 STAGE_FILES names (test_debug_cleanup_never_deletes_files_it_did_not_write) |
| R5 | minor | code fences / `***` / HTML at line start not escaped | FIXED: added to BLOCK_MARKER |
| nit | minor | smoke_llm logs the API message on non-401 errors | REJECTED: the 400 message ("'oneOf' is not permitted") is what the smoke test exists to show; 401 bodies stay hidden |
| nit | minor | cache-write test relies on chmod (fails as root) | REJECTED: tests never run as root here; noted |

## Demo video review (2026-12-11)
One reviewer (frames every 2 s + per-sentence frames, ebur128, sync against sentence timings, every number checked
against repo files). FIXED: dedup narration called the boosts "small" while pair 3 is 0.52 base + 0.30 boosts (now
shown and said as 0.52 + 0.10 + 0.20); never said both real runs merged 0 (now said, eval pairs named); "this round"
pointed at the wrong round in the Rivan example; 29 relevant -> 13 published unexplained (rank cap now said and
shown); 0.75 shown without the eval's own caveat (footnote: lower thresholds score higher here, kept for the 0.70
near-miss); verifier verdict never spoken; loudness -25.7 -> -16 LUFS; sentence pause 0.18 -> 0.32 s; contractions;
captions show digits; sequential panel swaps; two early cues; 16-17 px text -> 19 px; quote tint too close to fact
tint; S1 "every fact" -> "key facts"; S7 empty first seconds and hard-wrapped JSON; rendered edition.md added.
REJECTED: cut the end card (2.5 s, gives the doc pointers); a scan sweep before "not found" (adds motion, no meaning).

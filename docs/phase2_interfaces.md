> Historical contract written before the phase was coded. Where it differs from the code, the code (and README) wins.

# Phase 2 interfaces (shared contract for testers and coders)

Spec sources: CLAUDE.md, AGENT_PLAN.md 4.3-4.6, docs/decisions.md (smoke-test facts), docs/review_log.md (deferred items).
Deferred items resolved here: m2 typed `checks`, m5 section-required fields, m6 rank joins items to clusters, m8 fail fast on empty key.

## models.py additions
```python
class LLMUsage(BaseModel):  # token counts of ONE call (0s for a cache hit)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens (billed as output)
    reasoning_tokens: int = 0


class CodeCheck(BaseModel):  # Layer 1 result, stored on the item
    urls_removed: list[str]  # LLM URLs that were not cluster URLs
    evidence_found: bool
    facts_checked: list[str]  # e.g. ["company: Acme", "amount: $25M", "investor: Foo"]
    facts_missing: list[str]
    missing_required: list[str]  # section-required fields that are None
    grounding_score: float | None  # found / checked; None when nothing was checked
    reasons: list[str]  # human-readable why needs_review (empty if fine)


class ItemChecks(BaseModel):
    code: CodeCheck | None = None
    llm: dict[str, object] | None = None  # Phase 2b fills this; typed then


# ExtractedItem.checks becomes: checks: ItemChecks = Field(default_factory=ItemChecks)


class RankedItem(BaseModel):
    item: ExtractedItem
    score: float
    published_at: AwareDatetime  # newest article in the cluster
    source_names: list[str]  # unique, from the cluster


class ExtractResult(BaseModel):
    items: list[ExtractedItem]  # irrelevant ones included (rank drops them)
    failed_cluster_ids: list[str]  # clusters skipped after retry
```
RunStats gains (all with defaults): `llm_calls: dict[str, int]` (role -> calls, roles "extract"/"verify"),
`llm_cache_hits: int`, `llm_usage: dict[str, LLMUsage]` (role -> summed usage), `extraction_failures: int`,
`items_extracted: int`, `irrelevant_dropped: int`, `needs_review: int`, `items_published: int`.

## llm.py
```python
class LLMResponse(BaseModel, Generic[T]):   # or a small dataclass: parsed + usage + cache flag
    parsed: T
    usage: LLMUsage
    from_cache: bool

class StructuredLLM(Protocol):
    model: str
    def extract_structured(self, system: str, user: str, schema: type[T]) -> LLMResponse[T]: ...

class MetaLLM:   # real client
    def __init__(self, settings: Settings, model: str, cache_dir: Path) -> None
    # empty settings.model_api_key -> raise ValueError("MODEL_API_KEY is empty ...") immediately (fail fast)
    # call: client.chat.completions.parse(model, messages=[system, user], response_format=schema,
    #       temperature=0, reasoning_effort=settings.llm_reasoning_effort,
    #       max_completion_tokens=config.LLM_MAX_OUTPUT_TOKENS)
    # cache: JSON file per call in cache_dir, key = sha256(model + system + user + schema.__name__)
    #        stores parsed JSON + usage; a hit returns from_cache=True and zero usage
    # errors propagate (pydantic.ValidationError from .parse, openai.LengthFinishReasonError, APIStatusError)

class FakeLLM:   # offline / tests; lives in newsdigest/fake_llm.py (the offline CLI needs it)
    def __init__(self, responses: dict[str, str], default: str | None, model: str = "fake-llm") -> None
    # responses: needle -> JSON text. First needle found in `user` wins (dict order).
    # No needle found -> `default` JSON; default None -> raise KeyError.
    # Parses with schema.model_validate_json (so invalid canned JSON raises ValidationError, like the real API).
    # usage: fixed small fake numbers (e.g. 100 in / 50 out) so stats paths are exercised.
    # calls: list[str] of user prompts received (tests inspect it).
```

## prompts.py
- `PROMPT_VERSION = "v1"`.
- `SYSTEM_PROMPT` (static, first): the 4 sections + irrelevant with definitions; use ONLY the given source text;
  missing fact -> null, never guess or infer amounts/investors; `evidence_quote` = one short verbatim sentence
  copied from the source that supports the key fact; `source_urls` = copy from the SOURCES list only;
  spotlight only when the story is rich (2+ sources or long text) and not a plain funding/hire/hiring post;
  off-topic (not startups/funding/leadership moves/hiring) -> irrelevant with reason; confidence 0-1.
- `build_user_prompt(cluster: StoryCluster) -> str` (variable part, last): a "SOURCES:" list of the cluster's
  normalized URLs, then each article: source name, title, published date, text. Primary article text up to
  `config.PRIMARY_TEXT_CHARS`, others up to `config.OTHER_TEXT_CHARS`.
- `build_retry_prompt(user: str, error: str) -> str`: user prompt + "Your previous answer was invalid: <error>. Return valid JSON."

## extract.py
- `extract_cluster(cluster, llm) -> ExtractedItem | None`: build prompts, call `llm.extract_structured(SYSTEM_PROMPT, user, LLMExtraction)`.
  On `ValidationError` or `LengthFinishReasonError`: retry ONCE with `build_retry_prompt`. Second failure -> log, return None.
  Other errors (API down) propagate? NO: log and return None too — one bad cluster never crashes the run.
  Result -> `ExtractedItem(**parsed.model_dump(), cluster_id=..., article_ids=[...])`.
- `extract_all(clusters, llm, stats: RunStats) -> ExtractResult`: loops, updates stats.llm_calls["extract"],
  llm_usage["extract"], llm_cache_hits, extraction_failures, items_extracted.

## grounding.py (Layer 1, pure, no LLM)
- `normalize_for_match(text) -> str`: lowercase, unify curly quotes/dashes, collapse whitespace.
- `cluster_text(cluster) -> str`: all titles + clean_texts joined.
- `amount_in_text(amount: str, text: str) -> bool`: reuse `dedup.money_amounts` normalization ("$25M" == "$25 million" == "$25,000,000").
  Amount without currency symbol in the LLM output -> compare the number part only.
- `ground_item(item: ExtractedItem, cluster: StoryCluster) -> ExtractedItem | None`:
  1. normalize each LLM `source_urls` entry; keep only those in `cluster.source_urls()`; removed ones -> `urls_removed`. None left -> return None (dropped).
  2. evidence_quote normalized substring of normalized cluster text -> `evidence_found`.
  3. facts checked: company, person, round, amount, each investor (only non-None ones). found/checked -> grounding_score (None if 0 checked).
  4. hiring: `apply_or_source_url` must be a cluster URL (normalized compare); else replace it with the primary article URL and add a reason.
  5. section-required fields (`config.REQUIRED_FIELDS`): fundraising: company, amount; talent_move: person, new_role; hiring: company; spotlight: company, what_they_do.
  6. needs_review = not evidence_found OR score is None OR score < `config.GROUNDING_MIN_SCORE` OR confidence < `config.MIN_CONFIDENCE` OR missing_required.
  Irrelevant items: returned unchanged (no checks), rank drops them.
- `ground_all(items, clusters_by_id) -> list[ExtractedItem]`.

## rank.py (pure)
- `filter_and_rank(items, clusters_by_id, now) -> list[RankedItem]`:
  drop irrelevant; drop clusters whose newest article is older than `config.MAX_AGE_DAYS`; drop empty source_urls;
  drop spotlight unless rich (cluster has >= 2 sources or primary text >= `config.SPOTLIGHT_MIN_CHARS`).
  score = W_RECENCY * 0.5 ** (age_hours / RECENCY_HALF_LIFE_HOURS) + W_SOURCES * min(n_sources, 3) / 3
          + W_GROUNDING * (grounding_score or 0) + SECTION_WEIGHTS[section] - (NEEDS_REVIEW_PENALTY if needs_review).
  Sort by score desc (tie: cluster_id); keep at most `PER_SECTION_CAP` per section and `TOP_N` overall.

"""
WHAT: Pydantic models for every shape of data passed between pipeline stages.
INPUT:  plain values from connectors, dedup and the LLM response JSON
OUTPUT: validated objects used by every later stage (clean, dedup, extract, ground, rank, digest,
        storage, api)
WHY:    one place defines the data; ONE flat extraction model because Meta's API
        rejects discriminated unions ('oneOf' is not permitted).
"""

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, field_validator

Section = Literal["fundraising", "talent_move", "hiring", "spotlight", "irrelevant"]
# Section keys in edition.json (plural "talent_moves" reads better as a list name).
EditionKey = Literal["fundraising", "talent_moves", "hiring", "spotlight"]
Mode = Literal["offline", "live"]

NULL_IF_NOT_STATED = "null if not stated in the source"


class Source(BaseModel):
    """One news source a connector fetches from (set in config.SOURCES)."""

    name: str
    kind: Literal["rss", "html"]
    url: str


class RawArticle(BaseModel):
    """One item exactly as a connector fetched it, before cleaning."""

    title: str
    url: str
    published_at: datetime | None
    source_name: str
    raw_html: str


class Article(BaseModel):
    """A cleaned article ready for dedup and extraction."""

    id: str
    title: str
    url: str
    normalized_url: str
    published_at: AwareDatetime  # naive times would compare wrongly across sources
    published_at_is_fallback: bool
    source_name: str
    clean_text: str


class StoryCluster(BaseModel):
    """Articles that dedup decided describe the same story."""

    cluster_id: str
    articles: list[Article]
    primary_article_id: str

    @field_validator("articles")
    @classmethod
    def articles_not_empty(cls, articles: list[Article]) -> list[Article]:
        if not articles:
            raise ValueError("a cluster needs at least one article")
        return articles

    def source_urls(self) -> list[str]:
        """Unique normalized URLs (no tracking params), first-seen order (dict keeps order)."""
        return list(dict.fromkeys(article.normalized_url for article in self.articles))

    def primary_article(self) -> Article:
        """The article dedup chose as the main one (the longest text)."""
        return next(article for article in self.articles if article.id == self.primary_article_id)


class DedupResult(BaseModel):
    """Story clusters plus how many articles each dedup stage merged away."""

    clusters: list[StoryCluster]
    exact_duplicates_merged: int
    similar_merged: int


class LLMUsage(BaseModel):
    """Token counts of ONE LLM call (all 0 for a cache hit)."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens (billed as output)
    reasoning_tokens: int = 0

    def add(self, other: "LLMUsage") -> "LLMUsage":
        """Field-by-field sum, used to total the usage of many calls."""
        return LLMUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class RunStats(BaseModel):
    """Run counters. Defaults, because each pipeline stage fills in its own fields."""

    articles_fetched: dict[str, int] = Field(default_factory=dict)  # source name -> count
    fetch_errors: dict[str, str] = Field(default_factory=dict)  # source name -> error message
    articles_after_cleaning: int = 0
    duplicates_merged: int = 0
    clusters: int = 0
    llm_calls: dict[str, int] = Field(default_factory=dict)  # role ("extract"/"verify") -> calls
    llm_cache_hits: int = 0
    llm_usage: dict[str, LLMUsage] = Field(default_factory=dict)  # role -> summed usage
    extraction_failures: int = 0
    items_extracted: int = 0
    irrelevant_dropped: int = 0
    needs_review: int = 0
    items_published: int = 0
    prompt_version: str = ""  # which SYSTEM_PROMPT produced the items, to compare runs
    extractor_model: str = ""  # model that extracted the items, to compare runs
    verify_prompt_version: str = ""  # which VERIFY_SYSTEM_PROMPT checked the items
    verifier_model: str = ""  # Layer 2 model, shown next to its token usage
    verify_flags_added: int = 0  # items Layer 1 passed and the verifier flagged
    verify_attempted: int = 0  # items sent to the verifier (retries and skipped items not counted)
    verify_failures: int = 0  # items the verifier could not check (kept at their Layer 1 status)
    estimated_cost_usd: float = 0.0  # from token usage and config.PRICES_PER_MILLION
    runtime_seconds: float = 0.0  # wall time of the whole pipeline run


class IngestResult(BaseModel):
    """Cleaned articles from all sources and the stats collected while fetching them."""

    articles: list[Article]
    stats: RunStats


# Exactly what the LLM returns. No defaults, so the JSON schema marks every field required.
# (A comment, not a docstring: a class docstring would be sent to the LLM inside the schema.)
class LLMExtraction(BaseModel):
    section: Section
    headline: str
    summary: str
    company: str | None = Field(description=NULL_IF_NOT_STATED)
    round: str | None = Field(description=NULL_IF_NOT_STATED)
    amount: str | None = Field(description=NULL_IF_NOT_STATED)
    person: str | None = Field(description=NULL_IF_NOT_STATED)
    previous_role: str | None = Field(description=NULL_IF_NOT_STATED)
    new_role: str | None = Field(description=NULL_IF_NOT_STATED)
    stage: str | None = Field(description=NULL_IF_NOT_STATED)
    apply_or_source_url: str | None = Field(description=NULL_IF_NOT_STATED)
    what_they_do: str | None = Field(description=NULL_IF_NOT_STATED)
    why_it_matters: str | None = Field(description=NULL_IF_NOT_STATED)
    irrelevant_reason: str | None = Field(description="only when section is irrelevant")
    investors: list[str] = Field(description="empty if none stated in the source")
    notable_roles: list[str]
    source_urls: list[str] = Field(description="URLs copied from the provided sources")
    evidence_quote: str = Field(description="short verbatim quote from the source")
    confidence: float = Field(description="0 to 1")

    # Plain validators, not Field(ge/le/min_length): those add minimum/maximum to the
    # JSON schema, which Meta's strict schema subset may reject.
    @field_validator(
        "company",
        "round",
        "amount",
        "person",
        "previous_role",
        "new_role",
        "stage",
        "apply_or_source_url",
        "what_they_do",
        "why_it_matters",
        "irrelevant_reason",
        mode="before",
    )
    @classmethod
    def blank_fact_becomes_none(cls, value: object) -> object:
        # A blank string would count as "found" in grounding; None means "not stated".
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("headline", "summary", "evidence_quote")
    @classmethod
    def required_text_not_blank(cls, text: str) -> str:
        text = text.strip()
        if not text:
            raise ValueError("must not be blank")
        return text

    # Runs before source_urls_not_empty (same field, defined first), so blank URLs count as missing.
    @field_validator("investors", "notable_roles", "source_urls")
    @classmethod
    def drop_blank_items(cls, items: list[str]) -> list[str]:
        # DATA: [" Foo ", ""] -> ["Foo"]
        stripped = [item.strip() for item in items]
        return [item for item in stripped if item]

    @field_validator("source_urls")
    @classmethod
    def source_urls_not_empty(cls, urls: list[str]) -> list[str]:
        if not urls:
            raise ValueError("source_urls must not be empty")
        return urls

    @field_validator("confidence")
    @classmethod
    def confidence_between_0_and_1(cls, confidence: float) -> float:
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return confidence


class Fact(BaseModel):
    """One key fact the LLM extracted, to be found in the source text by grounding."""

    field: str  # "company", "amount", "investor", "notable_role", ...
    value: str

    @property
    def label(self) -> str:
        """Human-readable form stored in CodeCheck, e.g. "company: Acme"."""
        return f"{self.field}: {self.value}"


class CodeCheck(BaseModel):
    """Layer 1 grounding result (plain code, no LLM), stored on the item."""

    urls_removed: list[str]  # LLM URLs that were not cluster URLs
    evidence_found: bool
    facts_checked: list[str]  # e.g. ["company: Acme", "amount: $25M"]
    facts_missing: list[str]
    missing_required: list[str]  # section-required fields that are None
    grounding_score: float | None  # found / checked; None when nothing was checked
    # Human-readable notes. needs_review alone decides the status: a note such as a replaced
    # apply URL can be here while needs_review is False.
    reasons: list[str]


Verdict = Literal["supported", "unsupported", "unclear"]


# What the verifier LLM returns for one claim. A comment, not a docstring (sent in the schema).
class ClaimVerdict(BaseModel):
    claim: str
    verdict: Verdict
    reason: str
    evidence_quote: str


# The whole verifier answer: one verdict per claim. Flat, no unions (Meta rejects 'oneOf').
class VerifierAnswer(BaseModel):
    verdicts: list[ClaimVerdict]


class LLMCheck(BaseModel):
    """Layer 2 result (second LLM), stored on the item next to the Layer 1 CodeCheck."""

    model: str
    verdicts: list[ClaimVerdict]  # the verifier's answer as given
    flagged_claims: list[str]  # claims that ended unsupported or unclear
    reasons: list[str]
    skipped_reason: str | None  # why no verdict was used (skipped or failed); None = checked


class ItemChecks(BaseModel):
    """All checks run on one item: Layer 1 code grounding and the Layer 2 LLM verifier."""

    code: CodeCheck | None = None
    llm: LLMCheck | None = None

    def all_reasons(self) -> list[str]:
        """Layer 1 reasons, then Layer 2 reasons (one helper for the digest and the evals)."""
        reasons = list(self.code.reasons) if self.code is not None else []
        if self.llm is not None:
            reasons += self.llm.reasons
        return reasons


class ExtractedItem(LLMExtraction):
    """LLM answer plus pipeline bookkeeping (cluster link and grounding results)."""

    cluster_id: str
    article_ids: list[str]
    needs_review: bool = False
    grounding_score: float | None = None
    checks: ItemChecks = Field(default_factory=ItemChecks)


class RankedItem(BaseModel):
    """An item that passed filtering, with its rank score and cluster facts for the digest."""

    item: ExtractedItem
    score: float
    published_at: AwareDatetime  # newest article in the cluster
    # True when any article had no date and got the fetch time instead.
    published_at_is_estimate: bool = False
    source_names: list[str]  # unique, from the cluster


class ExtractResult(BaseModel):
    """Extraction output: items (irrelevant ones included; rank drops them) and skipped clusters."""

    items: list[ExtractedItem]
    failed_cluster_ids: list[str]  # clusters skipped after the retry


class PipelineResult(BaseModel):
    """What one run returns: the counters and the ranked items (empty if stopped early)."""

    stats: RunStats
    ranked: list[RankedItem]


class EditionItem(BaseModel):
    """One published card: flat, stable keys a frontend can render without knowing the pipeline."""

    id: str  # the cluster_id, so a card can be traced back to debug/02_clusters.json
    section: EditionKey
    status: Literal["verified", "needs_review"]
    headline: str
    summary: str
    published_at: AwareDatetime
    published_at_is_estimate: bool  # shown as "(date estimated)" in edition.md
    source_names: list[str]
    source_urls: list[str]
    company: str | None
    round: str | None
    amount: str | None
    investors: list[str]
    person: str | None
    previous_role: str | None
    new_role: str | None
    stage: str | None
    notable_roles: list[str]
    apply_url: str | None
    what_they_do: str | None
    why_it_matters: str | None
    evidence_quote: str
    confidence: float
    grounding_score: float | None
    review_reasons: list[str]  # Layer 1 then Layer 2 reasons; empty when verified
    checks: ItemChecks


class EditionSections(BaseModel):
    """The four digest sections; every key is always present, even when empty."""

    fundraising: list[EditionItem]
    talent_moves: list[EditionItem]
    hiring: list[EditionItem]
    spotlight: list[EditionItem]


class Edition(BaseModel):
    """One digest: the edition.json written to disk, stored in SQLite and served by the API."""

    edition_id: str
    generated_at: AwareDatetime
    mode: Mode
    sections: EditionSections
    run_stats: RunStats


class StoredEdition(BaseModel):
    """An edition together with its rendered markdown (what storage saves and returns)."""

    edition: Edition
    markdown: str

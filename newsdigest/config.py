"""
WHAT: Settings from .env, the list of news sources, and model prices.
INPUT:  environment variables / .env file (pydantic-settings)
OUTPUT: Settings, SOURCES, file paths, fetch limits, LLM limits, PRICES_PER_MILLION, grounding,
        verifier and rank thresholds — read by connectors, cleaning, urls, dedup, llm, fake_llm,
        prompts, grounding, pipeline, rank, stats, publish, cli, api, evals and scripts
WHY:    all tunable values live here so no magic numbers hide in pipeline code.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from newsdigest.models import Source

# Built from this file's location so every path works from any working directory.
REPO_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_DIR / ".env", extra="ignore")

    llm_base_url: str = "https://api.meta.ai/v1"
    model_api_key: SecretStr = SecretStr("")  # SecretStr: repr and logs show **********
    llm_model: str = "muse-ember-1.1"
    llm_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "minimal"
    verifier_model: str = "muse-spark-1.3-contributor"

    @model_validator(mode="after")
    def verifier_differs_from_extractor(self) -> Self:
        # Same model = same blind spots: it would confirm its own mistakes.
        if self.verifier_model == self.llm_model:
            raise ValueError("verifier_model must differ from llm_model")
        return self


SOURCES: list[Source] = [
    Source(name="Crunchbase News", kind="rss", url="https://news.crunchbase.com/feed/"),
    Source(name="EU-Startups", kind="rss", url="https://www.eu-startups.com/feed/"),
    Source(name="HN Jobs", kind="html", url="https://news.ycombinator.com/jobs"),
]

DB_PATH = REPO_DIR / "editions.db"  # gitignored; the API and the CLI save editions here
OUTPUT_DIR = REPO_DIR / "output"  # gitignored; edition.md + edition.json of the last CLI run
DEBUG_DIR = REPO_DIR / "debug"  # gitignored; one JSON file per pipeline stage

# Offline mode reads these saved pages instead of the network (source URL -> file path).
FIXTURES_DIR = REPO_DIR / "tests" / "fixtures"
OFFLINE_FIXTURES: dict[str, str] = {
    "https://news.crunchbase.com/feed/": str(FIXTURES_DIR / "crunchbase.xml"),
    "https://www.eu-startups.com/feed/": str(FIXTURES_DIR / "eu_startups.xml"),
    "https://news.ycombinator.com/jobs": str(FIXTURES_DIR / "hn_jobs.html"),
}
# Recorded real LLM answers for the fixture clusters (primary article URL -> JSON).
OFFLINE_LLM_RESPONSES = FIXTURES_DIR / "llm_responses.json"
# Recorded real verifier answers for the same clusters (primary article URL -> JSON).
OFFLINE_VERIFIER_RESPONSES = FIXTURES_DIR / "verifier_responses.json"
# Offline fixtures are frozen in time: the recorded answers are keyed to clusters built at
# this time, and the wall clock would age the fixtures out of MAX_AGE_DAYS.
OFFLINE_FETCHED_AT = datetime(2026, 12, 10, 9, tzinfo=UTC)

# Fetching
MAX_ARTICLES_PER_SOURCE = 20  # keeps a run fast and the LLM bill small
USER_AGENT = "newsdigest/0.1 (startup news digest bot)"
HTTP_TIMEOUT_SECONDS = 10.0
HTTP_ATTEMPTS = 3  # first try + 2 retries
HTTP_RETRY_WAIT_SECONDS = 2.0

# Cleaning
# Query params that only track the click, never pick the page (plus any utm_*). Lowercase:
# urls.py lowercases names before comparing.
TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "source"})
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})  # javascript:, mailto:, data: never reach output
FALLBACK_TITLE_CHARS = 80  # an untitled article gets the start of its text as title
ARTICLE_ID_LENGTH = 12  # hex chars of sha1: short, and a clash among a few hundred URLs is unlikely

# Dedup (tuned on the hand-written stories in tests/test_dedup.py)
DEDUP_TIME_WINDOW_HOURS = 72  # the same event is reported within a few days
# Phase 1 near-misses <= 0.70; Phase 4: weakest true dup caught 0.776, and one 0.83
# different-round pair is kept apart only by the time window.
DEDUP_THRESHOLD = 0.75
# Complete-link + the same-source rule already allow at most one article per source,
# so this cap is a safety net for when more sources are added.
DEDUP_MAX_CLUSTER_SIZE = 5
DEDUP_TITLE_WEIGHT = 0.3  # title word overlap (rapidfuzz token_set_ratio)
DEDUP_TEXT_WEIGHT = 0.7  # TF-IDF cosine of title + start of text; the two weights sum to 1
# Outlets word headlines differently, but the body repeats the facts, so text weighs more.
DEDUP_ENTITY_BOOST = 0.1  # added per name or money amount both articles mention
DEDUP_MAX_ENTITY_BOOST = 0.3  # cap, so shared names alone never decide a merge
DEDUP_SUBJECT_BOOST = 0.2  # both titles name the same company ("Helix")
# Capitalized title words that never name a company (Title Case headlines, templates).
DEDUP_TITLE_STOP_WORDS = frozenset(
    {
        "and",
        "billion",
        "biotech",
        "exclusive",
        "fintech",
        "for",
        "from",
        "funding",
        "hiring",
        "how",
        "industries",
        "labs",
        "lands",
        "led",
        "million",
        "new",
        "raise",
        "raises",
        "round",
        "secures",
        "seed",
        "series",
        "startup",
        "startups",
        "the",
        "valuation",
        "what",
        "when",
        "why",
        "with",
    }
)
DEDUP_TEXT_CHARS = 800  # the lead paragraph names the event; the tail is noise
CLUSTER_ID_LENGTH = ARTICLE_ID_LENGTH  # same sha1 shortening as article ids

# Run cost in stats
TOKENS_PER_PRICE_UNIT = 1_000_000
COST_DECIMALS = 6  # a fully cached offline-sized run costs fractions of a cent
RUNTIME_DECIMALS = 1  # tenths of a second are enough to compare runs
# ESTIMATE: USD per 1M tokens, entered in Phase 0 (2026-12-09); re-check the provider's
# pricing page before trusting the cost figure.
PRICES_PER_MILLION: dict[str, dict[str, float]] = {
    "muse-ember-1.1": {"input": 0.07, "cached_input": 0.002, "output": 0.35},
    "muse-spark-1.3-contributor": {"input": 0.10, "cached_input": 0.002, "output": 0.20},
}

# LLM extraction
LLM_TEMPERATURE = 0  # same input, same answer (both models accept 0, verified live)
LLM_MAX_OUTPUT_TOKENS = 4000  # reasoning tokens count against it; a full answer was ~330 live
LLM_TIMEOUT_SECONDS = 60.0  # the SDK default is 600 s: a stuck call would stall the run
LLM_MAX_RETRIES = 2  # SDK retries timeouts, connection errors, 429 and 5xx with backoff
LLM_CACHE_DIR = REPO_DIR / ".cache" / "llm"  # gitignored
PRIMARY_TEXT_CHARS = 6000  # the main article: enough for the lead and the key facts
OTHER_TEXT_CHARS = 1500  # other outlets: only their lead, they mostly repeat the facts

# Grounding (Layer 1 code checks)
MIN_QUOTE_CHARS = 20  # a shorter quote ("ac") appears almost anywhere and proves nothing
GROUNDING_MIN_SCORE = 1.0  # one fact missing from the sources is enough to flag the item
MIN_FACT_CHARS = 2  # a 1-letter value ("A") is a word in almost any text and proves nothing
MIN_CONFIDENCE = 0.5  # LLM self-confidence is poorly calibrated: only a low value is a signal
# Fields each section is useless without; a None one flags the item.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "fundraising": ("company", "amount"),
    "talent_move": ("person",),  # "X left Acme" is a real move with no new role
    "hiring": ("company",),
    "spotlight": ("company", "what_they_do"),
}

# Layer 2 LLM verifier
# Enough sentences to hold every claim of one story; more only adds tokens the verifier must read.
VERIFY_MAX_SNIPPETS = 12

# Filter & rank
MAX_AGE_DAYS = 7  # a weekly digest: older stories are no longer news
SPOTLIGHT_MIN_SOURCES = 2  # a spotlight needs a rich story: 2+ different outlets
W_RECENCY = 1.0  # fresh news matters most
RECENCY_HALF_LIFE_HOURS = 48  # a 2-day-old story gets half the recency points
W_SOURCES = 0.5  # more independent outlets = bigger and better-confirmed story
MAX_SOURCES_COUNTED = 3  # beyond 3 outlets a story is not more important
W_GROUNDING = 0.5  # stories whose facts were all found in the sources rank higher
# Small nudge only: funding and leadership moves are the headline news; job posts are plentiful.
SECTION_WEIGHTS: dict[str, float] = {
    "fundraising": 0.2,
    "talent_move": 0.2,
    "spotlight": 0.1,
    "hiring": 0.0,
}
PER_SECTION_CAP = 8  # verified items per section, so one busy section cannot fill the edition
# A flagged item is shown marked, never as fact; one per section keeps the demotion visible.
FLAGGED_PER_SECTION_CAP = 1
TOP_N = 20  # a digest a reader can finish

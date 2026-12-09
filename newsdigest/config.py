"""
WHAT: Settings from .env, the list of news sources, and model prices.
INPUT:  environment variables / .env file (pydantic-settings)
OUTPUT: Settings, SOURCES, fetch limits, LLM limits, PRICES_PER_MILLION — read by llm.py,
        prompts.py, connectors, cleaning and stats.py
WHY:    all tunable values live here so no magic numbers hide in pipeline code.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from newsdigest.models import Source


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "https://api.meta.ai/v1"
    model_api_key: str = ""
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

# Offline mode reads these saved pages instead of the network (source URL -> file path).
# Built from this file's location so it works from any working directory.
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OFFLINE_FIXTURES: dict[str, str] = {
    "https://news.crunchbase.com/feed/": str(FIXTURES_DIR / "crunchbase.xml"),
    "https://www.eu-startups.com/feed/": str(FIXTURES_DIR / "eu_startups.xml"),
    "https://news.ycombinator.com/jobs": str(FIXTURES_DIR / "hn_jobs.html"),
}

# Fetching
MAX_ARTICLES_PER_SOURCE = 20  # keeps a run fast and the LLM bill small
USER_AGENT = "newsdigest/0.1 (startup news digest bot)"
HTTP_TIMEOUT_SECONDS = 10.0
HTTP_ATTEMPTS = 3  # first try + 2 retries
HTTP_RETRY_WAIT_SECONDS = 2.0

# Cleaning
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})  # javascript:, mailto:, data: never reach output
FALLBACK_TITLE_CHARS = 80  # an untitled article gets the start of its text as title
ARTICLE_ID_LENGTH = 12  # hex chars of sha1: short, and a clash among a few hundred URLs is unlikely

# Dedup (tuned on the hand-written stories in tests/test_dedup.py)
DEDUP_TIME_WINDOW_HOURS = 72  # the same event is reported within a few days
DEDUP_THRESHOLD = 0.75  # in-run scores: true dups >= 0.84, near-misses <= 0.70 (see review_log)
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

# ESTIMATE: USD per 1 million tokens, used only for the run cost in stats.
PRICES_PER_MILLION: dict[str, dict[str, float]] = {
    "muse-ember-1.1": {"input": 0.07, "cached_input": 0.002, "output": 0.35},
    "muse-spark-1.3-contributor": {"input": 0.10, "cached_input": 0.002, "output": 0.20},
}

# LLM extraction
LLM_MAX_OUTPUT_TOKENS = 4000  # reasoning tokens count against it; a full answer was ~330 live
LLM_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"  # gitignored
PRIMARY_TEXT_CHARS = 6000  # the main article: enough for the lead and the key facts
OTHER_TEXT_CHARS = 1500  # other outlets: only their lead, they mostly repeat the facts

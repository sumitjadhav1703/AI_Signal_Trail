"""
WHAT: Settings from .env, the list of news sources, and model prices.
INPUT:  environment variables / .env file (pydantic-settings)
OUTPUT: Settings, SOURCES, PRICES_PER_MILLION — read by llm.py, connectors and stats.py
WHY:    all tunable values live here so no magic numbers hide in pipeline code.
"""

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

# ESTIMATE: USD per 1 million tokens, used only for the run cost in stats.
PRICES_PER_MILLION: dict[str, dict[str, float]] = {
    "muse-ember-1.1": {"input": 0.07, "cached_input": 0.002, "output": 0.35},
    "muse-spark-1.3-contributor": {"input": 0.10, "cached_input": 0.002, "output": 0.20},
}

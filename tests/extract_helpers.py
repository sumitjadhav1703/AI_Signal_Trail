"""Shared test data for LLM, prompts and extract tests: clusters, canned JSON, a scripted fake."""

import json
from datetime import UTC, datetime

from pydantic import BaseModel

from newsdigest.dedup import make_cluster
from newsdigest.llm import LLMResponse
from newsdigest.models import Article, LLMUsage, StoryCluster

ACME_CB_TEXT = (
    "Berlin-based robotics startup Acme Robotics has raised $25 million in a Series A round "
    "led by Foo Ventures, with participation from Bar Capital. The company builds warehouse "
    "picking robots and plans to use the funding to expand into the US."
)
ACME_EU_TEXT = (
    "Acme Robotics, the Berlin warehouse automation company, announced a $25M Series A led by "
    "Foo Ventures. CEO Jana Novak said the money will double the engineering team."
)
KYUTAI_TEXT = (
    "Paris AI lab Kyutai secured €100 million from Zürich Partners and 東京 Ventures to build "
    "open speech models."
)
LAMBDA_TEXT = "Nvidia-backed Lambda raised $480M in a Series D to expand its GPU cloud."


def make_article(
    article_id: str,
    title: str,
    text: str,
    url: str,
    source_name: str = "Crunchbase News",
    day: int = 8,
    normalized_url: str | None = None,
) -> Article:
    return Article(
        id=article_id,
        title=title,
        url=url,
        normalized_url=normalized_url or url,
        published_at=datetime(2026, 12, day, 9, 30, tzinfo=UTC),
        published_at_is_fallback=False,
        source_name=source_name,
        clean_text=text,
    )


def acme_cluster() -> StoryCluster:
    """Two outlets, one story. The Crunchbase URL carries a tracking param."""
    return make_cluster(
        [
            make_article(
                "acme_cb",
                "Acme Robotics Raises $25M Series A",
                ACME_CB_TEXT,
                "https://news.crunchbase.com/robotics/acme-series-a/?utm_source=rss",
                normalized_url="https://news.crunchbase.com/robotics/acme-series-a",
            ),
            make_article(
                "acme_eu",
                "Berlin's Acme Robotics lands $25M",
                ACME_EU_TEXT,
                "https://www.eu-startups.com/2026/12/acme-robotics-25m/",
                source_name="EU-Startups",
                day=9,
            ),
        ]
    )


def kyutai_cluster() -> StoryCluster:
    return make_cluster(
        [
            make_article(
                "kyutai_eu",
                "Kyutai secures €100M",
                KYUTAI_TEXT,
                "https://www.eu-startups.com/2026/12/kyutai-100m/",
                source_name="EU-Startups",
            )
        ]
    )


def lambda_cluster() -> StoryCluster:
    return make_cluster(
        [
            make_article(
                "lambda_cb",
                "Lambda raises $480M Series D",
                LAMBDA_TEXT,
                "https://news.crunchbase.com/ai/lambda-series-d/",
            )
        ]
    )


VALID_ANSWER = {
    "section": "fundraising",
    "headline": "Acme Robotics raises $25M Series A",
    "summary": "Berlin warehouse robotics startup Acme Robotics raised $25M led by Foo Ventures.",
    "company": "Acme Robotics",
    "round": "Series A",
    "amount": "$25 million",
    "person": None,
    "previous_role": None,
    "new_role": None,
    "stage": None,
    "apply_or_source_url": None,
    "what_they_do": None,
    "why_it_matters": None,
    "irrelevant_reason": None,
    "investors": ["Foo Ventures", "Bar Capital"],
    "notable_roles": [],
    "source_urls": ["https://news.crunchbase.com/robotics/acme-series-a"],
    "evidence_quote": "Acme Robotics has raised $25 million in a Series A round",
    "confidence": 0.9,
}


def answer_json(**overrides: object) -> str:
    """Valid LLM answer JSON with some fields replaced (for invalid answers too)."""
    return json.dumps({**VALID_ANSWER, **overrides})


class ScriptedLLM:
    """Tiny StructuredLLM fake: returns (or raises) the given outcomes in order, records every call.

    Each outcome is JSON text (parsed with the schema, so invalid JSON raises ValidationError
    like the real SDK) or an Exception instance to raise (API errors).
    """

    def __init__(
        self,
        outcomes: list[str | Exception],
        usage: LLMUsage | None = None,
        from_cache: bool = False,
    ) -> None:
        self.model = "scripted-llm"
        self.outcomes = list(outcomes)
        self.usage = usage or LLMUsage(
            input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=40
        )
        self.from_cache = from_cache
        self.calls: list[tuple[str, str, type]] = []  # (system, user, schema)

    def extract_structured(self, system: str, user: str, schema: type[BaseModel]) -> LLMResponse:
        self.calls.append((system, user, schema))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        parsed = schema.model_validate_json(outcome)
        usage = LLMUsage() if self.from_cache else self.usage
        return LLMResponse(parsed=parsed, usage=usage, from_cache=self.from_cache)

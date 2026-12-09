"""
WHAT: Phase 0 smoke test for the Meta Model API (run by hand, never in pytest).
INPUT:  MODEL_API_KEY + LLM_BASE_URL from .env
OUTPUT: log lines: available model IDs, which structured-output schema shape works, token usage
WHY:    the API is new; we verify the exact call style before writing llm.py instead of guessing.
"""

import logging
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("smoke")

TEXT = "Acme Robotics raised a $25M Series A led by Foo Ventures, the company said on Monday."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    llm_base_url: str = "https://api.meta.ai/v1"
    model_api_key: str


class FlatItem(BaseModel):
    """One flat model: section enum + optional fields (AGENT_PLAN 1A fallback shape)."""

    section: Literal["fundraising", "talent_move", "irrelevant"]
    company: str | None
    amount: str | None
    evidence_quote: str


class Funding(BaseModel):
    section: Literal["fundraising"]
    company: str | None
    amount: str | None


class Talent(BaseModel):
    section: Literal["talent_move"]
    person: str | None


class UnionWrapper(BaseModel):
    """Discriminated union (Pydantic emits oneOf + discriminator)."""

    item: Funding | Talent = Field(discriminator="section")


def try_parse(client: OpenAI, model: str, schema: type[BaseModel]) -> None:
    try:
        resp = client.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": "Extract facts from the text. Use only the text."},
                {"role": "user", "content": TEXT},
            ],
            response_format=schema,
            reasoning_effort="minimal",
            max_completion_tokens=2000,
        )
        log.info("OK   %-28s %-12s parsed=%s", model, schema.__name__, resp.choices[0].message.parsed)
        log.info("     usage=%s", resp.usage)
    except Exception as err:  # smoke script: we want to see every failure type
        log.info("FAIL %-28s %-12s %s: %s", model, schema.__name__, type(err).__name__, str(err)[:300])


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.model_api_key)
    ids = sorted(model.id for model in client.models.list())
    log.info("models: %s", ids)
    for model in ["muse-ember-1.1", "muse-spark-1.3-contributor"]:
        for schema in [FlatItem, UnionWrapper]:
            try_parse(client, model, schema)


if __name__ == "__main__":
    main()

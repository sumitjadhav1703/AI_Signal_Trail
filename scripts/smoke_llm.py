"""
WHAT: Phase 0 smoke test for the Meta Model API (run by hand, never in pytest).
INPUT:  MODEL_API_KEY, LLM_BASE_URL, LLM_MODEL, VERIFIER_MODEL from .env (config.Settings)
OUTPUT: log lines: available model IDs, which structured-output schema shape works, token usage
WHY:    the API is new; we verify the exact call style before writing llm.py instead of guessing.
"""

import logging
from typing import Literal

from openai import APIStatusError, OpenAI
from pydantic import BaseModel, Field, ValidationError

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.models import LLMExtraction

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("smoke")

TEXT = "Acme Robotics raised a $25M Series A led by Foo Ventures, the company said on Monday."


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
            max_completion_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        )
        log.info(
            "OK   %-28s %-12s parsed=%s", model, schema.__name__, resp.choices[0].message.parsed
        )
        log.info("     usage=%s", resp.usage)
    except APIStatusError as err:
        # Log only status + API message, never the raw body (401 bodies can echo part of the key).
        message = err.message if err.status_code != 401 else "unauthorized"
        log.info("FAIL %-28s %-12s HTTP %s: %s", model, schema.__name__, err.status_code, message)
    except ValidationError as err:
        # The API answered, but our own validators rejected the answer (e.g. empty source_urls).
        log.info("INVALID %-25s %-12s %s", model, schema.__name__, err.errors()[0]["msg"])


def main() -> None:
    settings = Settings()
    api_key = settings.model_api_key.get_secret_value()
    client = OpenAI(base_url=settings.llm_base_url, api_key=api_key)
    try:
        ids = sorted(model.id for model in client.models.list())
        log.info("models: %s", ids)
    except APIStatusError as err:
        # Status code only: the error message can echo the key.
        log.info("FAIL models.list HTTP %s", err.status_code)
    schemas: list[type[BaseModel]] = [FlatItem, UnionWrapper, LLMExtraction]
    for model in [settings.llm_model, settings.verifier_model]:
        for schema in schemas:
            try_parse(client, model, schema)


if __name__ == "__main__":
    main()

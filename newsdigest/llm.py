"""
WHAT: The only module that talks to the LLM: one structured-output call plus a JSON-file cache.
INPUT:  system prompt, user prompt and a Pydantic schema — from extract.py (later verify_llm.py)
OUTPUT: LLMResponse (parsed model + token usage + cache flag) — back to the caller
WHY:    one small boundary (StructuredLLM) lets tests swap in FakeLLM; the cache makes
        reruns on the same articles free and repeatable.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from openai import OpenAI
from openai.types import CompletionUsage
from pydantic import BaseModel

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.models import LLMUsage


@dataclass
class LLMResponse[T: BaseModel]:
    """One answer: the parsed schema object, what it cost, and whether it came from the cache."""

    parsed: T
    usage: LLMUsage
    from_cache: bool


class StructuredLLM(Protocol):
    """Anything that answers a prompt with a filled-in schema (MetaLLM, FakeLLM)."""

    model: str

    def extract_structured[T: BaseModel](
        self, system: str, user: str, schema: type[T]
    ) -> LLMResponse[T]: ...


class MetaLLM:
    """Meta Model API through the OpenAI SDK (OpenAI-compatible endpoint)."""

    def __init__(self, settings: Settings, model: str, cache_dir: Path) -> None:
        if not settings.model_api_key:
            # Fail at startup, not after fetching and cleaning everything.
            raise ValueError("MODEL_API_KEY is empty: set it in .env")
        self.model = model
        self.reasoning_effort = settings.llm_reasoning_effort
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.model_api_key,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=config.LLM_MAX_RETRIES,
        )

    def extract_structured[T: BaseModel](
        self, system: str, user: str, schema: type[T]
    ) -> LLMResponse[T]:
        """Ask once (or read the cache). Errors propagate; the caller decides on retry."""
        cache_file = self.cache_dir / f"{self._cache_key(system, user, schema)}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            # Re-validate: the schema may have changed since the file was written.
            parsed = schema.model_validate(cached["parsed"])
            return LLMResponse(parsed=parsed, usage=LLMUsage(), from_cache=True)

        response = self._call(system, user, schema)
        # Written only after a successful call, so failures are never cached.
        cache_data = {
            "parsed": response.parsed.model_dump(mode="json"),
            "usage": response.usage.model_dump(),
        }
        cache_file.write_text(json.dumps(cache_data, ensure_ascii=False), encoding="utf-8")
        return response

    def _cache_key[T: BaseModel](self, system: str, user: str, schema: type[T]) -> str:
        key_text = "\n".join([self.model, system, user, schema.__name__])
        return hashlib.sha256(key_text.encode("utf-8")).hexdigest()

    def _call[T: BaseModel](self, system: str, user: str, schema: type[T]) -> LLMResponse[T]:
        completion = self.client.chat.completions.parse(
            model=self.model,
            # Static instructions first, article text last: the provider can cache the prefix.
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=schema,
            temperature=0,
            reasoning_effort=self.reasoning_effort,
            max_completion_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        )
        message = completion.choices[0].message
        if message.parsed is None:
            raise ValueError(f"model returned no parsed answer (refusal: {message.refusal})")
        return LLMResponse(
            parsed=message.parsed, usage=usage_from_sdk(completion.usage), from_cache=False
        )


def usage_from_sdk(usage: CompletionUsage | None) -> LLMUsage:
    """Map the SDK usage object to LLMUsage; missing parts count as 0."""
    if usage is None:
        return LLMUsage()
    # DATA: CompletionUsage (nested *_details, may be None) -> flat LLMUsage
    cached = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else None
    reasoning = (
        usage.completion_tokens_details.reasoning_tokens
        if usage.completion_tokens_details
        else None
    )
    return LLMUsage(
        input_tokens=usage.prompt_tokens,
        cached_input_tokens=cached or 0,
        output_tokens=usage.completion_tokens,
        reasoning_tokens=reasoning or 0,
    )

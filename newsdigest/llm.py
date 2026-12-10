"""
WHAT: The only module that talks to the LLM: one structured-output call plus a JSON-file cache.
INPUT:  system prompt, user prompt and a Pydantic schema — from llm_calls.py (extract + verify)
OUTPUT: LLMResponse (parsed model + token usage + cache flag) — back to the caller
WHY:    one small boundary (StructuredLLM) lets tests swap in FakeLLM; the cache makes
        reruns on the same articles free and repeatable.
"""

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from openai import OpenAI
from openai.types import CompletionUsage
from pydantic import BaseModel, ValidationError

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.models import LLMUsage

logger = logging.getLogger(__name__)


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
        api_key = settings.model_api_key.get_secret_value()
        if not api_key:
            # Fail at startup, not after fetching and cleaning everything.
            raise ValueError("MODEL_API_KEY is empty: set it in .env")
        self.model = model
        self.reasoning_effort = settings.llm_reasoning_effort
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=api_key,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=config.LLM_MAX_RETRIES,
        )

    def extract_structured[T: BaseModel](
        self, system: str, user: str, schema: type[T]
    ) -> LLMResponse[T]:
        """Ask once (or read the cache). Errors propagate; the caller decides on retry."""
        cache_file = self.cache_dir / f"{self._cache_key(system, user, schema)}.json"
        cached = read_cache(cache_file, schema)
        if cached is not None:
            return LLMResponse(parsed=cached, usage=LLMUsage(), from_cache=True)

        response = self._call(system, user, schema)
        # Written only after a successful call, so failures are never cached.
        write_cache(cache_file, response.parsed)
        return response

    def _cache_key[T: BaseModel](self, system: str, user: str, schema: type[T]) -> str:
        """Hash of everything that changes the answer: a change in any part is a cache miss."""
        # The full JSON schema, not the class name: changed fields must not reuse old answers.
        schema_text = json.dumps(schema.model_json_schema(), sort_keys=True)
        key_text = "\n".join([self.model, self.reasoning_effort, system, user, schema_text])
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
            temperature=config.LLM_TEMPERATURE,
            reasoning_effort=self.reasoning_effort,
            max_completion_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        )
        message = completion.choices[0].message
        if message.parsed is None:
            raise ValueError(f"model refused or returned no parsed answer: {message.refusal}")
        return LLMResponse(
            parsed=message.parsed, usage=usage_from_sdk(completion.usage), from_cache=False
        )


def read_cache[T: BaseModel](cache_file: Path, schema: type[T]) -> T | None:
    """The cached answer, or None when the file is missing, broken or no longer fits the schema."""
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        # Re-validate: the schema may have changed since the file was written.
        return schema.model_validate(cached["parsed"])
    # Missing file, not UTF-8, cut-off JSON, wrong shape ("[]" or no "parsed" key), or a
    # schema mismatch: all a miss, so the API is asked again and the file is rewritten.
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValidationError,
    ):
        return None


def write_cache(cache_file: Path, parsed: BaseModel) -> None:
    """Save the answer; a failed write loses only the cache entry, never the paid answer."""
    # Only the answer: a cache hit costs nothing, so the usage of the original call is not kept.
    cache_data = {"parsed": parsed.model_dump(mode="json")}
    # Process + thread id: two runs (or two API requests) writing at once never share a temp file.
    temp_name = f"{cache_file.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    temp_file = cache_file.with_name(temp_name)
    try:
        # Write a temp file, then rename: a run killed mid-write never leaves a half-written file.
        temp_file.write_text(json.dumps(cache_data, ensure_ascii=False), encoding="utf-8")
        temp_file.replace(cache_file)
    except OSError as error:  # disk full, read-only folder: the run goes on without the cache
        logger.warning("LLM cache file %s not written: %s", cache_file.name, error)
        temp_file.unlink(missing_ok=True)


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

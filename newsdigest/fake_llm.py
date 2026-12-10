"""
WHAT: A hand-written stand-in for MetaLLM that answers from canned JSON (offline runs and tests).
INPUT:  needle -> JSON text map and a default JSON — from tests, or the recorded
        tests/fixtures/llm_responses.json (offline_llm) and verifier_responses.json
        (offline_verifier_llm) for the offline CLI
OUTPUT: LLMResponse, same shape as MetaLLM returns — to extract.py and verify_llm.py
WHY:    the pipeline must run with no network and no key; parsing with the schema keeps the
        real failure mode (invalid JSON raises ValidationError) so retry logic is exercised.
"""

import json
from pathlib import Path

from pydantic import BaseModel

from newsdigest import config
from newsdigest.llm import LLMResponse
from newsdigest.models import LLMUsage

# Fixed made-up token counts, non-zero so the stats and cost code runs offline too.
FAKE_INPUT_TOKENS = 100
FAKE_OUTPUT_TOKENS = 50


class FakeLLM:
    """Returns the JSON of the first needle ending a line of the user prompt, else the default."""

    def __init__(
        self, responses: dict[str, str], default: str | None, model: str = "fake-llm"
    ) -> None:
        self.responses = responses
        self.default = default
        self.model = model
        self.calls: list[str] = []  # user prompts received, in order (tests inspect it)

    def extract_structured[T: BaseModel](
        self, system: str, user: str, schema: type[T]
    ) -> LLMResponse[T]:
        self.calls.append(user)
        answer = self._pick_answer(user)
        # DATA: canned JSON text -> schema object (raises ValidationError if invalid)
        parsed = schema.model_validate_json(answer)
        usage = LLMUsage(input_tokens=FAKE_INPUT_TOKENS, output_tokens=FAKE_OUTPUT_TOKENS)
        return LLMResponse(parsed=parsed, usage=usage, from_cache=False)

    def _pick_answer(self, user: str) -> str:
        for needle, answer in self.responses.items():  # dict order: first match wins
            # needle + "\n": the URL "item?id=42" must not match the longer "item?id=4212".
            if f"{needle}\n" in user:
                return answer
        if self.default is None:
            raise KeyError("no canned answer matches the user prompt and there is no default")
        return self.default


def offline_llm() -> FakeLLM:
    """FakeLLM that replays the recorded real extraction answers."""
    return replay_llm(config.OFFLINE_LLM_RESPONSES, model="fake-llm")


def offline_verifier_llm() -> FakeLLM:
    """FakeLLM that replays the recorded real verifier answers."""
    # Another model name than the extractor, like live (the verifier must be a different model).
    return replay_llm(config.OFFLINE_VERIFIER_RESPONSES, model="fake-verifier")


def replay_llm(path: Path, model: str) -> FakeLLM:
    """FakeLLM answering from a recorded JSON file, keyed by primary article URL."""
    # DATA: JSON file -> {primary article URL: answer JSON text}
    responses = json.loads(path.read_text(encoding="utf-8"))
    # No default: a story without a recorded answer fails (and is skipped), never guessed.
    return FakeLLM(responses, default=None, model=model)

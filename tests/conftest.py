"""Shared pytest setup: no test may pick up real LLM credentials or settings from the shell."""

import pytest

LLM_ENV_VARS = [
    "MODEL_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_REASONING_EFFORT",
    "VERIFIER_MODEL",
]


@pytest.fixture(autouse=True)
def no_llm_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only env vars: no chdir, because fixtures are opened with relative paths.
    for name in LLM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    # The real .env is found by absolute path (config.REPO_DIR), whatever the cwd. An env var
    # beats the .env file in pydantic-settings, so an empty one hides the real key from every test.
    monkeypatch.setenv("MODEL_API_KEY", "")

"""Tests for newsdigest/api.py: FastAPI endpoints with a temporary SQLite file, offline only."""

import logging
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from newsdigest import config, publish
from newsdigest.api import create_app
from newsdigest.config import Settings
from newsdigest.fake_llm import FakeLLM
from newsdigest.models import Edition
from newsdigest.storage import save_edition
from tests.phase3_helpers import empty_edition

NO_EDITION = "No edition yet. POST /editions/generate first."
NO_KEY = "MODEL_API_KEY is not set; use ?offline=true"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "e.db", tmp_path / "debug"))


def no_live_metallm(settings: Settings, model: str, cache_dir: Path) -> None:
    """Stands in for MetaLLM: a test must never reach the real API, even with a key."""
    if settings.model_api_key.get_secret_value():
        raise AssertionError("a live MetaLLM was built during a test")
    raise ValueError("MODEL_API_KEY is empty: set it in .env")  # what the real one raises


def no_network(url: str) -> str:
    raise AssertionError(f"network call during a test: {url}")


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("query", ["", "?format=md"])
def test_latest_before_any_edition_is_404(client: TestClient, query: str) -> None:
    response = client.get(f"/editions/latest{query}")
    assert response.status_code == 404
    assert response.json() == {"detail": NO_EDITION}


def test_generate_offline_then_serve_latest(client: TestClient) -> None:
    generated = client.post("/editions/generate?offline=true")
    assert generated.status_code == 200, generated.text
    body = generated.json()
    assert set(body) == {"edition_id", "mode", "run_stats"}
    assert body["mode"] == "offline"
    assert body["run_stats"]["items_published"] > 0

    latest = client.get("/editions/latest")
    assert latest.status_code == 200
    edition = Edition.model_validate(latest.json())
    assert edition.edition_id == body["edition_id"]
    assert edition.mode == "offline"

    markdown = client.get("/editions/latest?format=md")
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.text.startswith("# Startup News Digest")


def test_unknown_format_is_a_client_error(client: TestClient) -> None:
    client.post("/editions/generate?offline=true")
    response = client.get("/editions/latest?format=xml")
    assert response.status_code in (400, 422)


def test_editions_are_kept_in_the_db_file(tmp_path: Path) -> None:
    db_path = tmp_path / "e.db"
    first = TestClient(create_app(db_path, tmp_path / "debug"))
    edition_id = first.post("/editions/generate?offline=true").json()["edition_id"]

    restarted = TestClient(create_app(db_path, tmp_path / "debug"))  # same db, new app
    assert restarted.get("/editions/latest").json()["edition_id"] == edition_id


@pytest.mark.parametrize("query", ["", "?offline=false"])
def test_live_generate_without_key_is_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    # An env var beats the .env file, so an empty one hides the repo's real key.
    monkeypatch.setenv("MODEL_API_KEY", "")
    monkeypatch.setattr(publish, "MetaLLM", no_live_metallm)
    monkeypatch.setattr(publish, "http_get_text", no_network)
    client = TestClient(create_app(tmp_path / "e.db", tmp_path / "debug"))

    response = client.post(f"/editions/generate{query}")

    assert response.status_code == 503
    assert response.json() == {"detail": NO_KEY}
    assert client.get("/editions/latest").status_code == 404  # nothing was saved


def row_count(db_path: Path) -> int:
    with closing(sqlite3.connect(db_path)) as connection:
        return connection.execute("SELECT COUNT(*) FROM editions").fetchone()[0]


def test_run_that_publishes_nothing_is_502_and_keeps_the_latest_edition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "e.db"
    client = TestClient(create_app(db_path, tmp_path / "debug"))
    assert client.post("/editions/generate?offline=true").status_code == 200
    first_json = client.get("/editions/latest").json()
    first_md = client.get("/editions/latest?format=md").text
    # An LLM that knows no cluster: every extraction fails, like a bad key or no network.
    monkeypatch.setattr(publish, "offline_llm", lambda: FakeLLM({}, None))

    response = client.post("/editions/generate?offline=true")

    assert response.status_code == 502
    assert response.json()["detail"].startswith("Run published nothing")
    assert client.get("/editions/latest").json() == first_json
    assert client.get("/editions/latest?format=md").text == first_md
    assert first_json["run_stats"]["items_published"] > 0
    assert row_count(db_path) == 1


def test_run_that_publishes_nothing_saves_nothing_on_an_empty_db(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(publish, "offline_llm", lambda: FakeLLM({}, None))
    assert client.post("/editions/generate?offline=true").status_code == 502
    assert client.get("/editions/latest").status_code == 404


def test_unreadable_stored_row_is_404_not_500(tmp_path: Path) -> None:
    db_path = tmp_path / "e.db"
    save_edition(db_path, empty_edition(), "# old")
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("UPDATE editions SET json = '{not json'")
    client = TestClient(create_app(db_path, tmp_path / "debug"))

    assert client.get("/editions/latest").status_code == 404


def test_importing_the_api_turns_on_info_logging() -> None:
    # A fresh interpreter, like uvicorn: pytest's own log handlers would hide the effect here.
    code = (
        "import logging, newsdigest.api; "
        "root = logging.getLogger(); print(root.getEffectiveLevel(), len(root.handlers))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.REPO_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    level, handlers = map(int, result.stdout.split())
    assert level <= logging.INFO
    assert handlers >= 1  # without a handler the run summary still goes nowhere

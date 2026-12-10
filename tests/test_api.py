"""Tests for newsdigest/api.py: FastAPI endpoints with a temporary SQLite file, offline only."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from newsdigest import publish
from newsdigest.api import create_app
from newsdigest.config import Settings
from newsdigest.models import Edition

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
    # Run from an empty dir so Settings cannot read the repo's real .env file.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(publish, "MetaLLM", no_live_metallm)
    monkeypatch.setattr(publish, "http_get_text", no_network)
    client = TestClient(create_app(tmp_path / "e.db", tmp_path / "debug"))

    response = client.post(f"/editions/generate{query}")

    assert response.status_code == 503
    assert response.json() == {"detail": NO_KEY}
    assert client.get("/editions/latest").status_code == 404  # nothing was saved

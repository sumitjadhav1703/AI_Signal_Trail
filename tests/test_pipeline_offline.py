"""Offline end-to-end tests: saved fixtures -> ingest -> dedup -> debug files and CLI banner."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from typer.testing import CliRunner

from newsdigest import config
from newsdigest.cli import app
from newsdigest.connectors.base import fixture_get_text
from newsdigest.models import Article, StoryCluster
from newsdigest.pipeline import ingest, run_until_dedup

FETCHED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
SOURCE_NAMES = [source.name for source in config.SOURCES]


def failing_get_text_for(bad_url: str) -> Callable[[str], str]:
    """A getter that serves fixtures but raises for one URL (simulates a dead source)."""

    def get_text(url: str) -> str:
        if url == bad_url:
            raise ConnectionError("simulated network failure")
        return fixture_get_text(url)

    return get_text


def always_failing_get_text(url: str) -> str:
    raise ConnectionError(f"simulated network failure for {url}")


# --- ingest ---------------------------------------------------------------------------


def test_ingest_all_sources_from_fixtures() -> None:
    result = ingest(config.SOURCES, fixture_get_text, FETCHED_AT)

    assert sorted(result.stats.articles_fetched) == sorted(SOURCE_NAMES)
    assert all(count > 0 for count in result.stats.articles_fetched.values())
    assert result.stats.fetch_errors == {}
    assert result.stats.articles_after_cleaning == len(result.articles) > 0
    assert {article.source_name for article in result.articles} == set(SOURCE_NAMES)


def test_one_failing_source_does_not_stop_the_others() -> None:
    dead = config.SOURCES[1]

    result = ingest(config.SOURCES, failing_get_text_for(dead.url), FETCHED_AT)

    assert list(result.stats.fetch_errors) == [dead.name]
    assert result.stats.fetch_errors[dead.name]  # the error message is kept
    alive = [name for name in SOURCE_NAMES if name != dead.name]
    assert all(result.stats.articles_fetched[name] > 0 for name in alive)
    assert {article.source_name for article in result.articles} == set(alive)


def test_all_sources_failing_returns_no_articles_and_all_errors() -> None:
    result = ingest(config.SOURCES, always_failing_get_text, FETCHED_AT)

    assert result.articles == []
    assert sorted(result.stats.fetch_errors) == sorted(SOURCE_NAMES)
    assert result.stats.articles_after_cleaning == 0


def test_ingest_no_sources() -> None:
    result = ingest([], fixture_get_text, FETCHED_AT)
    assert result.articles == []
    assert result.stats.articles_fetched == {}


# --- run_until_dedup ------------------------------------------------------------------


def read_json_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def test_run_until_dedup_writes_debug_files_and_stats(tmp_path: Path) -> None:
    stats = run_until_dedup(fixture_get_text, tmp_path, FETCHED_AT)

    articles = [
        Article.model_validate(item) for item in read_json_list(tmp_path / "01_articles.json")
    ]
    clusters = [
        StoryCluster.model_validate(item) for item in read_json_list(tmp_path / "02_clusters.json")
    ]

    assert sorted(stats.articles_fetched) == sorted(SOURCE_NAMES)
    assert all(count > 0 for count in stats.articles_fetched.values())
    assert len(articles) == stats.articles_after_cleaning
    assert len(clusters) == stats.clusters > 0
    # Every cleaned article is either merged away or sits in a cluster.
    assert stats.articles_after_cleaning - stats.duplicates_merged == stats.clusters


def test_run_until_dedup_creates_missing_debug_dir(tmp_path: Path) -> None:
    debug_dir = tmp_path / "debug" / "run1"
    run_until_dedup(fixture_get_text, debug_dir, FETCHED_AT)
    assert (debug_dir / "02_clusters.json").exists()


def test_run_until_dedup_is_repeatable(tmp_path: Path) -> None:
    run_until_dedup(fixture_get_text, tmp_path / "a", FETCHED_AT)
    run_until_dedup(fixture_get_text, tmp_path / "b", FETCHED_AT)

    first = (tmp_path / "a" / "02_clusters.json").read_text(encoding="utf-8")
    second = (tmp_path / "b" / "02_clusters.json").read_text(encoding="utf-8")
    assert first == second


# --- CLI ------------------------------------------------------------------------------


def test_cli_offline_until_dedup_prints_banner_and_counts(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["run", "--offline", "--until", "dedup", "--debug-dir", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert "OFFLINE / FAKE LLM" in result.output
    for name in SOURCE_NAMES:
        assert name in result.output
    assert "clusters" in result.output.lower()
    assert "merged" in result.output.lower()
    assert (tmp_path / "02_clusters.json").exists()


def test_source_with_zero_parsed_items_is_a_fetch_error() -> None:
    # A bot-challenge HTML page served instead of the RSS feed parses to 0 items.
    broken = config.SOURCES[0]

    def get_text(url: str) -> str:
        if url == broken.url:
            return "<html><body>Checking your browser...</body></html>"
        return fixture_get_text(url)

    result = ingest(config.SOURCES, get_text, FETCHED_AT)

    assert "0 items" in result.stats.fetch_errors[broken.name]
    assert broken.name not in result.stats.articles_fetched
    assert broken.name not in {article.source_name for article in result.articles}

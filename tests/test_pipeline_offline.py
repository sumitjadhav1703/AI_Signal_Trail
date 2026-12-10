"""Offline end-to-end tests: saved fixtures -> ingest -> dedup -> debug files, and the CLI."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from newsdigest import cli, config
from newsdigest.cli import app
from newsdigest.connectors.base import fixture_get_text
from newsdigest.fake_llm import FakeLLM, offline_verifier_llm
from newsdigest.models import Article, Edition, StoryCluster
from newsdigest.pipeline import ingest, run_pipeline
from newsdigest.storage import latest_edition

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


# --- run_pipeline(until="dedup") -------------------------------------------------------


def no_answer_llm() -> FakeLLM:
    """Raises KeyError if called: a dedup-only run must never reach the LLM."""
    return FakeLLM({}, default=None)


def read_json_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def test_run_pipeline_until_dedup_writes_debug_files_and_stats(tmp_path: Path) -> None:
    llm = no_answer_llm()
    verifier = no_answer_llm()
    result = run_pipeline(fixture_get_text, llm, verifier, tmp_path, FETCHED_AT, until="dedup")
    stats = result.stats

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
    # Stopped after dedup: no LLM call, no later stage output.
    assert llm.calls == []
    assert verifier.calls == []
    assert result.ranked == []
    assert stats.llm_calls == {}
    assert not (tmp_path / "03_extracted.json").exists()


def test_run_pipeline_until_dedup_creates_missing_debug_dir(tmp_path: Path) -> None:
    debug_dir = tmp_path / "debug" / "run1"
    run_pipeline(
        fixture_get_text, no_answer_llm(), no_answer_llm(), debug_dir, FETCHED_AT, until="dedup"
    )
    assert (debug_dir / "02_clusters.json").exists()


def test_run_pipeline_until_dedup_is_repeatable(tmp_path: Path) -> None:
    for name in ["a", "b"]:
        run_pipeline(
            fixture_get_text,
            no_answer_llm(),
            no_answer_llm(),
            tmp_path / name,
            FETCHED_AT,
            until="dedup",
        )

    first = (tmp_path / "a" / "02_clusters.json").read_text(encoding="utf-8")
    second = (tmp_path / "b" / "02_clusters.json").read_text(encoding="utf-8")
    assert first == second


# --- CLI ------------------------------------------------------------------------------


def full_run_args(tmp_path: Path) -> list[str]:
    """A full offline run that writes its debug, edition and db files only under tmp_path."""
    return [
        "run",
        "--offline",
        "--debug-dir",
        str(tmp_path),
        "--out-dir",
        str(tmp_path / "out"),
        "--db",
        str(tmp_path / "e.db"),
    ]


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


def test_cli_offline_full_run_prints_counts_and_publishes(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    assert "OFFLINE / FAKE LLM" in result.output
    output = result.output.lower()
    for label in ["extracted", "irrelevant", "needs review", "published", "llm calls", "tokens"]:
        assert label in output, f"missing {label!r} in:\n{result.output}"
    # Counted before the caps, so it can be larger than the flagged cards in the edition.
    assert "Needs review (before rank):" in result.output
    # Default --until is "rank": every stage file is written.
    ranked = read_json_list(tmp_path / "05_ranked.json")
    # Fails if offline ranks with the wall clock: once the fixtures are > MAX_AGE_DAYS old,
    # nothing would be published. Offline must use the fixtures' fixed fetch time.
    assert ranked, "offline demo published nothing"
    published_line = next(line for line in output.splitlines() if "published" in line)
    assert str(len(ranked)) in published_line


def test_cli_offline_full_run_prints_verify_flags_added(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    grounded = read_json_list(tmp_path / "04_grounded.json")
    verified = read_json_list(tmp_path / "04b_verified.json")
    # Items Layer 1 passed and Layer 2 flagged (the verifier can only add flags).
    added = sum(
        not before["needs_review"] and after["needs_review"]
        for before, after in zip(grounded, verified, strict=True)
    )
    flags_line = next(
        (line for line in result.output.lower().splitlines() if "verify flags added" in line),
        None,
    )
    assert flags_line is not None, result.output
    assert str(added) in flags_line


def verifier_warning_lines(output: str) -> list[str]:
    return [
        line for line in output.splitlines() if "WARNING" in line and "verifier" in line.lower()
    ]


def test_cli_warns_when_every_verifier_call_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A full outage: every item is kept at its Layer 1 status, so the run must say so.
    monkeypatch.setattr(cli, "offline_verifier_llm", lambda: FakeLLM({}, None))
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    assert "verifier failures: 0" not in result.output.lower()  # calls were made and failed
    assert verifier_warning_lines(result.output), result.output


def test_cli_does_not_warn_when_some_verifier_calls_worked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = offline_verifier_llm().responses
    first_url = next(iter(recorded))
    only_one = FakeLLM({first_url: recorded[first_url]}, None)  # the other items fail
    monkeypatch.setattr(cli, "offline_verifier_llm", lambda: only_one)
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    assert verifier_warning_lines(result.output) == []


def test_cli_normal_offline_run_has_no_verifier_warning(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    assert verifier_warning_lines(result.output) == []


def test_cli_until_verify_stops_before_rank(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["run", "--offline", "--until", "verify", "--debug-dir", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert "verify" in result.output.lower()
    assert (tmp_path / "04b_verified.json").exists()
    assert not (tmp_path / "05_ranked.json").exists()


def test_cli_until_ground_stops_before_rank(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["run", "--offline", "--until", "ground", "--debug-dir", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "04_grounded.json").exists()
    assert not (tmp_path / "05_ranked.json").exists()


@pytest.mark.parametrize("bad_until", ["bogus", "", "RANK", "dedupe"])
def test_cli_unknown_until_is_a_usage_error(tmp_path: Path, bad_until: str) -> None:
    result = CliRunner().invoke(
        app, ["run", "--offline", "--until", bad_until, "--debug-dir", str(tmp_path)]
    )

    assert result.exit_code == 2, result.output
    assert not (tmp_path / "01_articles.json").exists()  # rejected before any work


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


def test_cli_full_run_writes_edition_files_and_saves_to_db(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 0, result.output
    out_dir = tmp_path / "out"
    markdown = (out_dir / "edition.md").read_text(encoding="utf-8")
    edition = Edition.model_validate_json((out_dir / "edition.json").read_text(encoding="utf-8"))
    assert markdown.startswith("# Startup News Digest")
    assert edition.mode == "offline"
    stored = latest_edition(tmp_path / "e.db")
    assert stored is not None
    assert stored.edition == edition
    assert stored.markdown == markdown
    output = result.output.lower()
    assert "cost" in output
    assert "runtime" in output


def test_cli_until_ground_writes_no_edition_and_no_db(tmp_path: Path) -> None:
    args = [*full_run_args(tmp_path), "--until", "ground"]
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "e.db").exists()


def test_cli_run_that_publishes_nothing_exits_1_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An LLM that knows no cluster: every extraction fails, like a bad key or no network.
    monkeypatch.setattr(cli, "offline_llm", lambda: FakeLLM({}, None))
    result = CliRunner().invoke(app, full_run_args(tmp_path))

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)  # a clean exit, not a crash (also code 1)
    assert "published nothing" in result.output.lower()
    assert not (tmp_path / "out" / "edition.md").exists()
    assert not (tmp_path / "out" / "edition.json").exists()
    assert latest_edition(tmp_path / "e.db") is None

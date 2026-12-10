"""Tests for newsdigest/storage.py: save editions to SQLite and read back the latest one."""

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from newsdigest.models import StoredEdition
from newsdigest.storage import latest_edition, save_edition
from tests.phase3_helpers import empty_edition

MARKDOWN = "# Startup News Digest — 2026-12-10\n\n### Zürich ⚠ needs review €100M\n"


def table_names(db_path: Path) -> list[str]:
    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return [row[0] for row in rows]


def test_latest_on_missing_db_is_none(tmp_path: Path) -> None:
    assert latest_edition(tmp_path / "missing.db") is None


def test_latest_on_db_without_table_is_none(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.db"
    sqlite3.connect(db_path).close()  # an empty SQLite file: no editions table yet
    assert latest_edition(db_path) is None


def test_save_creates_the_table_and_latest_returns_the_same_edition(tmp_path: Path) -> None:
    db_path = tmp_path / "e.db"
    edition = empty_edition()

    save_edition(db_path, edition, MARKDOWN)

    assert "editions" in table_names(db_path)
    assert latest_edition(db_path) == StoredEdition(edition=edition, markdown=MARKDOWN)


def test_latest_is_the_last_saved_even_with_the_same_edition_id(tmp_path: Path) -> None:
    db_path = tmp_path / "e.db"
    save_edition(db_path, empty_edition("20261210T090000Z-offline"), "first")
    save_edition(db_path, empty_edition("20261210T090000Z-live"), "second")
    save_edition(db_path, empty_edition("20261210T090000Z-offline"), "third")

    stored = latest_edition(db_path)

    assert stored is not None
    assert stored.markdown == "third"
    assert stored.edition.edition_id == "20261210T090000Z-offline"
    with closing(sqlite3.connect(db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM editions").fetchone()[0] == 3


@pytest.mark.parametrize(
    "bad_json",
    [
        "{not json",
        '{"edition_id": "x"}',  # an older model: required fields missing
    ],
)
def test_unreadable_latest_row_is_none_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bad_json: str
) -> None:
    db_path = tmp_path / "e.db"
    save_edition(db_path, empty_edition(), MARKDOWN)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("UPDATE editions SET json = ?", (bad_json,))

    with caplog.at_level(logging.WARNING):
        assert latest_edition(db_path) is None

    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_corrupt_newest_row_falls_back_to_an_older_good_edition(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "e.db"
    save_edition(db_path, empty_edition("20261209T090000Z-offline"), "good")
    save_edition(db_path, empty_edition("20261210T090000Z-offline"), "bad")
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("UPDATE editions SET json = '{not json' WHERE markdown = 'bad'")

    with caplog.at_level(logging.WARNING):
        stored = latest_edition(db_path)

    assert stored is not None
    assert stored.markdown == "good"
    assert stored.edition.edition_id == "20261209T090000Z-offline"
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def write_old_schema_db(db_path: Path) -> None:
    """An editions table from an older version: no json / markdown columns."""
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("CREATE TABLE editions (id INTEGER PRIMARY KEY, data TEXT)")
        connection.execute("INSERT INTO editions (data) VALUES ('old')")


def write_not_sqlite(db_path: Path) -> None:
    db_path.write_bytes(b"this is not a SQLite database\n" * 100)


@pytest.mark.parametrize("make_bad_db", [write_not_sqlite, write_old_schema_db])
def test_unusable_db_file_reads_as_no_edition_and_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, make_bad_db
) -> None:
    db_path = tmp_path / "editions.db"
    make_bad_db(db_path)

    with caplog.at_level(logging.WARNING):
        assert latest_edition(db_path) is None

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("editions.db" in message for message in warnings), warnings

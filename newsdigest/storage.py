"""
WHAT: Save editions to a SQLite file and read back the latest one.
INPUT:  Edition + rendered markdown — from publish.py (called by cli.py and api.py)
OUTPUT: StoredEdition | None — served by api.py at GET /editions/latest
WHY:    stdlib sqlite3 and one table: the edition is kept as its JSON text, so the table
        never changes. Rows saved before a model change may no longer validate: they are
        skipped with a warning; delete editions.db after a model change.
"""

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import ValidationError

from newsdigest.models import Edition, StoredEdition

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS editions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    edition_id TEXT,
    generated_at TEXT,
    mode TEXT,
    json TEXT,
    markdown TEXT
)
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the db file and make sure the editions table exists."""
    connection = sqlite3.connect(db_path)
    connection.execute(CREATE_TABLE_SQL)
    return connection


def save_edition(db_path: Path, edition: Edition, markdown: str) -> None:
    # closing() closes the file; the inner `with connection` commits the insert.
    with closing(connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO editions (edition_id, generated_at, mode, json, markdown) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                edition.edition_id,
                edition.generated_at.isoformat(),
                edition.mode,
                edition.model_dump_json(),
                markdown,
            ),
        )


def latest_edition(db_path: Path) -> StoredEdition | None:
    """The last inserted edition (by row id, so reruns with the same edition_id still win)."""
    if not db_path.exists():
        return None  # reading must not create an empty db file
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT json, markdown FROM editions ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    # DATA: (JSON text, markdown text) row -> StoredEdition
    try:
        edition = Edition.model_validate_json(row[0])
    except ValidationError as error:
        # An unreadable row is treated as "no edition" (API 404), not a server error.
        logger.warning("Latest stored edition is unreadable, delete %s: %s", db_path, error)
        return None
    return StoredEdition(edition=edition, markdown=row[1])

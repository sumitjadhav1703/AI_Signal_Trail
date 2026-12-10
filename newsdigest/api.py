"""
WHAT: HTTP API: generate an edition, serve the latest one, health check.
INPUT:  HTTP requests — from a browser, curl or a frontend (run with `uvicorn newsdigest.api:app`)
OUTPUT: JSON / markdown responses; editions saved to the SQLite file by storage.py
WHY:    create_app takes the db and debug paths, so tests run on a temp db; endpoints are
        plain sync functions because a run is blocking work (about a minute live). One run at a
        time (a lock per app): a second POST while one runs gets 409.
"""

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Response, status

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.digest import edition_to_json
from newsdigest.models import Edition
from newsdigest.publish import generate_edition
from newsdigest.storage import latest_edition, save_edition

NO_KEY_DETAIL = "MODEL_API_KEY is not set; use ?offline=true"
NO_EDITION_DETAIL = "No edition yet. POST /editions/generate first."
NOTHING_PUBLISHED_DETAIL = (
    "Run published nothing (all clusters failed or no articles); latest edition unchanged"
)
RUN_BUSY_DETAIL = "A run is already in progress; try again when it finishes"

logger = logging.getLogger(__name__)

# uvicorn configures only its own loggers; without this the run summary goes nowhere.
logging.basicConfig(level=logging.INFO)


def api_key_is_set() -> bool:
    return bool(Settings().model_api_key.get_secret_value())


def run_and_save(offline: bool, db_path: Path, debug_dir: Path) -> Edition:
    stored = generate_edition(offline, debug_dir)
    edition = stored.edition
    # A bad key or no network gives an empty edition: it must not replace a good one.
    if edition.run_stats.items_published == 0:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=NOTHING_PUBLISHED_DETAIL
        )
    try:
        save_edition(db_path, edition, stored.markdown)
    except sqlite3.Error as error:
        # Not a SQLite file or a table from an older version: tell the user which file.
        logger.warning("Cannot save the edition to %s: %s", db_path, error)
        detail = f"Cannot save to {db_path.name} ({error}); if it is old or broken, delete it"
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail
        ) from error
    return edition


def create_app(db_path: Path, debug_dir: Path) -> FastAPI:
    app = FastAPI(title="Startup News Digest")
    run_lock = threading.Lock()  # per app, not global: each test app has its own

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/editions/generate")
    def generate(offline: Annotated[bool, Query()] = False) -> dict[str, object]:
        # Checked before the run, so a missing key fails fast and nothing is saved.
        if not offline and not api_key_is_set():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NO_KEY_DETAIL
            )
        # Non-blocking: a second request is told "busy" instead of waiting a minute.
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=RUN_BUSY_DETAIL)
        try:
            edition = run_and_save(offline, db_path, debug_dir)
        finally:
            run_lock.release()  # also after an error, so the next run is not blocked forever
        return {
            "edition_id": edition.edition_id,
            "mode": edition.mode,
            "run_stats": edition.run_stats,
        }

    # alias: the URL says ?format=md, but `format` would shadow the Python builtin.
    @app.get("/editions/latest")
    def latest(
        output_format: Annotated[Literal["json", "md"], Query(alias="format")] = "json",
    ) -> Response:
        stored = latest_edition(db_path)
        if stored is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NO_EDITION_DETAIL)
        if output_format == "md":
            return Response(content=stored.markdown, media_type="text/markdown")
        return Response(content=edition_to_json(stored.edition), media_type="application/json")

    return app


# No I/O happens here: the db file is opened only when a request needs it.
app = create_app(config.DB_PATH, config.DEBUG_DIR)

"""Tests for newsdigest/publish.py: one offline run -> StoredEdition, and the two output files."""

from pathlib import Path

import pytest

from newsdigest import config
from newsdigest.models import Edition, EditionItem, StoredEdition
from newsdigest.publish import generate_edition, write_edition_files


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> StoredEdition:
    return generate_edition(offline=True, debug_dir=tmp_path_factory.mktemp("debug"))


def all_cards(edition: Edition) -> list[EditionItem]:
    sections = edition.sections
    return sections.fundraising + sections.talent_moves + sections.hiring + sections.spotlight


def test_offline_edition_is_frozen_in_time(stored: StoredEdition) -> None:
    edition = stored.edition
    assert edition.mode == "offline"
    assert edition.generated_at == config.OFFLINE_FETCHED_AT
    assert edition.edition_id == "20261210T090000Z-offline"


def test_published_count_matches_the_sections(stored: StoredEdition) -> None:
    edition = stored.edition
    assert len(all_cards(edition)) == edition.run_stats.items_published > 0


def test_run_stats_have_runtime_and_zero_cost_for_fake_models(stored: StoredEdition) -> None:
    stats = stored.edition.run_stats
    assert stats.runtime_seconds >= 0
    assert stats.estimated_cost_usd == 0.0  # "fake-llm" has no price
    assert stats.llm_usage["extract"].input_tokens > 0  # tokens are still counted


def test_markdown_is_rendered(stored: StoredEdition) -> None:
    assert stored.markdown.startswith("# Startup News Digest")
    assert "OFFLINE / FAKE LLM" in stored.markdown


def test_seeded_dotfile_error_is_published_and_marked_needs_review(stored: StoredEdition) -> None:
    # The recorded Dotfile amount was changed to "€15 million"; grounding must flag it, and
    # the demo must SHOW the flag: one flagged card per section survives the caps.
    [dotfile] = [card for card in all_cards(stored.edition) if card.company == "Dotfile"]
    assert dotfile.status == "needs_review"
    assert any("€15 million" in reason for reason in dotfile.review_reasons)
    assert f"{dotfile.headline} ⚠ needs review" in stored.markdown


def test_every_card_status_matches_its_reasons(stored: StoredEdition) -> None:
    for card in all_cards(stored.edition):
        assert (card.status == "verified") == (card.review_reasons == [])


def test_write_edition_files_writes_md_and_json(stored: StoredEdition, tmp_path: Path) -> None:
    out_dir = tmp_path / "out"  # does not exist yet

    write_edition_files(stored, out_dir)

    assert (out_dir / "edition.md").read_text(encoding="utf-8") == stored.markdown
    json_text = (out_dir / "edition.json").read_text(encoding="utf-8")
    assert Edition.model_validate_json(json_text) == stored.edition

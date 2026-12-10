"""Offline run_pipeline tests: fixtures + recorded REAL LLM answers
-> extract -> ground -> verify -> rank.

The recorded answers (tests/fixtures/llm_responses.json) contain ONE seeded error: the Dotfile
amount was changed to "€15 million". Layer 1 grounding must catch it (the phase "done when").
The full run uses the recorded verifier answers (tests/fixtures/verifier_responses.json).
"""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from newsdigest import config
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import cluster_articles
from newsdigest.fake_llm import FakeLLM, offline_llm, offline_verifier_llm
from newsdigest.grounding import ground_all
from newsdigest.models import ExtractedItem, PipelineResult, RankedItem, RunStats, StoryCluster
from newsdigest.pipeline import ingest, run_pipeline
from newsdigest.rank import filter_and_rank
from newsdigest.verify_llm import verify_all

# Same fetch time as scripts/record_llm_fixtures.py, so clusters match the recorded keys.
FETCHED_AT = datetime(2026, 12, 10, 9, tzinfo=UTC)
RECORDED_ANSWERS = 40
SEEDED_ERROR_FACT = "amount: €15 million"

STAGE_FILES = [
    "01_articles.json",
    "02_clusters.json",
    "03_extracted.json",
    "04_grounded.json",
    "04b_verified.json",
    "05_ranked.json",
]
# Verifier answer meaning "no claim confirmed": every checked, unflagged item gets flagged.
NOTHING_CONFIRMED = '{"verdicts": []}'


def flag_all_verifier() -> FakeLLM:
    """A verifier independent of the recorded file: it flags every item it checks."""
    return FakeLLM({}, default=NOTHING_CONFIRMED, model="flag-all-verifier")


def read_json_list(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def read_clusters(debug_dir: Path) -> dict[str, StoryCluster]:
    data = read_json_list(debug_dir / "02_clusters.json")
    clusters = [StoryCluster.model_validate(cluster) for cluster in data]
    return {cluster.cluster_id: cluster for cluster in clusters}


def read_items(path: Path) -> list[ExtractedItem]:
    return [ExtractedItem.model_validate(item) for item in read_json_list(path)]


# One full offline run shared by the read-only tests below (the run takes a moment).
@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[PipelineResult, Path]:
    debug_dir = tmp_path_factory.mktemp("full_run")
    result = run_pipeline(
        fixture_get_text, offline_llm(), offline_verifier_llm(), debug_dir, FETCHED_AT
    )
    return result, debug_dir


# --- offline_llm --------------------------------------------------------------------------


def test_offline_llm_has_one_answer_per_fixture_cluster() -> None:
    llm = offline_llm()
    articles = ingest(config.SOURCES, fixture_get_text, FETCHED_AT).articles
    clusters = cluster_articles(articles).clusters
    primary_urls = {cluster.primary_article().normalized_url for cluster in clusters}

    assert isinstance(llm, FakeLLM)
    assert llm.default is None  # an unknown cluster must fail loudly, not get a random answer
    assert len(llm.responses) == RECORDED_ANSWERS
    assert set(llm.responses) == primary_urls  # no stale keys, no cluster left out
    on_disk = json.loads(Path(config.OFFLINE_LLM_RESPONSES).read_text(encoding="utf-8"))
    assert llm.responses == on_disk


# NOTE: fails (FileNotFoundError) until the main agent records
# tests/fixtures/verifier_responses.json with scripts/record_llm_fixtures.py.
# Deliberately NOT skipped: the offline demo needs the file.
def test_offline_verifier_llm_replays_recorded_answers_for_fixture_clusters() -> None:
    verifier = offline_verifier_llm()
    articles = ingest(config.SOURCES, fixture_get_text, FETCHED_AT).articles
    primary_urls = {c.primary_article().normalized_url for c in cluster_articles(articles).clusters}

    assert isinstance(verifier, FakeLLM)
    assert verifier.default is None  # an unrecorded item fails (kept at Layer 1), never guessed
    assert verifier.responses  # at least one recorded answer
    assert set(verifier.responses) <= primary_urls  # no stale keys
    on_disk = json.loads(Path(config.OFFLINE_VERIFIER_RESPONSES).read_text(encoding="utf-8"))
    assert verifier.responses == on_disk


# --- full run --------------------------------------------------------------------------------


def test_full_run_publishes_only_grounded_relevant_items(
    full_run: tuple[PipelineResult, Path],
) -> None:
    result, debug_dir = full_run
    clusters = read_clusters(debug_dir)

    assert result.ranked
    for entry in result.ranked:
        assert entry.item.section != "irrelevant"
        assert entry.item.source_urls
        assert set(entry.item.source_urls) <= set(clusters[entry.item.cluster_id].source_urls())


def test_full_run_ranking_order_and_caps(full_run: tuple[PipelineResult, Path]) -> None:
    result, _ = full_run
    flags = [entry.item.needs_review for entry in result.ranked]
    verified = [entry.score for entry in result.ranked if not entry.item.needs_review]
    flagged = [entry.score for entry in result.ranked if entry.item.needs_review]

    assert flags == sorted(flags)  # every verified item before every flagged one
    assert verified == sorted(verified, reverse=True)
    assert flagged == sorted(flagged, reverse=True)
    # Each section: up to PER_SECTION_CAP verified + up to FLAGGED_PER_SECTION_CAP flagged.
    per_group = Counter((entry.item.section, entry.item.needs_review) for entry in result.ranked)
    for (_, needs_review), count in per_group.items():
        cap = config.FLAGGED_PER_SECTION_CAP if needs_review else config.PER_SECTION_CAP
        assert count <= cap
    assert len(result.ranked) <= config.TOP_N


def test_full_run_stats(full_run: tuple[PipelineResult, Path]) -> None:
    result, debug_dir = full_run
    stats = result.stats
    extracted = read_items(debug_dir / "03_extracted.json")
    verified = read_items(debug_dir / "04b_verified.json")

    assert stats.clusters == RECORDED_ANSWERS
    assert stats.extraction_failures == 0
    assert stats.llm_calls["extract"] == stats.clusters  # one call each, no retries needed
    assert stats.llm_usage["extract"].input_tokens > 0
    assert stats.items_extracted == len(extracted) == RECORDED_ANSWERS
    assert stats.irrelevant_dropped == sum(item.section == "irrelevant" for item in extracted)
    assert stats.irrelevant_dropped > 0
    # Counted AFTER the verifier, so Layer 2 flags are included.
    assert stats.needs_review == sum(
        item.needs_review for item in verified if item.section != "irrelevant"
    )
    assert stats.needs_review >= 1  # at least the seeded Dotfile error
    assert stats.items_published == len(result.ranked)
    assert stats.verifier_model == offline_verifier_llm().model


def test_full_run_debug_files_match_each_stage(full_run: tuple[PipelineResult, Path]) -> None:
    """03 = every item; 04 = ground(03); 04b = verify(04); 05 = rank(04b, now=fetched_at)."""
    result, debug_dir = full_run
    clusters = read_clusters(debug_dir)
    extracted = read_items(debug_dir / "03_extracted.json")
    grounded = read_items(debug_dir / "04_grounded.json")
    verified = read_items(debug_dir / "04b_verified.json")
    ranked = [RankedItem.model_validate(r) for r in read_json_list(debug_dir / "05_ranked.json")]

    assert any(item.section == "irrelevant" for item in extracted)
    assert grounded == ground_all(extracted, clusters)
    assert verified == verify_all(grounded, clusters, offline_verifier_llm(), RunStats())
    # Rank must use fetched_at as "now", never the wall clock, so offline runs are repeatable.
    assert result.ranked == filter_and_rank(verified, clusters, FETCHED_AT)
    assert ranked == result.ranked


def test_seeded_dotfile_amount_is_flagged_not_dropped(
    full_run: tuple[PipelineResult, Path],
) -> None:
    """THE PHASE "DONE WHEN": grounding catches the hallucinated "€15 million"."""
    _, debug_dir = full_run
    grounded = read_items(debug_dir / "04_grounded.json")
    dotfile = [item for item in grounded if item.company == "Dotfile"]

    assert len(dotfile) == 1  # kept (demoted), not dropped
    item = dotfile[0]
    assert item.needs_review is True
    assert item.checks.code is not None
    assert SEEDED_ERROR_FACT in item.checks.code.facts_missing
    assert item.checks.code.facts_missing == [SEEDED_ERROR_FACT]  # the real facts all pass


def test_verifier_never_clears_a_layer1_flag(full_run: tuple[PipelineResult, Path]) -> None:
    _, debug_dir = full_run
    grounded = read_items(debug_dir / "04_grounded.json")
    verified = read_items(debug_dir / "04b_verified.json")

    assert [item.cluster_id for item in verified] == [item.cluster_id for item in grounded]
    for before, after in zip(grounded, verified, strict=True):
        if before.needs_review:
            assert after.needs_review, f"verifier cleared a Layer 1 flag on {after.cluster_id}"
        assert after.checks.code == before.checks.code


# --- until -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("until", "files_written"),
    [("dedup", 2), ("extract", 3), ("ground", 4), ("verify", 5), ("rank", 6)],
)
def test_until_writes_only_stages_up_to_it(tmp_path: Path, until: str, files_written: int) -> None:
    result = run_pipeline(
        fixture_get_text, offline_llm(), flag_all_verifier(), tmp_path, FETCHED_AT, until=until
    )

    written = sorted(path.name for path in tmp_path.iterdir())
    assert written == STAGE_FILES[:files_written]
    if until != "rank":
        assert result.ranked == []
        assert result.stats.items_published == 0


def test_until_extract_keeps_irrelevant_items(tmp_path: Path) -> None:
    verifier = flag_all_verifier()
    run_pipeline(fixture_get_text, offline_llm(), verifier, tmp_path, FETCHED_AT, until="extract")
    assert verifier.calls == []  # stopped before verify
    extracted = read_items(tmp_path / "03_extracted.json")

    assert len(extracted) == RECORDED_ANSWERS
    assert any(item.section == "irrelevant" for item in extracted)


# --- failures --------------------------------------------------------------------------------


def test_missing_answer_skips_that_cluster_and_run_completes(tmp_path: Path) -> None:
    answers = dict(offline_llm().responses)
    missing_url = next(iter(answers))
    del answers[missing_url]

    result = run_pipeline(
        fixture_get_text, FakeLLM(answers, None), flag_all_verifier(), tmp_path, FETCHED_AT
    )

    assert result.stats.extraction_failures == 1
    assert result.stats.items_extracted == RECORDED_ANSWERS - 1
    assert result.stats.items_published == len(result.ranked) > 0
    skipped = next(
        c.cluster_id
        for c in read_clusters(tmp_path).values()
        if c.primary_article().normalized_url == missing_url
    )
    extracted_ids = {item.cluster_id for item in read_items(tmp_path / "03_extracted.json")}
    assert skipped not in extracted_ids
    assert skipped not in {entry.item.cluster_id for entry in result.ranked}


def test_llm_that_knows_nothing_publishes_nothing(tmp_path: Path) -> None:
    verifier = flag_all_verifier()
    result = run_pipeline(fixture_get_text, FakeLLM({}, None), verifier, tmp_path, FETCHED_AT)

    assert verifier.calls == []  # nothing extracted, nothing to verify
    assert result.stats.extraction_failures == result.stats.clusters > 0
    assert result.stats.items_extracted == 0
    assert result.ranked == []
    assert read_json_list(tmp_path / "05_ranked.json") == []


# --- verify stage with a verifier independent of the recorded file -----------------------------


def test_until_verify_flags_every_checked_item_with_a_flag_all_verifier(tmp_path: Path) -> None:
    verifier = flag_all_verifier()
    result = run_pipeline(
        fixture_get_text, offline_llm(), verifier, tmp_path, FETCHED_AT, until="verify"
    )
    grounded = read_items(tmp_path / "04_grounded.json")
    verified = read_items(tmp_path / "04b_verified.json")
    checked = [
        item
        for item in grounded
        if item.section != "irrelevant"
        and not item.needs_review
        and item.checks.code is not None
        and item.checks.code.facts_checked
    ]
    stats = result.stats

    assert checked, "fixtures should give at least one item Layer 1 passed"
    assert len(verifier.calls) == len(checked) == stats.llm_calls["verify"]
    assert stats.verify_flags_added == len(checked)
    assert stats.verify_failures == 0
    assert stats.verifier_model == "flag-all-verifier"
    assert stats.llm_calls["extract"] == stats.clusters  # extract counter untouched
    assert all(item.needs_review for item in verified if item.section != "irrelevant")
    assert stats.needs_review == sum(
        item.needs_review for item in verified if item.section != "irrelevant"
    )
    assert result.ranked == []
    assert not (tmp_path / "05_ranked.json").exists()


def test_full_run_ranks_the_verified_items(tmp_path: Path) -> None:
    result = run_pipeline(
        fixture_get_text, offline_llm(), flag_all_verifier(), tmp_path, FETCHED_AT
    )
    clusters = read_clusters(tmp_path)
    verified = read_items(tmp_path / "04b_verified.json")

    assert result.ranked == filter_and_rank(verified, clusters, FETCHED_AT)
    assert result.ranked  # flagged items are demoted, not dropped
    assert all(entry.item.needs_review for entry in result.ranked)
    assert result.stats.items_published == len(result.ranked)


def test_verifier_that_always_fails_keeps_layer1_status(tmp_path: Path) -> None:
    # No recorded answers and no default: every verifier call raises KeyError.
    broken = FakeLLM({}, default=None)
    result = run_pipeline(fixture_get_text, offline_llm(), broken, tmp_path, FETCHED_AT)
    grounded = read_items(tmp_path / "04_grounded.json")
    verified = read_items(tmp_path / "04b_verified.json")

    assert [i.needs_review for i in verified] == [i.needs_review for i in grounded]
    assert result.stats.verify_failures == len(broken.calls) > 0
    # Every item sent to the verifier failed: the CLI's full-outage rule must see that.
    assert result.stats.verify_attempted == result.stats.verify_failures
    assert result.stats.verify_flags_added == 0
    assert result.ranked  # the run still publishes

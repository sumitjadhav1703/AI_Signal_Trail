"""Shared Phase 3 test data (digest, storage, publish, API): hand-made items and editions."""

from datetime import UTC, datetime

from newsdigest.models import (
    CodeCheck,
    Edition,
    EditionSections,
    ExtractedItem,
    ItemChecks,
    LLMCheck,
    RankedItem,
    RunStats,
    StoredEdition,
)
from tests.extract_helpers import VALID_ANSWER

GENERATED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
PUBLISHED_AT = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
CODE_REASON = "fact not found in sources: amount: $99 million"
LLM_REASON = "verifier: amount is unsupported"
NOTE_ONLY_REASON = "apply URL replaced by the primary article URL"  # a note, not a flag


def make_checks(code_reasons: list[str], llm_reasons: list[str]) -> ItemChecks:
    code = CodeCheck(
        urls_removed=[],
        evidence_found=True,
        facts_checked=["company: Acme Robotics"],
        facts_missing=[],
        missing_required=[],
        grounding_score=1.0,
        reasons=code_reasons,
    )
    llm = LLMCheck(
        model="muse-spark-1.3-contributor",
        verdicts=[],
        flagged_claims=[],
        reasons=llm_reasons,
        skipped_reason=None,
    )
    return ItemChecks(code=code, llm=llm)


def make_item(
    cluster_id: str = "c1",
    needs_review: bool = False,
    checks: ItemChecks | None = None,
    **fields: object,
) -> ExtractedItem:
    """A fundraising item (VALID_ANSWER) with some LLM fields replaced."""
    return ExtractedItem.model_validate(
        {
            **VALID_ANSWER,
            **fields,
            "cluster_id": cluster_id,
            "article_ids": [f"{cluster_id}_a"],
            "needs_review": needs_review,
            "grounding_score": 1.0,
            "checks": checks or make_checks([], []),
        }
    )


def make_ranked(item: ExtractedItem, score: float = 1.0, estimate: bool = False) -> RankedItem:
    return RankedItem(
        item=item,
        score=score,
        published_at=PUBLISHED_AT,
        published_at_is_estimate=estimate,
        source_names=["Crunchbase News"],
    )


def empty_edition(edition_id: str = "20261210T090000Z-offline") -> Edition:
    """An Edition with no items (storage tests do not need any)."""
    return Edition(
        edition_id=edition_id,
        generated_at=GENERATED_AT,
        mode="offline",
        sections=EditionSections(fundraising=[], talent_moves=[], hiring=[], spotlight=[]),
        run_stats=RunStats(items_published=0),
    )


def published_stored(edition_id: str = "20261210T090000Z-offline") -> StoredEdition:
    """A StoredEdition the API will save: items_published > 0 (an empty run is a 502)."""
    edition = empty_edition(edition_id)
    edition.run_stats.items_published = 1
    return StoredEdition(edition=edition, markdown="# Startup News Digest")

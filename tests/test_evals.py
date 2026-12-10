"""Tests for the Phase 4 eval code (evals/dedup_eval.py, evals/seeded_eval.py, evals/run.py).

Contract: docs/phase4_interfaces.md. Everything here is offline: fixture feeds, recorded
extraction answers, FakeLLM / ScriptedLLM verifiers, no keys. Hand-built cards reuse the
tests/test_verify.py builders so the corrupted items look like real grounded items.
"""

import json
import re
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from evals.dedup_eval import (
    EVAL_THRESHOLDS,
    eval_articles,
    load_extra_articles,
    load_pairs,
    pair_metrics,
    predict_same,
    score_pairs,
    sweep,
)
from evals.models import Card, LabelledPair, ScoredPair, SeededReport
from evals.seeded_eval import (
    CORRUPTIONS,
    correct_cards,
    invented_investor,
    invented_role,
    measure_case,
    run_seeded,
    seeking,
    swapped_company,
    wrong_amount,
    wrong_round,
)
from pydantic import ValidationError

from newsdigest import config
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import make_cluster, money_amounts, pair_score, text_cosines
from newsdigest.fake_llm import FakeLLM
from newsdigest.grounding import cluster_text, quote_found, words_in_sources
from newsdigest.models import Article, StoryCluster
from newsdigest.pipeline import ingest
from newsdigest.urls import normalize_url
from tests.extract_helpers import ScriptedLLM, acme_cluster, kyutai_cluster, make_article
from tests.test_verify import acme_item, all_supported, answer, claims_of, grounded, verdict

EXTRA_JSON = config.REPO_DIR / "evals" / "dedup" / "extra_articles.json"
# The four verbs the seeking corruption turns from "done" into "planned".
DONE_VERBS = re.compile(r"\b(has raised|raises|secures|closed)\b", re.IGNORECASE)
HIRING_URL = "https://news.ycombinator.com/item?id=1"


# ---------- builders ----------


def acme_card() -> Card:
    """A correct fundraising card: Layer 1 passes it (company, round, amount, 2 investors)."""
    return Card(item=acme_item(), cluster=acme_cluster())


def kyutai_card() -> Card:
    """Another card, only used as the source of a different company name."""
    item = acme_item().model_copy(update={"company": "Kyutai"})
    return Card(item=item, cluster=kyutai_cluster())


def hiring_cluster() -> StoryCluster:
    title = "Acme (YC W24) Is Hiring a Product Designer"
    article = make_article("acme_job", title, title, HIRING_URL, source_name="HN Jobs")
    return make_cluster([article])


def hiring_card() -> Card:
    """A correct hiring card: no amount, no round, no done-verbs in the source."""
    cluster = hiring_cluster()
    item = grounded(
        cluster,
        section="hiring",
        headline="Acme is hiring a Product Designer",
        summary="Acme is hiring a Product Designer.",
        company="Acme",
        round=None,
        amount=None,
        investors=[],
        notable_roles=["Product Designer"],
        apply_or_source_url=HIRING_URL,
        evidence_quote="Acme (YC W24) Is Hiring a Product Designer",
    )
    assert item.needs_review is False, item.checks.code
    return Card(item=item, cluster=cluster)


def article_by_url(articles: list[Article], url: str) -> int:
    """Index of the article whose normalized URL matches the pair URL."""
    target = normalize_url(url)
    return next(i for i, article in enumerate(articles) if article.normalized_url == target)


def scored(label: str, score: float, same_source: bool = False, within: bool = True) -> ScoredPair:
    pair = LabelledPair(pair=1, a="https://a.com/1", b="https://b.com/1", label=label, why="test")
    return ScoredPair(pair=pair, score=score, same_source=same_source, within_window=within)


# ---------- pair_metrics ----------


@pytest.mark.parametrize(
    ("labels", "predictions", "counts", "precision", "recall", "f1"),
    [
        # tp, fp, fn, tn
        ([True, True, False, False], [True, False, True, False], (1, 1, 1, 1), 0.5, 0.5, 0.5),
        ([True, True, True, False], [True, True, False, False], (2, 0, 1, 1), 1.0, 2 / 3, 0.8),
        ([True, False], [True, False], (1, 0, 0, 1), 1.0, 1.0, 1.0),
        # Nothing predicted "same": precision undefined, so f1 undefined too.
        ([True, False], [False, False], (0, 0, 1, 1), None, 0.0, None),
        # Nothing labelled "same": recall undefined, so f1 undefined too.
        ([False, False], [True, False], (0, 1, 0, 1), 0.0, None, None),
        # Precision and recall both 0: f1 would divide by zero.
        ([True, False], [False, True], (0, 1, 1, 0), 0.0, 0.0, None),
        ([], [], (0, 0, 0, 0), None, None, None),
    ],
)
def test_pair_metrics_hand_cases(
    labels: list[bool],
    predictions: list[bool],
    counts: tuple[int, int, int, int],
    precision: float | None,
    recall: float | None,
    f1: float | None,
) -> None:
    metrics = pair_metrics(labels, predictions)
    assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == counts
    for got, expected in [
        (metrics.precision, precision),
        (metrics.recall, recall),
        (metrics.f1, f1),
    ]:
        if expected is None:
            assert got is None
        else:
            assert got == pytest.approx(expected)


def test_pair_metrics_rejects_lists_of_different_length() -> None:
    with pytest.raises(ValueError):
        pair_metrics([True, False], [True])


# ---------- predict_same ----------


def two_sources() -> tuple[Article, Article]:
    a = make_article(
        "a1", "Acme Robotics Raises $25M", "Acme Robotics raised $25M.", "https://a.com/1"
    )
    b = make_article(
        "b1",
        "Acme Robotics lands $25M",
        "Acme Robotics got $25M.",
        "https://b.com/1",
        source_name="EU-Startups",
        day=9,
    )
    return a, b


def test_predict_same_uses_pair_score_with_threshold_inclusive() -> None:
    a, b = two_sources()
    score = pair_score(a, b, 0.5)
    assert predict_same(a, b, 0.5, score) is True  # at the threshold: >=
    assert predict_same(a, b, 0.5, score + 0.01) is False


def test_predict_same_false_for_same_source_even_with_top_score() -> None:
    a, b = two_sources()
    same_source_b = b.model_copy(update={"source_name": a.source_name})
    assert predict_same(a, same_source_b, 1.0, 0.0) is False


@pytest.mark.parametrize(("extra_hours", "expected"), [(0, True), (1, False)])
def test_predict_same_respects_the_time_window(extra_hours: int, expected: bool) -> None:
    a, b = two_sources()
    gap = timedelta(hours=config.DEDUP_TIME_WINDOW_HOURS + extra_hours)
    b = b.model_copy(update={"published_at": a.published_at + gap})
    assert predict_same(a, b, 1.0, 0.0) is expected


# ---------- sweep ----------


def test_sweep_one_row_per_given_threshold_in_order() -> None:
    thresholds = [0.3, 0.5, 0.7]
    rows = sweep([scored("same", 0.6), scored("different", 0.4)], thresholds)
    assert [row.threshold for row in rows] == thresholds


def test_sweep_counts_with_the_pipeline_rule() -> None:
    pairs = [
        scored("same", 0.9),
        scored("same", 0.6),
        scored("same", 0.99, same_source=True),  # never predicted: same outlet
        scored("same", 0.99, within=False),  # never predicted: outside the window
        scored("different", 0.65),
        scored("different", 0.2),
    ]
    low, high = sweep(pairs, [0.5, 0.7])
    assert (low.metrics.tp, low.metrics.fp, low.metrics.fn, low.metrics.tn) == (2, 1, 2, 1)
    assert (high.metrics.tp, high.metrics.fp, high.metrics.fn, high.metrics.tn) == (1, 0, 3, 2)


def test_eval_thresholds_are_ascending_and_hold_the_production_threshold() -> None:
    assert sorted(EVAL_THRESHOLDS) == EVAL_THRESHOLDS
    assert EVAL_THRESHOLDS[0] == pytest.approx(0.30)
    assert EVAL_THRESHOLDS[-1] == pytest.approx(0.90)
    assert any(t == pytest.approx(config.DEDUP_THRESHOLD) for t in EVAL_THRESHOLDS)


def test_sweep_on_real_pairs_recall_never_rises_with_the_threshold() -> None:
    rows = sweep(score_pairs(load_pairs(), eval_articles()), EVAL_THRESHOLDS)
    assert len(rows) == len(EVAL_THRESHOLDS)
    recalls = [row.metrics.recall for row in rows]
    assert None not in recalls  # the data has "same" pairs, so recall is always defined
    assert all(later <= earlier for earlier, later in zip(recalls, recalls[1:], strict=False))


# ---------- data files ----------


def test_labelled_pair_rejects_unknown_label() -> None:
    with pytest.raises(ValidationError):
        LabelledPair(pair=1, a="https://a.com", b="https://b.com", label="maybe", why="x")


def test_pairs_file_has_16_labelled_pairs() -> None:
    pairs = load_pairs()
    assert len(pairs) == 16
    assert {pair.label for pair in pairs} == {"same", "different"}
    assert len({pair.pair for pair in pairs}) == 16  # pair numbers are unique


def test_every_pair_url_is_a_fixture_or_extra_article() -> None:
    known = {article.normalized_url for article in eval_articles()}
    missing = [
        url for pair in load_pairs() for url in (pair.a, pair.b) if normalize_url(url) not in known
    ]
    assert missing == []


def test_extra_articles_clean_into_articles() -> None:
    raw = json.loads(EXTRA_JSON.read_text(encoding="utf-8"))["articles"]
    articles = load_extra_articles()
    assert [article.title for article in articles] == [entry["title"] for entry in raw]
    for article in articles:
        assert article.clean_text.strip()
        assert article.published_at.tzinfo is not None
        assert article.published_at_is_fallback is False  # every extra article has a date


def test_eval_articles_are_fixture_articles_plus_extra_articles() -> None:
    fixture = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT).articles
    urls = [article.normalized_url for article in eval_articles()]
    expected = [article.normalized_url for article in fixture + load_extra_articles()]
    assert sorted(urls) == sorted(expected)


# ---------- score_pairs ----------


def test_score_pairs_uses_one_tfidf_fit_over_all_articles() -> None:
    articles = eval_articles()
    pairs = load_pairs()
    result = score_pairs(pairs, articles)
    assert [row.pair for row in result] == pairs  # same pairs, same order
    cosines = text_cosines(articles)  # the ONE fit over the whole article set
    for row in result:
        i, j = article_by_url(articles, row.pair.a), article_by_url(articles, row.pair.b)
        a, b = articles[i], articles[j]
        assert row.score == pytest.approx(pair_score(a, b, cosines[i][j]))
        assert row.same_source == (a.source_name == b.source_name)


def test_score_pairs_prediction_matches_predict_same() -> None:
    articles = eval_articles()
    cosines = text_cosines(articles)
    threshold = config.DEDUP_THRESHOLD
    for row in score_pairs(load_pairs(), articles):
        i, j = article_by_url(articles, row.pair.a), article_by_url(articles, row.pair.b)
        expected = predict_same(articles[i], articles[j], cosines[i][j], threshold)
        swept = not row.same_source and row.within_window and row.score >= threshold
        assert swept == expected, row.pair.pair


# ---------- seeded corruptions (pure functions) ----------


def amount_shape(amount: str) -> str:
    """The amount with its numbers removed: "$25 million" -> "$ million"."""
    return re.sub(r"[\d.,]", "", amount)


def test_wrong_amount_changes_the_number_and_keeps_currency_and_format() -> None:
    card = acme_card()
    result = wrong_amount(card, [card])
    assert result is not None
    old, new = card.item.amount, result.item.amount
    assert old is not None and new is not None
    assert new != old
    assert amount_shape(new) == amount_shape(old)
    assert {a[0] for a in money_amounts(new)} == {a[0] for a in money_amounts(old)}
    # The changed amount is not in the source: it really is a wrong amount.
    assert not money_amounts(new) <= money_amounts(cluster_text(result.cluster))


def test_swapped_company_takes_another_cards_company() -> None:
    card = acme_card()
    result = swapped_company(card, [card, kyutai_card()])
    assert result is not None
    assert result.item.company == "Kyutai"
    assert not words_in_sources("Kyutai", result.cluster)
    # The old name was in the headline and summary: it is swapped there too.
    assert "Acme Robotics" not in result.item.headline
    assert "Acme Robotics" not in result.item.summary


def test_invented_investor_adds_exactly_one_unsourced_investor() -> None:
    card = acme_card()
    result = invented_investor(card, [card])
    assert result is not None
    old, new = card.item.investors, result.item.investors
    assert new[: len(old)] == old
    assert len(new) == len(old) + 1
    assert not words_in_sources(new[-1], result.cluster)


def test_wrong_round_is_a_different_round_not_in_the_text() -> None:
    card = acme_card()
    result = wrong_round(card, [card])
    assert result is not None
    new = result.item.round
    assert new is not None and new.strip()
    assert new.lower() != "series a"
    assert not words_in_sources(new, result.cluster)


def test_seeking_changes_every_source_text_not_the_facts() -> None:
    card = acme_card()
    result = seeking(card, [card])
    assert result is not None
    for article in result.cluster.articles:
        assert DONE_VERBS.search(article.title) is None, article.title
        assert DONE_VERBS.search(article.clean_text) is None, article.clean_text
    assert "seek" in result.cluster.articles[0].clean_text
    # Same articles (ids, URLs), only their wording changed.
    assert [a.id for a in result.cluster.articles] == [a.id for a in card.cluster.articles]
    # The card's facts are unchanged; its quote follows the new text, so Layer 1 still finds it.
    unchanged = result.item.model_dump(exclude={"evidence_quote"})
    assert unchanged == card.item.model_dump(exclude={"evidence_quote"})
    assert quote_found(result.item.evidence_quote, result.cluster)


def test_invented_role_adds_one_unsourced_role_to_a_hiring_card() -> None:
    card = hiring_card()
    result = invented_role(card, [card])
    assert result is not None
    old, new = card.item.notable_roles, result.item.notable_roles
    assert new[: len(old)] == old
    assert len(new) == len(old) + 1
    assert not words_in_sources(new[-1], result.cluster)


@pytest.mark.parametrize(
    ("corruption", "make_card"),
    [
        (wrong_amount, hiring_card),  # no amount
        (wrong_round, hiring_card),  # no round
        (seeking, hiring_card),  # no done-verb to replace
        (invented_role, acme_card),  # not a hiring card
    ],
    ids=["wrong_amount", "wrong_round", "seeking", "invented_role"],
)
def test_corruption_returns_none_when_not_applicable(corruption, make_card) -> None:
    card = make_card()
    assert corruption(card, [card]) is None


def test_swapped_company_none_without_another_company() -> None:
    card = acme_card()
    assert swapped_company(card, [card, acme_card()]) is None


def test_corruptions_table_lists_the_six_types() -> None:
    assert list(CORRUPTIONS) == [
        "wrong_amount",
        "swapped_company",
        "invented_investor",
        "wrong_round",
        "seeking",
        "invented_role",
    ]


@pytest.mark.parametrize("name", list(CORRUPTIONS))
@pytest.mark.parametrize("make_card", [acme_card, hiring_card])
def test_corruptions_never_change_their_inputs(name: str, make_card) -> None:
    card = make_card()
    others = [card, kyutai_card()]
    before = [c.model_dump() for c in others]
    CORRUPTIONS[name](card, others)
    assert [c.model_dump() for c in others] == before


# ---------- measure_case: the two layers measured independently ----------


def all_unsupported(item) -> str:
    return answer(*(verdict(claim, "unsupported") for claim in claims_of(item)))


def test_verifier_runs_even_when_layer1_flags_the_corrupted_item() -> None:
    card = acme_card()
    bad = wrong_amount(card, [card])
    assert bad is not None
    flagged = grounded(bad.cluster, amount=bad.item.amount)  # Layer 1 claims of the bad card
    verifier = ScriptedLLM([all_unsupported(flagged)])
    case = measure_case("wrong_amount", bad.item, bad.cluster, verifier)
    assert case.code_flag is True
    assert len(verifier.calls) == 1  # needs_review forced False: the verifier was asked
    assert case.llm_flag is True
    assert case.kind == "wrong_amount"


def test_correct_card_with_all_supported_verifier_has_no_flags() -> None:
    card = acme_card()
    verifier = ScriptedLLM([all_supported(card.item)])
    case = measure_case("correct", card.item, card.cluster, verifier)
    assert (case.code_flag, case.llm_flag, case.llm_failed) == (False, False, False)


def test_measure_case_regrounds_instead_of_trusting_old_checks() -> None:
    card = acme_card()
    stale = card.item.model_copy(update={"needs_review": True})  # a stale flag from elsewhere
    case = measure_case("correct", stale, card.cluster, ScriptedLLM([all_supported(card.item)]))
    assert case.code_flag is False


def test_verifier_failure_is_counted_not_a_flag() -> None:
    card = acme_card()
    case = measure_case("correct", card.item, card.cluster, FakeLLM({}, default=None))
    assert case.llm_failed is True
    assert case.llm_flag is False


# ---------- run_seeded on the offline fixtures ----------


@pytest.fixture(scope="module")
def offline_report() -> SeededReport:
    # default=None: every verifier call fails, so only Layer 1 is really measured.
    return run_seeded(FakeLLM({}, default=None))


def summary_of(report: SeededReport, kind: str):
    return next(summary for summary in report.summaries if summary.kind == kind)


def test_correct_cards_are_relevant_unflagged_with_their_cluster() -> None:
    cards = correct_cards()
    assert cards
    for card in cards:
        assert card.item.section != "irrelevant"
        assert card.item.needs_review is False
        assert card.item.cluster_id == card.cluster.cluster_id


def test_run_seeded_has_a_summary_per_type_plus_correct(offline_report: SeededReport) -> None:
    kinds = [summary.kind for summary in offline_report.summaries]
    assert sorted(kinds) == sorted(["correct", *CORRUPTIONS])
    for summary in offline_report.summaries:
        cases = [case for case in offline_report.cases if case.kind == summary.kind]
        assert summary.n == len(cases)
        assert summary.either_caught == sum(c.code_flag or c.llm_flag for c in cases)


def test_run_seeded_offline_llm_column_not_measured(offline_report: SeededReport) -> None:
    for summary in offline_report.summaries:
        assert summary.llm_failed == summary.n
        assert summary.llm_caught == 0


@pytest.mark.parametrize(
    "kind", ["wrong_amount", "swapped_company", "invented_investor", "wrong_round"]
)
def test_layer1_catches_every_literal_corruption(offline_report: SeededReport, kind: str) -> None:
    summary = summary_of(offline_report, kind)
    assert summary.n >= 1
    assert summary.code_caught == summary.n


def test_layer1_cannot_catch_seeking(offline_report: SeededReport) -> None:
    # Layer 1 only finds words: "is seeking to raise $20M" still holds "$20M".
    summary = summary_of(offline_report, "seeking")
    assert summary.n >= 1
    assert summary.code_caught == 0


def test_invented_role_cases_exist(offline_report: SeededReport) -> None:
    assert summary_of(offline_report, "invented_role").n >= 1


def test_layer1_never_flags_correct_cards(offline_report: SeededReport) -> None:
    summary = summary_of(offline_report, "correct")
    assert summary.n == len(correct_cards())
    assert summary.code_caught == 0


# ---------- evals/run.py ----------


def test_runner_offline_writes_report(tmp_path: Path) -> None:
    default_report = config.REPO_DIR / "evals" / "report.md"
    before = default_report.read_text(encoding="utf-8") if default_report.exists() else None
    out = tmp_path / "report.md"
    result = subprocess.run(
        [sys.executable, "-m", "evals.run", "--offline", "--out", str(out)],
        cwd=config.REPO_DIR,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    text = out.read_text(encoding="utf-8")
    assert "OFFLINE" in text.splitlines()[0] or "OFFLINE" in text[:500]
    table_rows = [line for line in text.splitlines() if line.startswith("|")]
    assert any(f"{config.DEDUP_THRESHOLD:.2f}" in row for row in table_rows)
    for kind in CORRUPTIONS:
        assert any(kind in row for row in table_rows), kind
    assert "not measured" in text
    # --out was given: the committed live report is left alone.
    after = default_report.read_text(encoding="utf-8") if default_report.exists() else None
    assert after == before


# ---------- separation ----------


def test_pipeline_never_imports_evals() -> None:
    import_evals = re.compile(r"^\s*(from|import)\s+evals\b", re.MULTILINE)
    offenders = [
        str(path)
        for path in (config.REPO_DIR / "newsdigest").rglob("*.py")
        if import_evals.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []

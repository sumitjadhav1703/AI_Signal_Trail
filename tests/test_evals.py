"""Tests for the Phase 4 eval code (evals/dedup_eval.py, evals/seeded_eval.py, evals/run.py).

Contract: docs/phase4_interfaces.md. Everything here is offline: fixture feeds, recorded
extraction answers, FakeLLM / ScriptedLLM verifiers, no keys. Hand-built cards reuse the
tests/test_verify.py builders so the corrupted items look like real grounded items.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import timedelta

import pytest
from pydantic import ValidationError

from evals import dedup_eval, run, seeded_eval
from evals.dedup_eval import (
    EVAL_THRESHOLDS,
    eval_articles,
    load_extra_articles,
    load_pairs,
    pair_metrics,
    predicted,
    score_pairs,
    sweep,
)
from evals.models import Card, LabelledPair, ScoredPair, SeededCase, SeededReport
from evals.seeded_eval import (
    CORRUPTIONS,
    correct_cards,
    invented_investor,
    invented_role,
    measure_case,
    misattributed_amount,
    run_seeded,
    seeking,
    swapped_company,
    wrong_amount,
    wrong_round,
)
from newsdigest import config, verify_llm
from newsdigest.config import Settings
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import (
    make_cluster,
    money_amounts,
    pair_score,
    text_cosines,
    within_time_window,
)
from newsdigest.extract import extract_all
from newsdigest.fake_llm import FakeLLM, offline_llm
from newsdigest.grounding import (
    amount_in_text,
    cluster_text,
    ground_all,
    ground_item,
    quote_found,
    words_in_sources,
)
from newsdigest.models import Article, ItemChecks, RunStats, StoryCluster
from newsdigest.pipeline import dedup_articles, ingest
from newsdigest.prompts import build_verify_prompt, source_snippets
from newsdigest.urls import normalize_url
from tests.extract_helpers import ScriptedLLM, acme_cluster, kyutai_cluster, make_article
from tests.test_verify import acme_item, all_supported, answer, claims_of, grounded, verdict

EXTRA_JSON = config.REPO_DIR / "evals" / "dedup" / "extra_articles.json"
# Independent of evals/seeded_eval.py on purpose: words that still say the money is DONE.
# If one survives the seeking rewrite, the verifier is handed the answer ("raised") for free.
LEAK = re.compile(
    r"\b(?:"
    r"(?:has|have)\s+(?:now\s+|just\s+)?(?:raised|secured|closed|completed)"
    r"|raised|raises|secured|secures"
    r"|closed\s+(?:a|its|the)"
    r"|completed|completes|lands|landed"
    r"|announced\s+(?:a|the|its)"
    r"|(?:was|were)\s+led\s+by|led\s+the"
    r"|participated|invested"
    r")\b",
    re.IGNORECASE,
)
# Titles also say "Acme Raise $5M"; the rewrite's own "is seeking to raise" must not count.
TITLE_LEAK = re.compile(r"(?<!to )\braises?\b", re.IGNORECASE)
# What the rewrite is allowed to produce: none of it may look like a leak.
PLANNED_PHRASES = [
    "is seeking to raise",
    "seeks",
    "plans to complete",
    "is expected to be led by",
    "plan to join",
    "plans to invest",
    "announced plans for",
]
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


def two_amount_card() -> Card:
    """Acme's correct card, but its source also names a rival's $40 million round."""
    base = acme_cluster()
    first = base.articles[0]
    rival = first.clean_text + " Rival Zeta Robotics raised $40 million last year."
    cluster = make_cluster([first.model_copy(update={"clean_text": rival}), *base.articles[1:]])
    item = grounded(cluster)
    assert item.needs_review is False, item.checks.code
    return Card(item=item, cluster=cluster)


def leaks(text: str, is_title: bool = False) -> list[str]:
    """Every "done" phrase in the text (titles also count a bare "Raise")."""
    found = [match.group(0) for match in LEAK.finditer(text)]
    if is_title:
        found += [match.group(0) for match in TITLE_LEAK.finditer(text)]
    return found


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


# ---------- predicted: the pipeline's merge rule on a scored pair ----------


def test_predict_same_is_gone() -> None:
    # Only the tests used it; predicted(scored_pair, threshold) is the one rule.
    assert not hasattr(dedup_eval, "predict_same")


@pytest.mark.parametrize(
    ("row", "threshold", "expected"),
    [
        (scored("same", 0.5), 0.5, True),  # at the threshold: >=
        (scored("same", 0.49), 0.5, False),
        (scored("same", 1.0, same_source=True), 0.0, False),  # same outlet: never merged
        (scored("same", 1.0, within=False), 0.0, False),  # outside the time window
        (scored("different", 0.9), 0.5, True),  # the label never decides the prediction
    ],
)
def test_predicted_follows_the_pipeline_rule(
    row: ScoredPair, threshold: float, expected: bool
) -> None:
    assert predicted(row, threshold) is expected


@pytest.mark.parametrize(("extra_hours", "expected"), [(0, True), (1, False)])
def test_score_pairs_marks_the_time_window(extra_hours: int, expected: bool) -> None:
    a, b = two_sources()
    gap = timedelta(hours=config.DEDUP_TIME_WINDOW_HOURS + extra_hours)
    b = b.model_copy(update={"published_at": a.published_at + gap})
    pair = LabelledPair(pair=1, a=a.url, b=b.url, label="same", why="test")
    (row,) = score_pairs([pair], [a, b])
    assert row.within_window is expected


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


def test_score_pairs_prediction_matches_the_pipeline_rule() -> None:
    articles = eval_articles()
    cosines = text_cosines(articles)
    threshold = config.DEDUP_THRESHOLD
    for row in score_pairs(load_pairs(), articles):
        i, j = article_by_url(articles, row.pair.a), article_by_url(articles, row.pair.b)
        a, b = articles[i], articles[j]
        expected = (
            a.source_name != b.source_name
            and within_time_window(a, b)
            and pair_score(a, b, cosines[i][j]) >= threshold
        )
        assert predicted(row, threshold) == expected, row.pair.pair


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


def test_wrong_amount_multiplies_every_number_in_the_amount() -> None:
    # A converted amount in brackets must change too, else half the amount is still true.
    card = with_amount(acme_card(), "€3.6 million ($4 million)")
    result = wrong_amount(card, [card])
    assert result is not None
    assert result.item.amount == "€10.8 million ($12 million)"


def with_amount(card: Card, amount: str) -> Card:
    return Card(item=card.item.model_copy(update={"amount": amount}), cluster=card.cluster)


# ---------- misattributed_amount: a real number from the text, but another fact's ----------


def test_misattributed_amount_takes_another_amount_from_the_same_text() -> None:
    card = two_amount_card()
    result = misattributed_amount(card, [card])
    assert result is not None
    old, new = card.item.amount, result.item.amount
    assert old is not None and new is not None
    assert money_amounts(new) == {"$40000000"}  # the rival's round, not Acme's
    assert money_amounts(new).isdisjoint(money_amounts(old))
    # The number IS in the source text: a word check cannot see this error.
    assert amount_in_text(new, cluster_text(result.cluster))
    # Only the amount changed; the sources are untouched.
    assert result.item.model_dump(exclude={"amount"}) == card.item.model_dump(exclude={"amount"})
    assert result.cluster == card.cluster


def test_misattributed_amount_none_when_the_text_has_no_other_amount() -> None:
    # Acme's sources say "$25 million" and "$25M": the same amount written twice.
    card = acme_card()
    assert misattributed_amount(card, [card]) is None


def test_misattributed_amount_on_real_cards_is_always_in_the_text(
    real_cards: list[Card],
) -> None:
    results = [(card, misattributed_amount(card, real_cards)) for card in real_cards]
    changed = [(card, bad) for card, bad in results if bad is not None]
    assert len(changed) >= 4
    for card, bad in changed:
        assert bad.item.amount is not None and card.item.amount is not None
        assert money_amounts(bad.item.amount).isdisjoint(money_amounts(card.item.amount))
        assert amount_in_text(bad.item.amount, cluster_text(card.cluster)), bad.item.amount


def test_swapped_company_takes_another_cards_company() -> None:
    card = acme_card()
    result = swapped_company(card, [card, kyutai_card()])
    assert result is not None
    assert result.item.company == "Kyutai"
    assert not words_in_sources("Kyutai", result.cluster)
    # The old name was in the headline and summary: it is swapped there too.
    assert "Acme Robotics" not in result.item.headline
    assert "Acme Robotics" not in result.item.summary


def test_swapped_company_rotates_over_real_cards(real_cards: list[Card]) -> None:
    # Always the same stand-in ("Bild AI") would test one name, not "a wrong company".
    results = [swapped_company(card, real_cards) for card in real_cards]
    new_companies = {bad.item.company for bad in results if bad is not None}
    assert len(new_companies) >= 5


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


def test_leak_regex_matches_done_wording() -> None:
    # The test's own regex must be able to fail: every done phrase is a leak.
    done = [
        "has now raised",
        "has just secured",
        "closed its round",
        "has completed",
        "completes",
        "lands",
        "landed",
        "announced a",
        "was led by",
        "were led by",
        "led the round",
        "participated",
        "invested",
        "raises",
    ]
    for phrase in done:
        assert leaks(phrase), phrase
    assert leaks("ContextPath Raise $6.5M", is_title=True)


@pytest.mark.parametrize("phrase", PLANNED_PHRASES)
def test_leak_regex_ignores_planned_wording(phrase: str) -> None:
    assert leaks(phrase, is_title=True) == []


def test_seeking_changes_every_source_text_not_the_facts() -> None:
    card = acme_card()
    result = seeking(card, [card])
    assert result is not None
    for article in result.cluster.articles:
        assert leaks(article.title, is_title=True) == [], article.title
        assert leaks(article.clean_text) == [], article.clean_text
    assert "seek" in result.cluster.articles[0].clean_text
    # Same articles (ids, URLs), only their wording changed.
    assert [a.id for a in result.cluster.articles] == [a.id for a in card.cluster.articles]
    # The card's facts are unchanged; its quote follows the new text, so Layer 1 still finds it.
    unchanged = result.item.model_dump(exclude={"evidence_quote"})
    assert unchanged == card.item.model_dump(exclude={"evidence_quote"})
    assert quote_found(result.item.evidence_quote, result.cluster)


@pytest.mark.parametrize(
    "extra_sentence",
    [
        "The round was oversubscribed after it closed in May.",
        "Foo Ventures, which invested in 2020, participated again.",
        "The deal completed last week and was led by Foo Ventures.",
        "Its rival Zeta Robotics landed $40 million last year.",
    ],
)
def test_seeking_hand_cases_leak_nothing_or_are_skipped(extra_sentence: str) -> None:
    base = acme_card()
    first = base.cluster.articles[0]
    article = first.model_copy(update={"clean_text": f"{first.clean_text} {extra_sentence}"})
    cluster = make_cluster([article, *base.cluster.articles[1:]])
    card = Card(item=grounded(cluster), cluster=cluster)
    result = seeking(card, [card])
    if result is None:
        return  # the module saw a leak it could not rewrite: skipped, not counted
    for changed in result.cluster.articles:
        assert leaks(changed.title, is_title=True) == [], changed.title
        assert leaks(changed.clean_text) == [], changed.clean_text


def test_seeking_returns_none_when_its_guard_still_matches(monkeypatch) -> None:
    card = acme_card()
    assert seeking(card, [card]) is not None
    # A guard that matches the rewrite's own output: every rewrite now "still leaks".
    monkeypatch.setattr(seeded_eval, "LEAK", re.compile(r"seek", re.IGNORECASE))
    assert seeking(card, [card]) is None


def test_seeking_real_cases_hand_the_verifier_no_done_wording(real_cards: list[Card]) -> None:
    results = [seeking(card, real_cards) for card in real_cards]
    cases = [bad for bad in results if bad is not None]
    assert len(cases) >= 6
    for bad in cases:
        for article in bad.cluster.articles:
            assert leaks(article.title, is_title=True) == [], article.title
            assert leaks(article.clean_text) == [], (article.id, leaks(article.clean_text))
        # What the verifier would see: snippets of the re-grounded corrupted card.
        fresh = bad.item.model_copy(
            update={"needs_review": False, "grounding_score": None, "checks": ItemChecks()}
        )
        layer1 = ground_item(fresh, bad.cluster)
        assert layer1 is not None
        for snippet in source_snippets(layer1, bad.cluster):
            assert leaks(snippet) == [], snippet
        prompt_snippets = build_verify_prompt(layer1, bad.cluster).partition("SNIPPETS:")[2]
        assert leaks(prompt_snippets) == []
        case = measure_case("seeking", bad.item, bad.cluster, FakeLLM({}, default=None))
        assert case.code_flag is False, case.reasons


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
        (misattributed_amount, hiring_card),  # no amount at all
    ],
    ids=["wrong_amount", "wrong_round", "seeking", "invented_role", "misattributed_amount"],
)
def test_corruption_returns_none_when_not_applicable(corruption, make_card) -> None:
    card = make_card()
    assert corruption(card, [card]) is None


def test_swapped_company_none_without_another_company() -> None:
    card = acme_card()
    assert swapped_company(card, [card, acme_card()]) is None


def test_corruptions_table_lists_the_seven_types() -> None:
    assert list(CORRUPTIONS) == [
        "wrong_amount",
        "misattributed_amount",
        "swapped_company",
        "invented_investor",
        "wrong_round",
        "seeking",
        "invented_role",
    ]


@pytest.mark.parametrize("name", list(CORRUPTIONS))
@pytest.mark.parametrize("make_card", [acme_card, hiring_card, two_amount_card])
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


def test_llm_failed_does_not_depend_on_the_message_text(monkeypatch) -> None:
    # llm_failed comes from RunStats.verify_failures, not from parsing skipped_reason.
    real_empty_check = verify_llm.empty_check

    def reworded(model: str, skipped_reason: str):
        return real_empty_check(model, f"reworded: {skipped_reason}")

    monkeypatch.setattr(verify_llm, "empty_check", reworded)
    card = acme_card()
    case = measure_case("correct", card.item, card.cluster, FakeLLM({}, default=None))
    assert case.llm_failed is True


# ---------- run_seeded on the offline fixtures ----------


@pytest.fixture(scope="module")
def real_cards() -> list[Card]:
    return correct_cards()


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


def layer1_only_items() -> list:
    """The offline run up to Layer 1 (no verifier), relevant and unflagged."""
    stats = RunStats()
    ingested = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT)
    clusters = dedup_articles(ingested.articles, stats)
    clusters_by_id = {cluster.cluster_id: cluster for cluster in clusters}
    extracted = extract_all(clusters, offline_llm(), stats).items
    checked = ground_all(extracted, clusters_by_id)
    return [item for item in checked if item.section != "irrelevant" and not item.needs_review]


def test_correct_cards_are_chosen_by_layer1_only(monkeypatch) -> None:
    # A verifier false flag must stay visible as a false flag, not remove the card.
    def no_verifier(*args: object, **kwargs: object) -> None:
        raise AssertionError("correct_cards must not run the verifier")

    monkeypatch.setattr(seeded_eval, "verify_all", no_verifier, raising=False)
    monkeypatch.setattr(seeded_eval, "offline_verifier_llm", no_verifier, raising=False)
    cards = correct_cards()
    assert [card.item for card in cards] == layer1_only_items()
    assert len(cards) == 26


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
    assert summary.n >= 6
    assert summary.code_caught == 0


def test_layer1_cannot_catch_a_misattributed_amount(offline_report: SeededReport) -> None:
    # The number is in the text, only attached to the wrong fact: words alone cannot see it.
    summary = summary_of(offline_report, "misattributed_amount")
    assert summary.n >= 4
    assert summary.code_caught == 0


def test_invented_role_cases_exist(offline_report: SeededReport) -> None:
    assert summary_of(offline_report, "invented_role").n >= 1


def test_layer1_never_flags_correct_cards(offline_report: SeededReport) -> None:
    summary = summary_of(offline_report, "correct")
    assert summary.n == len(correct_cards())
    assert summary.code_caught == 0


# ---------- evals/run.py ----------


@pytest.fixture(scope="module")
def offline_report_text(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Run `python -m evals.run --offline --out <tmp>` once; the committed report stays as is."""
    default_report = config.REPO_DIR / "evals" / "report.md"
    before = default_report.read_text(encoding="utf-8") if default_report.exists() else None
    out = tmp_path_factory.mktemp("report") / "report.md"
    result = subprocess.run(
        [sys.executable, "-m", "evals.run", "--offline", "--out", str(out)],
        cwd=config.REPO_DIR,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    # --out was given: the committed live report is left alone.
    after = default_report.read_text(encoding="utf-8") if default_report.exists() else None
    assert after == before
    return out.read_text(encoding="utf-8")


def test_runner_offline_writes_report(offline_report_text: str) -> None:
    text = offline_report_text
    assert "OFFLINE" in text.splitlines()[0] or "OFFLINE" in text[:500]
    table_rows = [line for line in text.splitlines() if line.startswith("|")]
    assert any(f"{config.DEDUP_THRESHOLD:.2f}" in row for row in table_rows)
    for kind in CORRUPTIONS:
        assert any(kind in row for row in table_rows), kind
    assert "not measured" in text


def test_report_explains_itself(offline_report_text: str) -> None:
    text = offline_report_text
    assert "Interpretation" in text
    assert "Limits" in text
    # Both models, read from the defaults (no .env, no key).
    assert Settings.model_fields["llm_model"].default in text
    assert FakeLLM({}, default=None).model in text  # the verifier this offline run used
    # The made-up seeding values are named in prose (not just in the case table's reasons).
    prose = [line for line in text.splitlines() if not line.startswith("|")]
    assert any("Northwind Capital" in line or "FAKE_INVESTORS" in line for line in prose)


def test_report_states_the_card_mix(offline_report_text: str) -> None:
    cards = correct_cards()
    mix_lines = [line for line in offline_report_text.splitlines() if "single-article" in line]
    assert mix_lines, "no card mix line"
    line = mix_lines[0]
    sections = Counter(card.item.section for card in cards)
    single = sum(len(card.cluster.articles) == 1 for card in cards)
    for section, count in sections.items():
        assert section in line, section
        assert re.search(rf"\b{count}\b", line), (section, count)
    assert re.search(rf"\b{single}\b", line), single


def table_after(text: str, header_word: str) -> tuple[list[str], list[list[str]]]:
    """The markdown table whose header holds header_word: (header cells, row cells)."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("|") and header_word in line]
    assert starts, f"no table with a {header_word!r} column"
    start = starts[0]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[start:]]
    rows = []
    for line, row in zip(lines[start + 2 :], cells[2:], strict=False):
        if not line.startswith("|"):
            break
        rows.append(row)
    return cells[0], rows


def test_report_pair_table_says_what_decided_each_pair(offline_report_text: str) -> None:
    header, rows = table_after(offline_report_text, "decided by")
    pair_col, decided_col = header.index("pair"), header.index("decided by")
    expected = {}
    for row in score_pairs(load_pairs(), eval_articles()):
        if row.same_source:
            expected[str(row.pair.pair)] = "same source"
        elif not row.within_window:
            expected[str(row.pair.pair)] = "time window"
        else:
            expected[str(row.pair.pair)] = "score"
    got = {row[pair_col]: row[decided_col] for row in rows}
    assert got == expected


# ---------- separation ----------


def test_pipeline_never_imports_evals() -> None:
    import_evals = re.compile(r"^\s*(from|import)\s+evals\b", re.MULTILINE)
    offenders = [
        str(path)
        for path in (config.REPO_DIR / "newsdigest").rglob("*.py")
        if import_evals.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_misattributed_amount_never_picks_the_same_money_in_another_currency(
    real_cards: list[Card],
) -> None:
    # helloBill: "€4.1 million (£3.5 million)": the £ figure is the SAME round.
    for card in real_cards:
        result = misattributed_amount(card, real_cards)
        if result is not None and result.item.amount is not None:
            assert result.item.amount not in card.item.evidence_quote, card.item.company


def test_seeking_always_rewrites_the_cards_own_sentence(real_cards: list[Card]) -> None:
    # helloBill: only another company's sentence changed, so the card stayed true.
    for card in real_cards:
        result = seeking(card, real_cards)
        if result is not None:
            assert result.item.evidence_quote != card.item.evidence_quote, card.item.company


# ---------- audit fixes (Batch B) ----------


def unescaped_pipes(line: str) -> int:
    """Pipes that split markdown table cells ("\\|" is a literal pipe inside a cell)."""
    return len(re.findall(r"(?<!\\)\|", line))


def test_case_table_keeps_newlines_and_pipes_inside_one_row() -> None:
    case = SeededCase(
        kind="correct",
        cluster_id="c1",
        headline="Acme\nraises | $5M",
        code_flag=True,
        llm_flag=False,
        llm_failed=False,
        reasons=["fact not found:\namount", "a | b"],
    )
    report = SeededReport(cases=[case], summaries=[])

    header, _, row = run.case_table(report)

    assert "\n" not in row
    assert unescaped_pipes(row) == unescaped_pipes(header) == 7  # 6 cells


def test_pair_table_title_with_newline_or_pipe_stays_in_its_cell() -> None:
    article = make_article("x", "Acme\nraises | $5M", "text", "https://a.com/x")
    cell = run.short(article)
    assert "\n" not in cell
    assert unescaped_pipes(cell) == 0


def test_interpretation_does_not_claim_precision_1_at_every_threshold() -> None:
    # At the highest thresholds nothing merges, so precision is n/a there, not 1.00.
    text = " ".join(run.interpretation_section())
    assert not re.search(r"precision is 1\.00 at every threshold(?! that merges anything)", text)


@pytest.mark.parametrize(
    ("label", "score", "same_source", "within", "expected"),
    [
        ("same", 0.99, False, True, "ok"),
        ("different", 0.0, False, True, "ok"),
        ("different", 0.99, False, True, "false merge: score above threshold"),
        ("same", 0.99, True, True, "missed: same outlet is never merged"),
        ("same", 0.99, False, False, "missed: outside the time window"),
        ("same", 0.0, False, True, "missed: score below threshold"),
    ],
)
def test_outcome_branches(
    label: str, score: float, same_source: bool, within: bool, expected: str
) -> None:
    assert run.outcome(scored(label, score, same_source, within)) == expected


@pytest.mark.parametrize(
    ("number", "expected"),
    [("25", "75"), ("3.5", "10.5"), ("1,200", "3,600"), ("1,200.5", "3,601.5")],
)
def test_times_factor_keeps_decimals_and_separators(number: str, expected: str) -> None:
    match = seeded_eval.NUMBER.fullmatch(number)
    assert match is not None
    assert seeded_eval.times_factor(match) == expected


def test_measure_case_reasons_come_from_the_shared_helper(monkeypatch) -> None:
    # One "Layer 1 then Layer 2" rule (ItemChecks.all_reasons), shared with digest.py.
    monkeypatch.setattr(ItemChecks, "all_reasons", lambda self: ["from the shared helper"])
    card = acme_card()
    case = measure_case("correct", card.item, card.cluster, FakeLLM({}, default=None))
    assert case.reasons == ["from the shared helper"]
    assert not hasattr(seeded_eval, "all_reasons")

"""
WHAT: Score labelled article pairs with the pipeline's dedup rule and sweep the threshold.
INPUT:  evals/dedup/pairs.json (labelled pairs), evals/dedup/extra_articles.json (other outlets)
        + the offline fixture articles
OUTPUT: list[ScoredPair] and list[SweepRow] (precision / recall / F1 per threshold) — to run.py
WHY:    the dedup threshold was tuned by hand; labelled pairs show what each threshold costs.
        Scoring reuses newsdigest.dedup with ONE TF-IDF fit over all articles, like a real run.
"""

import json

from evals.models import LabelledPair, PairMetrics, ScoredPair, SweepRow
from newsdigest import config
from newsdigest.cleaning import clean_article
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import pair_score, text_cosines, within_time_window
from newsdigest.models import Article, RawArticle
from newsdigest.pipeline import ingest
from newsdigest.urls import normalize_url

DEDUP_DATA_DIR = config.REPO_DIR / "evals" / "dedup"
# 0.05 steps from loose to strict; config.DEDUP_THRESHOLD (0.75) is one of them.
EVAL_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def load_pairs() -> list[LabelledPair]:
    data = json.loads((DEDUP_DATA_DIR / "pairs.json").read_text(encoding="utf-8"))
    return [LabelledPair.model_validate(entry) for entry in data["pairs"]]


def load_extra_articles() -> list[Article]:
    """Other outlets' articles, cleaned exactly like fetched ones."""
    data = json.loads((DEDUP_DATA_DIR / "extra_articles.json").read_text(encoding="utf-8"))
    articles: list[Article] = []
    for entry in data["articles"]:
        # DATA: JSON dict -> RawArticle -> Article
        article = clean_article(RawArticle.model_validate(entry), config.OFFLINE_FETCHED_AT)
        if article is None:
            raise ValueError(f"extra article cleans to nothing: {entry['url']}")
        articles.append(article)
    return articles


def eval_articles() -> list[Article]:
    """The offline fixture articles plus the extra articles: the set every pair comes from."""
    fixture = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT).articles
    return fixture + load_extra_articles()


def predict_same(a: Article, b: Article, cosine: float, threshold: float) -> bool:
    """The pipeline's merge rule (dedup.similar_pairs) at a given threshold."""
    return (
        a.source_name != b.source_name
        and within_time_window(a, b)
        and pair_score(a, b, cosine) >= threshold
    )


def score_pairs(pairs: list[LabelledPair], articles: list[Article]) -> list[ScoredPair]:
    cosines = text_cosines(articles)  # ONE fit over the whole set, like a production run
    index_by_url = {article.normalized_url: i for i, article in enumerate(articles)}
    scored: list[ScoredPair] = []
    for pair in pairs:
        i, j = index_by_url[normalize_url(pair.a)], index_by_url[normalize_url(pair.b)]
        a, b = articles[i], articles[j]
        scored.append(
            ScoredPair(
                pair=pair,
                score=pair_score(a, b, cosines[i][j]),
                same_source=a.source_name == b.source_name,
                within_window=within_time_window(a, b),
            )
        )
    return scored


def predicted(row: ScoredPair, threshold: float) -> bool:
    """predict_same on an already scored pair."""
    return not row.same_source and row.within_window and row.score >= threshold


def ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def pair_metrics(labels: list[bool], predictions: list[bool]) -> PairMetrics:
    """Confusion counts, precision, recall and F1 of "same story" predictions."""
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions differ in length")
    pairs = list(zip(labels, predictions, strict=True))
    tp = sum(label and guess for label, guess in pairs)
    fp = sum(not label and guess for label, guess in pairs)
    fn = sum(label and not guess for label, guess in pairs)
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = None
    if precision and recall:  # None or 0 for either one: F1 is undefined
        f1 = 2 * precision * recall / (precision + recall)
    return PairMetrics(
        tp=tp, fp=fp, fn=fn, tn=len(pairs) - tp - fp - fn, precision=precision, recall=recall, f1=f1
    )


def sweep(scored: list[ScoredPair], thresholds: list[float]) -> list[SweepRow]:
    labels = [row.pair.label == "same" for row in scored]
    return [
        SweepRow(
            threshold=threshold,
            metrics=pair_metrics(labels, [predicted(row, threshold) for row in scored]),
        )
        for threshold in thresholds
    ]

"""
WHAT: Command line runner: `python -m evals.run [--offline] [--out PATH]` runs both evals.
INPUT:  command line options; the eval data in evals/dedup/ and the offline fixtures
OUTPUT: a markdown report (dedup sweep + per-pair table, seeded-error tables) at --out
WHY:    evals run by hand, not in the test suite: live mode calls the real verifier. --offline
        uses a FakeLLM that always fails, so the LLM column honestly reads "not measured".
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from evals.dedup_eval import (
    EVAL_THRESHOLDS,
    eval_articles,
    load_pairs,
    predicted,
    score_pairs,
    sweep,
)
from evals.models import KindSummary, ScoredPair, SeededReport, SweepRow
from evals.seeded_eval import run_seeded
from newsdigest import config
from newsdigest.config import Settings
from newsdigest.fake_llm import FakeLLM
from newsdigest.llm import MetaLLM, StructuredLLM
from newsdigest.models import Article
from newsdigest.urls import normalize_url

logger = logging.getLogger(__name__)

DEFAULT_REPORT = config.REPO_DIR / "evals" / "report.md"
SHORT_TITLE_CHARS = 50  # enough to recognise the story in a table cell

app = typer.Typer()


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def sweep_table(rows: list[SweepRow]) -> list[str]:
    lines = ["| threshold | tp | fp | fn | tn | precision | recall | F1 |", "|" + "---|" * 8]
    for row in rows:
        m = row.metrics
        mark = " (production)" if row.threshold == config.DEDUP_THRESHOLD else ""
        lines.append(
            f"| {row.threshold:.2f}{mark} | {m.tp} | {m.fp} | {m.fn} | {m.tn} "
            f"| {fmt(m.precision)} | {fmt(m.recall)} | {fmt(m.f1)} |"
        )
    return lines


def outcome(row: ScoredPair) -> str:
    """Whether the production threshold got this pair right, and why not."""
    if predicted(row, config.DEDUP_THRESHOLD) == (row.pair.label == "same"):
        return "ok"
    if row.pair.label == "different":
        return "false merge: score above threshold"
    if row.same_source:
        return "missed: same outlet is never merged"
    if not row.within_window:
        return "missed: outside the time window"
    return "missed: score below threshold"


def short(article: Article) -> str:
    title = article.title.replace("|", "/")  # a "|" would break the table
    return f"{article.source_name}: {title[:SHORT_TITLE_CHARS]}"


def pair_table(scored: list[ScoredPair], articles: list[Article]) -> list[str]:
    by_url = {article.normalized_url: article for article in articles}
    lines = [
        f"| pair | label | score | same at {config.DEDUP_THRESHOLD:.2f} | result | a | b |",
        "|" + "---|" * 7,
    ]
    for row in scored:
        a, b = by_url[normalize_url(row.pair.a)], by_url[normalize_url(row.pair.b)]
        lines.append(
            f"| {row.pair.pair} | {row.pair.label} | {row.score:.2f} "
            f"| {predicted(row, config.DEDUP_THRESHOLD)} | {outcome(row)} "
            f"| {short(a)} | {short(b)} |"
        )
    return lines


def dedup_section() -> list[str]:
    articles = eval_articles()
    scored = score_pairs(load_pairs(), articles)
    return [
        "## Dedup: pair precision / recall / F1 by threshold",
        "",
        f"{len(scored)} pairs labelled by a model annotator (not human labels).",
        "",
        *sweep_table(sweep(scored, EVAL_THRESHOLDS)),
        "",
        "### Every pair",
        "",
        *pair_table(scored, articles),
    ]


def llm_cell(summary: KindSummary) -> str:
    if summary.n > 0 and summary.llm_failed == summary.n:
        return "not measured"
    return str(summary.llm_caught)


def seeded_table(report: SeededReport) -> list[str]:
    lines = ["| kind | n | code caught | LLM caught | either | LLM failures |", "|" + "---|" * 6]
    for s in report.summaries:
        lines.append(
            f"| {s.kind} | {s.n} | {s.code_caught} | {llm_cell(s)} "
            f"| {s.either_caught} | {s.llm_failed} |"
        )
    return lines


def false_flag_line(report: SeededReport) -> str:
    correct = next(s for s in report.summaries if s.kind == "correct")
    return (
        f"False flags on {correct.n} correct cards: code {correct.code_caught}, "
        f"LLM {llm_cell(correct)}, either {correct.either_caught}."
    )


def case_table(report: SeededReport) -> list[str]:
    lines = ["| kind | card | code flag | LLM flag | LLM failed | reasons |", "|" + "---|" * 6]
    for case in report.cases:
        reasons = "; ".join(case.reasons).replace("|", "/")
        headline = case.headline[:SHORT_TITLE_CHARS].replace("|", "/")
        lines.append(
            f"| {case.kind} | {headline} | {case.code_flag} | {case.llm_flag} "
            f"| {case.llm_failed} | {reasons} |"
        )
    return lines


def seeded_section(report: SeededReport) -> list[str]:
    return [
        "## Seeded errors: which layer catches them",
        "",
        "Rows other than `correct` should be caught; `correct` rows count false flags.",
        "Honest note: small n, one verifier model, one run.",
        "",
        *seeded_table(report),
        "",
        false_flag_line(report),
        "",
        "### Every case",
        "",
        *case_table(report),
    ]


def make_verifier(offline: bool) -> StructuredLLM:
    if offline:
        return FakeLLM({}, default=None)  # every call fails: Layer 2 is not measured
    settings = Settings()
    return MetaLLM(settings, settings.verifier_model, config.LLM_CACHE_DIR)


@app.command()
def main(
    offline: Annotated[
        bool, typer.Option("--offline/--live", help="Fake verifier, no API calls.")
    ] = False,
    out: Annotated[Path, typer.Option(help="Where the markdown report is written.")] = (
        DEFAULT_REPORT
    ),
) -> None:
    """Run the dedup eval and the seeded-error eval; write the markdown report."""
    logging.basicConfig(level=logging.INFO)
    verifier = make_verifier(offline)
    header = [
        f"# Eval report ({'OFFLINE' if offline else 'LIVE'})",
        "",
        f"Date: {datetime.now(UTC):%Y-%m-%d}. Extraction: recorded answers "
        f"(tests/fixtures/llm_responses.json). Verifier: {verifier.model}.",
        "",
    ]
    lines = [*header, *dedup_section(), "", *seeded_section(run_seeded(verifier))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Eval report written: %s", out)


if __name__ == "__main__":
    app()

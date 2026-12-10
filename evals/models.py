"""
WHAT: Pydantic models for the eval data and results (dedup pairs, seeded-error cases, reports).
INPUT:  JSON from evals/dedup/*.json; values computed by dedup_eval.py and seeded_eval.py
OUTPUT: validated objects — rendered into the markdown report by run.py
WHY:    eval-only shapes stay out of newsdigest/models.py, so the pipeline never depends on evals.
"""

from typing import Literal

from pydantic import BaseModel

from newsdigest.models import ExtractedItem, StoryCluster


class LabelledPair(BaseModel):
    """Two article URLs and whether an independent annotator says they report the same story."""

    pair: int
    a: str
    b: str
    label: Literal["same", "different"]
    why: str


class ScoredPair(BaseModel):
    """A labelled pair with what the dedup rule sees: its score and the two hard gates."""

    pair: LabelledPair
    score: float
    same_source: bool
    within_window: bool


class PairMetrics(BaseModel):
    """Confusion counts and scores; None where the metric is undefined (division by zero)."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    f1: float | None


class SweepRow(BaseModel):
    """Pair metrics at one dedup threshold."""

    threshold: float
    metrics: PairMetrics


class Card(BaseModel):
    """A published-style item together with the cluster its facts must come from."""

    item: ExtractedItem
    cluster: StoryCluster


class SeededCase(BaseModel):
    """One card (correct or corrupted) and which grounding layer flagged it."""

    kind: str  # "correct" or a corruption name
    cluster_id: str
    headline: str
    code_flag: bool  # Layer 1 (code) flagged it
    llm_flag: bool  # Layer 2 (verifier) flagged it
    llm_failed: bool  # the verifier call failed, so Layer 2 measured nothing
    reasons: list[str]


class KindSummary(BaseModel):
    """Catch counts for one kind of case."""

    kind: str
    n: int
    code_caught: int
    llm_caught: int
    either_caught: int
    llm_failed: int


class SeededReport(BaseModel):
    """Every seeded case and one summary per kind."""

    cases: list[SeededCase]
    summaries: list[KindSummary]

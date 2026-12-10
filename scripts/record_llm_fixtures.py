"""
WHAT: Record REAL extraction and verifier answers for the offline fixture clusters (manual run).
INPUT:  tests/fixtures/{crunchbase.xml, eu_startups.xml, hn_jobs.html} + MODEL_API_KEY from .env
OUTPUT: tests/fixtures/llm_responses.json — {primary article normalized URL: LLMExtraction JSON};
        tests/fixtures/verifier_responses.json — {same key: VerifierAnswer JSON}
WHY:    `--offline` replays these through FakeLLM, so the offline demo shows real model output
        without network or key. Re-run after changing a prompt. `--verifier-only` keeps
        llm_responses.json (and its hand-seeded error) and records only the verifier answers.
"""

import json
import logging
from pathlib import Path

import typer

from newsdigest import config
from newsdigest.config import Settings
from newsdigest.connectors.base import fixture_get_text
from newsdigest.dedup import cluster_articles
from newsdigest.extract import extract_cluster
from newsdigest.fake_llm import offline_llm
from newsdigest.grounding import ground_item
from newsdigest.llm import MetaLLM
from newsdigest.models import LLMExtraction, RunStats, StoryCluster, VerifierAnswer
from newsdigest.pipeline import ingest
from newsdigest.verify_llm import verify_item

log = logging.getLogger("record")


def fixture_clusters() -> list[StoryCluster]:
    articles = ingest(config.SOURCES, fixture_get_text, config.OFFLINE_FETCHED_AT).articles
    return cluster_articles(articles).clusters


def write_answers(path: Path, answers: dict[str, str], stats: RunStats) -> None:
    path.write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(
        "recorded %d answers -> %s | calls %s usage %s",
        len(answers),
        path,
        stats.llm_calls,
        stats.llm_usage,
    )


def refuse_partial(failures: int, path: Path) -> None:
    """Stop before writing: a partial answer set would silently drop stories from --offline."""
    if failures > 0:
        raise SystemExit(f"{failures} LLM call(s) failed; {path} left unchanged. Re-run.")


def record_extraction(settings: Settings, clusters: list[StoryCluster]) -> None:
    llm = MetaLLM(settings, settings.llm_model, config.LLM_CACHE_DIR)
    stats = RunStats()
    answers: dict[str, str] = {}
    failures = 0
    for cluster in clusters:
        item = extract_cluster(cluster, llm, stats)
        if item is None:
            failures += 1
            continue
        # Key = primary article URL: it appears in the user prompt, so FakeLLM can match it.
        key = cluster.primary_article().normalized_url
        answers[key] = item.model_dump_json(include=set(LLMExtraction.model_fields))
    refuse_partial(failures, config.OFFLINE_LLM_RESPONSES)
    write_answers(config.OFFLINE_LLM_RESPONSES, answers, stats)


def record_verifier(settings: Settings, clusters: list[StoryCluster]) -> None:
    """Verify the items replayed from llm_responses.json, exactly what `--offline` verifies."""
    replay = offline_llm()
    verifier = MetaLLM(settings, settings.verifier_model, config.LLM_CACHE_DIR)
    stats = RunStats()
    answers: dict[str, str] = {}
    for cluster in clusters:
        item = extract_cluster(cluster, replay, RunStats())  # replayed: not real calls
        grounded = ground_item(item, cluster) if item is not None else None
        if grounded is None:
            continue
        check = verify_item(grounded, cluster, verifier, stats).checks.llm
        # skipped_reason None = the verifier was called and answered (not skipped, not failed).
        if check is not None and check.skipped_reason is None:
            key = cluster.primary_article().normalized_url  # the STORY line of the prompt
            answers[key] = VerifierAnswer(verdicts=check.verdicts).model_dump_json()
    refuse_partial(stats.verify_failures, config.OFFLINE_VERIFIER_RESPONSES)
    write_answers(config.OFFLINE_VERIFIER_RESPONSES, answers, stats)


def main(verifier_only: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = Settings()
    clusters = fixture_clusters()
    if not verifier_only:
        record_extraction(settings, clusters)
    record_verifier(settings, clusters)


if __name__ == "__main__":
    typer.run(main)

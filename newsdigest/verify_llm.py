"""
WHAT: Layer 2 grounding: a second, different LLM checks what each claim MEANS in the sources.
INPUT:  grounded list[ExtractedItem] from grounding.py + their StoryClusters; a StructuredLLM
        (MetaLLM with the verifier model live, FakeLLM offline)
OUTPUT: list[ExtractedItem] copies with checks.llm and maybe needs_review=True — to rank.py;
        counters in RunStats
WHY:    Layer 1 only finds the words ("$20M" is in the text); the verifier catches "is seeking
        $20M" posing as "raised $20M". It can only ADD flags, so it never weakens Layer 1.
"""

import logging

from newsdigest.grounding import claim_in_text, normalize_for_match, quote_found
from newsdigest.llm import StructuredLLM
from newsdigest.llm_calls import ask_with_one_retry, error_summary
from newsdigest.models import (
    ClaimVerdict,
    ExtractedItem,
    LLMCheck,
    RunStats,
    StoryCluster,
    Verdict,
    VerifierAnswer,
)
from newsdigest.prompts import (
    VERIFY_PROMPT_VERSION,
    VERIFY_SYSTEM_PROMPT,
    build_verify_prompt,
    verify_claims,
)

logger = logging.getLogger(__name__)

VERIFY_ROLE = "verify"  # key in RunStats.llm_calls / llm_usage
# When the answer holds several verdicts for one claim, the first one found here wins.
WORST_FIRST: tuple[Verdict, ...] = ("unsupported", "unclear", "supported")


def verify_all(
    items: list[ExtractedItem],
    clusters_by_id: dict[str, StoryCluster],
    llm: StructuredLLM,
    stats: RunStats,
) -> list[ExtractedItem]:
    """Verify every item, keeping order and length (skipped and failed items pass through)."""
    stats.verifier_model = llm.model
    stats.verify_prompt_version = VERIFY_PROMPT_VERSION
    return [verify_item(item, clusters_by_id[item.cluster_id], llm, stats) for item in items]


def verify_item(
    item: ExtractedItem, cluster: StoryCluster, llm: StructuredLLM, stats: RunStats
) -> ExtractedItem:
    """A copy of the item with checks.llm; needs_review can only go from False to True."""
    reason = skip_reason(item)
    if reason is not None:
        return with_llm_check(item, empty_check(llm.model, reason), item.needs_review)
    user = build_verify_prompt(item, cluster)
    # One per item, not per call: the CLI compares it with verify_failures to spot an outage.
    stats.verify_attempted += 1
    try:
        response = ask_with_one_retry(
            llm, VERIFY_SYSTEM_PROMPT, user, VerifierAnswer, VERIFY_ROLE, stats
        )
    except Exception as error:
        # Deliberately broad, like extraction: one failed check never crashes the run, and the
        # item keeps its Layer 1 status (Layer 1 is the gate).
        logger.warning("verify %s failed: %s", item.cluster_id, error_summary(error))
        stats.verify_failures += 1
        failed = empty_check(llm.model, f"verifier failed: {type(error).__name__}")
        return with_llm_check(item, failed, item.needs_review)
    check = judge_claims(verify_claims(item), response.parsed.verdicts, cluster, llm.model)
    if check.flagged_claims:
        stats.verify_flags_added += 1  # every checked item passed Layer 1, so the flag is new
    return with_llm_check(item, check, item.needs_review or bool(check.flagged_claims))


def skip_reason(item: ExtractedItem) -> str | None:
    """Why calling the verifier is useless for this item; None means call it."""
    if item.section == "irrelevant":
        return "irrelevant item: not published"
    # Cannot happen after ground_item (it sets checks.code on every relevant item);
    # kept as a guard for hand-built items, e.g. in tests or a future caller.
    if item.checks.code is None:
        return "no Layer 1 check to build claims from"
    if item.needs_review:
        return "already flagged by Layer 1: the verifier cannot clear a flag"
    # Cannot happen after ground_item either (no facts -> "no key facts to check" flag above);
    # same guard for hand-built items.
    if not item.checks.code.facts_checked:
        return "no claims to check"
    return None


def empty_check(model: str, skipped_reason: str) -> LLMCheck:
    """An LLMCheck with no verdicts, for an item the verifier skipped or failed on."""
    return LLMCheck(
        model=model, verdicts=[], flagged_claims=[], reasons=[], skipped_reason=skipped_reason
    )


def checked_verdict(verdict: ClaimVerdict, claim: str, cluster: StoryCluster) -> Verdict:
    """The verifier cannot invent evidence: "supported" needs a real quote that holds the claim."""
    if verdict.verdict != "supported":
        return verdict.verdict
    quote = verdict.evidence_quote
    # A real sentence that does not state the claim value ("$25M", "Seed") proves nothing.
    if quote_found(quote, cluster) and claim_in_text(claim, quote):
        return "supported"
    return "unclear"


def final_verdicts(
    claims: list[str], verdicts: list[ClaimVerdict], cluster: StoryCluster
) -> dict[str, Verdict]:
    """One verdict per claim: the worst one given; a claim with no verdict is unclear."""
    # The model may echo a claim in another case or spacing, and two claims may differ only in
    # case ("Foo Ventures", "FOO VENTURES"): all match on the normalized form, one verdict.
    claim_by_key = {normalize_for_match(claim): claim for claim in claims}
    # DATA: list[ClaimVerdict] -> {claim key: [checked verdicts]} -> {claim: worst verdict}
    found: dict[str, list[Verdict]] = {key: [] for key in claim_by_key}
    for verdict in verdicts:
        key = normalize_for_match(verdict.claim)
        if key not in claim_by_key:
            logger.info("verifier answered an unknown claim, ignored: %r", verdict.claim)
            continue
        found[key].append(checked_verdict(verdict, claim_by_key[key], cluster))
    return {
        claim: next(
            (worst for worst in WORST_FIRST if worst in found[normalize_for_match(claim)]),
            "unclear",
        )
        for claim in claims
    }


def judge_claims(
    claims: list[str], verdicts: list[ClaimVerdict], cluster: StoryCluster, model: str
) -> LLMCheck:
    """Flag every claim that did not end supported, in claim order."""
    final = final_verdicts(claims, verdicts, cluster)
    flagged = [claim for claim in claims if final[claim] != "supported"]
    return LLMCheck(
        model=model,
        verdicts=verdicts,
        flagged_claims=flagged,
        reasons=[f"verifier: {claim} is {final[claim]}" for claim in flagged],
        skipped_reason=None,
    )


def with_llm_check(item: ExtractedItem, check: LLMCheck, needs_review: bool) -> ExtractedItem:
    """A copy of the item with checks.llm and needs_review set; the input is never changed."""
    # DATA: ExtractedItem -> ExtractedItem copy (checks.llm set; checks.code untouched)
    return item.model_copy(
        update={
            "needs_review": needs_review,
            "checks": item.checks.model_copy(update={"llm": check}),
        }
    )

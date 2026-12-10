"""Tests for the Layer 2 LLM verifier (newsdigest/verify_llm.py + prompts + models).

Contract: docs/phase2b_interfaces.md. Layer 2 checks MEANING ("is seeking $20M" is not
"raised $20M"). It can only ADD needs_review, never clear it, and never crashes the run.
Items are grounded with the real Layer 1 (ground_item) so the claims are realistic.
"""

import json
import re
from collections.abc import Callable

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from newsdigest import config, prompts
from newsdigest.dedup import make_cluster
from newsdigest.fake_llm import FakeLLM
from newsdigest.grounding import ground_item
from newsdigest.llm_calls import ask_with_one_retry
from newsdigest.models import (
    ClaimVerdict,
    ExtractedItem,
    ItemChecks,
    LLMCheck,
    LLMExtraction,
    LLMUsage,
    RunStats,
    StoryCluster,
    VerifierAnswer,
)
from newsdigest.prompts import (
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    build_verify_prompt,
    source_snippets,
)
from newsdigest.verify_llm import empty_check, verify_all, verify_item, with_llm_check
from tests.extract_helpers import (
    ACME_CB_TEXT,
    ACME_EU_TEXT,
    KYUTAI_TEXT,
    VALID_ANSWER,
    ScriptedLLM,
    acme_cluster,
    make_article,
)

# ---------- test data ----------

SEEKING_TEXT = (
    "Acme is seeking $20M from Foo Ventures to grow its team. "
    "The weather in Berlin was cold this week. "
    "Founded in 2021, Acme builds delivery drones."
)
SEEKING_QUOTE = "Acme is seeking $20M from Foo Ventures to grow its team"
UNRELATED_SENTENCE = "The weather in Berlin was cold this week."

# Real verbatim quotes from extract_helpers.ACME_CB_TEXT (each >= MIN_QUOTE_CHARS).
ACME_QUOTE = "Acme Robotics has raised $25 million in a Series A round"
ACME_INVESTOR_QUOTE = "led by Foo Ventures, with participation from Bar Capital"
# A "supported" quote must also contain the claim's value, so each claim gets its own quote.
ACME_QUOTES = {
    "company: Acme Robotics": ACME_QUOTE,
    "round: Series A": ACME_QUOTE,
    "amount: $25 million": ACME_QUOTE,
    "investor: Foo Ventures": ACME_INVESTOR_QUOTE,
    "investor: Bar Capital": ACME_INVESTOR_QUOTE,
}


def seeking_cluster() -> StoryCluster:
    return make_cluster(
        [
            make_article(
                "acme_seek",
                "Acme seeks $20M",
                SEEKING_TEXT,
                "https://news.crunchbase.com/drones/acme-seeks-20m",
            )
        ]
    )


def grounded(cluster: StoryCluster, **overrides: object) -> ExtractedItem:
    """LLM answer -> ExtractedItem -> real Layer 1 grounding (the verifier's real input)."""
    answer = {
        **VALID_ANSWER,
        "source_urls": [cluster.primary_article().normalized_url],
        **overrides,
    }
    item = ExtractedItem(
        **LLMExtraction.model_validate(answer).model_dump(),
        cluster_id=cluster.cluster_id,
        article_ids=[article.id for article in cluster.articles],
    )
    result = ground_item(item, cluster)
    assert result is not None
    return result


def acme_item() -> ExtractedItem:
    """Layer 1 passes it. Claims: company, round, amount, 2 investors."""
    item = grounded(acme_cluster())
    assert item.needs_review is False, item.checks.code
    return item


def seeking_item() -> ExtractedItem:
    """Layer 1 passes it (every word is in the text), but the money is only SOUGHT."""
    item = grounded(
        seeking_cluster(),
        headline="Acme seeks $20M",
        summary="Acme is seeking $20M from Foo Ventures.",
        company="Acme",
        round=None,
        amount="$20M",
        investors=["Foo Ventures"],
        evidence_quote=SEEKING_QUOTE,
    )
    assert item.needs_review is False, item.checks.code
    return item


def claims_of(item: ExtractedItem) -> list[str]:
    assert item.checks.code is not None
    return item.checks.code.facts_checked


def verdict(claim: str, result: str = "supported", quote: str | None = None) -> dict:
    """One verdict; by default it quotes the acme sentence that holds the claim value."""
    if quote is None:
        quote = ACME_QUOTES.get(claim, ACME_QUOTE)
    return {"claim": claim, "verdict": result, "reason": "test", "evidence_quote": quote}


def answer(*verdicts: dict) -> str:
    return json.dumps({"verdicts": list(verdicts)})


def all_supported(item: ExtractedItem) -> str:
    """Every claim supported, each with a real quote that contains the claim value."""
    return answer(*(verdict(claim) for claim in claims_of(item)))


def with_claims(item: ExtractedItem, claims: list[str]) -> ExtractedItem:
    """The item with other Layer 1 claims (facts_checked), to test snippets directly."""
    assert item.checks.code is not None
    code = item.checks.code.model_copy(update={"facts_checked": claims, "facts_missing": []})
    return item.model_copy(update={"checks": ItemChecks(code=code)})


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.meta.ai/v1/chat/completions")
    )


def length_error() -> openai.LengthFinishReasonError:
    return openai.LengthFinishReasonError(completion=ChatCompletion.model_construct(usage=None))


# ---------- models ----------


def test_claim_verdict_rejects_unknown_verdict() -> None:
    with pytest.raises(ValidationError):
        ClaimVerdict(claim="amount: $1M", verdict="maybe", reason="x", evidence_quote="x")  # type: ignore[arg-type]


def test_verifier_answer_schema_is_flat() -> None:
    # Meta rejects unions in the response schema ('oneOf' is not permitted).
    schema_text = json.dumps(VerifierAnswer.model_json_schema())
    assert "oneOf" not in schema_text
    assert "anyOf" not in schema_text


def test_item_checks_holds_llm_check_and_round_trips() -> None:
    check = LLMCheck(
        model="m",
        verdicts=[ClaimVerdict(claim="a: b", verdict="unclear", reason="r", evidence_quote="q")],
        flagged_claims=["a: b"],
        reasons=["a: b unclear"],
        skipped_reason=None,
    )
    item = acme_item().model_copy(update={"checks": ItemChecks(llm=check)})
    again = ExtractedItem.model_validate_json(item.model_dump_json())
    assert again.checks.llm == check


def test_run_stats_verifier_defaults() -> None:
    stats = RunStats()
    assert stats.verify_flags_added == 0
    assert stats.verify_failures == 0
    assert stats.verifier_model == ""
    assert stats.extractor_model == ""
    assert stats.verify_prompt_version == ""


# ---------- 1. skips: no LLM call ----------


def irrelevant_item() -> ExtractedItem:
    return grounded(acme_cluster(), section="irrelevant", irrelevant_reason="a roundup")


def layer1_flagged_item() -> ExtractedItem:
    item = grounded(acme_cluster(), amount="$99 million")  # not in the text
    assert item.needs_review is True
    return item


def no_claims_item() -> ExtractedItem:
    item = acme_item()
    assert item.checks.code is not None
    code = item.checks.code.model_copy(update={"facts_checked": [], "facts_missing": []})
    return item.model_copy(update={"checks": ItemChecks(code=code)})


def ungrounded_item() -> ExtractedItem:
    return acme_item().model_copy(update={"checks": ItemChecks()})  # checks.code is None


@pytest.mark.parametrize(
    "make_item", [irrelevant_item, layer1_flagged_item, no_claims_item, ungrounded_item]
)
def test_skipped_items_make_no_llm_call(make_item: Callable[[], ExtractedItem]) -> None:
    item = make_item()
    llm = FakeLLM({}, default=answer())  # would flag everything if it were called
    stats = RunStats()

    result = verify_item(item, acme_cluster(), llm, stats)

    assert llm.calls == []
    assert result.needs_review == item.needs_review  # unchanged, True stays True
    assert result.checks.llm is not None
    assert result.checks.llm.skipped_reason  # says why
    assert stats.llm_calls.get("verify", 0) == 0
    assert stats.verify_flags_added == 0


# ---------- 2. all supported ----------


def test_all_claims_supported_keeps_item_verified() -> None:
    item, cluster = acme_item(), acme_cluster()
    llm = FakeLLM({}, default=all_supported(item), model="verifier-model")

    result = verify_item(item, cluster, llm, RunStats())

    assert result.needs_review is False
    check = result.checks.llm
    assert check is not None
    assert check.model == "verifier-model"
    assert check.skipped_reason is None
    assert check.flagged_claims == []
    assert [v.claim for v in check.verdicts] == claims_of(item)
    assert all(v.verdict == "supported" for v in check.verdicts)
    assert result.checks.code == item.checks.code  # Layer 1 result untouched
    assert result.grounding_score == item.grounding_score


def test_llm_is_called_with_verify_prompts_and_schema() -> None:
    item, cluster = acme_item(), acme_cluster()
    llm = ScriptedLLM([all_supported(item)])

    verify_item(item, cluster, llm, RunStats())

    assert llm.calls == [(VERIFY_SYSTEM_PROMPT, build_verify_prompt(item, cluster), VerifierAnswer)]


# ---------- 3-6. flags ----------


def test_unsupported_claim_flags_the_item_and_input_is_not_changed() -> None:
    item, cluster = seeking_item(), seeking_cluster()
    before = item.model_copy(deep=True)
    llm = FakeLLM(
        {},
        default=answer(
            verdict("company: Acme", quote=SEEKING_QUOTE),
            verdict("amount: $20M", "unsupported", SEEKING_QUOTE),  # sought, not raised
            verdict("investor: Foo Ventures", quote=SEEKING_QUOTE),
        ),
    )

    result = verify_item(item, cluster, llm, RunStats())

    assert claims_of(item) == ["company: Acme", "amount: $20M", "investor: Foo Ventures"]
    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == ["amount: $20M"]
    assert any("amount: $20M" in reason for reason in result.checks.llm.reasons)
    assert item == before  # pure: the input item is a different, unchanged object
    assert item.checks.llm is None


@pytest.mark.parametrize(
    ("result_word", "quote"),
    [
        ("unclear", ACME_QUOTE),
        ("supported", "Acme Robotics raised $40 million from Big Bank"),  # invented quote
        ("supported", "$25 million"),  # verbatim, but too short to prove anything
        ("supported", ""),  # no quote at all
    ],
)
def test_unclear_or_unproven_verdict_flags_the_claim(result_word: str, quote: str) -> None:
    item, cluster = acme_item(), acme_cluster()
    verdicts = [verdict(claim) for claim in claims_of(item)]
    verdicts[2] = verdict("amount: $25 million", result_word, quote)
    llm = FakeLLM({}, default=answer(*verdicts))

    result = verify_item(item, cluster, llm, RunStats())

    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == ["amount: $25 million"]


def test_supported_quote_is_matched_like_layer1() -> None:
    # Case and spacing differ from the source: still the same text.
    item, cluster = acme_item(), acme_cluster()
    loose_quote = "ACME   robotics has raised $25 MILLION in a series A round"
    verdicts = [verdict(claim) for claim in claims_of(item)]
    verdicts[2] = verdict("amount: $25 million", quote=loose_quote)
    llm = FakeLLM({}, default=answer(*verdicts))

    result = verify_item(item, cluster, llm, RunStats())

    assert result.needs_review is False


def test_claim_missing_from_answer_is_flagged_and_unknown_claim_ignored() -> None:
    item, cluster = acme_item(), acme_cluster()
    verdicts = [verdict(claim) for claim in claims_of(item) if claim != "investor: Bar Capital"]
    verdicts.append(verdict("ceo: Bob Smith", "unsupported"))  # not one of our claims
    llm = FakeLLM({}, default=answer(*verdicts))

    result = verify_item(item, cluster, llm, RunStats())

    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == ["investor: Bar Capital"]
    assert any("investor: Bar Capital" in reason for reason in result.checks.llm.reasons)


def test_empty_answer_flags_every_claim_in_claim_order() -> None:
    item = acme_item()
    result = verify_item(item, acme_cluster(), FakeLLM({}, default=answer()), RunStats())

    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == claims_of(item)


def test_conflicting_verdicts_for_one_claim_flag_it() -> None:
    # Assumption (one-way spirit): any "unsupported" for a claim wins over a "supported".
    item, cluster = acme_item(), acme_cluster()
    verdicts = [verdict(claim) for claim in claims_of(item)]
    verdicts.append(verdict("company: Acme Robotics", "unsupported"))
    result = verify_item(item, cluster, FakeLLM({}, default=answer(*verdicts)), RunStats())

    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == ["company: Acme Robotics"]


# ---------- 7. one-way rule ----------


@pytest.mark.parametrize(
    "llm_answer",
    [
        all_supported(acme_item()),
        answer(),
        answer(verdict("amount: $99 million", "supported")),
    ],
)
def test_layer1_flag_is_never_cleared(llm_answer: str) -> None:
    item = layer1_flagged_item()
    llm = FakeLLM({}, default=llm_answer)

    result = verify_item(item, acme_cluster(), llm, RunStats())

    assert result.needs_review is True
    assert result.checks.code == item.checks.code
    assert llm.calls == []  # a call could not change the outcome, so none is made


# ---------- 8. failures ----------


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (connection_error(), "APIConnectionError"),
        (RuntimeError("HTTP 503"), "RuntimeError"),
        (ValueError("model returned no parsed answer (refusal: no)"), "ValueError"),
    ],
)
def test_api_error_keeps_layer1_status(error: Exception, error_type: str) -> None:
    item = acme_item()
    llm = ScriptedLLM([error, all_supported(item)])
    stats = RunStats()

    result = verify_item(item, acme_cluster(), llm, stats)  # must not raise

    assert len(llm.calls) == 1  # a down API is not retried
    assert result.needs_review is False  # Layer 1 status kept
    assert result.checks.llm is not None
    assert result.checks.llm.skipped_reason is not None
    assert result.checks.llm.skipped_reason.startswith("verifier failed")
    assert error_type in result.checks.llm.skipped_reason
    assert stats.verify_failures == 1
    assert stats.verify_flags_added == 0


@pytest.mark.parametrize(
    "first_answer",
    [
        "not json at all",
        answer(verdict("amount: $25 million", "maybe")),
        json.dumps({"verdicts": [{"claim": "amount: $25 million"}]}),
        length_error(),
    ],
)
def test_invalid_answer_is_retried_once(first_answer: str | Exception) -> None:
    item = acme_item()
    llm = ScriptedLLM([first_answer, all_supported(item)])
    stats = RunStats()

    result = verify_item(item, acme_cluster(), llm, stats)

    assert len(llm.calls) == 2
    first_user, retry_user = llm.calls[0][1], llm.calls[1][1]
    assert retry_user.startswith(first_user)  # same prompt + the error
    assert llm.calls[1][0] == VERIFY_SYSTEM_PROMPT
    assert result.needs_review is False
    assert result.checks.llm is not None
    assert result.checks.llm.skipped_reason is None
    assert stats.verify_failures == 0


def test_two_invalid_answers_are_a_verifier_failure() -> None:
    llm = ScriptedLLM(["not json", answer(verdict("amount: $25 million", "maybe"))])
    stats = RunStats()

    result = verify_item(acme_item(), acme_cluster(), llm, stats)

    assert len(llm.calls) == 2  # exactly one retry
    assert result.needs_review is False
    assert result.checks.llm is not None
    assert result.checks.llm.skipped_reason is not None
    assert result.checks.llm.skipped_reason.startswith("verifier failed")
    assert stats.verify_failures == 1


def test_verify_all_continues_after_a_failure() -> None:
    first, second = acme_item(), seeking_item()
    llm = ScriptedLLM([connection_error(), answer()])
    clusters = {c.cluster_id: c for c in [acme_cluster(), seeking_cluster()]}
    stats = RunStats()

    results = verify_all([first, second], clusters, llm, stats)

    assert [r.needs_review for r in results] == [False, True]  # failed one kept, next flagged
    assert stats.verify_failures == 1
    assert stats.verify_flags_added == 1


# ---------- 9. stats ----------


def test_stats_count_verify_calls_usage_and_new_flags() -> None:
    usage = LLMUsage(
        input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=40
    )
    items = [acme_item(), seeking_item(), layer1_flagged_item(), irrelevant_item()]
    clusters = {c.cluster_id: c for c in [acme_cluster(), seeking_cluster()]}
    # acme: invalid then all supported (2 calls); seeking: empty answer -> flagged (1 call).
    llm = ScriptedLLM(["not json", all_supported(items[0]), answer()], usage=usage)
    stats = RunStats()

    verify_all(items, clusters, llm, stats)

    assert stats.llm_calls == {"verify": 3}  # extract counters untouched
    assert stats.llm_usage == {
        "verify": LLMUsage(
            input_tokens=2000, cached_input_tokens=400, output_tokens=600, reasoning_tokens=80
        )
    }
    assert stats.verify_flags_added == 1  # seeking only; the Layer 1 flag is not "added"
    assert stats.verify_failures == 0
    assert stats.verifier_model == "scripted-llm"


def test_stats_add_to_existing_extract_counters() -> None:
    stats = RunStats(llm_calls={"extract": 7}, llm_usage={"extract": LLMUsage(input_tokens=5)})
    verify_all(
        [acme_item()], {acme_cluster().cluster_id: acme_cluster()}, FakeLLM({}, answer()), stats
    )

    assert stats.llm_calls == {"extract": 7, "verify": 1}
    assert stats.llm_usage["extract"] == LLMUsage(input_tokens=5)
    assert stats.llm_usage["verify"].input_tokens > 0


# ---------- 10. snippets and prompt ----------


def test_snippets_only_hold_sentences_with_a_claim_value() -> None:
    item, cluster = seeking_item(), seeking_cluster()
    snippets = source_snippets(item, cluster)

    assert any(SEEKING_QUOTE in snippet for snippet in snippets)
    assert any("Acme builds delivery drones" in snippet for snippet in snippets)
    assert not any("weather" in snippet for snippet in snippets)


def test_snippets_come_from_titles_and_texts_in_source_order() -> None:
    item, cluster = acme_item(), acme_cluster()
    snippets = source_snippets(item, cluster)
    first, second = cluster.articles  # sorted by date: Crunchbase, then EU-Startups

    def position(text: str) -> int:
        return next(i for i, snippet in enumerate(snippets) if text in snippet)

    assert position(first.title) < position("has raised $25 million") < position(second.title)
    assert position(second.title) < position("announced a $25M Series A")
    assert not any("double the engineering team" in snippet for snippet in snippets)


def test_snippets_match_case_insensitively_and_unicode() -> None:
    kyutai = make_article("k", "Kyutai secures €100M", KYUTAI_TEXT, "https://eu.example/kyutai")
    cluster = make_cluster([kyutai])
    item = grounded(
        cluster,
        headline="Kyutai secures €100M",
        summary="Paris AI lab Kyutai secured €100 million.",
        company="KYUTAI",  # other case than the source
        round=None,
        amount="€100 million",
        investors=["東京 Ventures"],
        evidence_quote="Paris AI lab Kyutai secured €100 million",
    )
    snippets = source_snippets(item, cluster)

    assert snippets
    assert any("東京 Ventures" in snippet for snippet in snippets)
    assert any("Kyutai secures €100M" in snippet for snippet in snippets)  # the title


def test_snippets_are_capped_and_keep_the_first_ones() -> None:
    count = config.VERIFY_MAX_SNIPPETS + 5
    text = " ".join(f"Acme fact number {n} is here." for n in range(count))
    cluster = make_cluster([make_article("big", "Big story", text, "https://x.com/big")])
    item = grounded(
        cluster,
        headline="Big story",
        summary="A big story.",
        company="Acme",
        round=None,
        amount=None,
        investors=[],
        section="spotlight",
        what_they_do="facts",
        evidence_quote="Acme fact number 0 is here",
    )

    snippets = source_snippets(item, cluster)

    assert len(snippets) == config.VERIFY_MAX_SNIPPETS
    assert "Acme fact number 0 is here" in snippets[0]
    assert "Acme fact number 1 is here" in snippets[1]


def test_snippets_empty_when_no_claims() -> None:
    assert source_snippets(no_claims_item(), acme_cluster()) == []


def test_verify_prompt_has_story_url_claims_and_snippets_only() -> None:
    item, cluster = seeking_item(), seeking_cluster()
    prompt = build_verify_prompt(item, cluster)

    assert prompt.startswith(f"STORY: {cluster.primary_article().normalized_url}")
    for claim in claims_of(item):
        assert claim in prompt
    for snippet in source_snippets(item, cluster):
        assert snippet in prompt
    assert UNRELATED_SENTENCE not in prompt  # no text outside the snippets
    assert "weather" not in prompt


def test_verify_prompt_leaves_out_unrelated_article_text() -> None:
    prompt = build_verify_prompt(acme_item(), acme_cluster())
    assert "double the engineering team" not in prompt
    assert "picking robots" not in prompt


def test_verify_system_prompt_is_static_and_its_own() -> None:
    assert VERIFY_SYSTEM_PROMPT.strip()
    assert VERIFY_SYSTEM_PROMPT != SYSTEM_PROMPT
    assert "http" not in VERIFY_SYSTEM_PROMPT  # no story data in the cached part
    for word in ["supported", "unsupported", "unclear", "evidence_quote"]:
        assert word in VERIFY_SYSTEM_PROMPT


# ---------- 11. verify_all ----------


def test_verify_all_keeps_length_and_order() -> None:
    items = [irrelevant_item(), seeking_item(), acme_item(), layer1_flagged_item()]
    clusters = {c.cluster_id: c for c in [acme_cluster(), seeking_cluster()]}

    results = verify_all(items, clusters, FakeLLM({}, default=answer()), RunStats())

    assert [r.cluster_id for r in results] == [i.cluster_id for i in items]
    assert [r.section for r in results] == [i.section for i in items]
    assert [r.needs_review for r in results] == [False, True, True, True]
    assert results[0].section == "irrelevant"  # passes through


def test_verify_all_empty_input() -> None:
    llm = FakeLLM({}, default=None)
    stats = RunStats()
    assert verify_all([], {}, llm, stats) == []
    assert llm.calls == []
    assert stats.llm_calls == {}


# ---------- review round 1: a supported quote must hold the claim value (M1) ----------

SEED_QUOTE = "Acme Robotics raised a Seed round led by Foo Ventures"
SEED_TOTAL = "The round totals $25 million."
SEEDED_SENTENCE = "Early investors seeded the company back in 2020."
SEED_TEXT = f"{SEED_QUOTE}. {SEED_TOTAL} {SEEDED_SENTENCE}"
# The quote for each claim of seed_item(), each holding that claim's value.
SEED_QUOTES = {
    "company: Acme Robotics": SEED_QUOTE,
    "round: Seed": SEED_QUOTE,
    "amount: $25M": SEED_TOTAL,
    "investor: Foo Ventures": SEED_QUOTE,
}


def seed_cluster() -> StoryCluster:
    return make_cluster(
        [make_article("acme_seed", "Acme closes Seed", SEED_TEXT, "https://x.com/acme-seed")]
    )


def seed_item() -> ExtractedItem:
    """Layer 1 passes it; the amount is written "$25M" but the text says "$25 million"."""
    item = grounded(
        seed_cluster(),
        headline="Acme Robotics raises $25M Seed",
        summary="Acme Robotics raised a $25M Seed round led by Foo Ventures.",
        round="Seed",
        amount="$25M",
        investors=["Foo Ventures"],
        evidence_quote=SEED_QUOTE,
    )
    assert item.needs_review is False, item.checks.code
    return item


def test_supported_with_an_unrelated_real_sentence_is_flagged() -> None:
    # The sentence is real and long enough, but proves nothing about any claim.
    item, cluster = seeking_item(), seeking_cluster()
    verdicts = [verdict(claim, quote=UNRELATED_SENTENCE) for claim in claims_of(item)]

    result = verify_item(item, cluster, FakeLLM({}, default=answer(*verdicts)), RunStats())

    assert result.needs_review is True
    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == claims_of(item)


@pytest.mark.parametrize(
    ("claim", "quote", "flagged"),
    [
        ("amount: $25M", SEED_TOTAL, False),  # "$25M" == "$25 million"
        ("round: Seed", SEEDED_SENTENCE, True),  # "seeded" is not the word "Seed"
        ("investor: Foo Ventures", SEED_TOTAL, True),  # real sentence, value not in it
        ("company: Acme Robotics", SEED_TOTAL, True),
    ],
)
def test_supported_quote_must_contain_the_claim_value(
    claim: str, quote: str, flagged: bool
) -> None:
    item, cluster = seed_item(), seed_cluster()
    assert claims_of(item) == list(SEED_QUOTES)
    verdicts = [verdict(c, quote=quote if c == claim else SEED_QUOTES[c]) for c in SEED_QUOTES]

    result = verify_item(item, cluster, FakeLLM({}, default=answer(*verdicts)), RunStats())

    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == ([claim] if flagged else [])
    assert result.needs_review is flagged


# ---------- review round 1: claim echo matched loosely (m1) ----------


@pytest.mark.parametrize(
    "echo", ["AMOUNT: $25 MILLION", "  amount:   $25   million ", "Amount: $25 Million"]
)
def test_claim_echoed_in_other_case_or_spacing_still_matches(echo: str) -> None:
    item, cluster = acme_item(), acme_cluster()
    verdicts = [verdict(claim) for claim in claims_of(item)]
    verdicts[2] = verdict("amount: $25 million")
    verdicts[2]["claim"] = echo

    result = verify_item(item, cluster, FakeLLM({}, default=answer(*verdicts)), RunStats())

    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == []
    assert result.needs_review is False


# ---------- review round 1: snippets find the deciding sentence (M2) ----------


def test_snippets_match_amounts_written_differently() -> None:
    text = "Acme Robotics builds robots. The round totals $25 million. The weather was cold."
    cluster = make_cluster([make_article("a25", "Robot news", text, "https://x.com/a25")])
    item = with_claims(grounded(cluster), ["company: Acme Robotics", "amount: $25M"])

    snippets = source_snippets(item, cluster)

    assert "The round totals $25 million." in snippets
    assert not any("weather" in snippet for snippet in snippets)


def test_snippets_keep_each_claims_first_sentence_despite_the_cap() -> None:
    cap = config.VERIFY_MAX_SNIPPETS
    fillers = [f"Acme Robotics fact number {n} is true." for n in range(cap)]
    seeking = "Acme Robotics is seeking $25 million from Foo Ventures."
    text = " ".join([*fillers, seeking])
    cluster = make_cluster([make_article("cap", "Big week for robots", text, "https://x.com/c")])
    item = with_claims(grounded(cluster), ["company: Acme Robotics", "amount: $25M"])

    snippets = source_snippets(item, cluster)

    # Each claim's first sentence is kept, then the cap is filled; output in source order.
    assert snippets == [*fillers[: cap - 1], seeking]


def test_snippets_match_fact_values_as_whole_words() -> None:
    text = "Early investors seeded the company in 2020. Acme closed its Seed round this week."
    cluster = make_cluster([make_article("seed", "Acme news", text, "https://x.com/seed")])
    item = with_claims(grounded(cluster), ["round: Seed"])

    assert source_snippets(item, cluster) == ["Acme closed its Seed round this week."]


# ---------- review round 1: prompt tells sources and roles (M3, M4) ----------


def test_verify_prompt_names_the_sources_right_after_the_story_line() -> None:
    cluster = acme_cluster()
    lines = build_verify_prompt(acme_item(), cluster).splitlines()

    assert lines[0] == f"STORY: {cluster.primary_article().normalized_url}"
    assert lines[1].startswith("SOURCES: ")
    names = lines[1].removeprefix("SOURCES: ").split(", ")
    assert sorted(names) == ["Crunchbase News", "EU-Startups"]


def test_verify_prompt_lists_each_source_once() -> None:
    cluster = make_cluster(
        [
            make_article("one", "Acme raises", ACME_CB_TEXT, "https://news.crunchbase.com/a"),
            make_article("two", "Acme lands", ACME_EU_TEXT, "https://news.crunchbase.com/b"),
        ]
    )
    lines = build_verify_prompt(grounded(cluster), cluster).splitlines()

    assert lines[1] == "SOURCES: Crunchbase News"


def test_verify_system_prompt_knows_about_job_boards() -> None:
    # Without it the verifier flagged a job post as "not proof the company is hiring".
    assert "job board" in VERIFY_SYSTEM_PROMPT.lower()


def test_verify_system_prompt_explains_previous_and_new_role() -> None:
    prompt = VERIFY_SYSTEM_PROMPT.lower()
    assert "previous_role" in prompt
    assert "new_role" in prompt
    assert "before" in prompt
    assert "after" in prompt
    # A previous_role claim is checked as the role before the move, not called unsupported.
    for sentence in re.split(r"(?<=[.!?])\s+", prompt):
        if "unsupported" in sentence:
            assert "previous role" not in sentence, sentence


# ---------- review round 1: run info and docstrings (m5, m9) ----------


def test_verify_prompt_version_is_v2() -> None:
    assert prompts.VERIFY_PROMPT_VERSION == "v2"


@pytest.mark.parametrize("with_item", [False, True])
def test_verify_all_records_verify_prompt_version(with_item: bool) -> None:
    items = [acme_item()] if with_item else []
    stats = RunStats()
    verify_all(items, {acme_cluster().cluster_id: acme_cluster()}, FakeLLM({}, answer()), stats)
    assert stats.verify_prompt_version == prompts.VERIFY_PROMPT_VERSION


@pytest.mark.parametrize("function", [ask_with_one_retry, empty_check, with_llm_check])
def test_helpers_have_docstrings(function: Callable[..., object]) -> None:
    assert function.__doc__ is not None
    assert function.__doc__.strip()


# ---------- audit fixes ----------


def test_verify_attempted_counts_items_sent_to_the_verifier_not_calls() -> None:
    items = [acme_item(), seeking_item(), layer1_flagged_item(), irrelevant_item()]
    clusters = {c.cluster_id: c for c in [acme_cluster(), seeking_cluster()]}
    # acme: invalid then valid (2 calls); seeking: one call. The other two are skipped.
    llm = ScriptedLLM(["not json", all_supported(items[0]), answer()])
    stats = RunStats()

    verify_all(items, clusters, llm, stats)

    assert stats.llm_calls["verify"] == 3
    assert stats.verify_attempted == 2  # one per item, retries and skipped items not counted


def test_verify_attempted_counts_cache_hits_and_failures() -> None:
    first, second = acme_item(), seeking_item()
    clusters = {c.cluster_id: c for c in [acme_cluster(), seeking_cluster()]}
    # First item answered from the cache (no API call), second one fails (API down).
    llm = ScriptedLLM([all_supported(first), connection_error()], from_cache=True)
    stats = RunStats()

    verify_all([first, second], clusters, llm, stats)

    assert stats.llm_cache_hits == 1
    assert stats.llm_calls.get("verify", 0) == 1  # only the failed call reached the API
    assert stats.verify_failures == 1
    assert stats.verify_attempted == 2  # so this is NOT a full outage


def test_claims_differing_only_in_case_share_one_verdict() -> None:
    # Two investors written in different case are one claim for the verifier: the answer
    # for one must count for both, not leave the other "unclear".
    item = with_claims(
        acme_item(),
        ["company: Acme Robotics", "investor: Foo Ventures", "investor: FOO VENTURES"],
    )
    llm = FakeLLM(
        {}, default=answer(verdict("company: Acme Robotics"), verdict("investor: Foo Ventures"))
    )

    result = verify_item(item, acme_cluster(), llm, RunStats())

    assert result.checks.llm is not None
    assert result.checks.llm.flagged_claims == []
    assert result.needs_review is False


def test_snippet_cap_never_drops_a_claims_only_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    # More claims than the cap: every claim still gets its one deciding sentence;
    # the cap only limits the extra (filler) sentences.
    monkeypatch.setattr(config, "VERIFY_MAX_SNIPPETS", 2)
    sentences = [
        "Alpha Capital joined the round.",
        "Beta Capital joined the round.",
        "Gamma Capital joined the round.",
        "Alpha Capital also led the last round.",  # filler: Alpha already has a sentence
    ]
    cluster = make_cluster(
        [make_article("cap3", "Robot news", " ".join(sentences), "https://x.com/c3")]
    )
    claims = ["investor: Alpha Capital", "investor: Beta Capital", "investor: Gamma Capital"]
    item = with_claims(grounded(cluster), claims)

    assert source_snippets(item, cluster) == sentences[:3]

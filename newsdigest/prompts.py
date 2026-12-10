"""
WHAT: The LLM prompts: extraction (system + per-cluster user prompt) and verification
      (system + per-item claims and source snippets).
INPUT:  StoryCluster — from dedup.py (via extract.py); grounded ExtractedItem + its cluster (via
        verify_llm.py)
OUTPUT: prompt strings — sent by extract.py and verify_llm.py through llm.py
WHY:    rules live in constant system prompts (sent first, so the provider can cache them);
        only the variable story data goes in the user prompt, with the article text last.
"""

import re

from newsdigest import config
from newsdigest.grounding import claim_in_text
from newsdigest.models import Article, ExtractedItem, StoryCluster

PROMPT_VERSION = "v2"  # bump when SYSTEM_PROMPT changes, to compare runs
VERIFY_PROMPT_VERSION = "v2"  # bump when VERIFY_SYSTEM_PROMPT changes, to compare runs
# ". " / "! " / "? " end a sentence.
# shortcut: also splits after "Inc." or "U.S." (the snippet is only shorter); use a real
# sentence splitter if snippets start losing the deciding words.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# The spotlight rule in the prompt and in rank.py must name the same source count.
MIN_SOURCES = config.SPOTLIGHT_MIN_SOURCES  # short name: the prompt line stays under 100 chars

SYSTEM_PROMPT = f"""\
You turn startup news into ONE structured digest item.
The user message gives a SOURCES list of URLs, then one or more articles about the same story.

SECTIONS (choose exactly one):
- fundraising: a startup raised money. Fields: company, round, amount, investors.
- talent_move: a named person joined, left or changed a leadership role at a startup.
  Fields: person, previous_role, new_role (new_role is null when the person only left).
- hiring: a startup is hiring. Fields: company, stage, notable_roles, apply_or_source_url.
- spotlight: what a startup does and why it matters. Fields: company, what_they_do,
  why_it_matters. Use it ONLY for one named startup covered by {MIN_SOURCES} or more sources,
  and only when the story is not a plain funding, hire or job post.
- irrelevant: not news about one startup's funding, leadership move, hiring or spotlight.
  This includes roundups of many companies, market analysis, opinion pieces,
  sponsored posts, and events or conferences.
  Explain why in irrelevant_reason.

FACT RULES:
- Use ONLY the article text given. Do not add outside knowledge.
- A text field that is not stated in the text is null; a list that is not stated is [].
  Never guess or infer, especially amounts and investors.
- Copy names, roles and amounts exactly as the text writes them.
- amount: the round size as written, not a valuation. Do not convert currencies; copy a
  conversion only if the text itself gives it.
- round: the round name as written ("Seed", "Series A"). stage: the company stage as written.
- Fill only the fields of the chosen section; set the other fields to null (lists to []).
- headline: a short factual title. summary: one or two sentences, facts from the text only.

EVIDENCE:
- evidence_quote: one short sentence copied verbatim (word for word) from the article text
  that supports the key fact. Do not paraphrase or fix it.

URLS:
- source_urls: copy one or more URLs exactly as written in the SOURCES list.
  Never write a URL that is not in the SOURCES list.
- apply_or_source_url (hiring only): a URL from the SOURCES list, else null.

CONFIDENCE:
- confidence: a number from 0 to 1 for how sure you are that the section is right and every
  fact is stated in the text. Use a low value when the text is vague or the sources disagree.

Even an irrelevant item needs headline, summary, evidence_quote and source_urls.
"""


def build_user_prompt(cluster: StoryCluster) -> str:
    """SOURCES list first, then each article (primary first); article text comes last."""
    primary = [a for a in cluster.articles if a.id == cluster.primary_article_id]
    others = [a for a in cluster.articles if a.id != cluster.primary_article_id]
    # DATA: StoryCluster -> one text block: SOURCES, then article blocks
    sources = "\n".join(f"- {url}" for url in cluster.source_urls())
    blocks = [article_block(article, config.PRIMARY_TEXT_CHARS) for article in primary]
    blocks += [article_block(article, config.OTHER_TEXT_CHARS) for article in others]
    return f"SOURCES:\n{sources}\n\n" + "\n\n".join(blocks)


def article_block(article: Article, max_chars: int) -> str:
    """One article: metadata lines, then its text cut to max_chars (the token budget)."""
    return (
        f"ARTICLE from {article.source_name}\n"
        f"Title: {article.title}\n"
        f"Published: {article.published_at.date().isoformat()}\n"
        f"URL: {article.normalized_url}\n"
        f"Text:\n{article.clean_text[:max_chars]}"
    )


def build_retry_prompt(user: str, error: str) -> str:
    """The same user prompt plus the validation error, so the model can fix its answer."""
    return f"{user}\n\nYour previous answer was invalid: {error}\nReturn valid JSON."


VERIFY_SYSTEM_PROMPT = """\
You check claims from a startup news digest item against snippets of its source articles.
The user message gives the SOURCES (the outlets the snippets come from), the item's SECTION
and HEADLINE, a CLAIMS list ("field: value") and SNIPPETS: sentences copied from the sources.

A claim means what the section says happened, not just that the words appear:
- fundraising: the company RAISED this round and amount from these investors.
- talent_move: the person JOINED, LEFT or MOVED roles at this company.
  previous_role is the person's role BEFORE this move: supported if the snippets say they
  held it. new_role is the person's role AFTER this move.
- hiring: the company IS HIRING for this role now. A post on a job board (for example
  HN Jobs) that names a role at a company means the company is hiring for that role.
- spotlight: the company is this startup and does what the item says.

For every claim give one verdict:
- supported: the snippets state it as done, for THIS company, in THIS event.
- unsupported: the snippets say something different. Planned, sought, rumoured or expected
  facts, an earlier round, or a fact about another company are unsupported.
  Example: "Acme is seeking $20M" does NOT support "amount: $20M" for a fundraising item.
- unclear: the snippets do not settle it either way.

Use ONLY the snippets. Do not add outside knowledge.
Copy each claim exactly as written in the CLAIMS list, one verdict per claim.
reason: one short sentence on why.
evidence_quote: one sentence copied verbatim (word for word) from the snippets that decides
the verdict. Do not paraphrase or shorten it.
"""


def verify_claims(item: ExtractedItem) -> list[str]:
    """The claims the verifier checks: the facts Layer 1 checked ("company: Acme", ...)."""
    return item.checks.code.facts_checked if item.checks.code else []


def source_sentences(cluster: StoryCluster) -> list[str]:
    """Every title and every text sentence of the cluster, in source order."""
    # DATA: StoryCluster -> ["Title 1", "Sentence 1 of text 1", ..., "Title 2", ...]
    sentences: list[str] = []
    for article in cluster.articles:
        sentences.append(article.title)  # a title is its own sentence
        sentences += SENTENCE_END.split(article.clean_text)
    stripped = [sentence.strip() for sentence in sentences]
    return [sentence for sentence in stripped if sentence]


def source_snippets(item: ExtractedItem, cluster: StoryCluster) -> list[str]:
    """Source sentences that state a claim value, each once, in source order.

    Each claim's first sentence is always kept; the cap only limits the extra (filler)
    sentences, so many sentences about one claim never push out another claim's only one.
    """
    claims = verify_claims(item)
    sentences = list(dict.fromkeys(source_sentences(cluster)))  # each once, first-seen order
    matching = [s for s in sentences if any(claim_in_text(claim, s) for claim in claims)]
    # DATA: matching sentences -> each claim's first sentence + filler up to the cap
    firsts: list[str] = []
    for claim in claims:
        first = next((s for s in matching if claim_in_text(claim, s)), None)
        if first is not None and first not in firsts:
            firsts.append(first)
    filler = [sentence for sentence in matching if sentence not in firsts]
    room = max(config.VERIFY_MAX_SNIPPETS - len(firsts), 0)
    kept = firsts + filler[:room]
    return [sentence for sentence in matching if sentence in kept]


def build_verify_prompt(item: ExtractedItem, cluster: StoryCluster) -> str:
    """STORY URL first (the offline replay key), then sources, item facts and snippets."""
    # DATA: item + cluster -> one text block; only snippets, never the whole article text
    sources = ", ".join(dict.fromkeys(article.source_name for article in cluster.articles))
    claims = "\n".join(f"- {claim}" for claim in verify_claims(item))
    snippets = "\n".join(f"- {snippet}" for snippet in source_snippets(item, cluster))
    return (
        f"STORY: {cluster.primary_article().normalized_url}\n"
        f"SOURCES: {sources}\n"
        f"SECTION: {item.section}\n"
        f"HEADLINE: {item.headline}\n\n"
        f"CLAIMS:\n{claims}\n\n"
        f"SNIPPETS:\n{snippets}"
    )

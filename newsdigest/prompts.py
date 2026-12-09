"""
WHAT: The extraction prompts: a static system prompt and a per-cluster user prompt.
INPUT:  StoryCluster — from dedup.py (via extract.py)
OUTPUT: prompt strings — sent by extract.py through llm.py
WHY:    rules live in one constant system prompt (sent first, so the provider can cache it);
        only the variable article data goes in the user prompt, with the article text last.
"""

from newsdigest import config
from newsdigest.models import Article, StoryCluster

PROMPT_VERSION = "v1"  # bump when SYSTEM_PROMPT changes, to compare runs

SYSTEM_PROMPT = """\
You turn startup news into ONE structured digest item.
The user message gives a SOURCES list of URLs, then one or more articles about the same story.

SECTIONS (choose exactly one):
- fundraising: a startup raised money (round, amount, investors).
- talent_move: a named person joined, left or changed a leadership role at a startup.
- hiring: a startup is hiring (stage, notable roles, apply link).
- spotlight: what a startup does and why it matters. Use it ONLY when the story is rich
  (2 or more sources, or a long article) AND it is not a plain funding, hire or job post.
- irrelevant: not about startups, funding, leadership moves or hiring.
  Explain why in irrelevant_reason.

FACT RULES:
- Use ONLY the article text given. Do not add outside knowledge.
- A fact that is not stated in the text is null (an empty list for investors and
  notable_roles). Never guess or infer, especially amounts and investors.
- Copy names and amounts as the text writes them.
- Fill only the fields of the chosen section; set the other fields to null.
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

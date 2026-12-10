# Demo video script (about 4.5 minutes)

Narration is what the voice reads; `demo/tts/script.json` is built from the `>` lines below. Every number on screen
comes from a real command run on 2026-12-11 (`demo/data/`), the committed `examples/` (real live run, 2026-12-10),
`evals/report.md`, `docs/decisions.md` or `newsdigest/config.py`. Terminal paths are shown relative to the repo.
Re-record in your own voice: read each block, save as `demo/video/public/voice/sNN.wav`, re-render.

## 1. Title (what and why)
On screen: "Startup News Digest", the three sources, the four sections.
> This is a news digest pipeline for startup news. It reads Crunchbase News, EU-Startups, and the Hacker News jobs
> page, and turns them into one short edition. Writing the summaries is the easy part. The real work is proving
> that each key fact is in the source.

## 2. How it works (pipeline diagram)
On screen: boxes drawn one by one; the offline run's counts travel along the row.
> Here is the whole flow. The text is cleaned, and duplicate stories are grouped into clusters. Each cluster goes to
> the language model once, with a strict schema, and comes back as a structured card. Then two checks run, one
> after the other: first plain code, then a second, different model. Finally the cards are ranked, written out as
> Markdown and JSON, and served by a small API. In this run, forty articles become forty clusters. Eleven are
> off-topic, three are flagged, and after ranking, with a cap per section, thirteen stories are published.

## 3. One end-to-end run
On screen: terminal, `python -m newsdigest.cli run --offline`, real output; debug folder; live-run stats.
> This is one end-to-end run, in offline mode. The feeds come from saved copies, and the model answers are replayed
> from a real earlier run, so it's free and repeatable. Every stage writes a file to the debug folder, so any card
> can be traced back to its article. The live run, with the real models, made the edition in the examples folder:
> sixty-seven model calls, for about one point three cents.

## 4. Deduplication
On screen: utm stripped; score parts; threshold 0.75; Dotfile pair 0.52 + 0.10 + 0.20 = 0.82; eval numbers.
> Now deduplication. Tracking parameters are stripped from links first. Then every pair of articles from different
> outlets, published within seventy-two hours, gets a score. Text similarity and title overlap give the base, and a
> shared amount or company name adds a boost. At zero point seven five or above, the two merge into one story.
> Neither run had two outlets on the same story, so I tested merging on sixteen extra pairs, labelled by a
> separate model. FinTech Global and EU-Startups both report Dotfile's round, one in dollars, one in euros. Text and
> title give zero point five two. The shared amount adds zero point one, and Dotfile in both titles adds zero point
> two. That's zero point eight two, so it merges. On these pairs, precision is one point oh, and recall is zero
> point eight. Lower thresholds score higher on this small set, but a funding story and a new-CFO story about one
> company once reached zero point seven, so I kept zero point seven five. One pair, two
> different rounds of the same company, scores zero point eight three. Only the time window keeps it apart.

## 5. Layer 1: the code check
On screen: Dotfile card; each fact is found in the source paragraph; €15 million not found → needs review.
> After extraction, plain code checks every card. The links must come from the cluster. The quote must appear word
> for word in an article. And each key fact, the company, the amount, the round, the investors, must appear in the
> source. In the test data, I planted one mistake: Dotfile's amount was changed from eleven point oh four million
> euros to fifteen million. The code looks for fifteen million, doesn't find it, and marks the card as needs
> review. It isn't published as fact. It's shown after the verified stories, with the reason.

## 6. Layer 2: the verifier
On screen: Rivan sentences; seeded card says the Series B was €28 million; Layer 1 passes; verifier says
unsupported; one-way rule; seeded-error table.
> But code only knows that a word is in the text, not what the sentence means. Rivan's article says it closed a
> twenty-eight million euro Series A in April, and has now raised ninety-two million. A card claiming the new Series
> B was twenty-eight million passes the code check, because every word is there. So a second, different model reads
> each claim next to the source sentences, and answers supported, unsupported, or unclear. Here it answers
> unsupported, so the card goes to review. It can add a flag, but never remove one. On seeded errors, it caught all
> eight amounts taken from the wrong place, and all eight rounds that were only being sought, with no false flags
> on twenty-six correct cards.

## 7. Output and API
On screen: curl POST and GET with real responses; rendered edition.md; one card's JSON with status + checks.
> The API has two endpoints. A POST generates an edition and saves it to SQLite. A GET returns the latest one, as
> JSON or Markdown. In the edition, verified stories come first, and the flagged one is marked, with its reason.
> Every card in the JSON carries its status and both check results, so a website can show why a story is flagged.

## 8. Tests, limits, next steps
On screen: `1003 passed`; three limits; next steps; end card.
> There are one thousand and three tests, and they all run offline, without an API key. Some limits: deduplication
> is word-based, so a headline without the company name can be missed. The evaluation sets are small. And names
> that appear only in a summary aren't checked. Next would be embeddings for deduplication, and a larger,
> human-labelled test set. Thanks for watching.

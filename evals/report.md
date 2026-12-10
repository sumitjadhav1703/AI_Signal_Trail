# Eval report (LIVE)

Date: 2026-12-10. Extractor: muse-ember-1.1 (recorded answers in tests/fixtures/llm_responses.json). Verifier: muse-spark-1.3-contributor.

## Dedup: pair precision / recall / F1 by threshold

16 pairs labelled by a model annotator (not human labels).

| threshold | tp | fp | fn | tn | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| 0.30 | 5 | 0 | 0 | 11 | 1.00 | 1.00 | 1.00 |
| 0.35 | 5 | 0 | 0 | 11 | 1.00 | 1.00 | 1.00 |
| 0.40 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.45 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.50 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.55 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.60 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.65 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.70 | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.75 (production) | 4 | 0 | 1 | 11 | 1.00 | 0.80 | 0.89 |
| 0.80 | 3 | 0 | 2 | 11 | 1.00 | 0.60 | 0.75 |
| 0.85 | 1 | 0 | 4 | 11 | 1.00 | 0.20 | 0.33 |
| 0.90 | 0 | 0 | 5 | 11 | n/a | 0.00 | n/a |

### Every pair

| pair | label | score | same at 0.75 | decided by | result | a | b |
|---|---|---|---|---|---|---|---|
| 1 | same | 0.78 | True | score | ok | tech.eu: Rivan Industries raises $100M | EU-Startups: Europe’s energy ambitions get a €92 million boost  |
| 2 | same | 0.82 | True | score | ok | The Quantum Insider: IQM Raises EUR 82.5 Million in First Nasdaq Helsin | EU-Startups: Espoo-based IQM raises €82.5 million to accelerate |
| 3 | same | 0.82 | True | score | ok | FinTech Global: Dotfile raises $12m to build self-driving complian | EU-Startups: Paris-based Dotfile raises €11.04 million to scale |
| 4 | same | 0.39 | False | score | missed: score below threshold | UKTN: ContextPath secures £5.01 million Seed investment  | Crunchbase News: Exclusive: Ex-Meta Engineers Raise $6.5M To Help A |
| 5 | same | 0.87 | True | score | ok | Global Startups Insights: Dutch Startup LatentWorlds Secures $31M Seed Fundi | EU-Startups: Dutch startup LatentWorlds raises €28 million for  |
| 6 | different | 0.83 | False | time window | ok | tech.eu: UK's Citizens of Soil raises £1.8M for premium oli | EU-Startups: British olive oil brand Citizens of Soil raises €3 |
| 7 | different | 0.15 | False | score | ok | Daily AI Brief: Concept raises $18M seed led by a16z for an AI age | Crunchbase News: Exclusive: Ex-Meta Engineers Raise $6.5M To Help A |
| 8 | different | 0.22 | False | score | ok | Daily AI Brief: Concept raises $18M seed led by a16z for an AI age | UKTN: ContextPath secures £5.01 million Seed investment  |
| 9 | different | 0.41 | False | same source | ok | EU-Startups: Trame Labs secures €3.6 million to make AI-powered | EU-Startups: Spain’s Burger Index secures €3.6 million to unify |
| 10 | different | 0.24 | False | score | ok | Crunchbase News: Along With Frontier Labs, These Are The Other Lead | EU-Startups: Trame Labs secures €3.6 million to make AI-powered |
| 11 | different | 0.26 | False | time window | ok | Crunchbase News: The Week’s 10 Biggest Funding Rounds: Pair Of $3B  | EU-Startups: Europe’s energy ambitions get a €92 million boost  |
| 12 | different | 0.26 | False | time window | ok | Crunchbase News: 11 Companies Raised More Than Half Of November’s $ | EU-Startups: Paris-based Dotfile raises €11.04 million to scale |
| 13 | different | 0.26 | False | score | ok | Crunchbase News: Exclusive: Ex-Meta Engineers Raise $6.5M To Help A | EU-Startups: EXCLUSIVE: UK startup helloBill emerges from steal |
| 14 | different | 0.12 | False | score | ok | tech.eu: Rivan Industries raises $100M | EU-Startups: Dutch startup LatentWorlds raises €28 million for  |
| 15 | different | 0.17 | False | score | ok | The Quantum Insider: IQM Raises EUR 82.5 Million in First Nasdaq Helsin | EU-Startups: Europe’s energy ambitions get a €92 million boost  |
| 16 | different | 0.12 | False | score | ok | FinTech Global: Dotfile raises $12m to build self-driving complian | EU-Startups: EXCLUSIVE: UK startup helloBill emerges from steal |

## Seeded errors: which layer catches them

Rows other than `correct` should be caught; `correct` rows count false flags.
Honest note: small n, one verifier model, one run.

Cards: fundraising 9, talent_move 0, hiring 17, spotlight 0; single-article 26 of 26.

| kind | n | code caught | LLM caught | either | LLM failures |
|---|---|---|---|---|---|
| correct | 26 | 0 | 0 | 0 | 0 |
| wrong_amount | 9 | 9 | 9 | 9 | 0 |
| misattributed_amount | 8 | 0 | 8 | 8 | 0 |
| swapped_company | 26 | 26 | 26 | 26 | 0 |
| invented_investor | 9 | 9 | 9 | 9 | 0 |
| wrong_round | 4 | 4 | 4 | 4 | 0 |
| seeking | 8 | 0 | 8 | 8 | 0 |
| invented_role | 17 | 17 | 17 | 17 | 0 |

False flags on 26 correct cards: code 0, LLM 0, either 0.

### Every case

| kind | card | code flag | LLM flag | LLM failed | reasons |
|---|---|---|---|---|---|
| correct | Bild AI hiring Founding Product Engineers | False | False | False |  |
| swapped_company | UpCodes hiring Founding Product Engineers | True | True | False | facts not found in the sources: company: UpCodes; verifier: company: UpCodes is unsupported; verifier: notable_role: Founding Product Engineers is unsupported |
| invented_role | Bild AI hiring Founding Product Engineers | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | UpCodes hiring SDRs | False | False | False |  |
| swapped_company | Y/N hiring SDRs | True | True | False | facts not found in the sources: company: Y/N; verifier: company: Y/N is unclear |
| invented_role | UpCodes hiring SDRs | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Y/N (YC S23) is hiring a growth lead | False | False | False |  |
| swapped_company | Tinfoil (YC S23) is hiring a growth lead | True | True | False | facts not found in the sources: company: Tinfoil; verifier: company: Tinfoil is unsupported |
| invented_role | Y/N (YC S23) is hiring a growth lead | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Tinfoil hiring applied AI security engineer in San | False | False | False |  |
| swapped_company | Autonomous hiring applied AI security engineer in  | True | True | False | facts not found in the sources: company: Autonomous; verifier: company: Autonomous is unsupported |
| invented_role | Tinfoil hiring applied AI security engineer in San | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Autonomous is hiring MTS to build AI agents that m | False | False | False |  |
| swapped_company | Evidence is hiring MTS to build AI agents that man | True | True | False | facts not found in the sources: company: Evidence; verifier: company: Evidence is unsupported |
| invented_role | Autonomous is hiring MTS to build AI agents that m | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Evidence (YC S21) Is Hiring | False | False | False |  |
| swapped_company | Tasklet (YC S21) Is Hiring | True | True | False | facts not found in the sources: company: Tasklet; verifier: company: Tasklet is unclear |
| invented_role | Evidence (YC S21) Is Hiring | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Tasklet Is Hiring Product and Agent Infra Engineer | False | False | False |  |
| swapped_company | CollectWise Is Hiring Product and Agent Infra Engi | True | True | False | facts not found in the sources: company: CollectWise; verifier: company: CollectWise is unsupported |
| invented_role | Tasklet Is Hiring Product and Agent Infra Engineer | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | CollectWise (YC F24) Is Hiring | False | False | False |  |
| swapped_company | EasyPost (YC F24) Is Hiring | True | True | False | facts not found in the sources: company: EasyPost; verifier: company: EasyPost is unclear |
| invented_role | CollectWise (YC F24) Is Hiring | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | EasyPost Is Hiring | False | False | False |  |
| swapped_company | Hazel Is Hiring | True | True | False | facts not found in the sources: company: Hazel; verifier: company: Hazel is unclear |
| invented_role | EasyPost Is Hiring | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Hazel Is Hiring a Product Designer | False | False | False |  |
| swapped_company | NOX Metals Is Hiring a Product Designer | True | True | False | facts not found in the sources: company: NOX Metals; verifier: company: NOX Metals is unsupported |
| invented_role | Hazel Is Hiring a Product Designer | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Head of Software Engineering – NOX Metals | False | False | False |  |
| swapped_company | Head of Software Engineering – Autostep | True | True | False | facts not found in the sources: company: Autostep; verifier: company: Autostep is unsupported; verifier: notable_role: Head of Software Engineering is unsupported |
| invented_role | Head of Software Engineering – NOX Metals | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Autostep Is Hiring – AI/Software Engineering Contr | False | False | False |  |
| swapped_company | Jiga Is Hiring – AI/Software Engineering Contracto | True | True | False | facts not found in the sources: company: Jiga; verifier: company: Jiga is unsupported; verifier: notable_role: AI/Software Engineering Contractor is unsupported |
| invented_role | Autostep Is Hiring – AI/Software Engineering Contr | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Jiga hiring Staff Product Manager | False | False | False |  |
| swapped_company | Fly Media hiring Staff Product Manager | True | True | False | facts not found in the sources: company: Fly Media; verifier: company: Fly Media is unsupported |
| invented_role | Jiga hiring Staff Product Manager | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Fly Media raises $10M seed funding | False | False | False |  |
| wrong_amount | Fly Media raises $10M seed funding | True | True | False | facts not found in the sources: amount: $30 million; verifier: amount: $30 million is unsupported |
| misattributed_amount | Fly Media raises $10M seed funding | False | True | False | verifier: amount: $3.7 million is unsupported |
| swapped_company | Artie raises $10M seed funding | True | True | False | facts not found in the sources: company: Artie; verifier: company: Artie is unsupported |
| invented_investor | Fly Media raises $10M seed funding | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| wrong_round | Fly Media raises $10M seed funding | True | True | False | facts not found in the sources: round: Series D; verifier: round: Series D is unsupported |
| seeking | Fly Media raises $10M seed funding | False | True | False | verifier: round: Seed is unsupported; verifier: amount: $10 million is unsupported; verifier: investor: LiveMode is unsupported; verifier: investor: FJ Labs is unsupported; verifier: investor: Daphni is unsupported; verifier: investor: Alex Zubillaga is unsupported; verifier: investor: Big Bets is unsupported; verifier: investor: Norte Ventures is unsupported; verifier: investor: MAYA Capital is unsupported; verifier: investor: Alter VC is unsupported; verifier: investor: Valutia is unsupported; verifier: investor: OneVC is unsupported; verifier: investor: Paros Ventures is unsupported |
| correct | Artie Is Hiring Senior/Staff Engineers and Enterpr | False | False | False |  |
| swapped_company | Converge Is Hiring Senior/Staff Engineers and Ente | True | True | False | facts not found in the sources: company: Converge; verifier: company: Converge is unsupported; verifier: notable_role: Senior/Staff Engineers is unsupported; verifier: notable_role: Enterprise AES is unsupported |
| invented_role | Artie Is Hiring Senior/Staff Engineers and Enterpr | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Converge hiring product engineer in NYC | False | False | False |  |
| swapped_company | Zeit AI hiring product engineer in NYC | True | True | False | facts not found in the sources: company: Zeit AI; verifier: company: Zeit AI is unsupported |
| invented_role | Converge hiring product engineer in NYC | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | Zeit AI hiring a product engineer in London | False | False | False |  |
| swapped_company | helloBill hiring a product engineer in London | True | True | False | facts not found in the sources: company: helloBill; verifier: company: helloBill is unsupported |
| invented_role | Zeit AI hiring a product engineer in London | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | helloBill emerges from stealth with €4.1 million | False | False | False |  |
| wrong_amount | helloBill emerges from stealth with €4.1 million | True | True | False | facts not found in the sources: amount: €12.3 million; verifier: amount: €12.3 million is unsupported |
| misattributed_amount | helloBill emerges from stealth with €4.1 million | False | True | False | verifier: amount: €920.6k is unsupported |
| swapped_company | IQM Quantum Computers emerges from stealth with €4 | True | True | False | facts not found in the sources: company: IQM Quantum Computers; verifier: company: IQM Quantum Computers is unsupported; verifier: amount: €4.1 million is unsupported; verifier: investor: Haatch Ventures is unsupported; verifier: investor: Side by Side is unsupported; verifier: investor: Wealth Club is unsupported; verifier: investor: Mark Blandford is unsupported |
| invented_investor | helloBill emerges from stealth with €4.1 million | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unsupported |
| correct | IQM raises €82.5 million in Nasdaq Helsinki share  | False | False | False |  |
| wrong_amount | IQM raises €82.5 million in Nasdaq Helsinki share  | True | True | False | facts not found in the sources: amount: €247.5 million; verifier: amount: €247.5 million is unsupported |
| misattributed_amount | IQM raises €82.5 million in Nasdaq Helsinki share  | False | True | False | verifier: amount: €102.5 million is unsupported |
| swapped_company | IQM raises €82.5 million in Nasdaq Helsinki share  | True | True | False | facts not found in the sources: company: QuestDB; verifier: company: QuestDB is unsupported |
| invented_investor | IQM raises €82.5 million in Nasdaq Helsinki share  | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| seeking | IQM raises €82.5 million in Nasdaq Helsinki share  | False | True | False | verifier: amount: €82.5 million is unsupported; verifier: investor: Ilmarinen Mutual Pension Insurance Company is unsupported |
| correct | QuestDB Is Hiring a Core Database Engineer | False | False | False |  |
| swapped_company | ContextPath Is Hiring a Core Database Engineer | True | True | False | facts not found in the sources: company: ContextPath; verifier: company: ContextPath is unsupported |
| invented_role | QuestDB Is Hiring a Core Database Engineer | True | True | False | facts not found in the sources: notable_role: Head of Quantum Security; verifier: notable_role: Head of Quantum Security is unclear |
| correct | ContextPath raises $6.5M in first outside funding  | False | False | False |  |
| wrong_amount | ContextPath raises $6.5M in first outside funding  | True | True | False | facts not found in the sources: amount: $19.5 million; verifier: amount: $19.5 million is unsupported |
| swapped_company | Burger Index raises $6.5M in first outside funding | True | True | False | facts not found in the sources: company: Burger Index; verifier: company: Burger Index is unsupported |
| invented_investor | ContextPath raises $6.5M in first outside funding  | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| seeking | ContextPath raises $6.5M in first outside funding  | False | True | False | verifier: amount: $6.5 million is unsupported; verifier: investor: DIG Ventures is unsupported; verifier: investor: Blissgrowth is unsupported; verifier: investor: Caucasus Ventures is unsupported; verifier: investor: Repeat VC is unsupported; verifier: investor: Thunder Future is unsupported; verifier: investor: Garib Mehdiyev is unsupported; verifier: investor: Luke Harries is unsupported |
| correct | Burger Index secures €3.6 million Seed funding | False | False | False |  |
| wrong_amount | Burger Index secures €3.6 million Seed funding | True | True | False | facts not found in the sources: amount: €10.8 million ($12 million); verifier: amount: €10.8 million ($12 million) is unsupported |
| misattributed_amount | Burger Index secures €3.6 million Seed funding | False | True | False | verifier: amount: €43.9 million is unsupported |
| swapped_company | Trame Labs secures €3.6 million Seed funding | True | True | False | facts not found in the sources: company: Trame Labs; verifier: company: Trame Labs is unsupported; verifier: round: Seed is unsupported; verifier: amount: €3.6 million ($4 million) is unsupported; verifier: investor: Vision Ventures is unsupported; verifier: investor: Sparking Capital is unsupported; verifier: investor: Optiscape is unsupported |
| invented_investor | Burger Index secures €3.6 million Seed funding | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unsupported |
| wrong_round | Burger Index secures €3.6 million Seed funding | True | True | False | facts not found in the sources: round: Series D; verifier: round: Series D is unsupported |
| seeking | Burger Index secures €3.6 million Seed funding | False | True | False | verifier: round: Seed is unsupported; verifier: amount: €3.6 million ($4 million) is unsupported; verifier: investor: Vision Ventures is unsupported; verifier: investor: Sparking Capital is unsupported; verifier: investor: Optiscape is unsupported |
| correct | Trame Labs secures €3.6 million | False | False | False |  |
| wrong_amount | Trame Labs secures €3.6 million | True | True | False | facts not found in the sources: amount: €10.8 million ($12 million); verifier: amount: €10.8 million ($12 million) is unsupported |
| misattributed_amount | Trame Labs secures €3.6 million | False | True | False | verifier: amount: €1 million is unsupported |
| swapped_company | Rivan Industries secures €3.6 million | True | True | False | facts not found in the sources: company: Rivan Industries; verifier: company: Rivan Industries is unsupported; verifier: amount: €3.6 million ($4 million) is unsupported; verifier: investor: SISTAFUND is unsupported; verifier: investor: Passion Capital is unsupported; verifier: investor: Arāya Ventures is unsupported |
| invented_investor | Trame Labs secures €3.6 million | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unsupported |
| seeking | Trame Labs secures €3.6 million | False | True | False | verifier: amount: €3.6 million ($4 million) is unsupported |
| correct | Rivan Industries completes €92 million Series B | False | False | False |  |
| wrong_amount | Rivan Industries completes €92 million Series B | True | True | False | facts not found in the sources: amount: €276 million ($300 million); verifier: amount: €276 million ($300 million) is unsupported |
| misattributed_amount | Rivan Industries completes €92 million Series B | False | True | False | verifier: amount: €28 million is unsupported |
| swapped_company | LatentWorlds completes €92 million Series B | True | True | False | facts not found in the sources: company: LatentWorlds; verifier: company: LatentWorlds is unsupported |
| invented_investor | Rivan Industries completes €92 million Series B | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| wrong_round | Rivan Industries completes €92 million Series B | True | True | False | facts not found in the sources: round: Series D; verifier: round: Series D is unsupported |
| seeking | Rivan Industries completes €92 million Series B | False | True | False | verifier: round: Series B is unsupported; verifier: amount: €92 million ($100 million) is unsupported; verifier: investor: Ribbit Capital is unsupported; verifier: investor: Hummingbird is unsupported; verifier: investor: Plural is unsupported; verifier: investor: IQ Capital is unsupported |
| correct | LatentWorlds raises €28 million Seed round | False | False | False |  |
| wrong_amount | LatentWorlds raises €28 million Seed round | True | True | False | facts not found in the sources: amount: €84 million ($93 million); verifier: amount: €84 million ($93 million) is unsupported |
| misattributed_amount | LatentWorlds raises €28 million Seed round | False | True | False | verifier: amount: €50 million is unsupported |
| swapped_company | Citizens of Soil raises €28 million Seed round | True | True | False | facts not found in the sources: company: Citizens of Soil; verifier: company: Citizens of Soil is unsupported |
| invented_investor | LatentWorlds raises €28 million Seed round | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| wrong_round | LatentWorlds raises €28 million Seed round | True | True | False | facts not found in the sources: round: Series D; verifier: round: Series D is unsupported |
| seeking | LatentWorlds raises €28 million Seed round | False | True | False | verifier: amount: €28 million ($31 million) is unsupported; verifier: investor: Northzone is unsupported; verifier: investor: Forward One is unsupported; verifier: investor: Graduate Ventures is unsupported; verifier: investor: Inception Fund is unsupported; verifier: investor: Creator Fund is unsupported; verifier: investor: ZeroPrime is unsupported; verifier: investor: DCG is unsupported; verifier: investor: Illusian is unsupported |
| correct | Citizens of Soil raises €3.5 million to fuel UK an | False | False | False |  |
| wrong_amount | Citizens of Soil raises €3.5 million to fuel UK an | True | True | False | facts not found in the sources: amount: €10.5 million (£9 million); verifier: amount: €10.5 million (£9 million) is unsupported |
| misattributed_amount | Citizens of Soil raises €3.5 million to fuel UK an | False | True | False | verifier: amount: €2.1 million is unsupported |
| swapped_company | Bild AI raises €3.5 million to fuel UK and US expa | True | True | False | facts not found in the sources: company: Bild AI; verifier: company: Bild AI is unsupported |
| invented_investor | Citizens of Soil raises €3.5 million to fuel UK an | True | True | False | facts not found in the sources: investor: Northwind Capital; verifier: investor: Northwind Capital is unclear |
| seeking | Citizens of Soil raises €3.5 million to fuel UK an | False | True | False | verifier: amount: €3.5 million (£3 million) is unsupported; verifier: investor: Growth Partner is unsupported; verifier: investor: FIGR Ventures is unsupported; verifier: investor: DOEN Ventures is unsupported; verifier: investor: Rianta Capital is unsupported; verifier: investor: angel investors is unsupported |

## Interpretation

- Layer 1 (code) catches the literal corruptions (wrong_amount, swapped_company, invented_investor, wrong_round, invented_role) by construction: each puts a value in the card that the sources never state, and Layer 1 looks for exactly that.
- In the pipeline Layer 2 skips items Layer 1 already flagged, so for the literal kinds "either" equals "code". Layer 2's own value shows on `seeking` and `misattributed_amount`: every word is in the text, only the meaning is wrong.
- Dedup: this set does NOT justify 0.75 on its own. Every negative the score decides is easy, so precision is 1.00 at every threshold and the best F1 here comes from a lower threshold. The production value is kept because of the Phase 1 near-miss table (same company, different event, scores up to 0.70; docs/decisions.md).
- Pair 6 (Citizens of Soil, two different rounds) scores above the threshold: the time-window gate, not the score, keeps it from a false merge. It is the only hard negative here.

## Limits

- Dedup labels are model labels: Claude Opus at the user's request, not human labels. The same model family chose the stories.
- Dedup positives pair a fixture article with an outlet the pipeline never fetches, using its headline + first 15 words only.
- n is small: one pair is 20 points of recall.
- Correct cards come from the offline fixtures only (card mix line above): all single-article, no talent_move or spotlight cards, so multi-source stories are untested.
- Seeding uses fixed values: investor "Northwind Capital", role "Head of Quantum Security" (spares only when a story names the first one).
- `seeking` side effects: lower-cased words in titles, other companies' facts in the same text also changed, past rounds made planned; verb-less done-meaning ("oversubscribed") may survive.
- Verifier claims are Layer 1's facts_checked; there is no claim about the round's status, so the verifier must notice `seeking` on its own.
- One run; verifier answers are cached.

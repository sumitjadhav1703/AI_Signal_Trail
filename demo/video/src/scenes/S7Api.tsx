// Scene 7: the API. Responses are the real ones in demo/data/api_generate.json and api_latest_md.txt
// (server run on port 8765); the rendered edition and the card JSON are the Dotfile item in
// demo/data/offline_edition.md / offline_edition.json.
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter } from "../timing";
import { Kicker, Label, Marked, Panel, Terminal, typedEnd, Window } from "../ui";

const POST_OUT = [
  "{",
  '  "edition_id": "20261210T090000Z-offline",',
  '  "mode": "offline",',
  '  "run_stats": {',
  '    "duplicates_merged": 0, "items_published": 13,',
  '    "needs_review": 3, "estimated_cost_usd": 0.0, …',
  "}",
];
const GET_OUT = [
  "# Startup News Digest — 2026-12-10",
  "> OFFLINE / FAKE LLM — replayed fixtures, not a live run.",
  "13 stories: 9 fundraising, 0 talent moves, 4 hiring,",
  "0 spotlight. 1 needs review.",
  "## Fundraising",
  "### Citizens of Soil raises €3.5 million to fuel UK …",
];
const CARD = `{
  "headline": "Dotfile raises €11.04 million …",
  "status": "needs_review",
  "review_reasons": [
    "facts not found in the sources: …"
  ],
  "checks": {
    "code": {
      "grounding_score": 0.875,
      "facts_missing": ["amount: €15 million"]
    },
    "llm": {
      "skipped_reason": "already flagged by Layer 1: …"
    }
  }
}`;

// The Markdown edition as a reader sees it: verified stories first, then the flagged one with its reason.
const RenderedEdition: React.FC<{ flagAt: number }> = ({ flagAt }) => {
  const hi = enter(useCurrentFrame(), flagAt, 12);
  return (
    <div style={{ fontFamily: SANS, color: C.ink }}>
      <div style={{ fontSize: 32, fontWeight: 600, marginTop: 10 }}>Startup News Digest — 2026-12-10</div>
      <div style={{ fontSize: 21, color: C.muted, fontStyle: "italic", marginTop: 6 }}>
        OFFLINE / FAKE LLM — replayed fixtures, not a live run.
      </div>
      <div style={{ fontSize: 22, marginTop: 10 }}>
        13 stories: 9 fundraising, 0 talent moves, 4 hiring, 0 spotlight. 1 needs review.
      </div>
      <div style={{ fontSize: 27, fontWeight: 600, marginTop: 22 }}>Fundraising</div>
      <div style={{ fontSize: 22, color: C.ok, marginTop: 8 }}>
        Citizens of Soil · LatentWorlds · Rivan Industries · Trame Labs · Burger Index · ContextPath · IQM ·
        helloBill
      </div>
      <div style={{ marginTop: 18, padding: "14px 18px", borderRadius: 10, background: `rgba(247, 227, 221, ${hi})`,
        border: `1.5px solid ${hi > 0.5 ? C.warn : C.line}` }}>
        <div style={{ fontSize: 24, fontWeight: 600 }}>
          Dotfile raises €11.04 million in Series A funding <span style={{ color: C.warn }}>⚠ needs review</span>
        </div>
        <div style={{ fontSize: 21, marginTop: 6 }}>Amount: €15 million</div>
        <div style={{ fontSize: 21, color: C.warn, fontStyle: "italic", marginTop: 6 }}>
          Needs review: facts not found in the sources: amount: €15 million
        </div>
      </div>
    </div>
  );
};

export const S7Api: React.FC<{ cue: Cue }> = ({ cue }) => {
  const post = { text: "curl -X POST 'localhost:8765/editions/generate?offline=true'", at: 8 };
  const get = { text: "curl 'localhost:8765/editions/latest?format=md'", at: cue(2) };
  const renderedAt = typedEnd(get) + 12;
  const jsonAt = cue(4);
  const statusAt = cue(4, "status");
  const checksAt = cue(4, "check results");
  return (
    <AbsoluteFill>
      <Kicker n={7} title="Output and API" />
      <Terminal fontSize={19} title="POST /editions/generate · response trimmed"
        style={{ left: 120, top: 190, width: 940, height: 330 }}
        lines={[{ ...post, typed: true }, ...POST_OUT.map((text) => ({ text, at: typedEnd(post) + 10 }))]} />
      <Terminal fontSize={19} title="GET /editions/latest" style={{ left: 120, top: 550, width: 940, height: 330 }}
        lines={[{ ...get, typed: true }, ...GET_OUT.map((text) => ({ text, at: typedEnd(get) + 8 }))]} />

      <Window from={renderedAt} to={jsonAt - 10}>
        <Panel style={{ left: 1100, top: 190, width: 700, height: 690, boxSizing: "border-box" }}>
          <Label>edition.md · rendered</Label>
          <RenderedEdition flagAt={cue(3, "flagged")} />
        </Panel>
      </Window>

      <Window from={jsonAt}>
        <Panel style={{ left: 1100, top: 190, width: 700, height: 690, boxSizing: "border-box" }}>
          <Label>edition.json · the same card</Label>
          <div style={{ fontFamily: MONO, fontSize: 20, lineHeight: 1.6, color: C.ink, whiteSpace: "pre",
            marginTop: 14 }}>
            <Marked text={CARD} marks={[
              { phrase: '"status": "needs_review"', at: statusAt, tone: "warn" },
              { phrase: '"checks"', at: checksAt, tone: "accent" },
              { phrase: '"code"', at: checksAt + 6, tone: "accent" },
              { phrase: '"llm"', at: checksAt + 10, tone: "accent" },
            ]} />
          </div>
        </Panel>
      </Window>
    </AbsoluteFill>
  );
};

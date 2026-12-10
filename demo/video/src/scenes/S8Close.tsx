// Scene 8: tests, honest limits (README "Limitations"), next steps, end card.
// pytest line is the real output in demo/data/pytest.txt; pair 4 score 0.39 is from evals/report.md.
import React from "react";
import { AbsoluteFill } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue } from "../timing";
import { Label, Kicker, Reveal, Terminal, Window } from "../ui";

const Item: React.FC<{ at: number; title: string; detail: string }> = ({ at, title, detail }) => (
  <Reveal at={at} rise={10} style={{ marginTop: 26 }}>
    <div style={{ fontFamily: SANS, fontSize: 31, fontWeight: 600, color: C.ink }}>{title}</div>
    <div style={{ fontFamily: SANS, fontSize: 25, color: C.muted, marginTop: 4 }}>{detail}</div>
  </Reveal>
);

export const S8Close: React.FC<{ cue: Cue }> = ({ cue }) => {
  const cmd = { text: "pytest -q", at: 8 };
  const endAt = cue(5);
  return (
    <AbsoluteFill>
      <Window from={0} to={endAt}>
        <Kicker n={8} title="Tests and limits" />
        <Terminal fontSize={24} title="tests · offline, no API key" style={{ left: 120, top: 190, width: 760, height: 170 }}
          lines={[{ ...cmd, typed: true }, { text: "1003 passed, 2 warnings in 15.74s", at: cmd.at + 24 }]} />
        <div style={{ position: "absolute", left: 980, top: 190, width: 820 }}>
          <Reveal at={cue(1)} rise={0}><Label>limits</Label></Reveal>
          <Item at={cue(1)} title="Deduplication is word-based"
            detail="A headline without the company name can be missed (eval pair 4 scored 0.39)." />
          <Item at={cue(2)} title="Small evaluation sets" detail="16 dedup pairs; 81 seeded errors + 26 correct cards." />
          <Item at={cue(3)} title="Summary-only names are not checked"
            detail="Layer 1 checks the card's fact fields, the quote and every amount." />
        </div>
        <div style={{ position: "absolute", left: 120, top: 470, width: 760 }}>
          <Reveal at={cue(4)} rise={0}><Label>next</Label></Reveal>
          <Item at={cue(4, "embeddings")} title="Embeddings for deduplication" detail="Catch same-story pairs with different wording." />
          <Item at={cue(4, "larger")} title="A larger, human-labelled test set" detail="With 5 true pairs, one miss moves recall by 0.2." />
        </div>
      </Window>

      <Window from={endAt}>
        <div style={{ position: "absolute", left: 0, right: 0, top: 380, textAlign: "center" }}>
          <div style={{ fontFamily: SANS, fontSize: 84, fontWeight: 600, color: C.ink, letterSpacing: -1 }}>
            Startup News Digest
          </div>
          <div style={{ fontFamily: MONO, fontSize: 24, color: C.muted, marginTop: 22 }}>
            README.md · docs/decisions.md · evals/report.md
          </div>
        </div>
      </Window>
    </AbsoluteFill>
  );
};

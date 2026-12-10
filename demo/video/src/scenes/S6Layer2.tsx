// Scene 6: Layer 2, the verifier. Rivan source sentences are real (debug/02_clusters.json); the card is the
// seeded "misattributed_amount" case and the verdict text is from evals/report.md. Table: evals/report.md.
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter } from "../timing";
import { Kicker, Label, Mark, Marked, Panel, Reveal, Window } from "../ui";

const SOURCE =
  "Rivan Industries, a British synthetic fuels hardware manufacturer, today announced that it has completed a " +
  "Series B funding round worth €92 million ($100 million) … This investment round comes just months after " +
  "Rivan closed its €28 million Series A in April 2026, as covered by EU-Startups.";

const TABLE: [string, number, number, number][] = [
  ["correct card (false flags)", 26, 0, 0],
  ["wrong amount", 9, 9, 9],
  ["amount from the wrong place", 8, 0, 8],
  ["swapped company", 26, 26, 26],
  ["invented investor", 9, 9, 9],
  ["wrong round", 4, 4, 4],
  ["round only being sought", 8, 0, 8],
  ["invented role", 17, 17, 17],
];

const Pill: React.FC<{ text: string; chosen: number }> = ({ text, chosen }) => (
  <div style={{
    fontFamily: MONO, fontSize: 22, padding: "8px 20px", borderRadius: 999,
    border: `2px solid ${chosen > 0.5 ? C.warn : C.line}`,
    background: chosen > 0.5 ? C.warnTint : C.panel, color: chosen > 0.5 ? C.warn : C.muted,
  }}>{text}</div>
);

export const S6Layer2: React.FC<{ cue: Cue }> = ({ cue }) => {
  const f = useCurrentFrame();
  const tableAt = cue(6);
  const passAt = cue(2, "passes");
  const verdictsAt = cue(3, "supported");
  const chosenAt = cue(4, "unsupported");
  const rowHi = [cue(6, "no false flags"), -1, cue(6, "eight amounts"), -1, -1, -1, cue(6, "eight rounds"), -1];
  return (
    <AbsoluteFill>
      <Kicker n={6} title="Layer 2 · the verifier" />

      <Window from={0} to={tableAt - 10}>
        <Panel style={{ left: 120, top: 190, width: 1680, boxSizing: "border-box" }}>
          <Label>source text · EU-Startups · Rivan Industries</Label>
          <div style={{ fontFamily: SANS, fontSize: 26, lineHeight: 1.5, color: C.ink, marginTop: 10 }}>
            <Marked text={SOURCE} marks={[
              { phrase: "€92 million ($100 million)", at: cue(1, "ninety-two"), tone: "accent" },
              { phrase: " Series A in April 2026", at: cue(1, "Series A"), tone: "accent" },
              { phrase: "€28 million", at: passAt, tone: "ok" },
            ]} />
          </div>
        </Panel>

        <Reveal at={cue(2)} rise={12}>
          <Panel style={{ left: 120, top: 450, width: 640, boxSizing: "border-box" }}>
            <Label>card · seeded error</Label>
            <div style={{ fontFamily: SANS, fontSize: 28, fontWeight: 600, color: C.ink, marginTop: 10 }}>
              Rivan Industries completes €92 million Series B
            </div>
            <div style={{ fontFamily: SANS, fontSize: 27, color: C.ink, marginTop: 14 }}>
              <span style={{ fontFamily: MONO, fontSize: 19, color: C.muted, marginRight: 16 }}>amount</span>
              €28 million
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 18, fontFamily: SANS, fontSize: 23,
              color: C.ok }}>
              <Mark at={passAt} ok /> Layer 1: “€28 million” is in the text
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 12, marginTop: 10, fontFamily: SANS, fontSize: 23,
              color: C.warn, opacity: enter(f, chosenAt + 10, 10) }}>
              <Mark at={chosenAt + 10} ok={false} /> Layer 2: unsupported → needs review
            </div>
          </Panel>
        </Reveal>

        <Reveal at={cue(3)} rise={12}>
          <Panel style={{ left: 800, top: 450, width: 1000, boxSizing: "border-box" }}>
            <Label>second model · muse-spark-1.3-contributor</Label>
            <div style={{ fontFamily: SANS, fontSize: 25, color: C.ink, marginTop: 12 }}>
              Reads each claim next to the source sentences and answers:
            </div>
            <div style={{ display: "flex", gap: 14, marginTop: 16, opacity: enter(f, verdictsAt, 10) }}>
              <Pill text="supported" chosen={0} />
              <Pill text="unsupported" chosen={enter(f, chosenAt, 6)} />
              <Pill text="unclear" chosen={0} />
            </div>
            <div style={{ fontFamily: MONO, fontSize: 21, color: C.warn, marginTop: 18, opacity: enter(f, chosenAt + 6, 10) }}>
              verifier: amount: €28 million is unsupported
            </div>
          </Panel>
        </Reveal>

        <Reveal at={cue(5)} rise={8} style={{ position: "absolute", left: 120, top: 790 }}>
          <div style={{ display: "flex", gap: 60, alignItems: "center", fontFamily: SANS, fontSize: 28, color: C.ink }}>
            <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <Mark at={cue(5, "add")} ok /> can add a flag
            </span>
            <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <Mark at={cue(5, "never")} ok={false} /> can never remove one
            </span>
          </div>
        </Reveal>
      </Window>

      <Window from={tableAt}>
        <Panel style={{ left: 120, top: 190, width: 1680, boxSizing: "border-box", padding: "24px 36px" }}>
          <Label>seeded errors · real cards with one planted mistake each · evals/report.md</Label>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 160px 260px 260px", marginTop: 14,
            fontFamily: SANS, fontSize: 25, color: C.ink }}>
            {["kind", "cards", "code caught", "verifier caught"].map((h) => (
              <div key={h} style={{ fontFamily: MONO, fontSize: 18, color: C.muted, padding: "8px 12px",
                textAlign: h === "kind" ? "left" : "right" }}>{h}</div>
            ))}
            {TABLE.map((row, i) => {
              const hi = rowHi[i] >= 0 ? enter(f, rowHi[i], 10) : 0;
              const bg = `rgba(43, 92, 138, ${0.1 * hi})`;
              return row.map((cell, j) => (
                <div key={`${i}-${j}`} style={{
                  padding: "10px 12px", borderTop: `1px solid ${C.line}`, background: bg,
                  textAlign: j === 0 ? "left" : "right", fontWeight: hi > 0.5 && j === 3 ? 600 : 400,
                  color: j === 2 && hi > 0.5 && i !== 0 ? C.warn : C.ink,
                }}>{cell}</div>
              ));
            })}
          </div>
        </Panel>
      </Window>
    </AbsoluteFill>
  );
};

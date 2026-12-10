// Scene 5: Layer 1, the code check. Card and source text are the real Dotfile item from the offline
// run (demo/data/offline_edition.json, debug/02_clusters.json): the fixture's amount was planted as
// "€15 million"; checks.code says facts_missing ["amount: €15 million"], grounding_score 0.875.
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter } from "../timing";
import { Kicker, Label, Mark, Marked, Panel, Reveal } from "../ui";

const SOURCE =
  "Dotfile, a Paris-based compliance technology company that helps financial institutions automate customer " +
  "verification and meet anti-money laundering (AML) regulations, has raised €11.04 million ($12 million) in a " +
  "Series A funding round. The round was led by US investors Proofpoint Capital and Companyon Ventures, with " +
  "participation from existing shareholders Seaya Ventures, Serena Capital, and Hexa. It raised €6 million in " +
  "funding in September 2024.";

const Row: React.FC<{ label: string; at: number; ok: boolean; children: React.ReactNode }> = ({
  label,
  at,
  ok,
  children,
}) => (
  <div style={{ display: "flex", gap: 18, alignItems: "flex-start", marginTop: 16 }}>
    <div style={{ width: 170, flexShrink: 0, fontFamily: MONO, fontSize: 18, color: C.muted, paddingTop: 5 }}>
      {label}
    </div>
    <div style={{ flex: 1, fontFamily: SANS, fontSize: 25, color: C.ink, lineHeight: 1.3 }}>{children}</div>
    <Mark at={at} ok={ok} />
  </div>
);

export const S5Layer1: React.FC<{ cue: Cue }> = ({ cue }) => {
  const f = useCurrentFrame();
  const linksAt = cue(1, "links");
  const quoteAt = cue(2, "word for word");
  const companyAt = cue(3, "company");
  const roundAt = cue(3, "round");
  const investorsAt = cue(3, "investors");
  const plantAt = cue(4, "fifteen");
  const searchAt = cue(5);
  const notFoundAt = cue(5, "doesn't find");
  const flagAt = cue(5, "needs review");
  const editionAt = cue(6);
  const quoteMarks = [", a Paris-based compliance technology company that helps financial institutions automate " +
    "customer verification and meet anti-money laundering (AML) regulations, has raised €11.04 million ($12 million) " +
    "in a ", " funding round."].map((phrase) => ({ phrase, at: quoteAt, tone: "accent" as const }));
  const marks = [
    ...quoteMarks,
    { phrase: "Dotfile", at: companyAt, tone: "ok" as const },
    { phrase: "Series A", at: roundAt, tone: "ok" as const },
    ...["Proofpoint Capital", "Companyon Ventures", "Seaya Ventures", "Serena Capital", "Hexa"].map((phrase, i) => ({
      phrase, at: investorsAt + [0, 3, 6, 8, 10][i], tone: "ok" as const,
    })),
  ];
  const flag = enter(f, flagAt, 12);
  return (
    <AbsoluteFill>
      <Kicker n={5} title="Layer 1 · the code check" />

      <Panel style={{ left: 120, top: 190, width: 770, boxSizing: "border-box" }}>
        <Label>extracted card · fundraising</Label>
        <div style={{ fontFamily: SANS, fontSize: 30, fontWeight: 600, color: C.ink, marginTop: 10 }}>
          Dotfile raises €11.04 million in Series A funding
        </div>
        <Row label="source_urls" at={linksAt} ok>eu-startups.com/2026/12/paris-based-dotfile-…</Row>
        <Row label="evidence_quote" at={quoteAt} ok>“Dotfile, a Paris-based compliance technology company …”</Row>
        <Row label="company" at={companyAt} ok>Dotfile</Row>
        <Row label="round" at={roundAt} ok>Series A</Row>
        <Row label="amount" at={notFoundAt + 4} ok={false}>
          <span style={{ color: f >= plantAt ? C.warn : C.ink, fontWeight: f >= plantAt ? 600 : 400 }}>€15 million</span>
          <Reveal at={plantAt} rise={4} style={{ display: "inline-block", marginLeft: 14 }}>
            <span style={{ fontFamily: MONO, fontSize: 19, color: C.warn }}>planted · source says €11.04 million</span>
          </Reveal>
        </Row>
        <Row label="investors" at={investorsAt + 10} ok>
          Proofpoint Capital, Companyon Ventures, Seaya Ventures, Serena Capital, Hexa
        </Row>
        <div style={{
          marginTop: 22, padding: "12px 18px", borderRadius: 10, fontFamily: MONO, fontSize: 21,
          background: flag > 0 ? C.warnTint : C.bg, color: flag > 0 ? C.warn : C.muted,
        }}>
          {flag > 0 ? "needs review · grounding 7 / 8 = 0.875" : "status: checking"}
        </div>
      </Panel>

      <Panel style={{ left: 940, top: 190, width: 860, boxSizing: "border-box" }}>
        <Label>source text · EU-Startups</Label>
        <div style={{ fontFamily: SANS, fontSize: 25, lineHeight: 1.5, color: C.ink, marginTop: 12 }}>
          <Marked text={SOURCE} marks={marks} />
        </div>
      </Panel>

      <Reveal at={searchAt} rise={8} style={{ position: "absolute", left: 940, top: 640 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 16, fontFamily: MONO, fontSize: 24, color: C.ink,
          background: C.panel, border: `1.5px solid ${C.line}`, borderRadius: 10, padding: "14px 22px" }}>
          find “€15 million” in source
          <span style={{ color: C.warn, opacity: enter(f, notFoundAt, 8) }}>→ not found</span>
          <Mark at={notFoundAt + 4} ok={false} />
        </div>
      </Reveal>

      <Reveal at={editionAt} rise={10} style={{ position: "absolute", left: 120, top: 830, width: 1680 }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 20, fontFamily: SANS, fontSize: 24 }}>
          <span style={{ fontFamily: MONO, fontSize: 18, color: C.muted }}>IN THE EDITION</span>
          <span style={{ color: C.ok }}>8 verified stories first, then</span>
          <Reveal at={cue(7)} rise={0} style={{ display: "inline" }}>
            <span style={{ color: C.warn }}>Dotfile · needs review: facts not found in the sources: amount: €15 million</span>
          </Reveal>
        </div>
      </Reveal>
    </AbsoluteFill>
  );
};

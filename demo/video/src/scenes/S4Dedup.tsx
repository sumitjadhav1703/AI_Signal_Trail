// Scene 4: deduplication. Values from newsdigest/config.py (weights, boosts, 72 h, 0.75),
// evals/report.md (pair 3 Dotfile 0.82 merged, pair 6 Citizens of Soil 0.83 kept apart by time,
// P 1.00 / R 0.80 / F1 0.89 on 16 pairs, "does NOT justify 0.75 on its own"), docs/decisions.md (near-miss 0.702)
// and evals/dedup/extra_articles.json + tests/fixtures (titles, dates).
// Pair 3 breakdown, recomputed with newsdigest.dedup: base 0.52 (title 0.71, text 0.44), +0.10 shared amount
// ($12 million), +0.20 "Dotfile" in both titles = 0.82.
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter, glide } from "../timing";
import { Highlight, Kicker, Label, Marked, Reveal, Window } from "../ui";

const SCALE = { x: 160, y: 800, w: 1400 };
const THRESHOLD = 0.75;
const scaleX = (v: number) => SCALE.x + v * SCALE.w;

// The marker steps through the score's parts: base, + amount boost, + company boost.
const Scale: React.FC<{ frames: number[]; values: number[] }> = ({ frames, values }) => {
  const f = useCurrentFrame();
  const v = glide(f, frames, values);
  const markerOpacity = enter(f, frames[0], 6);
  return (
    <svg width={1920} height={1080} style={{ position: "absolute" }}>
      <rect x={scaleX(THRESHOLD)} y={SCALE.y - 18} width={scaleX(1) - scaleX(THRESHOLD)} height={36}
        fill={C.accentTint} rx={4} />
      <line x1={SCALE.x} x2={scaleX(1)} y1={SCALE.y} y2={SCALE.y} stroke={C.muted} strokeWidth={3} />
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line x1={scaleX(t)} x2={scaleX(t)} y1={SCALE.y - 10} y2={SCALE.y + 10} stroke={C.muted} strokeWidth={2} />
          <text x={scaleX(t)} y={SCALE.y + 46} textAnchor="middle" fontFamily={MONO} fontSize={20} fill={C.muted}>
            {t.toFixed(t === 0.5 ? 1 : 0)}
          </text>
        </g>
      ))}
      <line x1={scaleX(THRESHOLD)} x2={scaleX(THRESHOLD)} y1={SCALE.y - 30} y2={SCALE.y + 30} stroke={C.accent}
        strokeWidth={4} />
      <text x={scaleX(THRESHOLD)} y={SCALE.y + 56} textAnchor="middle" fontFamily={MONO} fontSize={22}
        fill={C.accent}>merge at 0.75 or above</text>
      <g opacity={markerOpacity}>
        <circle cx={scaleX(v)} cy={SCALE.y} r={13} fill={C.ink} />
        <text x={scaleX(v)} y={SCALE.y - 34} textAnchor="middle" fontFamily={SANS} fontSize={34} fontWeight={600}
          fill={C.ink}>{v.toFixed(2)}</text>
      </g>
    </svg>
  );
};

const Headline: React.FC<{
  source: string;
  when: string;
  title: string;
  marks: Highlight[];
  whenAt?: number;
  style: React.CSSProperties;
}> = ({ source, when, title, marks, whenAt, style }) => (
  <div style={{
    position: "absolute", width: 1150, boxSizing: "border-box", padding: "20px 28px", background: C.panel,
    border: `1.5px solid ${C.line}`, borderRadius: 12, ...style,
  }}>
    <div style={{ fontFamily: MONO, fontSize: 19, color: C.muted }}>
      {source} · <Marked text={when} marks={whenAt === undefined ? [] : [{ phrase: when, at: whenAt, tone: "accent" }]} />
    </div>
    <div style={{ fontFamily: SANS, fontSize: 31, color: C.ink, marginTop: 8 }}>
      <Marked text={title} marks={marks} />
    </div>
  </div>
);

const Chip: React.FC<{ at: number; children: React.ReactNode }> = ({ at, children }) => (
  <Reveal at={at} rise={8}>
    <div style={{ fontFamily: MONO, fontSize: 22, color: C.ink, background: C.panel, border: `1.5px solid ${C.line}`,
      borderRadius: 999, padding: "10px 22px" }}>{children}</div>
  </Reveal>
);

const Part: React.FC<{ at: number; value: string; what: string }> = ({ at, value, what }) => (
  <Reveal at={at} rise={8} style={{ marginTop: 18 }}>
    <div style={{ display: "flex", gap: 16, alignItems: "baseline" }}>
      <span style={{ fontFamily: MONO, fontSize: 28, fontWeight: 600, color: C.ink, width: 90 }}>{value}</span>
      <span style={{ fontFamily: SANS, fontSize: 25, color: C.muted }}>{what}</span>
    </div>
  </Reveal>
);

export const S4Dedup: React.FC<{ cue: Cue }> = ({ cue }) => {
  const f = useCurrentFrame();
  const pairAt = cue(6);
  const baseAt = cue(7, "zero point five two");
  const amountAt = cue(8, "zero point one");
  const companyAt = cue(8, "zero point two");
  const mergeAt = cue(9, "merges");
  const evalAt = cue(10);
  const merge = enter(f, mergeAt, 18);
  return (
    <AbsoluteFill>
      <Kicker n={4} title="Deduplication" />

      <Window from={0} to={pairAt - 10}>
        <Reveal at={cue(1)} rise={10} style={{ position: "absolute", left: 120, top: 200 }}>
          <Label>1 · normalise links</Label>
          <div style={{ fontFamily: MONO, fontSize: 30, color: C.ink, marginTop: 12, position: "relative" }}>
            https://up.codes/careers
            <span style={{ color: f >= cue(1, "stripped") ? C.warn : C.ink, position: "relative" }}>
              ?utm_source=HN
              <span style={{ position: "absolute", left: 0, top: "52%", height: 3, background: C.warn,
                width: `${enter(f, cue(1, "stripped"), 12) * 100}%` }} />
            </span>
            <Reveal at={cue(1, "stripped") + 12} rise={0} style={{ display: "inline", color: C.ok }}>
              {"  →  https://up.codes/careers"}
            </Reveal>
          </div>
        </Reveal>
        <Reveal at={cue(2)} rise={10} style={{ position: "absolute", left: 120, top: 340 }}>
          <Label>2 · score every pair</Label>
          <div style={{ display: "flex", gap: 16, marginTop: 16 }}>
            <Chip at={cue(2, "different outlets")}>different outlets only</Chip>
            <Chip at={cue(2, "seventy-two")}>published within 72 h</Chip>
          </div>
          <Reveal at={cue(3)} rise={8} style={{ marginTop: 26 }}>
            <div style={{ fontFamily: SANS, fontSize: 38, color: C.ink }}>
              score = <b>0.7</b> × text similarity + <b>0.3</b> × title overlap
              <span style={{ color: C.accent, opacity: enter(f, cue(3, "shared amount"), 10) }}>
                {"  "}+ boost for a shared amount or company
              </span>
            </div>
          </Reveal>
        </Reveal>
        <Reveal at={cue(5)} rise={8} style={{ position: "absolute", left: 120, top: 600, width: 1680 }}>
          <div style={{ borderLeft: `4px solid ${C.accent}`, paddingLeft: 20, fontFamily: SANS, fontSize: 27,
            color: C.ink }}>
            Both real runs: <b>0 merges</b> (no two outlets on the same story) → tested on 16 extra pairs,
            labelled by a separate model
          </div>
        </Reveal>
      </Window>

      <Window from={cue(4)} to={evalAt - 10}>
        <Scale frames={[baseAt, baseAt + 20, amountAt, amountAt + 18, companyAt, companyAt + 18]}
          values={[0, 0.52, 0.52, 0.62, 0.62, 0.82]} />
      </Window>

      <Window from={pairAt} to={evalAt - 10}>
        <Headline source="FinTech Global" when="8 Dec 2026, 12:00"
          title="Dotfile raises $12m to build self-driving compliance"
          marks={[
            { phrase: "Dotfile", at: companyAt, tone: "accent" },
            { phrase: "$12m", at: amountAt, tone: "accent" },
          ]}
          style={{ left: 120, top: 200 }} />
        <Headline source="EU-Startups" when="8 Dec 2026, 07:00"
          title="Paris-based Dotfile raises €11.04 million to scale AI-powered compliance and expand into the US"
          marks={[{ phrase: "Dotfile", at: companyAt + 3, tone: "accent" }]}
          style={{ left: 120, top: 380 - merge * 26 }} />
        <div style={{ position: "absolute", left: 104, top: 184, width: 1182, height: 382 - merge * 26,
          border: `2.5px solid ${C.ok}`, borderRadius: 16, opacity: merge }} />
        <div style={{ position: "absolute", left: 120, top: 580 - merge * 26, opacity: merge, fontFamily: MONO,
          fontSize: 22, color: C.ok }}>merged · 1 story, 2 source links (eval pair 3)</div>

        <div style={{ position: "absolute", left: 1340, top: 200, width: 470 }}>
          <Label>score parts</Label>
          <Part at={baseAt} value="0.52" what="text + title" />
          <Part at={amountAt} value="+0.10" what="shared amount ($12 million)" />
          <Part at={companyAt} value="+0.20" what="“Dotfile” in both titles" />
          <Reveal at={mergeAt - 8} rise={6} style={{ marginTop: 18, borderTop: `2px solid ${C.line}`, paddingTop: 10 }}>
            <div style={{ display: "flex", gap: 16, alignItems: "baseline" }}>
              <span style={{ fontFamily: MONO, fontSize: 28, fontWeight: 600, color: C.ok, width: 90 }}>0.82</span>
              <span style={{ fontFamily: SANS, fontSize: 25, color: C.ok }}>≥ 0.75 → merge</span>
            </div>
          </Reveal>
        </div>
      </Window>

      <Window from={evalAt}>
        <Reveal at={evalAt} rise={12} style={{ position: "absolute", left: 120, top: 200 }}>
          <Label>evaluation · 16 labelled pairs · threshold 0.75</Label>
          <div style={{ display: "flex", gap: 110, marginTop: 12 }}>
            {[["precision", "1.00"], ["recall", "0.80"], ["F1", "0.89"]].map(([k, v]) => (
              <div key={k}>
                <div style={{ fontFamily: SANS, fontSize: 72, fontWeight: 600, color: C.ink }}>{v}</div>
                <div style={{ fontFamily: SANS, fontSize: 26, color: C.muted }}>{k}</div>
              </div>
            ))}
          </div>
        </Reveal>
        <Reveal at={cue(11)} rise={8} style={{ position: "absolute", left: 980, top: 236, width: 820 }}>
          <div style={{ borderLeft: `4px solid ${C.line}`, paddingLeft: 20, fontFamily: SANS, fontSize: 25,
            color: C.ink, lineHeight: 1.4 }}>
            Lower thresholds score higher on this small set. Kept 0.75: a funding story and a new-CFO story
            about one company scored 0.70 (docs/decisions.md).
          </div>
        </Reveal>
        <Reveal at={cue(12)} rise={12}>
          <Headline source="tech.eu" when="6 Mar 2025"
            title="UK's Citizens of Soil raises £1.8M for premium olive oil production"
            marks={[]} whenAt={cue(13)}
            style={{ left: 120, top: 470 }} />
          <Headline source="EU-Startups" when="9 Dec 2026"
            title="British olive oil brand Citizens of Soil raises €3.5 million to fuel UK and US expansion"
            marks={[]} whenAt={cue(13) + 4}
            style={{ left: 120, top: 630 }} />
          <div style={{ position: "absolute", left: 1340, top: 490, width: 460 }}>
            <div style={{ fontFamily: MONO, fontSize: 20, color: C.muted }}>eval pair 6 · different rounds</div>
            <div style={{ fontFamily: SANS, fontSize: 34, fontWeight: 600, color: C.ink, marginTop: 10 }}>
              score 0.83
            </div>
            <Reveal at={cue(13)} rise={8} style={{ marginTop: 24 }}>
              <div style={{ borderLeft: `4px solid ${C.ok}`, paddingLeft: 20, fontFamily: SANS, fontSize: 27,
                color: C.ink }}>
                21 months apart, outside the 72 h window: <span style={{ color: C.ok, fontWeight: 600 }}>
                kept apart</span>
              </div>
            </Reveal>
          </div>
        </Reveal>
      </Window>
    </AbsoluteFill>
  );
};

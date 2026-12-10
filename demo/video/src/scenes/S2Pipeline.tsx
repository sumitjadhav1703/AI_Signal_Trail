// Scene 2: the pipeline diagram. Boxes appear as each stage is named; then the real offline-run
// counts travel along the row (demo/data/offline_run.txt: 40 fetched, 40 clusters, 11 irrelevant,
// 3 needs review before rank, 13 published).
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter, glide } from "../timing";
import { Kicker, Reveal } from "../ui";

const BOX_W = 182;
const GAP = 26;
const LEFT = 120;
const BOX_Y = 400;
const BOX_H = 132;
const TRACK_Y = 610;
const centerX = (i: number) => LEFT + i * (BOX_W + GAP) + BOX_W / 2;

export const S2Pipeline: React.FC<{ cue: Cue }> = ({ cue }) => {
  const f = useCurrentFrame();
  const stages = [
    { name: "Fetch", sub: "2 RSS + 1 HTML", at: 10 },
    { name: "Clean", sub: "text, links", at: cue(1, "cleaned") },
    { name: "Dedup", sub: "clusters", at: cue(1, "clusters") },
    { name: "Extract", sub: "1 LLM call", at: cue(2, "language model") },
    { name: "Code check", sub: "Layer 1", at: cue(3, "plain code") },
    { name: "Model check", sub: "Layer 2", at: cue(3, "different model") },
    { name: "Rank", sub: "verified first", at: cue(4, "ranked") },
    { name: "Output", sub: "md · json · API", at: cue(4, "Markdown") },
  ];
  const counts = [
    { stage: 0, text: "40 articles", color: C.ink, at: cue(5, "forty articles") },
    { stage: 2, text: "40 clusters", color: C.ink, at: cue(5, "forty clusters") },
    { stage: 3, text: "11 off-topic", color: C.muted, at: cue(6, "Eleven") },
    { stage: 4, text: "3 flagged", color: C.warn, at: cue(6, "three") },
    { stage: 6, text: "16 cut at rank", color: C.muted, at: cue(6, "after ranking") },
    { stage: 7, text: "13 published", color: C.ok, at: cue(6, "thirteen") },
  ];
  // The dot arrives at each stage just as its count appears.
  const dotX = glide(f, counts.map((c) => c.at), counts.map((c) => centerX(c.stage)));
  const dotOpacity = enter(f, counts[0].at - 6, 8);
  const checksAt = cue(3, "one after the other");

  return (
    <AbsoluteFill>
      <Kicker n={2} title="How it works" />

      <svg width={1920} height={1080} style={{ position: "absolute" }}>
        {stages.slice(1).map((s, i) => {
          const p = enter(f, s.at - 6, 10);
          const x1 = LEFT + i * (BOX_W + GAP) + BOX_W + 4;
          return (
            <g key={s.name}>
              <path d={`M ${x1} ${BOX_Y + BOX_H / 2} L ${x1 + GAP - 10} ${BOX_Y + BOX_H / 2}`}
                stroke={C.muted} strokeWidth={2.5} pathLength={1} strokeDasharray={1} strokeDashoffset={1 - p} />
              <path d={`M ${x1 + GAP - 16} ${BOX_Y + BOX_H / 2 - 6} L ${x1 + GAP - 9} ${BOX_Y + BOX_H / 2} L ${x1 + GAP - 16} ${BOX_Y + BOX_H / 2 + 6}`}
                fill="none" stroke={C.muted} strokeWidth={2.5} opacity={p > 0.9 ? 1 : 0} />
            </g>
          );
        })}
        <line x1={centerX(0)} x2={centerX(7)} y1={TRACK_Y} y2={TRACK_Y} stroke={C.line} strokeWidth={2}
          opacity={dotOpacity} />
        <circle cx={dotX} cy={TRACK_Y} r={9} fill={C.accent} opacity={dotOpacity} />
      </svg>

      <Reveal at={checksAt} rise={6} style={{ position: "absolute", left: LEFT + 4 * (BOX_W + GAP), top: BOX_Y - 58,
        width: 2 * BOX_W + GAP }}>
        <div style={{ borderTop: `2px solid ${C.accent}`, paddingTop: 8, textAlign: "center",
          fontFamily: MONO, fontSize: 18, color: C.accent }}>two checks in a row</div>
      </Reveal>

      {stages.map((s, i) => {
        const isCheck = i === 4 || i === 5;
        return (
          <Reveal key={s.name} at={s.at} rise={12}
            style={{ position: "absolute", left: LEFT + i * (BOX_W + GAP), top: BOX_Y }}>
            <div style={{
              width: BOX_W, height: BOX_H, boxSizing: "border-box", borderRadius: 12,
              background: C.panel, border: `2px solid ${isCheck ? C.accent : C.line}`,
              display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 8,
            }}>
              <div style={{ fontFamily: SANS, fontSize: 27, fontWeight: 600, color: C.ink }}>{s.name}</div>
              <div style={{ fontFamily: MONO, fontSize: 19, color: C.muted }}>{s.sub}</div>
            </div>
          </Reveal>
        );
      })}

      {counts.map((c) => (
        <Reveal key={c.text} at={c.at} rise={8}
          style={{ position: "absolute", left: centerX(c.stage) - BOX_W / 2 - 8, top: TRACK_Y + 28, width: BOX_W + 16,
            textAlign: "center" }}>
          <div style={{ fontFamily: SANS, fontSize: 25, fontWeight: 600, color: c.color }}>{c.text}</div>
        </Reveal>
      ))}

      <Reveal at={counts[0].at} rise={0} style={{ position: "absolute", left: LEFT, top: 760 }}>
        <div style={{ fontFamily: MONO, fontSize: 20, color: C.muted }}>
          offline run · saved feeds + recorded answers from a real model run
        </div>
      </Reveal>
    </AbsoluteFill>
  );
};

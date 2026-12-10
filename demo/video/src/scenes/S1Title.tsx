// Scene 1: what the project is. Three sources flow into one edition; every row gets checked.
import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue, enter } from "../timing";
import { Mark, Panel, Reveal } from "../ui";

const SOURCES = [
  { name: "Crunchbase News", kind: "RSS", word: "Crunchbase" },
  { name: "EU-Startups", kind: "RSS", word: "EU-Startups" },
  { name: "Hacker News jobs", kind: "HTML", word: "Hacker News" },
];
const SECTIONS = ["Fundraising", "Talent moves", "Hiring", "Spotlight"];
const CARD_Y = [470, 600, 730];
const EDITION = { x: 1180, y: 430, w: 620, h: 360 };

export const S1Title: React.FC<{ cue: Cue }> = ({ cue }) => {
  const f = useCurrentFrame();
  const editionAt = cue(1, "one short edition");
  const checkAt = cue(3, "each key fact");
  return (
    <AbsoluteFill>
      <Reveal at={6} rise={16} style={{ position: "absolute", left: 120, top: 150 }}>
        <div style={{ fontFamily: SANS, fontSize: 92, fontWeight: 600, color: C.ink, letterSpacing: -1 }}>
          Startup News Digest
        </div>
      </Reveal>
      <Reveal at={14} rise={8} style={{ position: "absolute", left: 124, top: 278 }}>
        <div style={{ fontFamily: SANS, fontSize: 34, color: C.muted }}>
          Reads startup news, writes one short edition, and checks its key facts against the source.
        </div>
      </Reveal>

      <svg width={1920} height={1080} style={{ position: "absolute" }}>
        {CARD_Y.map((y, i) => {
          const p = enter(f, editionAt + i * 3, 20);
          const d = `M 560 ${y + 46} C 870 ${y + 46}, 870 ${EDITION.y + 190}, ${EDITION.x} ${EDITION.y + 190}`;
          return (
            <path key={i} d={d} fill="none" stroke={C.line} strokeWidth={2.5}
              pathLength={1} strokeDasharray={1} strokeDashoffset={1 - p} />
          );
        })}
      </svg>

      {SOURCES.map((s, i) => (
        <Reveal key={s.name} at={cue(1, s.word)} rise={12}
          style={{ position: "absolute", left: 120, top: CARD_Y[i] }}>
          <div style={{
            width: 440, height: 92, background: C.panel, border: `1.5px solid ${C.line}`, borderRadius: 12,
            display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0 26px",
            boxSizing: "border-box",
          }}>
            <span style={{ fontFamily: SANS, fontSize: 32, fontWeight: 600, color: C.ink }}>{s.name}</span>
            <span style={{ fontFamily: MONO, fontSize: 19, color: C.muted }}>{s.kind}</span>
          </div>
        </Reveal>
      ))}

      <Reveal at={editionAt + 10} rise={14}>
        <Panel style={{ left: EDITION.x, top: EDITION.y, width: EDITION.w, height: EDITION.h, boxSizing: "border-box" }}>
          <div style={{ fontFamily: MONO, fontSize: 19, color: C.muted }}>edition.md · edition.json</div>
          {SECTIONS.map((name, i) => (
            <div key={name} style={{
              display: "flex", alignItems: "center", justifyContent: "space-between",
              borderTop: i === 0 ? "none" : `1px solid ${C.line}`, marginTop: i === 0 ? 18 : 0, height: 72,
            }}>
              <span style={{ fontFamily: SANS, fontSize: 32, color: C.ink }}>{name}</span>
            </div>
          ))}
        </Panel>
      </Reveal>
      <Reveal at={checkAt} rise={8} style={{ position: "absolute", left: EDITION.x, top: EDITION.y + EDITION.h + 24 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, fontFamily: SANS, fontSize: 28, color: C.ok }}>
          <Mark at={checkAt + 6} ok /> key facts checked against the source text
        </div>
      </Reveal>
    </AbsoluteFill>
  );
};

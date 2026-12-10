// Small building blocks shared by the scenes: entrances, headings, captions, terminal, highlights.
import React from "react";
import { AbsoluteFill, interpolate, useCurrentFrame } from "remotion";
import { C, MONO, SANS } from "./theme";
import { enter, Voice } from "./timing";

// Fade + small rise. `rise` is larger for the lead element of a moment, smaller for support.
export const Reveal: React.FC<{
  at: number;
  rise?: number;
  duration?: number;
  style?: React.CSSProperties;
  children: React.ReactNode;
}> = ({ at, rise = 10, duration = 16, style, children }) => {
  const p = enter(useCurrentFrame(), at, duration);
  return (
    <div style={{ ...style, opacity: p, transform: `translateY(${(1 - p) * rise}px)` }}>
      {children}
    </div>
  );
};

// Visible only between two frames, with short fades: used to swap panels inside a scene.
export const Window: React.FC<{
  from: number;
  to?: number;
  style?: React.CSSProperties;
  children: React.ReactNode;
}> = ({ from, to = Infinity, style, children }) => {
  const f = useCurrentFrame();
  const leaving = to === Infinity ? 0 : enter(f, to, 10);
  const opacity = Math.min(enter(f, from, 12), 1 - leaving);
  if (opacity <= 0) return null;
  return <AbsoluteFill style={{ ...style, opacity }}>{children}</AbsoluteFill>;
};

export const Kicker: React.FC<{ n: number; title: string }> = ({ n, title }) => (
  <div style={{ position: "absolute", left: 120, top: 70 }}>
    <div style={{ fontFamily: MONO, fontSize: 22, color: C.muted, letterSpacing: 1 }}>
      {String(n).padStart(2, "0")} / 08
    </div>
    <div style={{ fontFamily: SANS, fontSize: 46, fontWeight: 600, color: C.ink, marginTop: 6 }}>
      {title}
    </div>
  </div>
);

// The voice reads numbers as words; captions show digits. Longer phrases first, so "0.75" wins over "0.7".
const CAPTION_DIGITS: [string, string][] = [
  ["one thousand and three", "1,003"],
  ["zero point seven five", "0.75"],
  ["zero point eight two", "0.82"],
  ["zero point eight three", "0.83"],
  ["zero point five two", "0.52"],
  ["zero point seven", "0.7"],
  ["zero point eight", "0.8"],
  ["zero point one", "0.1"],
  ["zero point two", "0.2"],
  ["one point oh", "1.0"],
  ["one point three cents", "1.3 cents"],
  ["eleven point oh four million euros", "€11.04 million"],
  ["twenty-eight million euro", "€28 million"],
  ["twenty-eight million", "€28 million"],
  ["ninety-two million", "€92 million"],
  ["fifteen million", "€15 million"],
  ["seventy-two hours", "72 hours"],
  ["sixty-seven", "67"],
  ["twenty-six", "26"],
  ["sixteen", "16"],
  ["thirteen", "13"],
  ["forty", "40"],
  ["Eleven", "11"],
  ["three are flagged", "3 are flagged"],
  ["all eight", "all 8"],
];

export const captionText = (spoken: string): string =>
  CAPTION_DIGITS.reduce((text, [words, digits]) => text.split(words).join(digits), spoken);

// One spoken sentence at a time, at the bottom; shown from its start until the next one begins.
export const Caption: React.FC<{ voice: Voice; fps: number }> = ({ voice, fps }) => {
  const t = useCurrentFrame() / fps;
  const current = [...voice.sentences].reverse().find((s) => s.start <= t);
  if (!current || t > current.end + 0.6) return null;
  const opacity = interpolate(t - current.start, [0, 0.15], [0, 1], { extrapolateRight: "clamp" });
  return (
    <div
      style={{
        position: "absolute",
        left: 210,
        right: 210,
        bottom: 46,
        textAlign: "center",
        fontFamily: SANS,
        fontSize: 31,
        lineHeight: 1.35,
        color: C.muted,
        opacity,
        textWrap: "balance",
      }}
    >
      {captionText(current.text)}
    </div>
  );
};

export const Panel: React.FC<{ style?: React.CSSProperties; children: React.ReactNode }> = ({
  style,
  children,
}) => (
  <div
    style={{
      position: "absolute",
      background: C.panel,
      border: `1.5px solid ${C.line}`,
      borderRadius: 14,
      padding: "26px 30px",
      ...style,
    }}
  >
    {children}
  </div>
);

export const Label: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({
  children,
  style,
}) => (
  <div
    style={{
      fontFamily: MONO,
      fontSize: 19,
      color: C.muted,
      letterSpacing: 0.5,
      textTransform: "uppercase",
      ...style,
    }}
  >
    {children}
  </div>
);

// A tick or a cross that draws itself.
export const Mark: React.FC<{ at: number; ok: boolean; size?: number }> = ({ at, ok, size = 28 }) => {
  const p = enter(useCurrentFrame(), at, 12);
  const path = ok ? "M5 15 L12 22 L25 7" : "M7 7 L23 23 M23 7 L7 23";
  return (
    <svg width={size} height={size} viewBox="0 0 30 30" style={{ flexShrink: 0 }}>
      <path
        d={path}
        fill="none"
        stroke={ok ? C.ok : C.warn}
        strokeWidth={3.5}
        strokeLinecap="round"
        strokeLinejoin="round"
        pathLength={1}
        strokeDasharray={1}
        strokeDashoffset={1 - p}
      />
    </svg>
  );
};

export type Highlight = { phrase: string; at: number; tone: "ok" | "warn" | "accent" };

const TINT = { ok: C.okTint, warn: C.warnTint, accent: C.accentTint };

// Text where some phrases get a background tint from their cue frame on.
export const Marked: React.FC<{ text: string; marks: Highlight[] }> = ({ text, marks }) => {
  const f = useCurrentFrame();
  const found = marks
    .map((m) => ({ ...m, index: text.indexOf(m.phrase) }))
    .filter((m) => m.index >= 0)
    .sort((a, b) => a.index - b.index);
  const parts: React.ReactNode[] = [];
  let pos = 0;
  found.forEach((m, i) => {
    parts.push(text.slice(pos, m.index));
    const p = enter(f, m.at, 10);
    parts.push(
      <span
        key={i}
        style={{
          // the tint sweeps in left to right, like a marker pen
          background: `linear-gradient(${TINT[m.tone]}, ${TINT[m.tone]}) no-repeat 0 0 / ${p * 100}% 100%`,
          borderRadius: 3,
          WebkitBoxDecorationBreak: "clone",
        }}
      >
        {m.phrase}
      </span>,
    );
    pos = m.index + m.phrase.length;
  });
  parts.push(text.slice(pos));
  return <>{parts}</>;
};

export type TermLine = { text: string; at: number; typed?: boolean; hiAt?: number; dim?: boolean };

// A dark terminal. Typed lines appear letter by letter; output lines appear whole, like a real run.
export const Terminal: React.FC<{
  lines: TermLine[];
  style?: React.CSSProperties;
  fontSize?: number;
  title?: string;
}> = ({ lines, style, fontSize = 22, title = "zsh" }) => {
  const f = useCurrentFrame();
  return (
    <div
      style={{
        position: "absolute",
        background: C.term,
        borderRadius: 14,
        overflow: "hidden",
        ...style,
      }}
    >
      <div
        style={{
          height: 40,
          display: "flex",
          alignItems: "center",
          gap: 9,
          padding: "0 18px",
          borderBottom: "1px solid #34322E",
        }}
      >
        {["#5A5751", "#5A5751", "#5A5751"].map((c, i) => (
          <div key={i} style={{ width: 13, height: 13, borderRadius: 7, background: c }} />
        ))}
        <div style={{ fontFamily: MONO, fontSize: 19, color: C.termDim, marginLeft: 12 }}>{title}</div>
      </div>
      <div style={{ padding: "18px 24px", fontFamily: MONO, fontSize, lineHeight: 1.5 }}>
        {lines.map((line, i) => {
          if (f < line.at) return null;
          const shown = line.typed
            ? line.text.slice(0, Math.floor((f - line.at) * 1.6))
            : line.text;
          const hi = line.hiAt !== undefined ? enter(f, line.hiAt, 10) : 0;
          return (
            <div
              key={i}
              style={{
                whiteSpace: "pre",
                color: line.typed ? C.termText : line.dim ? C.termDim : C.termText,
                background: `rgba(157, 192, 227, ${0.16 * hi})`,
                boxShadow: hi > 0 ? `inset ${4 * hi}px 0 0 ${C.termHi}` : undefined,
                margin: "0 -24px",
                padding: "0 24px",
              }}
            >
              {line.typed ? <span style={{ color: C.termHi }}>$ </span> : null}
              {shown}
            </div>
          );
        })}
      </div>
    </div>
  );
};

// Frame when a typed command finishes (same speed as Terminal).
export const typedEnd = (line: { text: string; at: number }): number =>
  line.at + Math.ceil(line.text.length / 1.6);

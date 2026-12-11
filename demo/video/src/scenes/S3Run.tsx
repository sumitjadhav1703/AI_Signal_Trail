// Scene 3: one end-to-end run, recorded for real (demo/tapes/run.tape; same output as demo/data/offline_run.txt).
// The live-run card uses examples/edition.json run_stats.
import React from "react";
import { AbsoluteFill } from "remotion";
import { C, MONO, SANS } from "../theme";
import { Cue } from "../timing";
import { Kicker, Label, Panel, Recording, Reveal } from "../ui";

const DEBUG_FILES = [
  "01_articles.json",
  "02_clusters.json",
  "03_extracted.json",
  "04_grounded.json",
  "04b_verified.json",
  "05_ranked.json",
];
const LIVE = [
  ["extractor", "muse-ember-1.1"],
  ["verifier", "muse-spark-1.3-contributor"],
  ["model calls", "67  (40 extract + 27 verify)"],
  ["cost", "$0.0133"],
  ["published", "13"],
];

export const S3Run: React.FC<{ cue: Cue }> = ({ cue }) => {
  const debugAt = cue(2, "debug folder");
  const liveAt = cue(3, "live run");
  return (
    <AbsoluteFill>
      <Kicker n={3} title="One end-to-end run" />
      <Recording clip="run" title="bash · repo root" style={{ left: 120, top: 190, width: 1060, height: 724 }} />

      <Reveal at={debugAt} rise={10}>
        <Panel style={{ left: 1230, top: 190, width: 570, boxSizing: "border-box" }}>
          <Label>debug/ · one file per stage</Label>
          {DEBUG_FILES.map((name) => (
            <div key={name} style={{ fontFamily: MONO, fontSize: 23, color: C.ink, marginTop: 12 }}>{name}</div>
          ))}
        </Panel>
      </Reveal>

      <Reveal at={liveAt} rise={12}>
        <Panel style={{ left: 1230, top: 580, width: 570, boxSizing: "border-box" }}>
          <Label>examples/ · live run, real models</Label>
          {LIVE.map(([k, v]) => (
            <div key={k} style={{ display: "flex", justifyContent: "space-between", marginTop: 12, gap: 16 }}>
              <span style={{ fontFamily: SANS, fontSize: 22, color: C.muted }}>{k}</span>
              <span style={{ fontFamily: MONO, fontSize: 20, color: C.ink, textAlign: "right" }}>{v}</span>
            </div>
          ))}
        </Panel>
      </Reveal>
    </AbsoluteFill>
  );
};

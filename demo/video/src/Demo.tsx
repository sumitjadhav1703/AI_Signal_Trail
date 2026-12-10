// The whole video: eight scenes in a row. Each scene lasts as long as its voice file plus a short
// silence, so narration and visuals can never drift apart or overlap.
import React from "react";
import { AbsoluteFill, Audio, interpolate, Sequence, staticFile, useCurrentFrame } from "remotion";
import s01 from "../public/voice/s01.json";
import s02 from "../public/voice/s02.json";
import s03 from "../public/voice/s03.json";
import s04 from "../public/voice/s04.json";
import s05 from "../public/voice/s05.json";
import s06 from "../public/voice/s06.json";
import s07 from "../public/voice/s07.json";
import s08 from "../public/voice/s08.json";
import { S1Title } from "./scenes/S1Title";
import { S2Pipeline } from "./scenes/S2Pipeline";
import { S3Run } from "./scenes/S3Run";
import { S4Dedup } from "./scenes/S4Dedup";
import { S5Layer1 } from "./scenes/S5Layer1";
import { S6Layer2 } from "./scenes/S6Layer2";
import { S7Api } from "./scenes/S7Api";
import { S8Close } from "./scenes/S8Close";
import { C, FPS, SANS } from "./theme";
import { Cue, makeCue, sceneFrames, Voice } from "./timing";
import { Caption } from "./ui";

type Scene = { id: string; voice: Voice; View: React.FC<{ cue: Cue }> };

const SCENES: Scene[] = [
  { id: "s01", voice: s01, View: S1Title },
  { id: "s02", voice: s02, View: S2Pipeline },
  { id: "s03", voice: s03, View: S3Run },
  { id: "s04", voice: s04, View: S4Dedup },
  { id: "s05", voice: s05, View: S5Layer1 },
  { id: "s06", voice: s06, View: S6Layer2 },
  { id: "s07", voice: s07, View: S7Api },
  { id: "s08", voice: s08, View: S8Close },
];

export const TOTAL_FRAMES = SCENES.reduce((sum, s) => sum + sceneFrames(s.voice), 0);

const FADE_FRAMES = 10;

// Scene content fades in at its start and out in the silence at its end.
const SceneFade: React.FC<{ frames: number; children: React.ReactNode }> = ({ frames, children }) => {
  const f = useCurrentFrame();
  const opacity = interpolate(f, [0, FADE_FRAMES, frames - FADE_FRAMES, frames], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return <AbsoluteFill style={{ opacity }}>{children}</AbsoluteFill>;
};

export const Demo: React.FC = () => {
  let from = 0;
  return (
    <AbsoluteFill style={{ background: C.bg, fontFamily: SANS }}>
      {SCENES.map(({ id, voice, View }) => {
        const frames = sceneFrames(voice);
        const start = from;
        from += frames;
        return (
          <Sequence key={id} from={start} durationInFrames={frames} name={id}>
            <Audio src={staticFile(`voice/${id}.wav`)} />
            <SceneFade frames={frames}>
              <View cue={makeCue(voice)} />
              <Caption voice={voice} fps={FPS} />
            </SceneFade>
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};

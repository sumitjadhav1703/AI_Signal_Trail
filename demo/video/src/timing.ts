// Voice timings come from demo/tts/speak.py: one entry per spoken sentence, in seconds.
// Every animation is placed with cue(sentence, word), so visuals follow the narration.
import { Easing, interpolate } from "remotion";
import { FPS, TAIL_SECONDS } from "./theme";

export type Sentence = { text: string; start: number; end: number };
export type Voice = { duration: number; sentences: Sentence[] };
export type Cue = (sentence: number, word?: string) => number;

// Visuals land a moment before the word, so the eye is there when the ear gets it.
const LEAD_FRAMES = 4;

export const sceneFrames = (voice: Voice): number =>
  Math.ceil((voice.duration + TAIL_SECONDS) * FPS);

export const makeCue =
  (voice: Voice): Cue =>
  (sentence, word) => {
    const s = voice.sentences[sentence];
    if (!s) throw new Error(`no sentence ${sentence}`);
    if (!word) return Math.round(s.start * FPS);
    const at = s.text.indexOf(word);
    if (at < 0) throw new Error(`cue word not found: "${word}" in "${s.text}"`);
    // shortcut: word time estimated from its character position; switch to word timestamps if sync drifts.
    const seconds = s.start + (at / s.text.length) * (s.end - s.start);
    return Math.max(0, Math.round(seconds * FPS) - LEAD_FRAMES);
  };

const EASE_OUT = Easing.bezier(0.22, 1, 0.36, 1);

// 0 -> 1 progress of an entrance that starts at `start` and settles after `duration` frames.
export const enter = (frame: number, start: number, duration = 16): number =>
  interpolate(frame, [start, start + duration], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: EASE_OUT,
  });

// Move between keyframes (frames -> values) with the same ease, clamped at both ends.
export const glide = (frame: number, frames: number[], values: number[]): number =>
  interpolate(frame, frames, values, {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.45, 0, 0.2, 1),
  });

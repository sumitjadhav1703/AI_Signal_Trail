"""
WHAT: Turn the narration (script.json) into one WAV per scene with the local Kokoro voice model.
INPUT:  demo/tts/script.json — [{"id": "s01", "text": "..."}]
OUTPUT: demo/video/public/voice/<id>.wav (24 kHz mono) + <id>.json (sentence start/end seconds);
        the Remotion scenes play the audio and time captions and animation steps to the sentences
WHY:    Kokoro-82M runs on this machine (Apache-2.0 weights, hexgrad/Kokoro-82M); no text leaves it.
Usage:  demo/tts/.venv/bin/python demo/tts/speak.py [--voice af_heart] [--speed 1.05] [--only s03]
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

HERE = Path(__file__).parent
OUT_DIR = HERE.parent / "video" / "public" / "voice"
SAMPLE_RATE = 24_000  # Kokoro's output rate
SENTENCE_PAUSE_SECONDS = 0.32  # breath between sentences; 0.18 sounded rushed and mechanical

log = logging.getLogger("speak")


def speak(
    pipeline: KPipeline, text: str, voice: str, speed: float
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Audio for the text plus one {"text", "start", "end"} entry per sentence (seconds)."""
    pause = np.zeros(int(SAMPLE_RATE * SENTENCE_PAUSE_SECONDS), dtype=np.float32)
    parts: list[np.ndarray] = []
    sentences: list[dict[str, object]] = []
    position = 0
    # split_pattern: one chunk per sentence, so each gets its own natural intonation
    for result in pipeline(text, voice=voice, speed=speed, split_pattern=r"(?<=[.!?])\s+"):
        audio = np.asarray(result.audio, dtype=np.float32)
        start, position = position, position + len(audio)
        sentences.append(
            {"text": result.graphemes, "start": start / SAMPLE_RATE, "end": position / SAMPLE_RATE}
        )
        parts += [audio, pause]
        position += len(pause)
    return np.concatenate(parts[:-1]), sentences


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.05)
    parser.add_argument("--only", default=None, help="one scene id, e.g. s03")
    parser.add_argument("--text", default=None, help="speak this text to --out instead")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")  # "a" = American English
    if args.text:
        sf.write(args.out, speak(pipeline, args.text, args.voice, args.speed)[0], SAMPLE_RATE)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scene in json.loads((HERE / "script.json").read_text(encoding="utf-8")):
        if args.only and scene["id"] != args.only:
            continue
        audio, sentences = speak(pipeline, scene["text"], args.voice, args.speed)
        sf.write(OUT_DIR / f"{scene['id']}.wav", audio, SAMPLE_RATE)
        timing = {"duration": len(audio) / SAMPLE_RATE, "sentences": sentences}
        (OUT_DIR / f"{scene['id']}.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
        log.info("%s: %.1f s", scene["id"], len(audio) / SAMPLE_RATE)


if __name__ == "__main__":
    main()

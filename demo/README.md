# Demo video

`demo/video/out/news-digest-demo.mp4` (4:54, 1920x1080, not in git) explains one end-to-end run, deduplication
and the two grounding layers. The terminals in scenes 3, 7 and 8 are real screen recordings of the project running
locally (`tapes/*.tape`, filmed with [VHS](https://github.com/charmbracelet/vhs) while the commands ran). Every number on screen comes from a real command (`demo/data/`),
`examples/`, `evals/report.md` or `newsdigest/config.py`; scene files name their sources at the top.

| Path | What |
|---|---|
| `script.md` | narration, one block per scene (read it to re-record in your own voice) |
| `tts/speak.py` | turns `tts/script.json` into `video/public/voice/sNN.wav` + sentence timings, with the local Kokoro-82M model |
| `video/src/` | Remotion scenes; each animation is placed on a spoken sentence (`cue(sentence, word)`) |
| `tapes/` | VHS scripts that run the offline CLI, the API (uvicorn + curl) and pytest, and film the terminal |
| `data/` | captured real outputs: offline run, pytest, API responses, offline edition |

Re-render (needs Node 20+, ffmpeg, jq; the voice step needs Python 3.12 and `brew install espeak-ng`):

```
uv venv -p 3.12 demo/tts/.venv && uv pip install --python demo/tts/.venv/bin/python "kokoro>=0.9.4" soundfile \
  "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
demo/tts/.venv/bin/python demo/tts/speak.py          # voice, about 1 minute
for t in run api tests; do vhs demo/tapes/$t.tape; done   # real terminal recordings (brew install vhs)
cd demo/video && npm install && npx remotion render Demo out/news-digest-demo.mp4
```

Own voice instead: record each `script.md` block as `video/public/voice/sNN.wav`, then update the matching
`sNN.json` timings (or re-run `speak.py` for timings only and keep sentence lengths close).

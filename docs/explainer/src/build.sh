#!/usr/bin/env bash
# Rebuild docs/explainer/generator_bank_explainer.mp4 from scratch.
# Needs: python with numpy/scipy/pyyaml + kokoro-onnx + soundfile, node with playwright + chromium, ffmpeg.
# usage: MODELS=/path/to/kokoro-models bash docs/explainer/src/build.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
BUILD="${BUILD:-$SRC/../build}"; MODELS="${MODELS:?set MODELS to the Kokoro model folder}"
PY="${PY:-python}"; mkdir -p "$BUILD"
"$PY" "$SRC/make_data.py" "$BUILD/data.json" 1 0          # real generator + bank runs (LFSR seed 1, CSPRNG seed 0)
"$PY" "$SRC/tts.py" "$MODELS" "$BUILD"                      # voice.wav + timeline.json
node "$SRC/inline.js" "$BUILD"                              # explainer.html (open it in a browser to preview)
node "$SRC/render.js" "$BUILD" "$BUILD/render" 3 30         # frames -> x264 segments + events.json
cp "$BUILD/render/events.json" "$BUILD/events.json"
"$PY" "$SRC/audio.py" "$BUILD"                              # music + sfx + voice -> final.wav
cd "$BUILD/render"
ffmpeg -y -loglevel error -f concat -safe 0 -i segs.txt -c copy video.mp4
ffmpeg -y -loglevel error -i video.mp4 -i "$BUILD/final.wav" -map 0:v -map 1:a -c:v libx264 -preset slow -crf 23 \
  -pix_fmt yuv420p -af "loudnorm=I=-16:TP=-1.5:LRA=11" -ar 48000 -c:a aac -b:a 192k -shortest -movflags +faststart \
  "$SRC/../generator_bank_explainer.mp4"
echo "wrote $SRC/../generator_bank_explainer.mp4"

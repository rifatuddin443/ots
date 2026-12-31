"""Synthesize the narration with Kokoro TTS and write voice.wav + timeline.json.

usage: python tts.py MODELS_DIR BUILD_DIR [VOICE] [SPEED]
MODELS_DIR must hold kokoro.onnx (kokoro-v1.0.int8.onnx) and voices.bin (voices-v1.0.bin)
from https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from narration import SCRIPT  # noqa: E402

MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
VOICE = sys.argv[3] if len(sys.argv) > 3 else "af_heart"
SPEED = float(sys.argv[4]) if len(sys.argv) > 4 else 1.08
OUT.mkdir(parents=True, exist_ok=True)
k = Kokoro(str(MODELS / "kokoro.onnx"), str(MODELS / "voices.bin"))
SR = 24000
LINE_GAP, SCENE_GAP, LEAD, TAIL = 0.28, 0.75, 0.6, 2.2
chunks, lines, t = [np.zeros(int(LEAD * SR), np.float32)], [], LEAD
prev_scene = None
for i, (scene, cap, say) in enumerate(SCRIPT):
    if prev_scene is not None:
        gap = SCENE_GAP if scene != prev_scene else LINE_GAP
        chunks.append(np.zeros(int(gap * SR), np.float32))
        t += gap
    a, sr = k.create(say or cap, voice=VOICE, speed=SPEED, lang="en-us")
    assert sr == SR
    a = np.asarray(a, np.float32)
    idx = np.nonzero(np.abs(a) > 0.01)[0]  # trim leading/trailing silence
    a = a[max(0, idx[0] - int(0.03 * SR)): min(len(a), idx[-1] + int(0.08 * SR))]
    dur = len(a) / SR
    lines.append({"i": i, "scene": scene, "text": cap, "start": round(t, 3), "end": round(t + dur, 3)})
    chunks.append(a)
    t += dur
    prev_scene = scene
chunks.append(np.zeros(int(TAIL * SR), np.float32))
t += TAIL
sf.write(OUT / "voice.wav", np.concatenate(chunks), SR)
scenes = []
for ln in lines:
    if not scenes or scenes[-1]["id"] != ln["scene"]:
        scenes.append({"id": ln["scene"], "start": ln["start"], "lines": []})
    scenes[-1]["lines"].append(ln["i"])
for j, sc in enumerate(scenes):
    sc["start"] = 0.0 if j == 0 else round(sc["start"] - 0.35, 3)
for j, sc in enumerate(scenes):
    sc["end"] = scenes[j + 1]["start"] if j + 1 < len(scenes) else round(t, 3)
json.dump({"duration": round(t, 3), "lines": lines, "scenes": scenes}, open(OUT / "timeline.json", "w"), indent=1)
print("total", round(t, 2), "s")

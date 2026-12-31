# Generator-bank explainer video

`generator_bank_explainer.mp4`: a 2 min 22 s vertical (1080×1920, 30 fps) short
that explains, in plain words, the six hop generators in `fhew/generators.py`
and how the hypothesis bank tells them apart.

| Time | Scene | The one-line idea |
| --- | --- | --- |
| 0:00 | Hook | A radio hops over 16 channels. Something inside, the **generator**, picks each jump. Which one is it? |
| 0:13 | The suspects | Six recipes for picking the next channel |
| 0:17 | #1 LFSR | A row of bits. Two taps are XORed, everything shifts, and the new bit enters on the left. Four output bits make one channel. Pure clockwork that repeats every 127 steps. |
| 0:34 | #2 Filtered LFSR | The same register, but 7 bits go through a nonlinear scrambler (`ab⊕cd⊕efg⊕a⊕g`), so Berlekamp–Massey can't find the pattern |
| 0:46 | #3 LCG | `x ← (a·x + c) mod m`, like a clock hand that leaps around. The top bits pick the channel. If you know the start number, you know every hop. |
| 0:58 | #4 Weak seed | A strong mixer (SplitMix64) with only 256 possible keys. Try them all: each hop rules out the keys that don't match. |
| 1:12 | #5 Markov | No secret, just habits: favourite next channels, which you can learn by watching |
| 1:24 | #6 Crypto | SHA-256 of a key plus a counter. Every channel is equally likely, so there is nothing to learn. |
| 1:35 | The bank | Every suspect tries all its possible starting states and bets on the next hop. The sensor misses hops and sees ghosts. The leader passes 95%: **LFSR in 7 hops** |
| 1:59 | Safety net | Against the crypto generator, the clockwork suspects drop out, nobody reaches 95%, and *none of the above* wins: **unknown** |
| 2:12 | Result | The clockwork generators are named in 4–13 hops. The bank never falsely claims to have cracked the crypto generator. |

Everything shown on screen comes from the real code. `src/make_data.py` runs the
repo's own generators (register states, LCG states, the 256 weak-seed
candidates, the Markov matrix, the SHA-256 hops). It also runs the real
`HypothesisBank` (`P_d = 0.85`, `P_fa = 0.02`) on an LFSR emitter and on a CSPRNG
emitter, so the missed hops, ghost detections and posterior bars in the bank
scenes are the bank's actual output. The headline numbers are the ones in the
top-level README.

## Rebuild

```bash
MODELS=/path/to/kokoro-models bash docs/explainer/src/build.sh
```

Requirements:

- Python with the repo's dependencies plus `kokoro-onnx` and `soundfile`
- Node with `playwright` and Chromium
- `ffmpeg`

`MODELS` must contain `kokoro.onnx` (`kokoro-v1.0.int8.onnx`) and `voices.bin`
(`voices-v1.0.bin`), both from the
[kokoro-onnx model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).

| File | Role |
| --- | --- |
| `src/narration.py` | Script: on-screen captions and the spoken text |
| `src/make_data.py` | Real generator and bank runs, written to `data.json` |
| `src/tts.py` | Offline voice-over (Kokoro, voice `af_heart`), written to `voice.wav` and `timeline.json` |
| `src/explainer.template.html` | Canvas scene engine. `renderFrame(t)` draws any moment of the video, and the page also plays live in a browser. |
| `src/render.js` | Renders the frames in parallel with headless Chromium and encodes them as x264 segments |
| `src/audio.py` | Synthesised music bed and sound effects, timed from the page's event list, mixed under the voice |
| `src/preview.js` | Renders single frames to PNG for quick checks |

Build outputs go to `docs/explainer/build/`, which git ignores.

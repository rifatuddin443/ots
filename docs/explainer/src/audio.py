"""Synthesize music bed + sound effects from the page's event list and mix with the voice-over."""
import json
import sys

import numpy as np
import soundfile as sf

D = sys.argv[1]
SR = 48000
info = json.load(open(D + "/events.json"))
dur = info["duration"] + 0.5
N = int(dur * SR)
rng = np.random.default_rng(7)


def t_(sec):
    return np.arange(int(sec * SR)) / SR


def env_exp(n, tau):
    return np.exp(-np.arange(n) / (tau * SR))


def onepole_lp(x, fc):
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


def lp_fast(x, fc):
    # FFT brick-ish lowpass with soft roll-off (fast for long buffers)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / np.sqrt(1 + (f / fc) ** 4)
    return np.fft.irfft(X, len(x))


def bp_fast(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= (1 / np.sqrt(1 + (f / hi) ** 4)) * (1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4))
    return np.fft.irfft(X, len(x))


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------------ music bed
BPM = 100
beat = 60 / BPM
music = np.zeros(N)
chords = [[57, 60, 64, 67, 71], [53, 57, 60, 64, 67], [48, 55, 60, 64, 67], [55, 59, 62, 67, 71]]  # Am9 Fmaj9-ish C G
chord_len = 8 * beat
n_ch = int(np.ceil(dur / chord_len)) + 1
for ci in range(n_ch):
    t0 = ci * chord_len
    if t0 >= dur:
        break
    notes = chords[ci % 4]
    seg = t_(chord_len + 1.5)
    env = np.minimum(1, seg / 0.8) * np.minimum(1, np.maximum(0, (chord_len + 1.5 - seg) / 1.5))
    pad = np.zeros_like(seg)
    for m in notes:
        f = midi(m)
        for det in (-0.12, 0.12):
            ff = f * 2 ** (det / 12)
            for h in range(1, 7):
                pad += np.sin(2 * np.pi * ff * h * seg + h * 1.3) / h ** 1.6
    pad *= env * 0.012
    a = int(t0 * SR)
    b = min(N, a + len(pad))
    music[a:b] += pad[: b - a]
    # bass
    bass_seg = t_(chord_len)
    f = midi(notes[0] - 12)
    bass = (np.sin(2 * np.pi * f * bass_seg) + 0.3 * np.sin(4 * np.pi * f * bass_seg))
    bass *= np.minimum(1, bass_seg / 0.05) * np.minimum(1, (chord_len - bass_seg) / 0.3) * 0.05
    b = min(N, a + len(bass_seg))
    music[a:b] += bass[: b - a]
    # plucked arpeggio on 8ths
    arp = [notes[1] + 12, notes[2] + 12, notes[3] + 12, notes[4] + 12, notes[3] + 12, notes[2] + 12, notes[4] + 12, notes[1] + 24]
    for k in range(16):
        ts = t0 + k * beat / 2
        if ts >= dur:
            break
        f = midi(arp[k % 8])
        s = t_(0.5)
        pl = (np.sin(2 * np.pi * f * s) + 0.25 * np.sin(4 * np.pi * f * s)) * env_exp(len(s), 0.12) * 0.022
        a2 = int(ts * SR)
        b2 = min(N, a2 + len(pl))
        music[a2:b2] += pl[: b2 - a2]
# soft kick + hat
for k in range(int(dur / beat)):
    ts = k * beat
    a = int(ts * SR)
    if k % 2 == 0:
        s = t_(0.3)
        f = 45 + 80 * np.exp(-s / 0.04)
        kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_exp(len(s), 0.09) * 0.10
        b = min(N, a + len(s))
        music[a:b] += kick[: b - a]
    s = t_(0.06)
    hat = rng.standard_normal(len(s)) * env_exp(len(s), 0.012) * 0.012
    a = int((ts + beat / 2) * SR)
    b = min(N, a + len(s))
    if a < N:
        music[a:b] += hat[: b - a]
music = lp_fast(music, 5500)

# ------------------------------------------------------------------ sfx
sfx = np.zeros(N)
PENTA = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93]


def add(sig, at, gain):
    a = int(at * SR)
    if a >= N:
        return
    b = min(N, a + len(sig))
    sfx[a:b] += sig[: b - a] * gain


def bell(f, sec=1.2, tau=0.35):
    s = t_(sec)
    return (np.sin(2 * np.pi * f * s) * env_exp(len(s), tau)
            + 0.5 * np.sin(2 * np.pi * f * 2.76 * s) * env_exp(len(s), tau * 0.5)
            + 0.25 * np.sin(2 * np.pi * f * 5.4 * s) * env_exp(len(s), tau * 0.25))


for e in info["events"]:
    typ, at, v = e["type"], e["t"], e.get("v", 0.5)
    if typ == "whoosh":
        s = t_(0.55)
        nz = rng.standard_normal(len(s))
        sig = bp_fast(nz, 300, 3500) * np.sin(np.pi * np.clip(s / 0.55, 0, 1)) ** 2
        add(sig / (np.abs(sig).max() + 1e-9), at - 0.22, 0.16 * v)
    elif typ == "swoosh":
        s = t_(0.7)
        nz = bp_fast(rng.standard_normal(len(s)), 800, 6000)
        sig = nz * np.sin(np.pi * np.clip(s / 0.7, 0, 1)) ** 3
        add(sig / (np.abs(sig).max() + 1e-9), at, 0.13 * v)
    elif typ == "pop":
        s = t_(0.12)
        f0 = 700 + 60 * e.get("p", 0)
        f = f0 * (0.6 + 0.4 * np.exp(-s / 0.02))
        sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_exp(len(s), 0.03)
        add(sig, at, 0.22 * v)
    elif typ == "tick":
        s = t_(0.03)
        sig = np.sin(2 * np.pi * 2400 * s) * env_exp(len(s), 0.005)
        add(sig, at, 0.18 * v)
    elif typ == "blip":
        f = midi(PENTA[int(e.get("ch", 0)) % 16])
        s = t_(0.22)
        sig = (np.sin(2 * np.pi * f * s) + 0.2 * np.sin(2 * np.pi * 2 * f * s)) * env_exp(len(s), 0.05) * np.minimum(1, s / 0.004)
        add(sig, at, 0.14 * v)
    elif typ == "ding":
        add(bell(1568), at, 0.16 * v)
        add(bell(2093), at + 0.09, 0.12 * v)
    elif typ == "chime":
        for k, m in enumerate([72, 76, 79, 84]):
            add(bell(midi(m), 1.4, 0.45), at + k * 0.08, 0.15 * v)
    elif typ == "thud":
        s = t_(0.5)
        f = 55 + 90 * np.exp(-s / 0.05)
        sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_exp(len(s), 0.15)
        add(sig, at, 0.35 * v)
        add(bell(midi(57), 1.5, 0.5), at, 0.08 * v)
    elif typ == "buzz":
        s = t_(0.38)
        sq = np.sign(np.sin(2 * np.pi * 110 * s)) + np.sign(np.sin(2 * np.pi * 116.5 * s))
        sig = lp_fast(sq, 1800) * np.minimum(1, s / 0.01) * np.minimum(1, (0.38 - s) / 0.05)
        add(sig / (np.abs(sig).max() + 1e-9), at, 0.12 * v)
    elif typ == "riser":
        s = t_(1.0)
        nz = bp_fast(rng.standard_normal(len(s)), 500, 8000)
        f = 300 * 2 ** (2 * s)
        sig = 0.5 * nz / (np.abs(nz).max() + 1e-9) + 0.5 * np.sin(2 * np.pi * np.cumsum(f) / SR)
        add(sig * (s / 1.0) ** 2, at - 0.9, 0.12 * v)

# ------------------------------------------------------------------ voice + mix
voice, vsr = sf.read(D + "/voice.wav")
if voice.ndim > 1:
    voice = voice.mean(axis=1)
# resample 24k -> 48k (linear is fine for 2x upsampling of speech after a gentle lowpass)
x = np.arange(len(voice) * SR // vsr) / SR * vsr
voice48 = np.interp(x, np.arange(len(voice)), voice)
voice48 = lp_fast(voice48, 11000)
v = np.zeros(N)
v[: min(N, len(voice48))] = voice48[:N]
v = v / (np.abs(v).max() + 1e-9) * 0.85

# sidechain duck music under narration
win = int(0.08 * SR)
envv = np.sqrt(np.convolve(v ** 2, np.ones(win) / win, mode="same"))
envv = np.convolve(envv, np.ones(win * 3) / (win * 3), mode="same")
duck = 1 - 0.45 * np.clip(envv / (envv.max() * 0.35 + 1e-9), 0, 1)
fade = np.minimum(1, np.arange(N) / (1.0 * SR)) * np.minimum(1, (N - np.arange(N)) / (2.5 * SR))
mixd = v + music * duck * fade * 0.6 + sfx
peak = np.abs(mixd).max()
mixd = np.tanh(mixd / peak * 1.1) / np.tanh(1.1) * 0.93
sf.write(D + "/final.wav", np.stack([mixd, mixd], axis=1).astype(np.float32), SR, subtype="PCM_16")
rms = lambda a: 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)
print("dur", N / SR, "voice rms", round(rms(v), 1), "music rms", round(rms(music * duck), 1), "sfx rms", round(rms(sfx), 1), "peak in", round(peak, 2))

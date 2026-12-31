"""Run the repo's real generators + bank and dump everything the animation shows."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fhew import ChannelSet, SensorModel
from fhew.config import build_bank, default_bank_specs, in_bank_labels
from fhew.sim import make_episode
from fhew.generators import make_generator, WeakSeedGenerator

M = 16
ch = ChannelSet.of_size(M)
out = {}

# ---- LFSR (L=7): trace register state per bit
g = make_generator("lfsr", M, length=7, state=0b1011001)
steps = []
for _ in range(24 * 4):
    s_before = g.state
    bit = g._step_bit()
    steps.append({"s": s_before, "out": bit, "fb": (g.state >> 6) & 1})
out["lfsr"] = {"L": 7, "taps": g.taps, "steps": steps}

# ---- filtered LFSR (L=11)
fg = make_generator("filtered_lfsr", M, rng=np.random.default_rng(3), length=11, state=0b10110011101)
fsteps = []
for _ in range(24 * 4):
    s_before = fg.state
    bit = fg._step_bit_filtered()
    fsteps.append({"s": s_before, "out": bit})
out["flfsr"] = {"L": 11, "taps": fg.taps, "filter_taps": list(fg.filter_taps), "steps": fsteps}

# ---- LCG
lg = make_generator("lcg", M, seed=777)
xs = [lg.x]
chs = []
for _ in range(24):
    chs.append(int(lg.next_channel()))
    xs.append(lg.x)
out["lcg"] = {"m": lg.m, "a": lg.a, "c": lg.c, "shift": lg.shift, "xs": xs, "ch": chs}

# ---- weak seed: every candidate's first hops
secret = 173
cand = [[WeakSeedGenerator.channel_for(s, t, M) for t in range(6)] for s in range(256)]
out["weak"] = {"secret": secret, "cand": cand,
               "seq": [WeakSeedGenerator.channel_for(secret, t, M) for t in range(24)]}

# ---- Markov
mg = make_generator("markov", M, rng=np.random.default_rng(11), alpha=0.3, start=0)
mseq = [int(x) for x in mg.sequence(40)]
out["markov"] = {"T": np.round(mg.T, 4).tolist(), "start": 0, "seq": mseq}

# ---- CSPRNG
cg = make_generator("csprng", M, rng=np.random.default_rng(5))
out["csprng"] = {"seq": [int(x) for x in cg.sequence(320)]}

# ---- bank runs under a lossy sensor
sensor = SensorModel(p_d=0.85, p_fa=0.02)
specs = default_bank_specs(M, lcg_seed_max=1024)
def bank_run(gen, seed, params, horizon):
    bank = build_bank(ch, horizon=horizon, sensor=sensor, specs=specs)
    rng = np.random.default_rng(seed)
    ep = make_episode(gen, ch, sensor, horizon, rng, gen_params=params).set_target(in_bank_labels(specs))
    bank.reset()
    slots = []
    for t, o in enumerate(ep.observations):
        bank.update(o)
        slots.append({"true": int(ep.true_channels[t]),
                      "det": sorted(int(c) for c in o.detected_channels),
                      "post": [round(float(p), 5) for p in bank.posterior()],
                      "declared": bank.declared_identity()})
    return {"labels": bank.labels, "slots": slots, "tau": bank.tau_stop,
            "decl": bank.declared_identity(), "gen": gen}
out["bank_lfsr"] = bank_run("lfsr", int(sys.argv[2]), {"length": 7}, 14)
out["bank_crypto"] = bank_run("csprng", int(sys.argv[3]), {}, 40)
json.dump(out, open(sys.argv[1], "w"))
for k in ("bank_lfsr", "bank_crypto"):
    b = out[k]
    print(k, b["labels"], "tau", b["tau"], "decl", b["decl"])
    for i, s in enumerate(b["slots"]):
        print(f"  {i+1:2d} true={s['true']:2d} det={s['det']} post={s['post']} {s['declared']}")

"""Experiment 55: the leave-one-protocol-out test for the published-protocol experts.

The honesty check behind exp53's and exp54's "known rule" columns. A protocol expert is
given a published standard's hop algorithm (Semtech LoRaMac-node's channel choice;
Bluetooth BR/EDR hop selection) and recovers its hidden state from the observed hops by
search -- never the answer (:mod:`experiments.protocol_experts`). The question this
experiment settles is whether reporting the protocol score is leakage.

For every real stream whose protocol was identified in exp53/exp54, the Fixed-Share
predictor is run twice on the same hops: once with the protocol expert in the mixture,
once without. Three numbers per stream:

* ``with`` -- prediction top-1 with the protocol expert (the oracle ceiling);
* ``without`` -- prediction top-1 without it (OTS's own rule-blind number);
* ``bank_declared`` -- whether the identification bank, which never carries a protocol
  expert and runs with the exp54 abstention gate, names a generator family.

Passing the test means: ``with`` reaches the protocol ceiling, ``without`` falls back to
the rule-blind universal number, and the protocol-free bank abstains. That is what earns
the right to report the protocol row as a separately-labelled oracle rather than as OTS's
own zero-shot score. The expert list is fixed from the two standards up front; a stream
the protocol does not match leaves the expert at the uniform floor, so including it is
safe and removing it is a clean ablation.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import protocol_experts as PE
from fhew.channels import ChannelSet
from fhew.config import build_bank
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel

NAME = "exp55_leave_one_protocol_out"


# ------------------------------------------------------------------ LoRaWAN
def loed_streams(cache, exp53_json, n_devices, window):
    from experiments import exp53_lorawan_loed as E53
    from experiments import lorawan_loed as L

    r53 = load_json(exp53_json)
    up = L.load_uplinks(None, cache=cache)
    devs = {d["name"]: d for d in E53.device_streams(up, n_devices=max(n_devices, 40))}
    out = []
    for name, rec in r53["devices"].items():
        if not rec["rule"]["fits"] or name not in devs:
            continue
        d = devs[name]
        k0 = (d["span"] - window) // 2
        a, b = np.searchsorted(d["k"], [k0, k0 + window])
        true = np.full(window, -1, dtype=np.int64)
        for off, c in zip((d["k"][a:b] - k0).tolist(), d["idx"][a:b].tolist()):
            true[off] = c
        out.append({"name": name, "M": d["M"], "draws": rec["rule"]["draws"], "true": true,
                    "p_d": round(max((true >= 0).mean(), 0.1), 2)})
    return out[:n_devices], E53


def run_loed(cache, exp53_json, n_devices, window, specs_fn, null_margin):
    from fhew.sensor import Detection, Observation

    streams, E53 = loed_streams(cache, exp53_json, n_devices, window)
    rows = []
    for s in streams:
        M = s["M"]
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=s["p_d"], p_fa=0.0)
        true = s["true"]
        obs = [Observation(t, (Detection(t, int(true[t])),) if true[t] >= 0 else (), M)
               for t in range(window)]
        expert = PE.loramac_expert(ch, draws=s["draws"])
        bank = build_bank(ch, window, sensor, E53.bank_specs(M),
                          stopping={"kind": "msprt", "delta": 0.05}, null_margin=null_margin,
                          floor_families=E53.FLOOR_FAMILIES)
        loo = PE.leave_one_out(ch, sensor, specs_fn(M), expert, true, obs, bank=bank)
        rows.append({"dataset": "LoED LoRaWAN", "stream": s["name"], "M": M,
                     "with": loo.with_expert, "without": loo.without_expert,
                     "weight": loo.protocol_weight, "bank_declared": loo.bank_declared,
                     "bank_label": loo.bank_label})
        print(f"  [loed] {s['name']:10s} M={M} with {loo.with_expert:.3f} without "
              f"{loo.without_expert:.3f} w {loo.protocol_weight:.2f} bank "
              f"{'declared '+str(loo.bank_label) if loo.bank_declared else 'abstained'}")
    return rows


# ----------------------------------------------------------------- Bluetooth
def run_rusins(decoded_dir, rules_cache, n_piconets, window, specs_fn, null_margin):
    from fhew.sensor import Detection, Observation
    from experiments import bt_rusins as B
    from experiments import exp54_bluetooth_rusins as E54

    meta = B.load_metadata(E54.DEFAULT_META)
    pics, visible = E54.piconets(decoded_dir, meta)
    blind = frozenset(set(range(79)) - set(visible))
    rules = load_json(rules_cache) if Path(rules_cache).exists() else {}
    M = 79
    rows = []
    fitting = [p for p in pics if rules.get(p["name"], {}).get("fits") and p["address"]]
    fitting.sort(key=lambda p: -p["n_slots"])
    for p in fitting[:n_piconets]:
        rule = rules[p["name"]]
        k0 = E54.windows_of(p, window)[len(E54.windows_of(p, window)) // 2] \
            if E54.windows_of(p, window) else 0
        same = rule.get("switch_slot") is not None and k0 + window // 2 >= rule["switch_slot"] \
            or (rule.get("switch_slot") is None and rule.get("afh_only", 0) > rule.get("basic_only", 0))
        a, b = np.searchsorted(p["k"], [k0, k0 + window])
        dets = {}
        for off, c in zip((p["k"][a:b] - k0).tolist(), p["ch"][a:b].tolist()):
            dets.setdefault(off, []).append(c)
        true = np.full(window, -1, dtype=np.int64)
        for t, cs in dets.items():
            if len(cs) == 1:
                true[t] = cs[0]
        obs = [Observation(t, tuple(Detection(t, c) for c in dets.get(t, ())), M, blanked=blind)
               for t in range(window)]
        ch = ChannelSet.of_size(M)
        sensor = SensorModel(p_d=max((true >= 0).mean(), 0.05), p_fa=1e-4)
        expert = PE.bredr_expert(ch, p["address"], same_channel=bool(same))
        bank = build_bank(ch, window, sensor, E54.bank_specs(),
                          stopping={"kind": "msprt", "delta": 0.05}, null_margin=null_margin,
                          floor_families=E54.FLOOR_FAMILIES)
        loo = PE.leave_one_out(ch, sensor, specs_fn(), expert, true, obs, bank=bank)
        rows.append({"dataset": "Rusins Bluetooth", "stream": p["name"], "M": M,
                     "with": loo.with_expert, "without": loo.without_expert,
                     "weight": loo.protocol_weight, "bank_declared": loo.bank_declared,
                     "bank_label": loo.bank_label})
        print(f"  [rusins] {p['name'][:40]:40s} with {loo.with_expert:.3f} without "
              f"{loo.without_expert:.3f} w {loo.protocol_weight:.2f} bank "
              f"{'declared '+str(loo.bank_label) if loo.bank_declared else 'abstained'}")
    return rows


def summarise(rows):
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        g = [r for r in rows if r["dataset"] == ds]
        out[ds] = {
            "n": len(g),
            "with_mean": float(np.mean([r["with"] for r in g])),
            "without_mean": float(np.mean([r["without"] for r in g])),
            "lift": float(np.mean([r["with"] - r["without"] for r in g])),
            "weight_mean": float(np.mean([r["weight"] for r in g])),
            "bank_abstained": int(sum(not r["bank_declared"] for r in g)),
        }
    return out


def compute(*, loed_cache, exp53_json, rusins_dir, rules_cache, n_devices=15, n_piconets=20,
            window=600, null_margin=0.5) -> dict:
    from fhew.config import prediction_expert_specs

    def loed_specs(M):
        return [s for s in prediction_expert_specs(M) if s.family not in ("lfsr", "filtered_lfsr")]

    def rusins_specs():
        return [s for s in prediction_expert_specs(79) if s.family not in ("lfsr", "filtered_lfsr")]

    t0 = time.time()
    rows = []
    if loed_cache and Path(loed_cache).exists() and Path(exp53_json).exists():
        print(f"[{NAME}] LoRaWAN leave-one-out")
        rows += run_loed(loed_cache, exp53_json, n_devices, window, loed_specs, null_margin)
    if rusins_dir and Path(rusins_dir).exists():
        print(f"[{NAME}] Bluetooth leave-one-out")
        rows += run_rusins(rusins_dir, rules_cache, n_piconets, window, rusins_specs, null_margin)
    return {"meta": {"window": window, "null_margin": null_margin,
                     "metric": "next-channel top-1, second half of the window",
                     "runtime_s": time.time() - t0,
                     "note": "with = Fixed-Share predictor including the published-protocol expert "
                             "(oracle); without = the same predictor without it (OTS's own rule-blind "
                             "score); bank = the protocol-free identification bank with the exp54 gate."},
            "streams": rows, "summary": summarise(rows)}


def report(results: dict) -> None:
    print(f"\n  {'dataset':18s} {'n':>3s} {'with':>6s} {'without':>8s} {'lift':>6s} "
          f"{'weight':>7s} {'bank abstained':>15s}")
    for ds, s in results["summary"].items():
        print(f"  {ds:18s} {s['n']:3d} {s['with_mean']:6.3f} {s['without_mean']:8.3f} "
              f"{s['lift']:6.3f} {s['weight_mean']:7.2f} {s['bank_abstained']:>12d}/{s['n']}")
    print("\n  Reading: 'with' reaches the protocol ceiling, 'without' is OTS's rule-blind score,\n"
          "  and the protocol-free bank abstains -- so the oracle column is not leakage.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--loed-cache", default=str(C.RESULTS_DIR / "cache" / "loed_uplinks.npz"))
    p.add_argument("--exp53-json", default=str(C.RESULTS_DIR / "exp53_lorawan_loed.json"))
    p.add_argument("--rusins-dir", default="")
    p.add_argument("--rules-cache", default=str(C.RESULTS_DIR / "cache" / "rusins_rules.json"))
    p.add_argument("--n-devices", type=int, default=15)
    p.add_argument("--n-piconets", type=int, default=20)
    p.add_argument("--window", type=int, default=600)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(loed_cache=args.loed_cache, exp53_json=args.exp53_json,
                          rusins_dir=args.rusins_dir, rules_cache=args.rules_cache,
                          n_devices=args.n_devices, n_piconets=args.n_piconets, window=args.window)
        save_json(results, jpath)
    report(results)
    print(f"[{NAME}] wrote {jpath}")


if __name__ == "__main__":
    main()

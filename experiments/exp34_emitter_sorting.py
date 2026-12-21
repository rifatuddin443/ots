"""Experiment 34: Layer-0 emitter sorting -- a graph-attention sorter over Kalman tracks.

``exp27`` ends on an honest failure: a near-always-on coherent decoy that runs a
genuine LFSR embeds a real LFSR in the single observation stream, and at persistence
``p >= 0.7`` it defeats even the none-of-the-above class -- the bank names the decoy's
LFSR when the real emitter is a keyed CSPRNG. The thesis book lists the fix as future
work: sort detections into emitters *before* the bank. :mod:`fhew.sorter` builds it;
this experiment measures it.

* **A -- association quality by scenario.** Three moving emitters; two emitters whose
  bearings cross (the identity-swap case); a towed decoy 4 degrees off the real
  emitter; and the same decoy with a near-identical fingerprint (2 sigma). Methods:
  tracker-only (Kalman + gating on bearing / power), a hand-weighted tracker that also
  gates on the fingerprint, static hierarchical (Ward) clustering, static density
  clustering (DBSCAN, ``eps`` tuned on disjoint seeds), the classical
  multiple-hypothesis tracker (track-oriented MHT with N-scan pruning -- the non-learned
  deinterleaver) and the GAT sorter.
* **B -- where sorting breaks.** Association F1 of the GAT sorter and of the classical
  MHT on the towed-decoy scene as the decoy's hardware fingerprint approaches the real
  emitter's (gap in measurement-noise units), at two bearing offsets.
* **C -- the downstream fix.** The exp27 attack (real CSPRNG + LFSR decoy) against
  decoy persistence: hard false-identification of the *real* emitter with no sorting
  (the single-stream bank of exp27), after tracker-only sorting, after the classical
  MHT, and after GAT sorting (the bank runs per track; the real emitter's track is found from the truth
  for scoring only).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel
from fhew.sim import Episode, run_bank
from fhew.sorter import (ClusteringSorter, DBSCANSorter, MHTSorter, NoSorter, SceneConfig,
                         TrackerOnlySorter,
                         association_metrics, decoy_of, pretrained_gat_sorter,
                         random_emitter, simulate_scene, track_of)

NAME = "exp34_emitter_sorting"
SCENARIOS = ("three_emitters", "crossing_pair", "towed_decoy", "close_fp_decoy")
SCEN_LABELS = {"three_emitters": "3 moving\nemitters", "crossing_pair": "crossing\npair",
               "towed_decoy": "towed decoy\n(4 deg)", "close_fp_decoy": "decoy, close\nfingerprint (2s)"}
METHODS = ("tracker-only", "tracker+fingerprint", "clustering", "DBSCAN", "MHT (classical)",
           "GAT sorter")


def _scene(kind: str, ch: ChannelSet, cfg: SceneConfig, window: int, seed: int, *,
           p_present: float = 1.0, fp_gap: float | None = None, offset: float = 4.0):
    rng = np.random.default_rng(seed)
    M = ch.size
    if kind == "three_emitters":
        ems = [random_emitter(i, make_generator(f, M, rng=rng), rng, cfg)
               for i, f in enumerate(("lfsr", "markov", "csprng"))]
    elif kind == "crossing_pair":
        a = random_emitter(0, make_generator("lfsr", M, rng=rng), rng, cfg)
        b = random_emitter(1, make_generator("markov", M, rng=rng), rng, cfg)
        b.bearing0 = a.bearing0 + 20.0 * rng.choice([-1, 1])
        b.bearing_rate = a.bearing_rate + (a.bearing0 - b.bearing0) / (window / 2)
        b.bearing_accel = a.bearing_accel
        ems = [a, b]
    else:
        real = random_emitter(0, make_generator("csprng", M, rng=rng), rng, cfg)
        gap = 2.0 if kind == "close_fp_decoy" else fp_gap
        dec = decoy_of(real, 99, make_generator("lfsr", M, length=7, rng=rng), rng, cfg,
                       offset_deg=offset, p_present=p_present, fingerprint_gap=gap)
        ems = [real, dec]
    return simulate_scene(ems, ch, cfg, window, rng)


def _summ(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def _identify(stream, scene, ch, cfg, window, seed, *, sorted_stream: bool):
    """Run the conference bank on one stream; return its decision for the real CSPRNG."""
    p_fa = 0.002 if sorted_stream else cfg.p_fa
    sensor = SensorModel(p_d=cfg.p_d, p_fa=p_fa)
    specs = C.default_specs(ch.size)
    bank = C.make_bank(ch, window, sensor, specs)
    true = np.array([tr.get(0, 0) for tr in scene.truth])
    ep = Episode(true_label="csprng", true_channels=true, observations=stream,
                 window=window, channels=ch, p_d=cfg.p_d, p_fa=p_fa, seed=seed,
                 target_label="unknown")
    return run_bank(bank, ep, eval_nexthop=False)


def compute(*, M=C.DEFAULT_M, window=120, n_seeds=30, quick=False, **_) -> dict:
    if quick:
        n_seeds = 6
    ch = ChannelSet.of_size(M)
    cfg = SceneConfig()
    gat = pretrained_gat_sorter(cfg, n_channels=M)
    sorters = {"tracker-only": TrackerOnlySorter(cfg),
               "tracker+fingerprint": TrackerOnlySorter(cfg, use_fingerprint=True, gate=13.28),
               "clustering": ClusteringSorter(cfg), "DBSCAN": DBSCANSorter(cfg),
               "MHT (classical)": MHTSorter(cfg),
               "GAT sorter": gat}

    panelA = {}
    for kind in SCENARIOS:
        scenes = [_scene(kind, ch, cfg, window, 500 + s) for s in range(n_seeds)]
        panelA[kind] = {m: _summ([association_metrics(sc, srt.sort(sc.observations))
                                  for sc in scenes]) for m, srt in sorters.items()}

    gaps = (0.5, 1.0, 2.0, 4.0, 8.0)
    panelB = {}
    for name in ("GAT sorter", "MHT (classical)"):
        for off in (2.0, 4.0):
            rows = []
            for g in gaps:
                ms = [association_metrics(sc, sorters[name].sort(sc.observations)) for sc in
                      (_scene("towed_decoy", ch, cfg, window, 700 + s, fp_gap=g, offset=off)
                       for s in range(n_seeds))]
                rows.append({"gap": g, **_summ(ms)})
            panelB[f"{name}|{off:g}deg"] = rows

    persist = (0.5, 0.7, 0.9, 1.0)
    panelC = {m: [] for m in ("no sorting", "tracker-only", "MHT (classical)", "GAT sorter")}
    for pp in persist:
        hard = {m: [] for m in panelC}
        for s in range(n_seeds):
            sc = _scene("towed_decoy", ch, cfg, window, 900 + s, p_present=pp)
            for m, srt in (("no sorting", NoSorter()), ("tracker-only", sorters["tracker-only"]),
                           ("MHT (classical)", sorters["MHT (classical)"]), ("GAT sorter", gat)):
                res = srt.sort(sc.observations)
                tid = track_of(sc, res, 0)
                if tid is None:
                    hard[m].append(False)
                    continue
                r = _identify(res.streams()[tid], sc, ch, cfg, window, s,
                              sorted_stream=m != "no sorting")
                hard[m].append(C.is_hard_false_id(r))
        for m in panelC:
            panelC[m].append({"p_present": pp, "hard_false_id": float(np.mean(hard[m]))})
    return {"meta": {"M": M, "window": window, "n_seeds": n_seeds, "scene": vars(cfg) | {
                "sector": list(cfg.sector), "cfo_range": list(cfg.cfo_range),
                "rise_range": list(cfg.rise_range), "noise_power": list(cfg.noise_power)},
                     "gat": gat.info},
            "panelA": panelA, "panelB": panelB, "panelC": panelC}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    col = {"tracker-only": style.PALETTE["grey"], "tracker+fingerprint": style.PALETTE["sky"],
           "clustering": style.PALETTE["orange"], "DBSCAN": style.PALETTE["yellow"],
           "GAT sorter": style.PALETTE["vermillion"],
           "MHT (classical)": style.PALETTE["green"],
           "no sorting": style.PALETTE["black"]}
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(17, 4.7),
                                        gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]})
    A = results["panelA"]
    x = np.arange(len(SCENARIOS))
    w = 0.8 / len(METHODS)
    for i, m in enumerate(METHODS):
        f1 = [2 * A[k][m]["purity"] * A[k][m]["completeness"]
              / max(1e-9, A[k][m]["purity"] + A[k][m]["completeness"]) for k in SCENARIOS]
        bars = axA.bar(x + (i - (len(METHODS) - 1) / 2) * w, f1, w, color=col[m], label=m)
        for b, k in zip(bars, SCENARIOS):
            axA.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                     f"{A[k][m]['swaps']:.0f}", ha="center", fontsize=6.5)
    axA.set_xticks(x, [SCEN_LABELS[k] for k in SCENARIOS], fontsize=8.5)
    axA.set_ylim(0, 1.12)
    axA.set_ylabel("association F1 (purity x completeness)\nlabels: identity swaps / emitter")
    axA.set_title("A. Sorting interleaved, crossing and decoy emitters")
    axA.legend(fontsize=7.5, loc="lower left")

    for key, rows in results["panelB"].items():
        name, off = key.split("|")
        g = [r["gap"] for r in rows]
        f1 = [2 * r["purity"] * r["completeness"] / max(1e-9, r["purity"] + r["completeness"])
              for r in rows]
        axB.plot(g, f1, "--" if off.startswith("2") else "-", marker="o", color=col[name],
                 label=f"{name}, offset {off}")
    axB.set_xscale("log")
    axB.set_xticks(g, [f"{v:g}" for v in g])
    axB.minorticks_off()
    axB.set_xlabel("decoy fingerprint gap (x measurement noise)")
    axB.set_ylim(0, 1.05)
    axB.set_ylabel("association F1")
    axB.set_title("B. Learned vs classical vs decoy fingerprint similarity")
    axB.legend(fontsize=7.5, loc="lower right")

    for m, rows in results["panelC"].items():
        axC.plot([r["p_present"] for r in rows], [r["hard_false_id"] for r in rows], "-o",
                 color=col[m], label=m, lw=2)
    axC.set_xlabel("decoy persistence p_present")
    axC.set_ylabel("hard false-ID of the real emitter")
    axC.set_ylim(-0.03, 1.03)
    axC.set_title("C. The exp27 decoy attack, sorted vs unsorted")
    axC.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(n_seeds=args.n_seeds,
                                                              quick=args.quick)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for k, d in results["panelA"].items():
        print(f"  {k:15s} " + "  ".join(
            f"{m}: P={v['purity']:.2f} C={v['completeness']:.2f} sw={v['swaps']:.1f}"
            for m, v in d.items()))
    for key, rows in results["panelB"].items():
        print(f"  gap sweep {key}: " + "  ".join(
            f"{r['gap']:g}:{r['purity']:.2f}/{r['completeness']:.2f}" for r in rows))
    for m, rows in results["panelC"].items():
        print(f"  false-ID {m:13s} " + "  ".join(
            f"p={r['p_present']:g}:{r['hard_false_id']:.2f}" for r in rows))


if __name__ == "__main__":
    main()

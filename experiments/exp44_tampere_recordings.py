"""Experiment 44: OTS on recorded drone control links (Tampere, Zenodo 4264467).

Every other experiment draws its hop sequences from ``fhew.generators``. This one reads
them from the air: ``fhew.recordings`` turns each IQ recording into a slotted stream of
``Observation`` objects, and the bank, the next-channel predictor and the conformal sets
then run on it. ``python -m scripts.extract_hops`` did the extraction; its small
``*.hops.json`` files are in ``data/tampere/hops`` and are all this script reads.

**What is run on each recording**

* ``measured`` -- the detections exactly as extracted, with ``(P_d, P_fa)`` for the
  likelihood taken from detection counts.
* ``light`` / ``contested`` -- the recorded hop *sequence* through a simulated lossy
  sensor. The recordings were made in an anechoic chamber, so the measured stream says
  nothing about misses and ghosts in the field; these two arms do. ``P_fa`` is set per
  slot (0.16 and 0.8 phantoms), as in exp36, so more channels do not mean more noise.
* ``shuffled`` -- the control. The same slots in random order keep which channels are used
  and how often, and destroy the order. Accuracy that survives shuffling is not hop
  prediction. The one-sided permutation p-value compares measured with shuffled.
* ``looped`` -- only when the recording itself shows the cycle closing. The recorded cycle
  is replayed several times. It answers "how well once a few cycles have been heard" and
  is an extrapolation: it assumes the emitter keeps repeating.

**Baselines.** ``same_step`` repeats the last step modulo ``M``, ``ppm`` and ``markov1``
are the training-free predictors of exp23, ``unigram`` guesses the commonest channel.

**Two predictors.** ``ots`` is the default predictor. ``ots_patient`` changes two settings
of its rule search: it hardly ever discards a rule (``prune`` 400 nats, not 18), and it looks
for repeats up to half the stream, not 64 slots. It is an ablation chosen *after* seeing the
Mambo recording, where the default discards the right rule ("same as 37 hops ago") before
the first cycle is over, because "+11" is right often enough to pull far ahead.

**Not scored.** The true generator of a commercial link is not known, so there is no
identification accuracy. The bank's answer is reported, and if it names a deterministic
family that claim is checked against the hops that follow the declaration.

**Reading the intervals.** A recording is one emitter with one hop sequence. Wilson
intervals treat its slots as independent, and the seeds of the lossy arms redraw only the
sensor noise. Neither says how results vary between drones or between sessions.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from experiments.exp23_prediction_baselines import PPM, Markov1
from fhew.channels import ChannelSet
from fhew.config import build_bank, prediction_expert_specs
from fhew.conformal import ConformalChannelPredictor
from fhew.logging_utils import load_json, save_json
from fhew.predict import ChannelPredictor
from fhew.recordings import (
    EMPTY,
    HopRecording,
    find_cycle,
    fit_sensor,
    fold_cycle,
    resense,
)
from fhew.sensor import SensorModel
from fhew.stats import mean_ci, wilson_ci
from fhew.tracker import POWER_OF_TWO_FAMILIES, is_power_of_two, tracker_bank_specs

NAME = "exp44_tampere_recordings"
HOPS_DIR = Path("data/tampere/hops")

#: rule-search settings: (longest repeat, nats behind the best at which a rule is dropped)
DEFAULT_SEARCH = (64, 18.0)
PATIENT_PRUNE = 400.0
WARMUP = 5
#: simulated sensors for the recorded sequence: P_d, expected phantoms per slot
LOSSY = {"light": (0.95, 0.16), "contested": (0.6, 0.8)}


# --------------------------------------------------------------------- set-up
def predictor_specs(M: int, search: tuple[int, float] = DEFAULT_SEARCH):
    """The default prediction experts that exist for ``M`` channels.

    The two register experts expand ``log2 M`` bits per hop, so they cannot be built
    unless ``M`` is a power of two (the same rule as ``tracker_bank_specs``).
    """
    max_lag, prune = search
    specs = prediction_expert_specs(M, max_lag=max_lag)
    for s in specs:
        if s.kind == "rule_search":
            s.options["prune"] = prune
    if not is_power_of_two(M):
        specs = [s for s in specs if s.family not in POWER_OF_TWO_FAMILIES]
    return specs


class Unigram:
    """Most frequently seen channel so far: what occupancy alone can predict."""

    def __init__(self, M: int):
        self.M = M
        self.reset()

    def reset(self):
        self.counts = np.ones(self.M)

    def observe(self, obs):
        if len(obs.detections) == 1:
            self.counts[obs.detections[0].channel] += 1.0

    def predict(self):
        return self.counts / self.counts.sum()


class SameStep:
    """Repeat the last observed step modulo ``M``: the one-line predictor OTS has to beat.

    Added once the first recording showed a constant step. It needs two clean slots in a
    row, and a gap or a ghost leaves it with the last step it trusted.
    """

    def __init__(self, M: int):
        self.M = M
        self.reset()

    def reset(self):
        self.last = self.step = None

    def observe(self, obs):
        c = obs.detections[0].channel if len(obs.detections) == 1 else None
        if c is not None and self.last is not None:
            self.step = (c - self.last) % self.M
        self.last = c

    def predict(self):
        p = np.ones(self.M)
        if self.last is not None and self.step is not None:
            p[(self.last + self.step) % self.M] += self.M
        return p / p.sum()


BASELINES = {"same_step": SameStep, "ppm": PPM, "markov1": Markov1, "unigram": Unigram}


# -------------------------------------------------------------------- scoring
def _top1(p: np.ndarray) -> int:
    return int(np.argsort(p)[::-1][0])


def run_ots(cpred: ConformalChannelPredictor, reference, observations,
            *, warmup: int = WARMUP) -> dict:
    """One pass of the predictor and its conformal set over a stream.

    A slot with no detected hop has no known truth. It is still fed to the predictor (as
    a miss) but never scored: ``predict_over_episode`` would read ``p[-1]``, the last
    channel, for it.
    """
    ref = np.asarray(reference)
    cpred.reset()
    slot, hit1, hit3, loss, covered, size = [], [], [], [], [], []
    for t in range(len(observations) - 1):
        cpred.observe(observations[t])
        S = cpred.prediction_set()
        truth = int(ref[t + 1])
        if truth != EMPTY and t >= warmup:
            p = cpred.predict_next()
            order = np.argsort(p)[::-1]
            slot.append(t + 1)
            hit1.append(truth == order[0])
            hit3.append(truth in order[:3])
            loss.append(-np.log(max(float(p[truth]), 1e-12)))
            covered.append(truth in S)
            size.append(len(S))
        nxt = observations[t + 1].detections
        if len(nxt) == 1:                                # erasure feedback, as in exp20
            cpred.calibrate(nxt[0].channel in S)
    return _summary(slot, hit1, len(observations), top3=hit3, logloss=loss,
                    coverage=covered, set_size=size)


def run_baseline(model, reference, observations, *, warmup: int = WARMUP) -> dict:
    ref = np.asarray(reference)
    model.reset()
    slot, hit = [], []
    for t in range(len(observations) - 1):
        model.observe(observations[t])
        if ref[t + 1] != EMPTY and t >= warmup:
            slot.append(t + 1)
            hit.append(int(ref[t + 1]) == _top1(model.predict()))
    return _summary(slot, hit, len(observations))


def _summary(slot, hit, n_slots: int, **means) -> dict:
    hit = np.asarray(hit, dtype=float)
    late = hit[np.asarray(slot) >= n_slots / 2]
    return {"n": int(hit.size), "top1": float(hit.mean()), "top1_ci": wilson_ci(
                int(hit.sum()), hit.size), "top1_late": float(late.mean()) if late.size
            else float("nan"), "n_late": int(late.size),
            **{k: float(np.mean(v)) for k, v in means.items()},
            "slots": [int(s) for s in slot], "hits": [int(h) for h in hit]}


def _brief(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("slots", "hits")}


def _over_seeds(runs: list[dict]) -> dict:
    keys = [k for k in ("top1", "top1_late", "coverage", "set_size") if k in runs[0]]
    return {k: mean_ci([r[k] for r in runs]) for k in keys}


# ------------------------------------------------------------- identification
def run_identification(observations, reference, channels: ChannelSet,
                       sensor: SensorModel) -> dict:
    """What the bank says, and whether a deterministic claim survives the next hops.

    ``min_clean=3`` is the evidence gate exp36 found necessary beyond 16 channels.
    """
    specs = tracker_bank_specs(channels.size)
    bank = build_bank(channels, len(observations) + 8, sensor, specs, min_clean=3)
    bank.reset()
    after = []
    for t, o in enumerate(observations):
        bank.update(o)
        if bank.declared and t + 1 < len(observations) and reference[t + 1] != EMPTY:
            after.append(int(reference[t + 1]) == _top1(bank.predict()))
    out = bank.output()
    declared = bank.declared_identity() if bank.declared else None
    deterministic = {s.label for s in specs if s.kind != "markov"}
    result = {"declared": declared, "hops": int(bank.tau_stop) if bank.declared else None,
              "posterior": {lab: float(p) for lab, p in zip(out.labels, out.posterior)},
              "top1_after_declaration": float(np.mean(after)) if after else None,
              "scored_after_declaration": len(after), "claim_holds": None}
    if declared in deterministic and after:
        # a broken generator is predicted outright, save for misses and ghosts
        result["claim_holds"] = bool(np.mean(after) >= 0.8)
    return result


# ------------------------------------------------------------------ one recording
def analyse(rec: HopRecording, *, n_seeds: int = 10, n_shuffles: int = 99,
            alpha: float = 0.1, gamma: float = 0.03, loop_slots: int = 300) -> dict:
    ch, M = rec.channels(), rec.M
    ref, obs = rec.reference(), rec.observations()
    n = len(obs)
    sensor = fit_sensor(obs)

    def ots(sens: SensorModel, slots: int, search=DEFAULT_SEARCH):
        return ConformalChannelPredictor(
            ChannelPredictor(ch, sens, specs=predictor_specs(M, search), horizon=slots + 8),
            alpha=alpha, gamma=gamma)

    def patient(slots: int):
        return max(DEFAULT_SEARCH[0], slots // 2), PATIENT_PRUNE

    out = {"name": rec.name, "source": rec.source, "M": M, "occupied": rec.grid.occupied,
           "quality": rec.quality(), "timing": {
               **{k: getattr(rec.timing, k) for k in (
                   "period_s", "on_time_s", "coherence", "jitter_rms_s", "jitter_p95_s",
                   "jitter_max_s", "off_grid_fraction", "resolution_s")},
               "duty": rec.timing.duty},
           "grid": {"spacing_hz": rec.grid.spacing_hz, "uniform": rec.grid.uniform},
           "info": rec.info, "cycle": find_cycle(ref),
           "experts_left_out": sorted(
               {s.label for s in prediction_expert_specs(M)}
               - {s.label for s in predictor_specs(M)}),
           "sensor_fit": sensor.as_dict()}

    # ---- the stream as measured
    default = ots(sensor, n)
    measured = {"ots": run_ots(default, ref, obs),
                "ots_patient": run_ots(ots(sensor, n, patient(n)), ref, obs)}
    for key, model in BASELINES.items():
        measured[key] = run_baseline(model(M), ref, obs)
    out["curves"] = {k: {"slots": v["slots"], "hits": v["hits"]} for k, v in measured.items()}
    out["measured"] = {k: _brief(v) for k, v in measured.items()}
    if out["cycle"]:                       # slots whose hop was already heard one cycle ago
        for k, v in measured.items():
            again = [h for s, h in zip(v["slots"], v["hits"]) if s >= out["cycle"]["period"]]
            out["measured"][k]["top1_repeat"] = float(np.mean(again))
            out["measured"][k]["n_repeat"] = len(again)

    # ---- the control: same slots, order destroyed
    shuffled = []
    for s in range(n_shuffles):
        order = np.random.default_rng(5000 + s).permutation(n)
        shuffled.append(run_ots(default, ref[order], [obs[i] for i in order]))
    sh = np.array([r["top1"] for r in shuffled])
    out["shuffled"] = {**_over_seeds(shuffled), "max_top1": float(sh.max()),
                       "p_value": float((1 + np.sum(sh >= measured["ots"]["top1"]))
                                        / (1 + sh.size))}

    # ---- the recorded sequence through a lossy sensor
    out["lossy"] = {}
    for key, (p_d, phantoms) in LOSSY.items():
        sens = SensorModel(p_d=p_d, p_fa=phantoms / M)
        pred, careful = ots(sens, n), ots(sens, n, patient(n))
        streams = [resense(ref, ch, sens, np.random.default_rng(s)) for s in C.seeds(n_seeds)]
        out["lossy"][key] = {
            "p_d": p_d, "p_fa": phantoms / M,
            "ots": _over_seeds([run_ots(pred, ref, o) for o in streams]),
            "ots_patient": _over_seeds([run_ots(careful, ref, o) for o in streams]),
            **{b: _over_seeds([run_baseline(BASELINES[b](M), ref, o) for o in streams])
               for b in ("same_step", "ppm")}}

    # ---- the cycle replayed, only if the recording shows it repeating
    if out["cycle"]:
        P = out["cycle"]["period"]
        long = np.tile(fold_cycle(ref, P), int(np.ceil(max(loop_slots, 3 * P) / P)))
        out["looped"] = {"slots": int(long.size), "cycles": long.size // P, "sensors": {}}
        for cond, (p_d, phantoms) in LOSSY.items():
            sens = SensorModel(p_d=p_d, p_fa=phantoms / M)
            streams = [resense(long, ch, sens, np.random.default_rng(s))
                       for s in C.seeds(n_seeds)]
            out["looped"]["sensors"][cond] = row = {}
            for key, search in (("ots", DEFAULT_SEARCH), ("ots_patient", patient(long.size))):
                pred = ots(sens, long.size, search)
                runs = [run_ots(pred, long, o) for o in streams]
                row[key] = {**_over_seeds(runs), "late_by_seed": [r["top1_late"] for r in runs]}

    out["identification"] = run_identification(obs, ref, ch, sensor)
    return out


def load_hops(hops_dir: str | Path = HOPS_DIR) -> list[HopRecording]:
    return [HopRecording.load(p) for p in sorted(Path(hops_dir).glob("*.hops.json"))]


def compute(*, n_seeds: int = 10, n_shuffles: int = 99, alpha: float = 0.1,
            gamma: float = 0.03, hops_dir: str | Path = HOPS_DIR, force: bool = False,
            recordings: list[HopRecording] | None = None, jobs: int = 4, **_) -> dict:
    recs = load_hops(hops_dir) if recordings is None else recordings
    meta = {"n_seeds": n_seeds, "n_shuffles": n_shuffles, "alpha": alpha, "gamma": gamma,
            "lossy": {k: list(v) for k, v in LOSSY.items()}, "warmup": WARMUP,
            "dataset": "Zenodo 4264467"}
    if not recs:
        return {"meta": {**meta, "error": f"no *.hops.json files in {hops_dir}; run "
                         "python -m scripts.extract_hops first"}, "recordings": [],
                "skipped": []}
    skipped = [{"name": r.name, "problems": r.problems()} for r in recs
               if r.problems() and not force]
    recs = [r for r in recs if force or not r.problems()]
    run = partial(analyse, n_seeds=n_seeds, n_shuffles=n_shuffles, alpha=alpha, gamma=gamma)
    if jobs > 1 and len(recs) > 1:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(run, recs))
    else:
        done = [run(r) for r in recs]
    return {"meta": meta, "recordings": [{**d, "problems": r.problems()}
                                         for d, r in zip(done, recs)], "skipped": skipped}


# ----------------------------------------------------------------------- figure
def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    recs = results["recordings"]
    if not recs:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, results["meta"].get("error", "no usable recording"),
                ha="center", va="center", wrap=True)
        ax.axis("off")
        return style.save(fig, path)

    P = style.PALETTE
    methods = (("ots", "OTS", P["blue"]), ("same_step", "same step again", P["orange"]),
               ("ppm", "PPM", P["green"]))
    panels = [("measured", "As recorded")] + [
        (k, f"{k.capitalize()} sensor (simulated)\n$P_d$ = {p_d:g}, {ph:g} phantoms per slot")
        for k, (p_d, ph) in results["meta"]["lossy"].items()]
    names = [f"{r['name']}\nM = {r['M']}, {r['quality']['hops_detected']} hops"
             + ("\n(synthetic)" if r["source"] == "synthetic" else "") for r in recs]
    y = np.arange(len(recs))[::-1].astype(float)
    h = 0.24
    height = 1.7 + 0.8 * len(recs)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels) + 1.2, height),
                             sharey=True)
    for ax, (cond, title) in zip(axes, panels):
        for j, (key, label, color) in enumerate(methods):
            at = y + (1 - j) * (h + 0.03)
            cells = [r["measured"][key] if cond == "measured" else r["lossy"][cond][key]["top1"]
                     for r in recs]
            mean = np.array([c["top1"] if cond == "measured" else c["mean"] for c in cells])
            right = mean.copy()
            if cond != "measured":                       # spread over sensor-noise seeds
                lo, hi = np.array([c["ci"] for c in cells]).T
                ax.errorbar(mean, at, xerr=[mean - lo, hi - mean], fmt="none", ecolor="#555555",
                            elinewidth=1, zorder=3)
                right = hi
            ax.barh(at, mean, height=h, color=color, label=label, zorder=2)
            for x, x_text, yy in zip(mean, right, at):
                ax.annotate(f"{x:.2f}", (x_text, yy), xytext=(4, 0), va="center", fontsize=9,
                            textcoords="offset points", color="#333333", zorder=6,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        if cond == "measured":
            for k, (yy, r) in enumerate(zip(y, recs)):
                ax.plot([r["shuffled"]["max_top1"]] * 2, [yy - 0.42, yy + 0.42], color="#333333",
                        lw=1.2, ls=":", zorder=4, label="OTS, shuffled hops (max)" if k == 0
                        else None)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("next-channel top-1")
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, names)
    axes[0].set_ylim(-0.55, len(recs) - 0.45)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05 / height), ncols=4,
               fontsize=10)
    return style.save(fig, path)


# ------------------------------------------------------------------------- text
def report(results: dict) -> str:
    """The same numbers as a plain-text table."""
    lines = []
    if results["meta"].get("error"):
        lines.append(results["meta"]["error"])
    for r in results["recordings"]:
        t, m, q = r["timing"], r["measured"], r["quality"]
        flag = "  [SYNTHETIC]" if r["source"] == "synthetic" else ""
        lines += [
            f"{r['name']}{flag}",
            f"  front end   M={r['M']} ({r['occupied']} used, spacing "
            f"{r['grid']['spacing_hz'] / 1e6:.3f} MHz{'' if r['grid']['uniform'] else ', uneven'})"
            f"  slot {1e3 * t['period_s']:.3f} ms, burst {1e3 * t['on_time_s']:.3f} ms",
            f"              {q['hops_detected']} hops in {q['n_slots']} slots "
            f"({q['empty_fraction']:.1%} empty, {q['multi_channel_fraction']:.1%} with a second "
            f"channel)  jitter rms {1e6 * t['jitter_rms_s']:.0f} us, "
            f"max {1e6 * t['jitter_max_s']:.0f} us",
            "  cycle       " + (f"repeats every {r['cycle']['period']} slots "
                                f"({r['cycle']['matches']}/{r['cycle']['compared']} agree)"
                                if r["cycle"] else "no repeat long enough to confirm"),
            "  top-1       " + "  ".join(
                f"{k} {v['top1']:.3f} (2nd half {v['top1_late']:.3f})" for k, v in m.items()),
            *(["  after cycle " + "  ".join(f"{k} {v['top1_repeat']:.3f}" for k, v in m.items())
               + f"   ({m['ots']['n_repeat']} slots)"] if r["cycle"] else []),
            f"              chance {1 / r['M']:.3f}   shuffled {r['shuffled']['top1']['mean']:.3f}"
            f" (max {r['shuffled']['max_top1']:.3f}), p = {r['shuffled']['p_value']:.3f}",
            f"  conformal   coverage {m['ots']['coverage']:.3f} (target "
            f"{1 - results['meta']['alpha']:.2f}), mean set {m['ots']['set_size']:.1f} channels",
        ]
        for k, v in r["lossy"].items():
            o = v["ots"]
            lines.append(f"  {k:11s} P_d={v['p_d']:.2f} P_fa={v['p_fa']:.4f}: top-1 " + "  ".join(
                f"{b} {v[b]['top1']['mean']:.3f}"
                for b in ("ots", "ots_patient", "same_step", "ppm"))
                + f"   (ots 2nd half {o['top1_late']['mean']:.3f}, coverage "
                f"{o['coverage']['mean']:.3f}, set {o['set_size']['mean']:.1f})")
        if "looped" in r:
            lo = r["looped"]
            lines.append(f"  looped      {lo['cycles']} cycles, 2nd-half top-1: " + "; ".join(
                f"{cond} " + ", ".join(f"{k} {v['top1_late']['mean']:.3f}"
                                       for k, v in row.items())
                for cond, row in lo["sensors"].items()))
        d = r["identification"]
        top = max(d["posterior"], key=d["posterior"].get)
        lines.append("  bank        " + (
            f"declares '{d['declared']}' after {d['hops']} hops" if d["declared"] else
            f"no declaration; leading '{top}' at {d['posterior'][top]:.2f}") + (
            "" if d["claim_holds"] is None else
            f"; top-1 afterwards {d['top1_after_declaration']:.2f}, claim "
            + ("holds" if d["claim_holds"] else "REFUTED")))
        if r["experts_left_out"]:
            lines.append(f"  left out    {', '.join(r['experts_left_out'])} "
                         "(need a power-of-two M)")
        if r["problems"]:
            lines.append("  FORCED      " + "; ".join(r["problems"]))
        lines.append("")
    for s in results["skipped"]:
        lines.append(f"skipped {s['name']}: " + "; ".join(s["problems"]))
    return "\n".join(lines).rstrip()


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="OTS on recorded drone control links.")
    p.add_argument("--hops-dir", type=Path, default=HOPS_DIR)
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--jobs", type=int, default=4, help="recordings run at the same time")
    p.add_argument("--force", action="store_true",
                   help="also run recordings the front end judged unusable")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(
        n_seeds=args.n_seeds, hops_dir=args.hops_dir, force=args.force, jobs=args.jobs)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(report(results))
    print(f"[{NAME}] wrote {jpath} and {fig}")


if __name__ == "__main__":
    main()

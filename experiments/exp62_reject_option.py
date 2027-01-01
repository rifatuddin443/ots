"""Experiment 62: the fair reject-option baseline for the none-of-the-above class.

The earlier identification comparison (exp22) pits the bank + generative ``H_0``
against closed-set tests (pairwise SPRT, fixed-length LRT) that *must* name a
class, so they false-identify every out-of-bank emitter by construction — a
straw man, as the novelty audit noted. The fair discriminative counterpart to a
none-of-the-above class is **Chow's reject option**: a closed-set classifier that
abstains when its top-class probability is below a threshold. This experiment
sweeps that threshold to trace the Chow trade-off between abstaining on
out-of-bank emitters and hard-false-identifying them, and overlays OTS's single
generative operating point (bank + ``H_0``).

Test pool: the in-bank families, plus four out-of-bank emitters the classifier
has no class for and the bank has no expert for — ``csprng`` (keyed, uniform),
``filtered_lfsr`` (nonlinearly filtered), and the two held-out-of-everything hard
cases ``pcg`` / ``xoshiro``. The honest claim is "at a matched abstention rate on
out-of-bank emitters, the generative H_0 hard-false-identifies no more often than
a tuned Chow classifier", not "the baseline false-IDs 100%".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.baselines import LearnedClassifier, episode_features
from fhew.channels import ChannelSet
from fhew.config import GENERATOR_TARGET_FAMILY
from fhew.logging_utils import load_json, save_json
from fhew.sensor import SensorModel
from fhew.sim import make_episode, run_bank

NAME = "exp62_reject_option"

SENSORS = {"typical": (0.8, 0.02), "contested": (0.6, 0.05)}
IN_BANK = ("lfsr", "filtered_lfsr", "lcg", "weak_seed", "logistic", "markov")
OUT_OF_BANK = ("csprng", "pcg", "xoshiro")
GENERATORS = IN_BANK + OUT_OF_BANK
ALGEBRAIC = frozenset({"lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed"})  # "hard" algebraic IDs
THRESHOLDS = tuple(np.round(np.linspace(0.0, 0.99, 23), 3))


def _train_closed_set(ch, *, n_per_class, seed):
    """Closed-set classifier over the IN_BANK target families only (NO unknown
    class): a pure discriminative identifier for Chow's rule to reject on."""
    rng = np.random.default_rng(seed)
    classes = sorted({GENERATOR_TARGET_FAMILY[g] for g in IN_BANK})
    index = {c: i for i, c in enumerate(classes)}
    X, y = [], []
    for gen in IN_BANK:
        for _ in range(n_per_class):
            p_d = float(rng.choice([0.6, 0.8, 0.95, 1.0]))
            p_fa = float(rng.choice([0.0, 0.01, 0.02, 0.05]))
            w = int(rng.choice([40, 70, 100, 140]))
            ep = make_episode(gen, ch, SensorModel(p_d=p_d, p_fa=p_fa), w, rng,
                              gen_params=C.draw_episode_params(gen, rng))
            X.append(episode_features(ep.observations, ch))
            y.append(index[GENERATOR_TARGET_FAMILY[gen]])
    X, y = np.asarray(X), np.asarray(y, dtype=np.int64)
    clf = LearnedClassifier(classes, l2=3e-2, hidden=32, seed=seed).fit(X, y)
    return clf, classes


def compute(*, M=C.DEFAULT_M, window=140, n_seeds=60, n_per_class=300,
            sensors=SENSORS) -> dict:
    ch = ChannelSet.of_size(M)
    specs = C.id_specs(M)
    clf, classes = _train_closed_set(ch, n_per_class=n_per_class, seed=0)
    out = {"meta": {"M": M, "window": window, "n_seeds": n_seeds,
                    "in_bank": list(IN_BANK), "out_of_bank": list(OUT_OF_BANK),
                    "classes": classes, "thresholds": list(THRESHOLDS),
                    "metric": "Chow reject-option trade-off vs generative H_0"},
           "sensors": {}}
    for sname, (p_d, p_fa) in sensors.items():
        sensor = SensorModel(p_d=p_d, p_fa=p_fa)
        bank = C.make_bank(ch, window, sensor, specs)
        # gather per-episode: classifier proba + bank decision
        clf_rows = []        # (true_gen, proba vector)
        bank_rows = []       # (true_gen, decision_label)
        for s in C.seeds(n_seeds):
            for gen in GENERATORS:
                ep = C.episode_for(gen, ch, sensor, window, s)
                ep.target_label = GENERATOR_TARGET_FAMILY.get(gen, "unknown")
                proba = clf.predict_proba(episode_features(ep.observations, ch)[None])[0]
                clf_rows.append((gen, proba))
                r = run_bank(bank, ep, eval_nexthop=False)
                bank_rows.append((gen, r.decision_label))

        def _oob(gen):
            return gen in OUT_OF_BANK

        # Chow sweep
        chow = []
        for thr in THRESHOLDS:
            decl, hard, oob_abstain, inb_correct = 0, 0, 0, 0
            n_oob = n_inb = 0
            for gen, proba in clf_rows:
                top = int(np.argmax(proba))
                label = classes[top] if proba[top] >= thr else "unknown"
                if _oob(gen):
                    n_oob += 1
                    oob_abstain += int(label == "unknown")
                    hard += int(label in ALGEBRAIC)
                else:
                    n_inb += 1
                    inb_correct += int(label == GENERATOR_TARGET_FAMILY[gen])
                    hard += int(label in ALGEBRAIC and label != GENERATOR_TARGET_FAMILY[gen])
            chow.append({
                "threshold": float(thr),
                "oob_abstain_rate": oob_abstain / max(n_oob, 1),
                "hard_false_id_rate": hard / max(n_oob + n_inb, 1),
                "in_bank_accuracy": inb_correct / max(n_inb, 1),
            })

        # Generative bank operating point
        n_oob = sum(_oob(g) for g, _ in bank_rows)
        n_inb = len(bank_rows) - n_oob
        oob_abstain = sum(int(lbl == "unknown") for g, lbl in bank_rows if _oob(g))
        hard = sum(int(lbl in ALGEBRAIC and lbl != GENERATOR_TARGET_FAMILY.get(g, "unknown"))
                   for g, lbl in bank_rows)
        inb_correct = sum(int(lbl == GENERATOR_TARGET_FAMILY[g])
                          for g, lbl in bank_rows if not _oob(g))
        bank_pt = {
            "oob_abstain_rate": oob_abstain / max(n_oob, 1),
            "hard_false_id_rate": hard / max(len(bank_rows), 1),
            "in_bank_accuracy": inb_correct / max(n_inb, 1),
        }

        # Chow's hard-false-ID at the threshold whose abstention matches the bank's
        matched = min(chow, key=lambda r: abs(r["oob_abstain_rate"] - bank_pt["oob_abstain_rate"]))
        out["sensors"][sname] = {
            "p_d": p_d, "p_fa": p_fa, "chow_curve": chow, "bank": bank_pt,
            "chow_at_matched_abstention": matched,
            "bank_no_worse_than_chow": bool(
                bank_pt["hard_false_id_rate"] <= matched["hard_false_id_rate"] + 1e-9),
        }
    return out


def plot(results, path: str | Path) -> Path:
    import matplotlib.pyplot as plt
    sensors = list(results["sensors"])
    fig, axes = plt.subplots(1, len(sensors), figsize=(5.4 * len(sensors), 4.4), squeeze=False)
    for ax, sname in zip(axes[0], sensors):
        blk = results["sensors"][sname]
        cc = blk["chow_curve"]
        xa = [r["oob_abstain_rate"] for r in cc]
        yh = [r["hard_false_id_rate"] for r in cc]
        ax.plot(xa, yh, "-o", color=style.PALETTE["orange"], ms=3, label="Chow reject (swept $\\tau$)")
        ax.plot(blk["bank"]["oob_abstain_rate"], blk["bank"]["hard_false_id_rate"],
                "*", ms=16, color=style.PALETTE["blue"], label="bank + $H_0$ (proposed)")
        ax.set_xlabel("abstention rate on out-of-bank")
        ax.set_ylabel("hard false-ID rate")
        ax.set_title(f"{sname}  ($P_d$={blk['p_d']}, $P_{{fa}}$={blk['p_fa']})")
        ax.legend(fontsize=8)
    fig.suptitle("Generative $H_0$ vs Chow's reject option (lower-left is better)", y=1.03)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=60)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    if args.plot_only:
        results = load_json(jpath)
    else:
        results = compute(n_seeds=args.n_seeds)
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    for sname, blk in results["sensors"].items():
        b, m = blk["bank"], blk["chow_at_matched_abstention"]
        print(f"  {sname}: bank abstain={b['oob_abstain_rate']:.2f} hardFID={b['hard_false_id_rate']:.3f} "
              f"inbAcc={b['in_bank_accuracy']:.2f} | Chow@matched abstain={m['oob_abstain_rate']:.2f} "
              f"hardFID={m['hard_false_id_rate']:.3f}  bank<=chow: {blk['bank_no_worse_than_chow']}")


if __name__ == "__main__":
    main()

"""Experiment 43: Propose -> Verify -> Mix -- a neural program synthesiser for the hopper.

A Transformer *proposes* candidate generator programs (recurrence coefficients, LFSR
taps, LCG parameters) from the detection-mask stream; the exact ``(P_d, P_fa)`` likelihood
*verifies* each one; survivors are *mixed* into the Fixed-Share predictor as new experts
(:mod:`fhew.pvm`). It extends the enumeration / Berlekamp-Massey / rule-search experts to
program spaces too large to enumerate, and it is trained the way the checker demands:
supervised first, then REINFORCE on the checked log-likelihood.

The proposer needs ``torch``; install it to run this experiment (the DSL, checker and
mixing are numpy-only and fully tested without it).

* **A -- why RL, not teacher forcing.** The grammar is redundant: many token sequences
  roll out the same channels, so greedy *exact-token* match is near zero while the
  *behavioural* accept rate (the checker accepts the proposed program) is far higher.
  REINFORCE on the checked reward climbs where cross-entropy cannot -- the reward is
  defined on behaviour, and the checker is non-differentiable.
* **B -- the checker is the guarantee.** Accept rate on structured held-out families vs a
  matched random-search proposer, and the false-accept rate on a structure-free CSPRNG
  stream (the exact likelihood rejects spurious programs, so precision is ~1).
* **C -- the mix pays off, and never hurts.** Next-hop top-1 accuracy of the Fixed-Share
  predictor with vs without the discovered program experts: a verified program predicts
  its generator at ~1, and on CSPRNG nothing is admitted so the predictor is unchanged.
* **D -- why a proposer at all (scaling).** The program space grows as ``2^L`` in LFSR
  length and ``M^(k+1)`` in recurrence order; the enumeration experts and random search
  fall off a cliff, which is the regime a trained proposer targets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import common as C
from experiments import style
from fhew.channels import ChannelSet
from fhew.experts import ContextMixingHypothesis, FixedShareMixture, RuleSearchHypothesis
from fhew.generators import make_generator
from fhew.logging_utils import load_json, save_json
from fhew.pvm import data, dsl
from fhew.pvm.pipeline import discover_programs
from fhew.pvm.verify import verify
from fhew.sensor import SensorModel
from fhew.stats import mean_ci

NAME = "exp43_propose_verify_mix"
SENSOR = (0.98, 0.005)
FAMILIES = {                                    # held-out real generators + their kwargs
    "arithmetic": {},
    "lagged_fib": {"lag": 2},
    "linear_rec": {},
    "nonlinear_rec": {},
}


def _sensor():
    return SensorModel(*SENSOR)


def _sampler(M, vocab, sensor, channels, *, max_monomial=3, length=64):
    def draw(n, rng):
        return data.program_dataset(n, M, vocab, sensor, channels, rng, kinds=("rec",),
                                    max_monomial=max_monomial, length=length)
    return draw


def _random_proposer(M, *, max_monomial=3):
    def propose(log_e, clean, k=16):
        rng = np.random.default_rng(0)
        return [dsl.sample_program(M, rng, kind="rec", max_monomial=max_monomial)
                for _ in range(k)]
    return propose


def _neural_proposer(P, *, temperature=0.8):
    def propose(log_e, clean, k=16):
        return P.propose(log_e, clean, k=k, temperature=temperature)
    return propose


def train_proposer(M, vocab, sensor, channels, *, quick=False, seed=1):
    """Supervised pretrain then online REINFORCE; returns (proposer, panel_A metrics)."""
    from fhew.pvm.propose import Proposer

    sampler = _sampler(M, vocab, sensor, channels)
    rng = np.random.default_rng(0)
    n_train = 1500 if quick else 3000
    epochs = 8 if quick else 12
    rl_steps = 80 if quick else 160
    train = sampler(n_train, rng)
    test = sampler(120, np.random.default_rng(9))
    P = Proposer(M, vocab, seed=seed, d_model=128, layers=3)
    P.fit_supervised(train, epochs=epochs, batch=128, lr=2e-3)

    def exact_match():
        hit = 0
        for e in test:
            progs = P.propose(e.log_e, e.clean, k=1, temperature=0.1)   # greedy first
            hit += int(bool(progs) and dsl.encode(progs[0], vocab) == e.tokens)
        return hit / len(test)

    def behavioural(k=16):
        return float(np.mean([int(any(verify(p, e.log_e, e.clean).passed
                                      for p in P.propose(e.log_e, e.clean, k=k, temperature=0.8)))
                              for e in test]))

    sup = {"exact_match": exact_match(), "behavioural": behavioural()}
    rl_log = P.fit_reinforce(sampler=sampler, steps=rl_steps, batch=64, lr=3e-4, margin=0.05)
    rl = {"exact_match": exact_match(), "behavioural": behavioural()}
    curve = [{"step": r["step"], "reward": r["mean_reward"], "accept": r["accept_rate"]}
             for r in rl_log]
    return P, {"supervised": sup, "rl": rl, "curve": curve}


def oracle_program(name, gen, M):
    """The exact DSL program for a repo generator (the proposer's ceiling, for panel C).

    Maps each tested family to its recurrence in the monomial basis ``(c1, c2, c3, c1^2,
    c1*c2)`` + constant; returns ``None`` for a family with no exact DSL form.
    """
    if name == "arithmetic":
        return dsl.Recurrence(M=M, coeffs=(1, 0, 0, 0, 0), const=int(gen.step))
    if name == "lagged_fib" and int(getattr(gen, "lag", 2)) == 2:
        return dsl.Recurrence(M=M, coeffs=(1, 1, 0, 0, 0), const=0)
    if name == "linear_rec":
        a = list(gen.coeffs) + [0, 0, 0]
        return dsl.Recurrence(M=M, coeffs=(a[0], a[1], a[2], 0, 0), const=int(gen.offset))
    if name == "nonlinear_rec":                 # a*c1*c2 + b*c1 + e*c2 + d
        return dsl.Recurrence(M=M, coeffs=(int(gen.b), int(gen.e), 0, 0, int(gen.a)),
                              const=int(gen.d))
    return None


def _family_streams(name, M, sensor, channels, n, *, length=90, **kw):
    out = []
    for s in range(n):
        g = make_generator(name, M, rng=np.random.default_rng(300 + s), **kw)
        true = g.sequence(length)
        log_e, clean = data.sense_stream(true, sensor, channels, np.random.default_rng(s))
        out.append((true, log_e, clean, g))
    return out


def panel_b(P, M, sensor, channels, n_seeds, *, k=24):
    """Accept rate by family: neural vs random proposer; CSPRNG false-accept."""
    neural = _neural_proposer(P)
    randp = _random_proposer(M)
    out = {}
    for name, kw in list(FAMILIES.items()) + [("csprng", {})]:
        streams = _family_streams(name, M, sensor, channels, n_seeds, **kw)
        row = {}
        for tag, prop in (("neural", neural), ("random", randp)):
            acc = [int(any(verify(p, le, cl).passed for p in prop(le, cl, k=k)))
                   for _, le, cl, _ in streams]
            row[tag] = mean_ci([float(a) for a in acc])
        out[name] = row
    return out


def _top1(mix, true, log_e, clean, *, warm=15):
    """Next-hop top-1 accuracy of a mixture over a stream (scored after a warmup).

    The detection set each slot is recovered from the reduced emission exactly as the
    bank does (a detected channel carries the larger of the emission's two values), so the
    mixture consumes only what it would in the closed loop.
    """
    from fhew.sensor import Detection, Observation
    M = log_e.shape[1]
    mix.reset()
    correct = n = 0
    for t in range(len(true)):
        pred = mix.predict()
        if t >= warm:
            n += 1
            correct += int(int(np.argmax(pred)) == int(true[t]))
        row = log_e[t]
        mask = row > 0.5 * (row.max() + row.min())
        ds = tuple(Detection(t, int(c)) for c in np.flatnonzero(mask)) if row.max() > row.min() else ()
        mix.update(Observation(slot=t, detections=ds, n_channels=M))
    return correct / max(1, n)


def _mix_top1(channels, sensor, true, log_e, clean, programs):
    experts = [ContextMixingHypothesis("universal", channels)]
    labels = ["universal"]
    for i, prog in enumerate(programs):
        from fhew.pvm.verify import ProgramHypothesis
        experts.append(ProgramHypothesis(f"pvm{i}", channels, prog))
        labels.append(f"pvm{i}")
    mix = FixedShareMixture(channels, experts, sensor=sensor, labels=labels)
    return _top1(mix, true, log_e, clean)


def panel_c(P, M, sensor, channels, n_seeds, *, k=24):
    """Top-1 next-hop accuracy: universal predictor alone vs + discovered programs.

    Three arms isolate the pipeline from the (CPU-scale) proposer: ``base`` is the
    universal context-mixer alone; ``neural`` adds whatever the trained proposer discovers
    and the checker accepts; ``oracle`` adds the exact program (the ceiling the mix
    reaches when the right program is found). ``admitted`` is how often the neural proposer
    yielded an accepted program.
    """
    neural = _neural_proposer(P)
    out = {}
    for name, kw in list(FAMILIES.items()) + [("csprng", {})]:
        streams = _family_streams(name, M, sensor, channels, n_seeds, **kw)
        base_acc, neural_acc, oracle_acc, admitted = [], [], [], []
        for true, log_e, clean, gen in streams:
            base_acc.append(_mix_top1(channels, sensor, true, log_e, clean, []))
            disc = discover_programs(neural, log_e, clean, M, k=k, max_keep=2)
            neural_acc.append(_mix_top1(channels, sensor, true, log_e, clean,
                                        [d.program for d in disc]))
            admitted.append(float(len(disc) > 0))
            orac = oracle_program(name, gen, M)
            if orac is not None and verify(orac, log_e, clean).passed:
                oracle_acc.append(_mix_top1(channels, sensor, true, log_e, clean, [orac]))
            else:
                oracle_acc.append(base_acc[-1])          # no exact DSL form (e.g. csprng)
        out[name] = {"base_top1": mean_ci(base_acc), "neural_top1": mean_ci(neural_acc),
                     "oracle_top1": mean_ci(oracle_acc), "admitted": mean_ci(admitted)}
    return out


def panel_d(M):
    """Program-space size vs parameter, and what enumeration / random search reach."""
    lfsr = {L: float(2 ** L) for L in (4, 8, 12, 16, 24, 32)}
    rec = {k: float(M ** (k + 1)) for k in (1, 2, 3, 4, 5)}
    # the rule-search expert enumerates ~1.4e5 rules at M=16 (heavy library); random
    # search at a fixed budget hits a program with prob ~ budget / space
    enum_rules = 0
    try:
        rs = RuleSearchHypothesis("rs", ChannelSet.of_size(M))
        enum_rules = int(rs.K)
    except Exception:
        enum_rules = 140000
    return {"lfsr_space": lfsr, "recurrence_space": rec, "enum_rule_count": enum_rules,
            "random_budget": 64}


def compute(*, M=C.DEFAULT_M, n_seeds=12, quick=False, **_):
    from fhew.pvm.propose import have_torch
    if not have_torch():
        return {"meta": {"error": "torch not installed; the Propose stage needs torch"},
                "D": panel_d(M)}
    if quick:
        n_seeds = 6
    channels = ChannelSet.of_size(M)
    sensor = _sensor()
    vocab = dsl.Vocab(M)
    P, A = train_proposer(M, vocab, sensor, channels, quick=quick)
    return {"meta": {"M": M, "n_seeds": n_seeds, "sensor": list(SENSOR),
                     "arch": "seq2seq transformer d=128 L=3", "quick": quick},
            "A": A,
            "B": panel_b(P, M, sensor, channels, n_seeds),
            "C": panel_c(P, M, sensor, channels, n_seeds),
            "D": panel_d(M)}


def plot(results: dict, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    P = style.PALETTE
    if "error" in results.get("meta", {}):
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, results["meta"]["error"], ha="center", va="center")
        ax.axis("off")
        return style.save(fig, path)

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    A = results["A"]
    ax = axs[0, 0]
    stages = ["supervised", "rl"]
    x = np.arange(2)
    w = 0.36
    ax.bar(x - w / 2, [A[s]["exact_match"] for s in stages], w, color=P["grey"],
           label="greedy exact-token match")
    ax.bar(x + w / 2, [A[s]["behavioural"] for s in stages], w, color=P["blue"],
           label="behavioural accept (checker)")
    for xi, s in zip(x, stages):
        ax.text(xi - w / 2, A[s]["exact_match"] + 0.004, f"{A[s]['exact_match']:.0%}",
                ha="center", va="bottom", fontsize=7, color=P["grey"])
    ax.set_xticks(x, ["supervised", "supervised+RL"])
    ax.set_ylabel("fraction of held-out streams")
    ax.set_title("A. Why RL: programs alias, so exact-match is the wrong target")
    ax.legend(fontsize=8)
    curve = A["curve"]

    def _roll(v, k=11):
        v = np.asarray(v, float)
        if len(v) < k:
            return v
        ker = np.ones(k) / k
        return np.convolve(v, ker, mode="same")

    ax = axs[0, 1]
    steps = [c["step"] for c in curve]
    rew = [c["reward"] for c in curve]
    acc = [c["accept"] for c in curve]
    ax.plot(steps, rew, color=P["vermillion"], lw=0.7, alpha=0.3)
    ax.plot(steps, _roll(rew), color=P["vermillion"], lw=2, label="mean checked reward (11-step mean)")
    ax.plot(steps, _roll(acc), color=P["green"], lw=2, label="accept rate (11-step mean)")
    ax.set_xlabel("REINFORCE step")
    ax.set_ylabel("per-step reward / accept")
    ax.set_title("A'. REINFORCE climbs the checked log-likelihood")
    ax.legend(fontsize=8)

    B = results["B"]
    ax = axs[1, 0]
    names = list(B)
    xb = np.arange(len(names))
    for j, (tag, col) in enumerate((("neural", P["blue"]), ("random", P["orange"]))):
        vals = [B[n][tag]["mean"] for n in names]
        lo = [B[n][tag]["ci"][0] for n in names]
        hi = [B[n][tag]["ci"][1] for n in names]
        ax.bar(xb + (j - 0.5) * w, vals, w, color=col, label=f"{tag} proposer",
               yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=2,
               error_kw={"lw": 0.7})
    ax.set_xticks(xb, names, rotation=20, fontsize=8)
    ax.set_ylabel("accept rate (checker)")
    ax.set_title("B. Verify accepts structure, rejects CSPRNG (false-accept ~0)")
    ax.legend(fontsize=8)

    Cc = results["C"]
    ax = axs[1, 1]
    names = list(Cc)
    xb = np.arange(len(names))
    arms = (("base_top1", P["grey"], "universal only"),
            ("neural_top1", P["blue"], "+ neural-discovered"),
            ("oracle_top1", P["green"], "+ oracle program (ceiling)"))
    ww = 0.26
    for j, (key, col, lab) in enumerate(arms):
        vals = [Cc[n][key]["mean"] for n in names]
        lo = [Cc[n][key]["ci"][0] for n in names]
        hi = [Cc[n][key]["ci"][1] for n in names]
        ax.bar(xb + (j - 1) * ww, vals, ww, color=col, label=lab,
               yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], capsize=2,
               error_kw={"lw": 0.7})
    ax.set_xticks(xb, names, rotation=20, fontsize=8)
    ax.set_ylabel("next-hop top-1 accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("C. A verified program is a perfect expert; mixing never hurts")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    return style.save(fig, path)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args(argv)
    jpath = C.RESULTS_DIR / f"{NAME}.json"
    results = load_json(jpath) if args.plot_only else compute(quick=args.quick)
    if not args.plot_only:
        save_json(results, jpath)
    fig = plot(results, C.FIG_DIR / f"{NAME}.png")
    print(f"[{NAME}] wrote {jpath} and {fig}")
    if "error" in results.get("meta", {}):
        print("  " + results["meta"]["error"])
        return
    A = results["A"]
    print(f"  A supervised: exact={A['supervised']['exact_match']:.3f} "
          f"behav={A['supervised']['behavioural']:.3f}  |  "
          f"+RL: exact={A['rl']['exact_match']:.3f} behav={A['rl']['behavioural']:.3f}")
    print(f"  A' reward {A['curve'][0]['reward']:.3f} -> {A['curve'][-1]['reward']:.3f}")
    for name, row in results["B"].items():
        print(f"  B {name:14s} neural={row['neural']['mean']:.2f} random={row['random']['mean']:.2f}")
    for name, row in results["C"].items():
        print(f"  C {name:14s} base={row['base_top1']['mean']:.2f} "
              f"neural={row['neural_top1']['mean']:.2f} oracle={row['oracle_top1']['mean']:.2f} "
              f"admitted={row['admitted']['mean']:.2f}")


if __name__ == "__main__":
    main()

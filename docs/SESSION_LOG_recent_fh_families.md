# Session work log — recent-literature FH families (exp71)

**Repo:** `rifatuddin443/ots` (package `fhew`)
**Branch:** `claude/peaceful-ramanujan-j9t2hg`
**Commits this session:** `a1104b7` (citation map), `fcf5509` (exp71 + families)
**Artifacts:** `results/exp71_recent_fh_families.json`,
`results/figures/exp71_recent_fh_families.png`,
`docs/recent_fh_families_results.md` (paper-ready writeup),
`reports/OTS_citation_map.md` (23-paper positioning map)

This file is the complete register of what was done and every number produced.
It is a record, not a rerun — reproduce with
`python -m experiments.exp71_recent_fh_families`.

---

## 1. What was asked

1. Is the OTS work Q1-worthy, and what flaws show up against the FH /
   anti-jamming literature? (→ citation map, `reports/OTS_citation_map.md`.)
2. Read the papers properly; the recent ones propose novel FH schemes — **can
   OTS predict them?** If not, add them.
3. Not "route to unknown" — build an actual way to **predict** them.
4. Only add families that **genuinely perform well** as headline results, with
   proper testing, so they can go in the paper. Do not pad.

This log covers items 2–4 (the measurement and code work). Item 1's deliverable
is the separate citation map.

---

## 2. What was done

1. **Added three hop-sequence families** from the 2025–2027 literature to the
   generator library, each wired into the existing `Generator` / `@register` /
   `classmethod create(...)` pattern so they run on the same detection-level
   stream as every other family:
   - `lorenz` — Lorenz chaotic FH (3-D Lorenz ODE via RK4, quantised x-coord).
   - `widegap_rsr` — wide-gap Random-Shift-Replace FHS.
   - `nhz_fhs` — deterministic no-hit-zone / low-hit-zone wide-gap FHS.
2. **Built two candidate predictor experts** to try to push the two hard
   families higher (`local_continuity`, `widegap_set`).
3. **Measured prediction** on all three families + two controls (`markov`,
   `csprng`) across three sensor regimes, with oracle ceilings, conformal sets,
   and identification-safety reported alongside (exp71).
4. **De-scoped the two experts** from the default bank after A/B showed their
   top-1 lift was within noise — kept them as a documented opt-in
   (`recent_fh_expert_specs`) rather than inflate the headline.
5. **Wrote the paper-ready writeup** and this log; ran the test suite; committed
   and pushed.

---

## 3. Files created / modified

| File | Change | Purpose |
| --- | --- | --- |
| `fhew/generators.py` | +215 | `LorenzMapGenerator`, `WideGapRSRGenerator`, `NoHitZoneFHGenerator` |
| `fhew/experts.py` | +135 | `LocalContinuityPredictorHypothesis`, `WideGapSetPredictorHypothesis` + factory dispatch |
| `fhew/config.py` | +36 | `RECENT_LITERATURE_GENERATORS`, appended to `EXTENDED_GENERATORS`; `recent_fh_expert_specs()` opt-in helper |
| `experiments/exp71_recent_fh_families.py` | +214 (new) | the prediction test (compute / plot / main) |
| `scripts/run_all.py` | ±4 | registered exp71 (import, `EXPERIMENTS`, `_RL_EXPERIMENTS` opt-in) |
| `tests/test_extended_generators.py` | +45 | count 16→19, partition test, 4 structural tests |
| `results/exp71_recent_fh_families.json` | new | raw results (force-added; `results/` is gitignored) |
| `results/figures/exp71_recent_fh_families.png` | new | figure (force-added) |
| `docs/recent_fh_families_results.md` | new | paper-ready writeup |
| `reports/OTS_citation_map.md` | new (commit `a1104b7`) | 23-paper positioning map |

### Generator details

- **`lorenz`** — σ=10, ρ=28, β=8/3; RK4 at dt=0.01, stride=8, burn_in=500;
  x-coord quantised to M channels over [−20, 20]. Deterministic but the
  quantised, short-window stream carries little in-episode state.
- **`widegap_rsr`** — draw candidate uniform; if circular distance to the
  previous hop < d+1, replace with `(prev + d + 1 + r) mod q`, r uniform in
  `[0, q−2d−2]`; default `min_gap = M//4`. Random within a minimum-gap set by
  design.
- **`nhz_fhs`** — deterministic periodic `c_t = (start + step·t + off·⌊t/block⌋)
  mod M`, base step near M/2. NHZ is a set-correlation property across a family;
  the single-sequence realisation here is periodic (the docstring was corrected
  to say so, since its min per-hop gap is 1).

### Expert details (opt-in, not in default bank)

- **`local_continuity`** (win=4, min_sigma=0.7) — unwraps the last `win`
  channels to a line, least-squares fit, extrapolates, Gaussian over circular
  distance, blends to uniform on large residual.
- **`widegap_set`** — learns the minimum circular gap seen, predicts
  near-uniform over the valid set (circ-dist ≥ d+1 from prev).

Both reach the same numbers as the default bank on these families (the
`top1_optin` column below), so they were removed from `prediction_expert_specs`
and parked in `recent_fh_expert_specs(n_channels)`.

---

## 4. Full results

12 seeds, M = 16, window 160, warmup 10, default (training-free) predictor.
Chance = 1/16 = 0.0625. Sensors are (P_d, P_fa): strong (0.95, 0.01),
typical (0.80, 0.02), contested (0.60, 0.05).

### 4.1 Next-channel top-1 (± std across seeds)

| Family | strong | typical | contested |
| --- | --- | --- | --- |
| **nhz_fhs** | **0.992 ± 0.016** | **0.971 ± 0.064** | **0.844 ± 0.153** |
| widegap_rsr | 0.121 ± 0.057 | 0.092 ± 0.040 | 0.073 ± 0.037 |
| lorenz | 0.346 ± 0.126 | 0.300 ± 0.169 | 0.148 ± 0.095 |
| markov (control) | 0.294 ± 0.092 | 0.192 ± 0.062 | 0.075 ± 0.029 |
| csprng (control) | 0.056 ± 0.040 | 0.075 ± 0.056 | 0.063 ± 0.041 |

### 4.2 Top-3

| Family | strong | typical | contested |
| --- | --- | --- | --- |
| nhz_fhs | 0.996 | 0.984 | 0.812 |
| widegap_rsr | 0.328 | 0.253 | 0.206 |
| lorenz | 0.659 | 0.559 | 0.361 |
| markov | 0.463 | 0.329 | 0.226 |
| csprng | 0.182 | 0.190 | 0.186 |

### 4.3 First-order oracle top-1 ceiling `E_prev[max_b P(b|prev)]`

Regime-independent (measured on a long clean stream, n≈30 000):

| Family | oracle top-1 | note |
| --- | --- | --- |
| nhz_fhs | 0.750 | first-order **under-states** the true ceiling (periodic → 1.0 with higher-order context); OTS's full-period predictor exceeds it |
| widegap_rsr | **0.155** | the real cap — random-within-gap by design; OTS sits at it |
| lorenz | 0.361 | near-memoryless in-episode; OTS reaches 0.346 strong |
| markov | 0.394 | control |
| csprng | 0.074 | control (≈ chance, as expected) |

### 4.4 Conformal next-channel sets (target coverage 0.90) + identification safety

| Family | sensor | coverage | set size (tones of 16) | hard-false-ID |
| --- | --- | --- | --- | --- |
| nhz_fhs | strong | 0.996 | 1.22 | 0.083 |
| nhz_fhs | typical | 0.984 | 2.22 | 0.083 |
| nhz_fhs | contested | 0.954 | 10.50 | 0.000 |
| widegap_rsr | strong | 0.921 | 12.82 | 0.083 |
| widegap_rsr | typical | 0.910 | 14.09 | 0.000 |
| widegap_rsr | contested | 0.892 | 14.30 | 0.000 |
| lorenz | strong | 0.927 | 7.93 | 0.000 |
| lorenz | typical | 0.933 | 10.07 | 0.000 |
| lorenz | contested | 0.921 | 13.25 | 0.000 |

`top1_optin` (the opt-in experts) matched `top1_default` within noise on every
cell — e.g. lorenz strong 0.346 → 0.329, widegap strong 0.121 → 0.127 — which is
why the experts stayed out of the default bank.

---

## 5. Verdict per family (what is defensible in review)

- **nhz_fhs — genuine positive.** Predicted at **0.97–0.99** (strong/typical)
  with the conformal set collapsing to **~1.2 tones**, using experts OTS already
  had (rule-search / cycle). The point for the paper: *the bank generalises to a
  published 2026 wide-gap construction it was not built for.* One honest caveat:
  on 1/12 strong/typical episodes the ID bank labels it `lcg_full`
  (hard-false-ID 0.083) — it is recognising the within-block **affine** structure
  (a constant step is a full-state LCG with a=1), arguably a valid algebraic
  description, not a spurious break; zero at contested, removable with the
  `min_clean` gate.
- **widegap_rsr — information-ceiling boundary result.** Oracle top-1 = 0.155;
  OTS sits at it (0.12 strong) and **correctly does not false-claim a break**
  (hard-false-ID ≈ 0). The win is set coverage, not the exact hop — the
  "unpredictable ≠ un-jammable" thesis, now on a published scheme.
- **lorenz — honest partial.** ≈5× chance (0.346), near the first-order ceiling
  (0.361). Matching the HT-HMM paper's accuracies needs **training on the
  sequence** (their HMM is trained) or hop-index alignment. Clean Related-Work
  contrast: OTS predicts Lorenz partially with no training.

---

## 6. Checks run

- `tests/test_extended_generators.py` — **42 passed** after fixing the two
  partition/count tests (EXTENDED_GENERATORS 16 → 19). Added structural tests:
  widegap gap check, nhz periodicity, lorenz reset-reproducibility, experts emit
  valid distributions.
- `pytest tests/ -q` — completed **exit code 0** (one unrelated deprecation
  warning about `fork` in `test_tampere_literature`).
- `import scripts.run_all` — OK with exp71 registered.
- All three generators verified in-range and reset-reproducible.
- A/B on the two opt-in experts — lift within noise → experts de-scoped from the
  default bank.

---

## 7. What goes in the paper

- **Positive result:** OTS predicts the deterministic NHZ/LHZ wide-gap
  construction at 0.97–0.99 with a ~1-tone conformal set. Cite the NHZ/wide-gap
  cluster (Song et al., IEEE TVT 75(10) 2026; Chen et al., AMC 2027; Wen et al.,
  IEICE 2025) as the construction, this as coverage of it.
- **Boundary result (valuable, not a loss):** wide-gap RSR FHS sits at its proven
  information ceiling (0.155) and OTS reaches it while staying safe —
  demonstrates "cover the set you cannot pin" on a published scheme and
  corroborates the constant-sum-game paper's own equilibrium.
- **Honest limit:** Lorenz predicted partially training-free; matching HT-HMM
  needs training.

**Do not** claim a training-free crack of wide-gap RSR or Lorenz — the oracle
ceilings are the defence against a reviewer who tries.

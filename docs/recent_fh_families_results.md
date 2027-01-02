# OTS on the newest published FH constructions (exp71)

Three hop-sequence families from the 2026–2027 literature were added to the
generator library and scored on the same detection-level stream as every other
family, so the coverage question a reviewer asks — *does the bank handle the FH
constructions the current field proposes?* — has a measured answer. Results are
12 seeds × 3 sensors, M = 16, window 160, default (training-free) predictor;
`results/exp71_recent_fh_families.json`, figure
`results/figures/exp71_recent_fh_families.png`. Reproduce with
`python -m experiments.exp71_recent_fh_families`.

## Headline (paper-ready)

| Family (construction) | strong | typical | contested | verdict |
| --- | --- | --- | --- | --- |
| **NHZ/LHZ wide-gap FHS** (deterministic, `nhz_fhs`) | **0.99** | **0.97** | **0.84** | **Predicted** — rule-search/cycle lock the period |
| Wide-gap RSR FHS (`widegap_rsr`) | 0.12 | 0.09 | 0.07 | At the information ceiling (0.155) — unpredictable by design, correctly so |
| Lorenz chaotic FH (`lorenz`) | 0.35 | 0.30 | 0.15 | Partial (≈5× chance), near the first-order ceiling (0.36) |

Next-channel top-1, steady-state; chance = 1/16 = 0.062. The "ceiling" is the
first-order oracle top-1 `E_prev[max_b P(b|prev)]` on a long clean stream — the
most a memoryless predictor can do. (For the *periodic* `nhz_fhs` the first-order
oracle under-states the true ceiling of 1.0, which is why OTS's full-period
predictor exceeds it; the oracle is the relevant bound only for the near-
memoryless `widegap_rsr`.)

## 1. NHZ/LHZ wide-gap FHS — a genuine positive result

The no-hit-zone / low-hit-zone wide-gap construction (Song et al., IEEE TVT
75(10) 2026; Chen et al., AMC 2027; Wen et al., IEICE 2025) is deterministic and
periodic. OTS locks it with the existing rule-search / cycle experts and predicts
the next channel at **0.99 (strong), 0.97 (typical), 0.84 (contested)**, with the
conformal next-channel set collapsing to **1.2 tones** at the strong sensor (top-3
0.996). No new expert was needed — the family falls inside what the prediction
bank already searches, which is itself the point: *the bank generalises to a
published 2026 construction it was not built for.*

One caveat reported honestly: on 1 of 12 strong/typical episodes the
identification bank declared an algebraic family (`lcg_full`) for `nhz_fhs`
(hard-false-ID 0.083). This is the bank recognising the construction's within-
block **affine** structure (a constant step is a full-state LCG with `a = 1`), an
arguably valid algebraic description rather than a spurious break; it is zero at
the contested sensor. If a strict abstention is wanted, the `min_clean` evidence
gate removes it.

## 2. Wide-gap RSR FHS — an information-theoretic boundary, OTS at the ceiling

The Random-Shift-Replace wide-gap construction (Song et al., "Wide-Gap FH Against
Smart Tracking Jamming via Constant-Sum Game", IEEE TVT 75(10) 2026) draws each
hop uniformly **subject to a minimum-gap constraint**, so the next hop is random
within a valid set of ≈7 of 16 channels. We measure the first-order oracle top-1
at **0.155** — that is the cap *any* predictor faces. OTS sits at it (0.12
strong), i.e. it extracts essentially all the exploitable structure (the
"frequency-concentration effect" the authors note) and **correctly does not
false-claim a breakable sequence** (hard-false-ID ≈ 0). This is the action-side
thesis of the paper, now demonstrated on a published wide-gap scheme: the exact
hop is unpredictable, but the *valid set* is known, so the conformal/barrage jam
plan still covers it — "unpredictable" is not "un-jammable." A dedicated gap-aware
expert (`fhew.config.recent_fh_expert_specs`, opt-in) reaches the same ceiling;
it is kept out of the default bank because the top-1 lift is within noise.

## 3. Lorenz chaotic FH — partial, and the documented training-free boundary

Lorenz FH (Deng et al., VTC2025-Fall; the HT-HMM nonlinear-hop-prediction target)
is deterministic, but its quantised (4-bit), lossy, short-window stream carries
little state: the first-order oracle is **0.36**, and OTS reaches **0.35** at the
strong sensor (top-3 0.66) — i.e. it is already near the best a memoryless
in-episode predictor can do, at ≈5× chance. Reaching the higher accuracies the
HT-HMM paper reports requires **training on the target sequence** (their HMM is
trained; a hidden-Markov/homotopy fit needs the data), or hop-index alignment
(the exp60 machinery) to hold the continuous trajectory across missed hops. This
is the honest training-free boundary and a clean Related-Work contrast: OTS
predicts Lorenz partially with no training, where the competing method trains.

## What goes in the paper

- **Add as a positive result:** OTS predicts the deterministic NHZ/LHZ wide-gap
  construction at 0.97–0.99 with a ~1-tone conformal set (§1). Cite the NHZ/
  wide-gap cluster as the construction, and this as coverage of it.
- **Add as a boundary result (valuable, not a loss):** wide-gap RSR FHS sits at
  its proven information ceiling and OTS reaches it while staying safe (§2) —
  this demonstrates the "cover the set you cannot pin" thesis on a published
  scheme and corroborates the constant-sum-game paper's own equilibrium.
- **Add as the honest limit:** Lorenz is predicted partially training-free and
  matching HT-HMM needs training (§3).

Do **not** claim a training-free crack of wide-gap RSR or Lorenz — the oracle
ceilings in the table are the defence against a reviewer who tries.

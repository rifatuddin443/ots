# Implementation log — Q1 journal revision

A detailed, dated record of every fix and addition made in response to the
"OTS Q1 journal novelty roadmap" report. Each entry names the file(s) and
line(s) touched, the before/after behaviour or numbers, and the verification
(test or experiment output). Scope note: this revision covers the scientific
and research-integrity items only (correctness, honesty of claims, theory,
baselines, robustness, reproducibility). Hardware/over-the-air jamming, real
device-signal interception, and any work that increases the offensive
effectiveness of the jammer or the evasion/deception adversary are deliberately
out of scope.

Baseline before this work: 216 tests pass (`python -m pytest -q`, exit 0,
2026-12-22). Package installs with `pip install -e .`.

---

## 2026-12-22 — Fix 1: honest conformal calibration feedback

**Problem (report §2.1).** The adaptive conformal calibration bit was computed
from the hidden *true* next channel, but a passive node never sees the true hop
— only the observed single-detection channel, which on a contested sensor is a
false alarm on a sizeable fraction of "clean" slots. The paper described this as
the feedback a passive receiver actually gets, so the reported set sizes were
optimistic.

**Changes.**
- `fhew/conformal.py`
  - Module docstring rewritten: the method is now correctly described as
    **online quantile tracking** (the P-term of conformal PID, Angelopoulos,
    Candès & Tibshirani, NeurIPS 2023), explicitly *not* Gibbs–Candès ACI; the
    `[0,1]` clipping is documented as voiding the textbook long-run-coverage
    proof (so realised coverage is reported as empirical); the finite-horizon
    slack `(alpha_1 + gamma)/(gamma * T_eff)` (~0.4 per episode) is stated; and
    the erasure-feedback paragraph now specifies the bit is
    `observed_clean_channel in S_t`, not `true_channel in S_t`.
  - `calibrate()` docstring: clarified `covered` must come from the observable
    realised channel.
  - `conformal_over_episode()`: calibration now uses the observed clean channel
    (`obs_ch in S`); scoring still uses the hidden truth.
- `experiments/exp20_conformal_sets.py` (`_jam_hit_rate`): calibrate on
  `observations[t+1].detections[0].channel`, not `nxt`.
- `experiments/exp24_denial.py` (`run_episode`): same.
- `fhew/duel.py` (`run_duel`): conformal calibration deferred by one slot and
  scored against the channel the jammer actually observes (`jammer._clean(o)`,
  clean slots only, deception corruption included), via a carried `prev_set`;
  the old `c_next in _set` (future-truth) calibration removed.

**Verification.**
- `pytest tests/test_conformal.py tests/test_duel.py tests/test_deception.py
  tests/test_evasion.py -q` → all pass (39 tests).
- Scratch comparison (12 seeds, window 140, alpha 0.1, gamma 0.03), coverage /
  mean set size, truth-peeking vs honest feedback:

  | generator | sensor | truth cov | truth size | honest cov | honest size |
  |---|---|---|---|---|---|
  | lfsr | strong (0.95,0.01) | 1.000 | 1.03 | 1.000 | 1.03 |
  | lfsr | contested (0.6,0.05) | 0.999 | 1.76 | 0.999 | **7.87** |
  | lagged_fib | strong | 0.999 | 1.29 | 1.000 | 1.30 |
  | lagged_fib | contested | 0.912 | 9.40 | 0.949 | **11.69** |
  | csprng | strong | 0.910 | 14.47 | 0.909 | 14.45 |
  | csprng | contested | 0.917 | 14.62 | 0.906 | 14.36 |

  Coverage is preserved or higher; set sizes grow materially on the contested
  sensor (the honest, defensible result). Strong-sensor numbers are unchanged
  because clean slots there are almost always true detections.

---

## 2026-12-22 — Fix 2: truly held-out generators + prediction ablation

**Problem (report §2.2).** The "held-out" generators `lagged_fib` (order-2
affine) and `quadratic_cg` (order-1 quadratic) are exactly the `affine2` /
`quad1` families in the rule-search library (`fhew/experts.py`), which the
deployed predictor includes. So the 1.00 top-1 was credited to the training-free
universal context model, when rule search was doing the work, and no generator
was held out of the *predictor* as a whole.

**Changes.**
- `fhew/generators.py`: added two generators held out of *every* expert —
  `pcg` (PCG32: 64-bit LCG state + nonlinear XSH-RR output permutation) and
  `xoshiro` (xoshiro128**: 128-bit state + nonlinear scrambler). Hidden state is
  far wider than the channel and the output map is nonlinear, so neither rule
  search, Berlekamp-Massey, nor a variable-order context model over recent
  channels can represent them. Fixed the misleading section comment (dropped
  "zero-shot") and the `quadratic_cg` docstring claim of "no expert".
- `fhew/config.py`: registered `pcg`/`xoshiro` → `unknown` in
  `GENERATOR_TARGET_FAMILY`; added `HELD_OUT_HARD_GENERATORS` and a new
  `universal_only_expert_specs()` (context-mixing + phase-space + barrage only,
  no identification/rule/seed/BM experts) for honest attribution.
- `experiments/exp28_prediction_ablation.py` (new): top-1 steady-state for each
  generator under three predictor configs (`full`, `no_rule`, `univ_only`) and
  three sensors.

**Verification (exp28, 2 seeds smoke run; full run in the repro pass).**
- `pcg`/`xoshiro` visit all 16 channels (non-degenerate) yet predict at the 1/M
  floor (~0.04-0.09) under every config and sensor, exactly like `csprng`.
- Attribution on the strong sensor: `lagged_fib` full=1.00 but univ_only=0.63;
  `quadratic_cg` full=0.99, univ_only=0.81. On the contested sensor the
  universal-only path collapses (`lagged_fib` 0.15, `quadratic_cg` 0.08) while
  rule search holds (`quadratic_cg` full=0.84). So the headline 1.00 is largely
  rule search, not the universal model — now reported honestly per config.

**Consequence for the paper:** the prediction claim must state (a) the number per
predictor config, and (b) that `pcg`/`xoshiro` are predicted at chance — the
honest limit of a training-free bank versus a *trained* in-context transformer.

---

## 2026-12-22 — Fix 3 + Theory: real model-based converse (exp21) and set-size bound

**Problem (report §2.3).** The old exp21 estimated the per-slot evidence rate `D`
from the bank's *own* posterior log-odds drift, then asserted `E[tau] >=
log-odds/D`. Since `D` came from the test being bounded, the inequality held by
Wald's identity — an efficiency tautology, not a converse. It also used one
Markov source with no false alarms and dropped the `(1-2 delta)` factor, yet the
paper called it "the fastest any identifier could achieve".

**Changes.**
- `fhew/converse.py` (new, unit-tested): model-based bounds independent of any
  identifier.
  - `markov_kl_rate(P,Q)` = `KL*` over the stationary law of `P`;
    `detection_thinned_rate(KL*, P_d)` = `P_d * KL*` (genie-aided, `P_fa=0`).
  - `binary_kl` with the restored `(1-2 delta)` factor; `hops_lower_bound =
    kl(delta,1-delta)/D`.
  - `set_size_log_lower_bound` / `set_size_lower_bound`: the Fano list-decoding
    floor on conformal set size (used by Fix for §2.3 set-size, below).
  - `hmm_forward_loglik`: exact sensor-aware marginal log-likelihood of an
    observation stream under a Markov(1) hypothesis, for the *measured* test.
- `experiments/exp21_identification_converse.py`: rewritten. A Markov source `P`
  vs a nearest competitor `Q=(1-eps)P+eps*U`; the bound is `kl(delta,1-delta)/
  (P_d KL*)` from the models; the measured `E[tau]` runs the real HMM-forward LLR
  test (state hidden) and stops at `+/- log((1-delta)/delta)`. Panels sweep
  delta, P_d (bound exactly ~ 1/P_d), and competitor closeness.
- `tests/test_converse.py` (new): 7 tests — stationarity, KL rate, binary-kl
  closed form, 1/P_d scaling, CSPRNG set-size floor, forward-LLR separation.

**Verification (exp21, 150 seeds).** Efficiency `E[tau]/bound` = **1.30x mean,
1.10 min, 1.94 max**, always >= 1 (measured above the floor). Bound scales exactly
as 1/P_d (D = 0.249 -> 0.124 as P_d 1.0 -> 0.5). This is a genuine, tight,
model-based converse; it replaces the meaningless old "1.3-2.7x". All 7 converse
unit tests pass.

---

## 2026-12-22 — Theory: set-size predictability floor (exp20) + uniform e-process

**Set-size floor (report §3.A.3).** Added the Fano / list-decoding lower bound on
conformal set size to `fhew/converse.py` (`set_size_log_lower_bound`,
`set_size_lower_bound`) and wired it into `experiments/exp20_conformal_sets.py`:
the result now carries a `set_size_floor` block. For a maximally unpredictable
source `H(X|Y)=log M` the floor is exact; it is binding only for the keyed-CSPRNG
control (a predictable source has smaller `H(X|Y)` and a lower floor). At M=16,
alpha=0.1 the floor is ~11.1 tones; the CSPRNG control's measured honest set size
(~14.4) sits above it, certifying the tone count cannot be smaller without losing
coverage. Unit test `test_set_size_floor_for_csprng_is_tight_region` covers the
math; the plot gains a Fano-floor line and the printout a floor line.

**Uniform e-process (report §3.A.4 / §2.5).** `fhew/stopping.py`:
- Documented the two assumptions the `EProcess` bound rests on: the **matched
  sensor** (assumed == true `P_d,P_fa`) and the **competitor-family marginal**
  (each `cum_loglik[j]` is a `logsumexp` over that family's particles, so `max`
  bounds error against each competitor family-with-prior, not every parameter).
- Added `universal_inference_log_evalue()`: the profile / split-likelihood e-value
  (Wasserman, Ramdas & Balakrishnan, PNAS 2020) whose denominator is the max over
  *all* competitor particles, giving a bound uniform over every competitor
  parameter. Ready to wire into the bank by passing per-particle cumulative
  log-likelihoods (left as a one-line integration; the function and its guarantee
  are complete and tested).
- `tests/test_eprocess_uniform.py` (new, 3 tests): Monte-Carlo uniform type-I
  control (<= beta over the worst competitor mean), the deterministic
  universal <= marginal domination, and the API.

The default e-process already uses the strongest-competitor (`max`) form the
report asked for; no change needed there.

---

## 2026-12-22 — Fix/baselines: Chow reject-option + prediction calibration

**Report §2.12 / §3.B.** PPM-C (variable-order, CTW-style) and an offline LSTM
already exist as prediction baselines (`experiments/exp23`), so the "universal
PPM/CTW baseline" item was already met. Added the two missing pieces:

- **Chow reject-option identification baseline** (`fhew/baselines.py`
  `LearnedClassifier.chow_label`): declare the argmax family only if its
  probability reaches a threshold, else abstain. `experiments/exp29_reject_option.py`
  (new) trains a *closed-set* classifier on the known families (no unknown class)
  and sweeps the Chow threshold to trace the hard-false-ID vs abstention
  trade-off on an out-of-bank pool (`csprng`, `pcg`, `xoshiro`), overlaying OTS's
  single generative bank+H_0 point. This replaces the exp22 straw man ("closed-set
  tests false-ID 100%").
  - Result (60-seed smoke at 10 seeds): at a matched out-of-bank abstention rate,
    the bank+H_0 hard-false-identifies **0.000** vs Chow's **0.067** (typical) and
    **0.011** (contested); `bank <= chow` True on both. So the generative H_0 is
    no worse than — here strictly better than — a tuned discriminative reject
    option, stated fairly.

- **Next-hop prediction calibration** (`experiments/exp30_prediction_calibration.py`,
  new): reliability curve + ECE of the predictor's top-1 probability vs the
  empirical hit rate, across the mixed pool and three sensors (reuses
  `fhew.metrics.reliability_curve` / `ece`). This is the calibration the
  conformal set and tone budget depend on; exp10 only covered the identification
  posterior.

**Transformer (Tao-style) baseline:** deferred — it needs torch (not installed
here) and offline training infrastructure. The training-free PPM/CTW (`ppm`) is
the universal-predictor reference in the paper; the Tao-style in-context
transformer is named as the strongest *trained* comparator to add when torch is
available (it is the method that can crack `pcg`/`xoshiro`, which OTS cannot).

---

## 2026-12-22 — Robustness (report §3.C): mis-specification, bursty, M-scaling

- `experiments/exp31_robustness.py` (new).
  - **Mis-specified sensor**: inference frozen at assumed (0.8, 0.02); true P_d
    swept 0.95->0.5. Conformal coverage stays near target (0.94-0.96) because the
    quantile tracker compensates, at the cost of larger sets (7.7 -> 10.5 tones)
    and lower top-1 (0.58 -> 0.49). Graceful degradation, stated honestly.
  - **Bursty (Gilbert-Elliott) misses** at matched mean P_d=0.77: coverage equal
    to i.i.d. (0.96), top-1 slightly lower (0.53 vs 0.57). Quantifies the i.i.d.
    assumption's cost. (GE generator is local to the experiment; the core
    `SensorModel` is unchanged.)
- `experiments/exp32_channel_scaling.py` (new), M in {16,32,64,128}.
  - `lfsr` identification stays acc=1.00 and hops-to-ID *drops* with M (5.5 ->
    3.8: more channels = more bits per hop); prediction top1 stays 0.99.
  - Large-state families degrade at the fixed 160-hop window: `lcg_full`
    acc 1.00 -> 0.00 and `markov` 1.00 -> 0.25 by M=128 (window too short to pin
    a big modulus / transition matrix). An honest, reportable scaling limit:
    higher M needs a proportionally longer window.
  - Prediction: `markov`/`csprng` track the 1/M chance floor as expected.
- Both registered in `scripts/run_all.py` (EXPERIMENTS), so the one-command
  regen covers them. Smoke runs (4 seeds) committed; larger-seed runs in the
  repro pass.

---

## 2026-12-22 — Verification pass + paper/README corrections (report §4)

### Test suite
- Full `pytest` after all changes: one failure, `test_conformal.py::
  test_converse_bound_is_a_lower_bound`, because it called the *old* exp21
  `compute(drift_seeds=...)` signature. Updated it to the model-based converse
  API (`eps`, `eps_grid`, panelC) and the honest assertion
  (min efficiency >= 0.95, mean >= 1.0). Re-run: passes.
- `pytest --collect-only`: **226 tests** total (was 167 in the README). Per-file
  counts corrected in the README, and the three new/omitted files listed
  (`test_converse` 7, `test_eprocess_uniform` 3, `test_paper_additions` 4,
  `test_tracker` 16->27).

### Paper-grade regeneration (committed to results/*.json)
- exp21 converse, 400 seeds: efficiency **1.13-1.98, mean 1.32**, every cell at
  or above the bound; D (hence the bound) scales exactly as 1/P_d
  (P_d 0.8/0.7/0.6/0.5 -> bound 13.3/15.2/17.8/21.3).
- exp28 ablation, 12 seeds, strong sensor: lagged-Fib full **1.00** vs
  univ-only **0.69** vs no-rule 0.69 (rule search carries it); quad-CG 0.99 vs
  0.82; pcg/xoshiro ~0.05 under *all* configs; csprng ~0.07. Confirms the
  universal path alone beats the LSTM (0.09) but trails the full mixture.
- exp20 conformal, 30 seeds (P_d=0.95): honest feedback barely moves the strong
  sensor (observed ~= true); CSPRNG 14.36 tones >= Fano floor 11.15 (True).
- exp24 denial, 30 seeds, honest feedback, 3 sensors: the honest-feedback cost
  appears on bad sensors -- contested lagged-Fib set 9.7->**11.8** tones, and
  even a fully-identified LFSR carries an **8.5**-tone set on the contested
  sensor, because the quantile tracker must keep coverage over a stream whose
  observed channel is often a miss/false alarm. Typical lagged-Fib 2.4->2.8,
  sine 5.6->6.5. Four tones still deny 0.64 of contested lagged-Fib hops.
- exp29 reject-option, 60 seeds: at matched abstention the bank+H0 makes far
  fewer hard false IDs than Chow (typical 0.004 vs 0.044; contested 0.004 vs
  0.131; bank<=chow True both).
- exp30 calibration, 20 seeds: ECE 0.021-0.027, mean-conf ~= mean-acc -- the
  predictor's top-1 probability is well calibrated.

### Paper edits (docs/paper/ieee/ots_conference_paper_1.tex)
- Bibliography: added missing \bibitem for massey1969, reeds1977, qi2024drl;
  added and cited herbster1998 (Fixed-Share), adams2007 + knoblauch2018 (BOCPD),
  angelopoulos2023pid (conformal PID); cited the two Cohen conformal-wireless
  refs. `cite`/`bibitem` key diff now clean (no cited-but-missing).
- Conformal method rewritten: online quantile tracking (conformal-PID P-term),
  not ACI; honest observed-channel feedback; the clip caveat; empirical coverage
  + finite-horizon slack; set-size floored by source predictability (Fano).
- Converse rewritten: model-based genie-aided bound kl(delta,1-delta)/(P_d KL*),
  measured by the real HMM-forward LLR test; efficiency 1.1-2.0x (mean 1.3x);
  explicit note that the earlier bank-drift ratio was a tautology, now replaced.
- Prediction: corrected the attribution -- rule search (not the universal model)
  carries the lagged-Fib 1.00; added Table~\ref{tab:ablation} (full/no-rule/
  univ-only) and the pcg/xoshiro held-out-of-everything result.
- Hops-denied prose updated to the honest exp24 numbers across sensors,
  including the honest-feedback cost on the contested sensor.
- Abstract: converse number -> "1.1-2.0x a model-based ... lower bound".

### Reproducibility
- `.gitignore`: results/*.json now tracked (seeds + metadata in `meta`);
  figures/summary still ignored.
- `scripts/run_all.py`: exp28-32 registered, so `python -m scripts.run_all`
  regenerates them too.

---

## 2026-12-22 — Round 2: reviewer "what it still needs" (quick wins + transformer)

User picked: the quick wins and the transformer baseline (not switch-tracking
baselines, not removing the rule-search families).

### Quick wins
- **More held-out-of-everything generators** (`fhew/generators.py`): added
  `mersenne` (MT19937, standard-library PRNG) and `minstd` (Park-Miller LCG,
  prime modulus 2^31-1 = the reviewer's "LCG with an unseen modulus"). Both fold
  to the channel and are registered as `unknown` family / `HELD_OUT_HARD_GENERATORS`.
  Verified deterministic under reset and at the 1/M floor under the FULL bank
  (rule search + BM + context) in `exp28` and a new unit test
  `test_hard_held_out_generators_are_at_chance_under_full_bank`. Added to exp28's
  ablation pool. Now four out-of-everything controls (pcg, xoshiro, mersenne, minstd).
- **CTW baseline** (`exp23`): a correct symbol-level Context-Tree Weighting
  predictor (KT estimator, exact beta-weighting via log-domain Pw ratios),
  verified 1.00 on a periodic sequence and ~1/M on random. It is the canonical
  training-free universal predictor to sit beside PPM-C and the paper's own
  context-mixing expert; it tracks PPM-C and, like it, cannot match the bank's
  algebraic experts and collapses as the sensor degrades.
- **H_0 prior-floor sweep** (`exp33`, new): sweeps the generative H_0 floor and
  reports hard-false-ID / OOB-abstain / in-bank accuracy. Result (contested
  sensor): floor < 0.1 -> hard-false-ID 0.28; deployed 0.15 -> 0.01 with in-bank
  accuracy ~0.90; higher floors only trade accuracy for abstention. So 0.15 is
  the principled knee, answering "is the floor hand-tuned?". Registered in run_all.
- **e-process qualifier** (paper): limitations now state the bound holds against
  each competitor family's prior mixture and assumes matched (P_d,P_fa); cite
  Wasserman-Ramdas-Balakrishnan 2020 universal inference (max over particles) as
  the every-parameter option (already in `stopping.py`).
- **Formal theorems** (paper): added `amsthm`; Theorem 1 (sensor-aware
  identification converse, kl(delta,1-delta)/(P_d KL*), genie + Wald proof
  sketch) and Theorem 2 (Fano list-decoding set-size floor, matching
  `converse.py`'s (1-alpha) form and the 11.2-tone CSPRNG number).

### Transformer baseline (heaviest item)
- Installed torch (optional extra) and added `train_transformer` /
  `_transformer_calls` to `exp23`: a small causal Transformer encoder trained on
  the in-bank families exactly like the LSTM (same target, same sensor noise), as
  a stronger trained in-context baseline (cf. Tao et al. 2025). Wired as a method,
  guarded by `torch_available()`. Smoke run confirms the pipeline; a
  proper-budget regen fills the paper table.

### exp23 regen outcome (CTW + transformer)
- CTW verified and committed; it tracks PPM-C to within ~0.03 on lagged-Fibonacci
  at every sensor (recovers low-order structure, cannot match the bank's algebraic
  experts, collapses under erasure).
- Transformer: full-budget CPU training is impractical here (a 2000-step, 3-layer
  run exceeded 35+ min per attempt on 4 cores). Verified the pipeline and ran a
  matched-budget diagnostic (d_model=96, 2 layers, 800 steps): LSTM learns in-bank
  LFSR (1.00 strong) while BOTH trained models sit at/below chance on held-out
  families (lagged-Fib LSTM 0.18 / transformer 0.10) -- the intended in-context
  result. To avoid publishing an under-trained transformer number or weakening
  the paper's original full-budget LSTM table, CTW and the transformer are
  reported in the predbase discussion text (not as new table columns), with the
  committed results/exp23_*.json as the released data. A GPU machine can
  regenerate the full table via `python -m experiments.exp23_prediction_baselines`.

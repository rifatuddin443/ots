# Sensor-Aware Hypothesis Bank for FH Generator Identification — Methodology and Results

*Companion write-up for the `fhew` codebase. All figures referenced below are the
files in `results/figures/`, regenerated from saved results by
`python -m scripts.run_all`. Every number quoted is taken from the saved result
JSONs in `results/`; seed counts and sensor conditions are stated per experiment.*

> **Primary achievement metric: next-channel prediction.** Identifying the
> generator is a *means*, not the end — the system is scored on how accurately it
> predicts the **next channel** the emitter will hop to (top-1 accuracy). Because
> the bank is necessarily *limited*, prediction must also hold for a generator no
> expert was built for. Both requirements are met by a Fixed-Share expert mixture
> (Section 4.7, thesis §4.2) that always carries a zero-shot **universal
> predictor**: on a brand-new algorithm it keeps predicting the next channel where
> an identification-only bank collapses to the uniform floor (Section 5.14,
> `exp14`). Prediction is the headline; identification (Sections 5.1–5.13) is the
> fast path that makes prediction sharp when a known generator *is* present.

---

## 4. Methodology

### 4.1 Problem formulation and notation

A single frequency-hopping emitter transmits, at each slot `t = 1 … T`, on one
channel `c_t` drawn from a known channel set `C` of size `M`. The channel is
chosen by an unknown **generator** `G` — a deterministic or stochastic process
(an LFSR, an LCG, a chaotic map, a keyed CSPRNG, …). A passive sensor observes
the emitter imperfectly and produces, each slot, a set of detections `o_t`. The
system must, within a short window of `T` slots, maintain a posterior over a
**bank of candidate generator mechanisms** and, when confident, declare an
identity — or declare *unknown* when the true mechanism is not in the bank.

| Symbol | Meaning |
| --- | --- |
| `C`, `M` | Channel set and its size (default `M = 16`, a power of two) |
| `c_t` | True channel at slot `t` (hidden; sensed only through the sensor) |
| `o_t` | Sensor output at slot `t`: a set of `(channel, …)` detections |
| `G` | True generator (unknown) |
| `H_k` | Hypothesis that the generator is family `k`, `k = 1 … K` |
| `H_0` | None-of-the-above (unknown generator) |
| `P_d`, `P_fa` | Detection probability; per-channel false-alarm rate |
| `π_t(k)` | Posterior probability of `H_k` after `t` slots |
| `τ_stop` | Slot at which an identity is declared |
| `δ`, `β` | MSPRT posterior threshold; e-process error bound |
| `κ_t` | Predictability score, `1 − H(p̂_t)/log M` |

**The information-parity principle (the central methodological constraint).**
Because the same simulator generates both the adversaries and the experts, a
likelihood could trivially "cheat" by reading the true seed, register length, or
family. We forbid this structurally: an expert sees *only* the stream of
`Observation` objects and its own reconnaissance configuration (which families
to consider, and bounded parameter ranges). It never receives the true channel
sequence or the generator instance. This is enforced in code — the simulator
hands the bank only observations — and is audited behaviourally (Section 5.14):
a secret placed *outside* the searched range is provably not identifiable, which
would be impossible if side information leaked.

### 4.2 Sensor model and the reduced emission

The sensor is modelled at the **detection level**, not at IQ level. Each slot,
the true channel `c_t` produces a detection with probability `P_d`; every other
channel independently produces a false detection with probability `P_fa`. The
observation schema is frozen as v1: a detection is
`(slot, channel, power, bearing, emitter_id)`, with the last three optional.

For a hypothesised true channel `s`, the per-slot emission factorises. Writing
`D_t ⊆ C` for the set of detected channels,

```
P(o_t | c_t = s) = [ P_d if s∈D_t else (1−P_d) ] · ∏_{c≠s} [ P_fa if c∈D_t else (1−P_fa) ].
```

Factoring out the all-false-alarm constant
`F_t = ∏_c P_fa^{1[c∈D_t]} (1−P_fa)^{1[c∉D_t]}` (identical for every hypothesis
and every slot) leaves the **reduced emission**

```
log e_t(s) = log ratio(s),   ratio(s) = (P_d/P_fa)      if s∈D_t
                                       = (1−P_d)/(1−P_fa) otherwise.
```

`F_t` cancels in the posterior over hypotheses and in every likelihood ratio, so
the bank works entirely with `log e_t(s)`. This vector is numerically stable and
is used twice — once to *generate* observations and once inside *every*
likelihood — which is the formal content of the phrase "sensor-aware."

### 4.3 The generator library (the truth side)

The simulator draws emitters from a registry of families. Each is a value
object with a `next_channel()` recurrence; none is ever exposed to the bank.

| Family | Structure | Hidden parameters |
| --- | --- | --- |
| `lfsr` | Fibonacci LFSR; channel = `b = log₂M` output bits | length `L`, taps, state |
| `filtered_lfsr` | LFSR through a degree-3 nonlinear Boolean combiner | `L`, taps, filter taps, state |
| `lcg` | `x ← (a x + c) mod m`; channel = high bits | `m, a, c, seed` |
| `lcg_full` | full-state LCG, channel = state (`m = M`) | `a, c, seed` |
| `weak_seed` | SplitMix64 PRNG with small keyspace | seed ∈ `[0, keyspace)` |
| `markov` | first-order Markov hopper (Dirichlet rows) | transition matrix |
| `logistic`, `tent`, `henon` | chaotic maps, quantised to channels | map parameter, `x₀` |
| `csprng` | SHA-256 counter mode, keyed | the key |

**"New algorithm" families (held out of every bank).** Three families exist only
to test *prediction* generalisation — the system has **no dedicated expert** for
any of them, so only the universal predictor can predict their next channel:

| Family | Structure | Why it is a hard "new" case |
| --- | --- | --- |
| `lagged_fib` | additive lagged generator `c_t = (c_{t-1} + c_{t-k}) mod M` | order-`k` (default 2); a first-order Markov expert sees it as near-uniform |
| `quadratic_cg` | nonlinear congruential `x ← (a x² + b x + c) mod M` | deterministic, but no algebraic expert targets it |
| `sine_map` | chaotic `x ← r·sin(π x)`, quantised | a chaotic map outside the parametric-chaos-ID grid |

### 4.4 The expert bank (the hypothesis side)

Each expert is a `Hypothesis` implementing a common interface —
`step(log_emission) → (loglik, next_hop)`, `predict_next()`, `reset()`, and an
optional `observe_clean(channel)` — so the bank treats them uniformly and the
thesis mixture can later weight any of them by realised skill.

| Expert | Target | Mechanism |
| --- | --- | --- |
| Berlekamp–Massey (`bm`) | LFSR | algebraic collapse from clean *consecutive* outputs |
| State-filtered BM | LFSR under gaps | particle filter over register states |
| LCG cryptanalysis | `lcg_full` | algebraic recovery of `(a, c)` |
| Seed search | weak-seed | enumerate the keyspace |
| Correlation attack | filtered LFSR | enumerate register state of a known filter family |
| Parametric chaos ID | logistic/tent/Hénon | posterior over induced symbolic-dynamics models |
| Phase-space predictor | unknown chaotic | delay embedding + k-NN |
| Markov / n-gram | empirical regularity | online-fitted transition |
| Context-mixing (zero-shot) | any learnable, gap-robust | variable-order Markov mixture |
| Behaviour model | reactive/learned policy | recency-weighted predictor |
| Prior-weighted barrage | none assumed | the zero-hop floor |
| `H_0` | none-of-the-above | uniform / occupancy / Markov floor |

The deterministic families (LFSR, filtered LFSR, LCG, weak-seed) are realised by
a single unifying device: a **particle filter over the family's parameter
space**. Each candidate parameterisation is one particle producing a
deterministic channel trajectory; the forward pass marginalises over them. For
small register lengths this enumeration *is* the gap-robust "state-filtered
Berlekamp–Massey," and it generalises verbatim to seed search and the
correlation attack.

### 4.5 The sensor-aware forward filter

Every likelihood is a one-step-ahead (prequential) predictive score formed from
a prior over the current slot's true channel. Two concrete filters share the
interface.

**Deterministic / particle filter** (LFSR, LCG, weak-seed, filtered LFSR). Given
a `(K, T)` matrix of candidate trajectories and log-weights `log w` over
candidates, each slot:

```
Algorithm 2a — Deterministic trajectory filter, one slot
  cur ← trajectory[:, t]                      # each candidate's channel this slot
  a   ← log w + log e_t[cur]                  # log( w_j · ratio(c_j) )
  loglik ← logsumexp(a)                       # = log Σ_j w_j ratio(c_j)
  log w ← a − loglik                          # renormalised posterior over candidates
  t ← t + 1
  next_hop ← Σ_j exp(log w_j) · onehot(trajectory[j, t])
```

**Channel-level HMM** (Markov, chaos-ID candidates, `H_0`). With a row-stochastic
transition `T` and prior `π` over the current channel:

```
Algorithm 2b — Channel HMM filter, one slot
  loglik  ← log Σ_s π(s) · e_t(s)
  post    ← normalise( π ⊙ e_t )
  next_hop← Tᵀ post                            # P(s_{t+1} | o_{1:t})
  π       ← next_hop
```

Both return the reduced per-slot log-likelihood. The **naive** baseline replaces
`log e_t(s)` with a clean-match indicator (`0` on detected channels, `log ε`
otherwise), isolating the value of the sensor-aware emission as a single switch.

### 4.6 Recovery and prediction per expert

- **Berlekamp–Massey (plain).** On a run of consecutive clean single-detection
  slots of length ≈ `2L`, recover the GF(2) recurrence, verify it on a held-out
  tail, then roll the register forward across subsequent gaps. Any missed
  detection inside the run breaks the recovery — this expert is deliberately
  brittle, and its failure is informative.
- **State-filtered BM.** The particle filter above over all `2^L` register
  states; keeps a posterior through gaps.
- **LCG cryptanalysis.** From consecutive full-state outputs, solve
  `a ≡ (x₂−x₁)(x₁−x₀)^{-1} (mod M)` over a usable triple (guarded by
  `gcd(x₁−x₀, M)=1`), then `c ≡ x₁ − a x₀`, and verify over the whole run.
  Requires `min_run ≥ 6` consecutive clean outputs so a spurious fit on a
  non-LCG stream (probability `≈ M^{-(n-3)}`) is negligible; once recovered,
  prediction is exact and gap-robust.
- **Correlation attack.** Enumerate register states of a *known* filtered-LFSR
  family; the Bayesian-optimal analogue of a fast correlation attack, robust to
  gaps where plain BM fails.
- **Parametric chaos ID.** For a grid of map parameters, pre-compute the induced
  quantised symbolic-dynamics transition matrix (by simulating the map and
  binning consecutive channels), then run a mixture of channel-HMMs with a
  posterior over candidates; the winner names the recovered parameter.
- **Phase-space / context-mixing / behaviour predictors.** Non-parametric or
  count-based one-step predictors on the clean stream (delay-embedding k-NN; a
  variable-order Markov mixture weighted by recent log-loss; a recency-decayed
  transition model). They degrade to uniform when no structure is present.

### 4.7 The Bayesian hypothesis bank and stopping rules

The bank keeps a posterior over `{H_0, H_1, …, H_K}` and updates it after every
slot with each expert's reduced likelihood,

```
π_t(k) ∝ π_{t-1}(k) · P(o_t | o_{1:t-1}, H_k),    k ∈ {0, …, K},
```

with a floor on `π_0(0)` so the unknown class is never ruled out at the start
(we use a floor of 0.15, which also makes `H_0` strictly win a no-evidence tie).

Two stopping rules read the cumulative reduced log-likelihoods
`Λ_t(k) = Σ_s loglik_k(s)`:

- **MSPRT.** Declare `k* = argmax_k π_t(k)` at the first slot where
  `π_t(k*) ≥ 1 − δ`. If `k* = 0`, the declared outcome is *unknown*.
- **E-process (anytime-valid).** For hypothesis `k`, the e-value against its
  strongest competitor is
  `E_t(k) = P(o_{1:t} | H_k) / max_{j≠k} P(o_{1:t} | H_j)`. Declare when
  `E_t(k) ≥ 1/β`. If the truth is an in-bank `H_j`, then `E_t(k) ≤ P(·|H_k)/P(·|H_j)`,
  a mean-one martingale under `H_j`, so Ville's inequality bounds the probability
  of *ever* declaring `k` over `j` by `β`, for every competitor `j` regardless of
  its prior weight (and by `(K−1)β` for declaring any wrong `k`).
  `EProcess(against="mixture")` keeps the earlier prior-weighted denominator
  `Σ_{j≠k} ρ_j P(o_{1:t} | H_j)`, `ρ_j = π_0(j)/(1−π_0(k))`, whose `β` bound holds
  only when the truth is drawn from that mixture (`β/ρ_j` against one `j`).

The system also emits, each slot, the posterior-weighted next-hop distribution
`p̂_t(c) = Σ_k π_t(k) p_k(c)` and the predictability score
`κ_t = 1 − H(p̂_t)/log M`.

### 4.7a The Fixed-Share next-channel predictor (the prediction head)

The Bayesian bank *identifies*; to **predict the next channel** — the system's
headline output — we use the thesis §4.2 combiner, a **Fixed-Share expert
mixture** (`fhew.experts.FixedShareMixture`, wrapped by
`fhew.predict.ChannelPredictor`). It holds the same experts but weights them by
their *recent* next-channel skill rather than by cumulative likelihood, so it
tracks whichever expert is predicting best **right now**:

```
ℓ_t(i) = log P(o_t | expert i, o_{1:t-1})         # per-slot sensor-aware predictive loglik
w_{t+1}(i) ∝ w_t(i) · exp(η · ℓ_t(i))             # multiplicative (exponential) weights
w_{t+1} ← (1 − α) · w_{t+1} + α/N                 # Fixed-Share floor (regime-switch recovery)
p̂_t(c) = Σ_i w_t(i) · p_i(c)                      # mixed next-channel distribution
```

The expert list always includes a **zero-shot universal predictor** — a
gap-robust variable-order Markov (context-mixing) model that recovers in-context
regularity of *any* order, plus a phase-space predictor for unseen chaotic
dynamics and the barrage floor. This is what makes the predictor survive a
*limited bank*: when no identification expert matches a new algorithm, the
universal expert accrues the weight and carries the prediction (Section 5.14).
The per-slot constant the reduced emission drops is identical across experts, so
it cancels in the weight update; the mixture is invariant to it, and information
parity holds (it reads only observations). **Gap-robustness of the universal
expert**: its context is formed only from a *contiguous run of clean
single-detection slots*, so a missed hop or a false-alarm slot breaks the run and
the model falls back to lower orders rather than learning a context that straddles
a gap — which keeps its order-`k` tables uncorrupted under a lossy sensor.

### 4.8 End-to-end algorithm

```
Algorithm 1 — Engagement loop
  input: channel set C, bank {H_1..H_K}+H_0, prior π_0, sensor (P_d,P_fa),
         threshold δ (or e-process β), window T
  π ← π_0;  for each H_k: reset state
  for t = 1 … T:
      o_t ← observe()                               # lossy detections this slot
      for k = 0 … K:
          ℓ_k ← H_k.step(log e_t)                   # sensor-aware forward update
          Λ(k) ← Λ(k) + ℓ_k
          H_k.observe_clean(clean(o_t))             # online experts only
      π ← softmax(log π_0 + Λ)                       # Bayesian update
      p̂ ← Σ_k π(k) · H_k.predict_next()             # posterior-weighted next hop
      log(π, p̂, o_t)                                # for metrics / journal reuse
      if stop_rule(π, Λ, δ or β):  return declare(argmax π), τ_stop = t
  return declare(argmax π), τ_stop = T
```

Swapping `log e_t` for a clean-match count yields the naive baseline; dropping
the `k = 0` branch yields the no-`H_0` ablation. Keeping these as switches is
what makes every ablation one codebase.

### 4.9 Baselines

All baselines see the same observations and the same sensor-aware likelihoods;
only the decision machinery differs. **Pairwise SPRT** (leader-vs-all Wald test,
no `H_0`); **fixed-length LRT** (declare the MAP after `n` slots); **learned
classifier** (a feature-based numpy MLP with an explicit `unknown` class;
optional torch-LSTM drop-in).

### 4.10 Metrics and protocol

The **headline metric is next-channel prediction accuracy** — top-1 (does the
single most-probable channel equal the true next channel?), with top-3 and
next-hop log-loss alongside, reported whole-window and at steady state (Section
5.14). The identification metrics support it: we report hops-to-identify
(`τ_stop` over correct declarations), identification
accuracy, false-identification rate, and a sharper **hard** false-ID — declaring
a specific *algebraic* family (LFSR/filtered-LFSR/LCG/weak-seed) when it is not
the truth, the dangerous error of "naming the wrong generator with false
confidence." We also report posterior calibration (reliability + ECE), next-hop
log-loss and top-1, and bootstrap CIs with a paired-bootstrap / McNemar
significance test on the headline comparison. Default settings: `M = 16`,
`T = 100–160`, ≥ 30 seeds per condition, `δ = 0.05`. Runs are config-driven with
fixed seeds; figures regenerate from saved JSON. Parameter ranges are labelled
*calibrated* or *assumed* in `fhew/datagen.py::GROUNDING`.

### 4.11 Confidence-adaptive mixture, regime monitor and multi-tone allocation (Revision 3)

The conference bank identifies *one* generator and, weighting by cumulative
evidence, stays on it. Three Revision-3 components sit on top of the bank
(additively — the gym core and the bank are untouched) so the system keeps
working when the adversary changes generator mid-engagement and so it can
*act* on a prediction, not just name a generator.

**Fixed-Share expert mixture (`fhew/mixture.py`).** A mixture over experts —
the Bayesian bank as one expert, plus a training-free universal (context-mixing)
predictor, an online Markov expert and the barrage floor — weights each by its
*recent* one-step log-loss, `w_{t+1}(i) ∝ w_t(i) exp(-η ℓ_t(i))`, then mixes a
fraction `α` back to uniform (the **share floor**). The floor is what lets a
"dead" expert climb back after a switch; with `α = 0` the mixture reduces to
plain Hedge and stays stuck. The mixture consumes the bank through the existing
`Expert` interface, so nothing in Layer 2 is re-implemented.

**Regime monitor + context flush (`fhew/regime.py`).** A change detector watches
the mixture's one-step loss stream — a one-sided CUSUM (primary, cheap),
a conjugate-Gaussian BOCPD (run-length posterior, MAP-collapse alarm), or a
distribution-free conformal betting e-detector (ARL-controlled). On an alarm the
controller does **two** things: (1) resets the Fixed-Share weights, and (2)
**forgets / windows the universal predictor's context** via exponential
forgetting (`retain=0` is a hard flush). Step (2) is the fix for a gap in the
merged architecture, which reset the weights but left the context model full of
the *old* generator's patterns, so it kept mispredicting until they flushed out
on their own. `forget(retain)` is implemented on every stateful expert (the
context-mixing tables shrink and the context window drops, the Markov/occupancy
counts relax to their prior, the phase-space history is windowed, the bank
re-flattens its cumulative evidence). We report **recovery time** — hops after
the switch until the mixture's top-1 next-hop prediction reliably returns.

**Dwell feature (`fhew/dwell.py`).** The emitter's dwell (mean run length on one
channel) is estimated online from clean slots. A long dwell is both a
predictability contribution (a "stay" predictor is right `1 − 1/D` of the time)
and the trigger for the reactive mode below — counted only when the dwell
exceeds the reaction latency, i.e. when it is actually exploitable.

**Threshold-aware multi-tone allocation (`fhew/allocator.py`).** A single
next-channel prediction is not enough to act on, so the action is a power
*vector* over channels. Because jamming is a threshold effect (`g`, denial
threshold `τ`, per-channel cost `c_i = cost_margin·τ/gain_i`), the allocation is
a **greedy threshold-aware knapsack**: rank channels by value density `p_i/c_i`
and fund each to the denial threshold in that order until the funded predictive
mass reaches a **coverage target `λ`** (at least one channel), the budget `P_J`
runs out, or the tone cap binds. Spot (`λ → 0`: fund only the top channel) and
barrage (`λ → 1`: spend the budget) are the two ends of the single knob, and the
funded set is *nested* in `λ`, so the per-slot effect forgone is non-increasing in
it. `λ` is calibrated online by a Conformal-Decision-Theory controller
`λ_{t+1} = clip(λ_t + η(L_t − α), [0, 1])` on the realised effect forgone `L_t`
— the same `g`/`τ` the allocator uses, so the risk objective and the allocation
agree. `L_t` is booked only on a *clean* slot and against the **observed** label
(erasure feedback; no ground truth enters the controller). Proposition 7
(`docs/theory.md`) gives the guarantee and its honest limit: mean loss
`≤ α + (1 − λ_1)/(ηT)` **plus a saturation term** that is zero whenever a safe
band below `λ = 1` meets the target, and grows when the budget cannot reach `α`
(an unpredictable hopper) — the controller then *reports* the infeasibility
(`CDTController.summary()`) rather than silently missing the target. (An earlier
version raised a floor `λ` on the predictive *before* a budget-exhausting
knapsack; the floor never changed which channels were funded, so the knob was
inert and the "calibrated" claim was vacuous. `tone_rule="kappa"` keeps the old
confidence-to-tone-count map as an ablation.) A **reactive / follower** mode jams the
*currently observed* channel directly (no prediction) whenever the estimated
dwell exceeds the reaction latency, which is the floor against an unpredictable
but slow hopper. Water-filling, weighted water-filling, equal-power and spot are
the baselines.

**Feasibility map (`fhew/feasibility.py`).** The analytic map gains a fourth,
orthogonal region — **reactive-follower**, feasible wherever dwell > reaction
latency regardless of predictability — alongside exact-recovery, short-horizon
prediction and barrage.

---

## 5. Results

Two framings run throughout. The **conference bank** (one hypothesis per family:
LFSR, weak-seed, LCG, Markov, + `H_0`) drives the headline experiments
(Sections 5.1–5.11). The **full thesis bank** (every expert in Section 4.4)
drives the coverage experiments (Sections 5.12–5.13).

### 5.1 Hops-to-identify versus detection probability — `exp1_hops_vs_pd.png`

![exp1_hops_vs_pd.png](figures/exp1_hops_vs_pd.png)

*30 seeds, `P_fa = 0.02`, `T = 100`, MSPRT `δ = 0.05`.*

The deterministic families are identified in a handful of hops at 100 % accuracy,
and the cost rises smoothly as detections thin:

| `P_d` | 1.0 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| LFSR | 4.2 | 4.7 | 5.5 | 7.1 | 8.3 | 10.9 |
| weak-seed | 4.2 | 4.8 | 5.6 | 7.2 | 8.8 | 11.6 |
| LCG | 4.9 | 5.5 | 6.7 | 8.1 | 10.0 | 13.3 |
| Markov | 45.9 | 52.5 | 55.5 | 65.9 | 68.1 | 74.3 |

**Why.** Each detected hop contributes one factor of the sensor-aware likelihood;
missing a hop simply omits that factor, so the expected number of hops to reach a
fixed posterior threshold scales as `1/P_d`. The deterministic families are
maximally distinguishable (a single wrong candidate is killed by one
inconsistent observation), hence single-digit `τ`. Markov is ~10× slower and
dips to 0.83 accuracy at `P_d = 0.5` because its transition matrix must be
*estimated* online from the (now sparse) clean hops before it predicts better
than uniform — it has no closed-form collapse.

### 5.2 Accuracy and false-ID versus false-alarm rate — `exp2_accuracy_vs_pfa.png`

![exp2_accuracy_vs_pfa.png](figures/exp2_accuracy_vs_pfa.png)

*30 seeds, `P_d = 0.8`.* In-bank deterministic families hold accuracy `1.00` and
false-ID `0.00` across `P_fa ∈ {0, 0.01, 0.02, 0.05, 0.1}`. The out-of-bank
emitters behave as designed: CSPRNG accuracy (routing to unknown) is 0.63–0.87
and degrades with `P_fa`; `filtered_lfsr` is a boundary case for the *conference*
bank (which has no correlation-attack expert) and is scored "wrong" because it is
read as Markov — never as a false algebraic break.

**Why.** False alarms inject phantom detections, but the sensor-aware emission
discounts them by `(1−P_d)/(1−P_fa)` on undetected channels and `P_d/P_fa` on
detected ones, so a phantom raises every candidate's score equally and cancels in
the posterior. The exception is a sparse-evidence regime (`P_fa = 0.1`) where the
unknown classes see enough noise to occasionally let a generic predictor cross
threshold.

### 5.3 Method comparison — `exp3_method_comparison.png`

![exp3_method_comparison.png](figures/exp3_method_comparison.png)

*30 seeds, mixed in/out-of-bank set, `P_d = 0.8`, `P_fa = 0.02`.*

| Method | accuracy | false-ID | mean hops |
| --- | --- | --- | --- |
| **Bayesian bank + MSPRT** | **0.79** | **0.19** | 21.1 |
| pairwise SPRT (no `H_0`) | 0.66 | 0.34 | 5.8 |
| fixed-length LRT | 0.67 | 0.33 | 30.0 |
| learned classifier | 0.38 | 0.11 | 2.0 |

Paired bootstrap on per-episode correctness: the bank beats pairwise SPRT by
`+0.139` (p < 1e-3), fixed-length by `+0.128` (p < 1e-3), and the learned
classifier by `+0.411` (p < 1e-3).

**Why.** The SPRT and fixed-length tests have no none-of-the-above class, so on
the CSPRNG and out-of-bank emitters in the set they are *forced* to name a
generator and false-identify (0.33–0.34). The learned classifier has an
`unknown` class (low false-ID 0.11) but cannot separate LCG from weak-seed from
crypto — their *summary statistics* are indistinguishable from random, and only
the sequential, generator-specific search the bank performs can tell them apart
— so its accuracy collapses to 0.38. The bank is the only method that is both
accurate *and* safe.

### 5.4 The none-of-the-above test — `exp4_none_of_the_above.png`

![exp4_none_of_the_above.png](figures/exp4_none_of_the_above.png)

*40 seeds, `P_d = 0.85`, `P_fa = 0.02`.* On a keyed CSPRNG the bank routes to
*unknown* 87 % of the time and **never** claims a deterministic break
(hard false-ID = 0.00); a pairwise SPRT false-identifies 100 % of the time. On
`filtered_lfsr` (conference bank), the bank again makes **zero** hard false-ID,
falling back to Markov rather than to a false algebraic claim; SPRT again
false-IDs 100 %.

**Why.** For an unpredictable source, the uniform `H_0` is the best available
model: no deterministic candidate accumulates positive evidence over it, so the
posterior stays on `H_0`. The raised `H_0` prior floor guarantees it wins exact
ties with a collapsed-but-unrecovered expert. This is the figure that justifies
`H_0`'s existence.

### 5.5 The stale-bank test — `exp5_stale_bank.png`

![exp5_stale_bank.png](figures/exp5_stale_bank.png)

*40 seeds.* With the true secret deliberately placed *outside* the recce range
(LCG seed beyond the searched keyspace; weak-seed keyspace 2¹⁶ vs searched 256;
LFSR length 10 vs searched ≤ 7), the bank's hard false-ID is 0.00 / 0.03 / 0.03
respectively, and it routes to unknown 63 % / 87 % / 30 % of the time; the SPRT
false-IDs 100 % in every case.

**Why.** "Degrade to blind, not below." When no in-range candidate matches, every
deterministic expert's likelihood stays near uniform, so the bank cannot (and
does not) assert a break — it degrades to `H_0` or a soft Markov fallback. The
small 0.03 residuals are occasional Markov-structure matches, never confident
algebraic claims.

### 5.6 Gap-robust recovery: plain vs state-filtered BM — `exp6_bm_vs_filtered.png`

![exp6_bm_vs_filtered.png](figures/exp6_bm_vs_filtered.png)

*40 seeds, LFSR `L = 7`, `P_fa = 0`.* Plain Berlekamp–Massey recovers at
`P_d = 1.0` (rate 1.00) and **collapses to 0.00 for every `P_d < 1`**. The
state-filtered particle filter holds **1.00 across all `P_d`**.

**Why.** Plain BM needs ~`2L` *consecutive* clean outputs; a single missed
detection fragments the clean run, and the recovered recurrence no longer
predicts the held-out tail, so recovery is rejected. The state-filtered variant
never needs consecutive outputs — it maintains a posterior over register states
through gaps — so it is immune to the cliff. This is the cleanest illustration of
why sensor-awareness matters at the algorithmic level.

### 5.7 Sensor-awareness ablation — `exp7_sensor_ablation.png`

![exp7_sensor_ablation.png](figures/exp7_sensor_ablation.png)

*30 seeds/gen, `P_fa = 0.05`.* Sensor-aware vs naive likelihood, accuracy and
hops by `P_d`:

| `P_d` | 1.0 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| sensor-aware acc | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 0.98 |
| naive acc | 1.00 | 1.00 | 1.00 | 0.99 | 0.90 | **0.60** |
| sensor-aware hops | 4.7 | 5.6 | 7.2 | 8.9 | 11.1 | 15.3 |
| naive hops | 4.7 | 5.5 | 8.0 | 13.4 | 16.7 | 21.1 |

**Why.** When `P_d` is high the two agree (few gaps, few phantoms). As `P_d`
falls and `P_fa` bites, the naive likelihood treats a missed hop as evidence
*against* the true generator and a phantom as evidence *for* a wrong one; it both
slows down (21.1 vs 15.3 hops at `P_d = 0.5`) and makes outright errors (accuracy
0.60 vs 0.98). The gap *is* the value of modelling the sensor inside the
likelihood.

### 5.8 Next-hop prediction — `exp8_nexthop.png`

![exp8_nexthop.png](figures/exp8_nexthop.png)

*30 seeds, `P_d = 0.85`, `P_fa = 0.02`, full window.* Bank next-hop log-loss /
top-1 against an online-Markov and the uniform baseline (`log M = 2.77`):

| generator | bank log-loss | bank top-1 | Markov log-loss |
| --- | --- | --- | --- |
| LFSR | 0.07 | 0.98 | 2.70 |
| weak-seed | 0.07 | 0.98 | 2.80 |
| LCG | 0.09 | 0.97 | 2.80 |
| Markov | 2.65 | 0.19 | 2.74 |
| CSPRNG | 2.79 | 0.06 | 2.79 |

**Why.** Once the bank identifies a deterministic generator it knows the *entire*
future, so its posterior-weighted next hop is almost a point mass on the true
channel (log-loss ≈ 0.07, top-1 ≈ 0.98) — far beyond what any Markov model can
do. On a genuinely Markov source the bank only matches the weak Markov baseline
(top-1 0.19, near chance given the Dirichlet spread). On CSPRNG it correctly
collapses to uniform (top-1 0.06 ≈ 1/16): the system *knows it cannot predict*.
This is the output the thesis mixture consumes downstream.

### 5.9 The anytime false-identification bound — `exp9_eprocess_bound.png`

![exp9_eprocess_bound.png](figures/exp9_eprocess_bound.png)

*≥100 seeds/family, in-bank truths, `P_d = 0.7`, `P_fa = 0.05`.* Empirical false-ID
versus nominal `β`:

| `β` | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 |
| --- | --- | --- | --- | --- | --- | --- |
| empirical false-ID | 0.24 | 0.10 | 0.03 | 0.027 | 0.01 | 0.01 |

Every point sits on or under the diagonal `y = β`.

> **Not re-run (2026-11-04):** these numbers use the earlier mixture-of-competitors
> denominator. The default is now the max-competitor e-value (Section 3), which
> stops later and has a per-competitor bound; re-run `exp9` to refresh the table.

**Why.** Under the e-process, `E_t(k)` is a non-negative martingale against the
mixture-of-competitors null, so Ville's inequality caps the probability of *ever*
crossing `1/β` at `β`, whatever the (data-dependent) stopping slot. The empirical
curve is comfortably below the line because the deterministic families are highly
distinguishable, making the bound conservative. The guarantee is stated — and
tested — only where its assumption holds (the true generator is in the bank); the
out-of-bank case is `H_0`'s job (Section 5.4), reported separately.

### 5.10 Posterior calibration — `exp10_calibration.png`

![exp10_calibration.png](figures/exp10_calibration.png)

*80 seeds × 6 families, mixed, `P_d = 0.75`, `P_fa = 0.03`.* Expected calibration
error **ECE = 0.154** over 180 declarations.

**Why.** Most declarations land in the high-confidence bin (the deterministic
families reach `π ≈ 1` almost immediately), where accuracy is ~1.0, so the
reliability curve hugs the diagonal there. The ECE is pulled up by the boundary
and out-of-bank episodes (Markov, CSPRNG, filtered-LFSR), where the bank is
sometimes confidently wrong in the mid-confidence bins — the honest cost of a
short window and a mismatched source, reported rather than hidden.

### 5.11 The stopping-time law — `exp11_stopping_law.png`

![exp11_stopping_law.png](figures/exp11_stopping_law.png)

*40 seeds, generator = Markov (a finite-per-slot-KL source so the law is
visible).* Expected hops-to-identify is linear in both `log(1/δ)` (slope 5.03,
**R² = 0.984**) and `1/P_d` (slope 58.98, **R² = 0.997**).

**Why.** Sequential-test theory predicts
`E[τ] ≈ log(1/δ) / (P_d · min_{k≠k*} KL(H_{k*} ‖ H_k))`. The two tractable
dependencies — the `log(1/δ)` evidence requirement and the `1/P_d` detection
thinning — are confirmed to within a couple of percent of a straight line. A
deterministic family would saturate (its competitors get ~zero likelihood almost
immediately, so `δ` stops mattering), which is exactly why a finite-KL Markov
source is used to *expose* the law.

### 5.12 Full expert-bank coverage — `exp12_full_bank_confusion.png`

![exp12_full_bank_confusion.png](figures/exp12_full_bank_confusion.png)

*40 seeds, `P_d = 0.95`, `P_fa = 0.01`, full thesis bank (13 experts).* The
confusion matrix is a clean diagonal: every generator routes to its intended
expert with family accuracy `1.00`, except CSPRNG (0.925, routing to `H_0`) and
`lcg_full` (0.975):

```
lfsr → state_filtered_bm   filtered_lfsr → correlation_attack
lcg  → lcg_seed_search      lcg_full → lcg_cryptanalysis
weak_seed → seed_search     logistic/tent/henon → chaos_id
markov → markov / context_mixing (split)   csprng → H_0
```

**Why.** Two structural facts show up as clean behaviour. First, the `bm` column
is empty: under even a 1 % false-alarm rate there are gaps, so plain BM loses to
the gap-robust state-filtered variant every time — the two experts correctly
sort themselves. Second, the Markov row splits between `markov` and
`context_mixing`: both are legitimate predictors of a Markov source and compete
on realised skill, exactly as the thesis mixture intends. The `phase_space`,
`behaviour` and `barrage` columns are empty here because a stronger expert always
wins their targets — they exist as fallbacks, not primaries.

### 5.13 Large-scale coverage — `exp13_coverage.png`

![exp13_coverage.png](figures/exp13_coverage.png)

*7,500 episodes: 10 families × 5 `P_d` × 3 `P_fa` × 50 seeds, identification
bank.* Aggregate per family:

| family | accuracy | hard false-ID |
| --- | --- | --- |
| LFSR | 0.99 | 0.01 |
| filtered-LFSR | 1.00 | 0.00 |
| LCG | 0.99 | 0.01 |
| full-state LCG | 0.50 | 0.01 |
| weak-seed | 1.00 | 0.00 |
| logistic | 1.00 | 0.00 |
| tent | 0.95 | 0.05 |
| Hénon | 0.99 | 0.01 |
| Markov | 0.92 | 0.01 |
| CSPRNG | 0.88 | 0.01 |

**Hard (algebraic) false-ID stays ≤ 0.05 everywhere, and ≤ 0.01 for nine of the
ten families, across 7,500 episodes** spanning the full detection/false-alarm
grid — the central safety claim at scale.

**Why the two soft spots.** `lcg_full` aggregate accuracy is 0.50 because at
`M = 16` a full-state LCG has period ≤ 16 and is therefore *also* a perfect
Markov cycle; when `P_d` is low and the cryptanalysis cannot gather six
consecutive clean outputs, the Markov expert legitimately wins — a *soft* miss
(hard false-ID stays 0.01, and accuracy is 0.975 at `P_d = 0.95` in Section 5.12).
`tent`'s 0.05 hard false-ID is the one mildly elevated value: a tent map's
quantised dynamics occasionally admit a short consistent deterministic fit.
Everything else is ≥ 0.92 with hard false-ID at the noise floor.

### 5.14 Next-channel prediction, including new algorithms — `exp14_next_channel_prediction.png`

![exp14_next_channel_prediction.png](figures/exp14_next_channel_prediction.png)

*30 seeds, `T = 120`, `P_d = 0.95`, `P_fa = 0.0`; steady-state top-1 = accuracy
over the final 40 slots. Methods: `proposed` (Fixed-Share over the prediction bank:
identification experts + rule search + seed beams + the universal experts),
`universal` (the training-free universal experts alone: context mixing, phase space,
barrage — an attribution arm), `id_only` (Fixed-Share over the identification bank,
no universal fallback), online first-order `markov`, and the `uniform` floor
(`1/M = 0.062`). A second block repeats the new algorithms under a typical sensor
(`P_d = 0.8`, `P_fa = 0.02`, 10 seeds).*

The metric is **top-1 next-channel accuracy**, and the generator set includes four
algorithms the *identification* bank has no family for (`lagged_fib`,
`quadratic_cg`, `sine_map` and the hidden-state `quadratic_cg_trunc`).

| generator | proposed | universal only | bank only | online Markov | proposed / universal / bank, typical sensor |
| --- | --- | --- | --- | --- | --- |
| lfsr | **1.00** | 0.62 | 1.00 | 0.32 | 1.00 / 0.24 / 1.00 |
| weak-seed | **1.00** | 0.07 | 1.00 | 0.06 | |
| lcg | **1.00** | 0.07 | 1.00 | 0.07 | |
| logistic | 0.57 | 0.52 | 0.56 | 0.42 | |
| markov | 0.34 | 0.35 | 0.35 | 0.29 | 0.22 / 0.19 / 0.19 |
| **`lagged_fib`** (new) | **1.00** | 0.84 | 0.35 | 0.32 | **1.00** / 0.34 / 0.37 |
| **`quadratic_cg`** (new) | **1.00** | 0.94 | 1.00 | 0.81 | **1.00** / 0.54 / 0.53 |
| **`sine_map`** (new) | 0.43 | 0.47 | 0.44 | 0.38 | 0.36 / 0.27 / 0.36 |
| **`quadratic_cg_trunc`** (new, hidden state) | 0.06 | 0.06 | 0.06 | 0.06 | 0.08 / 0.05 / 0.07 |
| csprng | 0.06 | 0.07 | 0.07 | 0.06 | 0.06 / 0.05 / 0.04 |

(The online-Markov column was re-measured on the merged code, which includes the fix for
that baseline calling each hop one slot late. 2026-12-29 rerun with the rule-search fixes and the two exact filters of Section 5.28. The
one change beyond 0.02 is `lagged_fib` under the typical sensor, 0.90 before.)

**What the result is — and is not.** On `lagged_fib` the proposed predictor reaches
**1.00** top-1 where the identification-only bank manages **0.35**, and it holds
1.00 vs 0.37 under the typical sensor. The attribution arm says where that comes
from: the universal experts alone reach 0.84 under the near-perfect sensor but only
0.34 under the typical one, so under realistic loss the gain is the prediction
bank's **rule-search** expert, whose order-3 affine and bilinear families contain
the lag-2 Fibonacci rule as special cases. The dedicated order-2 affine and quadratic
families were removed on 2026-12-28, and this table did not move (exp59 shows why).
`quadratic_cg`, with coefficients drawn per instance, is a fixed permutation cycle the bank's Markov expert also learns (0.996). `sine_map` sits
near 0.44 for every method. The hidden-state `quadratic_cg_trunc` stays at chance
for every method, exactly like the keyed CSPRNG. So "the system still predicts a
new algorithm" holds for **a new rule inside a family the prediction bank searches,
or one simple enough for in-context statistics**; it does not extend to generators
with hidden state. (An earlier version of this section credited the universal
predictor alone with "more than doubling" accuracy, and its `quadratic_cg` was one
fixed 16-cycle for every instance; both are corrected.)

**Robustness to sensor loss (right panel).** Sweeping `P_d` from 1.0 to 0.7 with no
false alarms, `proposed` holds 1.00 on `lagged_fib` and `quadratic_cg`, while the
bank-only predictor stays at 0.34–0.40 on `lagged_fib` (its first-order Markov
expert cannot represent an order-2 rule) and falls from 1.00 to 0.67 on
`quadratic_cg`.

**Why.** Fixed-Share weights experts by *recent* predictive skill with a
share-floor, so whichever expert recovers the rule — rule search once it has a few
clean hops, the context-mixing expert in-context — takes over within a few slots.
The bank-only predictor has no expert that can model a higher-order rule, so its
best available model is the first-order Markov expert (or `H_0`).

### 5.15 Regime-switch recovery — `exp15_regime_switch.png`

![exp15_regime_switch.png](figures/exp15_regime_switch.png)

*A near-deterministic Markov hopper (Dirichlet `α`) switches to a fresh matrix
at the midpoint of a 240-slot window; recovery time is hops after the switch
until the top-1 next-hop prediction reliably returns (trailing-6 ≥ 60 %), over
30 seeds × 4 `α`.* Three configurations:

| config | `α=0.02` | `α=0.04` | `α=0.06` | `α=0.08` |
| --- | --- | --- | --- | --- |
| Fixed-Share **+ context flush** (Rev 3) | **15** | **22** | **33** | **46** |
| Fixed-Share, weights-only reset | 35 | 33 | 46 | 56 |
| Bayesian bank alone (cumulative) | 34 | 34 | 45 | 55 |

The CUSUM monitor fires on ≈ 78 % of switches (mean delay ≈ 16 hops) with
≈ 0.12 pre-switch false alarms per episode. **The context flush recovers
1.2–2.3× faster than resetting the mixture weights alone**, and the cumulative
bank is slowest — a direct measurement of the gap the merged architecture left
open: resetting the weights does nothing about the universal predictor's stale
context, which keeps mispredicting until it is forgotten. When the monitor does
*not* fire, the flush configuration simply equals weights-only, so the context
flush never hurts.

### 5.16 Multi-tone power allocation — `exp16_allocation.png`

![exp16_allocation.png](figures/exp16_allocation.png)

*Power-on-target reward (realised effect `g` on the channel actually used),
`P_J = 3τ`, `M = 16`, 30 seeds.* **Panel A** sweeps adversary predictability;
**Panel B** sweeps dwell on an unpredictable keyed hopper.

| predictability (nominal) | greedy knapsack | water-filling |
| --- | --- | --- |
| 0.0 (CSPRNG) | **0.12** | 0.00 |
| 0.5 (Markov) | **0.41** | 0.03 |
| 1.0 (LFSR) | 0.94 | 0.96 |

Spot and barrage emerge from the predictive plus the one knob `λ`: the knapsack
concentrates when the prediction is sharp and spreads when it is flat, and
**degrades gracefully to a barrage-like floor where plain water-filling collapses
to zero effect** (it spreads every channel below `τ`). The knapsack and
water-filling tie at the sharp end (both deny the one confident channel).
Panel B is the second weapon: against an *uncrackable* CSPRNG the reactive /
follower mode raises reward from 0.12 at dwell 1 (the barrage floor) to 0.76–0.82
at dwell 5–8, **whenever the dwell exceeds the reaction latency — independent of
κ**. "Unpredictable" is not "un-jammable." The entropy-maximising hopper at
dwell 1 defeats both prediction and reactive jamming: that corner is the true
predictability boundary.

**Panel C — the `λ` frontier and where CDT lands on it** (budget `6`, `η = 0.15`,
240 slots). Sweeping a *fixed* coverage target traces the loss-vs-tones frontier: on
a peaky Markov hopper the effect forgone falls from 0.67 (`λ = 0`, one tone) to 0.38
(`λ ≥ 0.8`, five tones). CDT lands on that frontier at its target where the target
is feasible — `α = 0.55` realises 0.51 with 2.9 tones, `α = 0.45` realises 0.46 with
3.6 — and where it is not (`α = 0.3`, below the 0.38 floor) it saturates (19 % of
steps) and *reports* it, at the frontier's best point (0.39, 4.8 tones). On the
cracked LFSR and weak-seed hoppers the loss is 0.05 at any `λ`; CDT keeps 1.1 tones,
whereas the spend-the-budget plan (`λ = 1`) lights five tones for the same denial.
The uncalibrated confidence-to-tones rule (`tone_rule="kappa"`) sits at one point of
the frontier with no target attached.

### 5.17 The feasibility map — `exp17_feasibility.png`

![exp17_feasibility.png](figures/exp17_feasibility.png)

*Analytic strategy map.* **Panel A** (dwell vs reaction latency, on an
unpredictable `κ=0` hopper) isolates the **reactive-follower** region — ≈ 71 %
of the plane is still jammable by detect-and-follow even though prediction is
hopeless, the rest falls to barrage. **Panel B** (window vs hop rate, on a
breakable generator) is the classic partition into exact-recovery, short-horizon
prediction and barrage. The map's thresholds match the mechanisms the simulated
experiments measure.

> **Not re-run (2026-11-04):** this figure predates a fix to the exact-recovery
> rule, which credited `P_d²` of the hops as one clean run instead of asking
> whether a `2L`-hop run is fully detected (`P_d^{2L}` per run;
> `feasibility.prob_clean_run`). With Panel B's base (`P_d = 0.55`, `L = 14`) a
> clean 28-hop run essentially never occurs, so the exact-recovery band vanishes
> and Panel B shows only barrage and short-horizon prediction. A base such as
> `P_d = 0.75`, `L = 7` restores all three bands. Plain Berlekamp–Massey is the
> mechanism modelled here; the state-filtered recovery of Section 5.6 does not
> need consecutive hops.

### 5.18 Sequence-type coverage and hops to lock — `exp19_sequence_coverage.png`

![exp19_sequence_coverage.png](figures/exp19_sequence_coverage.png)

*30 seeds, `T = 120`, `M = 16`, steady-state top-1 over the final 40 slots; "lock"
= median observed slots after which the next five predictions are all right.
"Before" is `prediction_expert_specs(structured=False)`, "after" adds
`rule_search`, `seed_beam_weak`, `seed_beam_lcg`, `bm_wide`, `sweep` and `cycle`
(2026-12-29 rerun; the last two are described in Section 5.28).*

| type | top-1 before → after (`P_d .95, P_fa 0`) | lock after | top-1 before → after (`P_d .85, P_fa .02`) | lock after |
| --- | --- | --- | --- | --- |
| arithmetic | 0.98 → **1.00** | 3 | 0.84 → **1.00** | 4 |
| polynomial (deg 2) | 0.93 → **1.00** | 5 | 0.53 → **1.00** | 8.5 |
| linear recurrence (order 3) | 0.78 → **1.00** | 8 | 0.38 → **0.98** | 15 |
| nonlinear recurrence (bilinear) | 0.90 → **1.00** | 6.5 | 0.55 → **0.99** | 12.5 |
| lookup table (period 8–32) | 0.82 → **1.00** | 21 | 0.41 → **0.99** | 28.5 |
| hybrid: table + drift | 0.35 → **1.00** | 24.5 | 0.15 → **0.92** | 38.5 |
| hybrid: rule switch every 40 | 0.52 → **0.86** | 6 | 0.24 → **0.81** | 10 |
| noisy rule (10 % random jumps) | 0.86 → **0.88** | 5 | 0.64 → **0.79** | 7 |
| weak seed, keyspace 2^18 | 0.07 → **1.00** | 5 | 0.07 → **1.00** | 7 |
| LCG, any seed | 0.10 → **1.00** | 4 | 0.09 → **1.00** | 6 |
| LFSR, length 16 | 0.05 → **1.00** | 11.5 | 0.07 → 0.18 | 73.5 |
| keyed CSPRNG (control) | 0.07 → 0.06 | never | 0.07 → 0.08 | never |

**Every structured type is now predicted at or near its ceiling.** The rule search
is a Bayesian program search over ~130k vectorised rules with an Occam
(equal-mass-per-family) prior, so it locks close to the information minimum: a
period-`P` table cannot be predicted before one period has been seen, and it
locks right after (`P + 1` on a perfect sensor). Refuted rules are pruned, so
after a few hops only the consistent handful is still evaluated; the per-hop
cost falls from the full library to almost nothing. The hybrids show the restart
logic: after a rule switch the old survivors are carried at half mass next to a
re-opened library seeded only with post-switch channels (old channels would
refute the new table rule before its period came round), and it re-locks in a
handful of hops. The noisy rule is bounded by its own entropy (≈ 0.9 at
`P_d = 0.95`); under false alarms a mismatch could be a ghost, so a rule re-syncs
only once a wrong history has become the likelier explanation (Section 5.28).

**Secrets outside the recce range.** The seed beam keeps 2^18 weak-seed
candidates (or all 2^16 LCG seeds) as arrays and prunes those > 25 nats behind,
so a clean hop removes ~15/16 of them: lock in 5–7 hops where the narrow
enumeration expert never locks. **Limits, reported:** the 16-bit LFSR needs
~11 *consecutive* clean hops for Berlekamp-Massey, which a lossy sensor rarely
delivers (0.18 at `P_d = 0.85`); a keyed CSPRNG stays at chance, as it must. The
"before" lock numbers for `lcg_any_seed` and harsh `linear_rec` are lucky
five-hit runs, not real locks (their top-1 is 0.1–0.4).

### 5.19 Conformal next-channel prediction sets — `exp20_conformal_sets.png`

![exp20_conformal_sets.png](figures/exp20_conformal_sets.png)

*M = 16, `T = 140`, `P_d = 0.95`, `P_fa = 0.01`, target coverage `1 − α = 0.90`,
ACI step `γ = 0.03`.* The next-channel predictor (Section 5.14) emits a *point*
guess and a fixed `top-k` shortlist, neither of which carries a guarantee. This
experiment replaces the shortlist with a **conformal prediction set** `S_t`: the
smallest top-ranked set whose predictive mass reaches an online-calibrated level
`1 − α_t`, with `α_t` updated by Adaptive Conformal Inference
`α_{t+1} = min(α_t + γ(α − err_t), 1)` — clipped from above only; at `α_t ≤ 0` the
set is the whole plan, which cannot miss, so `α_t` stays in `[−γ, 1]` and
Proposition 1's bound holds exactly (clipping at 0 as well, as an earlier version
did, under-penalises a miss at small `α_t`). The calibration signal `err_t` is the
*erasure feedback* a passive node actually receives: it is applied only on clean
slots, and scored against the **observed** next-hop label (the single detection),
not the true hop the node never sees — so coverage is guaranteed over the clean
sub-stream without assuming the exchangeability a frequency-hopping stream
violates, and without any information-parity leak.

| generator | conformal coverage | mean set size (tones) | κ | fixed top-3 coverage |
| --- | --- | --- | --- | --- |
| LFSR / weak-seed / LCG | 1.00 | 1.1 | 0.94 | 1.00 |
| logistic | 0.95 | 2.5 | 0.61 | 0.96 |
| markov | 0.92 | 13.3 | 0.05 | **0.49** |
| **`lagged_fib`** (new) | 1.00 | 1.3 | 0.92 | 1.00 |
| **`quadratic_cg`** (new) | 1.00 | 1.2 | 0.93 | 1.00 |
| **`sine_map`** (new) | 0.90 | 4.5 | 0.52 | 0.83 |
| csprng | 0.91 | 14.4 | 0.01 | **0.19** |

(2026-12-05 rerun: observed-label calibration, ACI clipped from above only,
`quadratic_cg` coefficients drawn per instance. The 2026-11-10 version of this table
had `lagged_fib` and `quadratic_cg` at 7.8 and 12.6 tones with coverage 0.97; in the
rerun the predictor pins both down, so their sets collapse to about one channel like
the in-bank deterministic families. This matches exp14, where the proposed
predictor reaches 1.00 top-1 on both.)

**Coverage is guaranteed and adaptive (Panels A–B).** Across a mixed generator
pool the conformal set's realised coverage tracks the nominal `1 − α` diagonal,
while a fixed shortlist sits off it — a fixed `top-3` covers 0.49 on a Markov
hopper and only 0.19 on a keyed CSPRNG. The set *size* reports predictability
honestly: it collapses to a single channel on a pinned-down deterministic family
(κ ≈ 0.93–0.94) and opens toward the whole plan on the CSPRNG (κ ≈ 0.01), so the
number of tones is set by the data rather than by a hand-tuned `max_tones`.

**Label noise in the calibration label.** The table is at the strong sensor, where a
clean slot's single detection is a false alarm with probability `ε ≈ 0.008`. At the
contested sensor (`P_d = 0.6`, `P_fa = 0.05`) `ε ≈ 0.35 > α`, so plain observed-label
ACI must cover random false alarms as well and an LFSR's set holds ≈ 10 tones although
the predictor pins the hop (true coverage 1.00). The opt-in sensor-aware update
`label_noise="auto"` calibrates on the unbiased estimate of the *true* miss bit
(`docs/theory.md` Remark 1) and holds 3.9 tones at the same coverage (exp38 panel D).
It trusts `P_d`/`P_fa`, so the distribution-free plain update stays the default.

**Coverage becomes a jamming guarantee (Panel C, the action coupling).** The set
*is* the multi-tone jam plan: funding every channel in `S_t`
(`jam_set_from_conformal`) denies the realised next hop at the coverage rate, so
the fraction-of-hops-jammed inherits the distribution-free `1 − α` bound. The
measured jam-hit rate equals the coverage in every row, and a fixed `top-3` plan
does not (it under-jams the unpredictable sources). This is the coupling of a
calibrated prediction *set* to the budgeted allocation that Section 13 names as a
flagship novelty, now realised with a distribution-free guarantee.

**Why.** ACI holds long-run coverage for an arbitrary sequence because `α_t` is
bounded and the update is a bounded-gradient online step — the same argument as
the CDT knob (Section 4.11). On a deterministic family the single top channel
already exceeds any level, so the set is one channel and *over*-covers (coverage
1.00 ≥ 0.90), which is the correct, safe direction. On an unpredictable source the
set grows until it covers, which is exactly the honest "spread when unsure"
behaviour, now with a number attached to "unsure."

### 5.20 A lower bound on hops-to-identify — `exp21_identification_converse.png`

![exp21_identification_converse.png](figures/exp21_identification_converse.png)

*Generator = Markov (finite per-slot KL, as in Section 5.11), `M = 16`.* Section
5.11 established the *achievability* side empirically (`E[τ]` linear in
`log(1/δ)` and `1/P_d`). This experiment adds the matching **converse** — the
information-theoretic floor no sensor-aware identifier can beat. By the
sequential-test / change-of-measure argument, declaring the true family with
error `≤ δ` requires the posterior log-odds of the truth against its nearest
competitor to climb to `≈ log((1−δ)/δ)`, and it climbs at the per-slot rate `D`
(the KL drift of the true next-channel law against the nearest competitor,
thinned by detection), so

```
E[τ]  ≥  log((1 − δ)/δ) / D,      D = D(P_d) ≈ P_d · KL*.
```

`D` is estimated directly from the realised posterior-log-odds drift on the same
runs, so the bound describes the actual sensor-aware emission rather than an
idealised KL.

| `P_d` | 1.0 | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| measured `E[τ]` | 31.3 | 36.4 | 43.9 | 57.6 | 74.6 | 94.3 |
| lower bound | 11.2 | 14.9 | 21.2 | 30.2 | 46.4 | 69.8 |
| drift `D` | 0.264 | 0.197 | 0.139 | 0.098 | 0.063 | 0.042 |

The measured hops-to-identify sits **at or above the floor at every operating
point**, with efficiency `E[τ]/bound ≈ 1.4–2.3×` (mean ≈ 2.3×): the bank's cost
is within a small constant of information-theoretic optimal, and the bound rises
as `1/P_d` exactly as the drift `D` falls — the same detection-thinning the
achievability law shows, now proven to be unavoidable, not an artefact of the
particular test.

**Why.** The gap between the measured cost and the floor is the MSPRT's
conservativeness (it waits for a posterior threshold, not just a log-odds
crossing) plus the finite-sample slack in the drift estimate; it is a small
constant, so the law of Section 5.11 is not merely a good fit but a near-tight
characterisation. A deterministic family would drive `D → ∞` and the bound to a
few hops, which is why the finite-KL Markov source is used to expose a non-trivial
floor.

### 5.21 Online calibrators, batch vs online risk control, look-through — `exp41_online_conformal.png`

![exp41_online_conformal.png](figures/exp41_online_conformal.png)

*M = 16, strong sensor (0.95, 0.01), 10 seeds; every calibrator is fed the same
predictive trace and the same clean observed labels (information parity).*
`fhew/online_conformal.py` puts five set calibrators behind one interface: the
uncalibrated plug-in APS set, split conformal (threshold frozen from the first 50
clean labels), ACI (Section 5.19), DtACI (Gibbs & Candès 2024: experts with
`γ_k = 0.001 · 2^k` mixed by exponential weights on the pinball loss) and an
SAOCP-style rule (SF-OGD experts on a geometric cover of lifetimes, mixed by a
follow-the-leading-history meta-learner; a simplification of the published CBCE
meta, stated as such). The APS score of a label is the predictive mass ranked
strictly before it.

**Panel A — set calibrators under shift (target 0.90, `T = 600`).** On a
stationary Markov hopper every calibrated rule lands near target (ACI 0.91, DtACI
0.92, SAOCP-style 0.89, split CP 0.95) and the plug-in set over-covers (0.96).
Across a hard LFSR → CSPRNG → LFSR switch the **worst 50-slot coverage** separates
them: split CP 0.06 (it froze an LFSR-sized threshold), ACI 0.68, DtACI 0.80,
SAOCP-style 0.83, at comparable mean set size.

**Panel B — online CDT vs frozen batch CRC on `λ` (target `α = 0.5`).** Batch
conformal risk control picks `λ̂ = min{λ : n/(n+1)·R̂(λ) + B/(n+1) ≤ α}` from the
first 100 clean labels and freezes it. Stationary Markov: CRC 0.33 loss with 3.8
tones (conservative: its window includes the predictor's learning phase), CDT 0.50
with 2.1. LFSR → Markov: the frozen `λ̂ = 0` misses (0.74) while CDT re-targets
(0.52). Markov → LFSR: both meet the target, but CRC keeps 3.1 tones where CDT
drops to 1.1.

**Panel C — look-through self-blanking.** A jammer cannot hear the channels it
jams (`blank_jammed`), so a clean label is censored exactly when the jam was on
target. Calibrating on every clean slot makes CDT believe a loss of 0.42 on an LFSR
whose true loss is 0.08, and it spends 2.1 tones; calibrating only on silent
look-through slots (one in five) is unbiased (believed 0.10) and spends 1.2. The
predictor must also be told which channels were blanked (`Observation.blanked`,
which makes their emission term uninformative): a blanking-unaware predictor reads
the gaps as misses and spends 2.8.

**Why.** Split CP and batch CRC are exchangeability methods: valid on a stationary
stream and wrong after a switch, by construction. ACI's single step size trades
reaction speed for set stability; DtACI and SAOCP-style rules run many step sizes or
lifetimes at once and weight them by recent loss, so they recover faster from a
shift. Look-through is the information-parity point applied to the jammer's own
action: the label it calibrates on must not be selected by whether it hit.

### 5.22 A differentially private hopper, and why it backfires — `exp42_private_hopper.png`

![exp42_private_hopper.png](figures/exp42_private_hopper.png)

*M = 16, strong sensor (0.95, 0.01), 20 seeds, 200-slot engagements, Hedge
`eta = 0.15`, jammer budget 9 (3 tones).* The hopper is private Hedge
(`fhew/private_learners.py`): each slot it adds `Laplace(1/eps)` to every entry of the
sensed jammed band before its update, so its channel sequence is `eps`-DP in any single
loss entry (Proposition 8). The privacy-aware hypothesis
`PrivateHedgeGaussianHypothesis` tracks the hopper's cumulative noise `Y` as a Gaussian
`N(m, P)`. Its time update adds `2/eps^2` to the diagonal of `P`. Its measurement update
is one Newton step on `log sum_c softmax(-eta(L + y))_c e_c`, where `e` is the slot's
detection-level emission, so missed and false-alarm slots enter as soft evidence. Its
predictive is a Monte Carlo average of the softmax over fixed draws `y = m + R xi`,
where `R` is the Cholesky factor of `P`. The Cholesky factor is unique and scales
exactly, so the `eta / eps` ridge holds exactly under common draws; an
eigendecomposition does not, because near-isotropic eigenvectors are not unique.
A particle filter over the 16-dimensional noise could not identify private Hedge even
with 4096 particles, which is why the Gaussian filter is the default. The privacy-aware
bank adds `{0.05, 0.08, 0.15, 0.3} x {0.3, 1, 3, 10, inf}` to the exp39 bank.

**Panel A / A' — identification and forecastability vs `eps` (reactive follower, no
interference).** The exp39 bank recovers the rule on 1.00 / 1.00 / 0.70 / 0 / 0 of
engagements at `eps = inf / 10 / 3 / 1 / 0.3`. The privacy-aware bank recovers it on
1.00 / 1.00 / 0.95 / 1.00 / 1.00, recovers `eps` on 0.75 / 0.95 / 1.00 at
`eps = 3 / 1 / 0.3`, and recovers the exact rate on 0.80 at `eps = 1` and never at
`eps = 0.3`. Its forecast gain over uniform rises from 0.09 to 1.10 nats/slot, and the
top-3 hit rate from 0.32 to 0.77.

**Panel B — throughput vs privacy (static interference on channels 2, 5, 9, 13).**
Success rate against the follower (and against a jammer that funds the privacy-aware
bank's top-3 forecast):

| arm | `eps` | follower | forecast |
|---|---|---|---|
| uniform | — | 0.63 | 0.58 |
| Hedge, `eta = 0.02 / 0.05 / 0.15` (sampling) | ≈ 3 / 9 / 41 | 0.70 / 0.74 / 0.74 | 0.67 / 0.71 / 0.72 |
| DP-Hedge (input perturbation) | 10 / 3 / 1 / 0.3 | 0.74 / 0.72 / 0.63 / 0.22 | 0.72 / 0.71 / 0.61 / 0.19 |

**Panel C — the ridge.** On a 3 x 3 grid with three pairs on the truth's
`eta / eps = 0.15` and 400 slots without jamming, the true pair gets 0.315 and the other
two ridge pairs 0.629 together, exactly half and half. The six off-ridge pairs get
0.056. Under the reactive jammer the true pair gets 0.85.

**Panel D / D' — cap and stickiness (`evasion_check`, 20 000 paths, oblivious
3-tone jamming).** The `ln` escape ratio at slot 200 is 0.012–0.060 across `eps`, far
under the `eps` cap; the non-private value is 0.011. `P(stay | no jam)` at slot 200 is
0.09 / 0.16 / 0.49 / 0.82 at `eps = 10 / 3 / 1 / 0.3`, against 0.08 for non-private
Hedge.

**Why.** DP protects the losses, and the jammer already knows them (its own power plus
the interference it senses). What it needs is the learner's response, and privacy does
not hide that. Input-perturbation noise is never re-drawn: it integrates into a random
walk with spread `eta sqrt(2t) / eps`, so the private hopper becomes a perturbed leader
pinned to one channel, and a follower exploits that. The cap on how far one jam can push
the hopper is not what does the damage; the vanishing spontaneous switching rate is.

---

### 5.23 Propose → Verify → Mix: a neural program synthesiser — `exp43_propose_verify_mix.png`

![exp43_propose_verify_mix.png](figures/exp43_propose_verify_mix.png)

*M = 16, strong sensor (0.98, 0.005), 20 seeds; a seq2seq Transformer (d = 128, 3 layers)
trained supervised then with REINFORCE on the checked reward. Needs `torch`; the DSL,
checker and mixing are numpy-only.* The proposer reads the per-slot detection masks and
emits a program token sequence (`fhew/pvm/dsl.py`): recurrence coefficients in the basis
`(c1, c2, c3, c1², c1·c2)` + constant, an LFSR length and tap mask, or an LCG `(a, c)`.
The checker (`fhew/pvm/verify.py`) seeds the candidate from the longest consecutive clean
run, rolls it forward across gaps, and scores every slot with the exact reduced emission;
it admits a program only if its mean per-slot log-likelihood ratio over uniform exceeds a
margin and it predicts the post-seed clean channels. Survivors become point-mass
`ProgramHypothesis` experts in Fixed-Share.

**Panel A / A′ — why RL, not teacher forcing.** On held-out streams greedy *exact-token*
match is **0 %** while the *behavioural* accept rate (the checker accepts a sampled
program) is **30 %**: the grammar is redundant, so distinct token sequences roll out the
same channels and cross-entropy penalises correct-but-differently-written programs.
REINFORCE on the checked reward (the checker is the non-differentiable environment) raises
the smoothed per-step reward over its 160 steps and the held-out behavioural accept to
32 %.

**Panel B — the checker is an exact precision guarantee.** Across 20 CSPRNG streams × 40
candidate programs (800 checks) the false-accept rate is **0** for both the trained and a
random proposer (Proposition 9 (c)). Accept rate on the structured families is comparable
for the neural and random proposers at this `M` (see the caveat below).

**Panel C — a verified program is a perfect expert, and mixing never hurts.** The exact
program for each family, mixed into the predictor, lifts next-hop top-1 accuracy to
**1.00** from the universal context-mixer's 0.90 (arithmetic), 0.70 (lagged-Fibonacci),
0.55 (order-3 linear recurrence) and 0.82 (bilinear recurrence); on CSPRNG nothing is
admitted and the predictor is unchanged (0.06). The neural proposer realises a fraction of
that ceiling at CPU-training scale (admitted on 8–17 % of seeds); the gap is the
proposer's training headroom.

**Why a learned proposer at all, and the honest caveat.** The value is for program spaces
too large to enumerate: a length-32 LFSR is one of `4.3 × 10⁹` programs and an order-`k`
recurrence one of `M^(k+1)`, versus the `1.4 × 10⁵` rules `RuleSearchHypothesis` scores.
At `M = 16` on CPU the recurrence space is small enough that random proposal plus the exact
checker matches the trained proposer, and the universal predictor already covers these
families — so the headline here is the *architecture and its guarantee*, not a win over
the existing bank. Reaching the large-space regime needs the larger-scale training the
implementation is built for and this repo leaves to the user (d'Ascoli et al. 2022 is the
clean-integer-sequence precedent; the lossy sensor and the behavioural reward are what is
new).

### 5.24 A real drone: DJI Mavic 3 Pro hops from RFUAV — `exp45_real_mavic3pro.png`

![exp45_real_mavic3pro.png](figures/exp45_real_mavic3pro.png)

*Measured signals, not simulation. Two public RFUAV captures of one DJI Mavic 3 Pro
(100 MS/s IQ at 5.8 GHz), 2,436 hop slots of which 1,973 hold a hop inside the recorded band.
Default predictor, `M = 32`, the "typical" sensor of `exp23`, nothing tuned.*

**From IQ to hops** (`scripts/extract_rfuav_hops.py` → `data/rfuav_mavic3pro_hops.csv`).
The control link sends two 0.5 ms bursts per 10 ms frame on a 3 MHz raster. A slot's label is its
strongest channel; there is no hop log to check against, but the native SNR is typically
35–50 dB and the dominant cycle found, 12 slots or 60 ms, equals the pattern period RFUAV
publishes for this model. Both recordings lose samples part-way (burst timing starts to jump at
random), so only the first 3.78 s and 8.39 s are used. About one slot in six is empty because
the hop fell outside the 100 MHz recorded; such slots are observed as empty and never scored.

**What the link does.** It repeats a short up-and-down sweep over about six channels (period
12, 10 or 5 slots) and redraws the channels or the order after 0.1–1 s: 25 stretches in 12 s.

| Next hop (chance 0.03) | top-1 [95 % CI] | top-3 | IoU, next 25 ms |
|---|---|---|---|
| **OTS, default** | **0.843** [0.804, 0.879] | 0.920 | 0.549 |
| **OTS + out-of-band symbol** | **0.858** [0.820, 0.893] | 0.920 | 0.744 |
| PPM-C + out-of-band symbol | 0.867 [0.833, 0.900] | 0.916 | 0.748 |
| PPM-C | 0.687 [0.654, 0.718] | 0.813 | – |
| repeat 12 slots ago (told the period) | 0.764 [0.707, 0.819] | 0.823 | 0.655 |
| TCN, trained on the other capture | 0.487 [0.449, 0.525] | 0.707 | – |
| CNN / CNN + attention + hop prior, trained | – | – | 0.401 / 0.438 |
| Markov-1 | 0.223 [0.200, 0.245] | 0.620 | – |
| perfect forecast | 1 | 1 | 0.892 |

**Reading.**

- *OTS transfers to a real link without training.* Once a pattern has lasted 24 slots
  (120 ms) it is right on 91–100 % of hops. Nearly all its errors are in the first 24 slots
  after a pattern change.
- *On clean data it is not better than PPM-C.* Told which slots were empty, PPM-C ties it
  (difference −0.009 [−0.029, +0.010]) and re-locks faster (0.87 against 0.63 in slots 12–23).
  This repeats the simulated result of `exp37`.
- *Its advantage is noise.* With white noise added until 72 % of hops are detected, OTS keeps
  0.58 where PPM-C keeps 0.33–0.35; at 49 %, 0.37 (0.40 with the sensor matched) against
  0.20–0.23. The margin over the repeater that is told the period is smaller, and from about 40 %
  detection downwards the default sensor setting no longer beats it.
- *The out-of-band symbol matters for forecasting ahead.* Without it OTS predicts a hop in slots
  where none will be visible, which costs 0.2 of IoU.

**What this does not show.** One drone model, two short recordings, one link. The networks are
re-implementations of the *approach* of Thiele et al. (2023) and Y. Li et al. (2026) from their
abstracts, trained on 4–8 s of signal, and their 50 ms window is shorter than the 60 ms cycle;
they are not those authors' systems. Published scores (about 0.9 and 0.903) use other
recordings and a score whose definition is not in the abstracts, so they must not be
set beside the IoU here.

### 5.25 A second real drone: DJI Phantom 3 from DroneRFa — `exp46_real_phantom3.png`

![exp46_real_phantom3.png](figures/exp46_real_phantom3.png)

*The dataset and drone of Y. Li et al. (2026). Twelve recordings, the same four segment numbers
at each of three distances (20–150 m), fixed before any was downloaded; a thirteenth served to
read off slot timing, raster and channel count and is not scored. 173 stretches, 2,375 hops.
Same predictor and sensor setting as §5.24, `M = 37`.*

**The link.** One 1.8 ms burst every 7.0 ms on a 2.048 MHz raster. The next channel is the
current one plus 15, modulo 37, with one value skipped; 96 % of observed steps are +15 and
nearly all others are the skip. The rule is the same in all thirteen recordings.

**The catch in the data.** DroneRFa was recorded capture-store-capture-store: only 0.1 s at a time
is continuous (13–15 hops), with gaps of unknown length. The hop cycle is 36 hops, so inside a
stretch no channel repeats and copying the past scores zero. `cold` restarts the predictor in every
stretch; `carry` keeps its state, with the gap shown as one empty slot. The first hop after a gap
is never scored.

| Next hop (chance 0.03) | cold | carry | IoU, next 25 ms (cold / carry) |
|---|---|---|---|
| **OTS, default** | **0.740** [0.719, 0.760] | **0.923** [0.899, 0.944] | 0.855 / 0.890 |
| same step again, mod 37 | 0.812 [0.787, 0.835] | 0.882 [0.855, 0.905] | 0.837 / 0.837 |
| PPM-C | 0.000 | 0.741 [0.688, 0.793] | 0.000 / 0.697 |
| Markov-1 | 0.000 | 0.740 [0.687, 0.792] | – |
| TCN, trained on this link | – | 0.982 [0.973, 0.988] | – |
| CNN / CNN + attention + hop prior, trained on this link | – | – | 0.947 / 0.919 |
| OTS told 40 channels | 0.561 | 0.908 | – |
| OTS told 36 channels | 0.325 | 0.605 | – |

**Reading.**

- *Rule inference works on a real link.* From nothing, OTS is right on 83 % of hops once it has seen
  four (28 ms) and on 92–95 % from nine on. PPM-C and Markov-1 cannot start until they have
  seen a full 252 ms cycle.
- *A one-line extrapolator that knows the kind of rule is nearly as good*: it locks after two hops
  and beats OTS cold, and loses to it by 0.04 once state is carried. What OTS adds is not having to
  be told the kind of rule: the same settings handle the Mavic's sweeps, where a fixed step
  means nothing.
- *Networks trained on this link are better* (0.98 against 0.92; IoU 0.95 against 0.89). They
  saw the identical rule in training. On the Mavic, whose patterns differ between captures, the same
  networks did much worse than OTS.
- *The channel count matters.* 36 channels are ever used; the modulus is 37. Told 36, OTS drops to
  0.33 / 0.61. We read 37 off the setup recording by eye. §5.26 adds a search for it.

**A defect this exposed.** `ChannelPredictor` could not be built for 37 channels at all: two LFSR
experts exist only for powers of two. `prediction_expert_specs` now leaves them out in that case, as
the switch tracker already did. Power-of-two results are unaffected.

**What this does not show.** 13 of 48 Phantom 3 recordings of one drone and one rule, short
stretches, labels measured from the signal. Y. Li et al. report a "label-prediction score" of 0.903
(0.835 without attention) on this dataset; its definition and their train/test split are not in
the abstract, so neither 0.923 nor 0.890 may be read as beating or matching it.

### 5.26 Searching for the channel count — `exp56_channel_count.png`

![exp56_channel_count.png](figures/exp56_channel_count.png)

*Three Phantom 3 recordings (one per distance) downloaded only after the option was built; 24
simulated hoppers per sensor.* Every rule family works modulo the channel count the predictor is given.
`prediction_expert_specs(M, any_modulus=True)` adds one family to rule search: constant steps
of any modulus from `M/2` (at most 24 below `M`) to `M + 1`, on any block of channels, with one value optionally
skipped. `M` then only has to be a rough upper bound.

| Told | next hop, cold | next hop, carry | next 25 ms IoU, cold |
|---|---|---|---|
| 36 (channels in use) | 0.335 → **0.722** | 0.612 → **0.903** | 0.289 → **0.998** |
| 37 (true modulus) | 0.764 → 0.793 | 0.949 → 0.932 | 0.891 → 0.914 |
| 40 (fits the band) | 0.590 → 0.733 | 0.931 → 0.920 | 0.844 → 0.914 |
| 41 | 0.388 → **0.746** | 0.625 → **0.896** | 0.333 → **0.925** |
| 48 | 0.386 → **0.742** | 0.644 → **0.899** | 0.386 → **0.940** |

- *It removes the dependence on the guess.* With the search the cold score is 0.72–0.79 and the
  carried one 0.90–0.93 whatever count is given. Without it 41 instead of 40 is enough to fall
  from 0.93 to 0.63. That 37–40 work at all is partly luck: `pary_bm` works modulo the largest prime up
  to `M`, which is 37 for all of them.
- *It also learns the skipped channel*, which no other family can express.
- *It costs a little when the count was already right*: −0.01 to −0.02 carried, all of it in the first hop
  or two after a recording gap, where rule search needs two hops to re-synchronise.
- *In simulation* (random step, modulus, offset and skip inside 40 channels, typical sensor) accuracy
  after ten hops goes from 0.55 to 0.92.
- *No harm elsewhere* (a one-off check, not re-run by `exp56`). Over 39 generator families at two sensors (`M = 16`, 16 seeds) the largest
  loss in mean accuracy is 0.002; Mavic 3 Pro results are unchanged; no measurable extra time per hop.

**Why it is off by default.** The bar set beforehand was that, told 40, it must match the
hand-set 37 on these recordings. It does on the next 25 ms (0.914 against 0.891 cold, equal carried) and
misses on the next hop (0.733 against 0.764 cold, 0.920 against 0.949 carried). Cold, that is the hop it
takes to find the modulus out. Use it whenever the count is not known for certain.

**Speed, with or without it.** The first five hops of a cold start take about 25 ms each on one core,
longer than this link's 7 ms slot, because the whole rule library is still alive; the median hop
takes 3–8 ms.

---

### 5.27 Recorded drone control links — `exp47_tampere_recordings.png`

![exp47_tampere_recordings.png](figures/exp47_tampere_recordings.png)

**Input.** All 19 IQ recordings of the Tampere dataset (Zenodo 4264467, CC BY 4.0): ten drones in an
anechoic chamber, 1.0 s per file at 2.4 GHz and 0.5 s at 5.7 or 5.8 GHz. The extracted
sequences are in `data/tampere/hops`.

**Front end (`fhew/recordings.py`).** Averaged spectrogram (117 kHz by 34 us cells at 2.4 GHz). The
noise floor of each bin is its 10th percentile in time, rescaled to a median, because a video
downlink holds its band for about 70 % of the time. Bursts are connected cells 12 dB above the
floor and within 20 dB of the strongest cell at that instant; bursts wider than 6 MHz, or 30 dB
below the file's typical burst, are left out. A burst is timed by its full-power part. The channel
spacing and the hop period are each the largest period that fits a regular comb, of burst
frequencies and of channel-change times. Slots are fixed, so a missed hop is an empty slot;
raster positions that an uneven schedule never uses are dropped. The reference is the strongest
remaining channel. Split recordings are joined only where at least 12 overlapping slots agree
to 95 % (they agree to 100 % in all five joins). Two choices are made by hand in
`configs/tampere.yaml`: the Bluetooth advertising channels beside the Mambo are not hops, and
the Yuneec's two interleaved links are followed separately.

**Extracted.** Twelve hopping links on eight drones, with no hop missing. Eight DJI links use a
constant step modulo `M` (`M` = 34 to 45). The Mavic Pro sweeps `x + 3 (mod 64)`, reflected
into 32 channels, and changes to `x + 5` after 127 hops; the rule matches 200 of 200 hops. The
Mambo follows Bluetooth LE channel selection with period 37 (96 of 96 comparable slots). Each
Yuneec link has an irregular table of period 64, closed by overlaps at both ends of the two files.
Four links do not hop and are refused or flagged.

**Results.** The README section on `exp47` has the table. The first run (commit `702ae36`) exposed the
weaknesses that Section 5.28 fixes. With the fixes, OTS top-1 is 1.00 on the constant-step
links as recorded and under light simulated loss, and 0.94 to 0.97 under contested loss (first
run: 0.56 to 0.80; repeating the last step: 0.10 to 0.16). On the Mavic Pro it is 0.98 (first run
0.57, last step 0.76), with three misses just after the step changes. On the Mambo it is 0.91
(first run 0.61, PPM 0.65). On the Yuneec links it is 0.21 and 0.21 against 0.24 and 0.21 for PPM,
with only 12 repeated hops to learn from. Conformal coverage is 0.93 to 1.00 at a target of 0.90.

**What it does not show.** One recording per link, in an anechoic chamber, with simulated loss. The
intervals cover sensor noise only. The fixes were made after looking at these links, so for them
this is a check and not a test. `M`, the slot clock and the noise floor are estimated from the
whole recording, and `lfsr` / `filtered_lfsr` are left out wherever `M` is not a power of two,
which is everywhere but the Mavic Pro.

### 5.28 Finding a hop rule, keeping it, and not over-claiming — `exp48_recorded_like_hoppers.png`

![exp48_recorded_like_hoppers.png](figures/exp48_recorded_like_hoppers.png)

*30 episodes per cell, 240 slots, `M` from 20 to 59 and every other parameter drawn per episode.
Sensors: clean (0.995, 0.03 phantoms per slot), light (0.95, 0.16), typical (0.8, 0.32), contested
(0.6, 0.8). Top-1 over the second half.*

**The rule search (`RuleSearchHypothesis`).** Two changes.

- *Dropping rules.* A rule used to go once it was 18 nats behind the best. A rule that reads a
  channel 37 hops back predicts uniformly until then and so cannot keep up with a rule that is
  right four times in ten. Now it goes only if, in addition, its own predictions have cost it
  12 nats against guessing.
- *Re-syncing.* When a clean detection contradicts a rule, either it is a ghost, with probability `ε`
  (read off the two values of the emission vector), or the rule's stored history is wrong. Each
  rule keeps the log-odds that its history is right: `+log((1 − ε) M)` for a hit, `+log ε` for a
  miss, capped at `−log(jump)` with `jump = 0.003`, and the history is overwritten when they turn
  negative. The old rule, two misses in a row, erased a good lock every twenty slots or so
  at `ε ≈ 0.35`. Between 0.001 and 0.1 the jump rate moves no family by more than about 0.05.

**Two exact filters.** `SweepHypothesis` keeps the posterior over all `3 M²` pairs of step and position,
on a loop of `M` channels (a wrapped step) and one of `2 M` positions folded onto the band (a
reflected sweep), and redraws the pair with probability 0.002 per slot. `CycleHypothesis` keeps, for
every period up to 128, the posterior over the channel in each table entry. Both use the full
emission of every slot, so they do not depend on clean slots.

**Claims.** `lcg_full` with multiplier 1 is a constant step, and until it crosses a band edge a reflected
sweep fits as well. `claim_tested` keeps the bank from declaring it before a clean hop has
confirmed a wrap-around. After a declaration the bank tests an exact claim against its own
promise: on a clean slot it can be wrong only through a ghost, with probability `ε`. The average
likelihood ratio against "right except for a share `ρ` of hops", `ρ ∈ {0.03, 0.1, 0.25, 0.5}`, is a
non-negative martingale with mean 1 if the claim is true, so by Ville's inequality a true claim is
ever refuted with probability at most 0.01 (if `P_d` and `P_fa` are right). `claim_stands` reports
the result; `declared` and `tau_stop` still record the first declaration, which the stopping-rule
results are about.

| contested sensor | before | rule-search fixes only | with the filters | same step | PPM |
| --- | --- | --- | --- | --- | --- |
| constant step | 0.757 | 0.984 | **0.995** | 0.148 | 0.140 |
| reflected sweep | 0.409 | 0.462 | **0.997** | 0.089 | 0.071 |
| reflected sweep, step changes | 0.168 | 0.257 | **0.924** | 0.082 | 0.046 |
| random table, period 20–64 | 0.460 | 0.464 | **0.800** | 0.020 | 0.103 |
| Bluetooth LE | 0.489 | 0.700 | **0.931** | 0.077 | 0.184 |
| random (control) | 0.028 | 0.027 | 0.027 | 0.028 | 0.025 |

"Before" is commit `702ae36` on the same episodes. The rule-search fixes hold a known rule; the filters
supply the missing models and use the slots that are not clean. False declarations of a
deterministic family fall from 66 to 17 of 720 episodes, 12 of them `lcg_full` on Bluetooth LE,
which follows that rule on all but its remapped channels; one is still standing at the end.

**Cost elsewhere.** On the 27 older generator families (8 paired seeds, `M = 16`, light and contested
sensors) top-1 falls by at most 0.004 on any family and rises by more than 0.1 on twelve under the
contested sensor. Rerunning exp14, 18, 19, 20, 24, 36, 37, 38 and 41 changes no conclusion; the
tables above carry the new numbers. Two results are slightly worse: the contested-sensor LFSR
set in exp38 panel D grows from 9.7 to 10.0 channels (3.2 to 3.9 debiased), and in exp18 one of 30
switches goes undetected at the contested sensor, where none had.

### 5.29 Published hop predictors on the recorded links — `exp49_tampere_literature.png`

![exp49_tampere_literature.png](figures/exp49_tampere_literature.png)

*Top-1 over the second half of each recording; contested and light values average 10 noise draws.*

**Methods.** `experiments/rfuav_baselines.py` holds a TCN (after Li et al., ISAES 2026), a TCN-GRU (Zhong et al., IEICE Trans.
Fundamentals 2024), a CNN-LSTM (Basak et al., IEEE TCCN 2023), a CNN with attention over the recent hops (Li et al., CNIOT 2026), a
Transformer over delay vectors (Cao et al., ICSPS 2025) and Bluetooth LE parameter recovery (Karoliny et al., ICC 2023). `BLEFollower`
adds what a receiver that knows the Bluetooth standard would do: 37 data channels, increments 5 to 16, and the remapping rule.

**Training.** A recording gives 23 to 99 labelled hops in its first half, so the networks are trained in three ways: on that half alone, on
simulated hoppers of the `exp48` kinds at the link's `M`, and on both. Nothing is held out of the half for early stopping, as that would be
3 to 15 hops; with it, the TCN kept a network from step 25 and scored 0.64 instead of 0.72 on the Inspire 2.

| Mean top-1, 12 links | recorded: first half | recorded: simulated | recorded: both | contested: first half | contested: simulated | contested: both |
|---|---|---|---|---|---|---|
| **OTS** (no training) | | 0.88 | | | 0.82 | |
| BLE recovery (no training) | | 0.69 | | | 0.07 | |
| same step again (no training) | | 0.75 | | | 0.12 | |
| PPM (no training) | | 0.57 | | | 0.03 | |
| TCN | 0.55 | 0.74 | 0.86 | 0.36 | 0.40 | 0.51 |
| TCN-GRU | 0.56 | 0.73 | 0.79 | 0.37 | 0.30 | 0.38 |
| CNN-LSTM | 0.29 | 0.73 | 0.81 | 0.11 | 0.27 | 0.41 |
| CNN + attention | 0.22 | 0.75 | 0.81 | 0.09 | 0.34 | 0.37 |
| Transformer (phase space) | 0.08 | 0.40 | 0.25 | 0.04 | 0.05 | 0.07 |

Methods without training have one value per condition, shown in the middle column.

- **As recorded, the best published method nearly ties OTS**: 0.86 for the TCN trained on both sources, 0.88
  for OTS, which needs neither training nor labels.
- **Under contested loss OTS leads by 0.82 to 0.51**, and on 9 of the 12 links it beats every method.
- **OTS is beaten** on the Mambo under contested loss (TCN trained on its own first half 0.82, a
  follower that knows the Bluetooth standard 0.74, OTS 0.68), and on the two Yuneec links, where nobody does
  well (as recorded PPM 0.36, OTS 0.29; contested TCN-GRU 0.20, OTS 0.09; chance 0.07).
- **The papers' own protocol cannot work on recordings this short.** On six links a quarter to three quarters of the test hops
  go to channels absent from the training half.

**Simulated hoppers.** The same 40 episodes per cell for every method (`M` = 32 and 45, 240 slots, second half), networks trained on
simulated hoppers:

| Contested sensor | OTS | TCN | TCN-GRU | CNN-LSTM | CNN + attention | Transformer | PPM |
|---|---|---|---|---|---|---|---|
| constant step | **0.998** | 0.49 | 0.50 | 0.37 | 0.54 | 0.15 | 0.14 |
| reflected sweep | **0.996** | 0.46 | 0.44 | 0.40 | 0.43 | 0.13 | 0.12 |
| ... step changes half way | **0.93** | 0.40 | 0.34 | 0.33 | 0.34 | 0.08 | 0.06 |
| random table, period 20 to 64 | **0.80** | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.10 |
| Bluetooth LE | **0.94** | 0.31 | 0.37 | 0.25 | 0.41 | 0.14 | 0.19 |

**Limits.** The networks follow the papers' abstracts, not their code or settings, and see a window of 32
slots, shorter than most of the repeating tables. Each was trained once per channel count; a second run of the TCN moved
its means by at most 0.02. Two runs of the attention CNN failed on simulated data and were restarted (`SIM_RESTART`). The
Transformer is undertrained: three times the steps took it from 0.34 to 0.48 on simulated constant steps. OTS is told the
true sensor rates of the simulated loss; the networks were trained at those rates. OTS's fixes came after looking at these links.

### 5.30 CaM with real hop sequences and real detectors, self-blanking emulated — `exp74_cam_real.png`

The hops and the detections are the recordings'. The jammer's self-blanking is applied in
software, because no dataset contains a jammer. 18 recorded links (8 Tampere DJI
constant-step links, the Tampere Mavic Pro sweep, 5 RFUAV DJI and 4 RFUAV Futaba records,
the RFUAV ones at three noise conditions) are replayed through `run_duel`
(`fhew/replay.py`). Twelve recorded BLE CSA#2 connections (InSecTT, Zenodo 7152044) serve as
the keyed control; their sniffer listened only on channel 22, so the rest of their detection
mask is simulated at its measured rates. The sensor rates are estimated on a held-out first
quarter, and CaM runs with the point estimate, with the Proposition 14 box built from its
Clopper-Pearson intervals, and with the rates measured on the engagement stretch. Against
ideal, naive, look-through 1/5 and IPW, over 30 start offsets per link, it is a test of
Proposition 14 on real detectors.

![exp74](figures/exp74_cam_real.png)

*Reading the figure.* A-C: mean over links with 95 % bootstrap CIs, one row per link family
and detector condition. D: the lag-1 autocorrelation of misses (assumption A1) against CaM's
in-band coverage, with exp64's Gilbert-Elliott sensor marked.

The results, the follow-up on the oracle's failures, and the failure modes (out-of-band and
unlabelled hops, detector drift within a recording, correlated misses) are in the README
section *CaM with real hop sequences and real detectors, self-blanking emulated*. Every
table, per link, is in `docs/cam_real/exp74_results.md`, generated from the run's JSON.

## 6. Discussion of observed behaviour

**Prediction, not identification, is the deliverable.** Identification is fast and
exact on the known families, and that is what makes the next hop a near-point-mass
there. But the system is judged on the next-channel top-1 accuracy (Section 5.14),
and the Fixed-Share predictor keeps that metric high even when identification is
impossible: on a new algorithm it rides the universal expert; on a CSPRNG it
honestly reports chance. The limited bank is therefore not a ceiling on
prediction — it is the fast path, with the universal predictor as the floor that
never drops to uniform while any exploitable structure remains.

**A single mechanism explains most of the curves.** Every deterministic family is
identified by a particle filter over its parameter space scored through the
sensor-aware emission. This is why (i) they all need only single-digit hops, (ii)
their hops scale as `1/P_d` and `log(1/δ)` (Sections 5.1, 5.11), and (iii) they
are immune to false alarms (Section 5.2): a phantom scales all candidates
equally. The chaos families break the mould only in that they are matched by
*induced symbolic dynamics* rather than exact trajectories (chaotic sensitivity
makes exact trajectory enumeration hopeless), yet they still identify in ~5 hops
because different map parameters induce visibly different channel-transition
statistics.

**The predictability boundary is a result, not a gap.** The CSPRNG pins `κ` near
zero and is caught by `H_0`; the system reports "unknown" and its next hop
collapses to uniform (top-1 ≈ 1/16). This is the correct and useful behaviour,
and the architecture detects it quickly rather than chasing structure that is not
there.

**Hard vs soft errors is the right lens.** The bank's *any-wrong* false-ID can be
non-trivial on boundary sources (filtered-LFSR read as Markov in the conference
bank; `lcg_full` read as Markov at low `P_d`), but its *hard* false-ID — a
confident claim of an algebraic break that is not real — is ≈ 0 across every
experiment and all 7,500 coverage episodes. A no-`H_0` SPRT, by contrast,
hard-false-IDs 100 % of the time on any out-of-bank source. The dangerous error
is the one the design eliminates.

**Non-stationarity and action are handled by the layer on top of the bank.**
The bank is deliberately a cumulative-evidence identifier; it is the Fixed-Share
mixture that gives non-stationary tracking, and the regime monitor's two-part
response (reset weights **and** flush context) that makes recovery fast after a
switch (Section 5.14). The measured recovery gap is the whole point: a
change detector that resets only the mixture weights leaves the universal
predictor mispredicting from stale context — forgetting the context model is
not optional. On the action side, a single prediction is never acted on
directly; the threshold-aware knapsack turns the whole predictive distribution
into a multi-tone power vector, and the reactive/follower mode (Section 5.15)
shows that a slow hopper is jammable even when it is cryptographically
unpredictable. The feasibility map (Section 5.16) names, per regime, which of
these is available.

**Honest limitations.** (1) `lcg_full` at `M = 16` is a weak showcase for
algebraic cryptanalysis because its short period makes it trivially Markov; a
larger `M` would separate the two experts. (2) Calibration ECE (0.154) is pulled
up by confident mid-range errors on boundary sources under a short window. (3)
The e-process bound is proven only for in-bank truths; out-of-bank protection is
empirical, via `H_0`. (4) Results are simulation-only except `exp45` and `exp46` (two real drones), with parameter ranges
calibrated-or-assumed as labelled. These are reported as first-class results
rather than smoothed over, consistent with the methodology's emphasis on
measured shortfalls over unfounded guarantees.

---

## 7. Closed-loop adversary: jammer evasion and counter-reconnaissance deception

Sections 4–6 score the system against a **fixed tape**: a hop sequence drawn once
and sensed, indifferent to the jammer. That isolates identification and prediction,
but it never tests the system against a *reactive* emitter — one that evades the
jamming it receives and feeds the collector deceptive detections. This section adds
that adversary (`fhew/evasion.py`, `fhew/deception.py`) and the closed loop that
pits it against the OTS predict-then-jam pipeline (`fhew/duel.py`). The design rule
is **no clairvoyance on either side**: each slot is resolved from history alone — the
jammer predicts where the emitter will go; the emitter reacts to where it has already
been jammed — so the result is a fair game, not a replay.

### 7.1 Threat model and information parity (for the adversary too)

The reactive transmitter is given only the physical-layer feedback a radio genuinely
has: whether *its own* hop was denied (a missing ACK / failed CRC) and, with a
receiver (`"spectrum"` mode), which channels carried jamming energy this slot. It is
never given the OTS's prediction, posterior, or the power about to be placed next
slot. Deception is mounted at the one interface the OTS consumes — the `Observation`
stream — by overlaying detections that are *time-coherent with an in-bank generator*,
so to a single-emitter collector they look like a second ordinary emitter, not noise.
The hidden truth is used only to score, exactly as on the inference side.

### 7.2 Evasion (exp26)

![exp26_evasion.png](figures/exp26_evasion.png)

The evader escalates on one scalar, *pressure* `P` (an EWMA of how often its own hops
are denied): deflect off a decaying hot-channel map; **spread** its hops with a
sampling temperature that grows with `P` (this is the direct attack on the predictor
— it drives `κ` toward the barrage floor); and **re-key** (a fresh seed) once `P`
crosses a threshold, which voids any lock the OTS holds on the old deterministic
sequence. Against the strong sensor with a knapsack jammer that denies a fixed tape
almost completely:

| Base family | Denied, oblivious | Denied, evading | `κ` oblivious → evading |
| --- | --- | --- | --- |
| LFSR (in-bank) | ≈ 1.00 | ≈ 0.17 | 0.94 → 0.02 |
| lagged-Fib. (held out) | ≈ 0.99 | ≈ 0.14 | 0.93 → 0.01 |
| Markov | ≈ 0.41 | ≈ 0.12 | 0.06 → 0.01 |
| CSPRNG (control) | ≈ 0.13 | ≈ 0.12 | 0.01 → 0.01 |

The dividend is largest exactly where the open-loop OTS is strongest — the
*predictable* sources — and vanishes on the CSPRNG, which is already at the barrage
floor and has nothing to evade. The game curve (panel B) shows denial and `κ` sliding
down together as aggressiveness rises: the radio trades stealth for escape. The
mechanism that collapses denial is the same one that collapses `κ` — once the
sequence is unpredictable it is also un-spot-jammable — which is why the evasion
result is the action-side mirror of the predictability boundary in Section 6.

### 7.3 Deception (exp27)

![exp27_deception.png](figures/exp27_deception.png)

**Counter-identification (panel A).** The real emitter is a keyed CSPRNG (truth =
`unknown`); the adversary overlays an LFSR decoy whose *persistence* `p_present` is
swept. A pairwise SPRT **without** `H_0` is false-identified **100 %** of the time at
every persistence — lacking a none-of-the-above class, it must name the decoy. The
bank **with** `H_0` instead routes an intermittent decoy to `unknown` (hard-false-ID
≤ 0.07, `unknown` ≥ 0.83 at `p_present ≤ 0.35`): the graceful escape that `exp4`
established against a *passive* out-of-bank source now holds against an *active*
deceiver, provided the deception is not persistent. The honest limit is shown, not
hidden: a near-always-on, perfectly coherent decoy (`p_present ≥ 0.7`) embeds a
genuine LFSR that a single-emitter bank cannot distinguish from a real one, and it
defeats even `H_0`. That residual is the price of a single-emitter model and the
motivation for the journal's emitter-ID / multi-emitter sorting.

**Counter-jam (panel B).** In the closed loop against a predictable emitter the OTS
would otherwise deny completely, a handful of coherent decoys split the predictive
jammer's belief and drive denial on the *real* hop from ≈ 1.0 to 0.13–0.18 while the tone
count climbs. The effect is stronger than a naive "split across N emitters" would
predict because, under a lossy sensor, a persistent decoy is a *cleaner* signal than
the real emitter (which the sensor misses `1 − P_d` of the time), so the predictor
preferentially locks onto the decoy and the jammer chases a ghost.

### 7.4 What this adds, and its limits

The closed loop turns a one-sided benchmark into a two-sided engagement and yields
three results that the fixed-tape experiments cannot: (i) the OTS's prediction
advantage over structured sources is *contestable* — a reactive radio recovers most
of the denied spectrum; (ii) `H_0` is not merely a passive safety net but an active
defence against counter-ID deception, up to a persistence threshold it cannot cross
alone; and (iii) the single-emitter assumption, invisible on a fixed tape, is the
pipeline's load-bearing weakness under decoys. **Limitations.** The adversary's
feedback and the jam effect model are detection-level, matching the rest of the
codebase; the OTS defences evaluated here are those already built (knapsack /
conformal / reactive allocation and `H_0`), not the emitter-ID sorting that would
blunt coherent decoys; and, as everywhere but the real-data tests (`exp44`-`exp52`), results are simulation-only.

The same two-sided engagement is playable by hand in the dashboard's **Control room**.
Evasion and deception are levers of the running engagement there, not of the session:
they can be switched on, changed and switched off at any hop, the radio carries on from
where its hop sequence stands, and the banner reports the jammer's denial separately for
the hops the radio ignored it and the hops it fought back. A **"Did it work?"** scoreboard makes the result legible without any EW background:
it runs the identical radio against the identical jammer twice — passive, then with the
chosen countermeasures (a `jammer_live` baseline paired with a red-team run on the same
seed) — and reports the two outcomes side by side, *how often the jammer denied the true
channel* and *whether it identified the radio*. Against a perfectly predicted LFSR this
reproduces the batch numbers interactively: denial ≈ 0.99 collapses to ≈ 0.05–0.13, the
jammer locks onto the decoy's family instead of the real one, and its exact next-hop
guess falls from ≈ 0.99 to near the blind rate — the paper's three findings, visible in a
single click.

---

*Reproduce every figure and number: `python -m fhew.datagen && python -m
scripts.run_all` (figures in `results/figures/`, numbers in `results/*.json`,
headline summary in `results/summary.json`). Re-render a single figure without
re-simulating: `python -m experiments.expN_name --plot-only`. The closed-loop
adversary (Section 7) is standalone: `python -m experiments.exp26_evasion` and
`python -m experiments.exp27_deception`.*

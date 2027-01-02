# Theoretical guarantees

Ten results that turn demonstrated behaviour into stated, checkable guarantees. Each is
stated for the system **as implemented** (the code paths are named), each has a
computable counterpart in `fhew/theory.py` (or the module it names), and each is checked
episode by episode: `experiments/exp35_theory_checks.py` (Propositions 1–3 and 7),
`experiments/exp21_identification_converse.py` (Proposition 4),
`experiments/exp39_learner_identification.py` (Proposition 5),
`experiments/exp40_inverse_game.py` (Proposition 6),
`experiments/exp42_private_hopper.py` (Proposition 8),
`experiments/exp43_propose_verify_mix.py` (Proposition 9) and
`experiments/exp57_switch_baselines.py` (Proposition 15).

Notation. Channels `C`, `|C| = M`; slots `t = 1..T`; true hop `c_t`; detection set
`D_t ⊆ C`; detection-level sensor with detection probability `P_d` and independent
per-channel false-alarm probability `P_fa` (`P_d > P_fa`). A slot is **clean** if
`|D_t| = 1`; its observed label is the single detection `ĉ_t`. `S` is the set of clean
slots, `S_T = S ∩ {1..T}`. The reduced emission is `e_t(s) = r_d = P_d/P_fa` if `s ∈ D_t`
and `r_u = (1-P_d)/(1-P_fa)` otherwise.

---

## Proposition 1 (conformal → denial transfer)

**Setting** (`fhew/conformal.py`). At slot `t` the system forms a set `S_t ⊆ C` for slot
`t+1`: the whole of `C` if `α_t ≤ 0`, otherwise the smallest top-ranked set of the
predictive with mass `≥ 1 − α_t`. Feedback is **erasure feedback with observed
labels**: if slot `t+1` is clean, `err_t = 1[ĉ_{t+1} ∉ S_t]` and
`α_{t+1} = min(α_t + γ(α − err_t), 1)`; otherwise `α_t` is held. The jam plan funds
every channel of `S_t` to its crossing cost `c_i` (`jam_set_from_conformal`), so a funded
channel's effect is `g(c_i) ≥ g* > 1/2`; the plan is *feasible* at `t` if
`Σ_{i∈S_t} c_i ≤ B`. `D_{t+1} = 1[g(power_t(c_{t+1})) ≥ 1/2]` is the realised denial.

**Proposition 1.** For every hop sequence — including one chosen adaptively by a
reactive adversary — and every sensor outcome, with `n = |S_T|` calibration steps,

```
(1/n) Σ_{t+1 ∈ S_T} D_{t+1}  ≥  1 − α − (α_1 + γ)/(γ n) − m_T/n − f_T/n,
```

where `m_T` counts clean slots whose single detection is a false alarm
(`ĉ_{t+1} ≠ c_{t+1}`) and `f_T` counts clean slots following an infeasible plan. Moreover
`E[m_T | n] = ε n` with

```
ε = (1−P_d)(M−1)P_fa(1−P_fa)^{M−2} / [P_d(1−P_fa)^{M−1} + (1−P_d)(M−1)P_fa(1−P_fa)^{M−2}].
```

*Proof.* (i) **`α_t ∈ [−γ, 1]`.** It starts at `α ∈ (0,1)`. The upper clip keeps it `≤ 1`.
If `α_t ∈ (0, γ(1−α))` a miss lowers it by `γ(1−α)` to `≥ −γ(1−α) ≥ −γ`. If `α_t ≤ 0`,
`S_t = C` cannot miss, so `err_t = 0` and it rises. (ii) **Telescoping.** Over the `n`
calibration steps, `α_{T+1} − α_1 = γ Σ (α − err_t) + Σ κ_t`, where `κ_t ≤ 0` are the
upper-clip corrections. Hence
`Σ err_t ≤ nα + (α_1 − α_{T+1})/γ ≤ nα + (α_1 + γ)/γ`. (iii) **Coupling.** On a clean slot
`t+1`, `1 − D_{t+1} ≤ err_t + 1[ĉ_{t+1} ≠ c_{t+1}] + 1[plan t infeasible]`: if the plan is
feasible and `c_{t+1} ∈ S_t`, the hop's channel is funded to `c_i`, so `D_{t+1} = 1`; if
`c_{t+1} ∉ S_t` then either the observed label is correct and `err_t = 1`, or it is a false
alarm. Summing over `S_T` and dividing by `n` gives the bound. (iv) **ε.** A clean slot
either detects the true hop and nothing else (`P_d(1−P_fa)^{M−1}`) or misses it and
false-alarms on exactly one of the other `M−1` channels; the sensor's randomness at slot
`t+1` is independent of the past and of `S_t`, so the mislabel indicators are i.i.d.
Bernoulli(`ε`) given cleanliness. ∎

**Corollary 1 (the erasure-feedback caveat, made explicit).** The guarantee is on the
clean sub-stream and holds for *every* sequence. It transfers to the full stream only if
erasures are not anti-correlated with misses. (a) If cleanliness of slot `t+1` is
independent of `(S_t, c_{t+1})` given the past with probability `π` — true for the
modelled sensor, where `π = P_d(1−P_fa)^{M−1} + (1−P_d)(M−1)P_fa(1−P_fa)^{M−2}` — then the
expected full-stream miss rate (with exact labels) is at most `α + (α_1+γ)/(γπT)`. (b) In
a stationary regime where covered and uncovered hops are clean with probabilities `π_1`
and `π_0`, a clean-stream miss rate `α` corresponds to a full-stream miss rate
`απ_1 / (απ_1 + (1−α)π_0)`, which is `≤ α` iff `π_0 ≥ π_1`. An adversary that can make
uncovered hops systematically harder to see — selective deception, emission control
timed to the jam — breaks the transfer (in the limit `π_0 → 0` every observed slot is
covered while every hop escapes). Look-through blanking that blinds the sensor on jammed
channels has the opposite sign (`π_1 < π_0`) and is conservative. (c) Feasibility is a
budget condition, not a statistical one: `f_T` is zero whenever `B ≥ Σ_i c_i`.

**Remark 1 (removing the label-noise term with a known sensor).** Proposition 1 calibrates
*observed* coverage, so when `ε > α` the set must also cover a uniformly random false
alarm `1 − α` of the time and grows toward the whole plan even when the true hop is
pinned down (exp38 panel D: about 10 tones on an LFSR at the contested sensor,
`ε ≈ 0.35`). If `P_d, P_fa` are known — the sensor-aware setting the identification
bank already assumes — replace `err_t` by

```
ê_t = (err_t − ε (M − |S_t|)/(M − 1)) / d,     d = 1 − ε M/(M − 1)
```

(`fhew.conformal.debiased_miss`; `label_noise="auto"`). Given the past, `S_t` and the
true hop, a false-alarm label is uniform on the other `M − 1` channels, so
`E[err_t | e_t] = d e_t + ε (M − |S_t|)/(M − 1)` and `E[ê_t | e_t] = e_t` for the
true miss bit `e_t = 1[c_{t+1} ∉ S_t]`. Since `ê_t ∈ [−ε/d, 1/d]`, steps (i)–(ii) go
through with `α_t ∈ [−γ/d, 1]` (at `α_t ≤ 0`, `S_t = C` and `ê_t = 0`), giving
`(1/n) Σ ê_t ≤ α + (α_1 + γ/d)/(γ n)` deterministically, and `Σ (ê_t − e_t)` is a
martingale with increments in an interval of width `(1 + ε)/d`, so by Azuma–Hoeffding,
with probability `≥ 1 − δ`,

```
(1/n) Σ e_t  ≤  α + (α_1 + γ/d)/(γ n) + ((1 + ε)/d) √(log(1/δ) / (2n))
```

(`fhew.theory.aci_debiased_miss_bound`). The `m_T/n` term is gone; the price is that the
guarantee is no longer distribution-free in the sensor: a wrong `ε` biases the
calibration by `O(|ε̂ − ε|/d)`. The plain update stays the default.

*Check of Remark 1 (exp58; an empirical check of true-hop coverage).* 4 emitters and a
hopper that always leaves the set when it can, 3 sensors, 30 episodes of 400 hops each,
`α = 0.1`, `δ = 0.05`: 0 of 450 episodes exceed the bound. The bound is loose
(0.18 / 0.21 / 0.33 at the strong / typical / contested sensor, against realised miss
rates of at most 0.13), so it is a sanity limit and the measured rates are the result. Debiasing
matters most against the adaptive hopper at the contested sensor (true miss 0.17 plain,
0.13 debiased). With a mis-stated sensor, over-stating `P_fa` four-fold raises the
lagged-Fibonacci miss rate from 0.05 to 0.15, above the target.

*Check (exp35, panel A).* 30 episodes × 5 emitters (incl. a reactive evader) × 2 sensors ×
2 budgets × 2 levels: the deterministic inequality holds in **100 %** of episodes. With
an ample budget at `α = 0.1` the clean-stream denial is 0.90–0.99 against bounds of
0.80–0.87, and the full-stream denial matches it (the modelled sensor satisfies (a)).
With a 3-tone budget the infeasibility term dominates, as it should.

---

## Theorem 2 (Fixed-Share regret on the erasure stream)

**Setting** (`fhew/experts.py`, `FixedShareMixture`). `N` experts report predictives
`p_{i,t}` for slot `t`; the mixture predicts `p̂_t = Σ_i w_t(i) p_{i,t}`. After the slot it
scores each expert by the *reported* forecast, `ℓ_t(i) = log Σ_s p_{i,t}(s) e_t(s)`, and
updates `v(i) ∝ w_t(i) e^{η ℓ_t(i)}`, `w_{t+1} = (1−α_s) v + α_s/N` (share `α_s`, rate `η`).

**The gap.** The textbook tracking bound (Herbster & Warmuth) controls the mixture's
log-loss on the *true* sequence `c_{1:T}`. A passive node never sees that sequence, and
the mixture is not driven by it: its weights move on the observation likelihoods. So the
textbook bound is not licensed for what the system optimises, and it does fail in
practice (exp35: 30–47 % of LFSR episodes at the strong / typical sensors).

**Theorem 2.** Let `δ = (1−P_d)P_fa / (P_d − P_fa)` and `Λ = log(r_d / r_u)`. For
`0 < η ≤ 1`, every observation sequence, and every comparator expert path `i_1..i_T` with
`k` switches,

```
Σ_{t∈S_T} −log(p̂_t(ĉ_t) + δ)  ≤  Σ_{t∈S_T} −log(p_{i_t,t}(ĉ_t) + δ)  +  Λ |M_T|
                                  + (1/η)[ log N + k log(N/α_s) + (T−1−k) log(1/(1−α_s)) ],
```

where `M_T` is the set of slots with two or more detections. Slots with no detection
contribute nothing. A data-dependent version replaces `Λ|M_T|` by
`Σ_{t∈M_T} [ℓ̃_t(i_t) − ℓ̃_t(mix)]` with `ℓ̃` the observation log-loss.

*Proof.* (i) **The mixture is a tempered Bayesian mixture over expert paths.** With
`P_{i,t} = Σ_s p_{i,t}(s) e_t(s)` (proportional to the expert's predictive probability of
the observation `o_t`; the factor common to all experts cancels), the weight recursion
is the forward algorithm of a hidden Markov model over the identity of the active expert,
with transition `(1−α_s)I + (α_s/N)11ᵀ` and emissions `P_{i,t}^η`. The prior probability
of a path with `k` switches is at least `(1/N)(α_s/N)^k (1−α_s)^{T−1−k}`. (ii)
**Concavity.** For `η ≤ 1`, `x ↦ x^η` is concave, so
`−log Σ_i w(i) P_i ≤ −(1/η) log Σ_i w(i) P_i^η`. Summing over `t`, the right side
telescopes into `−(1/η)` times the log of the tempered marginal likelihood, which is at
least `η Σ_t log P_{i_t,t} + log prior(path)`. Hence the observation log-loss of the
mixture is at most that of the comparator plus `(1/η)(−log prior(path))`. (iii)
**Splitting by slot type.** On an empty slot `e_t ≡ r_u`, so every `P_{i,t}` and
`P_{mix,t}` equal `r_u`: no regret. On a clean slot detecting `c`,
`P_t = r_u + (r_d − r_u)p(c) = (r_d − r_u)(p(c) + δ)`, so the observation log-loss is
`−log(p(c)+δ)` plus a constant common to all predictives. On a slot with `≥ 2`
detections, `P_t = r_u + (r_d − r_u) p(D_t) ∈ [r_u, r_d]`, so two predictives' losses
differ by at most `Λ`. Moving the multi-detection terms to the right-hand side gives the
theorem. ∎

**Remarks.** (1) If `P_fa = 0` or `P_d = 1`, `δ = 0` and every clean label is the true hop
(`P_fa = 0`), so the bound is on the true clean-slot log-loss and `M_T = ∅`. (2) The
smoothing `δ` is the price of false alarms: a clean slot can be a phantom, so the
observation likelihood never lets a predictive's loss exceed `−log δ`. (3) The regret
term still grows with the full horizon `T` (switches happen on unobserved slots too),
while the loss is summed over `|S_T| ≈ πT` slots — erasure dilutes the per-observed-slot
guarantee by `1/π`. (4) **Consistency is required.** The bound is for experts scored by
the forecast they reported. Building the check exposed one expert (Berlekamp–Massey,
also the LCG cryptanalysis expert) that recovered its register inside `observe_clean`
and then scored the next slot with a prediction it had not reported; the theorem failed
on 1 in 30 LFSR episodes. The mixture now scores every expert by its reported forecast,
and the BM experts report the recovered prediction immediately — after which the bound
holds on every episode.

*Check (exp35, panel B).* Light Fixed-Share predictor (`η = 1`, `α_s = 0.02`), 6 hopper
families × 3 sensors × 30 episodes: the corrected bound (minimised over all comparator
paths by dynamic programming) holds in **100 %** of episodes in both the data-dependent
and worst-case-`Λ` forms; the textbook bound on the true sequence fails in up to 47 %.

---

## Theorem 3 (predictability-boundary converse)

**Setting** (`fhew/generators.py`, `CSPRNGGenerator`). The keyed hopper emits
`c_t = F_K(t) mod M` with `F_K(t)` the first 64 bits of `SHA-256(K ‖ t)`, `K` a uniformly
random `λ`-bit key unknown to the jammer. Model `K ↦ SHA-256(K ‖ ·)` as a pseudorandom
function (PRF) with distinguishing advantage `Adv^prf(λ, q)` against `q`-query
polynomial-time adversaries. A jammer is any polynomial-time procedure that, at each
slot, chooses a power vector `x_t` with `Σ_i x_{t,i} ≤ B` from anything it has observed —
even the perfect past channel sequence.

**Theorem 3.** Let `G* = max_{x: Σx_i ≤ B} (1/M) Σ_i g(x_i)` (computable exactly; it is the
plan the allocator plays at `κ = 0`). For every such jammer and horizon `T`,

```
E[ (1/T) Σ_t g(x_t(c_t)) ]  ≤  G* + Adv^prf(λ, T) + M/2^64,
```

and likewise every next-channel predictor has `P[top-1 correct] ≤ 1/M + Adv^prf + M/2^64`.

*Proof.* Replace `F_K` by a truly random function `R`. The inputs `t = 1..T` are distinct,
so `R(t)` are i.i.d. uniform 64-bit strings, independent of everything the jammer saw
before slot `t`; reducing mod `M` gives a channel whose law is within total-variation
`M/2^64` of uniform (exactly uniform when `M` is a power of two). Hence, conditional on
the past, `E[g(x_t(c_t))] ≤ (1/M)Σ_i g(x_{t,i}) + M/2^64 ≤ G* + M/2^64`, and averaging over
`t` gives the bound for `R`. Now suppose the bound failed for `F_K` by more than
`Adv^prf(λ, T)`. A distinguisher with oracle access to `F_K` or `R` simulates the whole
engagement (computing `c_t` from its oracle at the counter values, running the jammer,
evaluating `g`) and outputs the realised average denial, a `[0,1]` statistic. Its
expectations under the two oracles differ by more than `Adv^prf(λ, T)`, a contradiction.
Top-1 accuracy is the special case `g(x) = 1[x > 0]`, `B` = one channel. ∎

**Consequences.** (1) Against a keyed CSPRNG, no history-dependent strategy beats the best
*history-independent* one: the barrage-like allocation of `G*`. The system's behaviour as
`κ → 0` — its predictive flattens and the knapsack spreads the budget — is therefore
optimal, not a failure; the remaining lever is reconnaissance that shrinks the effective
channel set (which shrinks `M` in `G*`), or reactive jamming when the dwell exceeds the
reaction latency (which reads the *current* hop and is outside this theorem's model). (2)
For a truly random hopper the bound holds with `Adv^prf = 0`: information-theoretic, not
computational.

*Check (exp35, panel C).* `M = 16` and `M = 64`, 30 episodes: top-1 of three predictors
lies within 95 % CIs that contain `1/M`; the OTS knapsack and conformal jammers deny
0.167 [0.159, 0.177] vs `G* = 0.172` at `M = 16` and 0.0439 [0.039, 0.049] vs
`G* = 0.0433` at `M = 64` — the ceiling lies inside the CI, as the theorem predicts.

---

## Proposition 4 (identification converse) and its achievability

**Setting.** `P`: a first-order Markov hopper with transition matrix `T`; `Q`: a uniform
i.i.d. hopper (whose correct answer is *unknown*; a keyed CSPRNG is computationally
indistinguishable from it). Both are observed through the detection-level sensor. An
identifier is a stopping time `τ` and a decision; it is `δ`-correct if it errs with
probability at most `δ` under both `P` and `Q`.

**Lemma (sensor contraction).** Let `W(D | c)` be the detection-level sensor channel. For
any two hops `c ≠ c'`, `W(·|c)` and `W(·|c')` differ only in the indicators of `c` and `c'`
(every other channel false-alarms identically): under `c` they are independent
`Bernoulli(P_d)` and `Bernoulli(P_fa)`, under `c'` the reverse. Their total-variation
distance is therefore `P_d − P_fa`, which is the Dobrushin coefficient `η_TV(W)`. By the
strong data-processing inequality (`η_KL ≤ η_TV`; Cohen, Kemperman and Zbăganu 1998), for
any two predictives `π, π'` of the next hop,
`KL(πW ‖ π'W) ≤ (P_d − P_fa) · KL(π ‖ π')`. (A missed hop is not a pure erasure here --
the true channel never false-alarms, so its *absence* carries a little information --
which is why the constant is the Dobrushin coefficient rather than `P_d` alone.)

**Proposition 4.** Every `δ`-correct identifier satisfies

```
E_P[τ]  ≥  kl(1−δ, δ) / D_max,     D_max = (P_d − P_fa) · max_s KL(T_s ‖ uniform)
                                          = (P_d − P_fa)(log M − min_s H(T_s)),
```

with `kl` the binary relative entropy (`kl(1−δ, δ) ≥ log(1/(2.4δ))`).

*Proof.* Let `Λ_t = log dP/dQ (o_{1:t})`. The change-of-measure (transportation) lemma
gives `E_P[Λ_τ] ≥ kl(P(E), Q(E))` for any `F_τ`-measurable event `E`; taking `E` = "declare
Markov" gives `≥ kl(1−δ, δ)`. The increment `λ_t` has conditional mean
`KL(P(o_t | o_{<t}) ‖ Q(o_t))`, the KL between the two observation predictives. Under `P`
the next hop's predictive is `bT` for the filtered belief `b`; under `Q` it is uniform `u`.
By the lemma and convexity of KL in its first argument,
`KL ≤ (P_d − P_fa) KL(bT ‖ u) ≤ (P_d − P_fa) Σ_s b_s KL(T_s ‖ u) ≤ D_max`. By optional stopping (Wald),
`E_P[Λ_τ] ≤ D_max E_P[τ]`. ∎

Lai's asymptotic version replaces `D_max` by the KL *rate* `D = lim (1/t) E_P[Λ_t]`:
`E_P[τ] ≥ (1 + o(1)) log(1/δ) / D` as `δ → 0`.

**Achievability (exp21, 40 seeds).** The *oracle* SPRT — Wald's test with the true models,
the converse's own setting — needs 1.4–2.1× Lai's bound across `δ ∈ [0.005, 0.2]` and
`P_d ∈ [0.5, 1]`: the converse is essentially tight for a test that knows `T`. The bank's
MSPRT needs 9–16× Lai's bound and 14–47× the non-asymptotic bound: it pays a **6.6–8.6×
price for learning `T` online** from the lossy stream (240 free transition probabilities
at `M = 16`). Two honest notes: (1) the earlier "≈1.3–2.7× of optimal" figure compared
the bank with its *own* posterior log-odds drift, which is not a converse; against a
true converse that range belongs to the oracle test, not the bank. (2) At the smallest
`δ` the bank's measured error under `P` (2.5 %, one seed in 40) exceeds the nominal `δ`;
the bound remains valid because it is decreasing in `δ` (`E[τ] ≥ bound(δ) ≥
bound(δ_eff)`).

## Proposition 5 (learning-rule identifiability under persistent excitation)

**Setting** (`fhew/learners.py`). The emitter runs a no-regret / bandit learner over the
`M` channels, driven by the feedback a jammer induces. A learner-hypothesis in the bank
replays the learner from the observed hops and the jammer's own committed power, and is
scored by the detection-level likelihood (Prop. 1's emission). Consider the
full-information **Hedge** learner, `logw_t = -eta * L_t`, `L_t = sum_{s<t} loss_s`,
`p_t = softmax(logw_t)`, where `loss_s in R^M` is the sensed jammed band at slot `s`.

**Proposition 5.** Two rates `eta != eta'` induce the same hop law `p_t` at every slot
*iff* the cumulative loss `L_t` is constant across the effective arms at every slot --
i.e. the jamming is not *persistently exciting*. Equivalently, the per-slot Fisher
information of `eta` is `Var_{p_t}(L_t)`, which is zero exactly on the unexcited slots.
Hence `eta` (and, a fortiori, the rule) is locally identifiable iff the excitation
`E = (1/T) sum_t [max_a (1-g(x_t))_a - min_a (1-g(x_t))_a] > 0`.

*Proof.* `d/deta log p_t(a) = -(L_t(a) - E_{p_t}[L_t])`, so the score is zero for all `a`
at slot `t` iff `L_t` is constant across the support, and then the slot's Fisher
information `Var_{p_t}(L_t) = 0`. If every slot's loss is flat across arms, `L_t` is flat
for all `t` and `p_t = softmax(-eta * const) = uniform` for every `eta`, so the law does
not depend on `eta`; the total Fisher information `sum_t Var_{p_t}(L_t)` is zero. Conversely
one exciting slot gives a positive-variance term. A flat loss across arms is exactly
`E = 0` (the per-channel denial is the same on every arm). ∎

**Consequence for the probe (component 1).** This sharpens active probing
(`fhew/probe.py`) from "reactive vs deterministic" to **optimal input design for
identification**: to identify a learner's rate, the probe should *maximise* the loss
spread `Var_{p_t}(L_t)` it induces -- jam the channels the learner currently favours, so
its weights are forced to move at an `eta`-dependent rate. A jammer that never jams, or
jams every channel equally, learns nothing about `eta`.

**Remark (gain-based EXP3 self-excites).** EXP3's importance-weighted *gain* update
`logw[a] += eta * r_a / p_t(a)` moves the weights even under constant reward `r` (the
chosen arm's inverse-probability gain is larger when it is less likely), so the weight
path depends on `eta` without any jamming. EXP3's rate is therefore identifiable even at
zero excitation -- confirmed in exp39, where EXP3 is recovered under a null jammer while
Hedge is not.

*Check (exp39, panel B; `fhew.theory.hedge_fisher_information`).* With a reactive jammer
(excitation ~0.9) Hedge's rate is recovered on 50--75% of engagements; with no jammer
(excitation 0) on 0% -- the rule family itself becomes unidentifiable. EXP3 is recovered
in both. The Fisher-information formula is zero on a flat loss sequence and positive on an
exciting one.


## Proposition 6 (inverse-game utility recovery with a finite-sample guarantee)

**Setting** (`fhew/inverse_game.py`). The emitter faces per-slot per-channel features
`Phi_t in R^{M x d}` (minus sensed jam exposure, stickiness to its last channel, a
reconnaissance preference) and plays the entropy-regularised best response to the latent
utility `U_theta(p) = <theta, Phi_t^T p> + tau H(p)`, i.e. the quantal response
`p_t = softmax(Phi_t theta / tau)`, `theta >= 0`. We observe the realised hops on clean
slots and recover `theta`.

**Proposition 6 (recovery is a convex MLE with a Rademacher guarantee).** The negative
log-likelihood `(1/n) sum_t [logsumexp(Phi_t theta/tau) - (Phi_t theta/tau)(c_t)]` is convex
in `theta`, so `recover_qre_mle` is globally optimal. Let `R = max_t ||Phi_t||_{2,inf}` be the
feature radius and `B` a bound on `||theta||`. With probability `1 - delta` over the `n`
clean slots, for every `theta` in the ball,

```
E[ -log p_theta(c | Phi) ]  <=  (1/n) sum_t -log p_theta(c_t | Phi_t)
                                + 2 (R B / tau) / sqrt(n)  +  (R B / tau + log M) sqrt( ln(1/delta) / (2n) ).
```

*Proof.* Convexity is that of multinomial logistic regression (the log-partition is convex
and the linear term is affine in `theta`). For the bound, the per-slot loss
`l_theta(Phi, c) = logsumexp(Phi theta/tau) - (Phi theta/tau)(c)` is `(1/tau)`-Lipschitz in the
score vector `Phi theta` and bounded in `[0, R B/tau + log M]`. The standard symmetrisation
+ Talagrand contraction bound gives, for the linear score class `{x -> <theta,x> : ||theta|| <= B}`
with features of norm `<= R`, empirical Rademacher complexity `<= R B / sqrt(n)`; contraction
passes the Lipschitz loss through at factor `1/tau`, and McDiarmid on the bounded loss adds
the confidence term. ∎

**Identifiability.** `theta_k` is identifiable only if feature `k` *varies across channels*
on the observed slots: a feature constant across channels is an additive constant in the
softmax and cancels (so a flat reconnaissance prior leaves its weight unrecoverable; the
emitter uses a non-uniform prior in exp40). Collinear features (e.g. a jammer that makes
"avoid" track "stickiness") are jointly but not individually identifiable; prediction is
unaffected, which is why the guarantee is on held-out log-loss.

**Monotone inverse VI (the equilibrium form).** With a quadratic interaction
`U_theta(p) = <theta, Phi^T p> - 1/2 p^T Q p + tau H(p)` the play solves a variational
inequality with operator `F(p) = -Phi theta + Q p + tau(1 + log p)`; `F` is monotone (the VI
has a unique solution, so the inverse problem is well-posed) iff `Q + tau diag(1/p) ⪰ 0`,
for which `Q ⪰ 0` is sufficient -- a linear matrix inequality. `recover_monotone_ivi`
minimises the VI residual subject to the LMI by projected gradient onto the PSD cone, a
self-contained SDP; the recovered game is monotone (`eigmin(Q) >= 0`) and its forward VI
reproduces held-out play (exp40, panel D).

*Check (exp40).* The MLE error falls like `1/sqrt(n)` (panel A); the held-out log-loss gap
stays below the bound at every `n` with both shrinking like `1/sqrt(n)` (panel B); the
receding-horizon Tikhonov estimator tracks an objective that switches from jam-averse to
sticky mid-engagement (panel C); the monotone-IVI SDP recovers a PSD interaction predicting
held-out play to `~0.002` (panel D).


## Proposition 7 (CDT risk control on the allocation knob, with saturation)

**Setting** (`fhew/allocator.py`, `fhew/duel.py`). The knapsack plan for slot `t` is
`x_t(λ) = greedy_knapsack(p_t, λ)`: rank channels by `p_{t,i}/c_i` and fund them, in that
order, until the funded predictive mass reaches `λ` (at least one channel), the budget
`B` runs out, or `max_tones` are lit. The knob is updated by Conformal Decision Theory
from erasure feedback: on a clean slot with observed label `ĉ_t`, book
`L̂_t = 1 − g(x_t(λ_t)[ĉ_t])` and set

```
λ_{t+1} = Π_[0,1]( λ_t + η (L̂_t − α) ),
```

holding `λ` on erased slots. Let `n` be the number of updates, `top` the total amount
the projection removes at `λ = 1` and `bottom` the amount it removes at `λ = 0`.

**Lemma (the knob is monotone).** For any predictive `p`, the funded set of `x(λ)` is a
prefix of one fixed order, so `λ ≤ λ'` implies `x(λ) ≤ x(λ')` componentwise. Hence, for
every channel `c`, the loss `ℓ(λ; c) = 1 − g(x(λ)[c])` is non-increasing in `λ`.
(The earlier rule `p' = (1−λ)p + λu` failed this in a degenerate way. Under equal costs it
is an order-preserving map for every `λ < 1`, so `λ` changed nothing. At `λ = 1` all
channels tie and a fixed set is jammed.)

**Proposition 7.** For every loss sequence, including one chosen by an adaptive
adversary:

```
(a)  (1/n) Σ L̂_t  =  α + (λ_{n+1} − λ_1)/(η n) + (top − bottom)/(η n)
                  ≤  α + (1 − λ_1)/(η n) + Σ_sat,       Σ_sat := top/(η n),

     with 0 ≤ Σ_sat ≤ (1/n) Σ_{t saturated} (L̂_t − α)
     (a step is saturated when λ_t + η(L̂_t − α) > 1).
(b)  Safe band. If ℓ_t(λ) ≤ α for every λ ≥ 1 − η(1 − α) and every t, then Σ_sat = 0
     and the textbook α + (1 − λ_1)/(η n) holds.
(c)  Observed → true. On the same clean slots, the true loss
     L_t = 1 − g(x_t[c_t]) satisfies (1/n) Σ L_t ≤ (1/n) Σ L̂_t + ε̂, where
     ε̂ is the fraction of clean slots whose label is a false alarm (E ε̂ = ε of Prop. 1).
```

*Proof.* (a) Write the projected step as `λ_{t+1} = λ_t + η(L̂_t − α) − top_t + bottom_t`,
where `top_t, bottom_t ≥ 0`. Summing over `t` gives the identity. Then use
`λ_{n+1} ≤ 1` and `bottom ≥ 0`. On a saturated step,
`top_t = λ_t + η(L̂_t − α) − 1 ≤ η(L̂_t − α)` because `λ_t ≤ 1`.
(b) Suppose `λ_t ≥ 1 − η(1−α)`. Then `L̂_t ≤ α`, so the step does not increase `λ`.
Otherwise `λ_t + η(L̂_t − α) < 1 − η(1−α) + η(1−α) = 1`. Either way the upper clip
never binds, so `top = 0`. The Lemma makes the band hypothesis a statement about
`λ = 1 − η(1−α)` alone.
(c) `|L_t − L̂_t| ≤ 1`, with equality possible only when `ĉ_t ≠ c_t`. ∎

**Reading.** The old documentation claimed `α + O(1/T)` "for any sequence". That holds
only under (b). When the budget cannot reach `α` even at `λ = 1`, `λ` pins at 1 and
`Σ_sat` grows linearly. The controller then plays the spend-the-budget plan, which is
the best it can do, and it *reports* the infeasibility (`CDTController.summary()`:
`frac_saturated`, `saturation_term`) rather than silently missing the target.
Theorem 3 gives the canonical case. Against a CSPRNG the best plan forgoes at least
`1 − G*`, so any `α < 1 − G*` is infeasible, and saturation is the correct outcome.
The guarantee covers the clean sub-stream. Clean-ness depends only on the sensor, not on
which channel was hopped, so the clean-slot mean is an unbiased estimate of the
full-stream mean. Feedback is the observed label only: no ground truth enters the
controller.

*Check (exp35, panel D).* In closed-loop duels the knapsack jammer's `λ` is calibrated
from observed labels. The setup covers strong and typical sensors, `α ∈ {0.1, 0.3}`,
`B = 3c` and `max_tones = 4`, against an LFSR, a Markov hopper, the logistic map, a
CSPRNG and a reactive evader. (a) holds on every episode. The true-label loss stays
below the bound plus `ε̂` on every episode. Saturation correctly flags the targets the
budget cannot reach: the CSPRNG and the evader always (81–86 % of steps saturated),
and Markov and the logistic map at this budget. On the cracked LFSR (strong sensor)
`α = 0.3` lets `λ` fall to ≈0.52 and the mean tone count drops from 1.71 (at
`α = 0.1`) to 1.32 at the same loss (0.198). Under the typical sensor the light bank
these duels use does not crack the LFSR (loss ≈0.67), so that target saturates too —
the bound still holds, and the saturation term reports why the target is missed. *(exp16, panel C)* traces the full loss-vs-tones frontier
of fixed `λ` (Markov: 0.67 at one tone down to 0.38 at five). CDT lands on it at its
target where the target is feasible — `α = 0.55` realises 0.51 with 2.9 tones,
`α = 0.45` realises 0.46 with 3.6 — and saturates where it is not (`α = 0.3` is below
the 0.38 floor).

---

## Proposition 8 (a differentially private hopper: what privacy bounds, and why it backfires)

**Setting** (`fhew/private_learners.py`). The natural defence against Proposition 5 is
to make the adaptive hopper differentially private in the feedback it learns from. The
*private Hedge* hopper releases every sensed loss entry through the Laplace mechanism
before learning from it,
`logw_t = -eta (L_t + Y_t)`, `Y_t = s sum_{u<t} Z_u`, `Z_u ~ Laplace(0, 1)^M` i.i.d.,
`s = Delta / eps`, `p_t = softmax(logw_t)`, where `L_t` is the cumulative sensed jammed
band of Proposition 5 and `Delta = 1` the sensitivity of one entry. (Private EXP3 /
Exp3-IX perturb the scalar reward instead, then clip: post-processing.) The jammer knows
the mechanism (Kerckhoffs) and its own jam log, so it knows `L_t`; it does not know `Y_t`.
It tracks `Y_t` with a Gaussian filter, `PrivateHedgeGaussianHypothesis`, in the same
bank and under the same detection-level likelihood.

**Proposition 8.**

(a) *Privacy.* For any jamming strategy, adaptive ones included, held fixed, the hopper's
channel sequence `(c_1, ..., c_T)` is `eps`-differentially private with respect to any
single loss entry `loss_u(a)`, and `k eps`-DP for a probe that changes `k` entries.
Hence any test the jammer runs on the hopper's channels, to decide whether a `k`-entry
probe happened, has total-variation advantage `<= tanh(k eps / 2)` and gains
`KL <= (k eps)^2 / 2` nats.

(b) *Scale confounding.* If the loss is flat across the effective arms at every slot (no
excitation, Proposition 5), the hop law of private Hedge depends on `(eta, eps)` only
through `eta / eps`: the pairs `(eta, eps)` and `(c eta, c eps)` induce the same law for
every `c > 0`, and the same *paths* under common noise draws. Excitation (`L_t`
non-flat) separates them.

(c) *Evasion cap.* Condition on the hopper's state at slot `t` and on its current channel
`c_t`. Jamming `c_t` at slot `t` raises the hopper's chance of leaving it by at most
`e^eps`:
`P(c_{t+1} != c_t | jam) <= e^eps P(c_{t+1} != c_t | no jam)`.

(d) *Stickiness.* With no excitation, `P(c_{t+1} = c_t) -> 1` as
`kappa_t = eta Delta sqrt(2t) / eps -> infinity`. Together with (c), the private
hopper's escape probability under jamming is at most `e^eps` times a spontaneous
switching rate that vanishes with `kappa_t`.

*Proof.* (a) Fix the jamming strategy, a deterministic function of the transcript so
far (randomised strategies mix). In two worlds that differ only in entry `(u, a)`, every
other entry is the same function of the past transcript. The joint density of the
released noisy losses therefore differs by one Laplace factor
`exp(-eps |x - l| / Delta) / exp(-eps |x - l'| / Delta) <= e^eps`. The channels are
post-processing of the releases and of independent sampling randomness, so they are
`eps`-DP; `k` entries give `k eps` (group privacy). The TV bound is the
hypothesis-testing form of DP: `alpha + e^eps beta >= 1` and `beta + e^eps alpha >= 1`
give `1 - alpha - beta <= tanh(eps / 2)`. Pure `eps`-DP implies `eps^2 / 2`-zCDP
(Bun & Steinke 2016, Prop. 3.3), whose Rényi divergences satisfy
`D_alpha <= alpha eps^2 / 2`; letting `alpha -> 1` gives the KL bound.
(b) If `L_t = l_t 1` on the effective arms, softmax drops the constant, so
`p_t = softmax(-eta Y_t) = softmax(-(eta Delta / eps) sum_{u<t} Z_u)`. This is a
function of `eta / eps` and the unit draws alone, so the two pairs give the same paths
under common draws and the same law in general. With `L_t` non-flat, `eta L_t` enters
separately, and the score in `eta` at fixed `eta / eps` is the Proposition 5 score,
positive exactly on the excited slots.
(c) Apply (a) to the single entry `(t, c_t)` and the event `{c_{t+1} != c_t}`. The
slot-`t` noise is fresh, so the bound holds conditionally on the state and the history,
and hence also marginally.
(d) With `L_t` flat, `Y_t / (s sqrt t)` converges in distribution to `N(0, 2 I)` by the
CLT, so `eta Y_t` has the law of `kappa_t G` with `G ~ N(0, I)` up to `o(1)`. For a
continuous `G`, `max_a softmax(-kappa G)_a -> 1` as `kappa -> infinity`. One more step
moves `eta Y` by `O(eta s)`, which is `o(kappa_t)`, so `p_{t+1}` concentrates on the
same arm, and `P(c_{t+1} = c_t) = E sum_a p_t(a) p_{t+1}(a) -> 1`. ∎

**Why this is a negative result for the defence.** Item (a) is the guarantee the
defence was built for, but it protects the *losses*, and the jammer already knows them:
they are its own power plus the interference it senses. What the jammer needs is the
learner's response to them, and (b) shows privacy does not hide it. Without excitation
the ratio `eta / eps` is readable from the noise-driven wander alone (the noise makes
Hedge self-exciting, like EXP3's importance weights); with excitation, `eta` and `eps`
are each readable. Item (d), not (c), explains the throughput loss. The cap in (c)
holds but is far from binding: one jam moves a Hedge hopper at `eta = 0.15` very little,
private or not, so the measured escape ratio is about `1.01–1.06` at every `eps`. What
privacy changes is the *denominator*, the spontaneous switching rate. Input-perturbation
noise is *integrated*: it is never re-drawn, so it accumulates into a random walk whose
spread `kappa_t` grows like `sqrt t`. The hopper becomes a perturbed leader with a
*fixed* perturbation, settled on one channel. A follower that keeps jamming the
last-seen channel is the right attack on such a hopper. The privacy that plain Hedge
already gets from re-drawing its channel every slot is the alternative: each draw is the
exponential mechanism, so it is `2 eta Delta`-DP, composing to
`hedge_sampling_epsilon(eta, T)`. It does not accumulate noise, but at useful rates over
a 200-slot window it is weak: `eps ~ 3` at `eta = 0.02` and `~ 41` at `eta = 0.15`.

*Check (exp42; `fhew.private_learners.evasion_check`; 20 seeds, `M = 16`, strong
sensor, Hedge `eta = 0.15`, 200 slots).*

- (a, b) *Identification.* The exp39 bank, which has no private hypotheses, loses the
  rule as `eps` falls (recovered on 1.00 / 0.70 / 0.00 / 0.00 of engagements at
  `eps = 10 / 3 / 1 / 0.3`). The privacy-aware bank recovers the rule at every `eps`
  (0.95–1.00). It recovers `eps` itself on 0.75 / 0.95 / 1.00 of engagements at
  `eps = 3 / 1 / 0.3`, and the exact rate on 0.80 at `eps = 1`. At `eps = 0.3` the
  noise swamps the loss signal: `eps` is recovered every time but the rate never is.
- *Forecastability.* The privacy-aware bank's one-step forecast beats uniform by
  0.09 nats/slot against the non-private hopper and by **1.10** against `eps = 0.3`;
  the top-3 hit rate rises from 0.32 to 0.77.
- (b) *Ridge.* On a grid built so that three `(eta, eps)` pairs share the truth's
  `eta / eps`, and with no jamming over 400 slots, the true pair gets exactly half the
  mass of the other two together (0.315 vs 0.629; the six off-ridge pairs get 0.056).
  With the reactive jammer the true pair gets 0.85.
- (c) *Cap.* The measured `ln` escape ratio at slot 200 is 0.012 / 0.020 / 0.045 /
  0.060 at `eps = 10 / 3 / 1 / 0.3`. Every value is far below `eps`; the non-private
  value is 0.011.
- (d) *Stickiness.* `P(stay | no jam)` at slot 200 is 0.09 / 0.16 / 0.49 / 0.82 at
  `eps = 10 / 3 / 1 / 0.3`, against 0.08 for non-private Hedge; at slot 20 it is
  0.07 / 0.08 / 0.13 / 0.49.
- *Throughput, with 4 of 16 channels carrying static interference.* Success rates
  against the follower jammer: uniform hopping 0.63; plain Hedge 0.70 / 0.74 / 0.74 at
  `eta = 0.02 / 0.05 / 0.15` (window `eps` from sampling ≈ 3 / 9 / 41); private Hedge
  0.74 / 0.72 / 0.63 / **0.22** at `eps = 10 / 3 / 1 / 0.3`. At `eps = 0.3` the
  follower denies 76 % of slots. The forecast jammer gives the same ordering.
  Input perturbation strong enough to give a meaningful guarantee (`eps <= 1`) is no
  better than not learning, and at `eps = 0.3` it is much worse.

## Proposition 9 (the Verify guarantee: a checked program is a sound expert)

**Setting** (`fhew/pvm/`). A proposer (a Transformer, `fhew/pvm/propose.py`) writes
candidate deterministic programs `P` -- recurrence coefficients, LFSR taps, LCG
parameters (`fhew/pvm/dsl.py`). The **checker** (`fhew/pvm/verify.py`) seeds a candidate
from the longest run of consecutive clean detections, rolls it forward deterministically,
and scores the whole lossy stream with the exact sensor emission (Proposition 1's
`e_t`). It admits `P` iff the mean per-slot log-likelihood ratio over uniform exceeds a
margin `delta` and `P` predicts at least a fraction `rho` of the post-seed clean slots.
Admitted programs become point-mass experts in the Fixed-Share mixture.

**Proposition 9.**

(a) *Soundness / no harm.* Admitting a program cannot cost the predictor more than
Fixed-Share's regret allows: a `ProgramHypothesis` is one more expert, so the mixture's
cumulative log-loss stays within `log N / eta` of the best expert in the pool (Theorem 2),
`N` the expert count. A program that stops matching the stream loses mixture weight in a
logarithmic number of slots.

(b) *Completeness on a clean lock.* If `P` is the true generator and the seed run is at
least `warmup(P)` long with a perfect sensor, the checker scores every post-seed slot at
`log(P_d/P_fa) - log(1/M) = log(M P_d / P_fa) > 0` per detected hop, so its mean LLR is
bounded away from zero and it is admitted for any `delta < log(M P_d/P_fa)`; once admitted
it predicts the next channel exactly, so its top-1 accuracy is 1.

(c) *Precision against structure-free streams.* On a stream with no exploitable structure
(an ideal CSPRNG), any fixed deterministic program's rolled-out channel is independent of
the truth, so its expected per-slot LLR is `E[log ratio] = -D_KL(uniform || emission) <= 0`;
the admission probability of each candidate is therefore at most the one-sided
large-deviation tail `exp(-n I(delta))` in the scored length `n`, which the margin makes
negligible. A proposer that offers `K` candidates has false-accept probability at most
`K exp(-n I(delta))`.

*Proof sketch.* (a) is the Fixed-Share bound applied to the augmented pool; a
`ProgramHypothesis` satisfies the expert interface (`step` reports the predictive the
mixture scores it by). (b) the reduced emission at a detected true channel is
`log(P_d/P_fa)` and the uniform baseline is `log(1/M)` after the common all-false-alarm
factor cancels; a deterministic correct program rolls forward without error across gaps,
so every post-seed slot contributes that gap. (c) under uniform truth the program's
channel and the detections are independent, the per-slot score has non-positive mean by
Gibbs' inequality, and Cramer's theorem bounds the probability that the empirical mean
exceeds `delta > 0`; a union bound over `K` candidates gives the stated rate. ∎

**Why the proposer is learned, and why with RL.** Soundness (a, c) makes the proposer's
*precision* a free lunch -- a wrong program is caught -- so the proposer only has to raise
*recall* in a space too large to enumerate (an `L`-bit LFSR is one of `2^L` programs;
`L = 32` is `4 x 10^9`, versus the ~`1.4 x 10^5` rules the enumeration expert
(`RuleSearchHypothesis`) scores). The grammar is redundant: distinct token sequences roll
out the same channels, so teacher forcing penalises correct-but-differently-written
programs, and the reward that matters -- the checker's verdict -- is non-differentiable.
Both force a policy-gradient (REINFORCE) stage on the checked reward rather than
supervision alone (the d'Ascoli et al. 2022 symbolic-regression setting is the clean-data,
single-canonical-form special case).

*Check (exp43; `fhew.pvm`; 20 seeds, `M = 16`, strong sensor, recurrence grammar).*

- *(a) no harm.* Adding the discovered experts never lowers next-hop top-1 accuracy; on a
  CSPRNG stream nothing is admitted, so the predictor is identical to the universal
  predictor alone (0.06 either way).
- *(b) a clean lock predicts perfectly.* The exact program for each structured family is
  admitted on every seed and, mixed in, lifts top-1 to **1.00** from the universal
  predictor's 0.90 (arithmetic), 0.70 (lagged-Fibonacci), 0.55 (order-3 linear
  recurrence) and 0.82 (bilinear recurrence) -- the headroom the proposer is trained to
  reach.
- *(c) precision.* Across 20 CSPRNG streams and 40 candidate programs each (800 checks),
  the false-accept rate is **0** for both the trained and a random proposer.
- *Why RL.* Greedy exact-token match on held-out streams is **0%** while the behavioural
  accept rate (the checker accepts a sampled program) is **30%** -- distinct token
  sequences roll out the same channels, so teacher forcing optimises the wrong target.
  REINFORCE on the checked reward raises the sampled reward over its 160 steps and the
  held-out behavioural accept to 32%.
- *Scaling caveat (honest).* At `M = 16` the recurrence space is small enough that random
  proposal plus the exact checker matches the CPU-trained proposer, and the universal
  predictor already covers these families. The proposer's advantage is reserved for the
  large spaces panel D quantifies -- a length-32 LFSR is one of `4.3 x 10^9` programs,
  versus the `1.4 x 10^5` rules the enumeration expert scores -- which need the
  larger-scale training this repo leaves to the user.

## Self-blanking, observability and CaM (Propositions 10, 14; Theorems 11-13)

*Code: `fhew/cam.py`, `fhew/selfint.py`, `fhew/theory.py` (Theorem 13); experiments
`exp68` (CaM, observability, self-interference), `exp69` (tone spend), `exp70` (robust
risk control); tests `tests/test_cam.py`.*

**Setting.** On slot `t` the jammer has committed a conformal set `S_t` and a power
vector `x_t` (non-zero only on `S_t`). Its own transmission changes what it can hear:
on channel `j` the receiver detects the hop (if `c_t = j`) with probability `d_j` and
false-alarms otherwise with probability `f_j`, independently across channels, with
`(d_j, f_j)` a known function of `x_t` (the *sensor map*). Write `Δ_j = d_j − f_j` and
`Z_t = {j : Δ_j = 0}` (channels that carry no information this slot).

* *Binary blanking* (`blank_jammed`, `SelfInterferenceModel.binary`): `d_j = f_j = 0`
  on transmit channels, `(P_d, P_fa)` elsewhere, so `Z_t` is the funded set.
* *Self-interference* (`SelfInterferenceModel`): leaked power
  `z_j = Σ_k (x_k/x_ref) 10^{−L(|j−k|)/10}` (own-channel isolation, then adjacent-
  channel rejection), sensitivity `s_j = 1/(1 + z_j^β)`, `f_j = P_fa + ρ_fa (1 − s_j)`,
  `d_j = f_j + (P_d − P_fa) s_j`. The separation `Δ_j = (P_d − P_fa) s_j` falls smoothly
  to 0. Both maps are **affine in `(P_d, P_fa)`** for fixed power, which Proposition 14
  uses. A receiver memory term (`recovery`) breaks slot independence and is used only
  as a stress test.

The hidden quantity is the *miss bit* `e_t = 1[c_t ∉ S_t]`. Under binary blanking a
covered hop is never heard, so clean-label feedback is censored exactly on success;
Proposition 1's guarantee is therefore stated on the clean sub-stream only.

### Proposition 10 (what self-blanking leaves observable)

Let `φ : [M] → R` be any function of the hop. (i) If `φ(c) ≠ φ(c')` for some
`c, c' ∈ Z_t`, **no** estimator of `φ(c_t)` from slot `t`'s observation is unbiased.
(ii) If `φ` is constant (`= κ`) on `Z_t`, then

    φ̂ = κ + Σ_{j ∉ Z_t} (φ(j) − κ) (D_j − f_j) / Δ_j

satisfies `E[φ̂ | c] = φ(c)` for every `c` (and when `Z_t = ∅` any `κ` works; the code
picks the one minimising `max_c Var`).

*Proof.* (i) For `c ∈ Z_t` channel `c` is `Bern(d_c) = Bern(f_c)` and every other
channel `Bern(f_j)`, so the observation law `P_c` is the same for all `c ∈ Z_t`; any
statistic has the same mean under all of them. (ii) `E[D_j | c] = f_j + Δ_j 1[c = j]`,
so `E[φ̂ | c] = κ + (φ(c) − κ) 1[c ∉ Z_t] = φ(c)`. ∎

*Consequences.* The miss bit is constant (`= 0`) on `Z_t ⊆ S_t`, so **coverage survives
binary blanking**. The CDT knob's loss `1 − g(x_c)` varies across funded channels and
is generally **not** identifiable under binary blanking; partial desensitisation
(`Δ_j > 0` on transmit channels, `Z_t = ∅`) makes every `φ` identifiable. If leakage
gates a channel *outside* `S_t` while a funded one is also gated, the miss bit itself
becomes unidentifiable -- a design constraint on look-through gating.

### Theorem 11 (CaM: full-stream coverage under hidden-on-success censoring)

Assume (A1) given everything up to the choice of `c_t` (both sides' pasts, `S_t`,
`x_t`, `c_t`) the slot-`t` detections follow the believed sensor map with fresh noise,
and (A2) `Z_t ⊆ S_t`. The emitter may be **arbitrarily adaptive** -- `c_t` may depend
on every past jam plan and denial. Run ACI on the CaM measurement of the miss bit,
`α_{t+1} = min(α_t + γ(α − ê_t), 1)`, with the whole band as the set whenever
`α_t ≤ 0`. Let `ê_max ≥ sup_t ê_t`, `v_t = max_c Var(ê_t | c)` and `ℓ_t = min ê_t`
(both computable from `S_t, x_t`). Then

(i) deterministically, `(1/T) Σ_t ê_t ≤ α + (α_1 + γ(ê_max − α)^+) / (γT)`;

(ii) with probability `≥ 1 − δ`, **simultaneously for all `t`**,

    (1/t) Σ_{s≤t} e_s ≤ (1/t) [ Σ_{s≤t} ê_s + min_k ( log(1/(w_k δ)) + Σ_{s≤t} v_s ψ(λ_k, 1 − ℓ_s) ) / λ_k ],

`ψ(λ, b) = (e^{λb} − 1 − λb)/b²`, for any finite grid `λ_k > 0` with weights
`w_k > 0`, `Σ_k w_k ≤ 1`.

Hence, for a horizon `T` fixed in advance and a grid that contains
`λ ≈ √(log(1/δ)/(T v̄))`, the realised full-stream miss rate at `T` is
`≤ α + O(1/T) + O(√(v̄ log(1/δ)/T))`; a fixed grid gives this rate over a range of
`t`, not for all `t` at once. Both parts assume a separation floor `Δ_j ≥ Δ_min > 0`
on the observable channels, so that `ê_max < ∞` (with `Δ` near 0, `ê_max ~ 1/Δ` and
(i) is vacuous). Slots that violate (A2) yield no measurement and are skipped; the skip
is predictable, so the guarantee holds on the stream of identifiable slots.

*Proof.* (i) The upper clip only lowers `α_{t+1}`, so `α_{t+1} ≤ α_t + γ(α − ê_t)`. If
`α_t ≤ 0` the set is the whole band, so `φ ≡ 0` and `ê_t = κ = 0` (zero weights; under binary blanking `Z_t = [M]`), so `α_t` rises; if
`α_t > 0` then `α_{t+1} ≥ α_t − γ(ê_max − α)^+`. Hence `α_t ≥ −γ(ê_max − α)^+` for all
`t`, and telescoping `Σ(α − ê_t) ≥ (α_{T+1} − α_1)/γ` gives (i). (ii) Let `G_t` be the
σ-field of everything before slot `t`'s sensor noise (including `c_t`). By
Proposition 10, `X_t = e_t − ê_t` has `E[X_t | G_t] = 0`, `E[X_t² | G_t] ≤ v_t` and
`X_t ≤ 1 − ℓ_t`, with `v_t, ℓ_t` `G_t`-measurable. Bennett's inequality gives
`E[e^{λX_t} | G_t] ≤ exp(v_t ψ(λ, 1 − ℓ_t))`, so for each `λ ≥ 0`,
`exp(λ Σ X_s − Σ v_s ψ(λ, 1 − ℓ_s))` is a non-negative supermartingale; so is the
`w`-mixture, and Ville's inequality bounds the probability that it ever exceeds
`1/δ`. Rearranging on the complement gives (ii). ∎

**(ii') Realised-variance form (task A7).** The certificate in (ii) charges every slot
the worst-case variance `v_t = max_c Var(ê_t | c)`, which is the miss-slot variance
even when the jam succeeds. That is not forced: `c_t ∈ G_t`, so the *exact*
conditional variance `Var(ê_t | G_t) = v^hit_t + e_t (v^miss_t − v^hit_t)` (with
`v^hit_t = max_{c ∈ S_t} Var(ê_t | c)`, `v^miss_t = max_{c ∉ S_t} Var(ê_t | c)`, both
computable from `S_t, x_t`) is itself `G_t`-measurable and may be used in Bennett's
inequality although it depends on the unobserved `e_t`. Writing `Δv_s = v^miss_s − v^hit_s`
and `ψ_ks = ψ(λ_k, 1 − ℓ_s)`, with probability `≥ 1 − δ`, simultaneously for all `t` and `k`,

    Σ_{s≤t} e_s (λ_k − ψ_ks Δv_s)  ≤  λ_k Σ_{s≤t} ê_s + Σ_{s≤t} ψ_ks v^hit_s + log(1/(w_k δ)),

so `Σ_{s≤t} e_s ≤ min_k K_k(t)`, `K_k(t)` the value of the fractional knapsack
`max{Σ x_s : x ∈ [0,1]^t, Σ a_ks x_s ≤ R_k}` with `a_ks`, `R_k` the two sides above
(solved exactly by sorting; `RealisedVarianceCS`). The bound is never looser than (ii)
(because `e_s Δv_s ≤ (Δv_s)^+`), and where the jam mostly succeeds the variance charge
falls from `v^miss` towards `v^hit + ē Δv`.

*Proof.* As in (ii), with `E[X_t² | G_t] = Var(ê_t | c_t)` in place of its maximum
over `c`: Bennett's bound needs only a `G_t`-measurable variance proxy, so
`exp(λ_k Σ X_s − Σ ψ_ks (v^hit_s + e_s Δv_s))` is a non-negative supermartingale;
the `w`-mixture and Ville give, on one event of probability `≥ 1 − δ`, the displayed
inequality for every `k` and `t` at once (each mixture term is at most the mixture).
The true miss vector is feasible for every constraint, so its sum is at most each
knapsack value. ∎ At `M = 16`, `|S| = 4`, `(P_d, P_fa) = (0.8, 0.02)` and a 10% miss
rate, 400 slots, the margin above the empirical mean falls from 0.151 to 0.129
(about 15%); exp68 reports both bounds.

*Why this is new relative to the MAR fix.* Corollary 1 needs the clean-slot
probability to be independent of coverage; here the "propensity" is `1[c_t ∉ S_t]`
itself, so re-weighting is impossible -- CaM replaces re-weighting by measurement and
needs no assumption on the emitter.

*The band narrows as the jam succeeds.* Under binary blanking with `A = M − |S|`
uncovered channels, `Var(ê | hit) = A f(1−f)/Δ²` and
`Var(ê | miss) = Var(ê | hit) + (d − f)(1 − d − f)/Δ²`, so the realised error variance
`p Var(hit) + (1−p) Var(miss)` **decreases in the denial rate `p` iff `P_d + P_fa < 1`**,
and both terms fall as the set grows (`A` shrinks). The certificate in (ii) uses the
worst case `v_t = max(Var(hit), Var(miss))` (`= Var(miss)` when `P_d + P_fa < 1`), which
falls with set size but not with `p`; (ii') below uses the realised variance.

### Theorem 12 (the observability floor, and CaM's optimality)

For a binary target `φ` and any unbiased estimator `h` of `φ(c_t)`, the
Hammersley-Chapman-Robbins bound over mixtures `Q` of the opposite-class hops gives

    Var_c(h) ≥ 1 / min_Q χ²(Q ‖ P_c)                       (computed exactly: hcr_lower_bound)

(only channels `a, b, c` differ between `P_a, P_b, P_c`, so the Gram matrix of
likelihood ratios is a product of ≤ 3 per-channel factors). Under binary blanking with
a fully funded set of size `|S|` and `A = M − |S|`:

    hit slots  (c ∈ S):  Var_c(h) ≥ A f(1−f) / Δ²       = Var_c(CaM)      (attained)
    miss slots (c ∉ S):  Var_c(h) ≥ d(1−d) / Δ²         ≤ Var_c(CaM) = d(1−d)/Δ² + (A−1) f(1−f)/Δ²

so CaM is **exactly optimal on every hit slot** and within a factor 2 of the minimax
unbiased variance. For *any* regular estimator of the coverage rate `p` (hop in `S` with
probability `p`, uniform within each class), the per-slot Fisher information
`I(p) = Σ_N (P_in(N) − P_out(N))² / P_p(N)` of the sufficient count `N` of detections
on the uncovered channels gives the Hájek-Le Cam floor `1/(T I(p))`
(`fisher_coverage_rate`); CaM's efficiency `I(p)^{-1} / Var_CaM` is `0.977` at the
typical sensor (`M = 16`, `|S| = 4`, `(P_d, P_fa) = (0.8, 0.02)`, `p = 0.9`), falling to
`0.84` at `p = 0.5`. (Brute-force enumeration at `M = 4..6`, including `d < f` and
`d + f > 1`, confirms the HCR values and closed forms; the worst-case ratio of CaM to the
floor found there is 1.79, and to the exact minimax unbiased variance 1.44.) Every floor scales as `1/Δ²` and
diverges as `P_d → P_fa`: **no method can certify its own success when the sensor's
separation vanishes.**

*Proof (closed forms).* Hit, `c ∈ S`: every alternative `a ∉ S` differs from `P_c` only
on channel `a` (`Bern(d)` vs `Bern(f)`; channel `c` is gated under both), so
`G_ab = 1` for `a ≠ b` and `G_aa = 1 + χ²_1`, `χ²_1 = Δ²/(f(1−f))`; then
`π'Gπ − 1 = χ²_1 Σ π_a² ≥ χ²_1 / A` with equality at uniform `π`. Miss, `c ∉ S`: every
alternative `a ∈ S` has the same law (channel `c` is `Bern(f)` instead of `Bern(d)`), so
`χ² = Δ²/(d(1−d))`. CaM's variances follow from `w_j = 1/Δ` on `S^c`. Since
`(A−1) f(1−f)/Δ² ≤` the hit floor, `max_c Var(CaM) ≤ 2 max_c floor`. ∎

*Caveat.* Without blanking (look-through slots) the minimum-variance *linear*
estimator is not optimal: at `M = 16`, `|S| = 4` its worst-case variance is `0.19`
against an HCR floor of `0.062`, and the exact minimax unbiased variance (over all
estimators) is `0.130`, so a non-linear estimator would gain about 30% there.

### Theorem 13 (minimax tone spend)

*Lemma.* Any law on `M` symbols putting mass `1 − ε` on a set of size `k` has entropy
`≤ h_b(ε) + (1−ε) log k + ε log(M − k)` (chain rule on the indicator of the set).

*Theorem.* Let `F_t` hold everything before hop `t+1` is drawn (both sides' pasts and
the jammer's randomisation), suppose `H(c_{t+1} | F_t) ≥ h_t` a.s. with
`h̄ = (1/T) Σ h_t`, let the sets be non-empty (`|S_t| ≥ 1`; the conformal set has
`min_size = 1`) and let `ε̄ = (1/T) Σ P(c_{t+1} ∉ S_t)`. Then **every** jammer --
adaptive, learned or randomised -- satisfies

    (1/T) Σ_t E|S_t|  ≥  exp( h̄ − h_b(ε̄) − ε̄ log M ).

Applied to `max(|D_t|, 1)` for the denied set `D_t` (a hop is denied only on a funded
channel) it lower-bounds the average number of tones plus the fraction of silent slots.
*Empty sets.* If `S_t = ∅` is allowed the statement fails for large miss rates (exact LP
optimum below the bound for `ε̄ > 1/2`, e.g. from `ε = 0.56` at `M = 2`); it holds
numerically for `ε̄ ≤ 1/2`, but the proof below needs `|S_t| ≥ 1`.

*Proof.* With `|S_t| ≥ 1`, `log|S_t| ≥ 0`, so per realisation the Lemma gives
`log|S_t| ≥ (1−ε_t) log|S_t| ≥ h_t − h_b(ε_t) − ε_t log M`. Average and take
expectations; `h_b` is concave, so `(1/T)Σ E h_b(ε_t) ≤ h_b(ε̄)` by Jensen, and the
`ε_t log M` term is linear. Then AM ≥ GM: `(1/T)Σ E|S_t| ≥ exp((1/T)Σ E log|S_t|)`. ∎
(No condition on `ε̄` is needed; `h_b(x) + x log M` is increasing on `[0, M/(M+1)]`,
so the bound is monotone in the miss rate over that range.)

*Achievability.* Against a hopper uniform on a support of size `L` that the jammer
knows (`h = log L`), the randomised oracle set has average size `(1 − ε)L`, a factor
`(1−ε) e^{h_b(ε)} M^ε` above the floor (`1.76` at `ε = 0.1`, `M = 32`) -- matched up
to a constant for fixed `ε, M`. `exp69` measures the oracle and the training-free OTS
predictor against the floor on such hoppers. *Caveats:* `h_t` is the emitter's entropy
given the jammer's *entire* information; the `M^ε` factor grows slowly with `M`.

### Proposition 14 (risk control that survives a wrong sensor model)

Suppose only that the true operating point lies in a box
`Θ = [P_d^-, P_d^+] × [P_fa^-, P_fa^+]`. For fixed weights `w` and centring `f̃`, the
measurement `ê = κ + Σ w_j (D_j − f̃_j)` has mean `μ_c(θ) = κ + Σ_j w_j (f_j(θ) − f̃_j)
+ w_c Δ_c(θ)`, **affine in `θ`** because the sensor map is. Hence its minimum over `Θ`
sits at a corner, and with `β_t = max_{corners, c} (φ(c) − μ_c)^+` the shifted
measurement `u_t = ê_t + β_t` has `E_θ[u_t | c] ≥ φ(c)` for **every** `θ ∈ Θ`. The
conditional variance is bounded by `Σ_j w_j² max_{q ∈ I_j} q(1−q)`, `I_j` the corner
interval of channel `j`'s Bernoulli parameter. Theorem 11 then holds with `u_t` in
place of `ê_t`, uniformly over `Θ` (and for a time-varying `θ_t ∈ Θ`), with one change in
(ii): `e_t − u_t ≤ μ_t − u_t =: Y_t`, and Bennett is applied to the centred `Y_t`, whose
range is `b_t = max_{corners, c} μ_c − ℓ_t` (not `1 − ℓ_t`: the corner means can exceed
1) and whose variance is the interval bound above. This is what `CaMCalibrator.measure`
computes.

*The least-favourable-corner design.* Building `w` at the per-channel smallest
separation `Δ_j^-` and centring at `f_j^-` (where `w_j ≥ 0`) makes the binary-blanking
estimator conservative by itself (`β_t = 0`): `μ_c = 1[c ∉ S] Δ_c(θ)/Δ^- + Σ_{j∉S}
(f_j(θ) − f^-)/Δ^- ≥ φ(c)`. It over-counts misses by at most `Δ^+/Δ^-` on miss slots,
and by `A (f(θ) − f^-)/Δ^-` on every slot. That second term is the **price of
false-alarm uncertainty**: it is multiplied by the number `A` of observable channels,
so a set with `A(P_fa^+ − P_fa^-)/Δ^- ≥ α` cannot meet the target and ACI grows the set
(shrinks `A`) until that bias falls below `α`; for wide `P_fa` boxes this means sets near
the whole band. (`β_t = 0` for the corner design is a binary-blanking statement; under
self-interference `β_t` is positive, up to 0.23 in the audit's checks, and is added.) A CFAR detector, which fixes
`P_fa` by design, is what makes robust risk control cheap; uncertainty in `P_d` costs
only a multiplicative factor on the miss rate. ∎

---

## Proposition 15 (the e-SR switch rule: a stated average run length)

**Setting** (`fhew/regime.py`, `SREDetector`; `fhew/tracker.py`,
`SwitchTracker(detector="e_sr", arl=A)`). Before slot `t` the current regime's model
reports a forecast `P_t` of the observation, and for every slot `k ≤ t` an alternative
"the generator switched at `k`" reports `Q^k_t`. Both are the reported next-hop forecast
pushed through the sensor emission, so both are normalised up to a factor that depends
only on `o_t` and cancels. The rule declares a switch at the first `t` with

```
R_t = Σ_{k≤t} Π_{s=k..t} Q^k_s(o_s) / P_s(o_s)  ≥  A.
```

The restart baseline uses one alternative (the uniform forecast), for which
`R_t = (R_{t−1} + 1) Q_t/P_t`. The tracker uses the forecast of the segment born at `k`.

**Proposition 15.** If each `o_t` is drawn from `P_t` given the past, then
`E[τ] ≥ A` for the alarm time `τ`. Dropping terms from the sum (pruned or too-young
segments) keeps the bound.

*Proof.* Given the past, `E[Q^k_t/P_t] ≤ 1`, so `E[R_t | past] ≤ R_{t−1} + 1` and
`R_t − t` is a supermartingale. If `E[τ] = ∞` there is nothing to show; otherwise optional
stopping at `τ ∧ n` and Fatou's lemma give `A ≤ E[R_τ] ≤ E[τ]`. A sum over fewer
non-negative terms is no larger. ∎ (This is the e-detector argument of Shin, Ramdas and
Rinaldo; the application is new here, the result is not.)

**What it does not cover.** The premise is that the running model's forecast is right. It
is not while a model is still learning, nor on a source the experts misfit, and there the
measured ARL can fall below `A`. The bound concerns the first alarm of a regime, not
detection delay.

*Check (exp57, panel A).* In-control runs of 13 algorithms × 4 seeds × 400 hops per
sensor. Pooled over algorithms, the restart baseline's measured ARL is at or above the
stated one at every swept value that alarmed. The tracker's rule holds up to a stated
ARL of about 1,100 and then falls short (stated 7,800, measured 2,000–2,600). Per
algorithm it can fail much earlier: at a stated 412 the sine map gives 67–118 and, on the
typical sensor, the Markov hopper 129, because the experts misfit or are still learning
those sources. So the stated ARL is usable as a design number, not as a guarantee for an
arbitrary emitter.

---

## References

- I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," NeurIPS 2021.
- M. Herbster and M. K. Warmuth, "Tracking the best expert," Machine Learning 32, 1998.
- A. C. Yao, "Theory and applications of trapdoor functions," FOCS 1982 (next-bit unpredictability).
- O. Goldreich, S. Goldwasser and S. Micali, "How to construct random functions," JACM 1986.
- E. Kaufmann, O. Cappé and A. Garivier, "On the complexity of best-arm identification," JMLR 2016 (change-of-measure lemma).
- J. E. Cohen, J. H. B. Kemperman and Gh. Zbăganu, *Comparisons of Stochastic Matrices*, Birkhäuser 1998 (strong data processing, `η_KL ≤ η_TV`).
- T. L. Lai, "Asymptotic optimality of invariant sequential probability ratio tests," Ann. Statist. 1981.
- A. Wald, *Sequential Analysis*, 1947.
- J. Lekeufack, A. N. Angelopoulos, A. Bajcsy, M. I. Jordan and J. Malik, "Conformal decision theory: safe autonomous decisions from imperfect predictions," ICRA 2024.
- P. Mertikopoulos and Z. Zhou, "Learning in games with continuous action sets and unknown payoff functions," Math. Programming 2019 (monotone games / VIs).
- M. Mohri, A. Rostamizadeh and A. Talwalkar, *Foundations of Machine Learning*, 2nd ed. 2018 (Rademacher complexity, contraction).
- J. Bertsekas and others on Tikhonov-regularised variational inequalities; receding-horizon estimation.
- M. Bun and T. Steinke, "Concentrated differential privacy: simplifications, extensions, and lower bounds," TCC 2016 (pure DP ⇒ zCDP).
- C. Dwork, A. Roth, *The Algorithmic Foundations of Differential Privacy*, FnT-TCS 2014 (Laplace mechanism, post-processing, group privacy).
- C. Dwork, G. N. Rothblum and S. Vadhan, "Boosting and differential privacy," FOCS 2010 (advanced composition).
- P. Kairouz, S. Oh and P. Viswanath, "The composition theorem for differential privacy," ICML 2015 (hypothesis-testing form of DP).
- A. C. Y. Tossou and C. Dimitrakakis, "Achieving privacy in the adversarial multi-armed bandit," AAAI 2017 (private EXP3).
- S. d'Ascoli, P.-A. Kamienny, G. Lample and F. Charton, "Deep symbolic regression for recurrent sequences," ICML 2022 (Transformer sequence-to-program; the clean-integer precedent).
- R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," Machine Learning 8, 1992 (REINFORCE).
- G. Bennett, "Probability inequalities for the sum of independent random variables," JASA 57(297):33-45, 1962 (Bennett's inequality); W. Hoeffding, "Probability inequalities for sums of bounded random variables," JASA 58(301):13-30, 1963.
- J. Ville, *Étude critique de la notion de collectif*, 1939 (Ville's inequality); S. R. Howard, A. Ramdas, J. McAuliffe and J. Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences," Ann. Statist. 2021.
- J. M. Hammersley, "On estimating restricted parameters," JRSS-B 1950; D. G. Chapman and H. Robbins, "Minimum variance estimation without regularity assumptions," Ann. Math. Statist. 1951 (HCR bound).
- T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed. 2006 (Fano's inequality, grouping).

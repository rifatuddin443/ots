# Novel Q1 Contributions — Distribution-Free UQ & Online Risk Control for Passive FH-ES (OTS/fhew)

Scope: invented, testable UQ / online-risk-control mechanisms and theorems that go **beyond** both the
2024–2026 frontier and everything already built or already proposed in OTS. Each proposal is pinned to the
exact prior art it surpasses. Prior-art statements carry inline source URLs; the *inventions* are clearly
labelled as proposed (not claimed to exist). Nothing here is an OTS recombination of ACI/DtACI/SAOCP/CRC/CDT.

Anchor to OTS internals (read from repo, as-of 2026-12-31): `fhew/conformal.py` (ACI+APS, erasure feedback,
label-noise `debiased_miss` = Remark 1), `fhew/online_conformal.py` (DtACI/SAOCP/Split/PlugIn + `crc_lambda`),
`fhew/allocator.py` (`CDTController`, `greedy_knapsack`), `fhew/duel.py` (`blank_jammed`, `run_duel`
`look_through`/`calibrate_on`), `fhew/theory.py` (Prop 1 `aci_miss_bound`, Cor 1, Remark 1
`aci_debiased_miss_bound`, Prop 7 `cdt_trace`/`cdt_safe_band`, Thm 3 `uniform_denial_ceiling`),
`fhew/stopping.py` (`EProcess`, Ville bound — e-processes already in-house, but only for *identification
stopping*, not for the denial-risk layer). Experiments referenced: exp35 (Prop-1 check), exp38 (label-noise
set size), exp41 (online calibrators + look-through panel).

---

## FRONTIER MAP (2024–2026) — verified prior art with citations

Online conformal / calibration lineage the OTS layer already uses or must beat:

- **ACI** (Adaptive Conformal Inference), Gibbs & Candès, NeurIPS 2021 — the in-house update; long-run
  coverage for any sequence, single step size γ. — [arXiv 2106.00170 / NeurIPS'21](https://arxiv.org/abs/2106.00170)
- **DtACI & arbitrary-shift OCP**, Gibbs & Candès, *JMLR* 25(162):1–36, 2024 — expert grid over γ. —
  [arXiv 2208.08401](https://arxiv.org/abs/2208.08401)
- **SAOCP** (strongly-adaptive OCP), Bhatnagar, Wang, Xiong, Bai, ICML 2023. — [arXiv 2302.07869](https://arxiv.org/abs/2302.07869)
- **Conformal Risk Control (CRC)**, Angelopoulos, Bates, Fisch, Lei, Schuster, ICLR 2024 — exact rule
  `λ̂ = inf{λ : (n/(n+1))R̂_n(λ) + B/(n+1) ≤ α}`, `E[L_{n+1}] ≤ α` for **monotone** loss, tight to
  `2B/(n+1)`. OTS `crc_lambda` is this. — [arXiv 2208.02814](https://arxiv.org/abs/2208.02814)
- **Conformal PID Control**, Angelopoulos, Candès, Tibshirani, NeurIPS 2023 — `q_{t+1}= η g_t (P) +
  r_t(Σ g) (I) + g′_t (D)`; ACI is the pure-integral special case; adds a *scorecaster* (D) that anticipates
  drift. **Not in OTS.** — [arXiv 2307.16895](https://arxiv.org/abs/2307.16895)
- **Conformal Decision Theory (CDT)**, Lekeufack, Angelopoulos, Bajcsy, Jordan, Malik, ICRA 2024 — the
  `λ_{t+1}=λ_t+η(L_t−α)` controller OTS wraps in Prop 7. — ICRA 2024 (IEEE Xplore pp. 11668–11675).
- **Decision-theoretic foundations for CP**, Kiyani, Pappas, Roth, Hassani, 2025 — prediction sets are the
  optimal UQ interface for risk-averse (VaR) agents; max-min policy; RAC. — [arXiv 2502.02561](https://arxiv.org/abs/2502.02561)

Adversarial / multivalid / no-regret:
- **Practical Adversarial Multivalid CP (MVP)**, Bastani, Gupta, Jung, Noarov, Ramalingam, Roth, NeurIPS 2022
  — *threshold-calibrated* + *group-conditional* coverage for arbitrary (adversarial) sequences, full
  feedback. — [arXiv 2206.01067](https://arxiv.org/abs/2206.01067)
- **Batch Multivalid CP**, Jung, Noarov, Ramalingam, Roth, ICLR 2023. — [arXiv 2209.15145](https://arxiv.org/abs/2209.15145)
- **No-regret ⇔ OCP**, ICML 2025 — threshold-calibrated coverage ≡ swap-regret; group version ≡ multivalid.
  — [arXiv 2502.10947](https://arxiv.org/abs/2502.10947)
- **Online decision-calibration / U-calibration**: Zhao et al. 2021; Noarov, Ramalingam, Roth, Xie
  "High-Dimensional (Unbiased) Prediction for Sequential Decision Making" 2023 ([arXiv 2310.17651](https://arxiv.org/abs/2310.17651));
  U-calibration (Kleinberg, Leme, Schneider, Teng 2023); Roth & Shi 2024; Γ-multicalibration for elicitable
  properties ([arXiv 2302.08507](https://arxiv.org/abs/2302.08507)); "Robust Decision Making with Partially
  Calibrated Forecasts" ([arXiv 2510.23471](https://arxiv.org/abs/2510.23471)).

Noisy / censored / partial feedback (the axis the look-through problem lives on):
- **Label-noise CP**, Einbinder, Feldman, Bates, Angelopoulos, Gendler, Romano, *JMLR* 2024 — robustness of
  CP/CRC to label flips. — [arXiv 2209.14295](https://arxiv.org/abs/2209.14295)
- **NR-OCP** (Noise-Robust OCP), Xi, Liu, …, Wei, NeurIPS 2025 — robust pinball loss giving an **unbiased
  clean-gradient** estimate under **uniform** label noise with **known** rate; removes the coverage gap,
  O(T^{−1/2}). **OTS Remark 1 is this.** — [arXiv 2501.18363](https://arxiv.org/abs/2501.18363)
- **OCP with Corrupted Feedback**, Wang, Zecchin, Simeone, 2026 — corrupted *coverage-signal/gradient*;
  filtering (F-ROCP) + active compensation. — [arXiv 2605.20515](https://arxiv.org/abs/2605.20515)
- **Counterfactual / Propensity-Weighted OCP under Adaptive Logging**, Qiao, Lin, Ji, Wang, Yao, 2026 —
  **PW-OCP** (inverse-propensity recursion) and **DR-OCP** (doubly robust, nuisance bias = product of
  outcome- and propensity-model errors). Missingness is a function of **observables** (MAR / adaptive
  logging). **This is what the in-house "importance-weight the silent slots" sketch is.** —
  [arXiv 2609.30811](https://arxiv.org/abs/2609.30811)
- **Semi-bandit OCP (stochastic)**, Ge, Bastani, Bastani, ICML 2025 — label observed **iff y\*∈C_t** (seen on
  success-of-inclusion); sublinear regret vs optimal CP. — [arXiv 2405.13268](https://arxiv.org/abs/2405.13268)
- **Adversarial semi-bandit OCP**, Yang, Kim, Park, ICLR 2026 — same feedback sign, adversary; sets as arms
  of an adversarial bandit. — [arXiv 2604.17984](https://arxiv.org/abs/2604.17984)
- **OCP Beyond Feedback (OCPQ)**, Skalse, Pona, Simeone, Paoletti, 2026 — cast OCP as a finite **partial
  monitoring game**: each round *query the label OR deploy a set, not both*. — [arXiv 2608.07139](https://arxiv.org/abs/2608.07139)
- **Right-censored / missing-outcome CP** (MAR / conditional-independent censoring, mostly batch): survival
  CP w/ IPCW & doubly-robust ([arXiv 2501.04615](https://arxiv.org/abs/2501.04615),
  [2611.15724](https://arxiv.org/abs/2611.15724)); multiply-robust CRC with coarsened data
  ([2508.15489](https://arxiv.org/abs/2508.15489)); **MNAR sensitivity analysis** for missing outcomes
  ([2612.41200](https://arxiv.org/abs/2612.41200)).

Efficiency (set-size) under adversarial/limited feedback:
- **Simultaneous Coverage & Efficiency in OCP**, Vaze, 2026 — first *efficiency* (set-size) guarantees;
  fully-adversarial efficiency is **regret against a dynamically-evolving benchmark** (monotone-Lipschitz
  objectives), stochastic full-score-feedback case is **rate-optimal** vs a lower bound. — [arXiv 2607.26577](https://arxiv.org/abs/2607.26577)
- **Price of Hard Coverage Constraints in OCP**, Liu, 2026 — extra set-size needed to keep *cumulative*
  miscoverage within a hard budget (needs known score distribution). — [arXiv 2611.22646](https://arxiv.org/abs/2611.22646)
- **Efficient Online Conformal Selection with Limited Feedback**, Gollapudi, Kollias, Munagala, Sinop, 2026 —
  conformal *selection* (resource cost of chosen subsets) as a MAB, pathwise validity + stochastic efficiency,
  bandit feedback. — [arXiv 2605.14953](https://arxiv.org/abs/2605.14953)

Anytime-valid / betting (the e-process tool):
- **Game-Theoretic Statistics & Safe Anytime-Valid Inference (SAVI)**, Ramdas, Grünwald, Vovk, Shafer,
  *Statistical Science* 2023 — e-values/e-processes, Ville's inequality. — [arXiv 2210.01948](https://arxiv.org/abs/2210.01948)
- **Betting confidence sequences for bounded means**, Waudby-Smith & Ramdas (JRSS-B, ~2023/24) — tightest
  nonparametric time-uniform CIs for a bounded mean. *[publication year not independently re-verified here]*
- **Anytime-Valid Conformal Risk Control**, Ribeiro et al., 2026 — a **confidence sequence over calibration
  size n** controlling *all* miscoverage rates of the whole set-sequence simultaneously (δ-level), vs CRC's
  single-n control. Exchangeable/clean calibration assumed. — [arXiv 2602.04364](https://arxiv.org/abs/2602.04364)
- Online learning with **feedback graphs**: Alon, Cesa-Bianchi, Dekel, Koren, COLT 2015 — minimax regret
  trichotomy: strongly-observable `Θ̃(α^{1/2}T^{1/2})`, weakly-observable `Θ̃(δ^{1/3}T^{2/3})`, unobservable
  linear; handles time-varying graphs. — [arXiv 1502.07617](https://arxiv.org/abs/1502.07617); switching-cost
  refinements ([2606.03851](https://arxiv.org/abs/2606.03851), [1810.09666](https://arxiv.org/abs/1810.09666)).

**The open seam (cross-cutting).** The OTS look-through problem is *outcome-correlated, non-ignorable (MNAR)
censoring*: the clean label is hidden **exactly when the decision succeeded** (hop ∈ jammed set ⇒ self-blank ⇒
no clean label). This is the **opposite sign** to semi-bandit (label seen *iff in set*), is not MAR (so PW/DR-OCP
and IPCW do not apply — the propensity depends on the *unobserved* label), is not label-flip noise (NR-OCP) or
gradient corruption (corrupted-feedback), and is sharper than OCPQ's voluntary query/predict dichotomy
(here censoring is *imposed by the outcome*, and the censoring event is itself an informative measurement).
No 2024–2026 paper gives online coverage/risk control for hidden-on-success censoring, and none ties
conformal **efficiency** to an **information-theoretic adversary budget** or makes the sensor-model
**misspecification-robust** and **anytime-valid** on the full (noisy) stream. That is the space these four
proposals occupy.

---

## PROPOSAL 1 — Censoring-as-Measurement (CaM) calibrator for hidden-on-success feedback

**(1) One-line claim.** Treat each self-blanked *silent* slot not as a missing label to be discarded or
reweighted, but as a **noisy measurement of the success (coverage) event** through the known blanking geometry
and sensor model, yielding the first online-conformal coverage/risk bound on the **full** FH stream under
outcome-correlated (MNAR) censoring — with a confidence width and tone-spend that **improve as the denial rate
rises**, inverting the usual censoring penalty.

**(2) The invention (concrete).**
Let `S_t` be the deployed set (= funded/jammed set `J_t` for the coverage→denial transfer), `m=|C\S_t|` the
number of un-jammed channels, true next hop `c_{t+1}`, and the latent miss bit `e_t = 1[c_{t+1} ∉ S_t]`. On a
non-look-through slot the receiver is blanked on `S_t` (`fhew.duel.blank_jammed`) and sees only `C\S_t`. Partition
the observation into three classes and compute their likelihoods from the **known** sensor `(P_d, P_fa)`:
- *silent* (no detection on `C\S_t`): `P(sil|e=0) = (1−P_fa)^m` (hop blanked, only FAs, none fired);
  `P(sil|e=1) = (1−P_d)(1−P_fa)^{m−1}` (hop on `C\S_t`, missed, no other FA). Likelihood ratio
  `Λ = P(sil|e=1)/P(sil|e=0) = (1−P_d)/(1−P_fa) < 1` for any informative sensor ⇒ **silence is evidence of a
  HIT (success)**.
- *clean detect in complement* (single detection on `C\S_t`): strong evidence of a miss (`e=1`).
- *multi-detect*: intermediate; folds into the same linear inversion.
Because the map `e_t ↦ P(observation class)` is known and invertible (a 2×2/3×3 system in the per-class
probabilities), define an **unbiased estimator** `ê_t` with `E[ê_t | e_t, S_t, past] = e_t` — the censoring/
sensor analogue of NR-OCP's unbiased *label-flip* correction, but inverting a **censoring** channel whose
missingness depends on the unobserved outcome. Feed `ê_t` into the ACI/PID update on the **full** stream
(every slot), in place of the clean-only `err_t`. Look-through slots (uncensored) are used as exact anchors.

*Coverage theorem (sketch).* With `ê_t` unbiased and bounded, ACI's telescoping gives deterministically
`(1/n)Σ ê_t ≤ α + (α_1+γ_eff)/(γ_eff n)`; `Σ(ê_t − e_t)` is a bounded-increment martingale, so by
Azuma–Hoeffding, w.p. ≥ 1−δ, `(1/n)Σ e_t ≤ α + (α_1+γ_eff)/(γ_eff n) + W·√(log(1/δ)/(2n))` on the **full**
stream, where the increment half-width `W` is set by the per-class estimator variance.
*Efficiency theorem (the beyond-IPW part).* `W` is a **decreasing** function of the "blanking SNR"
`log((1−P_fa)/(1−P_d))` and, crucially, the *effective sample size* on silent slots grows with the denial rate:
the more the system succeeds, the more informative silent measurements accrue, so the width `~ O(1/√n_full)`
**shrinks as denial → 1**. The naive "calibrate only on silent look-through slots" has width `~ O(1/√n_clean)`
with `n_clean → 0` as denial → 1 (it throws away exactly the successful slots). CaM therefore also avoids the
set-size inflation Remark 1/exp38 shows (≈10 tones on an LFSR at the contested sensor): calibrating on the full
stream with low variance, it does not grow `S_t` to chase missing feedback.

**(3) Prior art it surpasses + exact gap.**
- *In-house naive look-through* (`calibrate_on="look_through"`): discards all non-look-through slots → coverage
  only on the sparse silent sub-stream; variance explodes as denial rises. CaM uses those slots as data.
- *In-house proposed (ii) IPW-on-known-schedule* ≈ **PW-OCP/DR-OCP** [2609.30811]. IPW corrects **MAR**
  missingness whose propensity is a function of **observables** (the look-through *cadence*). It cannot correct
  the **MNAR self-blanking**, whose propensity `1[c_{t+1}∈S_t]` is the *unobserved label itself*; reweighting the
  observed slots leaves the censored-success slots unrepresented and the variance uncontrolled. CaM replaces
  *reweighting* by *measurement-based inversion*, recovering the censored slots' contribution.
- *Semi-bandit OCP* [Ge/Bastani 2405.13268; Yang/Kim/Park 2604.17984]: feedback is the **opposite sign**
  (label seen iff in set). Their estimators and regret analyses do not transfer to hidden-on-success.
- *OCPQ* [2608.07139]: *voluntary* query-vs-deploy partial monitoring; here censoring is **imposed by the
  outcome** and is informative — a strictly different (and un-handled) observation structure.
- *NR-OCP* [2501.18363] and *label-noise CP* [2209.14295]: correct label **flips** on always-observed labels,
  not censoring. *Corrupted-feedback OCP* [2605.20515]: corrupts the gradient, not outcome-driven erasure.
- *Survival/IPCW CP* [2501.04615, 2611.15724, 2508.15489]: conditional-independent censoring given covariates
  (MAR-type), batch, requires nuisance estimation; here the censoring law is **known exactly** (own jam plan +
  sensor) and **MNAR**, which they exclude.

**(4) Test plan (fhew simulator; no real data required for validity).**
Dataset: `fhew` closed-loop `run_duel` with self-blanking on, across generator families (LFSR, LCG, Markov,
CSPRNG, reactive evader), `M∈{16,64,128}`, and strong/typical/contested sensors (contested: `ε≈0.35`).
Baselines: (a) naive look-through-only; (b) IPW-on-schedule (PW-OCP) — the in-house sketch; (c) full-feedback
oracle ACI (upper bound). Metrics: full-stream realised **denial** vs target `1−α`; **worst-window coverage**
(sliding window); average **tone spend** (= `E|S_t|`); width of the realised-denial confidence band vs denial
level. Expected result: CaM holds `1−α` denial on the full stream in ~100% of episodes (like Prop 1 on the clean
sub-stream) **while** its band *narrows* as denial rises; at the contested sensor on an LFSR, CaM reaches `1−α`
with ~2–4 tones vs ~8–10 for naive (matching the Remark-1 inflation it removes); and in high-denial windows the
naive estimator's worst-window error is ≥2–3× CaM's.

**(5) Q1 significance + venue.** First principled treatment of *outcome-correlated (hidden-on-success)
censoring* in online conformal prediction — a feedback model with no current solution, and the one that most ES/
EW closed-loop systems actually face (you cannot sense what you are jamming). The efficiency-improves-with-
success property is a counter-intuitive, quotable headline. Best fit: a distribution-free-UQ ML venue
(**NeurIPS / AISTATS / COLT**) for the theorem; **IEEE TSP / IEEE TMLCN** for the FH-ES instantiation.

**(6) Feasibility / risk / data.** Low risk: estimator is a small known linear inversion; coverage proof reuses
the ACI telescoping + Azuma already validated in `fhew.theory`. Main risk: identifiability degrades as
`P_d → P_fa` (blanking SNR → 0) — the method should *detect* this (width blows up) and fall back to look-through
anchoring; this is itself a reportable boundary. **No real data needed** (distribution-free, adversarial-sequence
guarantee); a public RF/FH capture would add ecological validity but is not required.
*Orthogonal extension (bonus, beyond the 4):* upgrade CaM from **marginal** to **multivalid** denial — guarantee
`1−α` denial simultaneously across operational groups {identified family, SNR bucket, set-size bucket, dwell
bucket} by running the MVP threshold-calibration update [2206.01067] on the CaM-measured bit. This is the first
*group-conditional* denial guarantee under censored ES feedback and reads out per-regime safety for an operator.

---

## PROPOSAL 2 — Minimax tone-spend: a Fano-type set-size converse against a budget-limited hopper

**(1) One-line claim.** A two-sided (minimax) theorem bounding the long-run **average conformal set size /
tone spend** needed for `1−α` denial as an explicit function of the emitter's **per-slot conditional entropy
budget** `H̄`, with a near-matching achievable method — turning the in-house empirical "price of adaptivity"
into a converse that holds for *every* online-conformal method and against the *worst* budget-limited adversary.

**(2) The invention (concrete).**
Let the adversary (hopper) belong to the class `ℰ_H` of emitters whose next channel has conditional Shannon
entropy `H(c_{t+1} | ES-observable past) ≥ H` — a physical budget: a real FH radio with a dwell/agility/
link-quality constraint cannot be fully uniform over `M`, so `H ≤ H_max(budget)` (e.g. a minimum dwell `d`
caps the reachable entropy rate). For **any** method producing sets `S_t` (a measurable function of the
observable) with coverage `≥ 1−α`, a conditioning (Fano/covering) argument gives, per slot,
`H ≤ H_b(α) + (1−α)·log|S_t| + α·log(M−|S_t|)`, hence a **lower bound**
`E|S_t| ≥ exp[(H̄ − H_b(α) − α·log M)/(1−α)]` (Jensen on the per-slot bound, `H̄` = average conditional
entropy). The **adversary maximises** `H̄` subject to its budget ⇒ floor `F(H_max, α, M)`. *Achievability:* an
APS/Bayes set at the true posterior attains `1−α` with size `O(F)`, and ACI/DtACI/PID track that size
distribution-free; so OTS's conformal allocator is within a constant/log factor of the floor. The pair is a
**minimax tone-spend theorem**: against a maximally-evasive but budget-limited emitter, no coverage-valid
method spends fewer than `F` tones, and OTS nearly meets it.

**(3) Prior art it surpasses + exact gap.**
- *Vaze 2026* [2607.26577] gives the only existing adversarial efficiency guarantee, but it is **relative**
  (regret vs a dynamically-evolving benchmark) and, in the stochastic case, assumes **full-score feedback**.
  Proposal 2 is an **absolute** set-size floor tied to a **physical, information-theoretic adversary budget**,
  and it is stated for the FH **censored-feedback** regime (pairs with Proposal 1's estimator). Different object
  (converse vs regret), different feedback.
- *Liu 2026* [2611.22646] characterises extra set size for a **hard cumulative-miscoverage** budget assuming a
  **known score distribution**; Proposal 2 is distribution-free over the emitter class and keys off the
  *adversary's* entropy, not the predictor's score law.
- *In-house proposed (i)* "price of adaptivity" is an **empirical** study of set size under a trained
  best-response hopper. Proposal 2 is the **theorem with a matching lower bound** that the empirical study
  would validate — strictly stronger and publishable on its own.
- *OTS Theorem 3* (`uniform_denial_ceiling`) bounds *denial* from above against a uniform emitter. Proposal 2
  is its **resource dual**: a *floor on tones* to reach a denial target, as a function of the adversary's
  achievable entropy — a new, complementary converse.

**(4) Test plan (fhew; no real data required).** Instantiate a dwell-/agility-constrained entropy-max hopper
(extend `fhew.generators.EntropyMaxGenerator`) with a tunable dwell `d` so `H̄` is dialled from near-0 (LFSR-like)
to `log M`. Run ACI, DtACI, SAOCP, Conformal-PID allocators at `M∈{16,64,128}`, `α∈{0.05,0.1,0.2}`. Metric:
measured average tone spend vs the predicted floor `F(H̄,α,M)`; the no-method-beats-floor claim (sweep methods);
saturation `F→M` as `H̄→log M`. Expected result: all methods cluster within ≈1.2–1.5× of `F` across the sweep;
none dips below `F`; the fitted exponent matches `1/(1−α)`. Delivers an operator-facing curve: "tones required
vs adversary agility," with a provable floor.

**(5) Q1 significance + venue.** Converts a hand-wavy "adaptive adversaries inflate your sets" into a crisp
information-theoretic law an EW planner can budget against, and fills the gap Vaze leaves (absolute, budget-
anchored, censored-feedback). Best fit: **COLT / ALT** or **IEEE Transactions on Information Theory** for the
converse; **IEEE TSP** for the ES instantiation.

**(6) Feasibility / risk / data.** Low-to-moderate risk: the Fano/covering lower bound is standard; the care is
in the achievability constant under *online* (non-oracle-posterior) tracking and under censoring (lean on
Proposal 1 for the latter). **No real data required** (minimax over a model class); the fhew entropy-knob gives
a direct empirical check.

---

## PROPOSAL 3 — Sensor-misspecification-robust, anytime-valid denial risk control via e-processes

**(1) One-line claim.** A betting/e-process controller that produces a **time-uniform (anytime-valid)** upper
confidence sequence on the realised **denial-failure rate** over the **full noisy stream**, remaining valid for
**every** sensor `(P_d,P_fa)` inside a stated uncertainty box — a single object that dominates OTS's fixed-`n`
clean-sub-stream Prop 1 **and** the single-average CDT Prop 7, **and** adds the misspecification robustness that
Remark 1 explicitly lacks.

**(2) The invention (concrete).**
For `H_0: `long-run denial-failure rate `≤ α`, build a per-slot nonnegative e-variable `E_t(P_d,P_fa)` from the
sensor model using the Proposition-1 CaM-measured failure bit as the "outcome" of a bet (a bounded-mean betting
e-process à la Waudby-Smith & Ramdas; wealth `K_t=∏E_i`). By Ville's inequality the wealth gives an
**anytime-valid** `(1−δ)` upper confidence sequence on the failure rate, holding at **every** slot simultaneously
(dominates Prop 1's fixed-`n` average; OTS already uses Ville for *stopping* in `fhew.stopping.EProcess`, but
never for the denial-risk layer). The **novel object** is a **misspecification-robust e-process**: given an
uncertainty set `𝒰 = [P_d±δ_d]×[P_fa±δ_f]`, define `E_t^{rob} = inf_{(P_d,P_fa)∈𝒰} E_t(P_d,P_fa)` (realisable as
a min over a grid, or a worst-case mixture), which remains a valid e-process under **every** sensor in `𝒰`.
Consequence: the confidence sequence (and the derived risk-controlling `λ_t`) is valid **as long as the true
sensor lies in `𝒰`** — a partial-identification / sensitivity-analysis guarantee, with the "price of sensor
uncertainty" = extra band width as an explicit function of box size.

**(3) Prior art it surpasses + exact gap.**
- *OTS Prop 1* (`aci_miss_bound`): deterministic average over a **fixed** `n`, on the **clean sub-stream**
  only. Proposal 3 is **anytime-valid** (uniform over all `t`) on the **full** stream.
- *OTS Prop 7 / CDT* (`cdt_trace`): a single-shot average bound with a saturation term, no time-uniform
  confidence statement. Proposal 3 delivers a time-uniform band *and* drives the knob, subsuming the role of
  Prop 7 while exposing uncertainty at every slot.
- *Anytime-Valid CRC* [2602.04364]: exists, but assumes **clean, exchangeable** calibration and a fixed sensor.
  Proposal 3 is **sensor-model-aware on the detection-channel noise**, uses CaM for **censored** feedback, and
  is **robust to a misspecified sensor** — none of which 2602.04364 addresses.
- *Remark 1 / NR-OCP* [2501.18363]: unbiased *only if `ε` (hence `P_d,P_fa`) is exactly known*; a wrong `ε`
  biases calibration by `O(|ε̂−ε|/d)` (stated in `docs/theory.md`). Proposal 3's `E_t^{rob}` **retains validity
  under the whole box**, trading a wrong-answer for a (quantified) conservative one.
- *SAVI foundations* [Ramdas et al. 2210.01948] supply the machinery; the new contribution is the *robust-over-
  nuisance-box* e-process and its instantiation on censored ES feedback.

**(4) Test plan (fhew; no real data required).** On `run_duel` across sensors/generators, compare: (a) Prop-1
ACI, (b) Remark-1 debiased ACI, (c) Anytime-Valid CRC with the *assumed* sensor, (d) the robust e-process. Inject
**sensor misspecification**: true `(P_d,P_fa)` offset from the assumed values by up to the box half-width
(±0.1). Metrics: fraction of runs in which the confidence sequence ever under-covers the true denial-failure
rate (should be ≤ δ for the robust method at all `t`; grows with offset for (a)–(c)); band width (the robustness
"tax"); realised risk vs target `α`. Expected result: robust e-process keeps anytime under-coverage ≤ δ across
the whole box while (b)/(c) breach it once the offset exceeds ~0.03–0.05; the robust band is wider by a factor
monotone in box size — a quantified price of sensor uncertainty.

**(5) Q1 significance + venue.** Gives a defense/ES operator a *continuously-valid* denial-risk certificate that
does **not** collapse when the sensor model is wrong — the single most practically important weakness of the
current label-noise correction. Marries three 2024–2026 tools (SAVI e-processes, anytime-valid CRC, MNAR
measurement) into a new robust object. Best fit: **IEEE TIFS** or **IEEE TSP** (security/signal processing);
the e-process theory also fits **EJS / Annals of Applied Statistics / a SAVI venue**.

**(6) Feasibility / risk / data.** Moderate risk: the `inf`-over-box construction must preserve the
supermartingale property under every element of `𝒰` (provable for the natural betting family; verify the grid
approximation is conservative). Growth-rate (power) under the robust construction will be lower than the oracle
e-process — expected and acceptable (it is the cost of robustness). **No real data required**; works slot-by-slot
on the simulator and reuses the in-house `EProcess`/Ville code path.

---

## PROPOSAL 4 — Active look-through scheduling as online learning with a controlled feedback graph

**(1) One-line claim.** Model the per-slot choice "jam now (deny, but self-blind) vs look-through (sense fully,
but forgo denial)" as online learning with a **learner-controlled, time-varying feedback graph with switching
costs**, derive the **optimal adaptive look-through rate** with a joint denial+coverage regret bound, and prove
that the Proposal-1 CaM measurement **upgrades the graph's observability class** (weakly → strongly observable),
improving regret from `Õ(T^{2/3})` to `Õ(T^{1/2})` and roughly **halving** the look-through slots needed.

**(2) The invention (concrete).**
Each slot the controller picks an action whose *feedback* it thereby chooses: **jam** `S_t` → censored
observation (a weakly-observable node: coverage is only learned indirectly, and not at all on success without
Proposal 1); **look-through** → full label (a strongly-observable node) at the cost of zero denial that slot (and
a switching cost to toggle the transmitter on/off). This is exactly the Alon–Cesa-Bianchi–Dekel–Koren feedback-
graph setting [1502.07617] with a *known, controllable* graph and switching costs [2606.03851, 1810.09666].
Derive: (i) the optimal stationary look-through rate as a function of the graph's domination/independence numbers
and the denial/calibration exchange rate; (ii) an algorithm with **joint regret** — cumulative (denial-loss +
miscoverage) vs the best **fixed** look-through schedule in hindsight — of order `Õ(δ^{1/3}T^{2/3})` because the
jam action is only **weakly** observable; (iii) the key result: feeding the CaM estimator (Proposal 1) makes the
jam action **strongly** observable (silence measures success), collapsing the rate to `Õ(α^{1/2}T^{1/2})` and
lowering the optimal look-through fraction. So CaM is not merely a better calibrator — it **changes the
information geometry** of the deny-vs-calibrate game.

**(3) Prior art it surpasses + exact gap.**
- *In-house naive* look-through every `k` slots (`run_duel(look_through=k)`): an **open-loop, fixed** schedule
  with no optimality claim. Proposal 4 gives the **optimal adaptive** schedule and a regret bound against the
  best fixed `k`.
- *OCPQ* [2608.07139]: query-or-predict as partial monitoring, but with **no denial cost** coupling the query to
  lost action value and **no switching cost**; it does not ask *when* a costly observation is worth the lost
  reward. Proposal 4's feedback graph carries the explicit denial/switching cost structure of the ES duel.
- *Semi-bandit / adversarial semi-bandit OCP* [2405.13268, 2604.17984]: a **fixed** feedback sign, not a
  **controlled** graph the learner optimises; no scheduling/trade-off result.
- *Feedback-graph theory* [1502.07617, 2606.03851]: supplies the regret machinery but has **never** been
  instantiated for conformal calibration or for an ES deny-vs-sense trade-off, nor combined with a measurement
  (Proposal 1) that **moves an action between observability classes** — that reduction is the novelty.

**(4) Test plan (fhew; no real data required).** Closed-loop `run_duel` vs a **reactive evader**
(`fhew.rl` hopper) and vs scripted families, `M∈{64,128}`. Baselines: every-`k` look-through (sweep `k`), and a
denial-only (never look-through) controller. Metrics: denial-vs-coverage **Pareto front**; number of look-through
slots to reach a fixed coverage; realised regret vs the best fixed `k`. Expected result: the adaptive scheduler
dominates every fixed-`k` point on the Pareto front; the **CaM-upgraded** variant reaches the same coverage with
≈½ the look-through slots of the non-CaM (weakly-observable) scheduler, matching the `T^{1/2}` vs `T^{2/3}`
prediction; optimal look-through fraction falls as the sensor's blanking-SNR rises.

**(5) Q1 significance + venue.** Answers the operational question OTS currently hard-codes ("how often to
look through?") with an optimal policy and a regret guarantee, and establishes a genuinely new bridge:
*conformal calibration under self-blanking ⇄ controlled feedback graphs with switching costs*. The
observability-upgrade reduction is a clean, surprising theoretical hook. Best fit: **ICML / NeurIPS** (online
learning) for the regret theorem; **IEEE TMLCN / IEEE TSP** for the FH closed-loop instantiation.

**(6) Feasibility / risk / data.** Moderate risk: the joint denial+coverage objective must be shown to satisfy
the feedback-graph regret assumptions (bounded, appropriately observable); switching-cost handling adds
constants. Depends on Proposal 1 for the observability upgrade (ship them together). **No real data required**;
the fhew duel harness already produces the needed closed-loop traces and an adversarial evader.

---

## CROSS-CUTTING INFERENCES, GAPS, AND HONESTY NOTES

### Inferences (my synthesis, not sourced claims)
- The four proposals compose into one coherent layer: **P1** (measure the censored success) is the primitive;
  **P3** turns P1's bit into an anytime-valid, sensor-robust certificate; **P4** uses P1 to optimise when to pay
  for clean feedback; **P2** is the orthogonal converse bounding what any of them can cost. P1 is the strongest
  stand-alone novelty and the direct answer to the task's central key question (hidden-on-success censoring with
  an efficiency guarantee the IPW sketch cannot give).
- The decisive novelty lever throughout is that OTS **knows its own jam plan and sensor model exactly**, so the
  censoring law is *known and MNAR* — a structure the civilian CP literature (which faces *unknown* MAR
  propensities and estimates nuisances) has not exploited. "Known MNAR censoring + a sensor likelihood" is the
  unoccupied corner of the 2024–2026 feedback-model map.
- Conformal-PID's *scorecaster* (the derivative/anticipation term, [2307.16895]) is absent from OTS and is a
  natural, low-risk add that would also strengthen P1/P4 (anticipate regime switches before the censored
  feedback reveals them); flagged for the report as an easy win, though not itself novel.

### Gaps / open risks for the report-writer
- **Author/venue not fully verified:** Anytime-Valid Conformal Risk Control [2602.04364] — first author appears
  to be "Ribeiro"; full author list and final venue not confirmed here. Waudby-Smith & Ramdas betting-CS
  publication year (JRSS-B ~2023/24) not re-verified. Γ-multicalibration [2302.08507] author list not confirmed.
  "E-values expand the scope of conformal prediction" (arXiv 2503.13050) and Vovk "conformal e-prediction"
  (Pattern Recognition 2025) were seen only in reference lists, **not opened** — cite with care.
- **Not independently re-derived:** the Fano/covering constant in Proposal 2's achievability under *online*
  (non-oracle) tracking with censoring; the exact form of P1's unbiased estimator for `|S_t|` near `M` (few
  un-jammed channels ⇒ weak identifiability). These are the two places a referee will push; both are flagged in
  the proposals.
- **Whether real data is needed:** none of the four *requires* real RF data — all are distribution-free or
  minimax statements testable on the fhew simulator, which uniquely implements the exact look-through/sensor
  feedback model. A public FH/RF capture (I did **not** find a standard public *frequency-hopping emitter-with-
  detection-level-feedback* benchmark in this search; common RF sets like RadioML target modulation, not FH/ES
  closed-loop feedback) would add external validity to the *efficiency* claims only, and is a nice-to-have.
- **Memory note:** the user-memory snapshot delivered with this task contained no Claude Code notes for this
  repository (empty index); nothing from memory informed these proposals.

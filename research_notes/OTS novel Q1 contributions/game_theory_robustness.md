# Game-Theoretic Robustness, Exploitability & Certificates — Novel Q1 Contributions (OTS/fhew FH-ES)

Scope: four **genuinely new** game-theoretic contributions (theorems / mechanisms / certificates) for the OTS modular identify→predict→allocate pipeline against an adaptive FH emitter observed through a lossy detection-level sensor (`P_d`, `P_fa`). Each goes strictly **beyond** the two in-house results already built on this axis — (i) the PSRO exploitability *lower bound* (`exp28`, `fhew/rl/psro.py`) and (ii) the PRF converse (Theorem 3, `docs/theory.md`) — and beyond the already-proposed "price of adaptivity" conformal-inflation item and the FH-EW Gym/PettingZoo benchmark.

Grounding anchors used throughout (in-house):
- **Theorem 3 / PRF converse** ([docs/theory.md](/home/user/ots/docs/theory.md)): against a keyed CSPRNG, `E[(1/T)Σ g(x_t(c_t))] ≤ G* + Adv^prf + M/2^64` with `G* = max_{x:Σx_i≤B}(1/M)Σ g(x_i)` the barrage ceiling, and every predictor `≤ 1/M`. Consequence (1) explicitly names the two levers left *outside* its model: reconnaissance that shrinks `M`, and **reactive jamming when dwell exceeds reaction latency**.
- **PSRO certificate** ([exp28](/home/user/ots/experiments/exp28_psro_exploitability.py), [fhew/rl/psro.py](/home/user/ots/fhew/rl/psro.py)): double-oracle with exact LP meta-Nash (`lp_nash`), BR oracle = PPO + hand-built library (reactive evaders `AdaptiveEvasionGenerator`, EXP3, DQN; conformal/reactive/kappa OTS jammers, and the history-independent `RandomBarrageJammer`). Held-out exploitability is a **lower bound**; the meta jammer ends ~95% random barrage / ~5% structured and the meta-Nash value pins at the uniform rate `G*`. An earlier version lacking the random barrage reported meta-Nash denial 0.074 — *below* the floor — which is the exact pathology Proposal 2 certifies away.
- **Dwell machinery** ([fhew/dwell.py](/home/user/ots/fhew/dwell.py)): `dwell_predictability(D, L) = 1 − 1/D` if `D > L` else `0`; `DwellTracker.reactive_ready(L) = current_run ≥ L`. This already encodes the dwell-vs-reaction-latency boundary Proposal 1 turns into a theorem.
- **CDT allocator knob** (Prop 7): `λ_{t+1} = Π_[0,1](λ_t + η(L̂_t − α))`; saturates (pins at 1) whenever `α < 1 − G*` is infeasible — the calibration-lag module Proposal 3 attributes exploitability to.

How the four proposals map to the key questions: **P1** = value-of-prediction phase-boundary theorem; **P2** = safe-exploitation / best-of-both-worlds certificate; **P3** = per-module exploitability decomposition; **P4** = performatively-stable identify-predict operator. All four are simulation+theory (no real data required); optional real-trace validation is noted per proposal.

---

## Proposal 1 — The Value-of-Prediction Phase Boundary (VoP theorem)

### (1) Name + one-line claim
**VoP-Boundary.** There is a sharp, computable phase boundary in the joint space (dwell `D`, reaction latency `L`, emitter adaptivity `β`, sensor contraction `P_d − P_fa`) that separates a *prediction-positive* regime, where the structured identify→predict→allocate pipeline's minimax denial strictly exceeds the history-independent barrage floor `G*`, from a *barrage regime*, where the minimax solution is history-independent and the value of prediction is exactly zero.

### (2) The invention (theorem + testable phase boundary)
Define the **Value of Prediction** as the minimax-denial surplus of the game in which the jammer may condition on history, over the barrage floor:
`VoP(D,L,β,P_d,P_fa) := V*(structured game) − G*`, where `V*` is the meta-Nash denial value and `G*` is the Theorem-3 ceiling (`fhew.theory.uniform_denial_ceiling`).

Claimed characterisation (one-tone reactive-follower vs. "stay"/structured-predictor reduction, then empirically for the full pipeline):
- **Endpoints pinned by existing results.** CSPRNG / entropy-max emitter ⇒ `VoP = 0` (Theorem 3). Cracked LFSR with dwell `D ≫ L` and a strong sensor ⇒ `VoP` large (Prop 9 completeness: top-1 → 1).
- **Boundary form.** `VoP > 0 ⟺ κ_eff := (P_d − P_fa) · Π(β) · 1[D > L] · (1 − 1/D) > κ_crit`, where `Π(β)` is the emitter's residual predictable mass after it re-randomises at adaptivity rate `β`, the factor `(P_d − P_fa)` is the **Dobrushin/strong-data-processing contraction** of the detection-level sensor (the exact constant in Prop 4's sensor-contraction lemma, `η_KL ≤ η_TV = P_d − P_fa`), and `κ_crit` is set by the allocator's crossing threshold (`g* > 1/2`, Prop 1) and the budget. Two independent routes to `VoP > 0`: **predict-the-generator** (algebraic/statistical structure survives re-keying, `Π(β) > 0`) and **react-to-the-dwell** (`D > L`, the lever Theorem 3 bans from its own model). A worst-case learned evader drives `Π(β) → 0` and forces `D ≤ L`, collapsing both routes.
- **Mechanism statement.** In the barrage regime the meta-Nash jammer puts weight 1 on `RandomBarrageJammer` and the game value equals `G*`; in the prediction-positive regime the barrage weight is `< 1` and `V* > G*`. The boundary is therefore *observable* as the locus where the meta-Nash barrage weight departs from 1. This upgrades Theorem 3 from a single endpoint ("CSPRNG ⇒ barrage") to a full separating surface, and upgrades `exp28`'s single observed point (~95% barrage against a worst-case hopper) to one coordinate on that surface.

### (3) Precise prior art it surpasses + the exact gap
- **Gao, Xiao, Wu, Xiao, Shao, "Game theory-based anti-jamming strategies for frequency hopping wireless communications," IEEE Trans. Wireless Commun. 17(8), 2018** (in-house lit-review ref [11], [_attached_lit_review.txt](/home/user/ots/research_notes/OTS%20novelty%20claims%20audit/_attached_lit_review.txt)): gives necessary/sufficient *Nash-equilibrium existence* conditions for a bimatrix FH game — equilibrium characterisation, **not** a value-of-prediction surplus over barrage nor a phase boundary in sensor/dwell/adaptivity.
- **"Optimal Dwell Time for Frequency Hopping in a Stackelberg Game with a Smart Jammer," MLICOM 2019 (Springer LNICST)** — [link](https://link.springer.com/chapter/10.1007/978-3-030-32388-2_35): optimises the emitter's dwell at a Stackelberg equilibrium (jammer senses then jams), capturing the "short dwell wastes switching / long dwell gets jammed" tension. It optimises *one* scalar under *perfect* sensing and gives no sensor-loss contraction, no predictability term, and no characterisation of when prediction has zero value.
- **Im & Lee, "Anti-Jamming Games in Multi-Band Wireless Ad Hoc Networks," arXiv:2111.11178** — [link](https://arxiv.org/abs/2111.11178): proves the `K*`-staying FH policy and basic sweep jamming form an equilibrium — a single predictability lever (stay-threshold), perfect observation, defender-side, no prediction-value surplus, no sensor quality axis.
- **Zou, Chen, Luo, Hu, Chen, "Equilibrium Approximating and Online Learning for Anti-Jamming Game of Satellite Communication Power Allocation," 2022** (DO-SINR double oracle) — [link](https://mendeley.com/catalogue/1b37d990-7ad0-3215-b218-7460862ec242): double-oracle *value approximation* for multi-channel power allocation, but reports a single equilibrium value, not a prediction-value boundary, and assumes SINR-level (not detection-level `P_d/P_fa`) observation.
- **Theorem 3 (in-house)**: supplies only the degenerate endpoint. **Exact gap:** no prior work gives a *computable separating surface* for when identification/prediction carries positive minimax value as a joint function of (dwell vs reaction latency, emitter adaptivity, detection-level sensor quality), nor ties the collapse to a measurable barrage-weight transition. The leader–follower framing is standard (e.g., online-Stackelberg regret, [Zhao & Zhu arXiv:2301.11518](https://arxiv.org/abs/2301.11518); [non-myopic agents arXiv:2208.09407](https://arxiv.org/abs/2208.09407)), but none instantiate a *value-of-prediction* phase transition under a lossy ES sensor.

### (4) Test plan
- **Machinery:** `run_psro` over a grid of sensors `(P_d, P_fa)` ∈ {strong, typical, contested} × emitter families parameterised from oblivious→reactive→unpredictable: LFSR/Markov with a controllable stay-probability (sets `D`), `AdaptiveEvasionGenerator` with a controllable reaction budget (sets `β`), and CSPRNG (endpoint). `L` (reaction latency) swept via `EngagementEnv` feedback delay / dwell comparison (`DwellTracker.reactive_ready`).
- **Metric:** `VoP = meta_value − G*` (use `uniform_denial_ceiling`), and the **meta-Nash barrage weight** `final_sigma_jammer[RandomBarrage]`; secondary: held-out exploitability.
- **Baseline / sanity anchors:** CSPRNG column (`VoP ≈ 0`, barrage weight ≈ 1) and cracked-LFSR, `D≫L`, strong sensor (`VoP` large, barrage weight ≈ 0) — both already instrumented in `exp28`/`exp35`.
- **Expected quantitative result:** a sigmoidal transition — `VoP > 0` and barrage weight `< 1` while `(P_d − P_fa)·Π(β)·(1−1/D) > κ_crit`; as `β` crosses a critical `β*` or the sensor degrades, `VoP → 0` and barrage weight → 1. Locate `β*` and `D*≈L` and show the empirical boundary matches the closed-form `κ_crit` within held-out CIs. Predict: the existing `exp28` ~95%-barrage point lands just inside the barrage regime.

### (5) Q1 significance + best-fit venue
First phase-transition theorem for the *value of prediction/identification* in FH-ES; it explains *why* a structured pipeline collapses to randomised barrage and tells an ES analyst *when prediction is worth doing at all*. Best fit: **IEEE TIFS** or **IEEE TAES** (EW audience, with the GT theorem); a games/ML venue (NeurIPS/ICML) for the pure boundary theorem.

### (6) Feasibility / risk; real data?
Simulation + theory only; `dwell.py` and `psro.py` already expose every knob. **Risk:** the *exact* closed-form `κ_crit` is likely provable only for the one-tone reactive-follower-vs-stay-predictor reduction; the multi-tone knapsack pipeline is then validated empirically against that boundary. **No real data required**; a single recorded emitter trace (dwell + re-key cadence) would optionally show a real emitter's operating point relative to the boundary.

---

## Proposal 2 — The Safe-Exploitation Certificate (barrage-floor best-of-both-worlds)

### (1) Name + one-line claim
**SafeExploit-Cert.** A meta-controller over {OTS predict-allocate plan, random barrage} that **provably never denies less than the barrage floor `G*` by more than `O(1)` over a horizon `T`** (hence minimax-safe against CSPRNG/worst-case learned hoppers, matching Theorem 3 as a *lower* bound), **yet gains `Ω(T)` extra denial against any identified oblivious hopper** — the first no-regret / best-of-both-worlds certificate bridging Theorem 3's worst case and the pipeline's average case.

### (2) The invention (mechanism + guarantee)
Recentre the denial game by subtracting the barrage floor so the minimax value is zero: the `RandomBarrageJammer` guarantees *exactly* `G*` against every hopper (no hopper can steer around tones drawn after it commits — the jammer-side mirror of Theorem 3 that `psro.py` relies on), so in the recentred game "do no worse than barrage" = "value ≥ 0". Over this recentred, min-max-value-zero game, run a **Phased-Aggression controller with importance-weighted bandit feedback** on realised per-window denial, choosing each window between (a) the aggressive comparator = the full OTS predict-allocate plan and (b) the safe strategy = random barrage. Porting the best-of-both-worlds guarantee yields a two-part certificate:
- **Safety:** cumulative denial `≥ T·G* − O(1)` for *every* hopper, CSPRNG included. This closes the exact gap the in-house notes leave open ("safe exploitation would have to measure that gap; not done here") and removes the `exp28` pathology where the bare pipeline's meta-Nash denial fell to 0.074 *below* `G*`.
- **Exploitation:** against an oblivious hopper for which the OTS plan beats `G*` by a per-slot margin `Δ > 0`, cumulative surplus `≥ Ω(ΔT) − Õ(√T)`, i.e. linear gain.

The certificate reported is the pair `(safety deficit ≤ O(1), exploitation gain ≥ Ω(T))` measured in the `fhew` closed loop — a *provable* version of the 95/5 barrage/structured mix that `exp28`'s meta-Nash finds numerically, now with a regret and a safety bound attached.

### (3) Precise prior art it surpasses + the exact gap
- **Müller, Schneider, Skoulakis, Viano, Cevher, "Best of Both Worlds: Regret Minimization versus Minimax Play," ICML 2025, PMLR 267:45185–45211 (arXiv:2502.11673)** — [proceedings](https://proceedings.mlr.press/v267/muller25b.html), [arXiv](https://arxiv.org/abs/2502.11673): proves that in a zero-sum game with min-max value zero one can *risk at most `O(1)` loss while gaining `Ω(T)` from exploitable opponents* (Phased Aggression with importance weighting; `Õ(√T)` regret vs. a fixed strategy). Generic games; **no EW/FH instantiation and no physical floor** — this proposal is its first instantiation in a sensing-limited resource-allocation game, recentred on `G*`.
- **Ganzfried & Sandholm, "Safe Opponent Exploitation," EC 2012 / ACM Trans. Economics and Computation 3(2), Art. 8, 2015** — [EC12 PDF](http://www-2.cs.cmu.edu/~sandholm/safeExploitation.ec12.pdf), [TEAC15 PDF](https://cs.cmu.edu/~sandholm/safeExploitation.teac15.pdf): full characterisation of strategies that guarantee at least the game value while exploiting, in finitely-repeated 2p0s games — but finite matrix games with a known value and no lossy-sensor FH allocation; exploitation is "some positive amount," not a quantified `Ω(T)` tied to a physical margin `Δ`.
- **Restricted-Nash-response lineage** (McCracken & Bowling, "Safe strategies for agent modelling in games," 2004; Johanson, Zinkevich & Bowling, "Computing Robust Counter-Strategies," NeurIPS 2007; recent **CS-RNR**, Li & Huang, "Agents That Certify Their Own Exploits," arXiv:2607.28520, 2026 — [link](https://arxiv.org/pdf/2607.28520)) and **"Balancing Adaptability and Non-exploitability in Repeated Games" (LAFF), arXiv:2112.10314** — [link](https://arxiv.org/html/2112.10314v1): all build safety into *how the counter-strategy is constructed*; none give a certificate that provably *matches the CSPRNG/barrage floor as a lower bound* in a passive FH resource game. **Exact gap:** no safe-exploitation certificate anchored to a physical, closed-form safe value (`G*`) in an EW setting, simultaneously lower-bounding worst-case denial by `G*−O(1)/T` and lower-bounding oblivious-opponent gain by `Ω(1)` per slot.

### (4) Test plan
- **Machinery:** implement a `PhasedAggressionJammer` wrapper (new `JammerPolicy`) switching per window between `OTSJammerPolicy` and `RandomBarrageJammer`, driven by importance-weighted realised denial (`run_engagement` / `rec.jammer_payoff`), recentred by `G* = uniform_denial_ceiling`.
- **Metrics:** (i) **safety deficit** `max(0, T·G* − cumulative denial)` across the whole hopper library incl. CSPRNG and the PSRO-discovered worst-case learned evader — expect **bounded / flat in `T`**; (ii) **exploitation gain** `cumulative denial − T·G*` vs oblivious LFSR/Markov — expect **linear in `T`**.
- **Baselines:** bare OTS plan (exploits but unsafe — `exp28` shows it drops below `G*` against reactive evaders); pure `RandomBarrage` (safe, zero exploitation). 
- **Expected quantitative result:** wrapper's safety deficit `≈ const` (independent of `T`) while exploitation gain grows `∝ T` against oblivious hoppers; against CSPRNG denial ≈ `G*` (no worse). Plot deficit-vs-`T` (flat) and gain-vs-`T` (linear) as the two-panel certificate.

### (5) Q1 significance + best-fit venue
Converts Theorem 3 from a converse into an *operational* guarantee and gives EW its first certified safe-exploitation policy. Best fit: **IEEE TIFS/TSP** (EW/security), or **NeurIPS/ICML** (games/online learning) given the BOBW backbone.

### (6) Feasibility / risk; real data?
High feasibility — the wrapper is a thin layer over existing policies and `G*` is closed-form. **Risk:** the BOBW theorem assumes min-max value zero and bandit feedback over strategies; recentring on `G*` is exact *because* barrage guarantees exactly `G*`, but the `O(1)` constant scales with the comparator margin `δ` (requires the OTS plan to be a positive-margin comparator, which holds only against exploitable hoppers — against CSPRNG the controller correctly falls back to barrage). Verify the importance-weighting variance stays bounded at the window granularity. **No real data required.**

---

## Proposal 3 — The Modular Exploitability Attribution Certificate (per-module decomposition)

### (1) Name + one-line claim
**ModExploit-Shapley.** Total pipeline exploitability decomposes into an *exact, additive* attribution across the four OTS modules — identification error, prediction error, allocation sub-optimality, and calibration lag — via Shapley values over oracle-substituted PSRO ablations, yielding a certificate that says *which module the red team exploits*, something no end-to-end-RL EW game can produce.

### (2) The invention (certificate)
Treat the jammer pipeline as a composition of modules `{ID, PRED, ALLOC, CAL}`. For the meta-Nash jammer `σ_J`, the held-out exploitability `E(σ_J)` (as `exp28` already computes) is a scalar. Define, for each module `m`, an **oracle substitution** `m → m*`:
- `ID*`: hand the identification bank the true emitter family (bypass `fhew/sorter.py`/bank error);
- `PRED*`: feed the predictor the true next-hop law (clairvoyant `p_t`);
- `ALLOC*`: replace greedy knapsack by the exact allocator (`exp31_allocator_exact`);
- `CAL*`: replace the CDT knob `λ_t` by its clairvoyant optimum (removes the Prop-7 saturation/lag).

For each of the `2^4 = 16` subsets `S ⊆ {ID,PRED,ALLOC,CAL}` of oracle-substituted modules, run the exploitability oracle to get `E(S)`. The **Shapley value** `Φ_m = Σ_{S⊆M\{m}} w(S)·[E(S) − E(S∪{m*})]` gives an exact additive attribution with `Σ_m Φ_m = E(full) − E(all-oracle)` (Shapley efficiency). The certificate is the vector `(Φ_ID, Φ_PRED, Φ_ALLOC, Φ_CAL)` with held-out CIs (re-measured on fresh seeds, as `exp28` already does for the scalar). Conceptually this is the exploitability analogue of a performance-difference decomposition; it is *only possible because the pipeline is modular and each module has a computable oracle* — an end-to-end RL jammer (`train_jammer_br`) exposes no such intermediate oracles and can report only the scalar.

### (3) Precise prior art it surpasses + the exact gap
- **Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent RL" (PSRO), NeurIPS 2017** (in-house ref [47]) and **McAleer, Wang, Lanier, Lanctot, Baldi, Sandholm, Fox, "Anytime (Optimal) PSRO for Two-Player Zero-Sum Games," arXiv:2201.07700, 2022** — [link](https://arxiv.org/abs/2201.07700): PSRO/APSRO report a *scalar* exploitability (APSRO even minimises an exploitability-bounding restricted distribution via no-regret), of an end-to-end policy; no module attribution.
- **Population-Exploitability line: PSD-PSRO, arXiv:2306.16884 (defines Population Exploitability PE) and Global PSRO, arXiv:2605.28273 / IEEE IoT J.** — [PE](https://arxiv.org/pdf/2306.16884v1), [Global PSRO](https://arxiv.org/abs/2605.28273): generalise *what* exploitability is measured against (least-exploitable mixture over a population), not *which internal component* is responsible.
- **Zou et al. 2022 (DO-SINR anti-jamming)** — [link](https://mendeley.com/catalogue/1b37d990-7ad0-3215-b218-7460862ec242): double-oracle equilibrium value for anti-jam power allocation, monolithic, no attribution. **Exact gap:** no EW/EGTA/PSRO paper attributes exploitability to pipeline modules; the Shapley-exact, oracle-substitution decomposition of a *held-out exploitability lower bound* is new, and is a property a modular (non-end-to-end) autonomy stack uniquely admits. (Attribution tooling — Shapley values, Shapley 1953; the performance-difference lemma, Kakade & Langford, ICML 2002 — is standard; the *exploitability* decomposition and its PSRO instantiation are the contribution.)

### (4) Test plan
- **Machinery:** extend `exp28` with the four oracle-substitution switches on `OTSJammer`/`fast_ots_specs`; run `run_psro`/`exploitability` for all 16 subsets in `quick` mode; compute `Φ_m` on `heldout_exploitability`.
- **Metrics:** the attribution vector `(Φ_ID, Φ_PRED, Φ_ALLOC, Φ_CAL)`; an **attribution-faithfulness** consistency check `|E(full) − E(all-oracle) − Σ Φ_m| ≈ 0` (zero by efficiency); per-module held-out CIs.
- **Baselines:** the scalar `exp28` exploitability; an end-to-end RL jammer that can report only the scalar.
- **Expected quantitative result:** against reactive evaders, `Φ_PRED` and `Φ_CAL` dominate (prediction is steerable; CDT `λ` lags regime switches, Prop 7 saturation) with `Φ_ALLOC` small (knapsack near-exact); against oblivious LFSR at a *contested* sensor, `Φ_ID` dominates (the light bank mis-identifies). Expect one module to carry `>50%` of exploitability in each regime — an actionable "fix this module first" certificate.

### (5) Q1 significance + best-fit venue
First per-module exploitability certificate; a general diagnostic for *any* modular perception-action stack, demonstrated in EW. Best fit: **IEEE TIFS/TAES**, or a **NeurIPS Datasets & Benchmarks / evaluation** track (it is an evaluation methodology).

### (6) Feasibility / risk; real data?
Medium-high. **Risk:** (a) compute — 16× the `exp28` cost; mitigate with `quick=True`, fewer PSRO iters, and dropping to the `2·4=8` leave-one-out marginals if full Shapley is too costly (report leave-one-out as a lower-fidelity fallback). (b) The `CAL*` (clairvoyant `λ`) and `ID*` oracles must be unambiguous — both are definable from the generator ground truth the simulator holds. (c) Shapley order-dependence is handled exactly but needs enough seeds for tight CIs. **No real data required.**

---

## Proposal 4 — The Performatively-Stable Identify-Predict Operator (performative FH prediction)

### (1) Name + one-line claim
**PerfStable-ID.** Model the adaptive emitter as a *performative* distribution map — it re-keys/spreads *because* it is being predicted — and give a performatively-stable identify→predict operator with a **sensor-contracted stability condition** `(P_d − P_fa)·ε < γ/β` under which repeated re-identification converges to a stable, informative predictor; outside that region stability is impossible and the stable point degenerates to uniform-prediction + barrage, recovering Theorem 3.

### (2) The invention (operator + stability theorem)
Let `D(θ)` be the emitter's hop distribution induced when the jammer deploys identify-predict-allocate parameters `θ`. **Performative stability** (Perdomo et al.): `θ_PS ∈ argmin_θ E_{c∼D(θ_PS)} ℓ(θ; c)` — a fixed point of repeated risk minimisation (RRM), which is exactly what the OTS does when it re-fits its Fixed-Share expert mixture / bank each window. Perdomo et al. prove RRM contracts to `θ_PS` when `D(·)` is `ε`-sensitive (Lipschitz) and `ℓ` is `γ`-strongly convex, `β`-smooth, with contraction when `ε < γ/β`.

FH-specific invention:
- **Sensor contraction of sensitivity.** The emitter's reaction is observed only through the detection-level channel, whose strong-data-processing coefficient is the Dobrushin constant `P_d − P_fa` (Prop 4's lemma, `η_KL ≤ η_TV = P_d − P_fa`). Hence the *effective* sensitivity seen by the re-identification loop is `ε_eff = (P_d − P_fa)·ε`, and the contraction condition becomes **`(P_d − P_fa)·ε < γ/β`**. This predicts a counter-intuitive, testable sign: **a lossier sensor can *stabilise* the performative loop**, while a highly adaptive emitter (`ε` large) destabilises it.
- **Degenerate recovery of Theorem 3.** As the emitter approaches a worst-case re-keyer (CSPRNG, `ε_eff` effectively unbounded / `Π(β)→0`), no informative stable `θ` exists; the stable point is the uniform predictor and the allocator spends the budget as barrage — exactly Theorem 3's `κ→0` behaviour. So Theorem 3 is the `ε_eff`-large corner of this operator's stability diagram.
- **Stability–exploitability value.** In the contraction region the fixed-point denial sits strictly between `G*` (barrage) and the clairvoyant optimum; the operator is the repeated-game *stable* point. The performative *optimum* (Stackelberg-leader-optimal, accounting for the shift) generally differs and requires the leader to steer the emitter — connecting to online-Stackelberg regret ([Zhao & Zhu, arXiv:2301.11518](https://arxiv.org/html/2301.11518v1); [non-myopic agents, arXiv:2208.09407](https://arxiv.org/html/2208.09407v3)) and the learning/steering distinction of [Hardt & Mendler-Dünner, "Performative Prediction: Past and Future," arXiv:2310.16608](https://arxiv.org/html/2310.16608v1).

### (3) Precise prior art it surpasses + the exact gap
- **Perdomo, Zrnic, Mendler-Dünner, Hardt, "Performative Prediction," ICML 2020, PMLR 119** — [proceedings](https://proceedings.mlr.press/v119/perdomo20a/perdomo20a.pdf), [arXiv:2002.06673](https://arxiv.org/pdf/2002.06673v3): defines performative stability/optimality and the `ε < γ/β` RRM contraction, but for generic ML (strategic classification, credit scoring); **no sensing channel, no FH/EW, no contraction of `ε` by observation loss.**
- **Anagnostides, Chauhan, Panageas, Sandholm, "On the Computational Complexity of Performative Prediction," 2026 (arXiv:2601.20180)** — [link](https://ar5iv.labs.arxiv.org/html/2601.20180): extends the contraction/non-expansive regime to general norms — still generic; no ES instantiation. (See also the 2026 survey [arXiv:2602.10176](https://arxiv.org/html/2602.10176v1).)
- **In-house lit review [46]** ([_attached_lit_review.txt](/home/user/ots/research_notes/OTS%20novelty%20claims%20audit/_attached_lit_review.txt)) already *names* performative prediction = Stackelberg as the right frame but **does not instantiate** an operator or prove a stability result; in-house **Prop 5/6** (learning-rule identifiability under persistent excitation; inverse-game utility recovery) handle recovery under a *fixed* emitter rule, not a predictor-induced distribution shift. **Exact gap:** no performatively-stable *identify-predict* operator, no sensor-contraction stability condition `(P_d−P_fa)·ε < γ/β`, and no FH-ES instantiation; the "sensor loss aids stability" sign is new.

### (4) Test plan
- **Machinery:** make the emitter performative — an `AdaptiveEvasionGenerator`/learner whose re-key/spread rate is a smooth, tunable function of the deployed predictor's confidence (the `ε` knob). Run RRM: each window re-fit the OTS bank/predictor (`fhew/experts.py` Fixed-Share mixture — the convex log-loss gives `γ`, `β`), deploy, measure.
- **Metrics:** (i) iterate gap — predictive-law KL `‖θ_{k+1} − θ_k‖` vs iteration (geometric decay ⇒ contraction); (ii) locate the empirical stability boundary in `(ε, P_d − P_fa)` and compare to `γ/β` estimated from the loss curvature; (iii) fixed-point denial vs `G*` and vs clairvoyant.
- **Baselines:** non-performative oblivious emitter (RRM converges trivially); CSPRNG (no informative stable point — predictor → uniform, denial → `G*`, matches Theorem 3/`exp35` panel C).
- **Expected quantitative result:** a clean contraction/divergence transition matching the `(P_d−P_fa)·ε < γ/β` threshold within CIs; **degrading the sensor moves an unstable loop into the stable region** (the headline sign); fixed-point denial strictly `> G*` inside the contraction region and `→ G*` outside it.

### (5) Q1 significance + best-fit venue
First performative-prediction treatment of EW/FH and the first stability certificate for a closed-loop ES predictor; the sensor-contraction-aids-stability result is novel and counter-intuitive. Best fit: **ICML/NeurIPS** (performative prediction / learning in games) or **IEEE TIFS/TSP** (EW).

### (6) Feasibility / risk; real data?
Medium. **Risk:** the exact contraction constants (`γ`, `β` of the FH log-loss over the simplex) are cleanest for the entropy-regularised/quantal-response predictor — Prop 6 already uses a softmax/QRE head, which is strongly convex under entropy regularisation, so the constants are computable there; the full bank is validated empirically against that reduction. The emitter's `ε`-sensitivity must be Lipschitz in `θ` (achievable with a smooth confidence-responsive re-key rate). **No real data required**; a real adaptive-emitter trace would optionally test whether a fielded emitter's sensitivity sits inside the contraction region.

---

## Prior-art ledger (verification status, as of this session — UTC 2026-12-31)

**Verified this session (title/author/year/venue seen in search results):**
- Perdomo, Zrnic, Mendler-Dünner, Hardt — "Performative Prediction," ICML 2020, PMLR 119 — [mlr](https://proceedings.mlr.press/v119/perdomo20a/perdomo20a.pdf), [arXiv:2002.06673](https://arxiv.org/pdf/2002.06673v3). ✔
- Müller, Schneider, Skoulakis, Viano, Cevher — "Best of Both Worlds: Regret Minimization versus Minimax Play," ICML 2025, PMLR 267:45185–45211 — [arXiv:2502.11673](https://arxiv.org/abs/2502.11673), [mlr](https://proceedings.mlr.press/v267/muller25b.html). ✔
- Ganzfried & Sandholm — "Safe Opponent Exploitation," EC 2012 and ACM TEAC 3(2) Art. 8, 2015 — [EC12](http://www-2.cs.cmu.edu/~sandholm/safeExploitation.ec12.pdf), [TEAC15](https://cs.cmu.edu/~sandholm/safeExploitation.teac15.pdf). ✔
- McAleer, Wang, Lanier, Lanctot, Baldi, Sandholm, Fox — "Anytime (Optimal) PSRO for Two-Player Zero-Sum Games," arXiv:2201.07700, 2022 — [link](https://arxiv.org/abs/2201.07700). ✔ (APSRO; non-increasing exploitability via no-regret restricted distribution.)
- "Global Policy-Space Response Oracles for Two-Player Zero-Sum Games," arXiv:2605.28273, 2026 (+ IEEE IoT J. "…for Equilibrium Approximation in Large-Scale…") — [arXiv](https://arxiv.org/abs/2605.28273), [IEEE](https://ieeexplore.ieee.org/document/11812562). ✔ (uses Population Exploitability.)
- PSD-PSRO / Population Exploitability — arXiv:2306.16884 — [link](https://arxiv.org/pdf/2306.16884v1). ✔ concept; **exact title to verify.**
- Zou, Chen, Luo, Hu, Chen — "Equilibrium Approximating and Online Learning for Anti-Jamming Game of Satellite Communication Power Allocation," 2022 (DO-SINR) — [link](https://mendeley.com/catalogue/1b37d990-7ad0-3215-b218-7460862ec242). ✔ (the task's "Zou 2022.")
- Im & Lee — "Anti-Jamming Games in Multi-Band Wireless Ad Hoc Networks," arXiv:2111.11178 (`K*`-staying vs sweep equilibrium) — [link](https://arxiv.org/abs/2111.11178). ✔
- "Optimal Dwell Time for Frequency Hopping in a Stackelberg Game with a Smart Jammer," MLICOM 2019 (Springer LNICST) — [link](https://link.springer.com/chapter/10.1007/978-3-030-32388-2_35). ✔
- Li & Huang — "Agents That Certify Their Own Exploits: Confidence-Scheduled Restricted Responses for Safe Opponent Exploitation" (CS-RNR), arXiv:2607.28520, 2026 — [link](https://arxiv.org/pdf/2607.28520). ✔
- "Balancing Adaptability and Non-exploitability in Repeated Games" (LAFF), arXiv:2112.10314 — [link](https://arxiv.org/html/2112.10314v1). ✔
- Anagnostides, Chauhan, Panageas, Sandholm — "On the Computational Complexity of Performative Prediction," arXiv:2601.20180, 2026 — [link](https://ar5iv.labs.arxiv.org/html/2601.20180). ✔
- Hardt & Mendler-Dünner — "Performative Prediction: Past and Future," arXiv:2310.16608 — [link](https://arxiv.org/html/2310.16608v1). ✔
- Zhao & Zhu — "Online Learning in Stackelberg Games with an Omniscient Follower," arXiv:2301.11518 — [link](https://arxiv.org/html/2301.11518v1). ✔
- "Learning in Stackelberg Games with Non-myopic Agents," arXiv:2208.09407 (v3, 2025) — [link](https://arxiv.org/html/2208.09407v3). ✔
- "Decentralized Online Learning in General-Sum Stackelberg Games" (last-iterate), arXiv:2405.03158 — [link](https://arxiv.org/html/2405.03158v1). ✔
- Lanctot et al. — "A Unified Game-Theoretic Approach to Multiagent RL" (PSRO), NeurIPS 2017. ✔ (via in-house ref [47] + search corroboration.)

**Named from the in-house lit review but NOT re-verified this session (confirm bibliographic record before citing):**
- Gao, Xiao, Wu, Xiao, Shao — "Game theory-based anti-jamming strategies for frequency hopping wireless communications," IEEE TWC 17(8), 2018 (in-house ref [11]). ⚠ verify volume/pages.
- McCracken & Bowling (2004) and Johanson, Zinkevich & Bowling, NeurIPS 2007 (restricted-Nash-response lineage) — seen only as citations inside the CS-RNR abstract. ⚠ verify.
- Bubeck & Slivkins, "The best of both worlds: stochastic and adversarial bandits," COLT 2012 (origin of the "best of both worlds" phrasing). ⚠ not searched this session; standard result.
- Standard tools invoked (not EW-specific, cited as machinery): Shapley (1953) value; Kakade & Langford (ICML 2002) performance-difference lemma; Blackwell (1956) approachability. ⚠ exact citations standard but unverified here.

**Never cite without a primary-source check:** in-house `_attached_lit_review.txt` itself flags refs [13]–[15],[29],[31]–[32],[40]–[45],[48]–[50] as preprint-vs-published unverified; ref [48] "Global PSRO" is now resolved to arXiv:2605.28273 (above).

---

## Cross-cutting notes, shared risks, and gaps

**Takeaway.** All four proposals are *orthogonal* to the two in-house results and to each other: P1 characterises *when* prediction has value (a boundary); P2 gives a *policy* that is safe and exploitative (a guarantee); P3 attributes exploitability to *modules* (a decomposition); P4 models the *closed-loop dynamics* of being predicted (an operator/fixed point). They reuse one shared fact — the barrage floor `G*` and the sensor Dobrushin coefficient `P_d − P_fa` — as the connective tissue, so the same `fhew` machinery (`run_psro`, `RandomBarrageJammer`, `uniform_denial_ceiling`, `DwellTracker`, the Fixed-Share mixture) tests all four.

**Real-data judgement (per the task):** none of the four *requires* real data — each is a theorem/certificate validated on the `fhew` simulator, consistent with how `exp28`/`exp35` already validate Theorem 3 and the PSRO certificate. Real recorded-IQ emitter traces would only *strengthen* P1 (showing a real emitter's dwell/adaptivity operating point) and P4 (testing whether a real emitter's sensitivity sits in the contraction region); they are optional external-validity add-ons, not load-bearing.

**Shared risks:**
- **Compute:** P3 (16× PSRO) is the heaviest; mitigate with `quick` mode / leave-one-out fallback. P1's grid and P4's RRM sweep are embarrassingly parallel over seeds.
- **Reduction vs full pipeline:** P1 and P4 likely prove cleanly only for a reduced one-tone / QRE-head model, with the full multi-tone knapsack pipeline validated empirically against the predicted boundary — standard practice, and `exp35` already pairs each in-house theorem with an episode-by-episode check, so the pattern is established.
- **Floor-as-zero recentring (P2):** valid only because `RandomBarrage` guarantees *exactly* `G*`; if a future, stronger barrage model changed the floor, the recentring constant moves — tie the certificate to `uniform_denial_ceiling` programmatically.

**Gaps / open questions the report-writer should flag:**
- The exact closed-form `κ_crit` (P1) and the exact `(γ, β)` of the FH log-loss (P4) were not derived here — only their existence/structure and the sensor-contraction factor `(P_d − P_fa)`. These are the first theorems to attempt.
- Whether the BOBW `O(1)` safety constant (P2) can be made *uniform* across the whole evader library (not just per-opponent) needs checking against Müller et al.'s comparator-margin dependence.
- No single prior paper combines *all* of {lossy detection-level sensor, multi-tone budget allocation, adaptive emitter, worst-case certificate} — the in-house synthesis (`_attached_lit_review.txt` §E) argues this seam is unoccupied, which these four proposals exploit; a dedicated novelty check against 2025–2026 EW-RL preprints (Rao et al. [13][14], Zhang & Wu [15]) is advisable before submission since that literature is "almost entirely recent."

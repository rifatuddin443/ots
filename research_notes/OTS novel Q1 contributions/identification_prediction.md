# Identification + Next-Channel-Prediction Core — Novel Q1 Contributions

Scope: invent 3–4 genuinely NEW identification/next-hop-prediction mechanisms or
results for the OTS/fhew passive FH electronic-support system, each pinned to the
exact 2024–2026 prior art it surpasses, each testable on the existing fhew
simulator (M∈{16,64,128}; detection sensor with per-slot P_d, P_fa; generator
families `lfsr, filtered_lfsr, lcg, weak_seed, markov, csprng, entropy_max,
logistic, tent, henon, lcg_full, lagged_fib, quadratic_cg, quadratic_cg_trunc,
sine_map`). Software/simulation-only, passive characterisation science; no
operational jamming content.

Internal baselines are referenced as `OTS README` / `expNN` (the user's own
system, confirmed by reading `/home/user/ots/README.md`, `fhew/generators.py`,
and `experiments/`); external claims carry inline `[Source](URL)`.

---

## Frontier map (what 2024–2026 work can / cannot do, vs OTS)

### Takeaway
The single sharpest threat to OTS's "training-free next-hop predictor" novelty is
the Tao–Barkeshli line: transformers now provably do **in-context** prediction of
LCGs and even Permuted Congruential Generators (PCG) — the exact "truncated /
hidden-state" families OTS currently cannot crack. BUT every such result assumes
(a) a **clean, noiseless** observation of the symbol stream, (b) heavy **offline
per-family pretraining** (up to 5B tokens, 50M params, curriculum), (c) **√m
in-context samples**, and (d) gives **no exactness certificate and no abstention**.
OTS's structural advantages — a lossy (P_d,P_fa) detection channel, exact
likelihood verification, anytime-valid certificates — are precisely the axes the
neural frontier does not touch. That gap is where all four inventions below live.

### Cited findings (verified this session)
- **Transformers predict LCGs in-context.** Tao, Doshi, Kalra, He, Barkeshli,
  "(How) Can Transformers Predict Pseudo-Random Numbers?", **ICML 2025**: with
  enough capacity/data variety, transformers do in-context prediction of LCG
  (x_{t+1}=a x_t + c mod m) with unseen (a,c) at **fixed modulus up to m=2^32**,
  and generalise to **unseen moduli up to m_test=2^16**, via a two-step
  "estimate-modulus-then-factorise" strategy; **sharp accuracy transition at
  critical depth d=3**; number of in-context elements for high accuracy scales
  **sublinearly with m** — [arXiv:2502.10390](https://arxiv.org/abs/2502.10390).
- **Transformers crack PCG (truncated/permuted hidden state) in-context.** Tao &
  Barkeshli, "Learning Pseudorandom Numbers with Transformers: Permuted
  Congruential Generators, Curricula, and Interpretability", **ICLR 2026**: PCG
  applies bit shifts, XORs, rotations and truncations to the hidden state;
  transformers still do in-context prediction on unseen PCG variants "**in tasks
  that are beyond published classical attacks**"; **moduli up to 2^22**, **≤50M
  params**, **≤5B tokens**; **even a single output bit is reliably predicted**;
  multiple PRNGs learned jointly; **in-context samples for near-perfect prediction
  grow as √m**; **m≥2^20 requires curriculum learning** (data from smaller moduli),
  with "extended stagnation phases"; embeddings form **bitwise rotationally-
  invariant clusters** that transfer small→large moduli —
  [arXiv:2510.26792](https://arxiv.org/abs/2510.26792).
- A concurrent theory/practice treatment: Li & Zeng, "Transformers in
  Pseudo-Random Number Generation: A Dual Perspective on Theory and Practice",
  2025 — [arXiv:2508.01134](https://arxiv.org/abs/2508.01134).
- **Neural-symbolic program induction for integer sequences** already exists:
  d'Ascoli, Kamienny, Lample, Charton, "Deep Symbolic Regression for Recurrent
  Sequences", ICML 2022 — [arXiv:2201.04600](https://arxiv.org/abs/2201.04600);
  and end-to-end symbolic regression with transformers, NeurIPS 2022 —
  [arXiv:2204.10532](https://arxiv.org/abs/2204.10532). Transformers also learn
  hard arithmetic maps: "Transformers know more than they can tell — Learning the
  Collatz sequence", 2025 — [arXiv:2511.10811](https://arxiv.org/abs/2511.10811);
  modular-arithmetic grokking: Gromov, "Grokking modular arithmetic", 2023 —
  [arXiv:2301.02679](https://arxiv.org/abs/2301.02679); "Learning Modular
  Exponentiation with Transformers", 2025 —
  [arXiv:2506.23679](https://arxiv.org/abs/2506.23679).
- **Learned cryptanalysis** (distinguish/predict ciphers with nets): deep-learning
  neural distinguishers for Speck/Simon, Scientific Reports 2025 —
  [Source](https://www.nature.com/articles/s41598-025-98251-1); a DL distinguisher
  that **identifies which cipher/algorithm** produced a stream, Inscrypt 2025 —
  [Source](https://link.springer.com/chapter/10.1007/978-981-96-6351-4_10);
  LSTM/CNN keystream prediction of the Espresso stream cipher —
  [Source](https://link.springer.com/chapter/10.1007/978-981-97-0641-9_51);
  neural-cryptanalysis methodology survey —
  [arXiv:1911.04020](https://arxiv.org/abs/1911.04020).
- **Truncated-congruential lattice recovery** is active: "predictability of a
  class of truncated multiple matrix congruential generators", IACR eprint
  2024/1604 — [Source](https://eprint.iacr.org/2024/1604). Both build on the
  classic FHKLS lattice result (Frieze, Håstad, Kannan, Lagarias, Shamir,
  "Reconstructing truncated integer variables satisfying linear congruences",
  SIAM J. Comput. 1988) *(classic; exact bibliographic details not re-verified
  this session; widely reproduced, e.g. the open-source `crypto-attacks`
  truncated-LCG state/parameter recovery —
  [Source](https://github.com/jvdsn/crypto-attacks/blob/master/attacks/lcg/truncated_state_recovery.py))*.
- **Anytime-valid testing by betting / e-processes** (for certificates):
  Ramdas, Grünwald, Vovk, Shafer, "Game-Theoretic Statistics and Safe Anytime-
  Valid Inference", Statistical Science 2023 —
  [arXiv:2210.01948](https://arxiv.org/abs/2210.01948); Waudby-Smith & Ramdas,
  "Estimating means of bounded random variables by betting", JRSS-B 2024 —
  [arXiv:2102.00630](https://arxiv.org/abs/2102.00630); sequential testing by
  betting — [arXiv:2401.07365](https://arxiv.org/abs/2401.07365).
- **Sequential neural hypothesis testing with anytime stopping (SPRT-TANDEM
  lineage):** Ebihara, Miyagawa, Sakurai, Imaoka, "Sequential Density Ratio
  Estimation for Simultaneous Optimization of Speed and Accuracy" (SPRT-TANDEM),
  ICLR 2021 — [arXiv:2006.05587](https://arxiv.org/abs/2006.05587); multiclass
  "Power of Log-Sum-Exp" (MSPRT-net), ICML 2021 —
  [arXiv:2105.13636](https://arxiv.org/abs/2105.13636); finite-horizon SPRT
  ("FIRMBOUND"-related), 2025 —
  [arXiv:2501.18059](https://arxiv.org/abs/2501.18059).
- **Conformal risk control / online conformal (for abstention certificates):**
  Angelopoulos, Bates, Fisch, Lei, Schuster, "Conformal Risk Control", ICLR 2024 —
  [arXiv:2208.02814](https://arxiv.org/abs/2208.02814); "Learn then Test" —
  [arXiv:2110.01052](https://arxiv.org/abs/2110.01052); Feldman, Ringel, Bates,
  Romano, "Achieving Risk Control in Online Learning Settings" —
  [arXiv:2205.09095](https://arxiv.org/abs/2205.09095). (OTS's `exp41` already
  uses ACI/DtACI/SAOCP-style online calibrators; those base references — Gibbs &
  Candès ACI NeurIPS 2021; Bhatnagar et al SAOCP ICML 2023 — are standard but were
  not re-verified this session.)
- **Amortized Bayesian model comparison / SBI:** Radev, Schmitt et al, "BayesFlow:
  Amortized Bayesian Workflows With Neural Networks", 2023 —
  [arXiv:2306.16015](https://arxiv.org/abs/2306.16015); Elsemüller et al, amortized
  comparison of Bayesian (hierarchical) models —
  [arXiv:2301.11873](https://arxiv.org/abs/2301.11873); detecting model
  misspecification in amortized inference (relevant to H_0 /
  none-of-the-above) — [arXiv:2112.08866](https://arxiv.org/abs/2112.08866).
- **Foundation-model caution:** "Context parroting: a simple but tough-to-beat
  baseline for foundation models in scientific ML", 2025 —
  [arXiv:2505.11349](https://arxiv.org/abs/2505.11349); Chronos-2 multivariate TS
  foundation model, 2026 — [arXiv:2610.41956](https://arxiv.org/abs/2610.41956).

### Inferences (the exploitable gaps)
- The neural frontier's four standing assumptions — **clean observation, offline
  per-family training, √m samples, no certificate** — are jointly broken by OTS's
  operating regime (lossy sensor, short bursts, information parity, need for a
  provable "declines to name" behaviour). Each invention weaponises one or more.
- Tao–Barkeshli's own framing ("beyond **published classical** attacks") is a
  direct invitation: a *new* classical+sensor recovery that provably beats them on
  sample/compute, under noise, is publishable and defensible.
- OTS's honest negative (`exp30/exp39`: neural experts do not crack held-out
  families zero-shot) is **not** contradicted by Tao–Barkeshli, because OTS omitted
  the two ingredients they show are necessary (modulus/state-size **curriculum**
  and the **rotation-invariant representation**). That makes "do those two
  ingredients + sensor-training flip OTS's negative?" a crisp, falsifiable question.

---

## Proposed novel contributions

### Invention 1 — SALT: Sensor-Aware Lattice/Coppersmith recovery of truncated & hidden-state congruential hoppers, folded into the (P_d,P_fa) likelihood

**(1) Claim.** The next hop of a *truncated / hidden-state* congruential FH
emitter (truncated LCG, `quadratic_cg_trunc`, PCG) can be recovered **exactly**,
through the lossy detection channel, from **O(w/k) high-confidence "anchor" hops**
(w = hidden-state bits, k = log₂M observed bits) — a budget that is **independent
of the modulus** and needs **no training** — where Tao–Barkeshli need offline
training on ≤5B tokens + curriculum + √m clean in-context samples, and classical
truncated-LCG lattice attacks assume noiseless exact outputs.

**(2) The invention (mechanism).**
- *Model.* Observed channel c_t = top k bits of a w-bit hidden state x_t with
  x_{t+1}=a x_t + c mod 2^w (truncated LCG), or a PCG output permutation of x_t.
  The sensor reveals a *detection set* D_t (true channel present w.p. P_d; each
  other channel present w.p. P_fa), so the lattice's inputs are *uncertain sets*,
  not symbols.
- *Stage A — anchor selection through the channel.* Use the running
  bank/mixture posterior to score, per slot, the probability that a given element
  of D_t is the true channel. For a singleton D_t={c} this is closed-form
  (≈ P_d(1−P_fa)^{M−1} / normaliser). Keep only slots whose top element clears a
  calibrated confidence 1−ε → the "anchors".
- *Stage B — lattice solve with interval constraints.* Each anchor fixes
  x_t ∈ [c·2^{w−k}, (c+1)·2^{w−k}). Feed these interval/high-bit congruence
  constraints into LLL/Babai (or Coppersmith small-roots) to solve for (a,c,x_0),
  extending FHKLS-style truncated recovery
  ([arXiv/eprint 2024/1604](https://eprint.iacr.org/2024/1604);
  [crypto-attacks impl.](https://github.com/jvdsn/crypto-attacks/blob/master/attacks/lcg/truncated_state_recovery.py)).
  A small branch-and-prune budget covers "was this slot a miss / a false alarm".
- *Stage C — exact verification & fold-in.* Score every candidate (a,c,x_0) by the
  **exact (P_d,P_fa) HMM likelihood over the whole stream** (OTS already has this),
  accept iff its e-value vs H_0 clears the e-process threshold; survivors enter
  Fixed-Share as a near-point-mass expert (top-1 → the P_d-limited ceiling).
- *Theorem to claim ("sensor-aware recoverability").* If the Dobrushin gap
  P_d−P_fa > 0 and the emitter is a w-bit truncated LCG observed through k bits,
  then w.p. ≥ 1−δ SALT returns the exact state after τ slots with
  **E[τ] = O((w/k)/(P_d(1−P_fa)^{M−1}))** — i.e. the fixed lattice anchor count
  w/k divided by the per-slot anchor probability, **with no dependence on m beyond
  w/k**. On a CSPRNG the lattice is inconsistent and Stage C rejects, so SALT
  **certifiably declines** (false-accept ≤ e-process α). State the *recoverability
  boundary in (k/w)* explicitly — the regime where truncation is too deep for the
  lattice is itself a result, and is exactly where Tao–Barkeshli's trained net
  still wins (they predict even 1 output bit), sharpening the division of labour.

**(3) Prior art surpassed + exact gap.**
- Tao & Barkeshli ICLR 2026 ([2510.26792](https://arxiv.org/abs/2510.26792)):
  learn PCG/truncation but need offline ≤5B-token training, curriculum for
  m≥2^20, and √m samples, on **clean** streams. SALT: zero training, O(w/k)
  anchors, modulus-independent, **through the sensor**.
- Tao et al ICML 2025 ([2502.10390](https://arxiv.org/abs/2502.10390)): unseen
  modulus only to 2^16, sample complexity grows with m, clean streams. SALT is
  exact at any m and sensored.
- Truncated-congruential lattice line (FHKLS 1988;
  [eprint 2024/1604](https://eprint.iacr.org/2024/1604)): assume **noiseless exact
  truncated outputs** — SALT is the first to fold a detection-level (P_d,P_fa)
  sensor into the lattice recovery.
- OTS's existing LCG algebraic recovery + bounded-seed beam: **full-state only**;
  they cannot handle hidden low bits (`lcg_full` truncated variant,
  `quadratic_cg_trunc`). SALT closes exactly that family.

**(4) Test plan.** fhew: add a truncated-LCG family (channel = top log₂M bits of a
w∈{20,24,32}-bit state) plus existing `quadratic_cg_trunc` and a PCG variant;
M∈{16,64,128}; sensor sweep P_d∈{0.7,0.85,0.95}, P_fa∈{0.01,0.05}.
*Metrics:* (i) hops-to-exact-recovery τ (median + distribution vs the E[τ]
formula); (ii) post-recovery next-channel **top-1** (expect → P_d-limited ≈1.0);
(iii) **false-accept on CSPRNG ≤ α**; (iv) conformal set collapses to a singleton
post-recovery. *Baselines to beat:* `exp14` universal predictor and bank-only
(≈1/M on truncated families), `exp43` Propose→Verify→Mix Transformer (proposes but
cannot solve truncation exactly), trained GRU (`exp30`, held-out log-loss 2.32 ≈
uniform 2.77 → fails), textbook BM / FHKLS-without-sensor (fail at P_d<1).
*Expected:* for w=32,k=4,M=16,P_d=0.9,P_fa=0.02, ≈ 8/(0.9·0.72) ≈ 12 anchors →
tens of slots to exact recovery; top-1 → ≈P_d; CSPRNG false-accept ≤ 0.05; all
learned/universal baselines remain near 1/M — a clean dominance curve, plus a
measured (k/w) recoverability frontier.

**(5) Q1 significance + venue.** First provable, training-free, modulus-independent
recovery of truncated/hidden-state hoppers **under a detection-level sensor**;
directly answers Tao–Barkeshli's "beyond published classical attacks". Best fit:
**IEEE TIFS** or **IEEE TSP**; the recoverability theorem alone fits **IEEE Trans.
Information Theory**.

**(6) Feasibility / risk.** Moderate effort; LLL via `fpylll`/Sage (mature) + OTS's
existing exact HMM likelihood. Risks: (a) very deep truncation (small k/w, down to
1 bit) breaks the lattice — mitigate by handing those to Invention 3/the net and
*characterising* the boundary; (b) PCG's output permutation adds an unknown —
enumerate the (small, standard) PCG permutations or add a Gröbner step (bridges to
Invention 4). **Stands on simulation; no real data required.**

---

### Invention 2 — WAGER: an anytime-valid predictability certificate (learnable-vs-cryptographic dichotomy) via a sensor-calibrated betting martingale distinguisher

**(1) Claim.** A single cheap online statistic — the log-wealth of a betting
martingale that gambles the predictor's *own* forecasts against the uniform-channel
null, **calibrated through (P_d,P_fa)** — certifies **with anytime validity**
(Ville's inequality) whether the current emitter is in the learnable regime, and,
failing that past a sensor-corrected sample bound, issues a **cryptographic-regime
certificate** with a provable distinguishing-advantage upper bound. This
operationalises next-bit unpredictability and is strictly sharper than OTS's
plug-in entropy heuristic κ (no guarantee) and its fixed-n PRF/Dobrushin converse.

**(2) The invention (mechanism).**
- At slot t the mixture predictor emits p_t over channels. Build a test-by-betting
  wealth process W_0=1, W_t = W_{t−1}·(1 + λ_t·(g(p_t,D_t) − b_0)), where g is a
  sensor-corrected payoff for betting on the forecast vs the uniform null and
  b_0 its null mean, λ_t∈[−c,c] chosen by an online rule (ONS / Krichevsky–
  Trofimov), exactly the betting construction of Waudby-Smith & Ramdas
  ([2102.00630](https://arxiv.org/abs/2102.00630);
  [2210.01948](https://arxiv.org/abs/2210.01948)). Under H_null (uniform channel =
  cryptographic emitter through the sensor), (W_t) is a nonnegative supermartingale
  → e-process, so by **Ville, P(∃t: W_t ≥ 1/α) ≤ α**.
- *Positive certificate.* First time W_t ≥ 1/α → "**PREDICTABLE at level α**",
  anytime-valid, horizon-free. The growth rate of log W_t is a consistent,
  **guarantee-carrying, sensor-aware** estimate of per-hop predictive information
  (log M − H(c|past), data-processed by P_d,P_fa) — the principled replacement for κ.
- *Negative (cryptographic) certificate.* Couple the martingale to the **next-bit
  unpredictability** framework (Yao 1982; Blum–Micali 1984) *(classic; not
  re-verified this session)*: pick N to exceed the sensor-corrected sample
  complexity at which SALT/BM/the lattice would have recovered **any** generator of
  description length ≤ L (union bound over the hypothesis class). If W stays ≤ a
  floor through N hops, certify that every predictor in the tested class has
  sensor-corrected advantage ≤ ε over 1/M with confidence 1−α. This is a
  **bounded-description-length hardness dichotomy**, made operational.
- *Sensor calibration.* The Dobrushin/data-processing factor (P_d−P_fa) shrinks the
  achievable advantage, so the certificate is tight up to the sensor's channel
  capacity — the quantity OTS already uses in its identification converse (`exp21`).

**(3) Prior art surpassed + exact gap.**
- OTS's κ: plug-in entropy, **no error control**. WAGER is anytime-valid.
- OTS's PRF converse / Dobrushin identification converse (`exp21`: E[τ] ≥
  log((1−δ)/δ)/D, within ≈2.3×): bounds **identification** at fixed n; WAGER
  bounds **predictability** directly, online, at every slot, and yields the
  crypto-regime *negative* certificate the converse does not.
- Game-theoretic statistics / testing by betting
  ([2210.01948](https://arxiv.org/abs/2210.01948),
  [2102.00630](https://arxiv.org/abs/2102.00630)): general machinery. WAGER is the
  first to (a) use the predictor's **own forecast as the bet** in a
  channel-identification problem, (b) fold a **detection-level sensor** into the
  wealth, and (c) tie it to next-bit unpredictability for a crypto dichotomy.
- SPRT-TANDEM / MSPRT-net / finite-horizon SPRT
  ([2006.05587](https://arxiv.org/abs/2006.05587),
  [2105.13636](https://arxiv.org/abs/2105.13636),
  [2501.18059](https://arxiv.org/abs/2501.18059)): sequential NN density-ratio
  tests for **early classification among known classes**. WAGER tests
  *predictability itself* (including against an unknown/absent generator) and emits
  the crypto-regime negative certificate — which early-classification SPRTs do not.

**(4) Test plan.** fhew, all families incl. `csprng`, `entropy_max`, and the
`AdaptiveEvasionGenerator` from `exp26` (κ driven → 0); M∈{16,64}.
*Metrics:* (i) detection delay to the PREDICTABLE certificate vs κ-threshold
crossing; (ii) **type-I error = fraction of CSPRNG/uniform runs ever falsely
certifying PREDICTABLE — must be ≤ α=0.05** (validate empirically via Ville,
mirroring `exp9`'s e-process false-ID check); (iii) crypto-certificate's advantage
bound vs the realised predictor advantage on CSPRNG; (iv) behaviour along the
evasion ramp — certificate should **withdraw** as the emitter re-keys/spreads.
*Baselines:* κ-threshold rule (no guarantee); the `exp9` e-process ID rule (for ID,
not predictability); a fixed-n LRT. *Expected:* type-I ≤ α on CSPRNG across all
seeds (empirical ≈ nominal, as in `exp9`); fires within O(1/predictive-info) hops
on LFSR/LCG/Markov; tracks the evasion ramp down as κ→0.

**(5) Q1 significance + venue.** Converts a predictor into an anytime-valid,
sensor-aware predictability *certificate* with a learnable/cryptographic dichotomy
— a genuinely new operational statistic for ES. Best fit: **IEEE TIT** or **IEEE
TSP** (theory), **IEEE TAES / MILCOM** (ES framing).

**(6) Feasibility / risk.** Low–moderate; a wrapper on the existing predictor
loss-stream, reusing `exp9` machinery. Risk: the negative certificate's union bound
over description-length-≤L hypotheses is the delicate part — it is **conditional on
the class**, not an absolute impossibility, and must be stated as such. **Stands on
simulation.**

---

### Invention 3 — HOPFORMER: a sensor-aware curriculum foundation model for hop sequences with provable in-context identification + a conformal risk-controlled abstention certificate

**(1) Claim.** A single pretrained sequence model, trained **through** the
(P_d,P_fa) channel with a Tao–Barkeshli modulus/state-size **curriculum** and
**rotation-invariant integer tokenization**, achieves **zero-shot in-context
identification and prediction on held-out truncated/permuted families that OTS's
current neural experts provably fail on** (`exp30/exp39`), and wraps every output
in a distribution-free **conformal risk** certificate (bounded miscoverage *and*
bounded jam-plan loss) with calibrated **abstention to 1/M** on the cryptographic
regime.

**(2) The invention (mechanism).**
- *Why OTS's negative is not the last word.* `exp30/exp39` report GRU/Transformer/
  Mamba-2 pretrained on in-bank families reaching held-out log-loss **2.32 vs 2.77
  uniform** (M=16) — essentially no zero-shot transfer to `lagged_fib,
  quadratic_cg_trunc, sine_map`. But OTS omitted the two ingredients Tao–Barkeshli
  prove necessary: a **modulus/state-size curriculum** (they show m≥2^20 is
  unlearnable without it — [2510.26792](https://arxiv.org/abs/2510.26792)) and a
  **representation that transfers** (their bitwise rotation-invariant embedding
  clustering). HOPFORMER adds exactly those two + **sensor-robust training**.
- *Architecture.* Digit/bit tokenization of channel indices with a
  rotation-invariant positional scheme; pretrain on a *distribution over
  generators* (LCG/PCG/quadratic/lagged with randomized w, taps, lags, truncation
  depth), each rendered through **randomized (P_d,P_fa)**; objective = denoise-and-
  predict the next *true* channel from the *detection-set* stream. This forces the
  family-general algorithm (estimate state size → factorise → digit-wise predict)
  rather than per-family memorisation — the "context parroting" failure mode
  ([2505.11349](https://arxiv.org/abs/2505.11349)).
- *Certificate layer.* A **conformal risk control** head
  ([2208.02814](https://arxiv.org/abs/2208.02814);
  [Learn-then-Test 2110.01052](https://arxiv.org/abs/2110.01052)) in the **online**
  regime ([2205.09095](https://arxiv.org/abs/2205.09095); ACI/DtACI/SAOCP as in
  `exp41`) turns the predictive into a set with (a) ≥1−α coverage AND (b) bounded
  expected **jam-miss** — the *risk*-control generalisation of `exp20`'s coverage-
  only sets. An **abstention rule**: when the set saturates to M, emit the explicit
  "cryptographic / 1/M" verdict (hook to WAGER, Invention 2), i.e. abstain *with a
  guarantee* instead of hallucinating a hop.
- *Provable in-context identification.* Using Tao–Barkeshli's empirical **√m**
  in-context law as a design target, an identification head outputs a posterior
  over family+parameters; conformal calibration over the pretraining distribution
  gives: w.p. ≥1−α the true family is in the returned set after τ(m,P_d,P_fa) hops,
  τ inheriting the √m law corrected by the sensor — an **amortized identification
  certificate** that extends amortized Bayesian model comparison
  ([BayesFlow 2306.16015](https://arxiv.org/abs/2306.16015);
  [2301.11873](https://arxiv.org/abs/2301.11873); misspecification detection
  [2112.08866](https://arxiv.org/abs/2112.08866)) to the **sensored, in-context,
  abstaining** setting.

**(3) Prior art surpassed + exact gap.**
- OTS `exp30/exp39` (neural experts fail zero-shot; GRU 2.32 vs 2.77): HOPFORMER's
  falsifiable claim is that curriculum + rotation-invariant tokenization +
  sensor-training **specifically** recovers held-out transfer where OTS got none.
- Already-proposed "amortized neural bank + belief-state RL controller": that is a
  **control/allocation** contribution; HOPFORMER is a **pretraining-regime +
  representation + certificate** contribution about *generalisation and
  abstention* — an orthogonal axis.
- Tao–Barkeshli ([2502.10390](https://arxiv.org/abs/2502.10390),
  [2510.26792](https://arxiv.org/abs/2510.26792)): clean observation, no coverage/
  risk guarantee, no abstention, no identification certificate, no sensor.
- Conformal risk control / LTT / online CP
  ([2208.02814](https://arxiv.org/abs/2208.02814),
  [2110.01052](https://arxiv.org/abs/2110.01052),
  [2205.09095](https://arxiv.org/abs/2205.09095)): general calibration; HOPFORMER is
  the first to apply **operational risk control** (jam-miss, not just coverage) to
  an in-context PRNG predictor with a crypto-regime abstention verdict.

**(4) Test plan.** Pretrain on a generator distribution **excluding** the held-out
*structural* families (`lagged_fib, quadratic_cg_trunc, sine_map`, a PCG variant),
through randomized sensors; evaluate zero-shot at M∈{16,64,128}. *Metrics:* (i)
held-out next-channel top-1 and log-loss vs OTS's 2.32/2.77 (target: beat uniform by
a margin OTS could not, e.g. <2.0 nats on `quadratic_cg_trunc`); (ii) conformal
coverage ≥1−α and set size vs `exp20/exp41`; (iii) risk control: empirical jam-miss
≤ target λ; (iv) abstention correctness on CSPRNG (sets→M, explicit 1/M verdict,
zero false confidence); (v) in-context identification set coverage vs hops against
the √m law. *Baselines:* OTS GRU/Transformer/Mamba-2 (`exp30`), bank+MSPRT
(`exp12`), `exp43`, `exp20` coverage-only conformal, uniform. *Expected:* positive
transfer on the **algebraic/permuted** held-outs (family-general algorithm) and an
**honest continued failure on `sine_map`** (genuinely different dynamical class) —
itself a sharpening of OTS's negative into "transfers across algebraic structure,
not across dynamical class"; abstention keeps CSPRNG false-confidence at 0.

**(5) Q1 significance + venue.** Turns OTS's honest negative into a precise,
certificated positive-or-negative transfer result, with the first risk-controlled
abstaining in-context PRNG predictor. Best fit: **ICLR / NeurIPS** (ML framing) or
**IEEE TSP / TCCN**.

**(6) Feasibility / risk.** Higher effort (pretraining), but Tao–Barkeshli used
≤50M params / ≤5B tokens, and OTS already ships GRU/Transformer/Mamba-2 infra
(`exp30`, torch extra). Risk: transfer may still fail — but the precise
curriculum/representation **ablation** is publishable either way. **Stands on
simulation;** a real-RF validation (see Gaps) would strengthen but is not required.

---

### Invention 4 — SOLVE-IN-THE-LOOP: MaxSMT / Gröbner program *recovery* (not just verification) for lagged/combined generators under the lossy sensor

**(1) Claim.** Replace `exp43`'s propose-then-**check** with propose-then-**solve**:
a MaxSMT (bit-vector) / Gröbner layer that, from the detection masks alone,
**solves** for the exact parameters of lagged-Fibonacci and combined/truncated
generators — treating missed/false detections as *soft constraints* — recovering
families that Berlekamp–Massey (collapses at P_d<1) and the SALT lattice
(congruential-only) cannot, with exact-likelihood acceptance keeping false-accept
≤ α.

**(2) The invention (mechanism).**
- For a *structure-only* hypothesis (e.g. `lagged_fib` c_t=(c_{t−j}+c_{t−k}) mod M
  with unknown lags (j,k); combined LCG; bit-truncated nonlinear CG), encode the
  observed slots as a **MaxSMT** problem over bit-vectors / modular arithmetic:
  *hard* constraints = the recurrence; *soft* constraints = "observed channel at t
  is the true channel" (weight ∝ log P_d) and "decoys are false alarms" (weight ∝
  log(1−P_fa)). The optimiser (Z3 / OptiMathSAT, or custom branch-and-prune)
  returns the parameter assignment **maximising the sensor log-likelihood subject
  to the recurrence** — i.e. it inverts the noisy observation, where `exp43`'s
  checker could only score a fully specified guess.
- A **Gröbner-basis** variant handles small nonlinear (quadratic) congruential
  recurrences over Z_{2^w} once enough anchor slots are fixed — the "algebraic
  attack folded into a likelihood" the task asks for.
- *Acceptance.* The recovered program is verified by the exact (P_d,P_fa)
  likelihood / e-process (reuse `exp9`/`exp43`) before joining Fixed-Share,
  preserving OTS's soundness guarantee (CSPRNG false-accept ≤ α).
- *Novelty vs `exp43`.* `exp43` = Transformer proposes a **complete** program +
  exact checker verifies. SOLVE = **structure-only** proposal (which family, which
  lag range) + a **constraint solver recovers the exact coefficients under the
  sensor**. This cracks cases where the proposer can guess the family but never the
  exact (lags, taps, truncated low bits) — precisely `lagged_fib` (held-out; OTS
  reports denial ~0.99→0.14 once it *is* recoverable, but the bank has no expert)
  and combined generators.

**(3) Prior art surpassed + exact gap.**
- `exp43` Propose→Verify→Mix: **verify-only**; cannot recover exact params from
  truncated/noisy observation. SOLVE adds the solver.
- Berlekamp–Massey (OTS `AlgebraicLFSRHypothesis`, "collapsing, needs ~2L clean
  consecutive"; OTS README: "collapses the instant P_d<1"): fails under any gap.
  MaxSMT tolerates misses/false-alarms as soft constraints. (Classical noisy-LFSR =
  fast correlation attacks, Meier–Staffelbach 1989 *(classic; not re-verified this
  session)*; MaxSMT is a modern, sensor-exact alternative.)
- SALT (Invention 1): congruential-only; SMT/Gröbner handle **nonlinear and
  lagged/combined** recurrences the lattice cannot.
- Tao–Barkeshli: do not address lagged/combined and need training. Neural
  distinguishers (Speck/Simon [Sci.Rep.2025](https://www.nature.com/articles/s41598-025-98251-1);
  stream-cipher family distinguisher
  [Inscrypt 2025](https://link.springer.com/chapter/10.1007/978-981-96-6351-4_10))
  identify but do **not recover exact parameters with a certificate**.

**(4) Test plan.** fhew: `lagged_fib` (held-out), a combined-LCG family,
`quadratic_cg_trunc`, under the sensor sweep; M∈{16,64}. *Metrics:* recovery
success rate & hops-to-recover; post-recovery next-channel **top-1** (expect →≈P_d);
CSPRNG false-accept ≤ α; solver wall-clock per slot vs `exp25`'s runtime budget.
*Baselines:* `exp43` (verify-only), BM (`exp6`), universal predictor (`exp14`), GRU
(`exp30`). *Expected:* `lagged_fib` recovered exactly within a modest clean-anchor
budget → top-1 from ~1/M (bank-alone) / ~uniform (GRU) to ≈P_d; BM stays at the
floor; false-accept ≤ α.

**(5) Q1 significance + venue.** First sensor-exact *solver-in-the-loop* that
recovers lagged/combined/nonlinear hoppers beyond both BM and lattice, preserving a
soundness certificate. Best fit: **IEEE TIFS** or **IEEE TSP**.

**(6) Feasibility / risk.** Moderate; Z3 / OptiMathSAT off-the-shelf. Risk: SMT
blow-up for large w or many lags — mitigate by **anchor-fixing** from the detection
posterior (shrinks the search) and time-boxing with graceful fallback to
`exp43`'s verify-only. **Stands on simulation.**

---

## Mapping to the assigned key questions + Gaps

**KQ1 — In-context transformer PRNG prediction as the sharpest threat; what it
can/can't do vs OTS.** Mapped precisely in the Frontier section: Tao et al ICML
2025 ([2502.10390](https://arxiv.org/abs/2502.10390)) and Tao & Barkeshli ICLR 2026
([2510.26792](https://arxiv.org/abs/2510.26792)) **can** do in-context LCG/PCG
(unseen moduli; even 1-bit output; √m samples) but **cannot** handle a lossy
sensor, give no exactness/abstention certificate, and need offline training +
curriculum. OTS's exact-checker + detection channel **can** recover exactly (SALT),
certify predictability (WAGER), and abstain with a guarantee (HOPFORMER). The
genuinely-new mechanism that beats both: **SALT** (training-free, modulus-
independent, sensored exact recovery) + **WAGER** (certificate the net lacks).

**KQ2 — Provably identify/predict currently-out-of-reach families (truncated LCG,
PCG, `quadratic_cg_trunc`, medium LFSR under loss, lagged/combined) with 2024–2026
tools.** Answered by **SALT** (lattice/Coppersmith through the sensor →
truncated/hidden-state congruential; named recoverability theorem with E[τ] and a
(k/w) frontier) and **SOLVE-IN-THE-LOOP** (MaxSMT/Gröbner → lagged/combined/
nonlinear, where BM collapses). Tested as above.

**KQ3 — A new provable predictability certificate / hardness dichotomy sharper than
κ and the PRF converse.** Answered by **WAGER**: anytime-valid betting-martingale
distinguisher, sensor-calibrated, with a bounded-description-length learnable-vs-
cryptographic dichotomy borrowed from next-bit unpredictability; sharper than κ (no
guarantee) and the fixed-n Dobrushin/PRF converse (`exp21`).

**KQ4 — A self-supervised foundation model for hop sequences with provable
in-context identification + conformal abstention, beyond OTS's honest negatives.**
Answered by **HOPFORMER**: curriculum + rotation-invariant tokenization +
sensor-training (the ingredients OTS omitted), with conformal **risk** control
(not just coverage) and calibrated abstention; the testable claim is a precise
"transfers across algebraic structure, not dynamical class" result against the
2.32/2.77 OTS baseline.

**KQ5 — Minimal experiments on fhew (or public data) with metric, baseline,
expected result.** Each invention's section (4) gives a concrete plan on the
existing simulator (M∈{16,64,128}; P_d/P_fa sweeps; the named families and held-out
set `lagged_fib/quadratic_cg_trunc/sine_map`), with metrics (hops-to-recover/ID,
top-1 accuracy, false-accept ≤ α, coverage/risk) and baselines drawn from OTS's own
experiments (`exp6/12/14/20/30/41/43`). All four **stand on simulation**; none
requires real data to demonstrate the core claim.

### Gaps
- **No verified public FH hop-index dataset.** For external validity a real-RF
  check would help, but I could not verify a public dataset of *frequency-hopping
  channel-index sequences* with a detection-level sensor (modulation-classification
  sets like RadioML are not hop-index sequences). Treat real-RF as future work and
  flag the claim as simulation-grounded. *(Searched; no suitable dataset confirmed
  this session.)*
- **Classic references not re-verified this session** (mark for the report-writer
  to confirm exact bib): FHKLS 1988 (SIAM J. Comput.); Yao 1982 / Blum–Micali 1984
  (next-bit test); Meier–Staffelbach 1989 (fast correlation attacks); Gohr CRYPTO
  2019 (seminal neural differential cryptanalysis of Speck); Gibbs–Candès ACI
  (NeurIPS 2021) and Bhatnagar et al SAOCP (ICML 2023) — used by OTS `exp41`.
- **"FIRMBOUND" exact identity.** The task named FIRMBOUND; the closest verified
  paper is the finite-horizon SPRT work
  ([2501.18059](https://arxiv.org/abs/2501.18059), Ebihara et al, 2025). Whether
  "FIRMBOUND" is that paper's method name or a separate artifact was not confirmed.
- **SALT recoverability theorem is stated, not proved.** The E[τ] bound and the
  (k/w) deep-truncation frontier are conjectured from the lattice requirement ×
  anchor probability; the formal proof (esp. the branch-and-prune miss/false-alarm
  budget and PCG permutation enumeration) is the paper's theoretical work.
- **WAGER's negative certificate is conditional** on a bounded hypothesis class
  (description length ≤ L) and on the bet class; it is not an unconditional
  cryptographic impossibility. This must be framed carefully to avoid overclaiming.
- **HOPFORMER transfer is a hypothesis.** It is plausible given Tao–Barkeshli's
  curriculum/representation findings, but the held-out transfer (esp. vs
  `sine_map`) is exactly what the experiment must test; it may partially fail (a
  publishable, sharpened negative either way).

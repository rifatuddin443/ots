# A6 — Referee-grade audit of Paper A's proofs (Prop. 10, Thms 11–13, Prop. 14)

**What was audited:** `docs/theory.md`, section "Self-blanking, observability and CaM". It
runs from "Setting" (line ~663) through Proposition 14 (line ~837), at commit `1c05216`,
with the main session's uncommitted `fhew/cam.py` additions in the working tree.
Implementation: `fhew/cam.py`, `fhew/conformal.py::ConformalChannelPredictor.calibrate_estimate`
(ACI on the CaM measurement; the brief said `online_conformal.py`, but the method lives in
`conformal.py`), `fhew/selfint.py`, `fhew/duel.py::_cam_step`. `fhew/converse.py` is not
used by these results. `python -m pytest tests/test_cam.py -q` gives 24 passed.

**Scope:** I did not audit Theorem 11(ii′), which the main session is adding. I edited no
code and did not touch `docs/theory.md`.

**Nature of this audit:** it is a self-review. I re-derived every step from the
definitions and stress-tested it numerically. It was not an independent second derivation.

**Scripts:** the check scripts and their recorded outputs are in
`reports/paperA/proof_checks/` (see its README).

## Summary of verdicts

| Result | Verdict | Most serious issue |
|---|---|---|
| Setting (sensor map) | correct | — (affinity verified, incl. `fa_rise`, gating) |
| Prop. 10 | **correct** | none; two wording nits |
| Thm 11 (i) | **correct with fix (wording)** | "α_t ≤ 0 ⇒ Z_t = [M]" holds only under binary blanking. The conclusion ê_t = 0 still holds in general. |
| Thm 11 (ii) | **correct with fix (minor)** | the weights need Σw_k ≤ 1. The "Hence … O(√(v̄ log(1/δ)/T))" rate needs a T-dependent λ-grid and a bounded range b_t. |
| Thm 11 as implemented | correct with caveat | slots that violate (A2) are silently skipped (`ok: False`). The guarantee then covers the identifiable sub-stream, not the full stream. |
| "Band narrows" remark | correct with fix (minor) | "v_t = Var(miss)" is the worst case only when P_d + P_fa < 1 |
| Thm 12 | **correct** (closed forms, attainment on hits, factor 2 are all verified for every parameter range tested) | "≈ 0.98" must name the operating point (P_d, P_fa) = (0.8, 0.02) and p = 0.9. At p = 0.5 the efficiency is 0.84. |
| Thm 13 Lemma | correct | — |
| Thm 13 theorem | **gap** | the proof breaks if \|S_t\| = 0 can happen. With empty sets allowed the theorem is **false** for ε̄ > 1/2. The ε̄ ≤ 1/2 hypothesis is then load-bearing but unproved. With \|S_t\| ≥ 1 the proof is correct, and ε̄ ≤ 1/2 and the monotonicity step are both unnecessary. |
| Thm 13 achievability | correct | 1.7617 at ε = 0.1, M = 32 (matches the text) |
| Prop. 14 (main claim) | **correct with fix** | "Theorem 11 then holds verbatim with u_t" is **wrong as written**. The range 1 − ℓ_t and the second-moment condition both fail for u_t. The repaired version is what the code already does. |
| Prop. 14 corner design | correct for binary blanking; **false beyond it** | under self-interference (Z = ∅), the corner design has β_t up to 0.23 > 0 |
| Prop. 14 "saturates at the whole band" | overstated | ACI shrinks A only until A(f(θ) − f⁻)/Δ⁻ < α |

I found no error that invalidates a headline claim. There are two statement-level errors
that must be fixed before submission: Thm 13 with empty sets, and Prop. 14's "verbatim".
The code is right in both cases.

---

## 0. Setting

**Claim card.** Slot t: the plan S_t and power x_t are committed, then the hop c_t is
chosen. Detections D_j are independent Bern(q_j) with q_j = d_j if j = c_t and f_j
otherwise. (d_j, f_j) is a known function of x_t. Δ_j = d_j − f_j and Z_t = {Δ_j = 0}. In
`SelfInterferenceModel`, f_j = P_fa + ρ_fa(1 − s_j) and d_j = f_j + (P_d − P_fa)s_j, with
s_j a function of the power only. Gated channels have d_j = f_j = 0.

**Checks.**
- *Affinity in (P_d, P_fa) at fixed power:* **passed.** s_j and the gating mask
  (`s < gate`, `gate_tx`) depend only on the power, so on each channel (d_j, f_j) is either
  affine in θ or constant (0, 0). The mixed second difference over the box is 0, and
  bilinear interpolation of the corners reproduces the interior to 3.3e-16, across 300
  random templates with ρ_fa ∈ [0, 0.3], gate ∈ {0, 0.2, 0.5}, gate_tx on or off, and
  ACR ∈ [0, 30] dB (`check_prop14.py` (a)). ρ_fa (`fa_rise`) is a fixed template
  constant and does not depend on P_fa, so affinity holds.
- *Caveat (code, not maths):* the constructor rejects corners with `fa_rise > 1 − p_fa` or
  `p_fa ≥ p_d`. A box must therefore satisfy P_fa⁺ < P_d⁻ and ρ_fa ≤ 1 − P_fa⁺.
- `recovery > 0` breaks (A1). The text says so.

## 1. Proposition 10 (observability) — **correct**

**Claim card.** φ : [M] → ℝ. (i) If φ is not constant on Z_t, then no estimator (a
function of slot t's detection vector, possibly randomised) satisfies E[φ̂ | c] = φ(c) for
all c. (ii) If φ ≡ κ on Z_t, then φ̂ = κ + Σ_{j∉Z}(φ(j) − κ)(D_j − f_j)/Δ_j is unbiased
for every c.

**Proof check.**
- (i): for c ∈ Z, q_c = d_c = f_c, so P_c is the same product law for every c ∈ Z. The
  step passes.
- (ii) uses only marginal means, E[D_j | c] = f_j + Δ_j 1[c = j]. It does not need
  independence across channels; independence is needed only for the variance formula. The
  step passes.
- The code's K when Z = ∅ (`unbiased_weights`): each Var(ê | c) is Σ_{j≠c} w_j² f_j(1−f_j) +
  w_c² d_c(1−d_c) with w_j = (φ_j − K)/Δ_j. That is a nonnegative combination of
  (φ_j − K)², so it is convex in K and monotone outside [min φ, max φ]. Their maximum is
  therefore convex, with its minimiser in the hull. Ternary search on the hull is valid.
  The step passes.

**Numerics** (`check_prop10.py`; exact enumeration of all 2⁶ patterns; 400 random sensors
covering binary, self-interference with ρ_fa, gating and gate_tx; 328 identifiable and 72
not):

| quantity | result |
|---|---|
| max \|E[ê\|c] − φ(c)\| | 7.5e-14 |
| max \|exact Var − `variance_by_hop`\| | 4.7e-10 |
| `lo`/`hi` vs the exact min/max over patterns | 1.1e-13 |
| best least-squares "unbiased" h, non-identifiable cases | residual ≥ 0.707 (none exists, as (i) says) |

**ê can be negative:** yes. At M = 16, |S| = 4, (0.8, 0.02), the all-silent hit slot gives
ê = −A f/Δ = −0.3077. This matters for Thm 11 only through ℓ_t (see §2).

**Nits.**
- (a) "from slot t's observation": (i) extends to estimators that also use past slots and
  independent randomisation, because under (A1) the slot-t law is the same for all
  c ∈ Z_t conditional on G_t. This is worth saying, since Theorem 11 allows an adaptive
  emitter.
- (b) "the code picks the one minimising max_c Var" is a minimax over *linear* unbiased
  estimators only. Say "linear".

## 2. Theorem 11 (CaM-ACI) — **correct with fixes**

**Claim card.**
- Hypotheses: (A1) given G_t = σ(both pasts, S_t, x_t, c_t), the D_j are independent with
  the believed marginals; (A2) Z_t ⊆ S_t; ê_max ≥ sup_t ê_t; the emitter is arbitrary and
  adaptive (it may even see S_t, x_t, since both are in G_t); ACI update
  α_{t+1} = min(α_t + γ(α − ê_t), 1), with S_t = [M] when α_t ≤ 0.
- (i) Deterministic average of ê.
- (ii) An anytime upper confidence sequence on (1/t)Σ e_s.

**Dependency graph.**
- (i) ← [clip direction] + [lower barrier on α_t] + telescoping.
- (ii) ← Prop. 10(ii) [E(X | G) = 0] + [variance bound is G-measurable] + [range bound is
  G-measurable] + Bennett's mgf lemma (external, standard) + mixture of supermartingales +
  Ville's inequality (external, standard).

**(i) — obligations.**

| step | status | note |
|---|---|---|
| clip direction | passed | min(·, 1) only lowers α_{t+1}, so α_{t+1} − α_t ≤ γ(α − ê_t). Summing gives Σ ê_t ≤ Tα + (α_1 − α_{T+1})/γ. Only a *lower* bound on α_{T+1} is needed, and the upper clip never hurts. |
| α_t ≤ 0 branch | passed, **wording fix** | The proof says "Z_t = [M] and ê_t = κ = 0". Z_t = [M] holds only under binary blanking with the whole band funded. The budget-limited `jam_set_from_conformal` may not fund every channel, and self-interference need not gate. The conclusion still holds in general: S_t = [M] gives φ ≡ 0, and `unbiased_weights` then returns K = 0, w = 0 (both branches), so ê_t = 0. In the robust version β_t = 0 too. **Repair:** "If α_t ≤ 0 then S_t = [M], so φ_t ≡ 0 and ê_t = 0 (K = 0, w = 0), and α_t rises by γα." |
| lower barrier | passed | If α_t > 0 then α_{t+1} ≥ min(−γ(ê_t − α), 1) ≥ −γ(ê_max − α)^+. If α_t ≤ 0 then α_{t+1} ≥ α_t. Induction needs α_1 ≥ −γ(ê_max − α)^+ (true, since α_1 = α > 0) and α ≥ 0. |
| negative ê_t | passed | Negative ê_t only raises α_t, and the clip at 1 handles that. The telescoping uses only ê_t ≤ ê_max. |
| ê_max finite | **caveat** | ê_max = K + Σ max(−w_j f_j, w_j(1 − f_j)) scales like 1/min_{j∉Z}\|Δ_j\|. `SEP_TOL = 1e-9` treats \|Δ\| ≤ 1e-9 as zero, but Δ = 1e-8 gives weights of 1e8. (i) is then true but vacuous. **Repair:** add the hypothesis min_{j∉Z_t}\|Δ_j\| ≥ Δ_min > 0, under which ê_max ≤ 1 + M/Δ_min. |

**(ii) — obligations.**

| step | status | note |
|---|---|---|
| G_t-predictability | passed | S_t is computed from the predictor's state (past detections only) and x_t from S_t and the budget; both come before slot-t noise. c_t ∈ G_t by definition, so e_t is G_t-measurable. v_t = max_c Var(ê \| c) and ℓ_t = min_x ê(x) are functions of (S_t, x_t) and the sensor map, so they are G_t-measurable. Adaptivity of the emitter is fully covered. It may even see S_t, which is stronger than the text's "past jam plans and denials". |
| E[X_t \| G_t] = 0 | passed | By Prop. 10(ii) at c = c_t (A1 gives the conditional marginals). |
| E[X_t² \| G_t] ≤ v_t | passed | Var(ê \| c_t) ≤ max_c. |
| **range for Bennett** | passed | Bennett needs an *upper* bound on X_t = e_t − ê_t, and e_t ≤ 1 with ê_t ≥ ℓ_t gives X_t ≤ 1 − ℓ_t. Because ℓ_t < 0 is possible, b_t = 1 − ℓ_t can exceed 1 (1.31 in the example above). That is allowed and is what the code uses: `b = mean_sup − lo`, with mean_sup = max φ = 1, or 0 when S = [M], in which case X ≡ 0. The sign is right: the CS bounds Σe from above, so it needs the mgf of e − ê, whose upper tail is controlled by the *lower* end of ê. |
| Bennett mgf lemma | passed | e^{λx} ≤ 1 + λx + x²ψ(λ, b) for x ≤ b, λ ≥ 0 (because (e^y − 1 − y)/y² is increasing), so E e^{λX} ≤ 1 + v ψ ≤ e^{vψ}. It needs b > 0; b = 0 is the continuous extension λ²/2. |
| mixture + Ville | passed, **fix** | Σ_k w_k M_t^{(k)} is a nonnegative supermartingale with initial value Σw_k. Ville gives P(∃t: mixture ≥ 1/δ) ≤ δ·Σw_k. **The statement must say w_k > 0 with Σ_k w_k ≤ 1.** The code uses uniform weights 1/K. On the complement, w_k M^{(k)}_t < 1/δ for each k, which rearranges to (ii) exactly as stated. |
| "(ii) is about Σ e_s / t directly" | passed | Yes. It bounds the realised count of true misses. |
| "Hence … ≤ α + O(1/T) + O(√(v̄ log(1/δ)/T))" | **fix** | For a *fixed* finite grid (the code uses λ ∈ [1e-3, 3], 40 points) and t → ∞, the best term is λ_min v̄/2 ≈ 5e-4 v̄, so the √ rate cannot hold for all t (by the LIL, no fixed finite mixture gives it). **Repair:** "for a fixed horizon T, with a grid containing λ* ≈ √(2 log(K/δ)/(T v̄)), and b_t ≤ b̄, the margin at t = T is √(2 v̄ log(K/δ)/T) + O(b̄ log(K/δ)/T)". A geometric grid over [1/√T, 1] costs only log K = O(log log T). Also define v̄ = (1/T)Σ v_t. |
| code `bennett_psi` at b ≤ 1e-12 | nit | It returns λ²/2, which is ≤ the true ψ(λ, b) for b ∈ (0, 1e-12]. The error is O(λ³ b) ≤ 1e-12, numerically irrelevant. Strictly, use ψ at max(b, 1e-12) computed stably. |

**Implementation caveat (moderate; wording).** In `duel.py::_cam_step`, when (A2) fails (for
example, leakage gates a channel outside S_t), `measure` returns `ok: False`. The slot then
enters neither ACI nor the CS. Whether a slot is identifiable is G_t-measurable, so
skipping it is a predictable selection and both (i) and (ii) remain valid *on the
sub-stream of identifiable slots*. The full-stream claim needs (A2) on every slot.
**Repair:** state "(A2) on every slot; otherwise the guarantees hold for the identifiable
slots, whose indicator is predictable", and report the number of skipped slots in
experiments.

**Numerics** (`check_thm11.py`; binary blanking, M = 8, (0.8, 0.02), α = 0.1, γ = 0.05,
δ = 0.1; 4000 runs × 1500 slots, with the anytime violation event ∃t ≤ 1500):

| emitter | CS anytime violation rate | max over runs of (1/T)Σê − bound(i) | mean realised miss | mean CS bound |
|---|---|---|---|---|
| always miss when possible | 0.0008 | −0.0076 | 0.0998 | 0.116 |
| miss iff last ê > α (reacts to public past) | 0.0000 | −0.0075 | 0.0967 | 0.145 |
| miss iff α_t > α (sees jammer state, hence S_t) | 0.0008 | −0.0076 | 0.0998 | 0.116 |
| fair coin | 0.0000 | −0.0075 | 0.0998 | 0.122 |
| hits first half, misses second half | 0.0000 | −0.0192 | 0.0613 | 0.106 |

- Every run satisfies (i), and every violation rate is ≤ δ; the CS is conservative, as
  Ville-based sequences are.
- Exact Bennett mgf check over A = 1..8, both classes and all 40 λ:
  max[log E e^{λX} − vψ(λ, b)] = −1.1e-11 ≤ 0.
- The vectorised CS matches `CaMConfidenceSequence` to 1e-12.
- Self-interference (ρ_fa = 0.1, ACR 10 dB) through `CaMCalibrator`, with an adaptive
  emitter: violation rate 0.000 over 300 runs × 400 slots, with 0 skipped slots.

**"The band narrows" remark.**
- Var(miss) − Var(hit) = (d − f)(1 − d − f)/Δ² is correct, so the variance decreases in p
  iff P_d + P_fa < 1 (for d > f).
- **Fix:** "the certificate uses v_t = Var(miss)" is true only when P_d + P_fa < 1. In
  general v_t = max(Var(hit), Var(miss)), which the code already computes.

## 3. Theorem 12 (observability floor) — **correct**

**Claim card.**
- For φ ∈ {0, 1} and any estimator h with E_a h = φ(a) for all a:
  Var_c(h) ≥ 1/min_{π ∈ Δ(opp(c))} χ²(Σπ_a P_a ‖ P_c).
- Under binary blanking with S fully funded and A = M − |S|:

| | HCR floor | CaM variance |
|---|---|---|
| hit slot | A f(1−f)/Δ² | equal to the floor |
| miss slot | d(1−d)/Δ² | d(1−d)/Δ² + (A − 1) f(1−f)/Δ² |

- max_c Var(CaM) ≤ 2 max_c floor.
- Fisher information of N; efficiency ≈ 0.98.

**Proof check.**
- HCR with mixtures: E_Q h − E_c h = ±1 and Cov_c(h, dQ/dP_c) = E_Q h − E_c h. Cauchy–Schwarz
  gives the bound, with χ² = π′Gπ − 1 and G_ab = E_c[L_a L_b]. Passed.
- Gram factorisation: L_a differs from 1 only on channels {a, c}, so L_a L_b is a product
  over {a, b, c}. Passed.
- Hit closed form: G_ab = 1 (a ≠ b), G_aa = 1 + Δ²/(f(1−f)), min π′Gπ = 1 + χ²_1/A at
  uniform π. Passed.
- Miss closed form: all a ∈ S have the same law, and χ²(Bern(f) ‖ Bern(d)) = Δ²/(d(1−d)).
  Passed.
- Factor 2: cam_miss ≤ floor_miss + floor_hit ≤ 2 max floor. This holds for **all**
  parameter ranges (Δ enters squared, so d < f is fine, and so is d + f > 1); it needs only
  d, f ∈ (0, 1) and A ≥ 1. Passed.
- Since floor ≤ true minimax, "within a factor 2 of the minimax unbiased variance" follows.
  Passed.

**Numerics** (`check_thm12.py`; M = 4, 5, 6, every |S| from 1 to M−1,
d ∈ {0.05, 0.3, 0.6, 0.9, 0.99} × f ∈ {0.01, 0.2, 0.5, 0.8, 0.95}, including d < f and
d + f > 1):

| check | result |
|---|---|
| `hcr_lower_bound` (Frank–Wolfe) vs brute-force HCR (full 2^M enumeration + SLSQP on the simplex) | rel. err 3.3e-14 |
| closed forms vs brute force | 2.4e-14 |
| CaM hit variance vs the **exact Barankin/LMVU** variance at hit c (min over *all* unbiased h) | rel. err 1.3e-13: exactly optimal on hits, confirmed |
| max CaM/floor ratio | 1.79 (at M = 6, \|S\| = 1, d = 0.6, f = 0.95) |
| max CaM/**exact minimax unbiased** variance (min_h max_c Var_c, computed exactly by minimax duality) | 1.44. The factor 2 holds with room; CaM is *not* exactly minimax. |

- HCR-over-mixtures on miss slots can be loose: LMVU/HCR reaches 17.5 at d = 0.99. So
  "floor_miss" is a valid but not tight floor. That does not affect any claim.
- **Fisher** (`fisher_coverage_rate`, M = 16, |S| = 4, (0.8, 0.02)): efficiency 0.843 at
  p = 0.5, 0.943 at p = 0.8, **0.977 at p = 0.9**, 0.992 at p = 0.95. "≈ 0.98" is right at
  the stated point. **Fix:** name (P_d, P_fa) = (0.8, 0.02) in the statement; "typical
  sensor" is undefined there. Also say that efficiency drops to 0.84 at p = 0.5.
- Sufficiency of N, checked by full-pattern Fisher information at M = 6, |S| = 2: equal to
  N's to 1e-6 precision at p = 0.5 and 0.9. Passed.
- Scope nit: the Fisher/LAM floor assumes an i.i.d. hop model, uniform within each class.
  It is a benchmark, not a guarantee against the adaptive emitters of Thm 11. Say so.
- **Look-through caveat** (M = 16, |S| = 4, no blanking, (0.8, 0.02); exact enumeration
  over 2^16 patterns):
  - linear minimax variance 0.1863 and HCR floor 0.0616. The text's "0.19 vs 0.062" is
    correct.
  - **New fact worth adding:** the exact minimax unbiased variance over *all* (non-linear)
    estimators is **0.130**. Non-linear estimators do help, by 30%, but the HCR floor is
    not attained there; the exact LMVU values are 0.0627 on hits and 0.0249 on misses.
    Replace "non-linear estimators could do better" with "the best unbiased estimator
    achieves 0.130".

## 4. Theorem 13 (minimax tone spend) — **gap** (empty sets); otherwise correct

**Claim card.**
- Hypotheses: F_t contains the jammer's randomisation, so S_t is F_t-measurable;
  H(c_{t+1} | F_t) ≥ h_t a.s.; ε̄ = (1/T)Σ P(c_{t+1} ∉ S_t) ≤ 1/2.
- Conclusion: (1/T)Σ E|S_t| ≥ exp(h̄ − h_b(ε̄) − ε̄ log M), in nats.

**Lemma.** Chain rule on 1[c ∈ S], plus uniform maximising each conditional entropy. It
needs M − k ≥ 1 whenever ε > 0. Passed; 20 000 random cases give max(H − bound) = 2.4e-15.

**Proof steps.**
1. Per realisation, (1 − ε_t) log|S_t| ≥ h_t − h_b(ε_t) − ε_t log(M − |S_t|) ≥ h_t −
   h_b(ε_t) − ε_t log M. Passed for |S_t| ≥ 1.
2. **log|S_t| ≥ (1 − ε_t) log|S_t|** needs log|S_t| ≥ 0, that is |S_t| ≥ 1. **Fails if
   |S_t| = 0:** then ε_t = 1, the left side is −∞, and the right side is h_t − log M ≤ 0.
   With P(S_t = ∅) > 0, E log|S_t| = −∞ and AM ≥ GM is vacuous.
3. Jensen: g(ε) = h_b(ε) is concave, so (1/T)Σ E h_b(ε_t) ≤ h_b(ε̄). The direction is
   right. Passed.
4. "h_b(x) + x log M is increasing on [0, 1/2]" is **true but unused**: ε̄ is *defined* as
   the exact average, so step 3 already finishes. The function is in fact increasing on
   [0, M/(M+1)] (derivative log((1−x)/x) + log M; numerically the argmax is exactly
   M/(M+1) for M = 2, 16, 32). It would be needed only in an "ε̄ ≤ ε" version.
5. AM ≥ GM (Jensen on exp). Passed for |S_t| ≥ 1.
6. If h_t is random (F_t-measurable), h̄ must be (1/T)Σ E h_t. Nit.

**Is the theorem true when S_t can be empty?** Tested against the exact optimum, an LP over
randomised prefix sets, at T = 1, where the multi-slot case reduces to this by convexity of
the LP value in ε (`check_thm13.py`, `probe_thm13_*.py`):

| setting | min over random hop laws of OPT/floor |
|---|---|
| ε ≤ 1/2, empty sets allowed | 1.0054 (holds numerically) |
| ε ≤ 1/2, \|S\| ≥ 1 | 1.0096 |
| \|S\| ≥ 1, exact-average form, **any** ε ∈ [0, 1) | 1.0106 (holds, matching the proof) |
| \|S\| ≥ 1, "P(miss) ≤ ε" form, ε ≤ M/(M+1) | 1.0010 (holds, matching monotonicity) |
| **1/2 < ε ≤ M/(M+1), empty allowed** | **0.484, FAILS** |
| ε > M/(M+1), empty allowed | → 0, FAILS |

With empty sets allowed, the first ε at which the floor fails is 0.56 (M = 2), 0.58 (3),
0.62 (4), 0.74 (8), 0.78 (16) and 0.86 (32). So with empty sets the ε̄ ≤ 1/2 hypothesis is
load-bearing, and the written proof does not use it.

**Repairs (choose one):**
- **(R1, recommended, one line)** Add "|S_t| ≥ 1 a.s." The conformal set has
  `min_size = 1`. The proof is then correct as written and the hypothesis ε̄ ≤ 1/2 can be
  **dropped**; delete the monotonicity sentence. For the *denied-set* application, where
  the denied set can be empty, apply the theorem to max(|D_t|, 1) ≤ max(#tones, 1). The
  conclusion is then about E max(#tones_t, 1), which differs from E #tones by at most
  P(no tone).
- **(R2) Keep empty sets, M ≥ 8, constant h_t ≡ h.**
  - Let q be the pooled P(S_t = ∅) and ε′ = (ε̄ − q)/(1 − q) the pooled average miss on
    non-empty slots (ε′ ≤ ε̄).
  - The non-empty argument gives E|S| ≥ (1 − q) exp(h − h_b(ε′) − ε′ log M).
  - 1 − q = (1 − ε̄)/(1 − ε′), so the claim reduces to G(ε′) ≤ G(ε̄) for
    G(y) = h_b(y) + y log M + log(1 − y).
  - G′ is decreasing with G′(1/2) = log M − 2, so G is nondecreasing on [0, 1/2] iff
    M ≥ e² (M ≥ 8).
  - This proves the stated theorem for M ≥ 8. For M < 8 it is only numerically supported
    (T = 1).

**Achievability.** Uniform on L known support: OPT = (1 − ε)L, and
OPT/floor = (1 − ε)e^{h_b(ε)}M^ε = **1.7617** at ε = 0.1, M = 32, independent of L
(checked at L = 8 and L = 32 by LP). At ε = 0.3 the ratio is 3.647. Passed.

## 5. Proposition 14 (robust risk control) — **correct with fix**

**Claim card.**
- θ ∈ Θ (box). w and the centring f̃ are fixed given (S_t, x_t, Θ).
- μ_c(θ) = κ + Σ w_j(f_j(θ) − f̃_j) + w_c Δ_c(θ) is affine in θ.
- β_t = max over corners and c of (φ(c) − μ_c)^+, and then E_θ[u_t | c] ≥ φ(c) for all
  θ ∈ Θ.
- Variance bound Σ_j w_j² max_{I_j} q(1 − q).
- "Theorem 11 holds verbatim with u_t".
- The corner design gives β_t = 0.

**Checks.**
- Affinity: passed (§0). The minimum of an affine function over a box sits at a corner,
  and a max over c of mins over θ is the max over corners of per-corner values. Passed.
  Numerically, corner β equals β from a 21 × 21 grid to 2.2e-16.
- Conservativeness: min over θ and c of E_θ[u | c] − φ(c) is +7.0e-5 ≥ 0 (240 random slot
  designs × 10 random θ; exact enumeration).
- Variance: the code's per-hop bound
  max_c [Σ_{j≠c} w_j² max_{I^f_j} q(1−q) + w_c² max_{I^d_c} q(1−q)] is valid, with max
  violation −6.7e-5 ≤ 0. **Fix (wording):** the doc's single "I_j, the corner interval of
  channel j's Bernoulli parameter" is ambiguous because the parameter is d_j or f_j
  depending on c. Either take I_j = hull(I^d_j ∪ I^f_j) or state the per-hop form the
  code uses.
- **"Theorem 11 then holds verbatim with u_t": fails as written.** Two conditions of the
  Bennett step fail for X_t = e_t − u_t:
  - E[X_t² | G_t] = Var(u_t) + (μ_t − e_t)², which exceeds v_t whenever the measurement is
    biased upward.
  - X_t ≤ 1 − ℓ_t − β_t holds, but after the repair below the relevant range is
    sup_{θ,c} μ_c − ℓ_t, and that exceeds 1 − ℓ_t because the corner design over-counts.
    Numerically sup μ reaches **2.90**, and b_t − (1 − ℓ_t) reaches 1.90.
  - **Repair:** run Bennett on Y_t = μ_t(θ) − u_t, where μ_t(θ) = E_θ[u_t | G_t] ≥ e_t.
    Then E[Y | G] = 0, E[Y² | G] ≤ v_t (robust bound), and
    Y_t ≤ b_t := max_{corners, c} μ_c − ℓ_t, which is G_t-measurable. Since Σ e_s ≤ Σ μ_s
    = Σ u_s + Σ Y_s, (ii) holds with 1 − ℓ_t replaced by b_t. This is exactly what
    `CaMCalibrator.measure` does (`b = mean_sup − lo`), and the range check gives max
    violation −3.3e-3 ≤ 0.
  - (i) holds with u_max in place of ê_max.
  - The result in fact holds uniformly even for a **time-varying, adversarially chosen
    θ_t ∈ Θ** (G_t-measurable), because every bound holds pointwise in θ. That is a free
    strengthening worth stating.
- **Corner design β_t = 0:**
  - Binary blanking: **true.** The derivation holds (w_j = 1/Δ⁻_j ≥ 0, centring f⁻,
    f(θ) ≥ f⁻, Δ(θ) ≥ Δ⁻), and numerically max β = 0. Note that Δ⁻ = P_d⁻ − P_fa⁺ and f⁻
    = P_fa⁻ come from *different* corners: the design sensor is fictitious, which is fine
    because only Δ enters w.
  - **False beyond binary:** with self-interference (Z_t = ∅, so K ∈ (0, 1) and
    w_j = −K/Δ⁻_j < 0 on S), a hit slot has μ_c ≥ K(1 − Δ_c(θ)/Δ⁻_c) < 0 = φ(c) whenever
    Δ_c(θ) > Δ⁻_c. Numerically β reaches **0.226**.
  - The doc restricts the claim to "the binary-blanking estimator", so the doc is correct.
    The docstring of `CaMCalibrator._design` ("so its mean errs upward") is not. The code
    still computes β, so it is safe.
- "Over-counts by at most Δ⁺/Δ⁻ on miss slots and A(f(θ) − f⁻)/Δ⁻ on every slot": passed
  (algebra, binary).
- "**Once A(P_fa⁺ − P_fa⁻)/Δ⁻ ≥ α the target is infeasible and the controller saturates at
  the whole band**": overstated.
  - The bias is A(f(θ) − f⁻)/Δ⁻ at the true θ, not at P_fa⁺. ACI then enlarges S, which
    shrinks A, only until A(f(θ) − f⁻)/Δ⁻ plus the miss contribution is at most α.
  - **Repair:** "the target is infeasible for every set leaving A ≥ αΔ⁻/(f(θ) − f⁻)
    channels observable. In the worst case over Θ (f(θ) = P_fa⁺) ACI must fund at least
    M − ⌊αΔ⁻/(P_fa⁺ − P_fa⁻)⌋ channels, the whole band when that is M."

---

## Supervisor checklist (verify in this order)

1. **Sensor map is affine in (P_d, P_fa)** (`selfint.py::channel_state`). s_j and the gate
   mask depend only on power, and f = P_fa + ρ(1 − s), d = f + (P_d − P_fa)s. Check that
   ρ = `fa_rise` is a constant. *(2 min)*
2. **Prop. 10(ii)** in one line: E[D_j | c] = f_j + Δ_j 1[c = j] ⇒ E φ̂ = κ + (φ(c) − κ)1[c ∉ Z]. (i) holds
   because the laws coincide on Z. *(2 min)*
3. **Thm 11(i) telescoping:** the upper clip only lowers α; the barrier is
   α_t ≥ −γ(ê_max − α)^+. In the α_t ≤ 0 branch, justify ê_t = 0 through φ ≡ 0, not
   Z = [M]. Confirm ê can be negative, which is harmless. *(5 min)*
4. **Thm 11(ii) measurability:** c_t, S_t, x_t ∈ G_t, so e_t, v_t and ℓ_t are predictable.
   The emitter may even see S_t. *(3 min)*
5. **Bennett sign:** the CS bounds Σe from above and needs X = e − ê ≤ 1 − ℓ_t, where ℓ_t
   is the *minimum* of ê and may be negative. Check that ψ is increasing in b and that
   Σ_k w_k ≤ 1 is stated. *(5 min)*
6. **The "Hence" rate:** needs a T-dependent λ-grid (or a fixed horizon) and bounded b_t.
   Rewrite as in §2. *(3 min)*
7. **Thm 12 hit closed form:** G = 1 + χ²_1 I, min over the simplex is 1 + χ²_1/A. Miss:
   all in-set alternatives have the same law. Factor 2: cam_miss ≤ floor_miss + floor_hit.
   *(5 min)*
8. **Thm 12 "≈ 0.98":** run `fisher_coverage_rate(16, 4, 0.8, 0.02, 0.9)` → 0.977. Add
   the operating point to the text. *(1 min)*
9. **Thm 13, |S_t| = 0:** decide between R1 (assume |S_t| ≥ 1; drop ε̄ ≤ 1/2 and the
   monotonicity sentence) and R2 (M ≥ 8, constant h). Check the counterexample in
   `probe_thm13_empty.out` (M = 2, ε = 0.56 fails once empty sets are allowed). *(10 min)*
10. **Thm 13 achievability number:** 0.9 · e^{h_b(0.1)} · 32^{0.1} = 1.7617. *(1 min)*
11. **Prop. 14 "verbatim":** replace it with the Y_t = μ_t − u_t argument and range
    b_t = max_{corners,c} μ_c − ℓ_t (as in the code), and state the variance bound per
    hop. *(5 min)*
12. **Prop. 14 corner design:** confirm that β = 0 is claimed only for binary blanking, fix
    the `_design` docstring, and soften "saturates at the whole band". *(3 min)*

Optional: add to the Thm 12 caveat that the exact minimax unbiased variance at
look-through is 0.130, between the linear 0.186 and the HCR floor 0.062.

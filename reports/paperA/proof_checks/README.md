# Proof checks for Paper A (Propositions 10, 14; Theorems 11-13)

Reproducible numerical checks behind `reports/paperA/A6_proof_audit.md`. Run each from
this directory (they add `/home/user/ots` to `sys.path` via `common.py`); `*.out` holds
the output recorded for the audit.

| script | checks | runtime |
|---|---|---|
| `check_prop10.py` | exact enumeration (M=6) of `E[ê|c]`, `Var(ê|c)`, `[lo,hi]`; non-identifiability; `ê < 0` | ~1 s |
| `check_thm11.py` | (i) deterministic bound and (ii) anytime CS violation rate under 5 adaptive emitters (binary, vectorised, 4000 runs × 1500 slots); exact Bennett mgf check; CS cross-check against `CaMConfidenceSequence`; self-interference run through `CaMCalibrator` | ~70 s |
| `check_thm12.py` | brute-force HCR vs `hcr_lower_bound` vs closed forms (M=4..6, d<f and d+f>1 included); exact Barankin (LMVU) and exact minimax unbiased variance; factor-2 claim; Fisher efficiency and sufficiency of N; look-through caveat (M=16, 2^16 patterns) | ~6 s |
| `check_thm13.py` | Lemma; theorem vs exact LP optimum (randomised prefix sets), with and without empty sets, eps ≤ 1/2 and beyond; monotone range of h_b(x)+x log M; achievability factor | ~30 s |
| `probe_thm13_empty.py` | first eps at which the floor fails when empty sets are allowed (M=2..32) | ~25 s |
| `probe_thm13_nonempty.py` | with |S|≥1: exact-average form for all eps; upper-bound form up to M/(M+1); M ≥ 8 condition of the repaired proof | ~10 s |
| `check_prop14.py` | affinity of `SelfInterferenceModel` in (P_d,P_fa) (fa_rise, gating, gate_tx); corner β vs 21×21 grid; conservativeness / variance / range under random θ in the box (exact enumeration); corner-design β = 0 (binary vs self-interference); whether `1 − ℓ_t` is a valid Bennett range for `u_t` | ~2 s |

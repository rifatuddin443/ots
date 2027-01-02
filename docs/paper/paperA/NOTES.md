# Paper A — notes and unresolved items

Build: `latexmk -pdf paperA.tex` in this directory. Current build: 13 pages, no
LaTeX errors, no overfull boxes. The only undefined citation is the placeholder
`TODO-paperB`.

## Build environment

- `IEEEtran.bst` is not part of the installed TeX Live. It was copied into this
  directory from the Debian package `texlive-publishers` (2023.20240207-1), extracted
  with `dpkg -x` (nothing was installed system-wide).
- `IEEEtran.cls` is a copy of `docs/paper/ieee/IEEEtran.cls`.

## Placeholders to fill

1. `\cite{TODO-paperB}` (sec_intro.tex, last paragraph before "Organisation"):
   the reference for the training-free next-hop predictor (Paper B preprint or the
   thesis). Not in either verified bib file.
2. `sec_sim.tex`: one-paragraph placeholder ("TO BE FILLED FROM exp68-70").
3. `sec_real.tex`: one-paragraph placeholder (real hop sequences and detectors,
   emulated self-blanking; work in progress elsewhere).
4. Figures. Present in `figures/` (made by another agent while this draft was being
   written): `fig1_arms.pdf`, `fig2_floor.pdf`, `fig3_variance.pdf`. The paper
   references these names. Missing, shown as boxed placeholders:
   `fig4_tones.pdf`, `fig5_robust.pdf`, `fig6_real.pdf`.
   - Fig. 1 and Fig. 6 floats sit in `sec_intro.tex` and `paperA.tex` respectively
     (so Fig. 1 is numbered first and the placeholder files stay one paragraph).
     Move Fig. 6 into `sec_real.tex` when that section is written.
   - `fig3_variance.pdf` legend says "Thm 11 ii" / "Thm 11 ii'" (theory.md
     numbering). In the paper this is Theorem 1 (ii) / (ii'). Regenerate the figure
     with the paper's numbering.
   - Captions for Figs. 4–6 describe the planned content; check them against the
     final plots.
5. "Use of AI tools" acknowledgement: commented placeholder at the end of
   `paperA.tex`; fill according to the IEEE policy.
6. Author block: "Author names withheld for review".

## Numbers that must be refreshed from the 30-seed reruns (task A3)

Marked `% NUMBERS` in the source.
- Introduction: naive arm 15.6–16 tones in 11 of 12 sensor–hopper cells, CaM 2–5
  tones on the LFSR hopper, look-through denial 0.70–0.80 (exp68 panel A, 3 seeds,
  `reports/paperA/stats_exp68.md`).
- Limitations: receiver-memory stress test, CSPRNG coverage 0.89 / 0.84 / 0.74 / 0.42
  at rho = 0 / 0.3 / 0.6 / 0.9 (exp68 panel C, 3 seeds, `results/exp68_cam.json`).
- Theory-side numbers (0.977 and 0.84 Fisher efficiency; 1.79 and 1.44 brute-force
  ratios; 0.19 / 0.130 / 0.062 look-through; 0.151 -> 0.129 CS margin; 1.76
  achievability; 0.56 empty-set counterexample; 0.23 self-interference beta; 2.9
  corner mean) come from docs/theory.md and reports/paperA/A6_proof_audit.md.

## Numbering map (docs/theory.md -> paper)

| theory.md | paper |
| --- | --- |
| Proposition 10 | Proposition 1 (Identification) |
| Theorem 11 (i), (ii), (ii') and the "Hence" rate | Theorem 1 (i), (ii), (ii'); Corollary 1 (rate) |
| Theorem 12 | Theorem 2 |
| Theorem 13 lemma / theorem | Lemma 1 / Theorem 3; Corollary 2 (tones) |
| Proposition 14 | Proposition 2 |
| Bennett mgf step | Lemma 2 (appendix) |

## Mathematical items a reviewer (or supervisor, task A6) should check

- **Theorem 1 (ii')** was outside the scope of the A6 audit. The full proof is in
  Appendix B; it follows theory.md. It needs an independent check.
- **Corollary 1 (rate)**: the explicit constants
  `sqrt(2 v̄ L / T) + 2 b̄ L / T` (with `L = log(K/δ)`, uniform weights, `λ*` in the
  grid, `λ* b̄ <= 1`, and deterministic bounds `v_t <= v̄`, `b_t <= b̄`) were derived
  for this draft from `ψ(λ,b) <= (λ²/2) e^{λb}` and `e^x - 1 <= 2x` on [0,1]. The
  audit only asked for a T-dependent grid and bounded b_t. Check the algebra.
- **Theorem 3** is stated for any σ-field F_t that makes S_t measurable (theory.md
  names "everything before the hop, incl. the jammer's randomisation"). The proof is
  unchanged. Hypothesis |S_t| >= 1 is kept (audit repair R1); the ε̄ <= 1/2 condition
  and the monotonicity step are dropped from the theorem and used only in
  Corollary 2 (the "denial rate >= 1 - ε" form, ε <= M/(M+1)).
- **Proposition 2** uses the per-hop variance bound and the corrected Bennett range
  `b_t = max_{corners,c} μ_c − ℓ_t`, applies Bennett to `Y_t = μ_t − u_t`, and states
  the time-varying adversarial θ_t ∈ Θ strengthening (all from the A6 audit). The
  "price of false-alarm uncertainty" paragraph (Section VII-B) is an
  expectation-level argument, not a theorem; the "saturates at the whole band"
  wording was softened as the audit asked.
- **Theorem 2 (iii)**: the sufficiency of N is proved in Appendix C by writing the
  miss-class pattern law as a function of N. The Fisher/LAM floor is stated as a
  benchmark under an i.i.d. class model, not a guarantee against adaptive emitters.
- Proposition 1 (i) is stated for estimators that also use the past and independent
  randomisation (audit nit a); the minimax choice of κ is called "linear" (nit b).
- The α_t <= 0 branch of Theorem 1 (i) is justified through φ ≡ 0, not Z_t = [M]
  (audit fix).

## References

- `refs.bib` = `reports/paperA/paperA_refs.bib` (all 40 entries) + the 21 A4 entries
  whose works were not already present. Where both files held the same work under
  different keys, the A5 key was kept (`xi2025nrocp`, `qiao2026counterfactualocp`,
  `skalse2026ocpq`, `yang2026advsemibandit`, `howard2021timeuniform`, `chapman1951`,
  `hammersley1950`). For A4 entries the arXiv ID was copied from `eprint` into
  `howpublished`/`note` so that IEEEtran.bst prints it; no other field was changed.
- **Venue conflict, Qiao et al. (PW/DR-OCP)**: A4 says NeurIPS 2026 (arXiv v2 title
  page); A5 found no venue and lists it as a preprint. The paper cites the A5
  preprint entry. Recheck before submission.
- Preprints without a confirmed venue (recheck before submission): Wang–Zecchin–
  Simeone 2026, Skalse et al. 2026, Zhao et al. 2025, Paul et al. 2025, Sesia–Svetnik
  2026 (clipped), Feldman–Bates–Romano 2025, Wang–Qiao 2024, Hultberg et al. 2026
  (not cited), Gauthier et al. 2025 (not cited).
- Not cited because no verified BibTeX exists: Pirayesh–Zeng survey (DOI not
  checked), prediction-powered inference (Angelopoulos et al. 2023), Freedman 1975,
  Ramalingam et al. 2025, gradient equilibrium (Angelopoulos et al. 2025), Liu–de
  Paula–Tamer 2025, Lee et al. 2025, Tang et al., Zaffran et al. 2023 (missing
  values), Fan et al. 2025, Lakkaraju et al. 2017. Add them only after verification.
- The look-through pinpoint is Adamy, EW 101, Sec. 9.4.3 (verified in A5). The
  specific look-through section in Poisel was not checked; Poisel is cited only for
  jamming background.
- A5 note 10: the content claims about other papers (e.g. what PW/DR-OCP assume)
  come from A4, which read those papers in full text; A5 checked metadata only.

## Other open items

- A4 recommends two more baselines for the simulation section: Wang et al.'s AC-ROCP
  with a flip rate matched to (P_d, P_fa), and an OCPQ-style query-only calibration
  with an O(T^{-1/3}) look-through schedule. The related-work text promises the
  differentiation; the numbers should show it.
- The robust box from a confidence interval holds only with that interval's
  confidence; the real-data section should add that probability to δ (stated in
  Limitations).
- Experiments should report the number of slots skipped because (A2) failed.
- Page budget: 13 pages with two placeholder sections. Check the current TSP page
  limit and overlength charges; the appendix proofs could move to supplementary
  material if needed.
- Abstract: about 195 words of prose (202 tokens by `pdftotext | wc -w`, which counts
  the "Abstract" label and math fragments).

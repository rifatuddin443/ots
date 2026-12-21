# Literature Survey: Novelty audit of everything implemented in OTS/fhew (exp1–exp41, Theorems/Propositions 1–7), all-time literature, and whether the model can be framed as ML/DL/RL

**Date:** 2026-12-07 | **Papers Found:** ≈333 screened (190 unique arXiv hits, 143 Consensus results, 4 verified by web), 96 retained in the table | **Date Range:** all time (Wald 1945 to December 2026), per your follow-up request; 2025–26 checked separately for recent pre-emption | **Search Queries:** 39 (24 field-filtered arXiv, 13 Consensus with 2 rate-limited, 1 skill-script test, 4 web verifications; see `search_log.json`)

> **Scope.** This survey covers the code as it stands on `claude/novel-rl-psro` at commit `077d3e7` (363 tests, exp1–exp41, seven theoretical results in `docs/theory.md`). It differs from the two earlier passes in three ways.
> 1. **The audit is out of date.** `reports/OTS novelty claims audit.md` (2026-11-04 snapshot) lists PSRO, the conformal sets, probing and the sorter as "not implemented". All of them now exist.
> 2. **It covers components no earlier pass checked:** learning-rule identification (exp39), the inverse game (exp40), online calibrators and look-through (exp41), sensor-aware label-noise debiasing (exp38 D), and Theorems/Propositions 2–7.
> 3. **It adds the pre-2015 ancestors** that both earlier passes skipped: multiple-model tracking, PRI-modulation recognition, the econometrics of learning in games, structural QRE estimation, apple tasting and partial monitoring, noisy-label estimators, FH-sequence cryptanalysis, and the spread-spectrum classics.
>
> Verdict scale, the same as the earlier reports:
> - **NOVEL:** no close precedent found.
> - **NOVEL-IN-APPLICATION / -COMBINATION:** every piece is published, but this use or assembly was not found.
> - **CONCEPT PRE-EMPTED:** the idea exists in an adjacent setting, so the claim must be cited and narrowed.
> - **NOT NOVEL:** a direct precedent exists.
> - **NOT A NOVELTY CLAIM:** a baseline, validation or artefact.

---

## Bottom line

1. **No component is new as an algorithm.** Every method has an ancestor, and several are much older than the drafts acknowledge. The bank-of-models-with-switching architecture is multiple-model estimation (Magill 1965; IMM, Blom & Bar-Shalom 1988). Identifying a pattern class under missing and spurious pulses is PRI-modulation recognition in radar ESM (Mahdavi et al. 2010 onward). Estimating an agent's learning rule from its play is behavioural game theory (Camerer & Ho 1999; Salmon 2001). The inverse-game recipe in exp40 (convex QRE/VI estimation, monotonicity, Rademacher bound, receding horizon) appears almost in full in Mallick et al. (2026). The sensor-aware debiasing in Remark 1 is NR-OCP (Xi et al., NeurIPS 2025).
2. **What survives is the assembly and the FH setting**, and that is a publishable position. One detection-level likelihood scores oblivious generators, cryptanalytic recovery experts, *and adaptive learners*, with a generative `H_0`. It drives identification, prediction, switch tracking and a calibrated response, and its guarantees are restated for erasure feedback. No paper found, in any year, does this for FH emitters.
3. **The strongest new claim since the 2026-11-21 survey is learning-rule identification (exp39).** It is new for EW, and it answers an old econometric failure: Salmon (2001) found learning rules unidentifiable from passive play, and Proposition 5 explains that as a lack of persistent excitation that a jammer, unlike an econometrician, can supply.
4. **Two smaller items are genuinely uncovered in the ML literature.** First, the corrected Fixed-Share bound on the detection-channel erasure stream (Theorem 2; the textbook bound fails on up to 47 % of episodes). Second, the look-through calibration bias: labels are censored exactly when the jam was on target, the opposite of the semi-bandit feedback studied in online CP.
5. **On ML/DL/RL:** the system already *is* a machine-learning system, a model-based online learner (prediction with expert advice, Bayesian model selection, conformal calibration) with deep-learning and RL components. Do not rebrand the core as a deep network. Your own exp23, exp29 and exp30 show end-to-end DL and RL losing on held-out generators and LFSRs. Frame it as model-based ML. The defensible DL/RL extensions are an amortized neural bank and a belief-state RL controller (Section "Can the proposed model be an ML/DL/RL model?").

---

## Verdict at a glance (every implemented contribution)

Status/evidence numbers are quoted from `README.md`, `docs/theory.md` and `docs/methodology_and_results.md` as recorded at `077d3e7`; they were not re-run for this survey.

| # | Component (code / experiment) | Verdict | Closest prior work (all-time → recent) | Evidence in repo |
|---|---|---|---|---|
| C1 | One `(P_d, P_fa)` detection-level likelihood scoring a heterogeneous generator bank + generative `H_0`, MSPRT / e-process stopping (`likelihood.py`, `experts.py`, `stopping.py`; exp1–13, exp22) | **NOVEL-IN-COMBINATION/APPLICATION** (unchanged), but the conceptual ancestors must now be cited | Wald 1945; Magill 1965 (MMAE); Bar-Shalom & Tse 1975 (PDAF); Blom & Bar-Shalom 1988 (IMM); Gutman 1989; Baum & Veeravalli 1994; Dragalin et al. 1999; Ramdas et al. 2023. **ESM analogue:** PRI-modulation recognition under missing/spurious pulses (Mahdavi 2010; Li 2020; Dadgarnia 2021; Tang 2025 TAES), but those classify the pattern *type* with trained models and never recover the generator or predict the next pulse | exp7 sensor-aware 0.978 vs naive 0.600 at `P_d`=0.5; exp37 out-of-bank hard false-ID 0.000 vs 0.225 (CSPRNG 0.000 vs 0.800) |
| C2 | Training-free online next-channel predictor: Fixed-Share over bank + context mixing + rule search (`predict.py`, exp14/19/23) | **NOVEL-IN-APPLICATION**; the claim must say "new rules *inside a searched family*" | Cleary & Witten 1984 (PPM); Feder, Merhav & Gutman 1992; Willems et al. 1995 (CTW); Herbster & Warmuth 1998; Weissman & Merhav 2001; FH DL predictors 2020–26 (Li 2020/2021; Zhu 2023; Thiele 2023; Zhong 2024; Cao 2025; Li 2026 ×2); Tao et al. 2025/2026; ML PRNG prediction (Amigo 2021; Crespo 2024; Avtonoshkin 2025); number-series induction (Ragni & Klein 2011) | exp37: held-out top-1 +0.22 over the identification-only bank (significant); **vs PPM-C only +0.015, not significant after Holm**; exp23 LSTM 0.09 on held-out |
| C3 | Switch tracker: BOCPD with switch-anchored segment banks (`tracker.py`, exp18) | **NOVEL-IN-APPLICATION**; add the ESM precedent | Page 1954; Shiryaev 1963; Blom & Bar-Shalom 1988; Adams & MacKay 2007; Fearnhead & Liu 2007; Knoblauch & Damoulas 2018; **Bao et al. 2023 (TSP): online change detection of multifunction-radar work modes with a BNP-HMM + weighted SPRT**; Zhu et al. 2026 (TAES) | exp18: 97–100 % switches detected, 0–3 % dangerous locks; **no external baseline** |
| C4 | Conformal set funded as the jam plan, Proposition 1 coverage→denial on the clean sub-stream, Corollary 1 erasure caveat (`conformal.py`, exp20/24/35 A) | **NOVEL-IN-APPLICATION**; the coupling itself is close to the conformal decision literature | Vovk, Gammerman & Shafer 2005; Gibbs & Candès 2021; Lekeufack et al. 2024 (CDT); **Kiyani et al. 2025 (ICML): prediction sets are optimal for risk-averse decision makers**; Zhu & Kiyani 2026; Farzaneh & Simeone 2026; Wang & Dobriban 2026 | Bound holds on 100 % of exp35 episodes; ACI coverage +0.23 over fixed top-3 (exp37) |
| C5 | Sensor-aware label-noise debiasing of ACI (Remark 1, exp38 D) | **NOT NOVEL as method** (pre-empted); the sensor-derived ε is the application detail | Angluin & Laird 1988; Natarajan et al. 2013 (unbiased losses under known noise); Einbinder et al. 2024; Sesia et al. 2024; Bortolotti et al. 2025; **Xi et al. 2025 (NeurIPS), NR-OCP: online CP under uniform label noise with a known rate, debiased update, coverage gap removed at O(T^-1/2)** | Contested-sensor LFSR set 9.7 → 3.2 tones at the same true coverage |
| C6 | DtACI / SAOCP / split CP comparisons under a hard switch (exp41 A) | **NOT A NOVELTY CLAIM** (Bhatnagar et al. 2023 already show the post-shift gain) | Gibbs & Candès 2022/24; Bhatnagar et al. 2023 | Worst-window coverage: split CP 0.04, ACI 0.66, DtACI 0.80, SAOCP 0.83 |
| C7 | **Look-through calibration bias:** the jammer cannot hear jammed channels, so clean labels are censored exactly when the jam hit (exp41 C) | **NOVEL-IN-APPLICATION, possibly a small genuine ML observation** (outcome-correlated censoring in the opposite direction to semi-bandit CP) | Helmbold, Littlestone & Long 2000 (apple tasting); Piccolboni & Schindelhauer 2001, Cesa-Bianchi et al. 2006 (partial monitoring); Ge, Bastani & Bastani 2024 and Yang et al. 2026 (online CP with semi-bandit feedback, where you see the label only if it is *in* the set); classic EW look-through practice | Naive CDT believes loss 0.42 where true is 0.08 and spends 2.1 tones; look-through-only calibration believes 0.10, spends 1.2 |
| C8 | CDT on the knapsack knob λ with an explicit saturation term and the monotone-knob lemma (Proposition 7; exp16 C, exp35 D, exp41 B) | **NOVEL-IN-APPLICATION**; the saturation accounting is a minor technical addition | Robbins & Monro 1951; Zinkevich 2003; Lekeufack et al. 2024; Angelopoulos et al. 2024 (CRC) | Holds on every duel; CSPRNG/evader correctly flagged infeasible; online CDT re-targets after a switch where frozen CRC misses (0.74) |
| C9 | **Theorem 2: Fixed-Share tracking bound on the detection-channel erasure stream** (δ-smoothed clean-slot loss + multi-detection penalty) | **NEW TECHNICAL RESULT (modest)**; the proof technique is standard, but the stated bound under a `P_d/P_fa` channel was not found | Vovk 1990/1998; Herbster & Warmuth 1998; Weissman & Merhav 2001 (prediction from noisy pasts); Koolen & de Rooij 2013; Amir et al. 2020 (corrupted expert feedback) | Textbook bound fails on up to 47 % of episodes; corrected bound holds on 100 % (exp35 B) |
| C10 | Theorem 3: PRF ceiling against a keyed CSPRNG (barrage optimal) | **NOT NOVEL** (standard reduction / folklore); keep as a stated boundary, not a contribution | Yao 1982; Blum & Micali 1984; Goldreich, Goldwasser & Micali 1986; uniform hopping as the minimax strategy in FH jamming games (Gao et al. 2018); uncoordinated FH (Strasser et al. 2008) | exp35 C: G* inside the 95 % CI at M = 16 and 64 |
| C11 | Proposition 4: identification converse with the sensor's Dobrushin coefficient; the measured price of learning online (exp21) | **NOVEL-IN-APPLICATION** (analysis contribution) | Wald 1945; Lai 1981; Dobrushin 1956; Cohen, Kemperman & Zbăganu 1998; Kaufmann et al. 2016; Polyanskiy & Wu 2017; Duchi, Jordan & Wainwright 2018 (contraction-based testing lower bounds); Degenne & Serré 2026 | Oracle SPRT 1.4–2.1× Lai's bound; bank 9–16× Lai, i.e. a 6.6–8.6× price for learning `T` online |
| C12 | **Learning-rule identification in the same bank** (EXP3 / Exp3-IX / ε-greedy Q / Hedge / follower-avoid, replayed from the jammer's own power log) + Proposition 5 (identifiability iff persistent excitation) (`learners.py`, exp39) | **NOVEL-IN-APPLICATION, and the strongest new claim.** Learning-rule estimation is old in economics and cognitive science; doing it inside a passive EW identification bank with `H_0`, and designing the excitation, was not found | Erev & Roth 1998; Camerer & Ho 1999 (EWA); **Salmon 2001 (econometric models cannot reliably identify the learning rule)**; Wilcox 2006; Xie 2021; Daw 2011; Wilson & Collins 2019; Ashwood et al. 2020; Aubert et al. 2025; Guo et al. 2021 and Hüyük et al. 2022 (inverse bandits); Sivakumar et al. 2024; Abdel Sadek et al. 2026; Kong et al. 2026. EW: Krishnamurthy et al. 2020 (cognitive radar, revealed preference); Fan et al. 2024 (TSP, jammer-strategy imitation by BC/GAIL). Excitation: Åström & Bohlin 1965; Mehra 1974; Goodwin & Payne 1977; Ljung 1987; Chen et al. 2025 (active inverse Stackelberg, Fisher-information probing) | EXP3 / Exp3-IX / Hedge identified 0.95–1.00 (strong sensor); LFSR / Markov never mislabelled; CSPRNG 0.90 → unknown; Hedge rate recovered 0.40–0.80 with a reactive jammer and **never** without one |
| C13 | Inverse game: QRE MLE, monotone inverse VI as an SDP, receding-horizon Tikhonov, Rademacher bound (Proposition 6; exp40) | **NOT NOVEL as method; weak application novelty.** Move to the thesis/appendix | McKelvey & Palfrey 1995; Bresnahan & Reiss 1991; Ng & Russell 2000; Ziebart et al. 2008; Waugh et al. 2011; Kuleshov & Schrijvers 2015; Bertsimas et al. 2015; Ling et al. 2018; Wu et al. 2022; Liao et al. 2025 (ICML); Cui et al. 2025 (IJCAI); **Mallick et al. 2026 (convex inverse games, enforced monotonicity, Rademacher finite-sample bound, receding-horizon learning)**; Krishnamurthy (cognitive-radar IRL) | Error ∝ 1/√n; bound holds at every n |
| C14 | Active probing as an interventional reactivity test with V = I(A;O\|x) − λc (`probe.py`, exp32) | **CONCEPT PRE-EMPTED in radar; NOVEL-IN-APPLICATION for FH** (unchanged) | Chernoff 1959; Naghshvar & Javidi 2013; Nitinawarat et al. 2013; Krishnamurthy et al. 2020; Wang et al. 2025; Vershinin et al. 2025/26; Chen et al. 2025 | Passive observation never decides; info-gain rule 0.97 / 1.00 with ~20 probes; zero probes on CSPRNG (always-probing wastes 48) |
| C15 | PSRO with exact LP meta-Nash, library-augmented oracle, held-out exploitability lower bound (`rl/psro.py`, exp28) | **NOT NOVEL as method; NOVEL-IN-APPLICATION** (re-checked: still no PSRO for FH or radar anti-jamming in 2026) | Lanctot et al. 2017; McAleer et al. 2022; Dinh et al. 2022; Rudolph et al. 2025; Li et al. 2022 (deep CFR, FA radar, uses exploitability); Zou et al. 2022 (double oracle, satellite anti-jamming); Zhang et al. 2026 (Global PSRO) | Exploitability ≥0.326 → 0.000 (held-out 0.37 → 0.009) in 6 iterations, 8 seeds; meta-Nash denial 0.114, at the uniform rate; meta jammer 95% random barrage (updated 2026-12-08: the 0.074 in this snapshot came from an oracle with no randomised jammer) |
| C16 | Closed-loop evasion and deception, plus sorting that closes the decoy hole (exp26/27/34) | **NOT A NOVELTY CLAIM** (evaluation); the decoy→`H_0`→sorting chain is a useful finding | Reid 1979 (MHT); Huynh et al. 2022; Du et al. 2024; Pattanayak et al. 2022 | Decoy false-ID 0.77–1.00 → 0.00 with MHT or GAT sorting; MHT ≥ GAT |
| C17 | Neural expert (GRU / Transformer / Mamba-2), PPO / CVaR jammer, DQN hoppers, GAT sorter, MLP allocator (exp29–31, 33, 34) | **NOT A NOVELTY CLAIM.** They are baselines and negative results, and they are the evidence for the ML/DL/RL answer below | Tao et al. 2025/26; Li 2020; Zhu 2023; Ak & Brüggenwirth 2019; Sun et al. 2018; GNN deinterleaving 2024–26 | Nets do not crack held-out generators (0.19 / 0.06 / 0.39) or LFSR (0.18 vs 1.00); RL jammer memorises its key (held-out 0.12 vs pipeline 0.65) |
| C18 | Recovery experts: BM, state-filtered LFSR, LCG, seed beam, rule search (exp6, exp19) | **NOT NOVEL** individually; rule search is NOVEL-IN-APPLICATION (narrow) | Massey 1969; Reeds 1977; Plumstead 1982; Siegenthaler 1985; Meier & Staffelbach 1989; **Jeon et al. 2025 (ICOIN): blind estimation of the LFSR generation polynomial of drone FHSS**; Kim et al. 2025 (TAES, BM for spreading codes); Solomonoff 1964; Ragni & Klein 2011; d'Ascoli et al. 2022 | Plain BM 0.00 at any `P_d` < 1; state-filtered 1.00 |
| C19 | Knapsack allocator, confidence-to-tone-count map, reactive follower, feasibility map (exp16/17) | Knapsack and coupling: **NOVEL-IN-COMBINATION** (formulation); follower and feasibility: **NOT NOVEL** | Houston 1975 (multitone jamming); Torrieri 1989 (repeater/follower jamming limits); Simon et al. 1994; Amuru et al. 2015; Chen & Zhou 2026 | exp16 A/B/C |
| C20 | Simulator, generator library, dashboard, RFUAV grounding, scaling, statistics, sensitivity (exp25, exp36–38) | **NOT A NOVELTY CLAIM** (artefact and rigour) | RFRL Gym (Rosen et al. 2023); Turing TSRD (2026). Real-data FH prediction now exists (Thiele 2023; Li 2026 on DroneRFa), which raises the bar for simulation-only work | 363 tests; paired Holm-corrected statistics |

---

## Paper Summary Table

Citations are as reported by Consensus/Semantic Scholar on 2026-12-07 ("–" means not reported, or the paper was found via arXiv or recalled as a seminal work and verified). "Bears on" names the component(s) above.

| # | Title | Authors | Year | Venue | Citations | Notes |
|---|-------|---------|------|-------|-----------|-------|
| 1 | Sequential tests of statistical hypotheses | A. Wald | 1945 | Ann. Math. Stat. | – | **Seminal.** SPRT. C1, C11 |
| 2 | Continuous inspection schemes | E. S. Page | 1954 | Biometrika | – | **Seminal.** CUSUM. C3 |
| 3 | Sequential design of experiments | H. Chernoff | 1959 | Ann. Math. Stat. | – | **Seminal.** Active hypothesis testing. C14 |
| 4 | Optimal adaptive estimation of sampled stochastic processes | D. T. Magill | 1965 | IEEE TAC | – | **Seminal.** Multiple-model adaptive estimation: a bank of models with posterior weights, the oldest ancestor of the bank. C1, C3 |
| 5 | Shift-register synthesis and BCH decoding | J. L. Massey | 1969 | IEEE TIT | – | **Seminal.** BM. C18 |
| 6 | Tracking in a cluttered environment with probabilistic data association | Y. Bar-Shalom, E. Tse | 1975 | Automatica | – | **Seminal.** PDAF, the detection/clutter likelihood. C1 |
| 7 | "Cracking" a random number generator | J. Reeds | 1977 | Cryptologia | – | **Seminal.** LCG recovery. C18 |
| 8 | An algorithm for tracking multiple targets (MHT) | D. B. Reid | 1979 | IEEE TAC | – | **Seminal.** Classical MHT used in exp34. C16 |
| 9 | Data compression using adaptive coding and partial string matching (PPM) | J. Cleary, I. Witten | 1984 | IEEE TCOM | – | **Seminal.** PPM, your strongest external predictor. C2 |
| 10 | How to generate cryptographically strong sequences of pseudo-random bits | M. Blum, S. Micali | 1984 | SIAM J. Comput. | – | **Seminal.** Next-bit unpredictability. C10 |
| 11 | How to construct random functions | O. Goldreich, S. Goldwasser, S. Micali | 1986 | JACM | – | **Seminal.** PRF. C10 |
| 12 | [The interacting multiple model algorithm for systems with Markovian switching coefficients](https://consensus.app/papers/details/w:c824f164-878d-4413-9f83-71bbac5dd7b8/?utm_source=claude_desktop) | H. A. P. Blom, Y. Bar-Shalom | 1988 | IEEE TAC | 2762 | **Seminal.** IMM: Markov switching between a bank of models. This is the architecture Fixed-Share + the switch tracker re-derive for generators. C1, C3 |
| 13 | Learning from noisy examples | D. Angluin, P. Laird | 1988 | Machine Learning | – | **Seminal.** Known-rate label noise. C5 |
| 14 | Asymptotically optimal classification for multiple tests with empirically observed statistics | M. Gutman | 1989 | IEEE TIT | – | **Seminal.** No-match / `H_0`. C1 |
| 15 | Fundamental limitations on repeater jamming of frequency-hopping communications | D. J. Torrieri | 1989 | IEEE JSAC | – | **Seminal.** Follower-jamming geometry behind the feasibility map. C19 |
| 16 | Universal prediction of individual sequences | M. Feder, N. Merhav, M. Gutman | 1992 | IEEE TIT | – | **Seminal.** Universal prediction. C2 |
| 17 | A sequential procedure for multihypothesis testing (MSPRT) | C. W. Baum, V. V. Veeravalli | 1994 | IEEE TIT | – | **Seminal.** The stopping rule. C1 |
| 18 | Spread Spectrum Communications Handbook | M. K. Simon, J. K. Omura, R. A. Scholtz, B. K. Levitt | 1994 | McGraw-Hill | – | **Seminal.** Multitone / partial-band jamming. C19 |
| 19 | The context-tree weighting method | F. Willems, Y. Shtarkov, T. Tjalkens | 1995 | IEEE TIT | – | **Seminal.** CTW. C2 |
| 20 | Quantal response equilibria for normal form games | R. McKelvey, T. Palfrey | 1995 | Games Econ. Behav. | – | **Seminal.** QRE, the model exp40 inverts. C13 |
| 21 | Tracking the best expert | M. Herbster, M. Warmuth | 1998 | Machine Learning | – | **Seminal.** Fixed-Share; Theorem 2 corrects its use under erasures. C2, C9 |
| 22 | Predicting how people play games: reinforcement learning in experimental games | I. Erev, A. Roth | 1998 | Amer. Econ. Rev. | – | **Seminal.** Fitting learning rules to play. C12 |
| 23 | [Interacting multiple model methods in target tracking: a survey](https://consensus.app/papers/details/w:bcf65d19-1ce8-47b7-88c5-47aed7590e95/?utm_source=claude_desktop) | E. Mazor et al. | 1998 | IEEE TAES | 1334 | IMM survey. C1, C3 |
| 24 | Comparisons of Stochastic Matrices | J. E. Cohen, J. H. B. Kemperman, Gh. Zbăganu | 1998 | Birkhäuser | – | SDPI, `η_KL ≤ η_TV`. C11 |
| 25 | [Experience-weighted attraction learning in normal form games](https://consensus.app/papers/details/w:9878c345-3bf2-4378-b3f7-ffca3673bc8d/?utm_source=claude_desktop) | C. Camerer, T.-H. Ho | 1999 | Econometrica | 1716 | **Seminal.** A parametric family of learning rules estimated from play. C12 |
| 26 | Multihypothesis sequential probability ratio tests (part I) | V. Dragalin, A. Tartakovsky, V. Veeravalli | 1999 | IEEE TIT | – | MSPRT optimality under correlation. C1 |
| 27 | Apple tasting | D. Helmbold, N. Littlestone, P. Long | 2000 | Information and Computation | – | **Seminal.** Feedback only when you act, the ancestor of the look-through censoring. C7 |
| 28 | Algorithms for inverse reinforcement learning | A. Ng, S. Russell | 2000 | ICML | – | **Seminal.** IRL. C12, C13 |
| 29 | [An evaluation of econometric models of adaptive learning](https://consensus.app/papers/details/w:8a88d6d5-473c-494a-8b77-4604a6eb9814/?utm_source=claude_desktop) | T. Salmon | 2001 | Econometrica | 145 | **Closest all-time precedent for exp39.** It simulates play and asks whether estimators recover the generating learning rule: mostly they cannot. Proposition 5 gives the reason (no persistent excitation), and the jammer can supply the excitation. C12 |
| 30 | Discrete prediction games with arbitrary feedback and loss | A. Piccolboni, C. Schindelhauer | 2001 | COLT | – | Partial monitoring. C7 |
| 31 | Universal prediction of individual binary sequences in the presence of noise | T. Weissman, N. Merhav | 2001 | IEEE TIT | – | Prediction from noisy pasts, the nearest relative of Theorem 2. C9 |
| 32 | Algorithmic Learning in a Random World | V. Vovk, A. Gammerman, G. Shafer | 2005 | Springer | – | **Seminal.** Conformal prediction. C4 |
| 33 | [Theories of learning in games and heterogeneity bias](https://consensus.app/papers/details/w:73f0e8a0-8f52-45a7-9f95-b777857f2032/?utm_source=claude_desktop) | N. Wilcox | 2006 | Econometrica | 113 | Learning-rule identification is biased under heterogeneity. C12 |
| 34 | Bayesian online changepoint detection | R. Adams, D. MacKay | 2007 | arXiv 0710.3742 | – | **Seminal.** BOCPD. C3 |
| 35 | BlueSniff: Eve meets Alice and Bluetooth | D. Spill, A. Bittau | 2007 | USENIX WOOT | – | Earliest open Bluetooth hop-sniffing attack: the intercept-predict loop, protocol-specific. C2, C19 |
| 36 | Jamming-resistant key establishment using uncoordinated frequency hopping | M. Strasser, C. Pöpper, S. Čapkun, M. Čagalj | 2008 | IEEE S&P | – | Keyless FH and why keyed hopping is unpredictable. C10 |
| 37 | Maximum entropy inverse reinforcement learning | B. Ziebart et al. | 2008 | AAAI | – | MaxEnt IRL, the same likelihood as QRE. C13 |
| 38 | [A robust method for PRI modulation recognition](https://consensus.app/papers/details/w:771b39e3-90d8-450d-9903-74da69c3b6ec/?utm_source=claude_desktop) | A. Mahdavi et al. | 2010 | ICSP | 21 | **ESM analogue of the bank:** pattern-class recognition under missing and spurious pulses. C1 |
| 39 | Computational rationalization: the inverse equilibrium problem | K. Waugh, B. Ziebart, J. A. Bagnell | 2011 | ICML | – | Inverse equilibrium with MaxEnt. C13 |
| 40 | [Predicting numbers: an AI approach to solving number series](https://doi.org/10.1007/978-3-642-24455-1_24) | M. Ragni, A. Klein | 2011 | KI 2011 (LNCS 7006) | – | Number-series induction over 50k OEIS sequences, an ancestor of rule search. C18 |
| 41 | Active sequential hypothesis testing | M. Naghshvar, T. Javidi | 2013 | Ann. Statist. | 298 | Active testing. C14 |
| 42 | Learning with noisy labels | N. Natarajan, I. Dhillon, P. Ravikumar, A. Tewari | 2013 | NeurIPS | – | **Seminal.** Unbiased loss correction under known noise rates, the trick in Remark 1. C5 |
| 43 | Controlled sensing for multihypothesis testing | S. Nitinawarat, G. Atia, V. Veeravalli | 2013 | IEEE TAC | – | Controlled sensing. C14 |
| 44 | [Jamming bandits: a novel learning method for optimal jamming](https://consensus.app/papers/details/w:a60eec20-2517-43a0-b9b9-cc9a06a327c7/?utm_source=claude_desktop) | S. Amuru et al. | 2015 | IEEE TWC | 109 | Learning jammer. C19 |
| 45 | Inverse game theory: learning utilities in succinct games | V. Kuleshov, O. Schrijvers | 2015 | WINE | – | Inverse games. C13 |
| 46 | Data-driven estimation in equilibrium using inverse optimization | D. Bertsimas, V. Gupta, I. Paschalidis | 2015 | Math. Programming | – | Inverse VI. C13 |
| 47 | Practical Bluetooth traffic sniffing (BlueEar) | W. Albazrqaoe, J. Huang, G. Xing | 2016 | MobiSys | – | Hop-sequence inference for an undiscoverable link. C2 |
| 48 | A unified game-theoretic approach to multiagent RL (PSRO) | M. Lanctot et al. | 2017 | NeurIPS | – | **Seminal.** PSRO. C15 |
| 49 | Strong data-processing inequalities for channels and Bayesian networks | Y. Polyanskiy, Y. Wu | 2017 | Convexity & Concentration (IMA) | – | SDPI. C11 |
| 50 | [Game theory-based anti-jamming strategies for FH wireless communications](https://consensus.app/papers/details/w:55eb8267-7c76-45d6-8be4-3559c486f96d/?utm_source=claude_desktop) | Y. Gao et al. | 2018 | IEEE TWC | 116 | Bimatrix FH jamming game. C10, C15 |
| 51 | [What game are we playing? End-to-end learning in normal and extensive form games](https://consensus.app/papers/details/w:f56fce2e-2fc1-414b-bc5c-ae9665e0f0f9/?utm_source=claude_desktop) | C. K. Ling, F. Fang, J. Z. Kolter | 2018 | IJCAI | 95 | Differentiable QRE inversion. C13 |
| 52 | Minimax optimal procedures for locally private estimation | J. Duchi, M. Jordan, M. Wainwright | 2018 | JASA | – | Contraction-coefficient testing lower bounds, the same move as Proposition 4. C11 |
| 53 | Learning to optimize: training DNNs for interference management | H. Sun et al. | 2018 | IEEE TSP | – | Learned allocator template (exp31). C17 |
| 54 | Ten simple rules for the computational modeling of behavioral data | R. Wilson, A. Collins | 2019 | eLife | – | Model recovery and identifiability for learning models. C12 |
| 55 | [Strategizing against no-regret learners](https://arxiv.org/abs/1909.13861) | Y. Deng, J. Schneider, B. Sivan | 2019 | NeurIPS | – | What to do once the learner is identified. C12 |
| 56 | [Identifying cognitive radars: IRL using revealed preferences](https://arxiv.org/abs/1912.00331) | V. Krishnamurthy et al. | 2020 | IEEE TSP | – | EW precedent for "identify what the adversary optimises". C12–C14 |
| 57 | Inferring learning rules from animal decision-making | Z. Ashwood, N. Roy, J. Bak, J. Pillow | 2020 | NeurIPS | – | Learning-rule inference from choices. C12 |
| 58 | [Attention-based radar PRI modulation recognition with RNNs](https://consensus.app/papers/details/w:f5af52c5-af66-40d3-87ed-cfd535fe6a58/?utm_source=claude_desktop) | X. Li et al. | 2020 | IEEE Access | 81 | DL pattern-class recognition under missing/spurious pulses. C1 |
| 59 | [Prediction with corrupted expert advice](https://arxiv.org/abs/2002.10286) | I. Amir et al. | 2020 | NeurIPS | – | Expert advice under corrupted feedback. C9 |
| 60 | [Learning from an exploring demonstrator: optimal reward estimation for bandits](https://arxiv.org/abs/2106.14866) | W. Guo et al. | 2021 | arXiv | – | Inverse bandit from a learner's exploration. C12 |
| 61 | Adaptive conformal inference under distribution shift | I. Gibbs, E. Candès | 2021 | NeurIPS | 799 | **Seminal.** ACI. C4 |
| 62 | [Sequential density ratio estimation (SPRT-TANDEM)](https://consensus.app/papers/details/w:4ac4a191-01e1-4ae3-b693-b1c931596d59/?utm_source=claude_desktop) | A. Ebihara et al. | 2021 | ICLR | 11 | **The DL version of your bank:** a network learns the LLR for sequential classification. ML framing |
| 63 | Amortized Bayesian model comparison with evidential deep learning | S. Radev et al. | 2021 | IEEE TNNLS | – | Neural amortized model selection, a route to a "DL bank". ML framing |
| 64 | [Automatic recognition of PRI modulation using TCN](https://consensus.app/papers/details/w:7e48e4c5-ce94-4fdd-9242-79f69871562c/?utm_source=claude_desktop) | A. Dadgarnia et al. | 2021 | IET Signal Process. | 34 | Online (causal) pattern recognition, robust to 30 % missing/spurious. C1 |
| 65 | [Empirical properties and identification of adaptive learning models in behavioral game theory](https://consensus.app/papers/details/w:1b416f1d-a931-4787-892b-661194e3ef5e/?utm_source=claude_desktop) | E. Xie | 2021 | J. Econ. Behav. Organ. | 3 | Joint identification of utility and learning parameters. C12, C13 |
| 66 | Inverse contextual bandits: learning how behavior evolves over time | A. Hüyük, D. Jarrett, M. van der Schaar | 2022 | ICML | – | Inferring a non-stationary learner. C12 |
| 67 | [Inverse game theory for Stackelberg games: the blessing of bounded rationality](https://consensus.app/papers/details/w:d7b8e659-d9ac-48c3-b3fe-42f89863dee1/?utm_source=claude_desktop) | J. Wu et al. | 2022 | NeurIPS | 35 | Quantal response makes inversion efficient. C13 |
| 68 | [Counterfactual regret minimization for anti-jamming game of FA radar](https://consensus.app/papers/details/w:e8258c84-6d04-4153-bcec-184f8b88a644/?utm_source=claude_desktop) | H. Li et al. | 2022 | IEEE SAM | 26 | EW game that reports exploitability. C15 |
| 69 | Improved online conformal prediction via strongly adaptive online learning (SAOCP) | A. Bhatnagar et al. | 2023 | ICML | 143 | Already shows exp41 A's post-shift gain. C6 |
| 70 | [Model-based deep learning](https://doi.org/10.1109/JPROC.2023.3247480) | N. Shlezinger, J. Whang, Y. Eldar, A. Dimakis | 2023 | Proc. IEEE | – | **The framing reference** for "a model-based system with learned parts is ML". ML framing |
| 71 | [Bayesian nonparametric HMM for agile radar pulse sequences streaming analysis](https://consensus.app/papers/details/w:60904f76-b422-4dca-bfb2-a09e0a49ce13/?utm_source=claude_desktop) | J. Bao et al. | 2023 | IEEE TSP | 36 | **Closest ESM precedent for the switch tracker:** online work-mode change detection with weighted SPRT. C3 |
| 72 | [Machine learning based prediction of FHSS signals](https://consensus.app/papers/details/w:e5ee9e02-3407-4de6-8c06-b040ce24e7cd/?utm_source=claude_desktop) | P. Thiele et al. | 2023 | PIMRC | 11 | CNN FHSS prediction **on measured data**. C2, C20 |
| 73 | [Predicting jamming systems FH sequences using ANNs](https://consensus.app/papers/details/w:4dbd2bda-a89b-45e6-89bf-59f403746606/?utm_source=claude_desktop) | C. Strickland et al. | 2023 | IEEE SoutheastCon | 4 | LFSR hop prediction + out-of-library flag in ~25 samples. C1, C2 |
| 74 | Conformal decision theory | J. Lekeufack et al. | 2024 | ICRA | – | CDT. C8 |
| 75 | [Sensing jamming strategy from limited observations: an imitation learning perspective](https://consensus.app/papers/details/w:05a33248-fdff-4d7c-978d-95e1ede9ef9c/?utm_source=claude_desktop) | Y. Fan et al. | 2024 | IEEE TSP | 21 | Learns a jammer's *policy* by BC/GAIL (black box); does not identify its learning algorithm. C12 |
| 76 | [Stochastic online conformal prediction with semi-bandit feedback](https://arxiv.org/abs/2405.13268) | H. Ge, H. Bastani, O. Bastani | 2024 | arXiv | – | Labels seen only if inside the set; look-through is the mirror case. C7 |
| 77 | [Inverse RL from non-stationary learning agents](https://arxiv.org/abs/2410.14135) | K. Sivakumar et al. | 2024 | arXiv | – | Recover the reward of a learning agent. C12 |
| 78 | [Assessing the quality of random number generators through neural networks](https://consensus.app/papers/details/w:fe9f8051-2d01-47fc-b452-55d7e2a2371d/?utm_source=claude_desktop) | J. L. Crespo et al. | 2024 | Mach. Learn.: Sci. Technol. | 14 | NN distinguishes LCG/RC4 from a reference RNG. C2 |
| 79 | [A novel frequency hopping prediction model based on TCN-GRU](https://consensus.app/papers/details/w:e7b1d238-fe6d-4e9a-bbb5-a5bc9ffff686/?utm_source=claude_desktop) | C. Zhong et al. | 2024 | IEICE Trans. Fund. | 3 | Trained FH predictor. C2 |
| 80 | [Exploring the noise robustness of online conformal prediction (NR-OCP)](https://arxiv.org/abs/2501.18363) | H. Xi, K. Liu, H. Zeng, W. Sun, H. Wei | 2025 | NeurIPS | – | **Pre-empts Remark 1's method.** Online CP under uniform label noise with a known rate, robust pinball loss, gap removed at O(T^-1/2). C5 |
| 81 | [Decision theoretic foundations for conformal prediction](https://arxiv.org/abs/2502.02561) | S. Kiyani, G. Pappas, A. Roth, H. Hassani | 2025 | ICML | – | Prediction sets optimal for risk-averse (VaR) decisions with a max-min policy. Cite at Proposition 1. C4 |
| 82 | [(How) can transformers predict pseudo-random numbers?](https://arxiv.org/abs/2502.10390) | T. Tao et al. | 2025 | ICML | – | In-context LCG prediction. C2, C17 |
| 83 | [Model selection for behavioral learning data and applications to contextual bandits](https://consensus.app/papers/details/w:5122edc6-21e2-4f96-ae98-22a30f4dcfcc/?utm_source=claude_desktop) | J. Aubert et al. | 2025 | AISTATS | 1 | Which learning model generated the data (hold-out / AIC for dependent data). C12 |
| 84 | [Decoding rewards in competitive games: inverse game theory with entropy regularization](https://consensus.app/papers/details/w:db646e5e-eb63-4780-9b13-8bcb1b5143c2/?utm_source=claude_desktop) | J. Liao et al. | 2025 | ICML | 10 | QRE identifiability + MLE recovery. C13 |
| 85 | [Active inverse methods in Stackelberg games with bounded rationality](https://consensus.app/papers/details/w:29bc4c5b-3308-413a-bb90-04a23f70db15/?utm_source=claude_desktop) | J. Chen et al. | 2025 | arXiv | 5 | Leader probes to maximise Fisher information about the follower, the concept behind "probing as input design". C12, C14 |
| 86 | [Blind estimation for the generation polynomial of FHSS signals using TF analysis](https://consensus.app/papers/details/w:8d575d66-aaef-4f32-a102-f5e17a74bb48/?utm_source=claude_desktop) | G. Jeon et al. | 2025 | ICOIN | 8 | **Recovers the LFSR polynomial of drone FHSS from hops.** C18 |
| 87 | [Spreading code estimation using inherent linear relation in non-cooperative contexts](https://consensus.app/papers/details/w:87311b46-e0c7-49f6-ab08-54a7bdc591fb/?utm_source=claude_desktop) | D. Kim et al. | 2025 | IEEE TAES | 7 | BM-based LFSR recovery for non-cooperative DSSS. C18 |
| 88 | [Radar PRI modulation recognition under nonideal observations via GAF encoding](https://consensus.app/papers/details/w:e9a9d3e3-50c7-41dd-8153-d07812a832f1/?utm_source=claude_desktop) | S. Tang et al. | 2025 | IEEE TAES | 5 | >96 % at 50 % pulse loss, real data. C1 |
| 89 | [Intelligent system for analysing and classifying PRNGs](https://consensus.app/papers/details/w:cb4de1e7-e760-476a-8055-20845677743c/?utm_source=claude_desktop) | A. M. Avtonoshkin et al. | 2025 | Dependability | 0 | ML + directed search classify PRNG type and predict outputs (LCG, Geffe, Xorshift): **generator identification outside RF**, clean data only. C1, C2 |
| 90 | [Learning the preferences of a learning agent](https://arxiv.org/abs/2605.09217) | K. Abdel Sadek et al. | 2026 | arXiv | 1 | Infers the reward of a no-regret learner. C12 |
| 91 | [Learning in inverse games: tractable training with probabilistic guarantees](https://consensus.app/papers/details/w:a6ffedd6-a3e8-4450-8b6f-d0700696abfa/?utm_source=claude_desktop) | A. Mallick et al. | 2026 | arXiv | 1 | **Near-identical recipe to exp40:** convex, strongly monotone learned games, Rademacher finite-sample bounds, receding-horizon learning. C13 |
| 92 | [Model-adaptive and risk-constrained FH against predictive jammers](https://arxiv.org/abs/2609.06514) | Y. Chen, X. Zhou | 2026 | arXiv | – | Defender's side of your loop. C19 |
| 93 | [Short-term prediction of FHSS signals via temporal-attention CNN with hopping-sequence prior](https://consensus.app/papers/details/w:11616f17-752e-447a-bec3-776f2fe55973/?utm_source=claude_desktop) | Y. W. Li et al. | 2026 | CNIOT | 1 | FHSS prediction **on the public DroneRFa recordings**. C2, C20 |
| 94 | [Learning pseudorandom numbers with transformers: PCGs, curricula, interpretability](https://consensus.app/papers/details/w:8a2e33a1-86c9-4050-b27f-1abae920bffb/?utm_source=claude_desktop) | T. Tao, M. Barkeshli | 2026 | ICLR | 1 | Context ∝ √m scaling; joint learning of several PRNGs. C2 |
| 95 | [An objective performance evaluation of LSTM networks in time series classification](https://consensus.app/papers/details/w:a49fb378-a9ee-448f-9d24-09f79c55fd21/?utm_source=claude_desktop) | S. Sunil et al. | 2026 | FUSION | 0 | Model-based EM classifier beats an LSTM when the model class is right; independent support for your exp23/exp30 finding. ML framing |
| 96 | [Global policy-space response oracles](https://consensus.app/papers/details/w:53b7ed25-9f2e-499b-99c8-345bb7a6d469/?utm_source=claude_desktop) | J. Zhang et al. | 2026 | ICML | 0 | "Global PSRO" is a taken name. C15 |

---

## Theme Clusters

### Theme 1: Banks of models scored through a detection channel (C1, C3, C11)

**Summary**: Scoring a finite bank of candidate dynamic models by their likelihood, mixing them with switching probabilities, and declaring one by a sequential test is sixty years old. It runs from multiple-model adaptive estimation (Magill 1965) through IMM (Blom & Bar-Shalom 1988), with clutter-aware likelihoods from PDAF (Bar-Shalom & Tse 1975) and sequential decisions from Wald, Baum & Veeravalli, and Dragalin et al. Radar ESM has its own version: PRI-modulation recognition under missing and spurious pulses, from early robust methods (Mahdavi 2010) to RNN, TCN and Gramian-field networks (2020–2025), plus online work-mode change detection with a BNP-HMM and weighted SPRT (Bao et al. 2023).

**Key Papers**: Magill 1965; Bar-Shalom & Tse 1975; Blom & Bar-Shalom 1988; Mazor et al. 1998; Baum & Veeravalli 1994; Gutman 1989; Mahdavi 2010; Li 2020; Dadgarnia 2021; Tang 2025; Bao 2023.

**Contribution**: These supply the architecture. What none of them has is a bank whose members are **generator algorithms**: deterministic register and congruential trajectories, cryptanalytic recovery experts, chaotic maps, learners, and a uniform `H_0` justified by PRF indistinguishability. None scores such a bank on a `(P_d, P_fa)` slot-level detection channel and then predicts the next channel from it. The PRI work classifies a modulation *type* with trained classifiers; it never recovers the generator or forecasts the next pulse.

### Theme 2: Predicting hop and PRNG sequences (C2, C17, C18)

**Summary**: Universal sequence prediction (PPM 1984, Feder–Merhav–Gutman 1992, CTW 1995) and tracking-the-best-expert (1998) are the training-free ancestors. FH prediction with trained networks runs 2020–2026: LSTM, CNN-GRU, TCN-GRU, Transformer, TCN. Two recent papers use **measured** signals (Thiele 2023; Li 2026 on DroneRFa). ML-for-PRNG work classifies and predicts generators from clean outputs (Fischer 2018; Amigo 2021; Crespo 2024; Avtonoshkin 2025), and Tao et al. show in-context transformer prediction of LCG/PCG. Number-series induction (Ragni & Klein 2011) and neural symbolic regression are the ancestors of rule search. Blind LFSR polynomial estimation from intercepted drone FHSS now exists (Jeon et al. 2025).

**Key Papers**: Cleary & Witten 1984; Willems et al. 1995; Herbster & Warmuth 1998; Li 2020/2021; Zhu 2023; Thiele 2023; Zhong 2024; Cao 2025; Li 2026; Tao et al. 2025/26; Avtonoshkin 2025; Jeon 2025; Ragni & Klein 2011.

**Contribution**: Prediction is an established task. What is still open is a predictor that needs **no offline training**, works through a lossy detection channel, carries an identification bank, falls to chance on a keyed CSPRNG by design, and is evaluated against a 1/M line with out-of-library generators. Your own statistics (exp37) show the held-out gain is significant against the identification-only bank but **not against PPM-C** (+0.015 after Holm). The claim is therefore about the unified, calibrated, identifying predictor, not about beating universal compression on raw accuracy.

### Theme 3: Change detection over generating mechanisms (C3)

**Summary**: CUSUM (1954), Shiryaev (1963), BOCPD (2007) and BOCPD with model selection (Knoblauch & Damoulas 2018) give the change-point machinery; IMM gives switching over a model bank. In EW, Bao et al. (2023) detect multifunction-radar mode changes online, and Zhu et al. (2026) reset a predictor after frequency-agile radar switches.

**Key Papers**: Page 1954; Adams & MacKay 2007; Fearnhead & Liu 2007; Knoblauch & Damoulas 2018; Blom & Bar-Shalom 1988; Bao 2023; Zhu 2026.

**Contribution**: The switch-*anchored* segment bank is the domain-specific piece: counter-based and freshly keyed generators restart at slot zero of the hypothesised segment. So is one posterior that detects, dates, re-identifies and predicts at once. exp18 has no external baseline. An IMM-style Markov-switching bank and a Bao-style SPRT detector are the two a reviewer from this lineage will ask for.

### Theme 4: Conformal guarantees, decisions, noisy and censored labels (C4–C8)

**Summary**: Conformal prediction (Vovk et al. 2005) became online and adaptive (ACI 2021, DtACI 2022/24, SAOCP 2023) and moved into decisions: CDT (Lekeufack 2024), and the risk-averse decision foundation where prediction sets with a max-min policy are optimal (Kiyani et al. 2025; extended by Zhu & Kiyani 2026, Farzaneh & Simeone 2026, Wang & Dobriban 2026). Label noise with known rates goes back to Angluin & Laird (1988) and the unbiased-loss trick of Natarajan et al. (2013), and has reached online CP (NR-OCP, Xi et al. 2025). Partial feedback runs from apple tasting (2000) and partial monitoring (2001) to online CP with semi-bandit feedback (Ge et al. 2024; Yang et al. 2026), where the true label is revealed only if it falls *inside* the set.

**Key Papers**: Vovk et al. 2005; Gibbs & Candès 2021; Bhatnagar 2023; Lekeufack 2024; Kiyani 2025; Natarajan 2013; Xi 2025; Helmbold et al. 2000; Ge et al. 2024.

**Contribution**: No CP paper applies to FH hop prediction or jamming (re-checked on arXiv: zero hits). Proposition 1 and Corollary 1 (when the erasure stream does or does not transfer to the full stream) are an honest, useful accounting rather than a new theorem. Remark 1 is NR-OCP with ε computed from the sensor. The look-through censoring has the opposite sign to semi-bandit feedback: the jammer loses the label precisely when the true hop was in the jammed set. That makes naive calibration believe its loss is far higher than it is (0.42 vs 0.08). This case was not found.

### Theme 5: Identifying an adaptive opponent: learning rule, utility, reactivity (C12–C14)

**Summary**: Behavioural game theory has estimated learning rules from play since the late 1990s (Erev & Roth 1998; Camerer & Ho 1999). Salmon (2001) showed by simulation that the estimators often cannot tell the rules apart; Wilcox (2006) and Xie (2021) studied bias and identification. Cognitive science does the same for animals and humans (Daw 2011; Wilson & Collins 2019; Ashwood et al. 2020; Aubert et al. 2025). ML now studies inverse bandits and IRL from *learning* agents (Guo 2021; Hüyük 2022; Sivakumar 2024; Abdel Sadek 2026; Kong 2026). Inverse games are a mature line from McKelvey & Palfrey (1995) to Mallick et al. (2026). In EW, Krishnamurthy's group identifies cognitive radars by revealed preferences and IRL, Fan et al. (2024) imitate a jammer's policy, and Wang et al. (2025) actively induce a jammer. Optimal input design for identifiability is classic system identification (Åström & Bohlin 1965; Mehra 1974; Goodwin & Payne 1977; Ljung 1987); Chen et al. (2025) apply Fisher-information probing to inverse Stackelberg games.

**Key Papers**: Camerer & Ho 1999; Salmon 2001; Wilcox 2006; Aubert 2025; Hüyük 2022; Abdel Sadek 2026; Krishnamurthy 2020; Fan 2024; Mehra 1974; Chen 2025; Liao 2025; Mallick 2026.

**Contribution**: Nothing found identifies **which online-learning algorithm (and its rate) an RF emitter runs**, from a passive lossy stream. Nothing found does it inside the same likelihood bank as oblivious generators with a none-of-the-above class, or with the observer as the party that controls the learner's losses. Proposition 5 turns Salmon's negative result into a design rule: identification needs excitation, and the jammer can create it. The inverse-game half (exp40) adds nothing beyond Mallick et al. and Liao et al. at the method level.

### Theme 6: Games, learned adversaries and the jamming loop (C10, C15–C17, C19)

**Summary**: The spread-spectrum classics (Houston 1975; Torrieri 1989; Simon et al. 1994) fix the multitone and follower geometry. Keyed hopping is unpredictable by construction (Blum & Micali 1984; Goldreich, Goldwasser & Micali 1986), and keyless FH was built around that (Strasser et al. 2008). Bluetooth hop sniffing (Spill & Bittau 2007; BlueEar 2016) is the deployed intercept-predict-act loop. Game solvers for EW are NFSP, CFR, double oracle and Stackelberg, but there is still no PSRO for FH or radar anti-jamming as of December 2026. DRL hoppers and jammers are a large, well-surveyed area.

**Key Papers**: Torrieri 1989; Simon et al. 1994; Goldreich et al. 1986; Strasser 2008; Spill & Bittau 2007; Albazrqaoe 2016; Lanctot 2017; Li 2022; Zou 2022; Gao 2018; Rudolph 2026; Chen & Zhou 2026.

**Contribution**: The PSRO exploitability *lower bound* for a modular identify-predict-allocate pipeline remains unoccupied. Theorem 3 is a clean statement of a known boundary. The evasion, deception, DQN, PPO and GAT results are evaluation: they make the paper credible, not novel.

---

## Research Gaps

These are still open after the all-time search.

1. **Generator-level identification under a detection channel.** PRI-modulation recognition and FH prediction both use trained classifiers that output a pattern type or a point forecast. No method found, in any year, recovers the *generating algorithm* (and its key, where weak), predicts from it, and abstains on cryptographic generators, all through an explicit `P_d/P_fa` model.
2. **Identifiability-by-design for adaptive emitters.** Econometrics found learning rules hard to identify from passive play, and EW work imitates or rationalises adversaries. No work found treats the jammer's own actions as the excitation signal that makes an adaptive emitter's learning rule identifiable, and then schedules them.
3. **Online calibration when the act of jamming censors the label.** Semi-bandit online CP studies labels revealed only inside the set. The look-through case reveals labels only *outside* the jammed set (plus scheduled silent slots). Its bias and the unbiased fix have not been studied.
4. **Tracking-regret and conformal guarantees stated for erasure feedback.** Most applied papers cite Herbster–Warmuth or Gibbs–Candès bounds that are not licensed when the learner never sees the true sequence. Theorem 2 and Corollary 1 do this restatement for FH; the general form (any detection channel) is not written down elsewhere.
5. **Real-signal validation of generator identification.** Measured FHSS datasets (DroneRFa, RFUAV, Thiele et al.'s captures) are now used for trained predictors, but no generator-identification study runs on real hop sequences. Your work is simulation-only with RFUAV-calibrated ranges.
6. **External baselines for algorithm-switch tracking.** No ESM paper compares an anchored-segment BOCPD against IMM-style switching banks on generator switches.

---

## Cross-Domain Findings

- **Finding 1 (target tracking → FH identification): the bank is IMM-PDA with generators as the models.** IMM's Markov switching between Kalman filters, scored through PDAF's detection/clutter likelihood (Houles & Bar-Shalom 1989), is structurally your Fixed-Share bank on the reduced emission. Citing it costs nothing and pre-empts a reviewer from tracking. It also gives you a ready-made baseline: an IMM-style fixed-transition bank versus your Fixed-Share and anchored-BOCPD.
- **Finding 2 (experimental economics → EW): the identifiability of learning rules.** Salmon (2001) and Wilcox (2006) are the reason exp39 matters. Passive estimation of learning rules is unreliable, and the jammer's unique position (it sets the opponent's losses) fixes that. Write Proposition 5 as the bridge: Fisher information of Hedge's rate = Var_{p_t}(cumulative loss), which is zero without excitation.
- **Finding 3 (system identification → probing): optimal input design.** Mehra (1974) and Goodwin & Payne (1977) choose inputs to maximise Fisher information. Re-stating the probe objective as D-optimal design over the learner hypotheses gives the probe a principled criterion. Chen et al. (2025) did the same for Stackelberg games, so cite them.
- **Finding 4 (online learning theory → look-through): apple tasting with flipped censoring.** Apple tasting and partial monitoring give the vocabulary and the regret tools. Your look-through-only calibration is an importance-sampling fix with a known schedule, analysable as label-efficient prediction (Cesa-Bianchi, Lugosi & Stoltz 2005).
- **Finding 5 (ML amortization → speed): a neural surrogate of the bank.** Amortized Bayesian model comparison (Radev et al. 2021; Kucharský et al. 2025) and learned SPRTs (SPRT-TANDEM 2021; FIRMBOUND 2025) train a network to output posteriors or LLRs. The switch tracker costs 40–90 ms per hop, so an amortized tracker, calibrated by conformal prediction, is the one place a DL model could add value without discarding the guarantees.
- **Finding 6 (ESM pulse analysis → FH): borrow the PRI benchmarks.** PRI papers report accuracy versus missing-pulse and spurious-pulse ratios and validate on real captures. Reporting identification versus `(1 − P_d)` and `P_fa` in the same format would make the paper legible to the ESM community.

---

## Innovation Proposals

### Proposal 1: Identify the learner by exciting it (learning-rule identification with designed probes)

**Description**: Combine exp39 (learner hypotheses in the bank), Proposition 5 (identifiability iff persistent excitation) and exp32 (probing) into one method. The jammer chooses probes to maximise the expected information about which learning rule and rate the emitter runs (D-optimal / Chernoff-style). It stops with the bank's e-process, `H_0` stays active, and identification time is reported against a passive baseline that Proposition 5 predicts will fail.

**Feasibility**:
- Data: simulated; `fhew/learners.py`, `fhew/probe.py` and the evasion/RL hoppers already exist.
- Compute: CPU, hours.
- Novelty: the strongest available. It differs from Salmon 2001 and the econometrics line (passive), Krishnamurthy 2020 (utility, not learning rule; radar), Fan 2024 (policy imitation, no rule identity) and Chen 2025 (Stackelberg parameters, no detection channel, no `H_0`). Target venues: IEEE TSP, TIFS, TAES.
- Timeline: 3–4 weeks.

**Potential Weaknesses**: Proposition 5 is elementary for Hedge; the general claim needs either a second learner family (EXP3's self-excitation is the contrast) or a generic Fisher-information statement. ε-greedy Q-learning collapses under a lossy sensor because the replay desynchronises. A masking learner (Pattanayak-style) can trade reward for unidentifiability. Exposure cost is modelled, not measured.

**Landing Plan**:
1. MVP: compare three probe policies on Hedge and EXP3 at a strong and a typical sensor: none, random, and maximum Var_{p_t}(L_t). Metric: hops to declare the rule at δ = 0.05.
2. Replace the variance heuristic with expected information gain over the learner bank, and add a cost term; compare it with the analytic V rule in `probe.py`.
3. Red-team: a learner that injects noise to mask its rate; report power against masking rate.
- Success Metrics: passive identification of Hedge's rate stays at chance (Proposition 5), and designed probing identifies it in fewer hops than random probing at equal probe budget, with `H_0` false-ID unchanged.
- Fallback Strategy: if designed probing adds little over random probing, keep the identifiability result plus the unified bank (oblivious + adaptive) as the contribution and report the probe as an ablation.

### Proposal 2: Calibrating a jammer that cannot hear what it jams (online CP with outcome-correlated censoring and sensor label noise)

**Description**: Formalise the look-through problem: the label is censored when the true hop falls in the jammed set, and otherwise observed with sensor noise ε(P_d, P_fa). Give an unbiased online calibrator that importance-weights the scheduled look-through slots and applies NR-OCP-style noise correction, with a long-run coverage/risk bound. Compare it with naive calibration, look-through-only calibration and NR-OCP.

**Feasibility**:
- Data: simulated; exp41 panel C already shows the bias.
- Compute: CPU, minutes.
- Novelty: online CP with semi-bandit feedback studies the mirror case. Combining outcome-correlated censoring with known label noise and a deliberate look-through schedule was not found. Target venues: an ML venue (AISTATS / UAI, or a distribution-free UQ workshop) or IEEE TMLCN.
- Timeline: 3 weeks.

**Potential Weaknesses**: The importance-weighted estimator's variance grows as the look-through rate falls, so the bound will trade coverage error against look-through cost. The result depends on a known blanking schedule. Reviewers will ask how it differs from label-efficient prediction, so cite and position against Cesa-Bianchi et al.

**Landing Plan**:
1. State the feedback model and prove an ACI-style bound for the importance-weighted update with look-through rate r, using the Azuma step already in Remark 1.
2. Re-run exp41 C with r ∈ {0.05, 0.1, 0.2, 0.5} and ε ∈ {strong, typical, contested}; add NR-OCP as a baseline.
3. Show the downstream effect: tones spent and denial at matched true risk.
- Success Metrics: believed loss within the bound of true loss for every r; tone spend close to the unblanked oracle.
- Fallback Strategy: if the theory is thin, publish the bias and the look-through fix as a short EW paper section with NR-OCP and semi-bandit CP as related work.

### Proposal 3: The DL/RL version, done honestly (an amortized neural bank plus a belief-state RL controller)

**Description**: Train a sequence network on the simulator to output the bank's posterior over generator families and the next-channel predictive (amortized inference). Calibrate its outputs online with ACI, and keep the exact bank as a fallback when the network's misspecification score fires. On top, train an RL controller (PPO) whose state is the posterior, κ and dwell, and whose actions are probe / tone allocation. The analytic rules are the baselines it must beat. This gives a genuine "ML/DL/RL model" while keeping the guarantees.

**Feasibility**:
- Data: unlimited simulation from the generator library; RFUAV-calibrated ranges.
- Compute: one GPU-day for the surrogate (or numpy at small M); CPU for PPO at M = 16.
- Novelty: medium. Amortized model comparison and belief-state RL exist (Radev 2021; Zintgraf 2020 VariBAD), and applying them to FH generator identification is new. The interesting result is *where amortization fails*: held-out generators, where your exp30 already predicts it will. Target venues: IEEE TCCN / TMLCN.
- Timeline: 6–8 weeks.

**Potential Weaknesses**: exp30 shows neural experts do not generalise to held-out generators, and Tao et al. need large-scale pretraining, so the surrogate will likely match the bank only in-library. The RL controller may not beat the analytic rule, as the bandit probe in exp32 and the MLP allocator in exp31 did not. Speed is the main payoff, and it must be demonstrated against the 40–90 ms per-hop tracker cost.

**Landing Plan**:
1. Amortize the identification bank only (family posterior at M = 16); measure accuracy and calibration versus the exact bank in-library and held-out, plus latency.
2. Add the misspecification gate (fall back to the exact bank when the surrogate's predictive deviates).
3. Train the belief-state PPO allocator; compare it with the knapsack + CDT on denial at matched tone budget.
- Success Metrics: ≥10× faster per hop at ≤2 % accuracy loss in-library; a correct fallback on held-out generators.
- Fallback Strategy: report the surrogate as a fast in-library front end and present the negative held-out result as further evidence for the model-based core.

---

## What you can claim (ranked), and how to word it

Use "to our knowledge" throughout and cite the precedent named in each item.

**Tier 1: the claims to lead with.**
1. **One detection-level likelihood across a heterogeneous generator bank, oblivious *and adaptive*, with a generative none-of-the-above class.** *Wording:* "To our knowledge, OTS is the first passive FH analysis system that scores generator algorithms (shift-register, congruential, weak-seed, chaotic, Markov), cryptanalytic recovery experts *and online-learning emitters* through one `(P_d, P_fa)` detection-level likelihood with an explicit none-of-the-above class. Like multiple-model estimation [Magill; Blom & Bar-Shalom] and PRI-modulation recognition [Mahdavi; Dadgarnia], it scores a bank of hypotheses, but its hypotheses are generating algorithms, and the same posterior drives identification, prediction and response." Evidence: exp7, exp13, exp22, exp37, exp39.
2. **Learning-rule identification of an adaptive emitter, with identifiability by excitation.** *Wording:* "We identify which online-learning algorithm an adaptive emitter runs, and its rate, from the passive stream by replaying candidate learners from the jammer's own power log. We show the rate is identifiable iff the jamming is persistently exciting, which explains why passive estimation of learning rules fails [Salmon 2001] and makes probing an input-design problem." Evidence: exp39, Proposition 5, exp32.
3. **A training-free, online, identifying predictor that degrades to chance on keyed generators.** *Wording:* "requires no offline training data, unlike learned FH predictors [Li; Zhu; Thiele; Li 2026], and keeps predicting new rules that fall inside its searched families." Say plainly that hidden-state generators stay at chance, and compare against PPM-C honestly (the gap there is not significant).
4. **Switch-anchored change-point tracking of the generating algorithm.** Cite Bao et al. 2023 and IMM; the anchoring and joint detect-date-identify-predict posterior are the claim.

**Tier 2: analysis contributions (state them as results, not as "first").**
5. **Theorem 2**: the textbook Fixed-Share bound is not licensed under detection-level feedback (it fails on up to 47 % of episodes), and the corrected erasure-stream bound holds on all.
6. **Proposition 1 + Corollary 1**: the coverage→denial transfer, and *when it breaks* (adversaries that hide uncovered hops). Cite Kiyani et al. 2025 and CDT as the decision-theoretic frame.
7. **Proposition 4 + exp21**: a sensor-contracted identification converse, and a measured 6.6–8.6× price for learning the hopper's law online. This number is more interesting than the bound.
8. **The look-through calibration bias** (believed 0.42 vs true 0.08) and its unbiased fix.

**Tier 3: demonstrated uses and evaluation (claim as results, not novelty).** The knapsack/CDT allocation with saturation reporting; the PSRO exploitability lower bound of a modular pipeline (no PSRO in FH/radar found); evasion, deception and sorting; the negative DL/RL results.

## What else you can claim (built but not yet in either paper draft)

| Not yet claimed | Where | Why it is worth adding | Cheap step to make it stronger |
|---|---|---|---|
| Learning-rule identification + Proposition 5 | exp39, `docs/theory.md` | The most novel item in the repo (Tier 1 #2) | Run Proposal 1 step 1 (designed vs random vs no probing) |
| Unification: oblivious + adaptive emitters in one bank | exp39 confusion matrix | Turns "a bank of generators" into "a bank of emitter behaviours", a stronger headline | Show the full confusion matrix including learners in the paper |
| Theorem 2 as an explicit contribution | exp35 B | Already proved and checked; currently only one clause in the abstract | Give the 47 % textbook-failure number in the contributions list |
| Look-through bias | exp41 C | Small, clean, and not found in the CP literature | Add NR-OCP and semi-bandit CP as related work; vary look-through rate |
| Price of online learning (6.6–8.6×) | exp21 | Quantifies what the bank pays versus an oracle; reviewers like this | Also report it at M = 64 from exp36 |
| Negative results: end-to-end DL/RL fail off-library | exp23, exp29, exp30 | Answers "why not just train a network?" with hygiene (the contamination fix) | One table: bank vs LSTM vs Mamba-2 vs RL jammer on held-out generators and LFSR |
| PSRO exploitability lower bound | exp28 | Still unoccupied in FH/radar | More seeds and iterations; call it an "empirical exploitability lower bound" |

## What to drop, narrow or fix

- **The FHBP draft (`ots_conference_paper_1.tex`) still says "Hops-to-identify is within 1.3–2.7× an information-theoretic lower bound" (lines 65 and 641).** `docs/theory.md` withdrew this: 1.4–2.1× belongs to the oracle SPRT, and the bank needs 9–16× Lai's bound. Replace it with the corrected numbers, as the main draft already does.
- **"…report it as such instead of forcing a match, which is not available in literature" (FHBP draft, line 83).** False as worded: Gutman 1989, Strickland 2023 (out-of-library decision) and Apfeld et al. 2021 (unknown-emitter detection) exist. Say instead that no FH predictor *abstains on cryptographic generators through a generative `H_0` justified by PRF indistinguishability*.
- **"This eliminates the need for prior training that is required by ML/DL models" (FHBP draft, line 96).** This implies the system is not ML, which hurts at ML-leaning venues and is inaccurate (it learns online). Say: "It needs no offline training data; it learns online from the stream."
- **Remark 1 / label-noise debiasing as a contribution.** Cite Xi et al. 2025 (NR-OCP) and Natarajan et al. 2013, and present it as an application with a sensor-derived noise rate.
- **The inverse game (exp40) as a contribution.** Move it to the thesis or an appendix and cite Mallick et al. 2026, Liao et al. 2025 and McKelvey & Palfrey 1995.
- **DtACI / SAOCP superiority (exp41 A).** Not a finding of yours; Bhatnagar et al. 2023 show it.
- **Theorem 3 as a contribution.** Keep it as the stated predictability boundary and cite Goldreich et al. 1986 and Blum & Micali 1984.
- **"Beats external predictors on new algorithms."** Restrict this to the identification-only bank and the LSTM; PPM-C is statistically tied.
- **Add these all-time citations:** Magill 1965, Blom & Bar-Shalom 1988 (C1, C3); Mahdavi 2010 and one recent PRI paper (C1); Bao et al. 2023 (C3); Salmon 2001, Camerer & Ho 1999 (C12); Kiyani et al. 2025 (C4); Xi et al. 2025, Natarajan et al. 2013 (C5); Helmbold et al. 2000, Ge et al. 2024 (C7); Jeon et al. 2025 (C18); Spill & Bittau 2007 (application lineage); Torrieri 1989 (follower jamming).

---

## Can the proposed model be an ML/DL/RL model?

**Short answer: it already is an ML model. It is not, and should not be rebranded as, a deep-learning model. RL fits the decision layer and the adversary evaluation, not the core.**

1. **It is machine learning.** OTS learns from data online and has no offline training phase. Each core piece is an ML method in the standard taxonomy:
   - prediction with expert advice (Fixed-Share);
   - Bayesian model selection and averaging (the bank posterior, `H_0`);
   - Bayesian change-point detection (BOCPD);
   - conformal prediction and online risk control (ACI, CDT);
   - program induction (rule search);
   - maximum-likelihood inverse estimation (the learner replay, the QRE MLE).

   "Training-free" means no offline training data. It does not mean no learning. An ML reviewer will read the system as **model-based (Bayesian / online) machine learning**, the category Shlezinger et al. (Proc. IEEE 2023) call model-based ML: domain structure plus learning from limited data.
2. **It already contains DL and RL components**, used as experts, baselines and adversaries:
   - GRU, Transformer and Mamba-2 next-hop experts inside the Fixed-Share mixture (exp30);
   - a GAT emitter sorter (exp34);
   - an MLP allocator head (exp31);
   - PPO, CVaR-PPO and DQN hoppers and jammers (exp29, exp33);
   - a contextual-bandit probe (exp32);
   - PSRO, a multi-agent RL method (exp28).

   So "a hybrid model-based system with deep and reinforcement-learning modules" is an accurate description today.
3. **Your own evidence argues against making the core a deep network.**
   - The LSTM trained on the bank's families falls to 0.09 on held-out generators (exp23).
   - Neural experts reach only 0.19 / 0.06 / 0.39 on held-out families and 0.18 on an LFSR, against 1.00 for the algebraic expert (exp30).
   - The end-to-end RL jammer memorises its training key: 0.12 held-out vs 0.65 for the pipeline, and 0.14 vs 0.82 on an LFSR (exp29).
   - Sunil et al. (FUSION 2026) report the same pattern elsewhere: a model-based classifier beats an LSTM when the model class is right.

   An end-to-end DL model would also lose the anytime-valid stopping, the `H_0` safety and the coverage guarantees, which are what distinguish the work.
4. **Where DL or RL can legitimately be added (if a venue or supervisor wants it):**
   - *DL, amortized inference (Proposal 3):* a network trained on the simulator approximates the bank posterior for speed, calibrated online by ACI, with the exact bank as a fallback (Radev et al. 2021; SPRT-TANDEM). This is the one place DL adds something the bank lacks: latency.
   - *DL, neural experts:* already done; keep them as one expert in the mixture and report honestly that they help log-loss on some families but not accuracy in the full mixture.
   - *RL, belief-state control:* the posterior, κ and dwell form a sufficient belief state. A PPO or bandit controller over that state for probing and allocation is standard belief-state / Bayes-adaptive RL (cf. VariBAD, Zintgraf et al. 2020), with your analytic rules as baselines. Present it as "model-based perception, learned control".
   - *Multi-agent RL evaluation:* PSRO is already your adversarial test.
5. **Suggested wording for the paper:** "OTS is a model-based online-learning system: a Bayesian mixture of generator experts with conformal calibration, requiring no offline training data. Deep and reinforcement-learning models enter as experts, adversaries and baselines; on held-out generators they do not match the model-based core." Good venue fits for this framing are IEEE Transactions on Machine Learning in Communications and Networking (TMLCN), TSP, TIFS and TAES. A DL-flavoured follow-up (Proposal 3) fits TCCN or TMLCN.

---

## References

See `references.bib` in this directory. The skill's BibTeX fetcher could not run (the installed `pybtex` lacks `pybtex.latexenc`), and Semantic Scholar rate-limited the search script. Entries were therefore written by hand from Consensus/Semantic Scholar metadata, arXiv records and publisher pages; fields not confirmed were left out rather than guessed. `papers_raw.json` holds every retrieved record (252), and `search_log.json` holds every query.

---

**Generated**: 2026-12-07 15:29:22 UTC | **Tool**: literature-survey skill v1.0

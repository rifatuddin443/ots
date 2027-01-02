# A4: Prior-art and novelty search for Paper A (CaM)

Date: 2027-01-02. Scope: `docs/theory.md` Prop. 10, Thms 11-13, Prop. 14 and the Paper A plan.
Sources searched: alphaXiv (full text of the closest papers read), OpenAlex, Crossref,
IEEE Xplore (served through OpenAlex) and Consensus. I checked every entry below for title,
authors, year and identifier against OpenAlex or Crossref, or read it in full text on alphaXiv.
The Google Scholar MCP failed to connect and the arXiv API was blocked by the proxy, so I
checked arXiv IDs through their OpenAlex DOIs (10.48550/arXiv.*). Grey and defence EW
literature (textbooks, classified reports) was not reachable and is **not covered**.

---

## 1. Verdict: the claim stands, but it must be narrowed

No paper found does what Paper A does: an online coverage guarantee on the full stream
when the clean label is hidden exactly on covered slots, identified through a known
detection sensor, against an adaptive emitter, with estimator lower bounds and a set-size
converse. **But three parts of the claim, as the plan words them, are now pre-empted or
too broad:**

1. **The mechanism is not new. Running ACI on an unbiased surrogate of the miss bit built
   from a known corruption channel is published work.**
   - Xi et al. (NeurIPS 2025) debias the pinball gradient under uniform label noise with a
     known rate and prove O(T^-1/2) coverage for ACI.
   - Wang, Zecchin and Simeone (arXiv 2605.20515, 2026) let the miss bit itself arrive
     through a flip channel and compensate using the flip probability.
   - Qiao et al. (NeurIPS 2026, "PW-OCP/DR-OCP") replace the error indicator in the ACI
     recursion with an IPW or DR unbiased estimate. They prove high-probability coverage
     and a minimax lower bound on the coverage rate.

   Under binary blanking, CaM is exactly a Natarajan-style (2013) unbiased estimator of a
   binary quantity seen through a known, slot-dependent asymmetric channel. Paper A must
   present CaM as **a new identification result for a physically censored channel**
   (Prop. 10 (i)-(ii): what is and is not unbiasedly estimable, with zero-information
   channels Z_t). It must not present it as a new way to drive ACI.
2. **"First online guarantee on the full stream when deployed predictions give no clean
   feedback" is pre-empted in spirit** by Skalse et al. (arXiv 2608.07139, 2026). In their
   setting a deployed prediction returns nothing, and labels come only from separate query
   rounds, which are the analogue of look-through. They prove expected full-stream
   coverage β − O(T^-1/3) against an oblivious adversary. Paper A's differences are real:
   information is extracted from the deployed slots themselves through the sensor, the
   adversary is adaptive, and the bounds are O(T^-1/2), high-probability and anytime-valid.
   These differences must be stated, not implied.
3. **"Outcome-dependent (MNAR) censoring in conformal prediction" is not new in batch
   settings.**
   - Sesia and Svetnik (arXiv 2607.20736, 2026) do split conformal with outcomes clipped at
     known thresholds. There, censoring depends on Y and not on X.
   - Liu, de Paula and Tamer (arXiv 2501.10117, 2025) handle interval outcomes.

   The novelty must be stated as *online/adaptive* and *identified through a known sensor
   model*.

**What survives as new (no counter-example found):**
- (a) The hidden-on-success model for a self-blinding jammer, in which the observation
  propensity is P_d·1[c_t ∉ S_t]. Positivity fails on every covered slot, so IPW/DR
  (PW-OCP, DR-OCP, Mirror-OCP) is inapplicable by construction. This is a stronger and
  cleaner statement than "MNAR".
- (b) The identifiability characterisation (Prop. 10) and the design constraint it implies
  for look-through gating.
- (c) Full-stream coverage against an arbitrarily adaptive emitter, deterministic in ê and
  anytime-valid in the true miss rate, with a variance-adaptive Bennett-mixture CS whose
  per-slot variance comes from the sensor model.
- (d) HCR and Fisher floors scaling as 1/Δ², with CaM exact on hit slots and within 2x
  overall. This is a per-slot estimator bound, not a minimax coverage-rate bound; Qiao et
  al. own the latter for IPW.
- (e) The minimax tone-spend converse (Thm 13). Its lemma is a standard entropy/Fano-type
  list-size bound; the *application* is new.
- (f) The sensor-box corner design (Prop. 14) and the P_fa-versus-P_d price.
- (g) No jamming, EW or spectrum paper uses conformal or online coverage control for the
  jammer's own feedback. EW work on look-through is hardware-oriented: STAR/DRFM jammers,
  time-sharing jammers, full-duplex jamceivers.

**Correction to the plan's related-work line.** The plan describes semi-bandit feedback as
having the "opposite sign". That is misleading. In semi-bandit OCP (Ge et al.; Yang et al.)
the miss indicator is **always observed**, and only the label is withheld on misses. In
Paper A the miss indicator itself is unobserved: silence is consistent with a hit *or* a
missed detection. That, not the sign, is the key difference.

---

## 2. Relevant papers

Threat levels:
- **D** = direct threat: cite in the introduction and differentiate explicitly.
- **M** = must cite.
- **C** = context.

### 2a. Online conformal with partial, noisy or absent feedback

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 1 | H. Xi, K. Liu, H. Zeng, W. Sun, H. Wei, "Exploring the Noise Robustness of Online Conformal Prediction," NeurIPS 2025 | arXiv 2501.18363 | Uniform label noise with known rate ε. A "robust pinball loss" gives an unbiased clean-gradient estimate. ACI/SAOCP get O(T^-1/2) empirical and expected coverage error (Azuma). | **D** | "Xi et al. debias ACI when every label is observed through a known uniform-noise channel. In our setting the label is *absent* on every covered slot, the channel depends on the committed set and power, and some functions of the label are provably not identifiable (Prop. 10 (i))." |
| 2 | B. Wang, M. Zecchin, O. Simeone, "Online Conformal Prediction with Corrupted Feedback," 2026 | arXiv 2605.20515 | The miss indicator reaches the learner through arbitrary or stochastic flips. Filtering (F-ROCP) and active compensation (AC-ROCP) use a known or KT-estimated flip rate p, with a training phase. | **D** | "Wang et al. model a corrupted miss bit with flips independent of coverage. Here the 'corruption' is the jammer's own blanking, so the observation law depends on whether the hop was covered, and CaM inverts this known sensor map slot by slot without a training phase and against an adaptive emitter." |
| 3 | X. Qiao, Y. Lin, K. Ji, X. Wang, T. Yao, "Counterfactual Online Conformal Prediction Under Adaptive Logging," NeurIPS 2026 | arXiv 2609.30811 | PW-OCP and DR-OCP put an IPW/DR unbiased miscoverage estimate into the ACI recursion under no-unmeasured-confounding and positivity π ≥ π_min. High-probability bounds, a minimax coverage-rate lower bound in T·π_min, and an impossibility result for logged-quantile calibration. | **D** | "PW/DR-OCP require the observation propensity to be bounded away from zero and independent of the outcome given history. Under self-blanking the propensity is P_d·1[c_t ∉ S_t], zero on every covered slot, so no reweighting applies. CaM replaces reweighting by measurement." |
| 4 | J. Skalse, E. Pona, O. Simeone, N. Paoletti, "Online Conformal Prediction Beyond Feedback," 2026 | arXiv 2608.07139 | Each round is either predict (no observation) or query (label revealed). Partial-monitoring or label-efficient forecaster. Expected coverage β − O(T^-1/3) at query rate T^-1/3, oblivious adversary. | **D** | "OCPQ learns only from query rounds, our look-through arm. CaM also extracts an unbiased miss measurement from every deployed slot through the sensor, which gives O(T^-1/2) anytime-valid coverage against an adaptive emitter." |
| 5 | H. Ge, H. Bastani, O. Bastani, "Stochastic Online Conformal Prediction with Semi-Bandit Feedback," ICML 2025, PMLR 267:18954-18965 | arXiv 2405.13268 | Label revealed only if it lies in the set. i.i.d. data. | M | "In semi-bandit feedback the miss bit is always observed; here it is not." |
| 6 | J. Yang, K. Kim, S. Park, "Online Conformal Prediction with Adversarial Semi-bandit Feedback via Regret Minimization," ICLR 2026 | arXiv 2604.17984 | Semi-bandit feedback, adaptive adversary, EXP3.P-based learner, regret-to-coverage lemma. | M | Same as #5. Also cite it as the adaptive-adversary precedent for coverage under partial feedback. |
| 7 | Z. Wang, X. Qiao, "Efficient Online Set-valued Classification with Bandit Feedback," 2024 | arXiv 2405.04393 | Bandit feedback 1[y = ŷ]. i.i.d. | C | Different feedback model. |
| 8 | Z. Wang, X. Qiao, "Generalized Prediction Set with Bandit Feedback" | arXiv 2611.20387 (OpenAlex dates it 2025) | Set-valued prediction with bandit feedback. | C | Same as #7. Read at abstract level only. |
| 9 | M. Lee, Y. Jung, S. Park, "Online Conformal Abstention Under Adversarial Bandit Feedback," 2025 | arXiv 2506.14067 | Abstention or factuality control with adversarial bandit feedback. | C | Bandit feedback on the chosen action, not sensor-identified censoring. |
| 10 | B. Wang, M. Zecchin, O. Simeone, "Mirror Online Conformal Prediction With Intermittent Feedback," IEEE Signal Process. Lett., vol. 32, pp. 2888-2892, 2025 | arXiv 2503.10345 | Miscoverage feedback arrives with exogenous probability p_t; weighted mirror descent. | M | "Intermittency there is exogenous; here it is caused by coverage itself." |
| 11 | M. Zhao, R. Simmons, H. Admoni, A. Ramdas, A. Bajcsy, "Conformalized Interactive Imitation Learning: Handling Expert Shift and Intermittent Feedback," 2025 | arXiv 2410.08852 | Intermittent miscoverage feedback plus active queries in OCP. | C | Exogenous intermittency. |
| 12 | S. Gollapudi, K. Kollias, K. Munagala, A. Sinop, "Efficient Online Conformal Selection with Limited Feedback," 2026 | arXiv 2605.14953 | Online conformal selection with limited feedback. Abstract only. | C | Not a censoring model. |
| 13 | D. Tu, K. Giesecke, "Online Conformal Prediction for Non-Exchangeable Panel Data," 2026 | arXiv 2605.17705 | Target feedback intermittent or absent; peer outcomes used as proxies. Abstract only. | C | Proxy-based, not sensor-identified. |
| 14 | B. Wang, O. Simeone, "Capacity-Constrained Delayed Feedback for Online Conformal Risk Control," 2026 | arXiv 2611.17059 | Delayed and limited feedback in OCRC. Abstract only. | C | Delay, not censoring. |

### 2b. ACI and online conformal foundations

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 15 | I. Gibbs, E. Candès, "Adaptive Conformal Inference Under Distribution Shift," NeurIPS 2021 | arXiv 2106.00170 | ACI. | M | Base algorithm; Thm 11 (i) is its telescoping argument applied to ê. |
| 16 | I. Gibbs, E. Candès, "Conformal Inference for Online Prediction with Arbitrary Distribution Shifts," JMLR 25(162), 2024 | arXiv 2208.08401 | DtACI. | M | Base algorithm. |
| 17 | A. Bhatnagar, H. Wang, C. Xiong, Y. Bai, "Improved Online Conformal Prediction via Strongly Adaptive Online Learning," ICML 2023 | arXiv 2302.07869 | SAOCP. | M | CaM is compatible; its measurement can drive SAOCP. |
| 18 | A. N. Angelopoulos, E. Candès, R. Tibshirani, "Conformal PID Control for Time Series Prediction," NeurIPS 2023 | arXiv 2307.16895 | Conformal PID control. | M | Same as #17. |
| 19 | A. N. Angelopoulos, R. F. Barber, S. Bates, "Online Conformal Prediction with Decaying Step Sizes," ICML 2024 | arXiv 2402.01139 | Decaying step sizes. | C | Same as #17. |
| 20 | S. Feldman, L. Ringel, S. Bates, Y. Romano, "Achieving Risk Control in Online Learning Settings," TMLR 2023 | arXiv 2205.09095 | Rolling risk control. | C | Risk-control framing of Prop. 14. |
| 21 | R. Ramalingam, S. Kiyani, A. Roth, "The Relationship between No-Regret Learning and Online Conformal Prediction," 2025 | arXiv 2502.10947 | Regret versus coverage. | C | None needed. |
| 22 | A. N. Angelopoulos, M. I. Jordan, R. Tibshirani, "Gradient Equilibrium in Online Learning: Theory and Applications," JMLR 26(305), 2025 | arXiv 2501.08330 | Gradient-equilibrium view of ACI-type updates. | C | None needed. |

### 2c. Noisy, corrupted or weak labels in batch conformal, and loss correction

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 23 | N. Natarajan, I. Dhillon, P. Ravikumar, A. Tewari, "Learning with Noisy Labels," NeurIPS 26, pp. 1196-1204, 2013 | (no DOI) | Unbiased loss correction through a known class-conditional flip channel. | M | "CaM is the analogue of Natarajan's correction for the miss bit, with a slot-varying channel that can degenerate (Δ_j = 0)." |
| 24 | B.-S. Einbinder, S. Feldman, S. Bates, A. Angelopoulos, A. Gendler, Y. Romano, "Label Noise Robustness of Conformal Prediction," JMLR 25(328), 2024 | arXiv 2209.14295 | When noisy-label calibration stays valid. | M | Batch setting; labels always observed. |
| 25 | S. Feldman, S. Bates, Y. Romano, "Conformal Prediction with Corrupted Labels: Uncertain Imputation and Robust Re-weighting," 2025 | arXiv 2505.04733 | Noisy *or missing* labels; robust reweighting over an uncertainty set. | M | Batch setting and MAR-type reweighting. Closest batch analogue to Prop. 14's box. |
| 26 | M. Sesia, Y. X. R. Wang, X. Tong, "Adaptive Conformal Classification with Noisy Labels," JRSSB 87(3):796-815, 2025 | doi:10.1093/jrsssb/qkae114 | Noise-adaptive batch CP with a known or estimated transition. | M | Batch setting. |
| 27 | T. Bortolotti, Y. X. R. Wang, X. Tong, A. Menafoglio, S. Vantini, M. Sesia, "Noise-Adaptive Conformal Classification with Marginal Coverage," 2025 | arXiv 2501.18060 | Same line of work as #26. | C | Batch setting. |
| 28 | C. Penso, J. Goldberger, "A Conformal Prediction Score that is Robust to Label Noise," 2024 | arXiv 2405.02648 | Noise-robust score. | C | Batch setting. |
| 29 | C. Penso, J. Goldberger, E. Fetaya, "Conformal Prediction of Classifiers with Many Classes based on Noisy Labels," 2025 | arXiv 2501.12749 | Noisy-label CP with many classes. | C | Batch setting. |
| 30 | A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, T. Zrnic, "Prediction-powered inference," Science 382:669-674, 2023 | doi:10.1126/science.adi6000 | Unbiased rectified estimation from proxies plus a few labels. | C | The measure-then-correct philosophy; no labels are needed here. |

### 2d. Missing outcomes, censoring and MNAR in conformal and missing-data theory

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 31 | M. Sesia, V. Svetnik, "Conformal Prediction for Regression with Clipped Outcomes," 2026 | arXiv 2607.20736 | Split CP when Y is clipped at known thresholds: censoring depends on Y, not X. | **M (near-D for the "MNAR in conformal" wording)** | "Outcome-dependent censoring has been handled in batch CP by partial identification. We treat it online, against an adaptive emitter, and restore point identification of the miss bit through a known sensor." |
| 32 | W. Liu, Á. de Paula, E. Tamer, "Prediction Sets and Conformal Inference with Interval Outcomes," 2025 | arXiv 2501.10117 | Interval-censored outcomes. | C | Batch setting; partial identification. |
| 33 | E. Candès, L. Lei, Z. Ren, "Conformalized Survival Analysis," JRSSB 85(1):24-45, 2023 | doi:10.1093/jrsssb/qkac004 | Right censoring, conditionally independent of T given X. | M | "Survival CP assumes censoring ⟂ outcome given X; ours is censoring by the outcome." |
| 34 | Y. Gui, R. Hore, Z. Ren, R. F. Barber, "Conformalized Survival Analysis with Adaptive Cut-offs," Biometrika 111:459-477, 2024 | doi:10.1093/biomet/asad076 | Same as #33. | M | Same as #33. |
| 35 | M. Sesia, V. Svetnik, "Doubly Robust Conformalized Survival Analysis with Right-Censored Data," ICML 2025 | arXiv 2412.09729 | Doubly robust survival CP. | M | Same as #33; DR needs non-informative censoring. |
| 36 | M. Paul, A. K. Kuchibhotla, E. J. Tchetgen Tchetgen, "Multiply Robust Conformal Risk Control with Coarsened Data," 2025 | arXiv 2508.15489 | CRC with MAR-coarsened outcomes. | M | Requires coarsening at random. |
| 37 | W. Tang, H. Wang, X. Zhou, B. Jiang, L. Kong, "Conformal Inference for Missing Data under Multiple Robust Learning" | arXiv 2510.18149 | MAR outcomes. OpenAlex year is inconsistent, so cite the arXiv ID. | C | MAR only. |
| 38 | M. Zaffran, A. Dieuleveut, J. Josse, Y. Romano, "Conformal Prediction with Missing Values," ICML 2023 | arXiv 2306.02732 | Missing covariates. | C | Covariates, not labels. |
| 39 | J. Fan, J. Park, N. Brunel, "Mask-Conditional Conformal Prediction: Valid Uncertainty For All Missing Data Mechanisms," 2025 | arXiv 2512.14221 | Missing covariates under any mechanism. | C | Covariates, not labels. |
| 40 | K. Mohan, J. Pearl, "Graphical Models for Processing Missing Data," JASA 116:1023-1037, 2021 | doi:10.1080/01621459.2021.1874961 | Self-masking MNAR is in general non-identifiable. | M | "Our mechanism is self-masking MNAR. Identification comes from a known measurement channel, not from the missingness graph." |
| 41 | H. Lakkaraju et al., "The Selective Labels Problem," KDD 2017 | doi:10.1145/3097983.3098066 | Outcomes observed only under some decisions. | C | Decision-dependent observation. |
| 42 | D. Helmbold, N. Littlestone, P. Long, "Apple Tasting," Inf. Comput. 161:85-139, 2000 | doi:10.1006/inco.2000.2870 | Label seen only when predicting 1. | M | "The classical one-sided-feedback model. Here the jammer sees even the miss event only through a noisy sensor." |
| 43 | N. Cesa-Bianchi, G. Lugosi, G. Stoltz, "Minimizing Regret With Label Efficient Prediction," IEEE TIT 51(6):2152-2162, 2005 | doi:10.1109/TIT.2005.847729 | Label-efficient prediction; the basis of OCPQ. | C | The look-through arm. |

### 2e. Confidence sequences, concentration and estimation bounds

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 44 | S. Howard, A. Ramdas, J. McAuliffe, J. Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences," Ann. Stat. 49(2):1055-1080, 2021 | doi:10.1214/20-AOS1991 | Mixture supermartingales and Bennett/ψ boundaries. | M | Thm 11 (ii) is an instance; cite, do not claim. |
| 45 | I. Waudby-Smith, A. Ramdas, "Estimating means of bounded random variables by betting," JRSSB 86:1-27, 2024 | doi:10.1093/jrsssb/qkad009 | Betting confidence sequences. | C | Possible tighter CS. |
| 46 | I. Waudby-Smith, L. Wu, A. Ramdas, N. Karampatziakis, P. Mineiro, "Anytime-valid off-policy inference for contextual bandits," 2024 | arXiv 2210.10768 | IPW confidence sequences under adaptive logging. | M | Needs positivity, like #3. |
| 47 | D. Freedman, "On Tail Probabilities for Martingales," Ann. Probab. 3(1):100-118, 1975 | doi:10.1214/aop/1176996452 | Freedman inequality. | C | None needed. |
| 48 | D. G. Chapman, H. Robbins, "Minimum Variance Estimation Without Regularity Assumptions," Ann. Math. Stat. 22:581-586, 1951 | doi:10.1214/aoms/1177729548 | HCR bound. | M | Thm 12 tool. |
| 49 | J. M. Hammersley, "On Estimating Restricted Parameters," JRSSB 12:192-229, 1950 | doi:10.1111/j.2517-6161.1950.tb00056.x | HCR bound. | M | Thm 12 tool. |
| 50 | E. Arıkan, "An inequality on guessing and its application to sequential decoding," IEEE TIT 42(1):99-105, 1996 | doi:10.1109/18.481781 | Entropy lower bounds on guessing and list effort. | M | "Thm 13's lemma is a Fano/guessing-type bound. Our contribution is the minimax converse for set-valued jamming against any adaptive jammer." |

### 2f. Jamming, electronic warfare and look-through

| # | Citation | ID | What it does | Threat | Differentiation sentence for Paper A |
|---|---|---|---|---|---|
| 51 | S. Amuru, C. Tekin, M. van der Schaar, R. M. Buehrer, "Jamming Bandits—A Novel Learning Method for Optimal Jamming," IEEE TWC 15:2792-2808, 2016 | doi:10.1109/TWC.2015.2510643 | Bandit learning for a jammer with effectiveness feedback. | M | "Learns a jamming policy from reward feedback; gives no coverage guarantee and no model of self-blinding." |
| 52 | Z. Zhang, J. S. Liu, L. Shi, J. Ma, Z. Lin, H. Fang, "Temporal optimization of a transmit/receive time-sharing jammer through reinforcement learning," Digital Signal Processing 184:106388, 2026 | doi:10.1016/j.dsp.2026.106388 | RL for the look-through (transmit/receive) time split. Abstract not available. | M | "Schedules look-through; we show when look-through is needed at all (Prop. 10) and certify coverage without it." |
| 53 | J. Marin, M. Bernhardt, T. Riihonen, "Full-Duplex Constant-Envelope Jamceiver and Self-Interference Suppression by Highpass Filter," IEEE JSAC 41(9):2937-2950, 2023 | doi:10.1109/JSAC.2023.3287615 | Full-duplex jammer-receiver hardware. | C | The hardware route to Δ_j > 0 (partial desensitisation). |
| 54 | H. Fu, W. Pan, W. Guo, Y. Shen, H. Zhao, S. Shao, "Testbed for Jamming Performance in STAR DRFM Jammer," ICCCS 2025 | doi:10.1109/ICCCS65393.2025.11069624 | Self-interference limits STAR jammer detection. | C | Motivates the self-interference sensor map. |
| 55 | Y. Chen, X. Zhou, "Model-Adaptive and Risk-Constrained Frequency Hopping Against Predictive Jammers," 2026 | arXiv 2609.06514 | Defender-side risk-constrained adaptive frequency hopping against predictive jammers. Abstract only. | C | Defender side; complementary. |
| 56 | H. Pirayesh, H. Zeng, "Jamming Attacks and Anti-Jamming Strategies in Wireless Networks: A Comprehensive Survey," IEEE COMST, 2022 | found via Consensus; DOI not checked | Survey. | C | Background. Check the DOI before citing. |

Read in full text or sections but not listed: "Conformal Prediction under Partial Verification"
(arXiv 2610.10829; batch, verification cost) and "Conformal Inference for Latent Variables"
(arXiv 2608.03607; batch, e-values). Neither threatens Paper A.

---

## 3. Recommended wording changes

**Thesis sentence.** Replace "gives the first online coverage guarantee on the full stream
under this censoring" with:

> "… gives an online coverage guarantee on the full stream under hidden-on-success
> censoring, where the observation propensity is zero on every covered slot and IPW/DR
> calibration is inapplicable. The guarantee holds against an arbitrarily adaptive emitter
> and is anytime-valid in the true miss rate."

Keep "first" only with this qualifier: "to our knowledge, the first for feedback censored by
the learner's own success and identified through a known sensor".

**Contributions list:**

1. **The censoring model.** Write: "Hidden-on-success (self-masking MNAR) feedback: the
   probability of observing the label is P_d·1[c_t ∉ S_t]. Positivity fails on every
   covered slot, so the IPW/DR online calibrators [Qiao et al. 2026; Wang et al. 2025]
   cannot be applied. Unlike semi-bandit feedback [Ge et al. 2025; Yang et al. 2026], the
   miss indicator itself is unobserved. Unlike survival and clipped-outcome conformal
   [Candès et al. 2023; Sesia and Svetnik 2026], the setting is online and adaptive."
2. **CaM.** Write "an identification result", not "a new estimator". State Prop. 10 (i)
   (non-identifiability on Z_t) first. Then say CaM generalises the known-channel
   corrections [Natarajan et al. 2013; Xi et al. 2025; Wang et al. 2026] to a set- and
   power-dependent channel that can degenerate.
3. **Coverage guarantee.** Say "ACI driven by the CaM measurement" and credit the
   telescoping argument [Gibbs and Candès 2021] and the mixture-supermartingale CS
   [Howard et al. 2021]. The new parts are: an adaptive emitter, a per-slot variance proxy
   v_t computed from the sensor map, and anytime validity in the *true* miss rate. Contrast
   with O(T^-1/3) expected coverage, oblivious adversary [Skalse et al. 2026] and with
   Wang et al.'s training phase.
4. **Optimality.** Say "estimator lower bounds (HCR, Fisher)". Do not say "matching lower
   bound" without this qualifier, to avoid confusion with the minimax coverage-rate bounds
   of Qiao et al.
5. **Tone spend.** Write "a minimax converse obtained from an entropy list-size bound
   [cf. Arıkan 1996]". Claim the application, not the inequality.
6. **Robustness.** No change. Cite Feldman, Bates and Romano (2025) as the batch analogue
   of robustness over an uncertainty set.
7. **Related-work section.** Drop "semi-bandit (opposite sign)" and replace it with the
   sentence in item 1. Add a paragraph titled "Online conformal prediction with corrupted
   or absent feedback" covering #1-#4 and #10. This is now the paragraph reviewers will
   check first.

**Experiments (supports A2 in the plan).** Add two baselines:
- Wang et al. AC-ROCP with a flip rate matched to (P_d, P_fa). It fails because the flip
  rate depends on coverage.
- OCPQ-style query-only calibration, as the look-through arm with an O(T^-1/3) schedule.

These two show the differentiation numerically.

---

## 4. BibTeX (verified entries only)

```bibtex
@inproceedings{xi2025noise,
  title={Exploring the Noise Robustness of Online Conformal Prediction},
  author={Xi, Huajun and Liu, Kangdao and Zeng, Hao and Sun, Wenguang and Wei, Hongxin},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  eprint={2501.18363}, archivePrefix={arXiv}
}
@misc{wang2026corrupted,
  title={Online Conformal Prediction with Corrupted Feedback},
  author={Wang, Bowen and Zecchin, Matteo and Simeone, Osvaldo},
  year={2026}, eprint={2605.20515}, archivePrefix={arXiv}
}
@inproceedings{qiao2026counterfactual,
  title={Counterfactual Online Conformal Prediction Under Adaptive Logging},
  author={Qiao, Xinyu and Lin, Yichen and Ji, Kaihong and Wang, Xue and Yao, Tao},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}, eprint={2609.30811}, archivePrefix={arXiv}
}
@misc{skalse2026beyond,
  title={Online Conformal Prediction Beyond Feedback},
  author={Skalse, Joar and Pona, Edoardo and Simeone, Osvaldo and Paoletti, Nicola},
  year={2026}, eprint={2608.07139}, archivePrefix={arXiv}
}
@inproceedings{ge2025semibandit,
  title={Stochastic Online Conformal Prediction with Semi-Bandit Feedback},
  author={Ge, Haosen and Bastani, Hamsa and Bastani, Osbert},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  series={PMLR}, volume={267}, pages={18954--18965}, year={2025},
  eprint={2405.13268}, archivePrefix={arXiv}
}
@inproceedings{yang2026adversarial,
  title={Online Conformal Prediction with Adversarial Semi-bandit Feedback via Regret Minimization},
  author={Yang, Junyoung and Kim, Kyungmin and Park, Sangdon},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}, eprint={2604.17984}, archivePrefix={arXiv}
}
@article{wang2025mirror,
  title={Mirror Online Conformal Prediction With Intermittent Feedback},
  author={Wang, Bowen and Zecchin, Matteo and Simeone, Osvaldo},
  journal={IEEE Signal Processing Letters}, volume={32}, pages={2888--2892}, year={2025},
  eprint={2503.10345}, archivePrefix={arXiv}
}
@misc{zhao2025ciil,
  title={Conformalized Interactive Imitation Learning: Handling Expert Shift and Intermittent Feedback},
  author={Zhao, Michelle and Simmons, Reid and Admoni, Henny and Ramdas, Aaditya and Bajcsy, Andrea},
  year={2025}, eprint={2410.08852}, archivePrefix={arXiv}
}
@misc{wang2024bandit,
  title={Efficient Online Set-valued Classification with Bandit Feedback},
  author={Wang, Zhou and Qiao, Xingye},
  year={2024}, eprint={2405.04393}, archivePrefix={arXiv}
}
@inproceedings{gibbs2021aci,
  title={Adaptive Conformal Inference Under Distribution Shift},
  author={Gibbs, Isaac and Cand{\`e}s, Emmanuel},
  booktitle={Advances in Neural Information Processing Systems}, volume={34}, pages={1660--1672}, year={2021}
}
@article{gibbs2024dtaci,
  title={Conformal Inference for Online Prediction with Arbitrary Distribution Shifts},
  author={Gibbs, Isaac and Cand{\`e}s, Emmanuel J.},
  journal={Journal of Machine Learning Research}, volume={25}, number={162}, pages={1--36}, year={2024}
}
@inproceedings{bhatnagar2023saocp,
  title={Improved Online Conformal Prediction via Strongly Adaptive Online Learning},
  author={Bhatnagar, Aadyot and Wang, Huan and Xiong, Caiming and Bai, Yu},
  booktitle={International Conference on Machine Learning (ICML)}, year={2023}
}
@inproceedings{angelopoulos2023pid,
  title={Conformal {PID} Control for Time Series Prediction},
  author={Angelopoulos, Anastasios N. and Cand{\`e}s, Emmanuel J. and Tibshirani, Ryan J.},
  booktitle={Advances in Neural Information Processing Systems}, volume={36}, year={2023}
}
@inproceedings{angelopoulos2024decaying,
  title={Online Conformal Prediction with Decaying Step Sizes},
  author={Angelopoulos, Anastasios N. and Barber, Rina Foygel and Bates, Stephen},
  booktitle={Proceedings of the 41st International Conference on Machine Learning},
  series={PMLR}, volume={235}, pages={1616--1630}, year={2024}
}
@article{feldman2023rolling,
  title={Achieving Risk Control in Online Learning Settings},
  author={Feldman, Shai and Ringel, Liran and Bates, Stephen and Romano, Yaniv},
  journal={Transactions on Machine Learning Research}, year={2023}
}
@inproceedings{natarajan2013noisy,
  title={Learning with Noisy Labels},
  author={Natarajan, Nagarajan and Dhillon, Inderjit S. and Ravikumar, Pradeep and Tewari, Ambuj},
  booktitle={Advances in Neural Information Processing Systems}, volume={26}, pages={1196--1204}, year={2013}
}
@article{einbinder2024label,
  title={Label Noise Robustness of Conformal Prediction},
  author={Einbinder, Bat-Sheva and Feldman, Shai and Bates, Stephen and Angelopoulos, Anastasios N. and Gendler, Asaf and Romano, Yaniv},
  journal={Journal of Machine Learning Research}, volume={25}, number={328}, pages={1--66}, year={2024}
}
@misc{feldman2025corrupted,
  title={Conformal Prediction with Corrupted Labels: Uncertain Imputation and Robust Re-weighting},
  author={Feldman, Shai and Bates, Stephen and Romano, Yaniv},
  year={2025}, eprint={2505.04733}, archivePrefix={arXiv}
}
@article{sesia2025noisy,
  title={Adaptive Conformal Classification with Noisy Labels},
  author={Sesia, Matteo and Wang, Y. X. Rachel and Tong, Xin},
  journal={Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume={87}, number={3}, pages={796--815}, year={2025}, doi={10.1093/jrsssb/qkae114}
}
@misc{sesia2026clipped,
  title={Conformal Prediction for Regression with Clipped Outcomes},
  author={Sesia, Matteo and Svetnik, Vladimir},
  year={2026}, eprint={2607.20736}, archivePrefix={arXiv}
}
@article{candes2023survival,
  title={Conformalized Survival Analysis},
  author={Cand{\`e}s, Emmanuel and Lei, Lihua and Ren, Zhimei},
  journal={Journal of the Royal Statistical Society Series B: Statistical Methodology},
  volume={85}, number={1}, pages={24--45}, year={2023}, doi={10.1093/jrsssb/qkac004}
}
@article{gui2024survival,
  title={Conformalized Survival Analysis with Adaptive Cut-offs},
  author={Gui, Yu and Hore, Rohan and Ren, Zhimei and Barber, Rina Foygel},
  journal={Biometrika}, volume={111}, pages={459--477}, year={2024}, doi={10.1093/biomet/asad076}
}
@inproceedings{sesia2025drsurvival,
  title={Doubly Robust Conformalized Survival Analysis with Right-Censored Data},
  author={Sesia, Matteo and Svetnik, Vladimir},
  booktitle={International Conference on Machine Learning (ICML)}, year={2025},
  eprint={2412.09729}, archivePrefix={arXiv}
}
@misc{paul2025coarsened,
  title={Multiply Robust Conformal Risk Control with Coarsened Data},
  author={Paul, Manit and Kuchibhotla, Arun Kumar and Tchetgen Tchetgen, Eric J.},
  year={2025}, eprint={2508.15489}, archivePrefix={arXiv}
}
@article{mohan2021graphical,
  title={Graphical Models for Processing Missing Data},
  author={Mohan, Karthika and Pearl, Judea},
  journal={Journal of the American Statistical Association}, volume={116}, number={534},
  pages={1023--1037}, year={2021}, doi={10.1080/01621459.2021.1874961}
}
@article{helmbold2000apple,
  title={Apple Tasting},
  author={Helmbold, David P. and Littlestone, Nicholas and Long, Philip M.},
  journal={Information and Computation}, volume={161}, pages={85--139}, year={2000}, doi={10.1006/inco.2000.2870}
}
@article{cesabianchi2005label,
  title={Minimizing Regret With Label Efficient Prediction},
  author={Cesa-Bianchi, Nicol{\`o} and Lugosi, G{\'a}bor and Stoltz, Gilles},
  journal={IEEE Transactions on Information Theory}, volume={51}, number={6}, pages={2152--2162},
  year={2005}, doi={10.1109/TIT.2005.847729}
}
@article{howard2021cs,
  title={Time-uniform, nonparametric, nonasymptotic confidence sequences},
  author={Howard, Steven R. and Ramdas, Aaditya and McAuliffe, Jon and Sekhon, Jasjeet},
  journal={The Annals of Statistics}, volume={49}, number={2}, pages={1055--1080}, year={2021}, doi={10.1214/20-AOS1991}
}
@misc{waudbysmith2024offpolicy,
  title={Anytime-valid off-policy Inference for Contextual Bandits},
  author={Waudby-Smith, Ian and Wu, Lili and Ramdas, Aaditya and Karampatziakis, Nikos and Mineiro, Paul},
  year={2024}, eprint={2210.10768}, archivePrefix={arXiv}
}
@article{chapman1951hcr,
  title={Minimum Variance Estimation Without Regularity Assumptions},
  author={Chapman, Douglas G. and Robbins, Herbert},
  journal={The Annals of Mathematical Statistics}, volume={22}, pages={581--586}, year={1951}, doi={10.1214/aoms/1177729548}
}
@article{hammersley1950hcr,
  title={On Estimating Restricted Parameters},
  author={Hammersley, J. M.},
  journal={Journal of the Royal Statistical Society Series B}, volume={12}, pages={192--229}, year={1950},
  doi={10.1111/j.2517-6161.1950.tb00056.x}
}
@article{arikan1996guessing,
  title={An inequality on guessing and its application to sequential decoding},
  author={Ar{\i}kan, Erdal},
  journal={IEEE Transactions on Information Theory}, volume={42}, number={1}, pages={99--105}, year={1996}, doi={10.1109/18.481781}
}
@article{amuru2016jamming,
  title={Jamming Bandits---A Novel Learning Method for Optimal Jamming},
  author={Amuru, SaiDhiraj and Tekin, Cem and van der Schaar, Mihaela and Buehrer, R. Michael},
  journal={IEEE Transactions on Wireless Communications}, volume={15}, pages={2792--2808}, year={2016},
  doi={10.1109/TWC.2015.2510643}
}
@article{zhang2026tsj,
  title={Temporal optimization of a transmit/receive time-sharing jammer through reinforcement learning},
  author={Zhang, Zhenghao and Liu, J. S. and Shi, Longfei and Ma, Jiazhi and Lin, Zhikang and Fang, Hengyu},
  journal={Digital Signal Processing}, volume={184}, pages={106388}, year={2026}, doi={10.1016/j.dsp.2026.106388}
}
@article{marin2023jamceiver,
  title={Full-Duplex Constant-Envelope Jamceiver and Self-Interference Suppression by Highpass Filter: Experimental Validation for {Wi-Fi} Security},
  author={Marin, Jaakko and Bernhardt, Micael and Riihonen, Taneli},
  journal={IEEE Journal on Selected Areas in Communications}, volume={41}, number={9}, pages={2937--2950},
  year={2023}, doi={10.1109/JSAC.2023.3287615}
}
```

Notes on verification:
- The venue of the arXiv-only entries (Wang et al. 2026; Skalse et al.; Zhao et al.;
  Paul et al.) was not confirmed beyond arXiv, so cite them as preprints.
- Qiao et al. list NeurIPS 2026 on the arXiv v2 title page. Yang et al. list ICLR 2026.
  Xi et al. list NeurIPS 2025.
- Entry #56 (Pirayesh and Zeng) is left out of the BibTeX because its DOI was not
  checked.

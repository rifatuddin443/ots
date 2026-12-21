# FH Prediction, Identification, PRNG-Learning, Switch-Detection: Q1 Novelty Map (2018–Dec 2026)

Scope note: This EXTENDS the Nov 2026 audit in `research_notes/OTS novelty claims audit/` (prediction_mixture_switch_tracking.md, sensor_aware_identification_stopping.md, cryptanalytic_experts_rule_search.md) and `reports/OTS novelty claims audit.md`. It does not repeat their core citations (Herbster–Warmuth 1998, Koolen–de Rooij 2013, Veness 2012, Weissman–Merhav 2001, Adams–MacKay 2007, Knoblauch–Damoulas 2018, Baum–Veeravalli 1994, Dragalin 1999, Ramdas 2023, Gutman 1989, Massey 1969, Reeds 1977, Strickland 2023, Basak 2024, Zhu 2023 Electronics, Li 2020/2021, Tao 2025 ICML, BlueEar 2016, Turing TSRD 2026). It records NEW items that earlier survey missed, with emphasis on 2025–2026, and re-scopes the "closest competitor" list for a Q1 reviewer. Every 2025/2026 item is tagged **[2025]** or **[2026]**.

---

## Q1. Deep-learning FH sequence prediction 2020–2026 (new items; noise models; OOD; switches)

### Takeaway
The FH next-hop prediction task is firmly occupied by supervised CNN/GRU/LSTM/TCN/attention models trained per-family on clean (or implicitly-noisy spectrogram) data; 2025–2026 added blind "融合时域功率域" architectures, YOLO-based time-frequency parameter estimators, and HMM/homotopy predictors. None found scores hypotheses through an explicit P_d/P_fa detection likelihood, none is training-free/online, and only one new paper (Jamming Utilization 2026) addresses the follower-jammer evaluation hazard that OTS's reactive-follower baseline implicitly touches. OOD/out-of-bank handling is universally via transfer learning (i.e., retraining), never zero-shot.

### Cited Findings
- **[2026] "Jamming Utilization: An Evaluation Hazard in Learned Frequency-Hopping Receivers"** (Bhavsar, Mehta, Parikh, Gajjar, arXiv 2612.16376, Dec 2026). A conventionally-trained learned hop detector picks up a reactive jammer's emission as signal, inflating accuracy; on decoy-targeted packets the detector finds the true hop on only **1.8%** of packets (≈1.6% chance for a 64-slot band). Follower jammer uses less energy than barrage but causes the stronger distortion, reversing the apparent attack ranking. Recommends reporting a decoy-conditioned control alongside raw accuracy. — [arXiv abs](https://arxiv.org/abs/2612.16376) — **Directly relevant to OTS: a reviewer will demand this control for exp16's reactive-follower numbers.**
- **[2025] Blind FH-pattern prediction fusing time + power domain** (Chinese Space Science and Technology / 中国空间科学技术, Jun 2025, Vol.45 No.3, DOI 10.16708/j.cnki.1000-758X.2025.0046). STFT spectrogram input → detect signal, estimate time-frequency features + relative power density, identify, then predict the hopping pattern. Reports **98.77%** identification accuracy on mixed strong/weak FH of 2 emitters; claims no need for prior FH-network info and no detection anchors. — [spacejournal.cn](https://www.spacejournal.cn/zgkjkxjs/cn/article/pdf/preview/10.16708/j.cnki.1000-758X.2025.0046.pdf); [neural-network blind-estimation variant](https://www.spacejournal.cn/zgkjkxjs/article/doi/10.16708/j.cnki.1000-758X.2025.0046)
- **[2025] MDN-FP (CNN+RNN+attention) FH sequence prediction** (无线电通信技术 / Radio Communications Technology). Combines convolution, recurrence, and attention subnetworks for multi-level FH-sequence features to predict dynamic spectrum ahead of time. — [CNKI portal](https://wxdt.cbpt.cnki.net/portal/journal/portal/client/shoufa_list?pageNum=19) (abstract only; metrics not extracted — **gap**)
- **[2025] HT-HMM nonlinear hop frequency prediction in navigation confrontation** (IEEE VTC-class, 2025). Homotopy-Hidden Markov Model predicts nonlinear hop frequencies with no prior info; MAE equals improved-CNN and PSO-TPA-LSTM baselines that DO use prior info. — [Scilit record](https://www.scilit.com/publications/b17106785fbcd951a4a4e223728d1b1c). Lineage: Luo, "temporal-spatial spectrum prediction using homotopy theory for UAV," IEEE TVT 70:3314, 2021 (DOI 10.1109/TVT.2021.3062462); Sci. Rep. 2025 HT-HMM for UAV spectrum (DOI 10.1038/s41598-025-10691-x).
- **[2025] Rogers et al., "Deep Learning-Driven Frequency Hopping for IEEE 802.11a Wi-Fi in the Presence of an Eavesdropper"** (IEEE CCNC 2025). CNN+GRU "intelligent receiving scheme" estimates hopping sequences via time-frequency analysis. — [ResearchGate](https://www.researchgate.net/publication/391470503_Deep_Learning-Driven_Frequency_Hopping_for_IEEE_80211a_Wi-Fi_in_the_Presence_of_an_Eavesdropper)
- **[2025] "Enhanced FH-YOLO Framework for Robust FH Signal Parameter Estimation in Noisy Environments"** (Mobile Networks and Applications / Springer, 2025, DOI 10.1007/s11036-025-02488-z). STFT + reconstruction + Gaussian smoothing → lightweight YOLO detector; boxes mapped to time-frequency for parameter estimation. **97.9% mAP@50, 90.9 FPS**, on 3,900 simulated signals, 3 modulations, 26 SNR levels from −15 to +10 dB. — [Springer](https://link.springer.com/article/10.1007/s11036-025-02488-z)
- **[2026] Improved-YOLOv8 jamming-parameter estimation in cognitive FH systems** (MDPI Information 17(8):740, 2026). Boxes → center freq, bandwidth, sweep/pulse period, duty cycle. — [MDPI](https://www.mdpi.com/2078-2489/17/8/740)
- **[2026] Differential-FH signal frequency identification via super-resolution TF images** (MDPI Electronics 15(10):2070, 2026, DOI 10.3390/electronics15102070). ResNet identifies hopping sequences at low SNR. — [DOI](https://doi.org/10.3390/electronics15102070)
- **[2025] Review: "Intelligent Modulation Recognition of Frequency-Hopping Communications: Theory, Methods, and Challenges"** (Lan, Luo, Jiang, MDPI Big Data Cogn. Comput. 9(12):318, Dec 2025, DOI 10.3390/bdcc9120318). Survey of ML/DL/pattern-recognition for FH modulation recognition; mentions multimodal DL and lightweight CNNs for hop-sequence recovery. **Useful to cite as the field survey OTS positions against.** — [DOI](https://doi.org/10.3390/bdcc9120318)
- **[2026] "Nonlinear hop frequency prediction based on HT-HMM"** and TFformer/iTransformer-FFC/FreEformer — general time-series transformers, not FH-specific; listed as the architecture pool reviewers may cite as "why not a transformer?"
- Earlier-survey items confirmed still closest FH-prediction prior art: Strickland 2023 (LFSR-only, trained, clean), Basak 2024 TCCN (CNN-LSTM, drone FHSS, transfer learning for unseen patterns, validated on real signals; FHSS accuracy numbers not public — **gap**), Zhu 2023 Electronics (ResNet-SE CNN+GRU, transfer learning), Thiele 2023 PIMRC (~0.9 custom score), Y. Li CNIOT 2026 (temporal-attention CNN + hopping prior, 0.903 on DroneRFa DJI Phantom 3), J.-Q. Li ISAES 2026 (TCN, 68.7% lower error than LSTM/GRU).

### Inferences
- OTS's defensible wording survives: no published FH predictor (a) scores competing *generator families* through one shared P_d/P_fa likelihood, (b) is training-free/online, or (c) falls to chance on a keyed CSPRNG by design. The task is occupied; the *protocol* (sensor-aware bank + universal expert + top-1-vs-chance-per-family + CSPRNG control + OOD generators) is not.
- The 98.77% blind-prediction paper **[2025]** is a potential pre-emption of the "blind, no-prior-info, no detection anchor" framing — but it is spectrogram-based supervised DL on 2 emitters, not a generator-hypothesis bank, and does not model P_d/P_fa. Cite and differentiate.
- Jamming Utilization 2026 is the single most dangerous *methodological* paper for OTS: it is the exact critique a Q1 reviewer applies to any "we jam the predicted channel and measure accuracy" result. OTS must pre-empt it by reporting decoy-conditioned / jammer-independent controls.

### Gaps
- No metrics extractable for MDN-FP (CNKI) or Basak 2024 FHSS top-1 (paywalled).
- Could not confirm a transformer/Mamba model applied *specifically* to FH hop-sequence prediction; closest are channel-state (MambaCSP 2026, Evo-TFMamba 2026) and general TS forecasters. OTS can claim the SSM/transformer seat for FH prediction is **unoccupied**, but should hedge against fast-moving arXiv.

---

## Q2. FH identification / network sorting / blind parameter estimation / emitter ID (new items)

### Takeaway
FH network sorting, blind parameter estimation (hop time/dwell/freq set) and FH-specific emitter identification are mature, mostly Chinese-journal and IEEE, with heavy 2024–2026 activity in compressive sensing, time-frequency + YOLO, and few-shot/transformer SEI. OTS's "identify the *generator algorithm*" differs from all of them, which identify the *signal, emitter device, or network station* — not the PRNG/recurrence producing the hop order.

### Cited Findings
- **[2025/2026] "Novel Global Network Signal Station Sorting Algorithm Based on Hop Describe Word (HDW) and Clustering-Assisted Temporal Sorting"** (MDPI Mathematics 14(3):495). FH network station sorting via hop-description words + clustering. — [MDPI](https://www.mdpi.com/2227-7390/14/3/495). Related IEEE: "Signal Sorting Algorithm of Hybrid FH Network Station Based on Neural Network" (date unverified, tagged Sep 2025 in one index — **verify**).
- **[2025] "MILAAP: Mobile Link Allocation via Attention-based Prediction"** (arXiv 2506.19947) — attention-based link/channel allocation, adjacent to FH sorting.
- Blind parameter estimation lineage (confirmed, mostly classical/CS): matching pursuit (IEEE 4678341), OMP + sparse linear regression (Wang–Zhang), Bayesian compressive sensing with missing observations (IET Comms 2022, DOI 10.1049/cmu2.12393), improved atomic dictionary in compressed domain (MDPI Sensors 23(11):5065, 2023), structure-aware BCS (arXiv 1802.00957). **[2024]** "Adaptive Joint Carrier and DOA Estimations of FHSS Signals Based on Knowledge-Enhanced Compressed Measurements and Deep Learning" (Sensors, PMC11276131).
- **FH-specific SEI (specific emitter identification), 2025:**
  - FH-SEI review received Oct 2025 (Semantic Scholar 797d...): slice FH signal at estimated hop points → fixed-freq segments → modulation recognition + NN.
  - **[2025]** Few-shot SEI with time+freq domain + channel/spatial/self-attention (MDPI Electronics 14(1):165, DOI 10.3390/electronics14010165).
  - **[2025]** Kurtosis-based SEI, freq+amplitude of signal kurtosis (JSEE 2025).
  - **[2025]** HET: High-Frequency Enhancement Transformer for SEI (IEEE TNNLS, Nov 2025, DOI 10.1109/tnnls.2025.3629633).
  - **[2025]** Online SEI via collision-alleviated signal hash (arXiv 2509.23807).
  - **[2025]** "Specific Multi-emitter Identification: Theoretical Limits and Low-complexity Design" (arXiv 2512.19127).
- **[2026] "Online Deinterleaving of Frequency-Agile Radar Emitters via Jump-Set Representation and Adaptive Scoring"** (MDPI Electronics 15(19):4409). Strictly-online sorting of freq/PRI-agile emitters; **explicitly tests hop-set changes at a known pulse index** — closest radar analogue to OTS's switch detection. — [MDPI](https://www.mdpi.com/2079-9292/15/19/4409)
- **[2026]** "Physics-guided deep metric learning ... for open-world radar pulse de-interleaving" (arXiv 2609.25057) — open-world (unknown-class) de-interleaving, transformer embedding + HDBSCAN.

### Inferences
- OTS should explicitly state: prior "FH identification" means signal/emitter/station identification; OTS identifies the *generative algorithm* (LFSR vs LCG vs weak-seed vs Markov vs chaos vs unknown). This is a genuinely different target and underpins the identification-bank novelty claim.
- The Electronics 2026 radar-deinterleaving paper (hop-set change at known index) and Zhu TAES 2026 are the two "change-of-pattern" precedents a reviewer will cite; OTS's distinction is change of *generating algorithm* with re-identification, not change of hop set or reward.

### Gaps
- Could not confirm the IEEE NN station-sorting paper's exact year/venue.

---

## Q3. Learning pseudo-random generators — the "training-free universal predictor" claim (critical)

### Takeaway
This is the sharpest pre-emption axis. Since the Nov 2026 audit, the transformer-PRNG literature has consolidated and is now peer-reviewed at ICML 2025, NeurIPS 2025 and ICLR 2026, and there is a strong "universal predictor / Solomonoff induction via meta-learning" line (Grau-Moya ICML 2024 and follow-ups) plus in-context variable-order Markov / Bayesian-prediction theory. All of it is *trained/meta-trained*; OTS's honest differentiator is **training-free + online + under a detection channel + coupled to an identification bank**. The word "zero-shot" must go.

### Cited Findings
- **Tao, Doshi, Kalra, He, Barkeshli, "(How) Can Transformers Predict Pseudo-Random Numbers?"** — now published **ICML 2025** (PMLR v267, proceedings.mlr.press/v267/tao25a.html; arXiv 2502.10390v2, Jul 2025). Transformers predict LCG in-context with unseen (a,c) up to m=2^32 (fixed m) and unseen moduli up to 2^16; model estimates unknown modulus then uses prime factorizations. A review (Pith) argues the claim should be qualified to full-period LCGs / moduli that are powers of 2 and 3. — [PMLR](https://proceedings.mlr.press/v267/tao25a.html)
- **[2025] Tao & Barkeshli follow-up, "Learning Pseudorandom Numbers with Transformers: Permuted Congruential Generators, Curricula, and Interpretability"** (arXiv 2510.26792; **NeurIPS 2025** poster; **ICLR 2026**). Extends to PCGs and **xorshift variants (XSLRR, XSHRR, XSHRS)** + truncated-LCG baseline. Key new result: **in-context examples needed for near-perfect prediction scale as √m**; moduli m≥2^20 need curriculum learning (mix smaller moduli); models learn simpler generators first under depth limits. — [arXiv html](https://arxiv.org/html/2510.26792v1); [NeurIPS](https://neurips.cc/virtual/2025/loc/san-diego/131060)
- **[2025] "Transformers in Pseudo-Random Number Generation: A Dual Perspective on Theory and Practice"** (arXiv 2508.01134). *Theoretical*: decoder-only transformers with chain-of-thought can simulate LCG and Mersenne Twister; experiments on NIST tests. — [arXiv](https://arxiv.org/pdf/2508.01134)
- **Grau-Moya et al., "Learning Universal Predictors"** (ICML 2024, PMLR v235:16178–16205). Meta-learn Solomonoff induction into transformers/LSTMs using Universal Turing Machine data; large transformers transfer to other tasks. — [PMLR](https://proceedings.mlr.press/v235/grau-moya24a.html). Critique: **"Transformers As Approximations of Solomonoff Induction"** (arXiv 2408.12065) — transformers best in-distribution but worst on sequences longer than training (fixed positional encoding). **This is the direct academic ancestor of OTS's "universal expert" idea — must cite and differentiate (OTS is training-free, no meta-training).**
- **[2026] "Transformers Learn Variable-order Markov Chains in-Context" / "An Information-Theoretic Approach..."** (Zhou, Tian, Diggavi; arXiv 2410.05493; **AISTATS 2026**; NeurIPS 2024 workshop). Transformers with ≥2 layers track Context-Tree-Weighting (CTW, Bayes-optimal compression) closely in-context; explicit D+2-layer construction implementing CTW. **Directly relevant: OTS's context-mixing universal expert is a hand-built analogue of CTW/PPM; this paper is the "transformers already do your universal expert" argument.** — [arXiv](https://arxiv.org/html/2410.05493v3); [PMLR v300](https://proceedings.mlr.press/v300/zhou26b.html)
- **[2026] Feder & Urbanke, "Learning Source Structure: Bayesian Prediction with Transformers"** (arXiv 2610.18725, Oct 2026). Transformers approach "informed Bayes" over a shared source family/prior; Markov sources up to 64 symbols; gaps <0.01 bits/token for largest models. Confirms the theoretical frame OTS's Fixed-Share-over-experts sits inside. — [arXiv](https://arxiv.org/pdf/2610.18725)
- **[2026] "Induction Heads Interpolate N-Grams"** (arXiv 2607.02800) and **"Learning Source Structure"** position in-context prediction as n-gram/Bayesian mixing — the universal-prediction theory OTS implicitly uses.
- Symbolic-regression / program-induction of integer sequences (confirmed): d'Ascoli et al. ICML 2022 (arXiv 2201.04600); **[2025]** "Benchmarking LLMs with Integer Sequence Generation Tasks" (arXiv 2411.04372, **NeurIPS 2025**) — 1,000 OEIS sequences, code-generation, contamination-controlled (half recent), o1 series best, hard tier weak (GPT-5 ≈30 hard vs ≈64 easy); **[2026]** "Where Induction Runs Out" (NeurIPS 2026) audits OEIS benchmarks with 2-part-MDL holonomic recurrences — 47–51% of prefix-fitting sequences have no full-length operator (accuracy reflects recall). Relevant to OTS's `RuleSearchHypothesis` ceiling.
- Neural stream-cipher/LFSR cryptanalysis (noisy-sequence context for OTS's BM/filter experts): LSTM cryptanalysis of Espresso (Springer, Apr 2024); NN keystream-bit prediction of Grain/LFSR (IACR ePrint 2023/1292); multivariate correlation attacks on LFSR stream ciphers (Des. Codes Cryptogr. 2024, DOI 10.1007/s10623-024-01444-4); **[2025/2026]** neural-guided integral cryptanalysis (arXiv 2505.10790), neural stringology on EChaCha20 (arXiv 2604.13289). Algebraic PRNG-state recovery with SMT/GF(2) solvers (xorshift128+ from ~3 outputs; general LCG/truncated-LCG lattice attacks, IACR ePrint 2022/1134) is the deterministic-recovery precedent behind OTS's `LCGCryptanalysisHypothesis`/`SeedBeamHypothesis` — these are *clean-sequence* attacks; OTS's wrinkle is soft-likelihood pruning under a lossy detection channel.

### Inferences
- **OTS's "training-free universal predictor" is novel only in a narrow, carefully-worded sense.** The pre-emption is now three-deep: (i) Tao 2025/2026 (in-context LCG/PCG/xorshift), (ii) Grau-Moya 2024 + CTW-in-context 2026 (meta-learned universal prediction), (iii) Feder–Urbanke 2026 (Bayesian in-context). OTS must claim: *no pretraining, fully online, operates on a detection-corrupted stream (misses/false alarms), falls to chance on CSPRNG by design, and is embedded in a generator-identification bank with anytime-valid stopping.* Drop "zero-shot" and "pretrained to generalize."
- A Q1 reviewer in cs.LG/eess.SP will know Tao 2025. Not citing it is fatal. The audit already flagged this; the follow-up (2510.26792, now ICLR 2026) and the CTW-in-context paper strengthen the requirement.

### Gaps
- No work found predicting PRNG/LFSR sequences *under erasures + insertions (missed detections)* in-context — this is the genuine open seam OTS occupies. Worth stating as the gap the universal expert fills.

---

## Q4. Bluetooth / BLE / drone FHSS hop prediction as operational precedent (new items)

### Takeaway
The intercept→infer-hop-sequence→act loop is a deployed reality (Bluetooth sniffing, BLE CSA#2 reconstruction, ExpressLRS hijack), predating OTS by years. OTS's framing must concede the concept and claim only the generator-agnostic bank-plus-universal predictor under a lossy passive sensor. New since the audit: the ICE9 all-channel sniffer (2023), the BLE CSA#2 prediction paper (2023), and the ExpressLRS FHSS-seed hijack (NCC Group 2022).

### Cited Findings
- **ICE9 Bluetooth sniffer** (Mike Ryan, Hardwear.io USA 2023). Wireshark-compatible all-channel BR/EDR+BLE sniffer (polyphase channelizer) on bladeRF; all-channels default as of v23.06.0; wideband 4–60 MHz on HackRF/USRP. Deployed precedent for capturing a full FH link. — [GitHub](https://github.com/mikeryan/ice9-bluetooth-sniffer)
- **"Predicting the Channel Access of Bluetooth Low Energy"** (Karoliny et al., arXiv 2301.08109, 2023). CSA#2 can be fully reconstructed even for unobserved channels because unused channels remap onto observed ones — unique to CSA#2. — [arXiv](https://arxiv.org/pdf/2301.08109)
- **ExpressLRS FHSS hijack** (NCC Group technical advisory, 30 Jun 2022, CVSS 7.5). FHSS sequence seeded from UID; sync packets leak 3 of 4 seed bytes; a repeated-sequence weakness leaves ~1 byte to brute-force, then timing-matched against sync packets. Deployed drone-control FHSS-prediction precedent. — [NCC/Fox-IT advisory](https://www.fox-it.com/nl-en/technical-advisory-expresslrs-vulnerabilities-allow-for-hijack-of-control-link/)
- **[2025] "Preliminary Evaluation of SDR-Based Jamming of Drone FHSS Uplinks"** (MDPI Eng. Proc. 148(1):13). SDR jammer vs DJI Mini 3 FHSS uplink; narrower/faster sweep interacts better than wider/slower; unsynchronized sweep rarely lands on active channel — i.e., sequence prediction is the bottleneck. — [MDPI](https://www.mdpi.com/2673-4591/148/1/13)
- Theses confirm "predicting the pattern is the hard part" for DJI OcuSync; FHSS is resilient when pattern unknown. BtleJack/Ubertooth/BlueEar 2016 remain the canonical sniffing lineage (in audit).

### Inferences
- OTS must add a "protocol-attack precedent" paragraph citing BlueEar, BtleJack, ICE9, CSA#2-prediction, ExpressLRS. Its honest delta: those recover a *known public generator keyed by a secret* (address/clock/UID); OTS identifies *which unknown generator family* among a heterogeneous bank, with an explicit none-of-the-above, from a lossy passive stream.

### Gaps
- No 2025–2026 paper publicly demonstrates reliable prediction of a *current* OcuSync (O3/O4) hopping sequence then jamming it; published drone-FHSS attacks remain sweep/barrage or exploit protocol seed leakage. Vendor-blog claims of AI-driven O4 prediction are unverified.

---

## Q5. Change/regime-switch detection in FH & frequency-agile radar; continual/online adaptation (new items)

### Takeaway
Change-point / regime-switch handling for frequency-agile systems is active and converging on "detect change → reset/adapt posterior → report recovery." Zhu TAES 2026 remains the direct EW precedent; 2025–2026 add D-PACT-AFH (bandit with observable switching), continual-learning channel prediction, and spectrum concept-drift frameworks. None detects and *re-identifies the generating algorithm* mid-engagement — OTS's SwitchTracker seat stays open.

### Cited Findings
- **[2026] "Model-Adaptive and Risk-Constrained Frequency Hopping Against Predictive Jammers" (D-PACT-AFH)** (Chen Yanbo, Zhou Xinjing, arXiv 2609.06514). Adversarial contextual bandit, Tsallis-FTRL master choosing between global-linear and partitioned-local learners; two risk-aware variants (per-channel hit risk; per-slot risk budget). Reports **recovers 95.5%** of local-learner gain under observable switching and **avoids 77.7%** of its degradation in negative-control. **This is the closest 2026 "adapt to a switching environment under a risk budget" paper — overlaps OTS's risk/switch framing and MUST be cited and compared.** Note: this is the same group ("Chen & Zhou 2026", arXiv 2609.06514) the audit cites for fixed-budget proportional multi-tone inclusion. — [arXiv](https://arxiv.org/pdf/2609.06514)
- **[2026] "Deep Q-Network Based Resilient Drone Communication: Neutralizing First-Order Markov Jammers"** (arXiv 2601.06095). DQN transmitter vs jammer that predicts via observed transition statistics; learns near-uniform hopping to cancel the predictive edge. Adversary-side analogue of OTS's Markov expert. — [arXiv](https://arxiv.org/abs/2601.06095)
- **[2025] Continual Learning for Wireless Channel Prediction** (arXiv 2506.22471, ICML 2025 workshop). Replay w/ loss-aware reservoirs vs synaptic-importance regularization vs learning-without-forgetting; continuous training across domains +~10% within-domain accuracy; LwF distillation counters forgetting. — [arXiv](https://arxiv.org/pdf/2506.22471)
- **[2024] DSIL (Deep Spectrum Incremental Learning)** (IEEE TCCN, Jan 2024). First to explicitly treat *spectrum concept drift*: HDDM-A drift detector + adaptive incremental prediction. — [BIT pure](https://pure.bit.edu.cn/en/publications/dsil-an-effective-spectrum-prediction-framework-against-spectrum-)
- **[2025] Label-Free Concept Drift Assessment for Reliable AI in Wireless** (arXiv 2508.00042); cellular-traffic online drift via loss-based hypothesis test (arXiv 2508.08281).
- Frequency-agile radar bandits (change-tracking): Combinatorial Discounted Thompson Sampling (IEEE 9874979); Thompson-sampling anti-jamming (NUDT 2024); posterior-sampling RL with dual-channel nonstationarity detection on rewards+transitions; AK-MADDPG (PMC11174814). All detect change on reward/transition, not on *predictor log-loss over symbols*, and none re-identifies a generator.

### Inferences
- OTS's SwitchTracker claim ("detect, date, re-identify, and predict a mid-engagement change of the *generating algorithm* from a passive lossy stream, with switch-anchored segment banks") remains unoccupied. Nearest competitors (Zhu TAES 2026, D-PACT-AFH 2026, Electronics radar-deinterleaving 2026) change hop-set/reward/policy, not algorithm identity.
- A reviewer will ask OTS to compare switch-recovery against a plain Fixed-Share and against a BOCPD-without-anchored-banks ablation; D-PACT-AFH's "observable switching" metric is a template for how to report it.

### Gaps
- No external baseline exists for "generator-switch re-identification accuracy," so OTS must build its own ablations rather than beat a published number.

---

## Q6. Open-set / unknown-class recognition for FH & radio signals 2022–2026 (new items)

### Takeaway
Open-set RF recognition is a hot 2025–2026 topic (energy-based, prototype, contrastive), and a few touch FH explicitly, but none frames the unknown class as a *generative uniform H_0 inside a Bayesian posterior and stopping rule* — they use discriminative reject thresholds. OTS's generative-H_0 distinction (from the audit) holds and is strengthened by newer discriminative competitors to contrast against.

### Cited Findings
- **[2025] "Energy-based jamming pattern open set recognition via spiking wavelet transformer"** (PLOS ONE, Jun 2025; PMC12201642). Spiking Wavelet Transformer + Hyperspherical Max Class Separation + energy-based adaptive threshold; FH jamming is one of six known classes; energy model detects unknown jammers. — [PLOS](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0325381)
- **[2025] Open-RFNet: Multi-Domain Supervised Contrastive Learning for UAV RF Open-Set Recognition** (arXiv 2508.12689). Texture feature to reduce FH/non-stationary effect; **95.12% closed-set, 96.08% open-set** over 25 UAV types. — [arXiv](https://arxiv.org/html/2508.12689v1)
- **[2026] "Cognitive Fusion of ZC Sequences and Time-Frequency Images for Out-of-Distribution Detection of Drone Signals"** (arXiv 2601.18326).
- **[2025] Open-set RF fingerprint ID via multi-task prototype learning** (Sensors 25(17):5415, Sep 2025).
- Audit baselines retained: Karunaratne 2021 (generative outlier augmentation), OpenMax-style, Gutman 1989 no-match.

### Inferences
- OTS should contrast its generative H_0 against ≥1 modern discriminative open-set baseline (energy-based or prototype) rather than only the no-H_0 straw man — reviewers in 2026 expect an energy/OpenMax comparison.

### Gaps
- Still no open-set method for *unseen hopping generator families* specifically; all open-set FH work is on jammer patterns or emitter devices.

---

## Q7. Public FH datasets for validation (availability + license)

### Takeaway
No open dataset provides labeled FH streams generated by *known PRNG families* (LFSR/LCG/weak-seed/chaos) with a controllable detection channel — so OTS's simulator is defensible as a contribution if scoped to FH generator analysis. For real-signal grounding, the drone-RF datasets (DroneRF, DroneRFa/b, RFUAV, CardRF) and Bluetooth/LR-FHSS captures are the realistic candidates; most are CC-BY-NC or subscription-gated.

### Cited Findings
- **DroneRF** (Al-Sa'd et al., Qatar U., 2019): >40 GB, Mendeley Data, **CC BY** (Data in Brief). — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352340919306675)
- **DroneRFa** (Yu et al., *J. Electronics & Information Technology* 46(4):1147, 2024): 25 UAV models, bands 915 MHz/2.4 GHz/5.8 GHz, f_s=100 MHz, ≥12 segments/model ≥100M samples each; control link shows a single communication-frequency switch during sampling (not a general hopping pattern). On Science Data Bank. — [SciDB](https://www.scidb.cn/en/detail?dataSetId=34f0a91e8a544904998b8fdc44477380)
- **DroneRFb-Spectra** (Yu, IEEE DataPort, 23 May 2024, DOI 10.21227/wv7h-sv64); **DroneRFb-DIR** for individual drone ID, 2.4 GHz f_s=80 MHz, LoS+NLoS (JEIT DOI 10.11999/JEIT240804).
- **RFUAV** (arXiv 2503.09033, 2025): benchmark for UAV detection/ID; paper lists **CC BY-NC-SA 4.0**, GitHub code **Apache-2.0** (conflict — assume NC-SA for data). — [GitHub](https://github.com/kitoweeknd/RFUAV)
- **CardRF** (Medaiyese, U. Louisville, arXiv 2107.04908): >65 GB, 17 drone RCs/8 manufacturers + UAV + Bluetooth + WiFi, .mat, outdoor; **license field empty** on IEEE DataPort, publicly accessible via SharePoint — verify terms before redistribution. — [IEEE DataPort](https://ieee-dataport.org/documents/cardinal-rf-cardrf-outdoor-uavuasdrone-rf-signals-bluetooth-and-wifi-signals-dataset)
- **KU Leuven Drone RF Dataset**: **CC BY-NC 4.0** (DOI 10.48804/HZRVNZ).
- **RF-Fingerprint-BT-IoT** (IEEE DataPort, 2022, DOI 10.21227/364j-6j73): real-world FH Bluetooth, RF fingerprinting — **requires IEEE DataPort subscription**.
- **LR-FHSS packet traces** (arXiv 2312.13981 / ACM TOSN, DOI 10.1145/3694971): baseband USRP captures of 1000 packets, **openly available** with source code — best open real-captured FHSS-family option.
- Military/MIL-STD FH datasets: **not publicly disclosed** (one applied-sciences RF-fingerprinting paper states its FHSS datasets are undisclosed).

### Inferences
- OTS's `GROUNDING` table (every param "assumed") can be partially fixed by calibrating M, dwell, and band against DroneRFa/CardRF — turning the "calibrated against public datasets" claim from false to defensible for at least the sensor/channel geometry. None of these datasets provides generator-labeled hop *orders*, so the generator-identification evaluation must remain simulation-based, which is honest and standard.

### Gaps
- No open dataset = no external FH-generator-ID benchmark to beat; the Turing TSRD 2026 deinterleaving challenge is the nearest scored environment (audit) but is radar-pulse, not FH-generator.

---

## Q8. The 3–5 closest competitors a Q1 reviewer will demand OTS beat/compare against

### Takeaway
Ranked by threat to OTS's claims. Three are direct task competitors, two are pre-emption risks on the "universal/zero-shot predictor" story.

### Cited Findings (ranked)
1. **Strickland & Haddad 2023 (IEEE SoutheastCon), "Predicting Jamming Systems FH Sequences Using ANNs"** — closest FH-specific "identify generator, predict, flag out-of-library" system. NN optimized for 12th-order LFSR m-sequence, scaled to 7 sequences (orders 6–12); reverse-engineers an LFSR hopping jammer and drives jamming interference to 0 with **as few as 4 hop samples**; decides out-of-library in **~25 samples**. LFSR-only, trained, clean data. OTS must show per-family top-1 under a lossy sensor and a heterogeneous bank. — [Georgia Southern](https://digitalcommons.georgiasouthern.edu/electrical-eng-facpubs/184/)
2. **Basak et al. 2024 (IEEE TCCN), "Spectrum Prediction for Protocol-Aware RF Jamming"** — CNN-LSTM on spectrograms predicts future time-frequency occupancy of drone FHSS for jamming; unseen hopping rates/patterns via transfer learning; validated on real drone signals. The strongest *supervised* baseline; OTS's advantage is training-free + explicit sensor model. (FHSS top-1 numbers not public — reconstruct from the paper.) — [DOI 10.1109/TCCN.2023.3327538](https://api.openalex.org/works/doi:10.1109%2FTCCN.2023.3327538)
3. **Chen & Zhou 2026, D-PACT-AFH (arXiv 2609.06514)** — adversarial-bandit adaptive FH against predictive jammers with risk constraints; recovers **95.5%** of local-learner gain under observable switching, avoids **77.7%** of degradation in negative control. Overlaps OTS's switch-adaptation + risk-budget framing (and is the audit's multi-tone proportional-inclusion reference). Must cite and position (OTS is the *attacker/analyst* side; this is the *transmitter* side — complementary, not identical). — [arXiv](https://arxiv.org/pdf/2609.06514)
4. **Tao et al. ICML 2025 + Tao & Barkeshli 2510.26792 (NeurIPS 2025 / ICLR 2026)** — in-context transformer prediction of LCG/PCG/xorshift with unseen parameters; √m scaling law. The pre-emption of "universal/zero-shot PRNG prediction." OTS differentiates on training-free, online, detection-channel, CSPRNG floor. — [PMLR v267](https://proceedings.mlr.press/v267/tao25a.html); [arXiv 2510.26792](https://arxiv.org/html/2510.26792v1)
5. **Bhavsar et al. 2026, "Jamming Utilization" (arXiv 2612.16376)** — methodological landmine: decoy-conditioned control exposes learned FH receivers that merely echo the jammer (true-hop found on 1.8% ≈ chance). OTS must adopt its control before a reviewer does. — [arXiv](https://arxiv.org/abs/2612.16376)

Runner-up to watch: **Grau-Moya 2024 "Learning Universal Predictors" (ICML)** + **CTW-in-context (AISTATS 2026)** — the academic naming of OTS's "universal expert"; cite to show OTS's hand-built context-mixer is a deliberate training-free alternative, not an oversight.

### Inferences
- OTS cannot "beat" #1/#2 on their own clean/trained turf; it should beat them on the *lossy-sensor, heterogeneous-bank, training-free, CSPRNG-controlled* protocol and report the Jamming-Utilization control so the comparison is credible to a 2026 reviewer.

### Gaps
- No single competitor does the whole OTS loop; the competition is per-capability, which is itself the integration-novelty argument.

---

## Cross-cutting: where OTS's genuine, defensible novelty lives (for the roadmap writer)

### Takeaway
After extending the survey to Dec 2026, OTS's strongest unoccupied seams are: (1) one P_d/P_fa detection likelihood scoring a *heterogeneous generator-family bank* + generative H_0 with anytime-valid stopping; (2) training-free online universal next-hop prediction *under a detection channel* (the one thing Tao/Grau-Moya/CTW-in-context do not do); (3) mid-engagement generator-*switch* detect-date-reidentify with switch-anchored banks; (4) program-induction hop-rule search under missed/phantom detections; (5) the confidence→tone-count coupling (still unevidenced — R). To be Q1-worthy the paper needs: a mis-specified-sensor experiment, re-run of stale figures at realistic (0.8,0.02)/(0.6,0.05) sensors, a Jamming-Utilization-style decoy-conditioned control, a modern open-set baseline (energy/prototype) instead of the no-H_0 straw man, and explicit differentiation from Tao 2025/2026 + Grau-Moya 2024 + CTW-in-context 2026.

### Cited Findings (new papers that most change the roadmap vs the Nov 2026 audit)
- Add to "pre-empts": Tao & Barkeshli 2510.26792 (**ICLR 2026**, PCG/xorshift, √m law); CTW-in-context (**AISTATS 2026**, 2410.05493); Feder–Urbanke 2610.18725 (**2026**); Grau-Moya ICML 2024 "Learning Universal Predictors." — these collectively pre-empt an unqualified "universal/zero-shot predictor" claim.
- Add to "methodology reviewers will enforce": Bhavsar 2612.16376 (**2026**, decoy-conditioned control).
- Add to "closest switch/adapt competitor": Chen & Zhou 2609.06514 (**2026**); MDPI Electronics 15(19):4409 online agile-radar deinterleaving with hop-set change at known index (**2026**).
- Add to "field survey to cite": MDPI BDCC 9(12):318 (**2025**) FH modulation-recognition review.
- Add to "blind-prediction pre-emption to differentiate": 中国空间科学技术 2025 blind FH-pattern prediction (98.77%, no prior info, no anchors).

### Inferences
- The novelty case is unchanged in shape from the audit but the *bar is higher*: three 2025–2026 venues (ICML/NeurIPS/ICLR/AISTATS) now own the "transformers predict PRNGs / universal in-context prediction" story, so OTS's predictor novelty must be stated purely as training-free + online + detection-channel + bank-coupled, and the switch-tracker + sensor-aware-bank are the safer flagships.

### Gaps
- Could not fetch full PDFs (arxiv.org, mdpi.com, openreview.net all blocked by the session network allowlist — **arxiv.org and mdpi.com must be allowed in the session's network settings to extract exact numbers/abstracts**). All numbers above are from search-result summaries / abstracts and primary metadata; the report writer should verify load-bearing figures (Basak FHSS top-1, MDN-FP metrics, D-PACT-AFH 95.5/77.7%, FH-YOLO 97.9% mAP) against the papers before quoting them as competitor baselines.

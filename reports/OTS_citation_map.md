# OTS citation-and-positioning map

For each paper supplied, this maps: **which OTS claim it touches → threat level → the differentiation line to write.**
It is the input to the re-centering plan: any claim facing a 🔴 or 🟡 without a written differentiation is not submission-ready.

Threat legend:
- 🔴 **Direct novelty threat** — same problem/application; if uncited, a reviewer calls the claim not-novel. Must cite *and* differentiate, ideally add as a baseline.
- 🟡 **Must-cite / position** — adjacent prior art that pre-empts part of a claim or frames it differently. Cite and place OTS against it.
- 🟢 **Supports / corroborates** — independent result that backs an OTS claim. Cite *for* you.
- ⚪ **Context / scope** — different sub-problem; one sentence of field awareness, or a scope-limitation note.

---

## A. The predict-the-drone's-next-hop core (exp8/14/44–49) — your headline

| Paper | Venue | Touches | Threat | Differentiation to write |
|---|---|---|---|---|
| **Predictive Modeling of FH Signals via DRL** (d1424dbf) | IEEE ICOIN 2026 | The whole "passively predict UAV C2 hop to jam it" thesis, **on DJI Mavic 3 Pro — your exp45 drone** | 🔴🔴 | "Unlike the DDPG time-frequency regressor of [d1424dbf], which is *trained on the target drone's own signal* and predicts a continuous TF location, OTS is **training-free/zero-shot**, identifies the *generator family*, and transfers across drones with no per-link training. On the same Mavic 3 Pro data we exceed a trained TCN (0.85 vs 0.49)." **Add their DDPG as a baseline on exp45.** |
| **Nonlinear hop prediction via HT-HMM** (b0eab9d4) | IEEE VTC2025-Fall | "We predict hop generators," specifically **chaotic/Lorenz** sequences without priors | 🔴 | "For chaotic generators OTS's universal experts plateau (sine/tent/Hénon ≈ 0.44); [b0eab9d4] target exactly this regime with a homotopy-HMM. We do not claim to beat dedicated chaotic predictors — we concede chaotic maps as a boundary and position OTS as the *generator-agnostic* system that still routes them to 'unknown' safely." |
| **DL Recovery of FHS for Anti-Jamming (CNN-GRU + transfer)** (6c635901) | Electronics 2023, 12, 496 | Trained DL next-hop/sequence recovery | 🟡 | Already in your lineage — you re-implement TCN-GRU as a baseline. Cite explicitly as the trained-DL comparator and note your training-free advantage on changing hop tables (their transfer-learning is needed precisely because they retrain per frequency set). |
| **UAV FH Signal Recognition: survey** (a3f4bb14) | IEEE ICSP 2026 | Field framing for UAV FH recognition/feature+DL | ⚪ | Cite in Related Work as the survey establishing the feature-extraction-plus-deep-model paradigm OTS departs from (you score generators, not classify modulation). |

**Latent threats you must still cite (not in the uploaded set):** d'Ascoli et al. 2022 (deep symbolic regression of integer/PRNG sequences) and the 2025 "transformers predict PRNGs" line — these pre-empt the *zero-shot sequence-prediction* framing. Bluetooth passive clock/hop recovery — the ancestor of your seed-beam and the intercept→predict loop.

---

## B. The RL layer: learned hoppers / jammer / PSRO (exp28–33, exp39) — demote to commodity

This field is **saturated**. Do not present the RL layer as a contribution; cite the cluster and pivot novelty to the **PSRO exploitability certificate + the honest held-out finding that end-to-end RL jammers memorize per-key and collapse out-of-distribution.**

| Paper | Venue | Touches | Threat | Differentiation to write |
|---|---|---|---|---|
| **DRL Hopping Strategy for Wideband Anti-Jamming** (955e5e96) | IEEE TVT 73(3), 2024 | Your learned anti-jam hopper (§11, rl_hopper) | 🟡 | Cite as representative DRL hopper; note OTS *attacks* such hoppers rather than being one, and your exp33 shows a greedy-Q hopper is deterministic and thus learnable by the collector. |
| **Fast Adaptive Anti-Jamming Channel Access via Deep Q-Learning + Coarse-Grained Spectrum Prediction** (3d875c2d) | IEEE TVT 75(6), 2026 | Predict-then-act channel access loop | 🟡 | Closest to your full loop on the *defender* side. Differentiate: theirs is the radio evading; OTS is the passive third party with no ACK/SINR feedback and a detection-level sensor. |
| **Q-learning anti-jamming decision-making (HQL-OSGM)** (34429662) | China Communications 23(2), 2026 | Learning-rule / decision layer (exp39) | 🟡 | Cite as RL decision-making prior art; your novelty is *identifying the learner's rule* from outside, not being the learner. |
| **Outsmarting the Smart: jamming vs AI anti-jamming** (03ab9437) | IEEE JSAC 44, 2026 | Evasion/deception + exploiting an AI anti-jammer (exp26–28) | 🔴 | "The adversarial-exploitation dynamic — a smart radio that exploits the jammer's reaction delay and deception — is studied in [03ab9437]; OTS's PSRO certificate *quantifies* this as a lower-bound exploitability and shows the equilibrium jammer is ~95% random barrage." Cite as the framing precedent; position PSRO as the measurement they lack. |
| **Anti-jamming via Reinforced Continual Learning** (d3c05c97) | IEEE VTC2025-Fall | Switch-tracking / regime recovery (exp15, exp18) | 🟡 | They frame changing-jamming adaptation as continual learning with catastrophic-forgetting handling — a framing you don't engage. Differentiate: your switch tracker *dates* the switch and *re-identifies the generator*, not just re-optimizes a policy. |
| **Migration-Learning FH Anti-Continuous-Change Jamming** (56e19f6a) | IEEE ICECE 2022 | Transfer across changing jamming (exp15/18) | ⚪ | One-line cite alongside d3c05c97 as the transfer-learning approach to non-stationary jamming. |
| **RL Adaptation of FH Interval for Radar Anti-Jamming** (d99fb6ba) | IEEE TVT 71(12), 2022 | RL hopper (radar domain) | ⚪ | Cite to show breadth of RL-anti-jamming; note domain (radar PRI) differs from comms hop prediction. |
| **FHS Search Algorithm Based on DRL** (721e61fc) | IEEE IWSDA 2025 | RL that *constructs* q-ary FHS (vs your rl_hopper generator) | ⚪ | Bridge citation: "RL has been used to *design* low-correlation FHS [721e61fc]; OTS uses RL adversaries only as red-team emitters to stress the analyzer." Links to the wide-gap construction cluster (§D). |

---

## C. Game theory / predictability boundary (Theorem 3, exp16/17/28) — corroboration

| Paper | Venue | Touches | Threat | How it helps |
|---|---|---|---|---|
| **Wide-Gap FH Against Smart Tracking Jamming via Constant-Sum Game** (cce9ff26) | IEEE TVT 75(10), 2026 | Your Theorem 3 (barrage/uniform optimal vs unpredictable) + PSRO equilibrium | 🟢 | **Cite for you.** Their Nash analysis independently reaches "against a well-randomized hopper the jammer collapses toward partial-band/uniform" — corroborates your equilibrium finding from the other side. Also: their "frequency concentration effect" (WGFHS next-hop set is a *subset* → implicit predictability) is an angle OTS *could* exploit; name it as future work. |

---

## D. Wide-gap / No-Hit-Zone / Orthogonal FHS construction — scope gap

These **design** sequences with correlation/gap properties; OTS **analyzes** them. Different subfield, but together they expose a **library coverage gap**: OTS's 42 families include no wide-gap or NHZ/LHZ FHS expert, yet these are standard structured military sequences.

| Paper | Venue | Use |
|---|---|---|
| **No-Hit-Zone FHS Set Design: Small/Large/Flexible Gap** (8b4fa167) | IEEE TVT 75(10), 2026 | ⚪ Cite as the NHZ+wide-gap design line; note OTS would route these to 'unknown' today. |
| **Orthogonal Wide-Gap FHS via Permutation Matrix** (184edc15) | IEEE TVT 75(8), 2026 | ⚪ Same cluster; the construction OTS's library lacks an expert for. |
| **New Constructions of Optimal Wide-Gap Low-Hit-Zone FHS Sets** (00002657) | Adv. Math. Commun. 28, 2027 | ⚪ Theory-side cite. |
| **Constructions of Optimal Wide-Gap & Low-Hit-Zone FHS** (20bcbd79) | IEICE Trans. Fund. (letter), 2025 | ⚪ Same. |

**Action:** add one sentence to Limitations ("OTS has no expert for wide-gap/NHZ FHS families [8b4fa167,184edc15,00002657,20bcbd79]; such sequences are currently handled by the none-of-the-above class") — or, stronger, add one WGFHS expert + a short experiment to close the gap and cite the cluster as *motivation*.

---

## E. Front-end detection / parameter estimation — complementary

| Paper | Venue | Use |
|---|---|---|
| **STFT + CenterNet FH Detection for Complex EMI** (b4a73368) | IEEE Access 11, 2023 | ⚪ Complementary, not competing. Cite as the detection/TF-estimation front end that feeds a system like OTS (you abstract this away into the detection-level observation stream). Useful to cite in iq.py/recordings.py framing. |
| **Software-Based Evaluation of Pseudorandom FH (LFSR vs ML interception)** (e98de68d) | Naukovyi Visnyk NHU, 2026(2) | 🟢 Minor corroboration: independently finds LFSR-FHSS is interceptable by ML — supports your "deterministic families are crackable" claim. Low-weight cite. |

---

## F. LPWAN / networking FH — mostly orthogonal (field-awareness only)

| Paper | Venue | Use |
|---|---|---|
| **A Survey on LR-FHSS** (b1926153 / dd7d929d, identical) | Sensors 2026, 26, 6843 | ⚪ Cite once for LR-FHSS background; relevant to your exp53 LoRaWAN. Note it surveys *network/PHY optimization*, not adversarial prediction. |
| **Reliability Enhancement of LR-FHSS via Adaptive FH (DFH)** (1234d6f8) | ACM TOSN 22(6), 2026 | ⚪ Cite alongside the survey for the adaptive-LR-FHSS angle behind exp53. |
| **Epidemic Modeling for Multi-Hop Broadcasts in Random FH Ad Hoc Networks** (008a36a7) | J. Commun. Inf. Netw. 11(1), 2026 | ⚪ Orthogonal (network broadcast dynamics). Optional single cite if you discuss uncoordinated/random FH. |

---

## Priority actions (from this map)

1. **🔴 Add d1424dbf (ICOIN 2026) as a baseline on exp45** (same Mavic 3 Pro) and write the training-free-vs-trained-DDPG differentiation. This is the single most important gap.
2. **🔴 Cite b0eab9d4 (HT-HMM chaotic) and 03ab9437 (JSAC, jamming-vs-AI)** and write their differentiation lines; concede the chaotic boundary, claim the PSRO *measurement*.
3. **🟡 Demote the RL layer**: cite the B-cluster (955e5e96, 3d875c2d, 34429662, d3c05c97, d99fb6ba, 56e19f6a, 721e61fc) as "RL anti-jamming is well-studied," pivot RL novelty to the exploitability certificate + memorization negative result.
4. **🟢 Cite cce9ff26 (constant-sum game) for you** — independent corroboration of Theorem 3 / the equilibrium.
5. **⚪ Add the wide-gap/NHZ coverage-gap sentence** (cluster D) to Limitations, or close it with one WGFHS expert.
6. **Still-missing external cites** to add by hand: d'Ascoli 2022 + transformers-predict-PRNG 2025 (zero-shot framing); Bluetooth clock/hop recovery (intercept-predict ancestor).

---

### Reference list (as read from the supplied PDFs)

- J. Qi, H. Zhang, X. Qi, M. Peng, "DRL Based Hopping Strategy for Wideband Anti-Jamming Wireless Communications," *IEEE Trans. Veh. Technol.*, 73(3), Mar. 2024.
- "Design of Intelligent FH Anti-Continuous-Change Jamming System Based on Migration Learning," *IEEE ICECE*, 2022, DOI 10.1109/ICECE56287.2022.10048652.
- J. Zhang, X. Wu, J. Hu, "Fast Adaptive Anti-Jamming Channel Access via Deep Q-Learning and Coarse-Grained Spectrum Prediction," *IEEE Trans. Veh. Technol.*, 75(6), Jun. 2026.
- "Frequency Hopping Sequences Search Algorithm Based on Deep Reinforcement Learning," *IEEE IWSDA*, 2025, DOI 10.1109/IWSDA67899.2025.11457420.
- "Intelligent anti-jamming decision-making of FH communication based on Q-learning in complex electromagnetic environment," *China Communications*, 23(2), 2026, pp. 181–194.
- M. S. Arif, Y. Shen, S. Muhaidat, P. C. Sofotasios, "Outsmarting the Smart: Intelligent Jamming Strategies Against AI-Empowered Anti-Jamming Frameworks," *IEEE J. Sel. Areas Commun.*, 44, 2026.
- "Predictive Modeling of Frequency Hopping Signals via Deep Reinforcement Learning," *IEEE ICOIN*, 2026, DOI 10.1109/ICOIN68469.2026.11480657.
- Ailiya, W. Yi, P. K. Varshney, "Adaptation of Frequency Hopping Interval for Radar Anti-Jamming Based on Reinforcement Learning," *IEEE Trans. Veh. Technol.*, 71(12), Dec. 2022.
- "Anti-jamming in Frequency-hopping Communication Systems via Reinforced Continual Learning," *IEEE VTC2025-Fall*, DOI 10.1109/VTC2025-Fall65116.2025.11309890.
- M. Deng, Y. Zhou, X. Lao, Z. Yao, "Nonlinear hop frequency prediction based on HT-HMM in navigation confrontation scenarios," *IEEE VTC2025-Fall*, 2025.
- J. Zhu, A. Wang, W. Wu, Z. Zhao, Y. Xu, R. Lei, K. Yue, "Deep-Learning-Based Recovery of Frequency-Hopping Sequences for Anti-Jamming Applications," *Electronics*, 12(3):496, 2023.
- D. Song, F. Wang, S. Wang, "Wide-Gap Frequency Hopping Against Smart Tracking Jamming via Constant-Sum Game," *IEEE Trans. Veh. Technol.*, 75(10), Oct. 2026.
- D. Song, H. Wang, F. Wang, S. Wang, "Optimal No-Hit-Zone FHS Set Design: Small, Large, or Flexible Hopping Gap," *IEEE Trans. Veh. Technol.*, 75(10), Oct. 2026.
- D. Song, H. Wang, S. Wang, "Construction of Orthogonal Wide-Gap FHS Sets Based on Permutation Matrix," *IEEE Trans. Veh. Technol.*, 75(8), Aug. 2026.
- X. Chen, A. R. Adhikary, C. Fan, U. Parampalli, "New Constructions of Optimal Wide-Gap Low-Hit-Zone Frequency-Hopping Sequence Sets," *Adv. Math. Commun.*, 28, 2027.
- Q. Wen, H. Han, Q. Li, P. Li, "Constructions of Optimal Wide-Gap and Low-Hit-Zone Frequency-Hopping Sequences," *IEICE Trans. Fundamentals* (letter), 2025.
- Z. Chen, Y. Shi, Y. Wang, X. Li, X. Yu, Y. Shi, "Unlocking Signal Processing With Image Detection: A FH Detection Scheme for Complex EMI Environments Using STFT and CenterNet," *IEEE Access*, 11, 2023.
- V. V. Hnatushenko, I. S. Laktionov, I. M. Udovyk, "Software-Based Evaluation of Pseudorandom Frequency-Hopping for Wireless Infocommunication Cybersecurity," *Naukovyi Visnyk NHU*, 2026(2).
- X. Ni, H. Sun, "UAV Frequency-Hopping Signal Recognition: A Survey on Collaborative Methods of Feature Extraction and Deep Models," *IEEE ICSP*, 2026.
- R. Sanchez-Vital et al., "A Survey on LR-FHSS: State of the Art and Future Directions," *Sensors*, 26(21):6843, 2026.
- F. Yu et al., "Reliability Enhancement of LR-FHSS via Adaptive Frequency Hopping," *ACM Trans. Sensor Netw.*, 22(6), Art. 68, Nov. 2026.
- J. Liu, X. Xie, R. Han, J. Wang, L. Bai, G. Shi, "Epidemic Modeling for Multi-Hop Broadcasts in Random Frequency Hopping Ad Hoc Networks," *J. Commun. Inf. Netw.*, 11(1), Mar. 2026.

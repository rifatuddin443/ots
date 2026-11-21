# Literature Survey: Novelty check of the 19 planned OTS / FH-EW components (Rev-3 list + DL/RL list)

**Date:** 2026-11-21 | **Papers Found:** ≈190 screened (Consensus + web), 82 retained in the table below | **Date Range:** 2014–2026 for application work; seminal works from 1959 on | **Search Queries:** 29 run (8 on Consensus, which indexes Semantic Scholar and OpenAlex, plus 21 web searches); a ninth Consensus query was rate-limited, and 9 of 33 planned arXiv/S2/DBLP queries were attempted before the network proxy blocked them (see `search_log.json`)

> **Scope.** The question asked: is each planned component novel, or is it already in the literature? Every method in both lists has a published ancestor. The live question is therefore whether its **application to passive frequency-hopping (FH) electronic warfare (EW)** is new. The verdict scale matches the earlier audit in `reports/OTS novelty claims audit.md`:
> **NOVEL**: no close precedent found. **NOVEL-IN-APPLICATION**: the method is published but was not found applied to FH-EW. **CONCEPT PRE-EMPTED**: the core idea already exists in an adjacent EW setting, so it must be cited and the claim narrowed. **NOT NOVEL**: a direct precedent exists. **NOT A NOVELTY CLAIM**: a baseline, a validation or an artefact; worth building, but it earns rigour rather than novelty.

---

## Verdict at a glance

| # (Rev-3) | # (DL/RL) | Component | Verdict | Closest prior work | Status on branch `claude/novel-rl-psro` |
|---|---|---|---|---|---|
| 1 | 3 | Active probing as an info-gain reactivity test, V = I(A;O\|x) − λc | **CONCEPT PRE-EMPTED in radar; NOVEL-IN-APPLICATION for FH.** The strongest remaining claim, but it must be narrowed | Krishnamurthy et al. 2020 (probing a radar to test whether it is cognitive); Wang et al. 2025 ("active induction" of a jammer); cost-aware active hypothesis testing (Chernoff 1959; Naghshvar & Javidi 2013; Vershinin et al. 2025/26) | absent |
| 2 | – | Online conformal layer (SAOCP / DtACI / ACI over APS/RAPS) | **NOT NOVEL as method; NOVEL-IN-APPLICATION (narrow)** | Gibbs & Candès 2021/2024; Bhatnagar et al. 2023; online CP in wireless (Cohen/Park/Simeone 2023; Zecchin & Simeone 2024); Hajihashemi et al. 2024 | **partial**: ACI + APS already in `fhew/conformal.py`; SAOCP, DtACI and RAPS absent |
| 3 | 7 | Global PSRO exploitability certificate | **NOT NOVEL as method; NOVEL-IN-APPLICATION.** No PSRO paper found for FH or radar anti-jamming, but "anti-jamming never reports exploitability" is false | Lanctot et al. 2017; McAleer et al. 2022; Li et al. 2022 (deep CFR on an FA radar game, which uses exploitability); Zou et al. 2022 (double oracle in anti-jamming power allocation); NFSP radar games (Li 2022, Geng 2023/24) | **implemented**: `fhew/rl/psro.py` |
| 4 | 6 | L0 GAT + Kalman multi-emitter sorter | **NOT NOVEL as method; weak NOVEL-IN-APPLICATION** (crowded field) | GNN radar deinterleaving (Caré 2026; Chen 2025; Qi 2025; Zhang 2024, 2026); metric-learning deinterleaving (Agnihotri 2026); FH network-station sorting by clustering/NN; GNN tracking (Brasó & Leal-Taixé 2020; Liang & Meyer) | absent |
| 5 | 8 | Mamba-2 encoder + embedding-distance open-set score | **NOT NOVEL.** Mamba is already used for RF; embedding-distance open-set RF is crowded; "zero-shot" is already taken by Tao et al. 2025 | MAMCA 2024; ConvMamba (Mamba2) 2025; Mamba spectrum prediction 2025; DMAE open-set 2024; Tao et al. ICML 2025 | absent |
| 6 | 5 | Exact MILP/DP allocator + MLP head | **NOT A NOVELTY CLAIM** (validation + learning-to-optimize ablation) | Sun et al. 2018 (learning to optimize); textbook 0/1-knapsack DP | absent |
| 7 | – | Real `gymnasium.Env` + registration | **NOT NOVEL as a category** (RFRL Gym exists); NOVEL-IN-APPLICATION only if scoped to FH emitter ID/prediction with a P_d/P_fa sensor | RFRL Gym (Rosen et al. 2023), its multi-agent extension (CCNC 2025) | partial: `fhew/rl/env.py` is a custom env, not a `gymnasium.Env` |
| 8 | – | Held-out red-team adversaries | **NOT A NOVELTY CLAIM** (evaluation protocol). "Cognition masking" is a published concept | Pattanayak, Krishnamurthy & Berry 2022 (cognition masking); decoy channels vs reactive jammers (Du 2024; Huynh 2022) | partial |
| 9 | 4 | PPO / CVaR-PPO jammer + spot/barrage/softmax/split-CP+CRC baselines | **NOT A NOVELTY CLAIM** (baselines). The "split-CP+CRC breaks under adaptation" result is a useful empirical point, not a new idea | DRL jammers (Li 2024; Zhang 2025 TIFS; Gao 2019); CVaR-PPO (Ying et al. 2022); CRC (Angelopoulos et al. 2024); Barber et al. 2023 | **implemented**: `fhew/rl/jammer.py` (PPO + CVaR-PPO); CP/CRC baselines absent |
| 10 | – | Fixed-Share regret proposition + empirical per-class regret | **NOT NOVEL.** The bound is Herbster & Warmuth 1998 | Herbster & Warmuth 1998; Koolen & de Rooij 2013 | partial |
| 11 | – | TD-MPC2 adaptive expert | **NOT NOVEL as method**; application not found; correctly lowest priority | Hansen et al. 2024 | stand-in only |
| – | 1 | Neural next-hop predictor expert (Transformer/Mamba/GRU) | **NOT NOVEL** (FH prediction with neural nets is established); essential as a baseline | LSTM (Li 2020); CNN-GRU (Zhu 2023); TCN-GRU (IEICE 2024); Strickland 2023; Tao et al. 2025; Tao & Barkeshli 2026 | absent |
| – | 2 | RL adversaries (DQN/PPO hoppers, reactive refit) | **NOT NOVEL** (DRL anti-jamming FH is a large literature) | Jia et al. 2024 survey; Ak & Brüggenwirth 2019; Wang 2022; Sagduyu 2025 | **implemented**: `fhew/rl/hopper.py` (PPO hopper + EXP3 online hopper) |

**Bottom line:** none of the 19 items is novel as an algorithm. Only #1, the interventional probe that tests whether an emitter is reactive, keeps a real novelty claim, and even #1 has close conceptual precedents that must be cited (revealed-preference probing of cognitive radars; "active induction" in radar–jammer games; cost-aware active hypothesis testing). #2, #3, #4 and #7 are defensible as "first in FH-EW, to our knowledge", which is how the existing audit already frames most of OTS. Everything else is baseline, validation or artefact work. That work is still worth doing for a Q1 submission because it answers reviewer questions, but it should not appear in the contribution list.

---

## Paper Summary Table

Citations are as reported by Consensus/Semantic Scholar on 2026-11-21 ("–" = not reported). "Comp." names the component(s) the paper bears on.

| # | Title | Authors | Year | Venue | Citations | Notes |
|---|-------|---------|------|-------|-----------|-------|
| 1 | [Sequential design of experiments](https://doi.org/10.1214/aoms/1177706205) | H. Chernoff | 1959 | Ann. Math. Stat. | – | **Seminal.** Origin of active hypothesis testing. Comp. 1 |
| 2 | [Active sequential hypothesis testing](https://consensus.app/papers/details/w:44524ea0-865e-402c-9336-e0645c696dd6/?utm_source=claude_desktop) | M. Naghshvar, T. Javidi | 2013 | Annals of Statistics | 298 | **Seminal.** Info-acquisition-rate bounds. Comp. 1 |
| 3 | [On Cost-Aware Designs for Sequential Hypothesis Testing](https://consensus.app/papers/details/w:9628ccc1-c7af-4d16-9bce-ed8cfd9bb829/?utm_source=claude_desktop) | G. Vershinin et al. | 2025 | arXiv | 1 | Optimal policy maximises *expected info gain / expected cost*; this is the principle behind V = I − λc. Comp. 1 |
| 4 | [Active Sequential Hypothesis Testing With Non-Homogeneous Costs](https://consensus.app/papers/details/w:b5f8bc20-ef07-4f53-9c91-8773028e0589/?utm_source=claude_desktop) | G. Vershinin et al. | 2026 | ICASSP | 4 | Shows the per-step "bit-per-buck" rule (the V_probe form) can be suboptimal; use the ratio of expectations. Comp. 1 |
| 5 | [Evasive Active Hypothesis Testing](https://consensus.app/papers/details/w:40fa8973-a030-4beb-a98e-34988a393522/?utm_source=claude_desktop) | M.-C. Chang et al. | 2021 | IEEE JSAIT | 9 | Formalises the cost of an adversary learning from your sensing actions, i.e. the λc exposure term. Comp. 1 |
| 6 | [Identifying Intelligent Processes via Online Sequential Testing](https://consensus.app/papers/details/w:a86de414-7aa1-4b7f-b5e4-a968e3302b3a/?utm_source=claude_desktop) | A. Das et al. | 2026 | arXiv | 1 | Probe design + sequential identification of a hidden model (LLMs); probe library as weighted set cover. Comp. 1 |
| 7 | [Active Hypothesis Testing in Unknown Environments Using RNNs and Model-Free RL](https://consensus.app/papers/details/w:67f68774-1c26-4bfb-9167-08e72cab7a0a/?utm_source=claude_desktop) | G. Stamatelis et al. | 2023 | EUSIPCO | 10 | Learned (DRL) probing policy for active testing. Comp. 1 |
| 8 | [Identifying Cognitive Radars – Inverse RL using Revealed Preferences](https://arxiv.org/abs/1912.00331) | V. Krishnamurthy, D. Angley, R. Evans, B. Moran | 2020 | IEEE TSP | – | **Closest precedent for #1.** "Us" actively probes an adversary radar to test whether it is cognitive (a constrained utility maximiser) |
| 9 | [Adversarial Radar Inference: Inverse Tracking, Identifying Cognition and Designing Smart Interference](https://arxiv.org/abs/2008.01559) | V. Krishnamurthy et al. | 2020 | arXiv | – | Extends #8 to designing interference that reveals cognition. Comp. 1 |
| 10 | [How can a Cognitive Radar Mask its Cognition?](https://arxiv.org/abs/2110.08608) | K. Pattanayak, V. Krishnamurthy, C. Berry | 2022 | ICASSP | – | Origin of the "cognition-masking" adversary in red-team #8. Comp. 1, 8 |
| 11 | [How can a Radar Mask its Cognition? (journal)](https://arxiv.org/abs/2210.11444) | K. Pattanayak, V. Krishnamurthy, C. Berry | 2022 | arXiv | – | Small deliberate sub-optimality defeats the revealed-preference detector. Comp. 8 |
| 12 | [Radar Intelligent Game Anti-Jamming Strategy Optimisation Based on Jamming Behaviour Inference and Active Induction](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/rsn2.70021) | Y. Wang, X. Fu, J. Dong, Z. Zhao | 2025 | IET RSN | – | Radar emits "inductive" cover pulses to infer and steer a jammer's decisions: active probing of an adaptive opponent. Comp. 1 |
| 13 | [Deception Against Reactive Jammer: DRL for Adaptive Anti-Jamming](https://consensus.app/papers/details/w:4544e5f3-fcac-4067-82c9-254fc67b17f6/?utm_source=claude_desktop) | X. Cao et al. | 2026 | ICC | 0 | DQN picks a deception window, *observes the jammer's reaction*, then picks a mode. A probe → reaction loop, aimed at throughput rather than identification. Comp. 1 |
| 14 | [Detection of Jamming Attacks via Source Separation and Causal Inference](https://consensus.app/papers/details/w:bd2e8a8d-3fc7-424d-88a9-11cfae619d47/?utm_source=claude_desktop) | L. Arcangeloni et al. | 2023 | IEEE TCOM | 26 | **Passive** causal (transfer-entropy) detection of reactive jammers; the natural passive baseline for #1 |
| 15 | [Reactive Jamming Detection Based on Hidden Markov Model](https://consensus.app/papers/details/w:8bd3f1ce-ddc5-4d17-bac0-ba72a72c59d4/?utm_source=claude_desktop) | L. Zhang et al. | 2022 | ICCC | 6 | Passive HMM reactive-jammer detection. Comp. 1 |
| 16 | [Proactive Behavior-Aware Anti-Jamming: SAC against Reactive Jammers](https://consensus.app/papers/details/w:4565215c-f555-4329-a3a0-c11c8ca844d9/?utm_source=claude_desktop) | H. Tang et al. | 2026 | PIMRC | 0 | Learns a reactive jammer's sensing behaviour implicitly. Comp. 1 |
| 17 | [Co-Evolving Zero-Day Jamming: Adaptive Attack Synthesis and GAT-Based Online Detection](https://consensus.app/papers/details/w:19225920-f696-4825-890d-3f4ef7f5e7fa/?utm_source=claude_desktop) | G. Aissou et al. | 2026 | arXiv | 0 | RL jammer infers detector state *by hypothesis testing* (the mirror image of #1); GAT detector. Comp. 1, 4, 8 |
| 18 | [A Unified Game-Theoretic Approach to Multiagent RL (PSRO)](https://arxiv.org/abs/1711.00832) | M. Lanctot et al. | 2017 | NeurIPS | – | **Seminal.** PSRO. Comp. 3 |
| 19 | [Anytime PSRO for Two-Player Zero-Sum Games](https://consensus.app/papers/details/w:67b228af-24bd-4cfe-a1e1-7f536cb4fc63/?utm_source=claude_desktop) | S. McAleer et al. | 2022 | arXiv | 37 | Exploitability can rise between DO iterations; ADO/APSRO fix this. Comp. 3 |
| 20 | [Policy Space Response Oracles: A Survey](https://consensus.app/papers/details/w:2a63c8e2-0e75-4363-ac47-07fba68e7484/?utm_source=claude_desktop) | A. Bighashdel et al. | 2024 | IJCAI | 40 | Survey; lists no EW application. Comp. 3 |
| 21 | [Global Policy-Space Response Oracles for Two-Player Zero-Sum Games](https://consensus.app/papers/details/w:53b7ed25-9f2e-499b-99c8-345bb7a6d469/?utm_source=claude_desktop) | J. Zhang et al. | 2026 | arXiv | 0 | Population-exploitability-driven expansion ("Global PSRO" is now a taken name). Comp. 3 |
| 22 | [Reevaluating Policy Gradient Methods for Imperfect-Information Games](https://consensus.app/papers/details/w:d0eb7611-2ff0-484c-a13a-9823ca5a0896/?utm_source=claude_desktop) | M. Rudolph et al. | 2025 | ICLR | 17 | Plain PPO matches FP/DO/CFR-based DRL on exact exploitability, so self-play PPO must be included as a baseline. Comp. 3, 9 |
| 23 | [Counterfactual Regret Minimization for Anti-Jamming Game of Frequency Agile Radar](https://consensus.app/papers/details/w:e8258c84-6d04-4153-bcec-184f8b88a644/?utm_source=claude_desktop) | H. Li et al. | 2022 | IEEE SAM | 24 | Radar–jammer extensive-form game solved by deep CFR; **uses exploitability** as its metric. Comp. 3 |
| 24 | [Neural Fictitious Self-Play for Radar Antijamming Dynamic Game With Imperfect Information](https://consensus.app/papers/details/w:ecaa91c3-2cf2-4ad6-acda-8f95e96d61b1/?utm_source=claude_desktop) | K. Li et al. | 2022 | IEEE TAES | 65 | Approximate NE strategies via NFSP in EW. Comp. 3 |
| 25 | [Radar and Jammer Intelligent Game under Jamming Power Dynamic Allocation](https://consensus.app/papers/details/w:3b65254a-3ef9-472a-9fd7-3fb557bf11f0/?utm_source=claude_desktop) | J. Geng et al. | 2023 | Remote Sensing | 44 | NFSP; jammer *power allocation* in the game. Comp. 3, 6 |
| 26 | [Multiagent RL for Antijamming Game of Frequency-Agile Radar](https://consensus.app/papers/details/w:66fa04b9-2660-4128-b927-fffef4020003/?utm_source=claude_desktop) | J. Geng et al. | 2024 | IEEE GRSL | 28 | NFSP-DDPG; multi-channel jammer power. Comp. 3 |
| 27 | [Equilibrium Approximating and Online Learning for Anti-Jamming Game of Satellite Communication Power Allocation](https://consensus.app/papers/details/w:e9bfd44c-ab08-412e-8977-a605f082cbaa/?utm_source=claude_desktop) | M. Zou et al. | 2022 | Electronics | 10 | **Double oracle (DO-SINR)** in an anti-jamming Blotto game. Comp. 3 |
| 28 | [Know Thy Enemy: Opponent Modeling-Based Anti-Intelligent Jamming Beyond Equilibrium](https://consensus.app/papers/details/w:51462f2e-e884-4db7-99ae-c1fc8e030603/?utm_source=claude_desktop) | W. Li et al. | 2022 | IEEE WCL | 19 | Best response vs NE against an adaptive jammer. Comp. 1, 3 |
| 29 | [Learning an Opponent-aware Anti-jamming Strategy via Online Convex Optimization](https://arxiv.org/abs/2604.11016) | L. Liu, W. Pu, Y. Li, Z.-Q. Luo | 2026 | arXiv | – | History-dependent jammer modelling with regret bounds. Comp. 1, 3, 10 |
| 30 | [Game Theory and RL for Anti-Jamming Defense: Current Research, Challenges, Solutions](https://consensus.app/papers/details/w:0496a5bf-2fd2-42c1-8402-3005fd22ea32/?utm_source=claude_desktop) | L. Jia et al. | 2024 | IEEE COMST | 99 | Survey; mentions no PSRO, exploitability or conformal methods. Comp. 2, 3, 9 |
| 31 | [Cooperative Jamming Over DRL-Based Frequency Hopping: One-Leader Multi-Follower Stackelberg](https://consensus.app/papers/details/w:d1f06e77-bf4d-4c2a-8b33-f91b0be02120/?utm_source=claude_desktop) | J. Zhang et al. | 2025 | IEEE TIFS | 8 | Learned (HDRL) jammers vs DRL FH users. Comp. 9, DL/RL-2 |
| 32 | [Intelligent Jamming Strategy for Wireless Communications Based on Game Theory](https://consensus.app/papers/details/w:3cff7197-5a9f-4b5b-88bb-5fff19bb3581/?utm_source=claude_desktop) | Y. Li et al. | 2024 | IEEE Access | 14 | DQN jammer from ACK/modulation observations. Comp. 9 |
| 33 | [Joint Power and Hopping Rate Adaption Against Follower Jammer Based on DRL](https://consensus.app/papers/details/w:ec9a7ccc-8f73-4ca1-8acc-5ef09511c5f5/?utm_source=claude_desktop) | R. Wang et al. | 2022 | Trans. ETT | 7 | DRL FH vs follower jammer. DL/RL-2 |
| 34 | [Avoiding Jammers: A Reinforcement Learning Approach](https://arxiv.org/abs/1911.08874) | S. Ak, S. Brüggenwirth | 2019 | arXiv | – | DQN/LSTM learned hoppers. DL/RL-2 |
| 35 | [How to Combat Reactive and Dynamic Jamming Attacks with RL](https://arxiv.org/abs/2510.02265) | Y. Sagduyu et al. | 2025 | arXiv | – | RL transmitter vs reactive jammer. DL/RL-2 |
| 36 | [Adaptive Conformal Inference Under Distribution Shift](https://consensus.app/papers/details/w:455f856a-ac3d-4ab7-ba55-e40a4e847dae/?utm_source=claude_desktop) | I. Gibbs, E. Candès | 2021 | NeurIPS | 799 | **Seminal** ACI. Comp. 2 |
| 37 | [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts (DtACI)](https://consensus.app/papers/details/w:a57df271-46ae-4b0d-b6cd-b695ed74faa3/?utm_source=claude_desktop) | I. Gibbs, E. Candès | 2022/2024 | arXiv / JMLR | 269 | DtACI. Comp. 2 |
| 38 | [Improved Online Conformal Prediction via Strongly Adaptive Online Learning (SAOCP)](https://consensus.app/papers/details/w:6ce003b9-1393-42a0-99db-1da5c7ca2388/?utm_source=claude_desktop) | A. Bhatnagar et al. | 2023 | ICML | 143 | SAOCP. Its own experiments already show the SAOCP-vs-ACI post-shift gain. Comp. 2 |
| 39 | [Classification with Valid and Adaptive Coverage (APS)](https://arxiv.org/abs/2006.02544) | Y. Romano, M. Sesia, E. Candès | 2020 | NeurIPS | – | **Seminal** APS score. Comp. 2 |
| 40 | [Uncertainty Sets for Image Classifiers using Conformal Prediction (RAPS)](https://arxiv.org/abs/2009.14193) | A. Angelopoulos et al. | 2021 | ICLR | – | **Seminal** RAPS score. Comp. 2 |
| 41 | [Conformal Risk Control](https://arxiv.org/abs/2208.02814) | A. Angelopoulos et al. | 2024 | ICLR | – | CRC; the batch-CRC baseline of #9 |
| 42 | [Conformal Prediction Beyond Exchangeability](https://consensus.app/papers/details/w:dacd439b-71f0-4bb9-9e7e-2a5996b27fcf/?utm_source=claude_desktop) | R. Foygel Barber et al. | 2023 | Ann. Statist. | 1015 | Coverage-loss bounds under drift; theory behind "split-CP breaks under adaptation". Comp. 2, 9 |
| 43 | [Multi-model Ensemble Conformal Prediction in Dynamic Environments](https://consensus.app/papers/details/w:f772cbeb-1e55-4eda-b850-829101d2e136/?utm_source=claude_desktop) | E. Hajihashemi et al. | 2024 | NeurIPS | 18 | Online model selection inside CP with strongly adaptive regret; very close to "SAOCP over a Fixed-Share mixture". Comp. 2, 10 |
| 44 | [Calibrating AI Models for Wireless Communications via Conformal Prediction](https://arxiv.org/abs/2212.07775) | K. Cohen, S. Park, O. Simeone et al. | 2023 | IEEE TMLCN | – | Wireless CP, including online/rolling CP. Comp. 2 |
| 45 | [Localized Adaptive Risk Control](https://arxiv.org/abs/2405.07976) | M. Zecchin, O. Simeone | 2024 | NeurIPS | – | Online risk control applied to wireless beam selection. Comp. 2, 9 |
| 46 | [Calibrating AI Models for Few-Shot Demodulation via Conformal Prediction](https://consensus.app/papers/details/w:f14b74cd-d833-48db-b382-7f7607275d92/?utm_source=claude_desktop) | K. Cohen et al. | 2023 | ICASSP | 62 | Set-valued demodulators. Comp. 2 |
| 47 | [Calibrating Wireless AI via Meta-Learned Context-Dependent Conformal Prediction](https://consensus.app/papers/details/w:44202b3a-4bcb-4e95-9804-fb51dd08937a/?utm_source=claude_desktop) | S. Yoo et al. | 2026 | IEEE TSP | 12 | CP under calibration–test shift in O-RAN. Comp. 2 |
| 48 | [SNR-group Conformal Learning for Automatic Modulation Recognition](https://consensus.app/papers/details/w:4605695d-a872-4870-a391-702f0881f29e/?utm_source=claude_desktop) | J. Pan et al. | 2026 | PIMRC | 0 | CP sets on RF signal classification. Comp. 2 |
| 49 | [Conformal Prediction: A Gentle Introduction](https://consensus.app/papers/details/w:0ecd3f50-2f27-46ae-a06a-534c7e829f8d/?utm_source=claude_desktop) | A. Angelopoulos, S. Bates | 2023 | FnT ML | 3468 | Reference text. Comp. 2 |
| 50 | [Blind Deinterleaving of Radar Pulse Sequences based on a Graph U-Net](https://consensus.app/papers/details/w:95ff2f64-2637-4fea-af28-73a855c91948/?utm_source=claude_desktop) | P. Caré et al. | 2026 | IEEE RadarConf | 0 | GNN separates pulses into emitter clusters (node and edge editing). Comp. 4 |
| 51 | [A Multi-View Attention Hypergraph Neural Network for Radar Emitter Signal Sorting](https://consensus.app/papers/details/w:8eed751e-eda8-417a-8783-70b8d71a22a2/?utm_source=claude_desktop) | H. Chen et al. | 2025 | IEEE SPL | 4 | Attention hypergraph sorter, with a "spatial" view. Comp. 4 |
| 52 | [Radar Emitter Sorting Based on Multi-Head ResGAT](https://consensus.app/papers/details/w:1df04014-ff18-4b31-ad0a-24caedc55520/?utm_source=claude_desktop) | L. Qi et al. | 2025 | Electronics Letters | 4 | **GAT** emitter sorting. Comp. 4 |
| 53 | [Radar Radiation Source Sorting Based on Spatio-Temporal GNN](https://consensus.app/papers/details/w:8a7eda55-ffd2-4635-9493-c70b6b1d0d9a/?utm_source=claude_desktop) | F. Zhang et al. | 2026 | GAIIS | 0 | GAT + Bi-LSTM sorter. Comp. 4 |
| 54 | [TR-RAGCN-AFF-RESS: A Method for Radar Emitter Signal Sorting](https://consensus.app/papers/details/w:43660c7f-2dce-45ae-9950-1ea82be9ec8c/?utm_source=claude_desktop) | Z. Zhang et al. | 2024 | Remote Sensing | 14 | Transformer + attention GCN sorter. Comp. 4 |
| 55 | [An Overview and Classification of ML Approaches for Radar Signal Deinterleaving](https://consensus.app/papers/details/w:a6988b83-310f-4cd0-b6bd-d01a14954347/?utm_source=claude_desktop) | L. Lesieur et al. | 2025 | IEEE Access | 24 | Survey. Comp. 4 |
| 56 | [Physics-guided Deep Metric Learning for Open-World Radar Pulse De-interleaving](https://consensus.app/papers/details/w:e1410eef-7181-4197-9d57-629051127a1a/?utm_source=claude_desktop) | V. Agnihotri et al. | 2026 | arXiv | 0 | Builds on Gunn et al.'s transformer metric learning; uses AoA continuity. Comp. 4, 5 |
| 57 | [FH network-station sorting with a neural network on FH description words](https://doaj.org/article/e15d01dd533940c89d04507e5860a878) | (IEEE Access) | 2021 | IEEE Access | – | FH-specific sorting, non-GNN. Comp. 4 |
| 58 | [Multi frequency-hopping network station sorting based on joint feature clustering](https://doaj.org/article/54acaa734b3841b292a2eaf1c97efec6) | (Tongxin Xuebao) | 2023 | J. on Communications | – | MeanShift clustering baseline for FH sorting. Comp. 4 |
| 59 | [Learning a Neural Solver for Multiple Object Tracking](https://arxiv.org/abs/1912.07515) | G. Brasó, L. Leal-Taixé | 2020 | CVPR | – | **Seminal** GNN edge classification for "same track" association. Comp. 4 |
| 60 | [MAMCA: Mamba-based Automatic Modulation Classification](https://arxiv.org/abs/2405.11263) | Y. Zhang et al. | 2024 | arXiv | – | First Mamba RF classifier. Comp. 5 |
| 61 | [ConvMamba (CNN + Mamba2) for long high-order modulation sequences](https://www.mdpi.com/2076-3417/15/17/9805) | – | 2025 | Applied Sciences | – | **Mamba-2** already used on RF. Comp. 5 |
| 62 | [Multi-scale Mamba for multi-band spectrum prediction](https://mdpi.com/2079-9292/14/18/3708) | – | 2025 | Electronics | – | Mamba for spectrum *prediction* (claims to be the first). Comp. 5 |
| 63 | [Mamba for Wireless Communications and Networking: Principles and Opportunities](https://arxiv.org/abs/2508.00403) | – | 2025 | arXiv | – | Survey. Comp. 5 |
| 64 | [Open-Set Radar Emitter Recognition via Deep Metric Autoencoder](https://consensus.app/papers/details/w:281ecc51-111f-4a33-b47b-217baa72b5ce/?utm_source=claude_desktop) | C. Yang et al. | 2024 | IEEE IoT-J | 31 | Metric-learning open-set emitter recognition. Comp. 5, DL/RL-8 |
| 65 | [Recognition of Unknown Radar Emitters With Machine Learning](https://consensus.app/papers/details/w:e00b9700-a83f-4d23-8b7f-4a70f93d45a5/?utm_source=claude_desktop) | S. Apfeld et al. | 2021 | IEEE TAES | 34 | Markov-chain vs LSTM unknown-emitter detection on emission sequences; very close to the H_0 vs learned-OOD question. DL/RL-8 |
| 66 | [Boundary-Aware Learning for Robust AMR (distance-based rejection)](https://consensus.app/papers/details/w:64505d83-c0a7-40c0-a048-c7d87019170e/?utm_source=claude_desktop) | Y. Li et al. | 2025 | IET RSN | 0 | Embedding-distance rejection of unseen classes. DL/RL-8 |
| 67 | [(How) Can Transformers Predict Pseudo-Random Numbers?](https://proceedings.mlr.press/v267/tao25a.html) | T. Tao, D. Doshi, D. S. Kalra, T. He, M. Barkeshli | 2025 | ICML | – | **Pre-empts "zero-shot" neural PRNG/hop prediction.** In-context LCG prediction with unseen (a, c, m). Comp. 5, DL/RL-1 |
| 68 | [Learning Pseudorandom Numbers with Transformers: PCGs, Curricula, Interpretability](https://arxiv.org/abs/2510.26792) | T. Tao, M. Barkeshli | 2026 | ICLR | – | Context length ∝ √m scaling law. DL/RL-1 |
| 69 | [LSTM-based Frequency Hopping Sequence Prediction](https://ieeexplore.ieee.org/document/9299717) | Li et al. | 2020 | WCSP | – | Neural FH prediction. DL/RL-1 |
| 70 | [Deep-Learning-Based Recovery of Frequency-Hopping Sequences for Anti-Jamming](https://mdpi.com/2079-9292/12/3/496) | Zhu et al. | 2023 | Electronics | – | CNN-GRU + transfer learning to new hoppers. DL/RL-1 |
| 71 | [TCN-GRU frequency hopping prediction](https://www.jstage.jst.go.jp/article/transfun/E107.A/9/E107.A_2023EAL2095/_article/-char/en) | – | 2024 | IEICE Trans. Fund. | – | Neural FH prediction. DL/RL-1 |
| 72 | [Predicting Jamming Systems Frequency Hopping Sequences Using ANNs](https://scholars.georgiasouthern.edu/en/publications/predicting-jamming-systems-frequency-hopping-sequences-using-arti/) | Strickland et al. | 2023 | SoutheastCon | – | Neural LFSR hop prediction + out-of-library decision. DL/RL-1 |
| 73 | [RFRL Gym: A RL Testbed for Cognitive Radio Applications](https://arxiv.org/abs/2401.05406) | D. Rosen et al. | 2023 | arXiv | – | **Gym-subclass RF env with jamming scenarios; the direct precedent for #7** |
| 74 | [A Multi-Agent RL Testbed for Cognitive Radio Applications](https://arxiv.org/abs/2410.21521) | – | 2025 | IEEE CCNC | – | Multi-agent RFRL Gym (RLlib). Comp. 7 |
| 75 | [Learning to Optimize: Training DNNs for Interference Management (arXiv title: "...for Wireless Resource Management")](https://arxiv.org/abs/1705.09412) | H. Sun et al. | 2018 | IEEE TSP | – | **Seminal** learned allocator. Comp. 6 |
| 76 | [Generalization of DRL for Jammer-Resilient Frequency and Power Allocation](https://arxiv.org/abs/2302.02250) | S. Kafle et al. | 2023 | arXiv | – | Joint freq/power allocation under jamming. Comp. 6, 9 |
| 77 | [Towards Safe RL via Constraining Conditional Value-at-Risk (CVaR-PPO)](https://arxiv.org/abs/2206.04436) | C. Ying et al. | 2022 | IJCAI | – | CVaR-PPO. Comp. 9 |
| 78 | Tracking the Best Expert (Fixed-Share) | M. Herbster, M. Warmuth | 1998 | Machine Learning | – | **Seminal.** The regret bound of #10. [link](https://mlanthology.org/mlj/1998/herbster1998mlj-tracking) |
| 79 | [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828) | N. Hansen, H. Su, X. Wang | 2024 | ICLR | – | Comp. 11 |
| 80 | [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060) | T. Dao, A. Gu | 2024 | ICML | – | Comp. 5 |
| 81 | [Defeating Super-Reactive Jammers With Deception Strategy](https://consensus.app/papers/details/w:7e700866-f070-4f76-b356-4f78e54a0840/?utm_source=claude_desktop) | N. V. Huynh et al. | 2022 | IEEE TWC | 31 | Deception vs reactive jammers. Comp. 8 |
| 82 | [Back-to-Back Coordination Learning for Deceiving Reactive Jammers](https://consensus.app/papers/details/w:9aea5de5-78c1-4170-989b-3ea0a5808e69/?utm_source=claude_desktop) | Y. Du et al. | 2024 | IET Comms | 1 | Decoy-channel trapping. Comp. 8 |

---

## Theme Clusters

### Theme 1: Probing an adaptive opponent to reveal its type (component #1)

**Summary**: Two separate lines of work meet here. Information theory has a mature theory of *active* sequential hypothesis testing (Chernoff 1959; Naghshvar & Javidi 2013). Its 2025–26 cost-aware versions show that the optimal action maximises expected information gain divided by expected cost (Vershinin et al.). That is precisely the shape of V_probe = I(A;O|x) − λc, but the papers also show the per-step "bit-per-buck" form can be suboptimal. In EW, Krishnamurthy and colleagues probe an adversary radar to test, by revealed preferences, whether it is cognitive. Pattanayak et al. then show how a radar masks its cognition. Wang et al. (2025) use "active induction" pulses to infer and steer a jammer. Reactive-jammer *detection* in wireless security is overwhelmingly passive (transfer entropy, HMMs, energy statistics).

**Key Papers**: Krishnamurthy et al. 2020; Pattanayak et al. 2022; Wang et al. 2025; Naghshvar & Javidi 2013; Vershinin et al. 2025/2026; Chang et al. 2021; Arcangeloni et al. 2023; Cao et al. 2026.

**Contribution**: The conceptual move "probe the opponent to test whether it adapts" exists for radars, with a utility-maximisation hypothesis class. Nothing found applies an *interventional reactive-vs-oblivious test to a frequency-hopping emitter* inside a passive identify–predict–jam pipeline, with exposure cost and a bandit probe scheduler.

### Theme 2: Online conformal prediction and its wireless applications (components #2, #9)

**Summary**: The online CP toolbox the plan names (ACI, DtACI, SAOCP, APS, RAPS, CRC) is entirely published, and Bhatnagar et al. (2023) already show SAOCP's advantage after a distribution shift. Simeone's group has moved CP and online risk control into wireless (demodulation, beam selection, O-RAN), and CP sets now appear in modulation recognition. Hajihashemi et al. (NeurIPS 2024) select among models inside online CP with strongly adaptive regret. That is structurally close to wrapping SAOCP around a Fixed-Share mixture.

**Key Papers**: Gibbs & Candès 2021/2024; Bhatnagar et al. 2023; Romano et al. 2020; Angelopoulos et al. 2021, 2024; Barber et al. 2023; Cohen et al. 2023; Zecchin & Simeone 2024; Hajihashemi et al. 2024; Pan et al. 2026.

**Contribution**: No paper found applies CP of any kind to FH next-hop prediction, jamming decisions, or prediction against an *adaptive adversary* in EW. The application is open; the methods are not.

### Theme 3: Game-solving for EW and anti-jamming (component #3)

**Summary**: Radar–jammer games are solved with NFSP (Li 2022 TAES; Geng 2023, 2024), deep CFR (Li 2022 SAM, which does report exploitability), Stackelberg/bi-level methods and MARL. A double oracle (DO-SINR) has been used for satellite anti-jamming power allocation (Zou 2022). PSRO itself is mature (Lanctot 2017; anytime and self-play variants), and Rudolph et al. (ICLR 2025) show plain PPO is competitive with DO/FP/CFR-based deep RL on exact exploitability.

**Key Papers**: Lanctot et al. 2017; McAleer et al. 2022; Bighashdel et al. 2024; Li et al. 2022 (×2); Geng et al. 2023/2024; Zou et al. 2022; Rudolph et al. 2025; Jia et al. 2024.

**Contribution**: No PSRO paper found for FH communications or radar anti-jamming, and none that evaluates a *modular* (non-end-to-end) identify-predict-allocate jammer by exploitability. The claim that "anti-jamming RL never reports exploitability" is false (Li 2022 SAM), and "Global PSRO" is now the name of an unrelated 2026 algorithm.

### Theme 4: Learned emitter sorting, open-set recognition and sequence encoders (components #4, #5, DL/RL-8)

**Summary**: GNN radar-pulse deinterleaving is a crowded 2024–26 topic: Graph U-Net, hypergraphs, ResGAT, spatio-temporal GAT and transformer metric learning. Open-set emitter recognition with embedding distances, prototypes and EVT is equally crowded. Mamba and Mamba-2 are already applied to modulation classification, spectrum prediction and channel prediction. FH network-station sorting remains mostly clustering- or NN-based.

**Key Papers**: Caré 2026; Chen 2025; Qi 2025; Zhang 2024/2026; Agnihotri 2026; Lesieur 2025; Yang 2024; Apfeld 2021; MAMCA 2024; ConvMamba 2025.

**Contribution**: Only narrow application gaps remain: a GAT "same-emitter" edge scorer specialised to FH *hops* with Kalman bearing/power tracks for moving emitters, and Mamba applied to FH next-hop prediction specifically.

### Theme 5: Neural and learned hop prediction, learned adversaries and learned jammers (DL/RL-1, DL/RL-2, #9)

**Summary**: Neural FH prediction (LSTM, CNN-GRU with transfer, TCN-GRU, ANN for LFSR) is established. Tao et al. (ICML 2025; ICLR 2026) show transformers predict LCG/PCG sequences in context, including for unseen parameters. DRL anti-jamming hoppers and DRL jammers, including jammers trained against DRL FH users (Zhang 2025 TIFS), are a large literature surveyed by Jia et al. (2024).

**Key Papers**: Li 2020; Zhu 2023; Strickland 2023; Tao et al. 2025; Tao & Barkeshli 2026; Zhang 2025; Li 2024; Wang 2022; Ak & Brüggenwirth 2019.

**Contribution**: These are necessary baselines and adversaries, not contributions. Their value for OTS is credibility: they answer "why not just train a net?" and "did you only test adversaries you wrote?"

### Theme 6: Environments, allocators and regret (components #6, #7, #10, #11)

**Summary**: RFRL Gym (Gym subclass, DSA + jamming) and its multi-agent RLlib extension already exist as open RF RL environments. Learning-to-optimize (Sun et al. 2018) is the standard template for a learned allocator head. The Fixed-Share regret bound is from 1998. TD-MPC2 is a general world-model method.

**Contribution**: An FH-specific Gymnasium/PettingZoo environment with a detection-level (P_d/P_fa) sensor and a generator library would differ in scope from RFRL Gym, but it is an artefact contribution, not a method contribution.

---

## Research Gaps

1. **No interventional test of emitter reactivity in FH-EW.** Cognition testing exists for radars, under a utility-maximisation hypothesis via revealed preferences. Reactive-jammer detection exists, but it is passive. No work found does three things together: (a) formalises that a reactive hopper is *observationally indistinguishable* from some oblivious hopper when no jamming happens (a non-identifiability statement); (b) identifies reactivity by a do-intervention, comparing post-probe with no-probe behaviour; (c) schedules probes by information per exposure cost.

2. **No exploitability evaluation of a modular EW pipeline.** EW game papers evaluate end-to-end NFSP/CFR policies. None treats a hand-structured identify–predict–allocate system as one player in a PSRO population and reports how much a fresh learned best-response hopper can still gain against it.

3. **No conformal guarantees on hop prediction, or under a best-response adversary.** Wireless CP targets benign calibration–test shift. Online CP's guarantee holds for arbitrary sequences, but its *efficiency* (set size) under a sequence *trained to inflate the sets* is unstudied anywhere found. An adaptive hopper is such a sequence.

4. **No FH-specific open RL environment.** RFRL Gym covers DSA and jamming at the channel-occupancy level. No environment found exposes emitter identification and hop prediction under a P_d/P_fa sensor, with a generator library, held-out adversaries and a two-sided (PettingZoo) interface.

5. **Neural hop predictors are never stress-tested like OTS.** No neural FH predictor is evaluated against a 1/M chance line with out-of-library generators, a CSPRNG control and an explicit detection-level channel. The in-context PRNG results (Tao et al.) have not been connected to RF.

6. **GNN association for FH hops of moving emitters.** GNN deinterleaving targets radar PDWs. FH network-station sorting with learned edge scoring and track continuity, as in the planned "mobile crossing pair" red-team, was not found.

---

## Cross-Domain Findings

- **Finding 1 (microeconomics → EW): revealed-preference probing.** Afriat-style revealed-preference tests detect whether a radar is a utility maximiser from probe/response pairs (Krishnamurthy et al. 2020). OTS's probe asks a weaker, cleaner question (does behaviour depend on my action?), so a direct interventional test is simpler and needs no utility model. Cite this line as the conceptual ancestor and use its cognition-masking counter-strategy (Pattanayak et al. 2022) as the red-team.

- **Finding 2 (information theory → probe scheduling): cost-aware active hypothesis testing.** Vershinin et al. (2025, 2026) prove that the cost-optimal policy maximises the *ratio* E[info]/E[cost] under the policy-induced action distribution, and that the per-step "bit-per-buck" rule can be far from optimal. V_probe = I − λc is a Lagrangian version of the same objective, so λ should be tuned against the ratio criterion, or the probe policy should simply be a cost-aware Chernoff test. Evasive active hypothesis testing (Chang et al. 2021) gives a principled model of the exposure term: the adversary learns from your probes.

- **Finding 3 (LLM evaluation → probe library design).** Das et al. (2026) split model identification into an outer probe-design problem (weighted set cover over hypothesis pairs) and an inner sequential test. The same decomposition fits OTS: design a small probe library that separates every (oblivious, reactive) pair in the bank, then run a sequential test over it.

- **Finding 4 (robot motion planning → opponent-aware CP).** Online CP sets around other agents' predicted motion are already used for planning (adaptive CP among dynamic agents; Conformal Decision Theory, Lekeufack et al. 2024, which `fhew` already uses). Hajihashemi et al. (2024) add online model selection with strongly adaptive regret. Together these make "SAOCP over the Fixed-Share mixture" a known pattern; the novel part is the adversarial evaluation (Gap 3).

- **Finding 5 (games/poker → EW): exploitability as the yardstick.** PSRO variants report exploitability against approximate best responses. Rudolph et al. (2025) show PPO self-play is a strong baseline on exact exploitability. In OTS, exploitability against RL best responses is a *lower bound* on true exploitability, so call it an "empirical exploitability estimate", not a "certificate".

- **Finding 6 (mechanistic interpretability → RF): in-context PRNG prediction.** Tao et al. show transformers learn LCG structure in context, with context length scaling as √m for PCGs. This gives the neural-expert ablation a principled baseline and a known failure scale.

---

## Innovation Proposals

### Proposal 1: Interventional reactivity identification for FH emitters (sharpened form of component #1)

**Description**: Prove that, in the absence of jamming, a reactive hopper is observationally equivalent to an oblivious one, so passive identification is impossible. Then identify reactivity with a do-intervention (probe vs no-probe), scheduled by a cost-aware Chernoff policy and stopped by an anytime-valid e-value test that reuses the e-process machinery in `fhew/stopping.py`.

**Feasibility**:
- Data: simulated; the generator library + `fhew/evasion.py` + `fhew/rl/hopper.py` already supply oblivious and reactive hoppers.
- Compute: CPU, minutes.
- Novelty: the strongest in the list. It differs from Krishnamurthy et al. in hypothesis class (dependence on the probe rather than utility maximisation), in signal model (discrete hops under a P_d/P_fa sensor) and in having explicit exposure cost and anytime validity. Venue fit: IEEE TSP / TIFS / TAES.
- Timeline: 2–3 weeks.

**Potential Weaknesses**: A masking hopper (Pattanayak-style) that reacts only with small probability can drive the test's power toward zero. Report the power-vs-masking-rate curve rather than hide it. The non-identifiability proposition is elementary causal inference, so present it as a short lemma, not a theorem. Exposure cost is modelled, not measured.

**Landing Plan**:
1. MVP: two-sample e-value test on next-hop distributions after probe vs no-probe slots, against the existing scripted reactive generator.
2. Add the cost-aware Chernoff probe scheduler and compare it with (a) random probing, (b) the per-step V = I − λc rule, (c) a passive transfer-entropy baseline (Arcangeloni et al. 2023).
3. Red-team with a cognition-masking hopper and a learned PPO hopper that is penalised for detectable reactivity.
- Success Metrics: detection delay vs exposure budget at fixed type-I error; power vs masking rate; passive-baseline power ≈ α (empirical confirmation of non-identifiability).
- Fallback Strategy: if the bandit scheduler adds nothing over periodic probing, keep the identifiability lemma and the e-value test, and report the scheduler as an ablation.

### Proposal 2: Conformal coverage and efficiency under a best-response hopper (combines components #2, #3 and #9)

**Description**: Use the PSRO loop to train hoppers whose reward is to *inflate the online conformal set*, or to break batch split-CP coverage. Then report that SAOCP/ACI keep long-run coverage, as their guarantee says, while their set size, and hence the jamming budget spent, rises by a measured "price of adaptivity". Split-CP+CRC fails outright under the same adversary.

**Feasibility**:
- Data: simulated.
- Compute: CPU; reuses `fhew/rl/psro.py` and `fhew/conformal.py`, plus SAOCP (~150 lines).
- Novelty: no paper found evaluates online CP efficiency against a *learned adversary optimising against the set itself*; existing work uses fixed shifts. This turns two "novel-in-application" components into one new empirical question. Venue fit: NeurIPS/ICML workshop on distribution-free UQ, or IEEE TIFS.
- Timeline: 2–3 weeks.

**Potential Weaknesses**: A strong enough adversary may make the result trivial (sets → all channels), so the interesting regime must be found by bounding the hopper's own cost, e.g. a link-quality constraint. RL best responses are approximate, so the reported inflation is a lower bound.

**Landing Plan**:
1. Add an SAOCP set head beside the existing ACI head; reproduce Bhatnagar-style post-switch behaviour as a sanity check (not a claim).
2. Define a hopper reward = mean set size (or miscoverage of split-CP), subject to a cost constraint; plug it into the existing PSRO oracle.
3. Report coverage, set size and denial rate vs PSRO iteration for split-CP+CRC, ACI, DtACI and SAOCP.
- Success Metrics: online methods hold coverage within the theoretical bound at every iteration; split-CP coverage drops below 1 − α; a quantified set-size inflation curve.
- Fallback Strategy: if the learned adversary cannot move set size, report robustness (also publishable) and pivot the set-inflation idea into a scripted worst case.

### Proposal 3: An FH-EW Gymnasium/PettingZoo benchmark with held-out red-team and exploitability protocol (combines #7, #8, DL/RL-1, DL/RL-2)

**Description**: Package the simulator as a registered `gymnasium.Env` (single-agent jammer view) plus a PettingZoo two-sided env, ship the generator library and a *held-out* red-team split, and define the evaluation protocol: top-1 vs 1/M, CSPRNG control, P_d/P_fa sweep, empirical exploitability. Include neural (Transformer/GRU) and DRL baselines.

**Feasibility**:
- Data: generated by the package.
- Compute: CPU.
- Novelty: an artefact differentiated from RFRL Gym by scope (emitter identification and prediction under a detection-level sensor, not channel-occupancy DSA). Venue fit: NeurIPS Datasets & Benchmarks, or IEEE TCCN/TMLCN.
- Timeline: 3–4 weeks.

**Potential Weaknesses**: Benchmarks are judged on adoption and realism, and all grounding parameters are currently assumed (as the existing audit notes). Without at least one real-signal validation, reviewers will discount it.

**Landing Plan**:
1. Wrap `fhew/rl/env.py` as `gymnasium.Env` with `gymnasium.register`; pass `gymnasium.utils.env_checker.check_env`.
2. Add a PettingZoo `ParallelEnv` for the two-sided game; freeze a held-out red-team split authored separately from the solver.
3. Publish baseline tables (OTS, neural expert, PPO/CVaR-PPO jammer, spot/barrage/follower).
- Success Metrics: `pip install` + `env.reset()/step()` works; baselines reproducible from seeds; an explicit comparison table against RFRL Gym's scope.
- Fallback Strategy: if a full benchmark paper is too much, ship the env as the paper's supplementary artefact and claim only "open, reproducible environment".

---

## What to change in the claims (practical summary)

- **Keep, but narrow:** #1. Write "to our knowledge, the first interventional reactivity test for FH emitters", and cite Krishnamurthy et al. 2020, Pattanayak et al. 2022, Wang et al. 2025 and cost-aware active hypothesis testing. Drop "no passive classifier can" unless you prove the non-identifiability lemma, which is cheap.
- **Keep as "first in FH-EW":** #2 (CP on hop prediction), #3 (PSRO on an FH pipeline) and #7 (FH-specific Gym env). Remove "anti-jamming RL almost never reports exploitability" (Li 2022 SAM does). Rename "Global PSRO" (taken by Zhang et al. 2026). Call the exploitability result an "empirical exploitability estimate", not a "certificate".
- **Move out of the contribution list into baselines/validation:** #5, #6, #8, #9, #10, #11 and DL/RL-1, 2, 5, 8. Building them is still recommended (#6, #9 and DL/RL-1 especially); they just are not novelty.
- **Deprioritise for novelty per unit effort:** #4 (GNN sorter, 2–3 weeks into a crowded field) and #5 (Mamba-2; "zero-shot" pre-empted by Tao et al.).
- **Fix the status column:** on this branch, #3 (PSRO), #9 (PPO/CVaR-PPO jammer), DL/RL-2 (PPO + EXP3 hoppers) and half of #2 (ACI+APS) are already implemented, not absent.

---

## References

See `references.bib` in this directory for BibTeX entries. Because the environment's proxy blocked the skill's own fetcher (arXiv, Semantic Scholar, DBLP and Crossref all returned 403), the entries were assembled from Consensus/Semantic Scholar metadata and publisher pages; fields not confirmed were left out rather than guessed.

---

**Generated**: 2026-11-21 16:59:17 UTC | **Tool**: literature-survey skill v1.0

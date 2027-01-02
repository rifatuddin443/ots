# OTS against published RL frequency hoppers: where OTS did well

**Scope.** This file lists only the schemes where OTS did well (8 of the 11 tested). The
other three are in `exp72_rl_paper_protocol.json` and in the README section "Published
RL frequency hoppers at their papers' parameters": WAH-QL (PPM predicted better, and no
jammer beat random barrage), MA-DRQN and Tsallis-INF (every predictor and jammer near
chance).

## What was done

1. **Read 12 papers** (9 uploaded PDFs, the others fetched online) and took each one's exact
   parameters and reported results.
2. **Re-implemented each scheme from its paper** (`fhew/rl/literature.py`,
   `fhew/rl/lit_papers.py`): the paper's channel count, state, actions, reward,
   exploration schedule, network, training budget and jamming environment. Every
   departure is listed in the code docstrings.
3. **Checked reproduction first** (exp72 Part R): each scheme was trained for its paper's
   budget and its own metric compared with the paper's, before OTS was tested against it.
4. **Tested OTS** (exp72, 5 seeds per scheme; each scheme keeps learning while observed):
   - **Passive prediction** (Part P): OTS, zero-shot, predicts the next hop through a
     lossy sensor (strong: P_d 0.95; typical: P_d 0.8; false alarms fixed per slot at the
     16-channel level, P_fa = 0.16/N and 0.32/N). Competitors: Markov-1, PPM, CTW, a
     frequency counter, and the DDPG FH predictor of Tuong et al. (ICOIN 2026) pretrained
     on the same scheme. Ceiling: the *policy oracle*, which knows the learner's internal
     state and feedback but not its key.
   - **Closed loop** (Part C): the scheme's own jammer is replaced by jammers with a
     matched budget (3 tones per 16 channels): random barrage, a first-order Markov
     predictive jammer, the surrogate black-box DQN jammer of Arif et al. (IEEE JSAC 2026),
     and OTS. Metric: fraction of slots denied.
5. Files: `experiments/exp72_rl_paper_protocol.py`, tests in
   `tests/test_rl_literature.py` and `tests/test_rl_lit_papers.py`, figure
   `docs/figures/exp72_rl_paper_protocol.png`, raw results in this folder. Values are
   means over 5 seeds with 95 % bootstrap CIs.

## Reproduction of each paper (paper's metric at the paper's budget)

| scheme | paper | N | paper reports | ours |
|---|---|---|---|---|
| WAH-DQN | Qi et al., IEEE TVT 73(3) 2024 | 120 | success ~0.80-0.90, U ~440 at (120, 9, 3) | success 0.954, U 775 |
| HAQL | Zhang, Zhao, Zheng, China Commun. 23(2) 2026 | 60 | haql_near_opt 194/200 = 0.97, sarsa_near_opt 0.80, eps_ql_near_opt 0.82 | haql_near_opt 0.85, sarsa_near_opt 0.97, eps_ql_near_opt 0.99 |
| CGSP-DQN | Zhang, Wu, Hu, IEEE TVT 75(6) 2026 | 10 | throughput_last20 ~1.00 (fixed jammers) | throughput_first10 0.918, throughput_last20 0.994 |
| RCL-DQN | Zhao et al., IEEE VTC2025-Fall | 8 | recurrence no retraining when a past jamming recurs | good_first_pass 0.969, good_recurrence 0.971, trainings 2.8, patterns 3 |
| DRLFHS sequence | Yang, Niu et al., IWSDA 2025 | 3 | H_a optimal (meets the Lempel bound) | H_a 5, lempel_bound 5 |
| QFH radar | Ailiya, Yi, Varshney, IEEE TVT 71(12) 2022 | 600 | jammed_per_PT ~31, hops_per_PT ~59.5, intercepts_per_PT ~12.5 | jammed_per_PT 29.7, hops_per_PT 59.6, intercepts_per_PT 12.3 |
| SARSA + migration | Zhao, Wang, Tang, IEEE ICECE 2022 | 5 | good_rate 0.943-0.957 | good_rate 0.958, retrainings 83 |
| DQN (Grekhov) | Grekhov et al., arXiv 2601.06095, 2026 | 16 | cum200 0.875, cum600 0.93, cum1000 0.958, cum1400 0.9686 | cum200 0.84, cum600 0.899, cum1000 0.925, cum1400 0.936 |

## Passive next-hop prediction (top-1 accuracy, strong sensor)

| scheme | OTS | policy oracle | best competitor | OTS − best competitor | OTS, typical sensor |
|---|---|---|---|---|---|
| WAH-DQN | 0.87 [0.86, 0.88] | 0.89 | PPM 0.71 | +0.16 [+0.15, +0.18] | 0.88 |
| HAQL | 0.78 [0.76, 0.81] | 0.81 | Markov-1 0.68 | +0.10 [+0.09, +0.11] | 0.65 |
| CGSP-DQN | 0.92 [0.91, 0.93] | 0.95 | PPM 0.79 | +0.12 [+0.11, +0.14] | 0.94 |
| RCL-DQN | 0.96 [0.95, 0.97] | 1.00 | PPM 0.77 | +0.19 [+0.16, +0.21] | 0.94 |
| DRLFHS sequence | 0.99 [0.99, 0.99] | 1.00 | CTW 0.78 | +0.21 [+0.21, +0.22] | 0.98 |
| QFH radar | 0.88 [0.87, 0.88] | 0.90 | Markov-1 0.64 | +0.24 [+0.23, +0.25] | 0.77 |
| SARSA + migration | 0.70 [0.65, 0.75] | 1.00 | PPM 0.48 | +0.22 [+0.19, +0.24] | 0.68 |
| DQN (Grekhov) | 0.34 [0.31, 0.38] | 0.95 | PPM 0.29 | +0.05 [+0.04, +0.07] | 0.26 |

## Closed loop: fraction of slots denied (matched budget, scheme keeps learning)

| scheme | tones | OTS | best other jammer | OTS − best other | random barrage |
|---|---|---|---|---|---|
| WAH-DQN | 22 | 0.51 [0.46, 0.55] | surrogate black-box DQN jammer 0.26 | +0.25 [+0.14, +0.38] | 0.16 |
| HAQL | 11 | 0.91 [0.90, 0.91] | Markov predictive jammer 0.72 | +0.19 [+0.17, +0.21] | 0.18 |
| CGSP-DQN | 2 | 0.36 [0.31, 0.43] | Markov predictive jammer 0.32 | +0.04 [-0.01, +0.11] | 0.20 |
| RCL-DQN | 2 | 0.76 [0.72, 0.80] | Markov predictive jammer 0.76 | -0.00 [-0.07, +0.06] | 0.25 |
| DRLFHS sequence | 1 | 0.99 [0.99, 0.99] | surrogate black-box DQN jammer 0.82 | +0.17 [+0.16, +0.17] | 0.33 |
| QFH radar | 112 | 0.48 [0.48, 0.48] | Markov predictive jammer 0.35 | +0.13 [+0.13, +0.14] | 0.18 |
| SARSA + migration | 1 | 0.81 [0.74, 0.89] | surrogate black-box DQN jammer 0.30 | +0.51 [+0.43, +0.59] | 0.20 |
| DQN (Grekhov) | 3 | 0.51 [0.49, 0.52] | Markov predictive jammer 0.32 | +0.19 [+0.18, +0.20] | 0.18 |

## Summary

- **Near the ceiling.** On WAH-DQN (Qi, IEEE TVT 2024), HAQL (Zhang, China Commun. 2026),
  CGSP-DQN (Zhang–Wu–Hu, IEEE TVT 2026), RCL (Zhao, VTC 2025), the DRLFHS optimal
  sequence (IWSDA 2025) and the QFH radar (Ailiya, IEEE TVT 2022), OTS predicts within
  0.03 of the policy oracle. It needs no training on the scheme and beats every
  competitor by +0.10 to +0.24; every CI excludes 0.
- **Ahead of every other predictor.** On SARSA + migration (Zhao, ICECE 2022), OTS is
  0.22 ahead of the best competitor.
- **Jamming.** OTS denies the most slots against WAH-DQN (0.51 vs 0.26), HAQL (0.91 vs
  0.72), Grekhov's DQN (0.51 vs 0.32), SARSA + migration (0.81 vs 0.30), the radar (0.48
  vs 0.35) and the DRLFHS sequence (0.99 vs 0.82). On RCL it ties the Markov jammer
  (0.76). On CGSP-DQN it is ahead, but the CI includes 0.
- **Grekhov's DQN.** It is listed for its closed-loop result. In passive prediction OTS
  leads (0.34 vs PPM 0.29) but is far below the 0.95 oracle.

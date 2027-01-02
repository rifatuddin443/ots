# OTS / `fhew`: everything built so far

One document covering the whole project after all branches were merged into `main`:
what was built, added and changed, and what the system can do. Details live in
[`README.md`](README.md), [`docs/CHANGELOG.md`](docs/CHANGELOG.md) and
[`docs/methodology_and_results.md`](docs/methodology_and_results.md).

## 1. What the project is

OTS is a simulation codebase (the Python package `fhew`) for a Confidence-Adaptive
Multi-Channel EW thesis. A frequency-hopping radio picks its next channel with some
algorithm. OTS watches it through a noisy passive sensor and:

1. **predicts the next channel**, including for algorithms it has no expert for;
2. **identifies** the hop generator, or says "none of the ones I know";
3. **notices when the transmitter switches algorithm** and re-identifies it;
4. **plans jamming** across one or more channels according to how sure it is;
5. is **tested against adversaries** that evade, deceive or learn.

Most results are from simulation. `exp44`-`exp54` and `exp74` use recorded real links.

## 2. Capabilities

| Area | What OTS can do |
| --- | --- |
| Sensing | Model detection probability and false alarms inside the likelihood; turn raw IQ recordings into per-slot, per-channel detections (`iq.py`, `recordings.py`) |
| Hop generators | 42 registered families: LFSR and filtered LFSR, LCG, weak seed, Markov, chaotic maps, structured sequences, coding-theory codes (Welch-Costas, Reed-Solomon, Lempel-Greenberger), hard keyed and stream generators, newer schemes (AFH remap, differential, uncoordinated, sub-band), learned hoppers, CSPRNG |
| Identification | Bayesian hypothesis bank with a none-of-the-above class, MSPRT and anytime-valid e-process stopping, learning-rule identification (EXP3, Hedge, Q-learning) |
| Prediction | Fixed-Share expert mixture: algebraic experts, rule search, seed beam, context mixing, phase space, neural experts, program synthesis (propose, verify, mix), published protocol experts |
| Robustness | Timing jitter and unknown start phase (alignment likelihood), unknown channel count (opt-in search), missed and false detections |
| Switching | Change detectors (CUSUM, BOCPD, conformal-e, e-SR) and a switch tracker that dates the switch and re-identifies |
| Uncertainty | Conformal next-channel sets, online calibrators (ACI, DtACI, SAOCP-style), label-noise debiasing |
| Action | Multi-tone power allocation (greedy, exact DP, learned), reactive and follower jamming, feasibility map, active probing |
| Adversaries | Evasion, deception, DQN / PPO / bandit hoppers, eleven published RL FH schemes at their papers' parameters (`exp72`), a hopper that refits when jammed, a differentially private hopper, learned jammer, PSRO exploitability lower bound, inverse game |
| Many emitters | Sorting detections by emitter (graph-attention network, classical multiple-hypothesis tracker, Kalman tracks) |
| Censored feedback | Keep a coverage guarantee when the jammer's own transmission hides the label (CaM), lower bounds on tone spend, control that tolerates a wrong sensor model (`exp68`-`exp70`); the same on recorded hops and detectors with the blanking emulated (`exp74`) |
| Theory | Stated and checked bounds (`docs/theory.md`, `theory.py`, `converse.py`) |
| Demo | Four-page dashboard: live Control room, Proof, How it works, The game |

## 3. Headline results

These are the figures each session recorded in the README and CHANGELOG. They were not all
re-measured after this merge; `exp14` and `exp18` were.

**Simulation (16 channels)**

- LFSR, weak-seed and LCG emitters are identified in 4-13 hops at 100 % accuracy.
- On a keyed CSPRNG the bank does not claim an algebraic break, where a test with no
  none-of-the-above class is wrong 100 % of the time.
- Next-hop top-1 is 1.00 on LFSR, weak seed, LCG and lagged Fibonacci. The last is a
  lookup by the rule-search expert, not generalisation.
- The switch tracker reaches top-1 0.71 / 0.68 after a switch (strong / typical sensor),
  against 0.72 / 0.69 for an oracle that knows when it happened.
- With timing jitter 0.4, alignment keeps identification at 0.99 (slot-synchronous: 0.46).

**Real recordings**

| Data | Next-hop top-1 |
| --- | --- |
| RFUAV, 16 drone controllers (`exp44`) | 0.92 as captured, 0.81 very noisy |
| DJI Mavic 3 Pro (`exp45`) | 0.84 untrained, tied with PPM |
| DJI Phantom 3 (`exp46`) | 0.92 with state carried (a network trained on the link: 0.98) |
| Tampere drones, 12 links (`exp49`) | 0.88 (best trained network 0.86); under heavy loss 0.82 (0.51) |
| LoRaWAN uplinks (`exp53`) | 0.40 (chance 0.17) |
| Classic Bluetooth (`exp54`) | 0.24 (chance 0.016) |

**Negative results, reported as such**

- Trained networks do not crack the held-out generators without seeing them.
- Differential privacy does not hide an adaptive hopper, and strong privacy makes it easier to jam.
- Keyed pseudo-random hoppers (LoRaWAN, Bluetooth) stay mostly unpredictable without the key.
  A protocol expert that recovers the key scores near 1.00 and is reported separately.
- The literature audit concluded that the novelty is in the combination, not in any single
  algorithm ([audit](<reports/OTS novelty claims audit.md>)).

## 4. What was done, in order

Dates are those recorded in git and the changelog.

| When | Work |
| --- | --- |
| 10-22 to 10-23 | Initial commit; hypothesis bank; full expert bank; prediction made the main metric; first dashboard; adaptive mixture, regime monitor, multi-tone allocation |
| 10-30 to 11-09 | Control room (drive the transmitter, switch algorithms live); multi-frequency jamming; structured-sequence experts; feasibility and e-process fixes |
| 11-10 to 11-19 | Conformal sets and converse; 6-page IEEE conference paper; evasion and deception; thesis book |
| 11-21 | Dashboard rebuilt; RL hoppers and jammer; PSRO certificate; "The game" page; literature survey |
| 12-01 | Neural experts, DQN, emitter sorting, grounding in RFUAV, four theory results, scaling and statistics, learning-rule identification, inverse game |
| 12-05 to 12-08 | Audit fixes (honest certificates, clean held-out sets); differential privacy; program synthesis |
| 12-11 | Explainer video (2 min 22 s) on the hop generators |
| 12-20 | 16 more hop-generator families and three expert types for them |
| 12-21 to 12-22 | Research-integrity fixes; CTW and Transformer baselines; reject option, calibration, robustness, scaling |
| 12-28 | Switch-tracking baselines; e-SR detector; noisy feedback; rule ablation; literature review |
| 12-29 to 12-30 | Real data: BLE, 6TiSCH, RFUAV, Tampere, Mavic 3 Pro, Phantom 3, LoRaWAN, classic Bluetooth; consolidated report |
| 12-31 | Over-declaration fix and protocol experts; timing jitter; novelty research reports with citation checks; censoring-as-measurement (CaM); all branches merged |

Authorship in git: seven commits are under your own name (the initial commit and the
2026-12-29 work on the BLE and 6TiSCH tests, the Markov baseline fix and a report). The
rest were written in Claude sessions working for you.

## 5. Branch merge record

| Branch (`claude/...`) | What it brought |
| --- | --- |
| Already in `main` before this merge: `vibrant-dirac-22pndv`, `dp-hopper`, `propose-verify-mix`, `novel-rl-psro`, `deception-evasion` | Dashboard, RL, privacy, program synthesis, new generator families |
| `clever-volta-3wv11t` (contains `elegant-volta-hzu7b2`, `inspiring-feynman-bsrjoy`, `vibrant-dirac-22pndv-qnhnkp`) | Real-data experiments `exp44`-`exp55`, datasets, reports |
| `busy-gates-o4uzw2` | Channel-count search (now `exp56`) |
| `focused-ride-p3zntx` | Switch baselines, e-SR, noisy feedback, rule ablation (now `exp57`-`exp59`) |
| `amazing-euler-5kvtxh` | Timing-jitter tolerance (now `exp60`) |
| `dazzling-galileo-m4k2pg` | Integrity fixes, baselines, new generators, converse (now `exp61`-`exp67`) |
| `cool-pascal-ronruc`, `zealous-darwin-fwidg2` | Research reports and notes |
| `modest-bohr-anof2m` | Explainer video and its build pipeline |
| `upbeat-bell-pveu8h` | Google Scholar MCP configuration |
| `dreamy-newton-fk84vs` | CaM, self-interference model, tone-spend converse, robust risk control (now `exp68`-`exp70`) |

Changes made while merging:

- **Renumbering.** Several branches reused the same experiment numbers. Each experiment now
  has one. Older Word reports and branch commit messages use the old numbers.
- **`dazzling-galileo` overlaps.** Where `main` had already fixed the same problem, `main`'s
  version was kept (conformal calibration, the duel, `exp21`, paper and methodology). The
  branch's paper, methodology and result files are kept in
  [`docs/archive/q1_integrity_branch/`](docs/archive/q1_integrity_branch/). Its paper text
  is not in the current paper.
- **Fixes.** A duplicate `pcg` generator was removed, a stale import in the channel-count
  experiment was corrected, `exp60` was added to the run-all script, the run-all script no
  longer requires a plot (`exp61` has none), and the `exp23` plot got its two missing colours.
  The e-SR switch rule is now Proposition 15, since CaM also used the number 10.

## 6. All experiments

| Exp | Module | What it tests |
| --- | --- | --- |
| `exp1` | `exp1_hops_vs_pd` | Experiment 1 (headline): hops-to-identify vs P_d, per generator type. |
| `exp2` | `exp2_accuracy_vs_pfa` | Accuracy and false-identification rate vs P_fa, per class. |
| `exp3` | `exp3_method_comparison` | Method comparison on identical data. |
| `exp4` | `exp4_none_of_the_above` | The none-of-the-above test. |
| `exp5` | `exp5_stale_bank` | The stale-bank test. |
| `exp6` | `exp6_bm_vs_filtered` | Plain Berlekamp-Massey vs the gap-robust state-filtered bank. |
| `exp7` | `exp7_sensor_ablation` | The sensor-awareness ablation. |
| `exp8` | `exp8_nexthop` | Next-hop prediction (logged for journal reuse, paper Section 8). |
| `exp9` | `exp9_eprocess_bound` | The anytime-valid false-identification bound (paper Section 10). |
| `exp10` | `exp10_calibration` | Posterior calibration (reliability diagram + ECE). |
| `exp11` | `exp11_stopping_law` | The stopping-time law (paper Section 10). |
| `exp12` | `exp12_full_bank_confusion` | Full-expert-bank coverage confusion matrix. |
| `exp13` | `exp13_coverage` | Large-scale per-type identification across the whole library. |
| `exp14` | `exp14_next_channel_prediction` | Next-channel prediction — the headline achievement metric. |
| `exp15` | `exp15_regime_switch` | Regime-switch recovery (thesis Sections 4.2 / 6.4). |
| `exp16` | `exp16_allocation` | Multi-frequency power allocation (thesis Sections 6.3 / 7). |
| `exp17` | `exp17_feasibility` | The feasibility map with the reactive-jamming region (Section 10). |
| `exp18` | `exp18_switch_tracking` | Following a transmitter that switches algorithm at will. |
| `exp19` | `exp19_sequence_coverage` | Sequence-type coverage — accuracy and hops-to-lock, before vs after. |
| `exp20` | `exp20_conformal_sets` | Conformal next-channel prediction sets, coupled to the jam plan. |
| `exp21` | `exp21_identification_converse` | The identification converse (Proposition 4) and its achievability. |
| `exp22` | `exp22_id_baselines` | Identification baselines on the paper's full bank. |
| `exp23` | `exp23_prediction_baselines` | External next-channel prediction baselines on the lossy stream. |
| `exp24` | `exp24_denial` | The multi-tone response -- fraction of hops denied vs tone budget. |
| `exp25` | `exp25_runtime` | Per-slot compute time. |
| `exp26` | `exp26_evasion` | Closed-loop jammer evasion -- the reactive adversary. |
| `exp27` | `exp27_deception` | Counter-reconnaissance deception -- fooling the OTS on purpose. |
| `exp28` | `exp28_psro_exploitability` | The exploitability certificate via PSRO (thesis Sections 9 / 13). |
| `exp29` | `exp29_rl_jammer` | The end-to-end learned jammer baseline (thesis Section 12). |
| `exp30` | `exp30_neural_expert` | The neural next-hop expert -- "why not just train a network?" |
| `exp31` | `exp31_allocator_exact` | The exact allocation reference and the learned MLP allocator head. |
| `exp32` | `exp32_active_probing` | Active probing -- the causal adaptive-vs-deterministic test (Section 8). |
| `exp33` | `exp33_rl_adversaries` | The learned-adversary row -- DQN, PPO and a hopper that refits. |
| `exp34` | `exp34_emitter_sorting` | Layer-0 emitter sorting -- a graph-attention sorter over Kalman tracks. |
| `exp35` | `exp35_theory_checks` | Numerical checks of the theory (`docs/theory.md`). |
| `exp36` | `exp36_scaling` | Scaling the channel set beyond 16 -- do the headline results hold? |
| `exp37` | `exp37_headline_statistics` | Full statistics on every headline comparison. |
| `exp38` | `exp38_sensitivity` | Sensitivity to the three hand-set knobs -- alpha, gamma and the H_0 prior. |
| `exp39` | `exp39_learner_identification` | Identify the emitter's *learning rule* in the same bank (thesis headline). |
| `exp40` | `exp40_inverse_game` | Inverse game -- recover the adversary's latent utility from its play (B8). |
| `exp41` | `exp41_online_conformal` | Which online calibrator, and what feedback it may trust. |
| `exp42` | `exp42_private_hopper` | Does differential privacy protect an adaptive hopper? (A negative result.) |
| `exp43` | `exp43_propose_verify_mix` | Propose -> Verify -> Mix -- a neural program synthesiser for the hopper. |
| `exp44` | `exp44_rfuav` | OTS on real radios -- the RFUAV recordings. |
| `exp45` | `exp45_real_mavic3pro` | Next-hop prediction on a real drone (DJI Mavic 3 Pro, RFUAV recordings). |
| `exp46` | `exp46_real_phantom3` | Next-hop prediction on a DJI Phantom 3 (DroneRFa recordings). |
| `exp47` | `exp47_tampere_recordings` | OTS on recorded drone control links (Tampere, Zenodo 4264467). |
| `exp48` | `exp48_recorded_like_hoppers` | Does OTS find, and keep, the kinds of hop rule that real drones use? |
| `exp49` | `exp49_tampere_literature` | The literature's hop predictors on the Tampere drone links. |
| `exp50` | `exp50_ble_insectt` | Next-channel prediction on real BLE hopping (InSecTT dataset). |
| `exp51` | `exp51_tsch_logatec` | Next-channel prediction on real 6TiSCH (IEEE 802.15.4 TSCH) hopping. |
| `exp52` | `exp52_share_rate` | The Fixed-Share share rate on real 6TiSCH hopping. |
| `exp53` | `exp53_lorawan_loed` | Next-channel prediction on real LoRaWAN uplinks (LoED, nine London gateways). |
| `exp54` | `exp54_bluetooth_rusins` | Next-channel prediction on real classic-Bluetooth hopping, every hop observed. |
| `exp55` | `exp55_leave_one_protocol_out` | The leave-one-protocol-out test for the published-protocol experts. |
| `exp56` | `exp56_channel_count` | What if the channel count is wrong, and does searching for it help? |
| `exp57` | `exp57_switch_baselines` | Is the switch tracker worth its cost? Baselines at matched ARL. |
| `exp58` | `exp58_noisy_feedback` | Does coverage of the *true* hop survive noisy feedback? |
| `exp59` | `exp59_rule_ablation` | What the `affine2` and `quad1` rule families were buying. |
| `exp60` | `exp60_jitter` | Timing-jitter tolerance (alignment-marginalised likelihood). |
| `exp61` | `exp61_prediction_ablation` | Prediction ablation — who actually predicts the new algorithms? |
| `exp62` | `exp62_reject_option` | The fair reject-option baseline for the none-of-the-above class. |
| `exp63` | `exp63_prediction_calibration` | Calibration of the predicted next-hop distribution. |
| `exp64` | `exp64_robustness` | Robustness to a mis-specified and a bursty sensor. |
| `exp65` | `exp65_channel_scaling` | Scaling beyond M = 16 channels. |
| `exp66` | `exp66_h0_floor_sweep` | Sweeping the generative H_0 prior floor. |
| `exp67` | `exp67_model_converse` | A MODEL-BASED lower bound (converse) on hops-to-identify. |
| `exp68` | `exp68_cam` | CaM -- calibrating a self-blinding jammer on the full stream. |
| `exp69` | `exp69_tone_spend` | The minimax tone-spend converse (Theorem T) and how close OTS gets. |
| `exp70` | `exp70_robust_risk` | Risk control that survives a wrong sensor model. |
| `exp72` | `exp72_rl_paper_protocol` | Eleven published RL FH schemes at their papers' parameters: reproduce, then test OTS. |
| `exp73` | `exp73_rl_literature` | Published RL hoppers on a common 16 channels. |
| `exp74` | `exp74_cam_real` | CaM with real hop sequences and real detectors, self-blanking emulated. |

## 7. Code map

| File | Role |
| --- | --- |
| `fhew/align.py` | Alignment-marginalised likelihood: a banded pair-HMM forward pass. |
| `fhew/allocator.py` | Layer 4: threshold-aware multi-tone power allocation (thesis Section 7). |
| `fhew/baselines.py` | Fair baselines: pairwise SPRT, fixed-length LRT, learned classifier (+ optional LSTM). |
| `fhew/cam.py` | CaM -- censoring-as-measurement, and what self-blanking leaves observable. |
| `fhew/channels.py` | The channel set C over which the emitter hops. |
| `fhew/config.py` | Config dataclasses, YAML loading, and bank builders (design rule 5). |
| `fhew/conformal.py` | Conformal next-channel prediction sets with a distribution-free coverage guarantee (thesis §4.2 / §6, the calibrated-set head the allocator consumes). |
| `fhew/converse.py` | Model-based information-theoretic lower bounds (converses). |
| `fhew/datagen.py` | Training-data generation and parameter grounding. |
| `fhew/deception.py` | Counter-reconnaissance *deception*: corrupt what the OTS sensor sees. |
| `fhew/duel.py` | The closed-loop engagement: the OTS jammer against a reactive adversary. |
| `fhew/dwell.py` | Dwell-time estimation: a cheap predictability feature and the reactive trigger. |
| `fhew/evasion.py` | Closed-loop jammer *evasion*: a reactive anti-jam transmitter (thesis red team). |
| `fhew/experts.py` | The Expert interface, the hypotheses, the none-of-the-above class, and the bank. |
| `fhew/feasibility.py` | The feasibility map (thesis Section 10), with the reactive-jamming region. |
| `fhew/generators.py` | Hop-generator library + registry (LFSR, filtered-LFSR, LCG, weak-seed, Markov, CSPRNG). |
| `fhew/grounding.py` | Grounding the simulator's parameter ranges in a public drone-RF dataset (RFUAV). |
| `fhew/inverse_game.py` | Inverse game: recover the adversary's latent utility / cost from its observed play (B8). |
| `fhew/iq.py` | From raw IQ to the observation stream: the front end the simulator abstracts away. |
| `fhew/learners.py` | Learning-rule identification: put the *learner* in the hypothesis bank. |
| `fhew/likelihood.py` | Sensor-aware likelihood: emission strategies and the forward filter. |
| `fhew/logging_utils.py` | Run logging for metrics and journal reuse (paper Section 12, rule 2). |
| `fhew/metrics.py` | Metrics: identification, calibration, and next-hop prediction (+ CIs and significance). |
| `fhew/mixture.py` | The Fixed-Share expert mixture (thesis Section 4.2). |
| `fhew/neural.py` | The neural next-hop predictor: a pretrained zero-shot expert for the mixture. |
| `fhew/nn.py` | A minimal reverse-mode autograd in numpy, and the few layers the learners need. |
| `fhew/online_conformal.py` | Online conformal calibrators for next-channel sets, and batch CRC for the allocation knob -- the baselines the architecture spec names next to ACI / CDT. |
| `fhew/predict.py` | The next-channel predictor: a ready-to-use front end over the Fixed-Share mix. |
| `fhew/private_learners.py` | Differentially private adaptive hoppers, and the jammer's best attack on them. |
| `fhew/probe.py` | Layer 5: active probing as an information-gain test (thesis Section 8). |
| `fhew/pvm/__init__.py` | Propose -> Verify -> Mix: a neural program synthesiser for the hop generator. |
| `fhew/pvm/data.py` | Turn programs into the lossy streams the checker and the proposer train on. |
| `fhew/pvm/dsl.py` | The hop-program grammar: what the proposer writes and the checker runs. |
| `fhew/pvm/pipeline.py` | The Propose -> Verify -> Mix loop and the experts it produces. |
| `fhew/pvm/propose.py` | Propose: a Transformer that reads detection masks and writes candidate programs. |
| `fhew/pvm/verify.py` | Verify: the exact `(P_d, P_fa)` likelihood that checks a proposed program, and the point-mass expert that carries a survivor into the Fixed-Share mixture. |
| `fhew/realdata.py` | Real hop sequences: DJI Mavic 3 Pro (RFUAV) and DJI Phantom 3 (DroneRFa) control links. |
| `fhew/recordings.py` | From a raw IQ recording to the observation stream the rest of `fhew` reads. |
| `fhew/recovery.py` | Berlekamp-Massey over GF(2) and LFSR prediction from observed channels. |
| `fhew/replay.py` | Recorded hop sequences in the closed loop: a tape emitter and a recorded receiver. |
| `fhew/regime.py` | The regime monitor and the switch-response controller (thesis Section 6.4). |
| `fhew/rl/__init__.py` | Reinforcement-learning layer: learned adversaries, a learned jammer, and the empirical-game / PSRO exploitability certificate (thesis Sections 9, 11, 12). |
| `fhew/rl/agents.py` | Dependency-free (numpy) reinforcement-learning cores. |
| `fhew/rl/dqn.py` | Learned adversaries, completed: a DQN hopper and a reactive variant that refits. |
| `fhew/rl/env.py` | The closed-loop engagement environment and the two-sided policy interfaces. |
| `fhew/rl/hopper.py` | The learned anti-jam frequency hopper -- the "DQN / PPO adversary" (Section 11). |
| `fhew/rl/jammer.py` | The end-to-end learned jammer -- the "PPO / CVaR-PPO jammer" baseline (Section 12). |
| `fhew/rl/psro.py` | The empirical game: payoff oracle, meta-Nash, PSRO and the exploitability certificate. |
| `fhew/scenarios.py` | Non-stationary and long-dwell episode builders (thesis Sections 6.4 / 11). |
| `fhew/selfint.py` | Self-interference: a power- and frequency-separation-dependent sensor. |
| `fhew/sensor.py` | The detection-level sensor model and the frozen observation schema (v1). |
| `fhew/sim.py` | The FH-EW gym core: episodes and the end-to-end slot loop. |
| `fhew/sorter.py` | Layer 0: track-aware emitter sorting -- a graph-attention sorter over Kalman tracks. |
| `fhew/stats.py` | Statistics for headline claims: CIs, paired tests and family-wise correction. |
| `fhew/stopping.py` | Stopping rules: MSPRT and the anytime-valid e-process (paper Section 7). |
| `fhew/theory.py` | Computable counterparts of the theoretical results (`docs/theory.md`). |
| `fhew/tracker.py` | Track a hopper that switches generator mid-engagement: identify it and predict it. |

Also: `scripts/` (run everything, extract hops, build reports), `dashboard/`, `tests/`,
`configs/`, `data/`.

## 8. Documents and deliverables

| File | Content |
| --- | --- |
| `docs/paper/ieee/` | IEEE conference paper (LaTeX and PDF) and its data |
| `docs/thesis/FHBP_Thesis_Book.docx` | Thesis book |
| `docs/Thesis_Architecture_Revision_3.1_prediction_first.md` | Architecture specification |
| `docs/theory.md`, `docs/grounding.md` | Proofs and parameter provenance |
| `docs/reports/OTS_real_data_results.docx` / `.xlsx` | Consolidated real-data results |
| `docs/OTS_full_results.docx`, `docs/OTS_drone_results.docx`, `docs/Tampere_drone_dataset.docx` | Drone reports (old experiment numbers) |
| `docs/explainer/` | Explainer video |
| `reports/`, `research_notes/`, `output/literature-survey/` | Novelty audit, literature reviews, contribution proposals |
| `ots_dashboard.html` | Standalone dashboard |

## 9. How to run

```bash
python -m pip install -e ".[plot,dev]"
python -m pytest
python -m scripts.run_all --quick
python -m dashboard.serve
```

`torch` is needed for the neural baselines and program synthesis. The real-data experiments
`exp50`-`exp55` need their datasets passed in.

## 10. Limits and open items

- The merged experiments were checked with short runs, not their full runs.
- The README lists what the architecture names but the code does not build (Global PSRO,
  TD-MPC2, a shared Mamba-2 encoder, an open-set embedding score and others).
- The conference paper was not revised during this merge. Check its numbers against the
  current code before submitting, including the online-Markov baseline, which was fixed
  after some of them were produced.
- The research reports state that their theorems are still to be proven and their
  predicted numbers still to be measured.
- `.mcp.json` points at a Google Scholar server under `/home/user/`, which has to exist on
  the machine for that tool to start.

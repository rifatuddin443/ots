# Two journal paper plans

Written 2027-01-02 from `WORK_SUMMARY.md`, `reports/OTS novel Q1 contributions.md`,
the all-results report and `docs/theory.md`. Experiment numbers are the current ones
(exp1-exp73). Check the quartile of each target journal on SJR or JCR for the current
year before you submit; quartiles change.

The two papers must not overlap in their main claims. Paper A owns CaM and the
censored-feedback theory. Paper B owns training-free prediction and identification on
real radios. Paper B may cite Paper A (as a preprint) for calibration, and Paper A
uses Paper B's front ends for its real-data section, but neither repeats the other's
headline.

---

## Paper A: Online risk control for a self-blinding jammer

### One-sentence thesis

A jammer cannot hear the channels it jams, so its feedback is censored exactly when it
succeeds. Treating each silent slot as a measurement, not a missing label, gives the
first online coverage guarantee on the full stream under this censoring, with a
matching lower bound on what any estimator and any jammer must pay.

### Target venues

1. IEEE Transactions on Signal Processing (first choice: theory plus signal model).
2. IEEE Transactions on Information Forensics and Security (if framed around the
   adversary).
3. IEEE Transactions on Machine Learning in Communications and Networking (check its
   quartile first).

### Contributions, as they will be stated

1. **The censoring model.** Hidden-on-success, missing-not-at-random feedback:
   the propensity of seeing the label is the label itself, so reweighting (IPW,
   doubly robust) cannot fix it. (Prop. 10 (i): what is not identifiable.)
2. **CaM.** An unbiased measurement of the miss bit on every slot through the known
   sensor, valid against an arbitrarily adaptive emitter. (Prop. 10 (ii).)
3. **The coverage guarantee.** ACI on the CaM measurement keeps the full-stream miss
   rate at target, deterministically in the measured quantity and anytime-valid in the
   true one. (Theorem 11.)
4. **Optimality.** An HCR floor on any unbiased estimator: CaM attains it on hit slots
   and is within 2x on miss slots; Fisher efficiency about 0.98 for the coverage rate.
   Every floor scales as 1/(P_d - P_fa)^2. (Theorem 12.)
5. **What any jammer must spend.** A minimax tone-spend lower bound, matched up to a
   constant. (Theorem 13.)
6. **Robustness to a wrong sensor model.** A corner design valid over a box of
   operating points, and the finding that false-alarm uncertainty, not detection
   uncertainty, sets the price (hence CFAR). (Prop. 14.)
7. **Validation on real hop sequences** with an emulated self-blanking jammer
   (the section you are building now).

Leave out of this paper: the expert mixture internals, generator identification,
RL adversaries, PSRO. One paragraph says the predictor is "any next-hop predictor";
cite Paper B or the thesis for OTS.

### Outline

| Section | Content | Source |
| --- | --- | --- |
| 1 Introduction | The self-blanking problem; why ACI on clean slots over-spends (naive saturates at 15.7-16 of 16 tones); contributions list | exp41 C, exp68 A |
| 2 Related work | Online conformal (ACI, DtACI, SAOCP); semi-bandit feedback (opposite sign); IPW/DR conformal (MAR only); noisy-label conformal; look-through scheduling in EW | citation map, re-verified |
| 3 Model | Slots, jam set S_t, sensor map (P_d, P_fa), binary blanking and self-interference, assumptions A1-A2 | theory.md 684+ |
| 4 Identifiability and CaM | Prop. 10, the estimator, variance formulas | `fhew/cam.py` |
| 5 Coverage guarantee | Theorem 11 with proof; "the band narrows as the jam succeeds" | exp68 A |
| 6 Lower bounds | Theorem 12 (estimator floor), Theorem 13 (tone spend) | exp68 B, exp69 |
| 7 Robust risk control | Prop. 14, corner design, P_fa vs P_d price | exp70 |
| 8 Simulation study | Four hoppers incl. the reactive one; three sensors; arms ideal / naive / look-through / IPW / CaM | exp68, exp70 |
| 9 Real hop sequences | See below | new |
| 10 Limits | Receiver memory breaks A1 (rho >= 0.6); the CS uses worst-case variance; linear estimator not optimal on look-through slots | exp68 C, Thm 12 caveat |

Main figures (six at most): (1) coverage and tones by arm and hopper; (2) CaM variance
against the HCR floor vs Delta; (3) variance vs denial rate; (4) tone spend against the
Theorem 13 floor; (5) robust controller over the sensor box; (6) real-sequence results.

### The real-data section (your current work)

What can honestly be claimed: **real hop sequences and real detectors, emulated
self-blanking.** No dataset has a jammer in it, so the blanking is applied in software
to the recorded detections. Say this in the section title or first sentence.

Design:

1. **Emitters.** Replay the recovered hop sequences as the emitter: Tampere DJI links
   (constant step), RFUAV DJI (changing tables), Futaba (affine), Mavic Pro (sweep),
   BLE CSA#2 (keyed: the CSPRNG-like control). Replay is non-reactive; keep the
   simulated reactive LFSR in Section 8 for the adaptive case, and say so.
2. **Detections.** Use each recording's real per-slot detection mask (the exp44
   front end for RFUAV, `fhew/recordings.py` for Tampere), not simulated Bernoulli
   noise. Then remove the detections on the funded channels of each slot (binary
   blanking) or apply `SelfInterferenceModel`.
3. **Sensor parameters are estimated, not known.** Estimate P_d and P_fa per link
   from the recording (held-out stretch, or the threshold sweep against the reference
   channel). Run CaM three ways: with the point estimate, with the Prop. 14 box built
   from the estimate's confidence interval, and with the true values where a
   reference exists. This turns the real-data section into a test of Prop. 14, which
   is the strongest story you have here: "on real detectors the nominal design fails
   by X, the robust design holds".
4. **Check assumption A1.** Real detection errors may be correlated in time (bursty
   fades, adjacent-channel leakage). Measure the lag-1 autocorrelation of misses and
   false alarms per link and report it. Where it is large, report coverage honestly;
   exp64 (bursty sensor) is the simulation comparison.
5. **Arms.** Ideal (no blanking, clean labels), naive, look-through 1/5, IPW with an
   estimated propensity, CaM nominal, CaM robust.
6. **Metrics.** Full-stream coverage, worst 50-slot coverage, mean tones, denial,
   CS violations. Per link, then mean with a bootstrap CI over links.
7. **Statistics.** At least 30 jammer seeds per link (the jammer's randomisation and
   the start offset), paired comparisons against CaM with Holm correction
   (`fhew/stats.py`).

Expected failure modes to report, not hide: links with very few hops per recording
(wide CIs); links where the detector's P_fa is far from 0.01 (the robust box gets
wide, tones go up); the keyed link (coverage holds but tones are high, which is
correct).

### Work remaining before submission

| # | Task | Why | Size |
| --- | --- | --- | --- |
| A1 | Finish the real-data section above | Removes "simulation only" | 1-2 weeks |
| A2 | Add an IPW / doubly-robust baseline with estimated propensity, and semi-bandit conformal | Reviewers will ask why reweighting fails; show it numerically | 3-5 days |
| A3 | Re-run exp68-70 at >= 30 seeds (exp69 is at 6) with CIs | Current runs are short | compute |
| A4 | New literature search: MNAR / outcome-dependent censoring in online conformal, 2024-2026 | The novelty claim stands or falls on this | 2-3 days |
| A5 | Verify every reference in the citation appendix (PW/DR-OCP 2026 especially) | Some are unverified | 1-2 days |
| A6 | Independent check of Theorems 11-13 by a person | In-house proofs only | supervisor |
| A7 | Sharpen Theorem 11 (ii) to use the realised variance, or explain why worst case is kept | Obvious reviewer question | optional |
| A8 | Write from scratch in IEEEtran journal format | The conference paper is stale | 2 weeks |

### Reviewer objections to prepare for

- *"Theorem 11 is ACI plus Bennett plus Ville."* The proof technique is standard; the
  contribution is the measurement (Prop. 10) and the fact that no reweighting method
  can do this. Lead with Prop. 10 and Theorem 12, not Theorem 11.
- *"You assume the sensor is known."* Prop. 14 and the estimated-parameter real-data
  runs.
- *"Replay emitters do not react."* Correct; the reactive case is simulated and the
  guarantee does not need a non-reactive emitter.
- *"Why not just look through?"* exp68 D: look-through costs the silent slots
  (denial 0.72-0.80).

---

## Paper B: Training-free hop prediction and generator identification on real radios

### One-sentence thesis

A sensor-aware mixture of structured experts, with no training data, predicts the
next hop of real frequency-hopping links as well as or better than networks trained on
the same link, keeps working when the hop table changes, and says "unknown" on keyed
hoppers instead of claiming a break.

### Target venues

1. IEEE Transactions on Aerospace and Electronic Systems (first choice: EW and drones).
2. IEEE Transactions on Cognitive Communications and Networking.
3. IEEE Transactions on Vehicular Technology (drone angle).

### Contributions, as they will be stated

1. **A detection-level formulation.** The predictor reads per-slot detection sets with
   known (P_d, P_fa), not clean channel labels; missed and false detections enter the
   likelihood. (exp7 ablation shows what ignoring the sensor costs.)
2. **A training-free predictor and identifier** with a none-of-the-above class:
   Fixed-Share over algebraic, rule-search, sweep/cycle and universal experts.
3. **The largest public real-data evaluation of hop prediction so far** (check this
   claim in the literature search): 5 datasets, RFUAV 16 controllers, DroneRFa
   Phantom 3, Tampere 12 links, InSecTT BLE, LOG-a-TEC 6TiSCH; plus LoRaWAN and
   classic Bluetooth as keyed controls.
4. **Head-to-head with the literature's trained predictors under their own protocol**
   (train on first half, test on second): OTS 0.98 vs TCN-GRU 0.78 on RFUAV; trained
   networks collapse when DJI tables change (0.01-0.75 vs 0.87-0.98).
5. **Honest negatives:** keyed hoppers stay at chance without the key; trained
   networks do not generalise to unseen generators; where OTS loses (Phantom 3 TCN,
   Yuneec 0.21) is reported.

Leave out: CaM, the tone-spend converse, RL adversaries, PSRO, differential privacy,
program synthesis. Keep at most one paragraph on jamming as the motivating use.

### Outline

| Section | Content | Source |
| --- | --- | --- |
| 1 Introduction | Why predict hops; why training-based predictors fail when tables change; contributions | real-data report summary |
| 2 Related work | Hop prediction with LSTM/TCN/Transformer; PRNG prediction in context (Tao and Barkeshli); drone RF datasets; BLE channel-selection recovery | citation map |
| 3 Observation model | Detection sets, (P_d, P_fa), slot clock, front ends from IQ | `fhew/iq.py`, `recordings.py` |
| 4 Method | Expert bank, Fixed-Share, identification bank with H_0, share-on-detection rule | `mixture.py`, `experts.py`, exp52 |
| 5 Simulation sanity study | Short: identification speed vs P_d, H_0 on CSPRNG, jitter | exp1, exp4, exp60 |
| 6 Datasets and front ends | Table of datasets; how each stream was extracted; hop rules found | real-data report s.2-3 |
| 7 Results, cold start | Per dataset, OTS vs training-free baselines | exp44-47, 50, 51 |
| 8 Results, literature protocol | Train-then-predict panel, all six predictors on equal terms | exp44, 49, 51 |
| 9 Robustness | Added noise, contested loss, unknown channel count, long silences | exp45, 49, 52, 56 |
| 10 Identification on real links | 26 of 29 family claims held; the 3 failures | real-data report |
| 11 Limits | Many real hoppers are simple; generator-family ground truth is simulation-only; keyed protocols unpredictable | |

### Work remaining before submission

| # | Task | Why | Size |
| --- | --- | --- | --- |
| B1 | Re-run exp44-55 on one code version at full settings; >= 30 seeds where randomness enters | Report says not all were re-run after the merge | compute |
| B2 | One unified results table with bootstrap CIs over links and paired tests | Reviewers compare numbers across datasets | 3 days |
| B3 | Answer "these hoppers are trivial": add a difficulty column (hop-rule entropy, table change rate) and show OTS's margin grows with difficulty; include the simulated hard families (exp71) as a stress set | The main risk of this paper | 1 week |
| B4 | Strongest trained baselines under the same protocol, tuned fairly (hyperparameter search reported) | "Weak baselines" objection | 1 week |
| B5 | Ablation: which experts carry the real-data results (exp61-style, on real links) | Shows the method, not the bank size, does the work | 3-5 days |
| B6 | Runtime per slot on real links | EW needs real time | 1 day (exp25) |
| B7 | Literature search: is this the largest real-data evaluation? | Contribution 3 depends on it | 2 days |
| B8 | Release code and the extracted hop streams (dataset licences permitting) | Strengthens acceptance | 2 days |
| B9 | Write from scratch in IEEEtran journal format | | 2 weeks |

### Reviewer objections to prepare for

- *"The hop rules are constant steps; anything works."* Repeat-last-step falls to 0.13
  under contested loss while OTS keeps 0.94-0.97; DJI tables change and trained nets
  collapse. Add the difficulty analysis (B3).
- *"A big hand-built expert bank is not general."* Ablation (B5) and the held-out
  generator results; the rule-search and universal experts are not family-specific.
- *"You trained nothing, so what is learned?"* That is the point: no labels exist for a
  hostile emitter; say it in the introduction.
- *"Keyed hoppers defeat it."* Yes, and it says so (H_0); that is the correct answer.

---

## Order of work

Both papers need the same first step: one code version, full-setting re-runs, one
statistics pipeline. Do that once.

| Week | Paper A | Paper B |
| --- | --- | --- |
| 1-2 | Finish CaM real-data section (A1), IPW baseline (A2) | Full re-runs (B1) start in the background |
| 3 | Literature and citation check (A4, A5); send proofs to supervisor (A6) | Unified table (B2), difficulty analysis (B3) |
| 4 | Full seeds (A3), figures | Baselines (B4), ablation (B5) |
| 5-6 | Write Paper A; submit | Write Paper B |
| 7-8 | Revisions from supervisor | Submit Paper B |

Submit Paper A first: you are already working on it, and its novelty claim ages
fastest (online conformal moves quickly). Put it on arXiv when you submit, so Paper B
can cite it.

Before each submission: read the journal's policy on AI-assisted research and writing
and disclose as it asks; make sure you can explain every proof and experiment without
notes.

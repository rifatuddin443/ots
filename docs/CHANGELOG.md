# Implementation log

A running record of what has been built on top of the conference identification
bank, so the repo always documents itself. **Append a dated entry here for every
future change** (newest first). Deep detail lives in the methodology write-up and
the README; this file is the index to it.

- Methodology & results: [`docs/methodology_and_results.md`](methodology_and_results.md)
- Package overview & quick starts: [`../README.md`](../README.md)
- Figures: [`docs/figures/`](figures/)

---

## 2027-01-02 — CaM with real hop sequences and real detectors, self-blanking emulated (`exp74`)

- **`fhew/replay.py`** (new): `TapeEmitter` replays a recorded hop sequence as a
  non-reactive emitter, and `OUT_OF_BAND` (-1) marks a hop outside the sensed band.
  `RecordedReceiver` feeds the jammer a recording's own detection mask with the funded
  channels blanked in software.
- **`run_duel`** accepts out-of-band hops (no effect, never covered; the sensor sees only
  false alarms). `SensorModel.observe` and `SelfInterferenceModel.observe` treat a negative
  channel as no hop in band. Nothing changes for generators, which never emit one.
  `calibrate_on="ipw"` adds the missing-at-random inverse-propensity baseline
  (`OTSJammer._ipw_step`).
- **`experiments/cam_jobs.py`**: jobs take a `tape` and a recorded `mask`, and report
  in-band coverage, the out-of-band share, and CaM's anytime bound checked against both the
  in-band and the full-stream miss rate.
- **`exp74`**: 18 recorded links (Tampere DJI, the Mavic Pro sweep, RFUAV DJI, Futaba) plus
  a keyed CSA#2 control, with real detection masks and sensor rates estimated on a
  held-out first quarter. Seven arms, including CaM nominal, robust (the Proposition 14 box)
  and oracle; 30 start offsets; bootstrap CIs and Holm-corrected paired tests. The in-band
  bound was violated in 167 of 1,440 runs for CaM nominal and 7 of 1,440 for CaM robust. A
  follow-up showed that the oracle's failures come from unlabelled hops in the reference's
  empty slots (78 to 8 of 450 RFUAV DJI runs with `P_fa` measured on in-band slots).
  Results and caveats: the README section and `docs/cam_real/exp74_results.md` (generated).
- **BLE on the recorded InSecTT connections** (Zenodo 7152044, MD5 checked): the generated
  CSA#2 control was replaced by the 12 recorded CSA#2 connections (first 400 events each,
  channel 22 of the mask the sniffer's, the rest simulated at measured rates), with only the
  BLE family rerun (`--merge-ble --ble-data`). Coverage held (CaM robust 0.910, no bound
  violation in 360 runs). On the 10-channel maps CaM funds 22-24 of 37 channels against the
  ideal arm's 10.5-11.
- The first exp74 design, superseded before it was reported, replayed the hops through
  simulated sensors. Its prediction for out-of-band hops carried over. The denial test was
  added to the family after the full run, and the follow-up was designed after it.
- Tests: `tests/test_replay.py` (11 tests). Mutation checks: 12 of 12 mutations caught.
  exp74 is opt-in in `scripts/run_all.py`.

## 2027-01-01 — Published RL frequency hoppers at their papers' parameters (`exp72`, `exp73`)

- **`fhew/rl/literature.py`**: WAH-QL / WAH-DQN (Qi et al., IEEE TVT 2024; Q(s, stay) = −H
  as the paper writes, momentum SGD option), HAQL / SARSA / ε-QL over the 2048-state
  (p, r, v, F, W) space with the eq. (1) energy-efficiency table (Zhang et al., China
  Commun. 2026), their jammers, and `rollout`, a paper-protocol episode loop.
- **`fhew/rl/lit_papers.py`** (new): MA-DRQN (Cheng et al., OJ-COMS 2025), Grekhov et al.'s
  DQN and Markov jammer (arXiv 2026), the D-PACT-AFH Table I environment with random /
  sweep / FOLPETTI / white-box attackers, CGSP-DQN (Zhang, Wu, Hu, TVT 2026), SARSA +
  migration and RCL (Zhao et al. 2022 / 2025), the DRLFHS optimal sequence (IWSDA 2025),
  the QFH radar with its swept jammer and intercept receiver (Ailiya et al., TVT 2022),
  the DDPG FH predictor (Tuong et al., ICOIN 2026) and the surrogate black-box DQN jammer
  (Arif et al., JSAC 2026). `PAPERS` records each paper's channel count, budget and
  reported metric.
- **`exp72`** reproduces each paper's metric at its budget (10 of 11 at or near the
  paper. WAH-QL comes out stronger than the paper's. HAQL's ranking against SARSA /
  ε-QL is not reproduced. Grekhov sits about 3 points low). It then tests OTS: within
  0.03 of the policy oracle on 6 schemes, and the most or joint-most denial in closed loop
  on all but WAH-QL, where PPM predicts better and nothing beats the random barrage.
  Full table and caveats are in the README section.
- The exp72 sensor keeps the per-slot false-alarm load fixed (`P_fa = 0.16 / N`). A
  first run with a fixed per-channel `P_fa` starved the count-based baselines at
  N = 600 and was discarded.
- Tests: `tests/test_rl_literature.py`, `tests/test_rl_lit_papers.py`. exp72 and exp73
  are opt-in in `scripts/run_all.py`.

## 2027-01-01 — Review fixes: exact converse rate, exp61 plot, `filtered_lfsr`, LoED time unit

- **exp67 / `fhew/converse.py`.** `P_d * KL*` is not the per-slot KL rate of the `P_fa = 0`
  detection channel for a source with memory: a detection after a miss still links to the
  last one through `P^g`. It sat below the true rate on fast-mixing chains and above it on
  sticky ones, so `kl/(P_d KL*)` was not a converse in general. New
  `observation_kl_rate(P, Q, p_d)` = `p_d * sum_g p_d (1-p_d)^(g-1) KL*(P^g || Q^g)` is the
  exact rate (it matches the measured HMM-LLR drift, e.g. 0.01338 vs 0.01338 on an
  `(1-e)I + eU` chain where `P_d KL*` gives 0.00723). exp67 now uses it;
  `detection_thinned_rate` stays, documented as exact only for memoryless sources.
  exp67 (400 seeds): efficiency E[tau]/bound 1.09 min / 1.24 mean / 1.91 max, all at or
  above the bound (was 1.13 / 1.32 / 1.98 against the looser bound). In Panel B the bound
  is no longer exactly `1/P_d`; efficiency is flat at 1.15-1.23 across `P_d` instead of
  rising to 1.52.
- **`stationary_distribution`.** The eigenvector was sign-tested before it was normalised,
  so a valid all-negative eigenvector was thrown away, and the power-iteration fallback
  never converged on periodic chains. It now normalises first and falls back to the lazy
  chain `(P + I) / 2`.
- **exp61 / `scripts/run_all.py`.** exp61 had no `plot()`, so the default sweep crashed
  there and never reached exp62-exp67 or `summary.json`. Added `exp61.plot` (grouped bars
  per sensor) and `tests/test_run_all.py`, which checks every registered experiment has
  `plot()` and a `compute(n_seeds=...)` that needs no other argument.
- **exp62 / exp66.** `ALGEBRAIC` omitted `filtered_lfsr`, so naming `filtered_lfsr` for
  another source did not count as a hard false ID. exp66 (20 seeds, contested sensor,
  floor 0.15): hard-false-ID 0.0091 -> 0.0136; typical sensor unchanged.
- **LoED loader.** Times were `astype("int64") / 1e9`, which assumes nanoseconds; pandas 3
  keeps microseconds for these strings, so every time was 1000x too small (`days` in exp53
  and the 2 s gateway-merge window with it). Now seconds since the epoch from a timedelta,
  whatever the resolution. `pandas>=2.0` (needed for `format="ISO8601"`).

---

## 2026-12-31 — Timing-jitter tolerance: alignment-marginalised likelihood

The pipeline was slot-synchronous: it assumed hop `k` is seen in slot `k`. An emitter
with dwell jitter or an unknown start phase breaks that. A long dwell is seen twice
(an insertion), a short one is never seen (a deletion, shifting every later hop), and
the enumeration experts line up the wrong hops.

**Change.**
- `fhew/align.py` (new). `AlignmentModel` is the transition law of an alignment lattice
  (match / insertion / deletion, a drift band `|d| <= W`, an unknown-phase prior).
  `AlignedTrajectoryFilter` is the banded pair-HMM forward pass over `(candidate, drift)`
  cells. Each cell scores a slot with `SensorModel.emission_loglikelihood`, so the M-ary
  `(P_d, P_fa)` channel is reused unchanged. It works in log space and returns the same
  reduced one-step log-likelihood as `DeterministicTrajectoryFilter`; with no insertions,
  deletions or phase it equals that filter exactly. Cost is `O(K T W^2)`.
- `fhew/experts.py`: `AlignedDeterministicHypothesis` and the `aligned_deterministic`
  spec kind. The bank, MSPRT / e-process stopping and `FixedShareMixture` are untouched.
  `fhew/config.py`: `aligned_specs(specs, model)` swaps only the hop-indexed enumeration
  experts; H_0 and Markov read no hop index and are unchanged.
- `fhew/sim.py`: `JitterModel(sigma, phase_max)`. Dwells are Gamma with mean 1 slot and
  std `sigma`, sampled at integer slot times. `make_episode(..., jitter=...)` or
  `hop_index=...` (an explicit pattern). With jitter, `true_channels` is what is on air
  per slot, so next-channel scoring is unchanged. The default path is draw-for-draw the
  old one.

**Measured (`exp60`, 30 seeds x {lfsr, weak_seed, lcg}, M = 16, window 100, P_d 0.9,
P_fa 0.02, band 6).** Identification accuracy / next-channel top-1:

| sigma | sync | aligned | aligned, strength unknown |
|---|---|---|---|
| 0.00 | 1.00 / 0.59 | 1.00 / 0.59 | 1.00 / 0.59 |
| 0.10 | 0.91 / 0.54 | 1.00 / 0.58 | 1.00 / 0.58 |
| 0.20 | 0.83 / 0.48 | 0.99 / 0.53 | 0.99 / 0.53 |
| 0.30 | 0.67 / 0.39 | 1.00 / 0.46 | 1.00 / 0.49 |
| 0.40 | 0.46 / 0.28 | 0.99 / 0.41 | 0.97 / 0.42 |
| 0.00, start phase <= 3 | 0.53 / 0.37 | 1.00 / 0.58 | 1.00 / 0.57 |

**Reading.** The synchronous bank degrades steadily, not abruptly: it is 0.91 at
sigma 0.1 and falls off past 0.3, where its false-identification rate reaches 0.26 at
0.4 (aligned: 0.01). Almost all of the loss is on the non-cyclic generators (`weak_seed`,
`lcg`); LFSR is partly protected because state enumeration absorbs a one-hop shift and
MSPRT often stops before the first slip. An unknown start phase alone drops the
synchronous bank to 0.30 on `weak_seed` / `lcg`. The aligned bank stays at 0.97 or
better everywhere, including with a fixed generic jitter prior (5% / 5%) that is not told
the strength. The aligned bank is run mismatched on purpose: the generator has memory,
the lattice assumes a first-order drift.

Aligned top-1 still falls with sigma. Part of that is probably irreducible (the next
slot may repeat or skip a hop), but the ceiling was not measured here. Top-1 is the
bank's posterior-weighted prediction averaged over the whole window, including the slots
before identification. Only the identification bank was swept; the Fixed-Share
predictor with aligned experts is tested (`tests/test_align.py`) but not swept.

---

## 2026-12-30 — Search for the channel count, opt-in (`exp56`)

`prediction_expert_specs(M, any_modulus=True)` adds the `step_mod` family to rule search: constant
steps of unknown modulus, offset and optional skipped value. On three Phantom 3 recordings not used
before, next-hop accuracy with state carried is 0.90–0.93 for any assumed count from 36 to 48;
without it, 0.61–0.64 for 36, 41, 44 and 48. No loss above 0.002 on 39 simulated families, none on the Mavic.
Off by default: with 40 channels assumed it misses the hand-set 37 by about 0.03 on the next hop, which
was the bar set beforehand. Existing results are unaffected. Details: methodology §5.26.

## 2026-12-31 — Honest improvements: abstention fix, protocol experts, and a leave-one-out test

Follow-up to exp53/exp54, in answer to two questions: can the results be improved, and is a
rule-aware expert cheating? Three changes, all with the measurements behind them.

**The bank's false identifications are fixed (`fhew/experts.py`, exp53/exp54).** exp54's
identification bank named a generator family in 291 of 292 Bluetooth windows (and exp53's in
156 of 200 LoRaWAN windows) for keyed hoppers it has no expert for. The cause: the flexible
catch-all experts `chaos` and `markov` fit the *incidental* low-order structure a real keyed
hopper leaves -- a PRNG's short-period low bits, Bluetooth AFH's same-channel repeats -- and the
MSPRT posterior, which only ranks the hypotheses in the bank, then crowns one of them. A per-hop
likelihood-ratio floor against H_0 (`null_margin`) was not enough on its own, because that
structure is real and clears any margin a genuine chaotic source does. The fix is conceptual:
`chaos` and `markov` are **part of the none-of-the-above floor, not declarable answers**
(`floor_families`). They still compete in the posterior -- so they correctly out-rank a specific
family on data they explain -- but the bank declares a family only when an *exact-recovery*
expert genuinely matches, and abstains otherwise. Result: exp54 abstains on 290/292 windows
(2 `lcg`), exp53 on 189/200 (the 11 residual are exact claims, governed by refutation). Both
default off, so every simulated-identification result (exp12, exp13, exp21, exp22, ...) is
unchanged; the suite confirms it. Genuine sources still identify (sim check: LFSR/LCG/weak-seed
declare 9-10/10 with the floor on). Next-hop prediction is byte-for-byte unchanged -- this is an
abstention fix, not an accuracy change.

**Protocol experts, and the leave-one-protocol-out test (`experiments/protocol_experts.py`,
`exp55`).** A protocol expert is given a published standard's hop *algorithm* (Semtech
LoRaMac-node's channel choice; the Bluetooth BR/EDR hop kernel) and recovers its hidden state
(the PRNG seed, the master clock) from the observed hops by exhaustive search -- never the
answer. It joins the Fixed-Share mixture like any other expert (`ChannelPredictor` gains
`extra_experts`). exp55 runs the predictor with and without it on the same real streams:

| Data | n | with expert | without (rule-blind) | expert weight | bank abstains |
| --- | --- | --- | --- | --- | --- |
| LoED LoRaWAN | 15 | 1.000 | 0.444 | 0.97 | 15/15 |
| Rusins Bluetooth | 20 | 0.572 | 0.261 | 0.30 | 20/20 |

Removing the expert drops prediction to OTS's rule-blind number and the protocol-free bank
abstains, so the protocol score is entirely attributable to the published rule, not leakage: it
is an oracle, reported separately, never folded into OTS's zero-shot score. On an emitter the
protocol does not match, the search finds nothing and the expert stays at the uniform floor
(a non-matching synthetic stream: with 0.12, without 0.12), so including it is safe. The expert
list is fixed from the two standards up front, not after seeing the data; there are only a handful
of public protocols in a band.

**The universal predictor is already near its ceiling (negative result).** Warm-start and a
sharper/higher-order context expert were measured and do not help: on the LoRaMac-node 8-channel
devices, sweeping the context expert's order (4-8) and learning rate leaves second-half top-1 at
0.39-0.40. The gap to the order-2 n-gram ceiling (0.55) is **training data, not the model** -- the
n-gram was fit on thousands of hops of each device's history, while OTS starts each 400-uplink
window cold and an order-2 context over 8 channels barely fills before the window ends. Longer
windows recover part of it (400 -> 4000 slots lifts 0.46 -> 0.50), which is a data effect, not an
algorithmic one. So the honest improvement here is none: the zero-shot predictor is at the
information ceiling for the window it is given.

New: `experiments/protocol_experts.py`, `experiments/exp55_leave_one_protocol_out.py`,
`tests/test_protocol_experts.py`, and abstention-gate tests in `tests/test_bt_rusins.py`.
Core `fhew` changes (`null_margin`, `floor_families`, `extra_experts`) all default to the old
behaviour.

## 2026-12-30 — Two more real datasets: LoRaWAN uplinks (LoED, `exp53`) and classic Bluetooth with every hop observed (Rusins, `exp54`)

Two gaps in the real-data table motivated these. exp50's BLE hops were rebuilt from a sniffer
parked on one channel, so they followed the hop rule by construction, and no real hopper was
expected to be unpredictable. Both new tests use hops a receiver actually logged.

**exp53, LoED (Zenodo 4121430, CC BY 4.0).** Nine London gateways logged 5.3 million distinct
LoRaWAN data uplinks. The frame counter is the hop index, so a counter that no gateway heard is a real
miss (`experiments/lorawan_loed.py`). On the 40 devices with the longest runs, over the second half of
400-counter windows, OTS gets 0.40 top-1 (PPM-C 0.38, Markov-1 0.28, chance 0.17). On 8-channel
devices it gets 0.41 (PPM-C 0.39, chance 0.125). The 3-channel devices are at chance for every method
(0.36 against 0.33).
Ground truth: 15 of the 40 devices pick channels with Semtech LoRaMac-node's `rand1() % n`, an LCG
whose low bits cycle with period 8. The loader re-implements the stack's channel choice, and an
exhaustive 2^32 search recovers the generator state from 40 heard uplinks. In every one of those
devices' 75 windows the recovered state then calls every later uplink correctly (1.000). Without
the state, each uplink of such an 8-channel device reveals only about one bit of it: OTS gets 0.43
on them, and in the literature panel (three such devices) OTS 0.48 and the best trained network
0.53 (TCN-GRU). The bank names
the Markov family in 145 of 200 windows and H_0 in 44. In 11 windows (5.5%) it names a specific
keyed or algebraic family (`weak_seed`, `lcg`, `lfsr`): false identifications.

**exp54, Rusins wearable dataset (Data 9(4):53, 2024, CC BY-SA).** A USRP X310 recorded the whole
2.4 GHz band while a phone paired with and streamed to 32 wearables. The authors' decoded bursts give
each hop's measured frequency and start time, so nothing is rebuilt (`experiments/bt_rusins.py`). The
recording's channelised files never cover 15 of the 79 channels, a real partial-band sensor
(passed to OTS as blanked channels).
Ground truth: the loader implements the BR/EDR basic hop-selection kernel and searches the 2^27
master clocks. With the master's address from the metadata (`data/rusins_devices.json`), the standard
rule explains a median 0.88 of each piconet's detections. It explains at least 80% of 65 of the 94
piconets with a known master, and 54 of those switch from basic hopping to AFH's same-channel
mechanism during the recording (phone-mastered piconets about a second after connecting; JBL, when
it is master, near the start of audio). The unexplained rest is mostly AFH remapping around unused
channels, which is not modelled.
Prediction, 100 piconets, second half of 800-slot windows: OTS 0.24, PPM-C 0.13, Markov-1 0.12,
chance 0.016. The kernel with a recovered clock gets 0.93. OTS's gain comes from the same-channel
mechanism (a slave slot repeats the master's channel), which it learns without being told. In the
literature panel the trained networks fail (0.02-0.09): a 2,000-slot training half holds a few
hundred labelled hops for 79 classes. **The bank fails here**: it declares a family in 291 of 292
windows (`chaos` 212, `markov` 77) for a keyed hopper it has no expert for.

Both experiments need the data (`--data`; LoED: the release zip; Rusins: the `_decoded_data` folder,
776 MB of `pubfaili.edi.lv/wearsecdata`). With `--literature` they took about 30 minutes (exp53,
2 workers) and 90 minutes (exp54, 4 workers). Their result files are kept in `docs/reports/data/`, figures in `docs/figures/`.
`scripts/real_data_report.py` gains the two datasets, extractors and report sections (the consolidated
`.docx`/`.xlsx` were not rebuilt here, because exp44-exp52's result files are not in this checkout).
The known-rule searches use numba when it is installed (`pip install .[realdata]`), numpy otherwise.
13 new tests; full suite 581 passed, 1 skipped.

## 2026-12-30 — Real-data branches merged; consolidated report and workbook

Five sessions had tested OTS on recorded hopping, each on its own branch. They are merged
into `claude/inspiring-feynman-bsrjoy`: `claude/elegant-volta-hzu7b2` (Tampere drone
recordings, the `sweep` and `cycle` experts and the claim test), `claude/busy-gates-o4uzw2`
(RFUAV Mavic 3 Pro and DroneRFa Phantom 3 hops; power-of-two families moved to
`fhew/config.py`) and `claude/vibrant-dirac-22pndv-qnhnkp` (InSecTT BLE and LOG-a-TEC 6TiSCH;
`share_on_silence` on the Fixed-Share mixture; the exp14 Markov one-slot-late fix). The
branches reused experiment numbers, so the real-data experiments are renumbered
`exp44`-`exp52`, one number each (README, section "Real data", has the old numbers).

**Interactions fixed in the merge.** `scripts/run_all.py` had two `exp44`/`exp45` keys
(one silently replaced RFUAV); the Tampere test expected the power-of-two experts on links
where the configuration now leaves them out; the 6TiSCH literature panel now runs all six
literature predictors; `tests/test_share_rate.py` leaves out the `sweep` and `cycle` experts
from its silent-stream check, because they spread weight through their own switch hazard
on empty slots, as designed. Full suite: 569 passed.

**Every real-data experiment was run again on the merged code.** The results are in
`docs/reports/OTS_real_data_results.docx` (datasets, method, results per dataset, against
the published predictors, identification, switch tracking, conformal sets, limits) and
`docs/reports/OTS_real_data_results.xlsx` (every number in long tables, and a Summary
sheet of formulas over them). Both are written by `python -m scripts.real_data_report`
(the `.docx` through `scripts/report_docx.js`). The merged code predicts better than the
branches' own on data from other branches: RFUAV from cold 0.90 → 0.92 as captured and
0.77 → 0.81 very noisy; single 6TiSCH devices in the literature panel 0.90 → 0.97. Which
merged change accounts for which gain was not separated. Experiment figures in
`docs/figures/` are replaced by the re-run versions.

**exp52 on the merged code.** The share step on empty slots still costs OTS on long
silences: single 6TiSCH devices average 0.97 over the literature segments with the default
(worst segment 0.64; 0.56 after 200-1000 empty slotframes), and 1.00 on every segment with
`share_on_silence=False`, as on the 6TiSCH branch (0.90 → 1.00 there). The new experts'
own switch hazard did not undo the gated version on these streams.

---

## 2026-12-29 — exp44: three more literature predictors (CNN-LSTM, TCN-GRU, Transformer)

`experiments/rfuav_baselines.py` adds three re-implementations, again from the abstracts:
a **CNN-LSTM** (after Basak et al., IEEE TCCN 2023) pretrained on 14 families of simulated
hoppers and fine-tuned on each radio, the paper's transfer learning; a **TCN-GRU** (after
Zhong et al., IEICE Trans. Fund. 2024) with a four-configuration search on held-out data
in place of its Bayesian optimisation; and a **Transformer over phase-space delay vectors**
(after Cao et al., 2025). Same protocol and hops as the first three. The literature
figure becomes an annotated heatmap (eight methods); `tests/test_rfuav_baselines.py` now
has 17 tests (phase-space embedding, pretraining source, causality and fitting a fixed
table for every network).

**Found.** TCN-GRU is the strongest trained model: 1.00 on FrSky and Futaba as captured,
0.88 very noisy (OTS 0.98 and 0.90), and 0.98 on the T10J against OTS's 0.89. Every
trained network still collapses on the DJI radios (best 0.40), CNN-LSTM's transfer
included. The phase-space Transformer falls from 0.85 to 0.24 on FrSky and Futaba under
heavy noise, and training three times longer did not change it.

---

## 2026-12-29 — exp44: the literature's hop predictors on the RFUAV recordings

No published hop predictor has been run on RFUAV (its own benchmark and every paper
citing it classify or detect drones). Three from the FH-prediction literature are now
re-implemented and run on the RFUAV hop records, under those papers' protocol: train on
the first half of a recording, predict the second.

**New (`experiments/rfuav_baselines.py`, on the numpy autograd `fhew/nn.py`, no torch).**
A TCN (after Li et al., ISAES 2026), a CNN with temporal attention over the recent hop
indices (after Li et al., CNIOT 2026), and Bluetooth LE channel-selection-#1 parameter
recovery (after Karoliny et al., ICC 2023). Written from the abstracts; adapted to
next-channel classification. `exp44.literature_panel` trains the networks (three seeds,
early stopping) and runs OTS, BLE recovery, repeat and PPM-C online over the same streams;
all are scored on the same second-half hops. New figure
`docs/figures/exp44_rfuav_literature.png`; `tests/test_rfuav_baselines.py` (9: causality,
split hygiene, learning a fixed table, BLE recovery through 30% missed hops and abstention
on a random sequence).

**Found.** On FrSky and Futaba the TCN matches OTS (0.99 vs 0.98 as captured, 0.88 vs
0.90 very noisy) and beats it on the Futaba T10J (0.97 vs 0.89), but needs half the
recording labelled. On the DJI radios both networks collapse (TCN 0.01-0.74) because the
hop table changes after the training half; OTS and repeat follow the change (0.95 mean
on the table radios as captured, against 0.57 and 0.59 for the networks). BLE recovery
fits only FrSky (1.00 as captured), whose rule is channel selection #1 mod 47.

**Limits.** Re-implementations from abstracts, not the authors' code; trained on 67-821
slots per radio; the networks get reference labels for the training half (generous).

---

## 2026-12-29 — OTS on real radios: the RFUAV recordings (exp44)

Until now every result came from simulated hop sequences and simulated detections.
`exp44` runs OTS on over-the-air IQ of 16 commercial drone controllers from RFUAV
(Shi et al., arXiv:2503.09033; Hugging Face `kitofrank/RFUAV`, Apache-2.0).

**New (`fhew/iq.py`).** The front end the simulator abstracts away: chunked averaged
STFT, burst finding against a per-bin noise floor, the hop track (look-alike bursts that
move in frequency on a regular clock; both antenna levels of a two-antenna radio), the
channel raster, the hop clock (a timing frame of 1-3 hops, so missed hops leave empty
slots), off-clock and stray-frequency rejection (`settle`), a per-channel energy detector
on the raw samples with optional added noise, and `calibrate_sensor`, which estimates
`(P_d, P_fa)` from detection counts alone. `tests/test_iq.py` (15) checks every step on
synthetic IQ with a known sequence (uneven hop spacing, notched bursts, a video link,
overlapping channels, missed hops).

**New (`experiments/exp44_rfuav.py`, `data/rfuav_hops/`).** Hop records for the 18 radios
with raw packs on Hugging Face, from the first 800 MB of each pack (70 kB committed,
provenance in `source.json`; two radios excluded, with the reason). Per radio: next-hop
top-1 for OTS and five baselines (repeat-best-lag, PPM-C, Markov-1, stay, occupancy) as
captured and at two added-noise levels; the identification bank's algebraic claims and
whether they then predict; `SwitchTracker` alarms against the reference's table changes;
conformal coverage; and the reference's own structure (period, best exact affine rule).
`tests/test_exp44_rfuav.py` (6). Registered in `scripts/run_all.py`.

**Found.** FrSky (3 radios) hops an arithmetic progression mod 47, and Futaba (4) an
affine map mod 23 or 31 that skips its fixed point (the T10J inserts it once per cycle).
On those 7, OTS gets 0.95 top-1 as captured and 0.89 very noisy, against 0.65 and 0.43 for
the best baseline, and its `lcg_full` claims hold (an affine map mod M is a full-state
LCG). FlySky, DJI and Devention (9 radios) cycle tables of 3-32 channels; there OTS ties a
lag-P repeat predictor (0.85 vs 0.87) and trails it under heavy noise (0.67 vs 0.71). 3 of
21 algebraic claims fail (twice `lcg_full` on the T10J, once `lfsr` on the FS-i6X). The
switch tracker finds all 13 table changes of the DJI radios, at most 4 hops late and with
no false alarm there,
and raises 6 false alarms on the T10J (one per cycle) and 1 on the FlySky EL18.

**Limits.** The reference is the front end's reading of a high-SNR capture (not a
transmitter log) and supplies the slot timing; low SNR is added white noise; 1-4 s per
radio, so some radios give one 120-slot engagement. Details: README, "Real radios".

---
## 2026-12-30 — Word document with the dataset and all results

**New.** `docs/OTS_full_results.docx`: the dataset, the test set-up, every result of exp47, exp48 and exp49 and every graph (12 figures,
27 tables), with each method on each link in an appendix. No new measurements. `docs/OTS_drone_results.docx` is unchanged.

## 2026-12-30 — Word document describing the Tampere dataset

**New.** `docs/Tampere_drone_dataset.docx`: the 19 recordings, the twelve hopping links, the wide signals, how to read the files, the
extracted hop files, limits, licence and checksums. All 19 files were checked against the MD5 sums on Zenodo.

## 2026-12-29 — Published hop predictors on the recorded drones (exp49)

**New.** `experiments/exp49_tampere_literature.py` runs the six re-implemented methods of `experiments/rfuav_baselines.py` (copied
unchanged from `claude/inspiring-feynman-bsrjoy`, commit `950843b`) on the twelve Tampere links and on simulated hoppers. It trains the networks in
three ways and adds `BLEFollower`, a Bluetooth LE follower that knows the standard. `exp48.draw_hops` takes an optional `M`. 8 tests. The Word
report has a new section 3 and an appendix with every method on every link.

**Result.** Mean top-1 over the links, second half: as recorded OTS 0.88, best published 0.86; contested 0.82 against 0.51.
OTS is beaten on the Mambo under contested loss and on both Yuneec links.

**Note for `exp44_rfuav`.** Early stopping on the last 15 % of a short training half can keep a barely trained network: when the
held-out score stays at zero, the first checkpoint wins. That lowered the TCN here by up to 0.2 on single links, and may do the same to the
trained networks on the shorter RFUAV records.

## 2026-12-29 — Fixes for the weaknesses the recorded drones exposed (exp48)

**Changed (`fhew/experts.py`, `fhew/tracker.py`, `fhew/config.py`), all on by default.**

- `RuleSearchHypothesis` drops a rule for its own misses and not for being behind, and re-syncs a
  rule's history by weighing ghosts against jumps, not after two misses in a row.
- New prediction experts `sweep` (constant step, wrapped or reflected, may change) and `cycle` (any
  table repeating within 128 hops), both exact filters that need no clean slots.
- The bank and the switch tracker hold back an LCG with multiplier 1 until a wrap-around is
  confirmed. `HypothesisBank.claim_stands` / `refuted_at` say whether later hops have refuted a
  declared family. `declared` and `tau_stop` keep their meaning.

**Measured.** `exp48` (new): simulated hoppers of the recorded kinds with random parameters, against the
code before the fixes on the same episodes. Contested sensor, second half: constant step 0.76 →
1.00, reflected sweep 0.41 → 1.00, with a step change 0.17 → 0.92, random table 0.46 → 0.80,
Bluetooth LE 0.49 → 0.93, random 0.03 → 0.03. False declarations 66 → 17 of 720, one still standing at
the end. On the recordings (a check, since they prompted the fixes): Mavic Pro 0.57 → 0.98, Mambo
0.61 → 0.91, constant-step links under contested loss 0.56–0.80 → 0.94–0.97.

**Re-measured.** exp14, 18, 19, 20, 24, 36, 37, 38, 41; README, methodology and figures updated. No
conclusion changes. Slightly worse: the contested LFSR conformal set (exp38 D) and one missed
switch of 30 (exp18, contested).

**Not re-measured.** The paper's data and text (`docs/paper`), the recorded dashboard traces, exp23 and
exp43 (need torch), exp25 (runtime), exp26 and exp27 (closed-loop evasion and deception) and exp30
still come from the predictor before this change.

## 2026-12-29 — Recorded drones: OTS on the Tampere dataset (exp47)

**New.** `fhew/recordings.py` turns an int16 IQ recording into the `Observation` stream.
`scripts/extract_hops.py` runs it (settings in `configs/tampere.yaml`), and
`experiments/exp47_tampere_recordings.py` runs OTS on the result. The extracted hop sequences are
in `data/tampere/hops` with attribution (Zenodo 4264467, CC BY 4.0). 26 tests: known sequences
rendered to IQ must come back exactly, and every stored sequence must follow its documented rule.

**Result.** Eight of ten drones hop, over twelve links, and every hop was recovered. OTS top-1
as recorded is 1.00 on the eight constant-step DJI links, where repeating the last step also
scores 1.00; 0.57 on the Mavic Pro (0.76 for repeating the last step); 0.61 on the Mambo (0.65
for PPM); 0.20 and 0.21 on the two Yuneec links (0.24 and 0.21 for PPM). Under contested simulated
loss the DJI links score 0.56 to 0.80 against 0.10 to 0.16. Conformal coverage is 0.89 to 1.00.

**What the recordings corrected in the plan.** `lfsr` and `filtered_lfsr` cannot be built at most
real `M`. The strongest signal is often a video downlink, and once a Bluetooth advertiser. A
per-bin *median* is not a noise floor. Slots are not always evenly spaced. The 5.8 GHz files
hold hopping links too.

**Open, in OTS itself.** Four weaknesses: a false `lcg_full` on the Mavic Pro, repeat rules discarded too
early, a known rule lost under the contested sensor, no model of a reflected sweep. Fixed the
same day, see the entry above. The scores in this entry are from before the fixes.
## 2026-12-30 — Second real drone: DJI Phantom 3 from DroneRFa (`exp46`)

**Data.** `scripts/extract_dronerfa_hops.py` → `data/dronerfa_phantom3_hops.csv` (13 recordings,
CC BY-NC-SA 4.0, see the `.source.json`). DroneRFa is continuous for only 0.1 s at a time.

**Result.** The link hops +15 channels modulo 37. Restarted every 0.1 s, OTS gets 0.740 top-1 (0.83
once it has seen four hops) where PPM-C and Markov-1 get 0; with state carried across gaps,
0.923. A one-line "same step again" rule gets 0.812 / 0.882; a TCN trained on this link 0.982.
Told 36 channels instead of 37, OTS falls to 0.325 / 0.605. Details: methodology §5.25.

**Fix (`fhew/config.py`).** `ChannelPredictor` raised for any channel count that is not a power
of two. The LFSR experts are now left out there, as `tracker_bank_specs` already did;
`POWER_OF_TWO_FAMILIES` and `is_power_of_two` moved from `fhew/tracker.py` to `fhew/config.py`
(still importable from the tracker).

## 2026-12-29 — First test on real hops: DJI Mavic 3 Pro (`exp45`)

**Data.** `scripts/extract_rfuav_hops.py` turns the raw IQ of RFUAV's DJI Mavic 3 Pro captures
into `data/rfuav_mavic3pro_hops.csv` (2,436 continuous hop slots, 1,973 in-band hops, per-channel
energies; provenance in the `.source.json`). `fhew/realdata.py` loads it, draws detections at
lower SNR and scores time-frequency overlap.

**Result.** The untuned default predictor gets 0.843 top-1 (0.858 when told which slots were
empty; chance 0.03). PPM-C with the same information gets 0.867: a tie. OTS is ahead under added
noise (0.58 against 0.35 with 72 % of hops detected). Errors sit in the first ~120 ms after the
link changes its pattern, where PPM-C re-locks faster. Details and limits: methodology §5.24.

**Not tested.** The recordings of Thiele et al. 2023 are not public as far as we found. The public
DroneRF set (not DroneRFa) also has a "Phantom" but its samples are real-valued (the band folds
onto itself) and the segment inspected shows wideband bursts, not narrowband hops, so it was
not used. DroneRFa followed on 2026-12-30.

## 2026-12-28 — Switch baselines at matched ARL, an e-SR switch rule, noisy-feedback check, rule removal

**Switch baselines (`exp57`, `fhew.regime.RestartingPredictor`).** The tracker is now
compared with detect-then-restart systems at the same false-alarm rate. Next-hop top-1
after a switch: tracker 0.71 / 0.68 (strong / typical), best baseline 0.63 / 0.55, oracle
restart 0.72 / 0.69, at 44–50 ms per hop against 2.

**e-SR rule (`fhew.regime.SREDetector`, `SwitchTracker(detector="e_sr")`).** A stated
average run length (Proposition 15). Best detector for the restart baseline. In the tracker
it matches the posterior rule and changes no forecast, so the posterior rule stays the
default. The stated ARL holds pooled up to about 1,100 hops and fails on single
algorithms the experts misfit.

**Noisy feedback (`exp58`).** Remark 1's bound on true-hop coverage was never exceeded
in 450 episodes, but it is loose. Reported as an empirical check.

**Rule removal (`fhew/experts.py`, `exp59`).** `affine2` and `quad1` are gone from
`default_rule_library`: they were the exact rules of `lagged_fib` and `quadratic_cg`. In
the tracker's light library the effect is real: `lagged_fib` 0.87 → 0.71 and
`quadratic_cg` 0.94 → 0.87 over 120 hops (typical sensor), and lower exp18 accuracy. In the default library
it is nearly nil (0.875 → 0.870), because `affine3` and `bilinear2` contain every order-2
affine rule; exp14's table does not move. Dropping those too gives 0.70 on `lagged_fib`
and costs `linear_rec` 0.83 → 0.69 and `nonlinear_rec` 0.90 → 0.76. Not done.

## 2026-12-31 — CaM: calibration that survives self-blanking, with floors and a converse

Proposition 1 only covered the clean sub-stream, because under self-blanking the label
is censored exactly when the jam lands. This entry adds:

- **CaM** (`fhew/cam.py`, Theorem 11): an unbiased per-slot measurement of the miss
  bit from the sensor model, fed to ACI, with a deterministic full-stream bound and an
  anytime-valid Bennett-mixture confidence sequence.
- **Observability** (Proposition 10) and the **HCR floor** (Theorem 12): CaM is optimal
  on hit slots and within 2x worst case.
- A **self-interference sensor** (`fhew/selfint.py`) and per-channel emission
  likelihoods (`fhew/sensor.py`).
- The **minimax tone-spend converse** (Theorem 13, `fhew/theory.py`).
- **Robust risk control** over a sensor box (Proposition 14).

`OTSJammer` gains `cam=`, `cam_robust=` and `horizon=`. The deterministic experts
precomputed only 256 slots, which silently broke blanked engagements longer than
that. Experiments `exp68`-`exp70` are registered opt-in in `scripts.run_all`; tests
are in `tests/test_cam.py`. Results are in the README section. Caveats:

- The predictor itself is blinded inside the set; CaM fixes calibration, not
  prediction.
- The certificate is loose: the bound is 0.15-0.32 against a true miss of about 0.10.
- At high isolation, CSPRNG coverage with partial evidence is 0.885-0.89, slightly
  under target.
- Unmodelled receiver memory breaks the guarantee.

---

## 2026-12-08 — PSRO certificate: random-barrage jammer closes the oracle gap

The exp28 certificate reported a meta-Nash denial of **0.074** with exploitability
**0.001**, and explained the low value as reactive evaders beating Theorem 3's
oblivious-hopper ceiling. That was wrong. A jammer that plays the uniform-optimal
tone plan (`exact_dp` on the barrage floor: 2 tones at power 1.5 for M = 16,
budget 3) on channels drawn afresh every slot gets ~2/16 against *any* hopper,
because nothing the hopper sees tells it where the next tones go. Checked by hand at
0.122 ± 0.002 over 39,000 slots. So the meta jammer at 0.074 was beatable, and the
0.001 was an oracle gap: the best-response library had no randomised jammer.

**Change (`fhew/rl/env.py`, `fhew/rl/psro.py`).** New `RandomBarrageJammer`, added
to `jammer_library` as `lib_random_barrage` (oracle library only, so PSRO has to
discover it). It takes a fresh per-episode key through `reseed`, like keyed hoppers.
`run_engagement` spawns the hopper key first and the jammer key second whenever
either side reseeds, so a hopper's key is the same whatever jammer it meets (common
random numbers hold).

**Re-measured (`exp28`, 8 seeds, 6 iterations, converged).** Exploitability ≥ 0.326 →
0.000 (held-out 0.37 → 0.009). Meta-Nash denial 0.114 (held-out 0.126). The random
barrage gets 0.113 against the final meta hopper. An oblivious CSPRNG holds the
final meta jammer to 0.128. Uniform ceiling `G* = 0.123`. PSRO picks the random
barrage as the jammer best response at iteration 1. The final meta jammer is 95%
random barrage, 5% OTS knapsack; the meta hopper is 80% PPO hopper, 20% DQN.

**Reading.** The game value is pinned at the uniform rate from both sides: Theorem 3
from the hopper side, the random barrage from the jammer side. Every deterministic
jammer, the pipeline included, can be steered by a reactive evader, so in the
worst case over learned hoppers the jammer's safe play is to stop predicting. The
pipeline's value is against hoppers that are *not* worst case (the identified,
oblivious ones); that gap is what safe exploitation would have to measure. Not done
here.

**Docs.** README §9/§13 paragraph and exp28 table row, exp28 and exp33 docstrings,
`psro.py` docstrings, the dashboard game caption (`dashboard/views/game.js`, with the
game block re-recorded) and the C15 row of the 2026-12-07 literature survey now carry
the new numbers. `docs/figures/exp28_psro_exploitability.png` was refreshed. Three new
tests in `tests/test_rl.py`: the random barrage holds lfsr, the evader and the EXP3
bandit to the uniform rate while a deterministic barrage loses to the evader; its key
is fresh per episode and common across opponents; the jammer key leaves the hopper's
key unchanged.

## 2026-12-05 — Audit fixes: a live CDT knob, honest certificates, clean held-out sets, spec baselines

An end-to-end review (code vs the Revision 3.1 spec vs the experiment outputs) found
places where the code did not do what the docs claimed. Each is fixed and re-measured;
the old claims are corrected where they appear. Merged with the 2026-12-01 work on
this branch (Propositions 5 and 6 are theirs; the CDT result below is Proposition 7).

**CDT knob was inert → now a calibrated lever (`fhew/allocator.py`, `fhew/duel.py`).**
`λ` used to be a floor on the predictive applied *before* a budget-exhausting knapsack;
it never changed which channels were funded, so "CDT-calibrated" was vacuous. `λ` is
now the knapsack's **coverage-mass target** (fund by `p/c` density until the funded mass
reaches `λ`, at least one channel), so the funded set is nested in `λ` and the loss is
monotone. `OTSJammer` books the loss of the power it committed against the next slot's
clean *observed* label; `CDTController.summary()` reports the bound and its saturation
diagnostics; `tone_rule="kappa"` keeps the old confidence-to-tones map as an ablation.
**Proposition 7** (`docs/theory.md`, `fhew.theory.cdt_trace`): mean loss ≤
`α + (1 − λ_1)/(ηT)` + a saturation term that is zero when a safe band exists and
otherwise *reports* infeasibility (the old "α + O(1/T) for any sequence" is false once
the clip binds). Checked in exp35 panel D (holds on every duel) and exp16 panel C (the
loss-vs-tones frontier).

**Information parity in calibration (`fhew/conformal.py`, `fhew/duel.py`, exp20/24).**
ACI and CDT were calibrated against the hidden true channel in `run_duel` and in the
conformal evaluation. Both now calibrate only on the clean observed label (a false
alarm with probability `ε`, Proposition 1's label-noise term); `feedback="truth_on_clean"`
survives only as an oracle ablation.

**PSRO certificate (`fhew/rl/psro.py`, exp28, dashboard).** One noisy RL best response
from a uniform start was reported as "exploitability". Now: an exact LP meta-Nash
(`lp_nash`), a best-response oracle that adds a library of strong hand-built strategies
to the trained RL response, common random numbers, measured best responses added to the
populations, and exploitability reported as a **lower bound** and re-measured on
held-out seeds. exp28 (8 seeds): ≥ 0.326 → 0.001 (held-out 0.37 → 0.000); meta-Nash
denial 0.074. That is below the 0.131 the pipeline gets on an oblivious CSPRNG because
the meta hopper evades reactively — not a Theorem 3 violation (wording fixed in
exp28 / exp33).

**Tape replay in RL (`fhew/rl/env.py`, exp29, PSRO).** Scripted hoppers replayed one
fixed tape every episode, so a learned jammer could memorise it. `GeneratorHopper` now
takes a factory and draws a per-episode key (`episode_key_rng`); exp29 trains on one key
(fresh trajectory each episode) and evaluates on that key **and on held-out keys**.
Result: the learned jammer learns a peaky Markov key (0.57) but not the family (0.12 on
held-out keys vs the pipeline's 0.65); it cannot crack the LFSR (0.14 vs 0.82). The old
"matches the pipeline on Markov" claim is withdrawn.

**Held-out contamination (`fhew/generators.py`, `fhew/neural.py`, exp14 / exp30).**
`quadratic_cg` was one fixed 16-cycle for every instance (a `lookup_table` member), and
three pretraining families contained the lag-2 Fibonacci rule. Coefficients are now
drawn per instance; `quadratic_cg_trunc` (hidden state, top bits) is added; the neural
expert's held-out set is `lagged_fib`, `quadratic_cg_trunc`, `sine_map`, with a test
pinning "no pretraining family contains a held-out family". exp14 gains attribution
arms (universal experts only; typical sensor) and the rerun re-scopes the headline:
`lagged_fib` 1.00 vs 0.35 for the identification-only bank, but the universal experts
alone reach 0.84 (strong) / 0.34 (typical sensor) — rule search, whose affine family
contains the lag-2 rule, carries it under loss — and the hidden-state
`quadratic_cg_trunc` stays at chance for every method. exp30 rerun on the clean
held-out set: alone, the networks score 0.19 on `lagged_fib` and 0.07 on
`quadratic_cg_trunc` — the earlier "1.00 zero-shot on held-out quadratic-CG" measured
memorisation of a pretraining `lookup_table` instance and is withdrawn.

**LCG-degenerate quadratic instances (`fhew/generators.py`).** The per-instance draw
allowed `a = 0` and `a = m/2`; since `x(x-1)` is always even, `2a = 0 (mod m)` makes
`a x^2 = a x` for every `x`, so the "quadratic" generator was literally an LCG — a
quarter of the `M = 16` instances. exp37 scored the bank's correct "lcg" answer on two of
them as an out-of-bank false identification (0.017). `full_period_params` now excludes
those `a` (`is_affine`, tested). Reruns: exp37 paper-setting out-of-bank hard false-ID
0.000 vs 0.225 for the pairwise SPRT; exp22 bank 0.015 vs SPRT 0.25–0.28 (the residual
bank errors are 4 of 100 genuine quadratic cycles whose first five hops fit an LFSR or
LCG, so the MSPRT stops early — reported, not hidden); exp14 bank-only typical-sensor
quadratic-CG 0.53; exp36 quadratic-CG at `M = 128` 0.85; exp38 Fixed-Share recovery
0.34. exp20's conformal table was also stale (2026-11-10): the held-out `lagged_fib` /
`quadratic_cg` sets are now ~1 channel at coverage 1.00 (were 7.8 / 12.6 tones), and the
paper's denial paragraph (exp24) and identification-baselines table (exp22) are
updated. The paper's `extra_*` data (2026-11-10, fixed 16-cycle quadratic generator)
are regenerated; the paper's confusion text no longer says held-out sources are
"never" misnamed (measured: at most 0.03, Markov 0.05).

**Label noise after the information-parity fix (`fhew/conformal.py`, exp38 D).**
Calibrating on the observed clean label is a false alarm with probability `ε`
(0.35 at the contested sensor), so plain ACI must cover random false alarms and its
set grows toward the whole plan: ≈ 10 tones on a pinned-down LFSR (it was ≈ 1.8 while
calibration peeked at the true hop). `ConformalChannelPredictor(label_noise="auto")`
calibrates on the unbiased true-miss estimate `(err − ε(M−|S|)/(M−1)) / (1 − εM/(M−1))`
(`docs/theory.md` Remark 1, `fhew.theory.aci_debiased_miss_bound`): 9.7 → 3.2 tones at
the same true coverage, strong sensor unchanged. Opt-in, because it trusts `P_d`/`P_fa`.

**Spec baselines (`fhew/online_conformal.py`, exp41, `fhew/sorter.py`).** DtACI,
a SAOCP-style strongly adaptive calibrator (simplified meta-learner, documented), split
conformal and the plug-in APS set behind one interface; batch conformal risk control
for `λ`; `OTSJammer(set_calibrator="dtaci"|"saocp")`. Look-through self-blanking in
`run_duel(look_through=k, calibrate_on=...)` with a blanking-aware emission
(`Observation.blanked`). `DBSCANSorter` joins exp34. exp41 (10 seeds): after an LFSR → CSPRNG → LFSR switch the
worst 50-slot coverage is 0.04 (split CP), 0.66 (ACI), 0.80 (DtACI), 0.83 (SAOCP-style);
a frozen batch-CRC `λ̂` misses its target on every seed after an LFSR → Markov switch
(0.74 vs α = 0.5) where CDT re-targets (0.52); naive calibration under self-blanking
believes a 0.42 loss when the truth is 0.08 and doubles its tones, look-through-only
calibration is unbiased. exp34: the classical MHT matches or beats the GAT sorter on the
close-fingerprint decoy (0.99 vs 0.96); DBSCAN merges that decoy (purity 0.51).

**Housekeeping.** `fhew.rl` lazy export of a non-existent `replicator_nash` fixed;
`scripts/run_all.py` registers exp22–27 and exp41; exp35 panel A flags vacuous bounds;
exp32 wording matches its numbers; README scope section lists what the spec names but
the repo does not build (Global PSRO, TD-MPC2, a shared Mamba-2 latent with masked-hop
pretraining, an open-set embedding score, HDW, a self-tuned CDT step). Tests: 363.

---

## 2026-12-01 — Inverse game: recover the adversary's latent utility (B8)

- `fhew/inverse_game.py` — a `QuantalResponseEmitter` that plays the entropy-regularised
  best response to a latent utility (jam-avoidance, stickiness, reconnaissance preference);
  `recover_qre_mle` (convex multinomial-logistic recovery), `recover_monotone_ivi`
  (monotone inverse variational inequality with the LMI `Q >= 0`, solved by PSD-cone
  projected-gradient SDP), `recover_receding_horizon` (sliding-window Tikhonov for a
  drifting objective), and `rademacher_bound` (the finite-sample generalisation guarantee).
- **exp40.** MLE recovery is consistent (error ~ 1/sqrt(n)); the held-out log-loss gap
  stays under the Rademacher bound at every n (both ~ 1/sqrt(n)); the receding-horizon
  estimator tracks an objective that switches jam-averse -> sticky mid-engagement; the
  monotone-IVI SDP recovers a PSD interaction predicting held-out play to ~0.002.
- **Proposition 6** (`docs/theory.md`): the recovery is a convex MLE with a Rademacher +
  McDiarmid guarantee; the monotone-IVI LMI makes the equilibrium inverse well-posed; the
  identifiability note (flat features unrecoverable, collinear jointly-only).
- Tests: `tests/test_inverse_game.py` (7). run_all registers exp40 (opt-in); README + theory.

---

## 2026-12-01 — Learning-rule identification: put the learner in the bank

- `fhew/learners.py` — replayable learner models (EXP3, Exp3-IX, epsilon-greedy
  Q-learning, Hedge, follower-avoid), a `LearnerHypothesis` that replays the learner from
  a shared `JamLog` (the jammer's own committed power) and the shared effect model and is
  scored by the same detection-level likelihood as the generator families,
  `build_identification_bank` mixing generator + learner + H_0 hypotheses, a
  `ReactiveSpotJammer` excitation source, `LearnerEmitter` + `learner_exp3/qlearn/hedge`
  registry generators, and the identifiability helpers (`fisher_information_eta`,
  `persistent_excitation`).
- **exp39.** Rule confusion matrix (EXP3/Exp3-IX/Hedge 0.95-1.00; oblivious LFSR/Markov to
  their own family, CSPRNG to unknown — none-of-the-above safe, 0 spurious learner-IDs);
  persistent-excitation panel (Hedge identifiable only when excited, EXP3 self-excites);
  robustness vs P_d (Hedge/EXP3 robust, epsilon-greedy Q cliffs under erasure — the
  near-deterministic replay desync, a documented boundary).
- **Proposition 5** (`docs/theory.md`, `fhew/theory.py`): a full-information Hedge
  learner's rate is identifiable iff the jamming is persistently exciting; the per-slot
  Fisher information is Var_{p_t}(cumulative loss), zero exactly on unexcited slots. This
  reframes the active probe as optimal input design for identification. Gain-based EXP3
  self-excites (remark).
- Tests: `tests/test_learners.py` (11). run_all registers exp39 (opt-in); README + paper.

---

## 2026-12-01 — Scaling to M = 64/128, full statistics, sensitivity

- **exp36 (scaling).** M = 16 / 64 / 128, 30 seeds, load-matched (P_fa = 0.16/M) and
  stress (P_fa = 0.01) sensors. Holds: deterministic identification (1.00, faster with M),
  deterministic and held-out structured prediction (>= 0.83), ACI coverage (~0.90),
  LFSR denial, CSPRNG denial on Theorem 3's ceiling (denied-fraction version,
  `fhew.theory.uniform_denied_fraction_ceiling`). Does not hold: first-order Markov
  hoppers (identification 1.00 -> 0.63, prediction 0.28 -> 0.01 at M = 128).
  **Safety finding:** at M = 128 the ungated bank names an algebraic family for 7 % of
  Markov emitters after a two-hop chance match (MSPRT and e-process alike, because the
  Markov expert's online likelihood lags the true law). New `HypothesisBank(min_clean=n)`
  evidence gate (also `build_bank` / `make_bank`); n = 3 removes it for ~1 extra hop.
  Default stays 0, so earlier results are unchanged.
- **exp37 (headline statistics)** + `fhew/stats.py` (paired bootstrap, Wilcoxon, Holm,
  Wilson). Paired on identical episodes, >= 30 seeds, Holm across 13 comparisons. All
  paper-setting claims survive (out-of-bank hard false-ID 0.000 vs 0.208; CSPRNG 0.000 vs
  0.800; sensor-aware vs naive 0.978 vs 0.600 at P_d = 0.5); held-out top-1 +0.22, ACI vs
  top-3 +0.23, MHT decoy fix, refit DQN, MLP head all significant. Not significant: in-bank
  accuracy vs SPRT (tied), proposed vs PPM-C held-out (+0.014), and the bank-vs-SPRT
  safety gap on the four-family conference bank (0.000 vs 0.033).
- **exp38 (sensitivity).** ACI alpha x gamma (bound holds in every cell), Fixed-Share
  share (any nonzero value recovers; zero does not), H_0 prior mass (the default 0.2 is
  the smallest that keeps out-of-bank hard false-ID at zero).
- Standalone seed defaults raised to 30 for exp14, 19, 20, 26, 27, 29, 30, 33, 34;
  `run_all` registers exp35-38 (exp36 opt-in). Paper gains a "Scaling, statistics and
  sensitivity" subsection. Tests: `tests/test_stats.py`.

---

## 2026-12-01 — Theory: four stated, proved and checked results

`docs/theory.md` (full proofs) and `docs/paper/ieee/theory_section.tex` (statements and
sketches, now Section "Theoretical Guarantees" of the paper); computable bounds in
`fhew/theory.py`; episode-by-episode checks in exp35 (and exp21 for Proposition 4).

- **Proposition 1 (conformal -> denial transfer).** Funding every channel of the ACI
  set denies the realised hop at rate >= 1 - alpha - (alpha_1+gamma)/(gamma n) - m_T/n
  - f_T/n on the clean sub-stream, for every sequence (adversarial emitters included);
  m_T = mislabelled clean slots (E = epsilon n, closed form), f_T = over-budget plans.
  The erasure caveat is explicit (Corollary 1): the transfer to the full stream needs
  erasures not to hide misses (pi_0 >= pi_1). exp35: holds in 100% of episodes; full-
  stream denial matches the clean-stream rate for the modelled sensor.
- **Theorem 2 (Fixed-Share regret on the erasure stream).** The textbook tracking bound
  on the true sequence is not licensed (and fails on up to 47% of exp35 episodes); the
  corrected bound on the delta-smoothed clean-slot log-loss with the multi-detection
  penalty Lambda|M_T| holds on 100% (minimum slack 0.88 nats).
- **Theorem 3 (predictability-boundary converse).** Against keyed counter-mode SHA-256
  (PRF), no polynomial-time jammer beats G* = max (1/M) sum g(x_i) and no predictor
  beats 1/M, up to the PRF advantage and M/2^64 -- so barrage at kappa -> 0 is optimal.
  exp35: top-1 CIs contain 1/M at M = 16 and 64; OTS denial 0.167 vs G* 0.172 (M=16),
  0.0435 vs 0.0433 (M=64).
- **Proposition 4 (identification converse).** E[tau] >= kl(1-delta,delta)/D_max with
  D_max = (P_d - P_fa)(log M - min_s H(T_s)), via change of measure and strong data
  processing (the sensor's Dobrushin coefficient is exactly P_d - P_fa). exp21 rewritten
  around it: an oracle SPRT that knows T needs 1.4-2.1x Lai's KL-rate bound; the bank
  needs 9-16x, a 6.6-8.6x price for learning T online. **Correction:** the earlier
  "1.3-2.7x of the information floor" compared the bank with its own posterior drift,
  which is not a converse; the paper's abstract and results now say so.

Code changes the theory forced (each found by a failing check):
- `fhew/conformal.py` — ACI is clipped from above only, and the set is the whole channel
  set when alpha_t <= 0 (clipping at 0 adds an uncontrolled term to the coverage bound);
  `conformal_over_episode(feedback="observed")` calibrates on the observed clean label.
- `fhew/experts.py` — `FixedShareMixture` now scores every expert by the forecast it
  *reported* for the slot (prequential), and the BM / LCG-cryptanalysis experts report
  their recovered prediction as soon as they recover (they previously scored the next
  slot with a prediction they had not reported; Theorem 2 failed on 1 in 30 LFSR
  episodes until this was fixed).
- Tests: `tests/test_theory.py` (11 checks, incl. exact enumeration of the sensor's
  Dobrushin coefficient and KL contraction at small M).

---

## 2026-12-01 — Classical MHT deinterleaver (no ML) in front of the bank

- `fhew/sorter.py` — `MHTSorter`: a track-oriented multiple-hypothesis tracker over the
  same constant-velocity Kalman tracks as the GAT sorter, with no learning. A beam of
  global association hypotheses is expanded each slot over all one-to-one assignments of
  detections to {existing track, new track, clutter}, scored by the standard
  log-likelihood ratios (Kalman innovation + fingerprint likelihood vs a uniform clutter
  density; `log(1-P_D)` per missed track; `log(lambda_birth/lambda_FA)` per birth), with
  chi-square gating and N-scan pruning; track keys `(birth slot, detection)` make
  decisions comparable across hypotheses.
- **exp34** now compares it with the GAT sorter and the baselines: association
  purity / completeness >= 0.99 on interleaved, crossing and towed-decoy scenes
  (0.99 / 0.99 with 2.6 swaps on the 2-sigma close-fingerprint decoy, vs 0.98 / 0.97 and
  4.9 for the GAT); it degrades more gracefully as fingerprints converge (F1 0.80 vs
  0.73 at a 0.5-sigma gap, 2 degrees); and it closes the exp27 failure on its own --
  hard false-ID of the real CSPRNG 0.00 at every decoy persistence (unsorted:
  0.75-1.00 at p >= 0.7). ~0.4 s per 120-slot scene.
- Tests: MHT decoy separation, crossing tracks and clutter rejection.

---

## 2026-12-01 — Grounding: simulator ranges calibrated from RFUAV

The thesis claimed "calibrated against public data" while every `GROUNDING` entry was
`assumed`. Now:

- `data/rfuav_table4.csv` + `data/rfuav_table4.source.json` — RFUAV (Shi et al.,
  arXiv:2503.09033) Table 4, the dataset authors' per-model measurements of the FHSS
  control link for all 37 drone / controller models (hop bandwidth, hop duration,
  "duty cycle", pattern period, capture SNR, centre frequency), vendored with
  provenance. The raw IQ packs (RAR5, 1.2-15 GB each) were not re-processed here.
- `fhew/grounding.py` — recomputes every grounded range from the table: dwell
  (FHSDT) 0.25-10.73 ms (median 1.45); hop rate 30-538 Hz (median 130) under both
  readings of the ambiguous FHSDC column (one model has FHSDC < FHSDT); non-overlapping
  hop channels 2-31 (median 17 -- M = 16 is typical); hop-pattern period 1-31 hops
  (median 7; 7 models aperiodic); capture SNR 10-48 dB. P_d / P_fa are **derived**
  (energy-detector ROC at RFUAV time-bandwidth products over RFUAV's -20..+20 dB
  benchmark sweep: P_d = 0.5 at -12.5 dB, 0.9 at -10.5 dB for P_fa = 0.01).
- `fhew/datagen.py` — `GROUNDING` now carries `calibrated:RFUAV` / `derived:RFUAV`
  entries recomputed at import; window, LFSR length and weak-seed keyspace stay
  `assumed`; `grounding_report()` lists all three groups.
- `scripts/grounding_table.py` writes `docs/paper/ieee/table_grounding.tex` (now in the
  paper's Experimental Setup, with the RFUAV citation) and `docs/grounding.md`.
- Tests: `tests/test_grounding.py`.

---

## 2026-12-01 — DL/RL components, part 4: neural-expert experiment, run_all + README

- **exp30** (encoder ablation + the network in the mixture). Same pretraining budget
  for all three: Mamba-2 has the lowest in-library log-loss (1.88 nats vs 2.77
  uniform; the only one that learns LFSR structure), the Transformer generalises best
  to the held-out families (1.56), the GRU is 13x faster per slot. The Transformer alone
  predicts held-out quadratic-CG at 1.00 top-1 (context mixing 0.64). Added to the light
  mixture the duel / PSRO use, it lifts quadratic-CG 0.80 -> 1.00 and arithmetic 0.87 ->
  1.00 and cuts log-loss by up to 1.9 nats/slot, never costing more than 0.002; in the
  full proposed mixture it changes nothing (rule search / seed beam already cover those
  families). It cannot crack an LFSR alone (0.13 vs 0.99).
- Fix found by exp30: next-hop training never scores the last crop position, so the
  Transformer's final position embedding is untrained; streaming now keeps
  `window - 1` slots (regression test `test_transformer_streams_past_its_window...`).
- Default neural architecture is Mamba-2 (GRU the fallback, per §3.3).
- `scripts/run_all.py` registers exp30-exp34 (opt-in, like exp28/exp29); README gains
  the "Deep-learning components, active probing and emitter sorting" section, the new
  modules in the package layout and the new test files.

---

## 2026-12-01 — DL/RL components, part 3: Layer-0 GNN emitter sorter + Kalman tracks

- `fhew/sorter.py` — `FingerprintedDetection` (schema-v1 `Detection` + carrier-frequency
  offset and rise time, so the bank is untouched); `simulate_scene` (moving emitters,
  crossing tracks, towed decoys with their own hardware fingerprint, clutter);
  constant-velocity Kalman tracks on bearing and power with running fingerprint
  estimates; `GATSorter` (one graph-attention round on the bipartite detection-track
  graph over normalised innovations, trained on teacher-forced simulated scenes) with
  greedy one-to-one assignment and tentative-track confirmation; baselines
  `TrackerOnlySorter` (Kalman gating, optionally with the fingerprint),
  `ClusteringSorter` (static Ward clustering), `NoSorter`; `association_metrics`;
  `SortResult.streams()` hands each confirmed track to the bank as an ordinary stream.
- **exp34**: the GAT sorter reaches purity / completeness 1.00 / 1.00 with ~0 identity
  swaps on interleaved, crossing and towed-decoy scenes (0.98 / 0.97 when the decoy's
  fingerprint is only 2 sigma away); it breaks down below ~1 sigma at a 2-degree offset.
  Downstream it closes the exp27 failure: hard false-ID of the real CSPRNG under an
  LFSR decoy goes from 0.75-1.00 (no sorting, persistence >= 0.7) to **0.00** at every
  persistence (tracker-only sorting: 0.10-0.40).
- Tests: `tests/test_sorter.py`.

---

## 2026-12-01 — DL/RL components, part 2: DQN hopper and the hopper that refits when jammed

- `fhew/rl/dqn.py` — `DQNHopperAgent` (MLP Q-network on `fhew.nn`, replay buffer,
  double-DQN targets, synced target net, Huber loss, epsilon-greedy over the effective
  channels; state = sensed jam map, last hop, denial EWMA); `ReactiveRefitHopper`
  (deployed frozen, switches online learning back on when its own denial EWMA crosses
  a threshold, freezes again once it escapes); `train_dqn_hopper`,
  `pretrained_hopper("dqn"|"ppo")`; registry generators `rl_dqn_hopper`,
  `rl_ppo_hopper`, `rl_reactive_hopper` (lazy-registered).
- **exp33** (pretrained on scripted jammers only): the DQN escapes scripted jammers
  best of all (denied 0.013 spot / 0.034 barrage, vs 0.056 / 0.121 for a CSPRNG), but a
  greedy Q-policy is deterministic, so the OTS pipeline learns it: denied 0.257 against
  a 0.119 CSPRNG floor, climbing over the engagement. The refit variant cuts that to
  0.172 (about 7 refits / engagement); stochastic PPO and EXP3 sit at the floor.
- Tests: `tests/test_dqn.py`.

---

## 2026-12-01 — DL/RL components, part 1: autograd, neural expert, exact + learned allocator, active probing

Implements the deep-learning and probing pieces the thesis names but the repo had only
as prose. Pure numpy (a small autograd, `fhew/nn.py`), fixed-seed reproducible, CPU.

- `fhew/nn.py` — minimal reverse-mode autograd (Tensor, elementwise / reduction /
  shape ops, fused softmax / cross-entropy / layer-norm / Huber), `Module` with
  `state_dict` save/load, `Linear`, `MLP`, `Adam`. Finite-difference checked
  (`tests/test_nn.py`). Shared by every network below.
- `fhew/neural.py` + `NeuralPredictorHypothesis` (`fhew/experts.py`, spec kind
  `"neural"`) — the zero-shot neural next-hop expert: GRU (fallback), causal
  Transformer and a Mamba-2-style selective SSM behind one stateful forward;
  pretrained once across the adversary library with sensor domain randomisation
  (held-out families never seen); enters the Fixed-Share mixture through the existing
  hypothesis interface (mixture untouched). Opt in with
  `prediction_expert_specs(M, neural="gru"|"transformer"|"mamba2")`. Weights cached in
  `results/models/` (`$FHEW_MODEL_DIR`).
- `fhew/allocator.py` — `exact_dp` (exact multiple-choice-knapsack DP on a power grid,
  with the tone cap; brute-force checked), `expected_effect`, and `MLPAllocator`
  (DeepSets head, DP imitation then direct training on the effect model).
  `AllocationController(allocator="exact_dp"|"mlp")`.
  **exp31**: greedy knapsack averages 0.92 of the DP optimum (5th pct 0.76); it leaves
  ~8% on the table when the tone cap binds because it funds a channel only to
  1.3 tau. The MLP head averages 0.95 (0.996-1.0 on the system's own predictives) at
  0.3 ms/call vs 5 ms for the DP, but has a worse tail on sharp/ample instances.
- `fhew/probe.py` — active probing (Section 8): denial-burst probe on the predicted
  channel, `AdaptivityTest` (open loop vs closed loop with a composite reaction-strength
  prior, baseline hit rate calibrated on control slots), closed-form `expected_info_gain`
  and `probe_value` (`q^b [I(A;O|x) + beta P(decide|x)] - lambda c`), policies
  (passive, fixed schedule, always, info-gain, Thompson-sampling contextual bandit) and
  the side-loop `run_probe_engagement`.
  **exp32**: passive observation never decides (posterior stays at 0.5, by
  construction); on an LFSR the info-gain rule reaches 0.97 / 1.00 (open / adaptive)
  with ~20 probe slots and spends **zero** probes on a CSPRNG, where always-probe wastes
  48. A peaky Markov hopper is barely separable by any policy (<=0.27). The bandit
  learns probing pays only at high kappa (not mid-uncertainty as Section 8 guessed) but
  trails the analytic rule (0.50 / 0.87).
- Tests: `test_nn.py`, `test_neural.py`, `test_allocator_exact.py`, `test_probe.py`.

---

## 2026-11-21 — RL branch rebased onto the latest dashboard; The game is page 4

`claude/novel-rl-psro` now carries everything on `claude/vibrant-dirac-22pndv` (the
three-page dashboard, the Proof / How it works rebuild on the paper's results,
presenter mode, the thesis book) plus the RL layer and The game page on top.

- The Game page was missing from the shared single-file dashboard: the previous commit
  added it to `dashboard/` but never rebuilt `ots_dashboard.html`. Rebuilt now with
  `--reuse --standalone`, so the page is in the bundle.
- `dashboard/index.html` — The game is registered **after** How it works, so the
  trimmed dashboard's keys stay put (`1` Control room, `2` Proof, `3` How it works) and
  `4` opens The game; the sidebar shortcut hint reads `1`–`4`.
- `dashboard/build.py` — on the trimmed build: a full build records `data.game`
  (`--no-game` skips it); `--reuse` keeps the recorded Game block alongside the
  recorded runs; new `--reuse --game` re-records just that block.
- `dashboard/serve.py` — the three `/api/game/*` routes on the trimmed API (the removed
  `/api/run` stays removed).
- `dashboard/views/game.js` — the live controls (**New live run**, **Step PSRO**) now
  appear when the server's ping answers, not only if it had answered before the page
  mounted (opening `#/game` directly used to miss them); API paths are relative like the
  Control room's. `app.css` regains the `.hopclock` style the trim removed (the Game
  transport uses it).
- `dashboard/data.js` — vibrant-dirac's data unchanged, plus the recorded `game` block.
- Verified: all four pages render offline from `ots_dashboard.html` with no console
  errors; served, the Game page's live duel and PSRO step work, and `/api/control/*`
  still answer.

---

## 2026-11-21 — Dashboard: a "Game" page for the RL game (offline + live)

Visualises the RL layer in the demo dashboard, offline from ``data.js`` and live from
the server, the way the other pages work.

- `dashboard/game.py` — records the Game block: hop-by-hop duel replays (oblivious
  LFSR ~0.82 denied, learned hopper ~0.11, reactive LFSR, CSPRNG) and a PSRO run
  (exploitability curve + payoff matrix). Also serves live: `run_duel_trace` for a
  fresh duel and a `GameSession` that steps PSRO one iteration per request.
- `dashboard/views/game.js` + CSS — two cards: a hop grid (true hop, the jammer's lit
  tones, denied vs escaped, a scrub slider and play/pause) with a hopper switcher that
  makes the escape visible, and the exploitability certificate (curve + meta-Nash
  denial + CSPRNG floor, and the denial payoff heatmap with its meta-Nash support).
  When served, a "New run" button plays a fresh live duel and "Step PSRO" trains a
  fresh best response per click.
- `dashboard/serve.py` — `/api/game/duel`, `/api/game/psro/new`, `/api/game/psro/step`.
- `dashboard/build.py` — records the Game block into `data.js` (`--no-game` to skip;
  `--quick` records a smaller one). Verified end to end: offline render (Playwright,
  no console errors) and all three live endpoints return 200.

## 2026-11-21 — RL layer: learned adversaries, a learned jammer, and the PSRO exploitability certificate

Adds `fhew/rl/` (pure numpy, no torch), implementing the reinforcement-learning
pieces the thesis names as contributions but the repo had only as prose (§9, §11,
§12): a learned anti-jam hopper, an end-to-end learned jammer, and the
exploitability certificate via a double-oracle PSRO game. All on a separate branch
(`claude/novel-rl-psro`).

- `fhew/rl/env.py` — a history-resolved two-sided engagement env with `HopperPolicy`
  / `JammerPolicy` interfaces and adapters (`GeneratorHopper`, `OTSJammerPolicy`,
  `ScriptedJammer`). Both sides act from history only and each sees only its legal
  view (the hopper: jamming feedback; the jammer: the sensor stream), so the RL
  results respect information parity like the rest of the codebase. Payoff is
  zero-sum in denial.
- `fhew/rl/agents.py` — dependency-free learning cores: a linear-softmax policy with
  an analytically-differentiated **PPO-clip** update, a ridge linear value baseline,
  and a per-episode **CVaR** tail objective. Reproducible from a seed.
- `fhew/rl/hopper.py` — the learned anti-jam hopper: `RLHopperAgent` (offline PPO),
  `OnlineBanditHopper` (EXP3-style, no training phase), and the `rl_hopper` registry
  generator (lazy-registered via a hook in `generators.get_generator_cls`) so a
  learned hopper is a first-class truth-side emitter.
- `fhew/rl/jammer.py` — the end-to-end learned jammer `RLJammerAgent` (policy maps
  the sensor stream straight to a multi-tone power vector through the shared
  `EffectModel`; no identify/predict/calibrate stage), plus `train_jammer` and a
  distributionally-robust `train_jammer_robust` (CVaR-over-adversaries).
- `fhew/rl/psro.py` — the empirical game: `EmpiricalGame` payoff matrix, a
  fictitious-play meta-Nash (`solve_zero_sum`), best-response oracles, and
  `run_psro` producing the **exploitability certificate**.
- `experiments/exp28_psro_exploitability.py`, `experiments/exp29_rl_jammer.py` —
  two-panel figures. exp28: exploitability vs PSRO iteration falls **0.29 → ~0.01**
  while the pipeline's denial against the discovered adversary drops **0.39 → 0.11**
  (CSPRNG boundary floor ≈ 0.12). exp29: the learned jammer matches the pipeline on
  statistical structure, loses on the LFSR (no algebraic expert), floors on CSPRNG,
  and its learning curves climb on a learnable hopper and stay at the floor on CSPRNG.
- `tests/test_rl.py` — 17 tests: env shapes/determinism/parity, PPO improves a
  bandit, CVaR tail weighting, the learned hopper/jammer learn, `solve_zero_sum` on
  matching-pennies and a dominant column, and a tiny end-to-end PSRO certificate.
- Honest finding kept in view: the CVaR/robust objective exists and is tested, but in
  this environment harder-to-predict adversaries are also inherently less jammable,
  so it trades mean denial for little worst-case gain — the predictability boundary
  bounds robustness too. Not promoted to a headline figure for that reason.
- `run_all.py` leaves exp28/exp29 **opt-in** (`--only`) so the default sweep is not
  slowed by PSRO/training; both run standalone or via `--only`.

---

## 2026-11-21 — Dashboard: Proof and How it works rebuilt on the paper's latest results, with a presenter mode

The two explanatory pages still showed the dashboard's own 360-run scoreboard from
2026-10-23: they predated the structured predictor (rule search, seed beam, wide BM),
the conformal sets, the converse, the baselines, the response and runtime results and
the closed-loop adversary, and the new-algorithm prediction numbers on them (36–48 %)
were far below the current predictor's. Both pages now present the conference paper's
evaluation, and both can be presented one slide at a time.

- `dashboard/paper.py` (new, standard library only) — condenses the saved results in
  `docs/paper/ieee/data/*.json` (confusion, identifier baselines, prediction, predictor
  baselines, conformal, denial, runtime, switch tracking, sensor mismatch) into
  `data.paper`. The exp21 converse and the exp26/exp27 adversary have no committed JSON;
  their numbers are quoted from `methodology_and_results.md` §5.20 / §7 in `DOCUMENTED`,
  each with its source, and the pages label them *Quoted*.
- `dashboard/build.py` — the simulator is imported inside `build_data` only, so
  `--reuse` runs without numpy/scipy. `--reuse` now keeps `data.js`'s recorded runs and
  refreshes the paper block (`--standalone` optional); a full build includes the block.
  New `read_data_js()`.
- `dashboard/views/proof.js` (rewritten) — an overview (five headline tiles, the five
  chapters) and 13 claims: confusion matrix per sensor (right / safe / dangerous cells
  outlined, full-state-LCG weak spot); OTS vs pairwise SPRT, fixed-length LRT and a learned
  classifier; the sensor-model ablation and textbook BM (`data.proof`); a mis-specified
  sensor (two heatmaps); the converse; new-algorithm prediction vs the bank alone; vs PPM-C,
  Markov-1 and a trained LSTM; conformal calibration and coverage; hops denied and tones
  needed; switch tracking; per-hop compute time; evasion and deception; the paper's stated
  limits. Each card has its own sensor switch (default Typical), names its source file, and
  shows a data table with "Show data tables". Every headline is computed from the data.
- `dashboard/views/how.js` (rewritten) — one slide per section: one likelihood / four
  jobs; a pipeline diagram (sense → score → identify / predict → channel set → jam plan,
  inside the box the switch tracker watches); six steps, each with what it did in a real
  recorded run (or, for Watch, the paper's switch result); the expert bank; the universal
  learners and the running vote; the predictor's real forecast at three moments of a run
  turned into a jam plan, plus the tones per algorithm; the safety rules with the paper's
  numbers (unknown 89 % vs a claimed crack in 88 % for the standard test); fair play; an
  extended glossary and the new keys.
- `dashboard/assets/core.js`, `app.css` — `OTS.present`: a page marks slides with
  `data-slide` and attaches; **Present** (or `P`) shows one slide at a time, chrome hidden,
  zoomed to fit the screen, full screen, with a progress bar and Back / Next / Exit;
  `→ ↓ PgDn Space` next, `← ↑ PgUp` back, `Home` / `End`, `Esc` exits; leaving the page
  stops it.
- Tests: `tests/test_dashboard_paper.py` (5: every saved result present, confusion rows
  sum to the seeds, numbers match the raw files, documented results are consistent, and
  `--reuse` refreshes only the paper block). `data.js` and `ots_dashboard.html` rebuilt
  with `--reuse` on top of the trimmed 2026-11-18 dashboard.

**Not re-run:** the recorded example run (How it works) and the two `data.proof`
ablations (Proof, claim 3) are still the 2026-10-23 build; a full
`python -m dashboard.build` would refresh them with the current code. The converse
range on the Proof page (1.4–2.8×) is computed from the write-up's table; the paper's
abstract says 1.3–2.7×.

---

## 2026-11-18 — Dashboard trimmed to the Control room, Proof and How it works

The page menu had eight entries, and most of them repeated what the Control room
already does live. It now has three, with the Control room first (and the home page):

| Kept | Why |
| --- | --- |
| **Control room** | the main page: drive the transmitter, switch algorithms, jam, fight back |
| **Proof** | results over hundreds of recorded runs, which a single live session cannot show |
| **How it works** | the method in plain words, for an audience new to it |

Removed: **Story**, **Live demo**, **Decision analysis**, **Challenge** and
**Adapts & jams** (`dashboard/views/{story,live,analysis,challenge,adaptive}.js`).
Old links such as `#/challenge` fall back to the Control room.

- `dashboard/assets/core.js` — the replay player, guided tour (`G`), single-engagement
  live runs and the settings drawer existed only for the removed pages and are gone, with
  their markup in `index.html` and CSS in `app.css`. The router, chart kit, prefs,
  sidebar layout and live-server detection are unchanged. The sidebar footer lists the
  keys that still work (`1`–`3`, `F`, `M`, and the Control room's `Space`, `→`, `S`, `T`);
  the mode chip reads *Offline* until the live server answers.
- `dashboard/views/how.js` — the shortcuts table and the fair-play note now refer to the
  Control room instead of the Live demo.
- `dashboard/build.py` — no longer records the regime-switch scenarios or the
  *Adapts & jams* results (`--regime-seeds`, `--alloc-seeds`, `--scenario-seeds` are
  gone); `dashboard/adaptive.py` and the scenario recorder in `dashboard/traces.py` are
  removed. The experiments behind them (exp15–exp17) are untouched.
- `dashboard/serve.py` — `GET /api/run` (the Live demo's on-demand engagement) is
  removed, and the server no longer warms banks for it at start-up. The Control room's
  `api/control/*` routes are unchanged.
- `dashboard/data.js` — the `adaptive` and `scenarios` data and the 12 scenario traces
  are dropped (1.55 MB → 1.25 MB). Nothing was re-simulated: the data behind the kept
  pages is byte-for-byte unchanged. `ots_dashboard.html` is rebuilt from it.

---

## 2026-11-16 — Control room: evade / deceive can be toggled mid-engagement

Until now the red-team levers were fixed when a session was created, so ticking
**Evade the jammer** or **Deceive the sensor** in the middle of a run did nothing until
the next session. They are now levers of the running engagement: the change rides on the
very next hop, and they can be switched off again the same way.

- `dashboard/control.py` — `ControlSession.set_redteam(evade, deceive, decoy, n_decoys,
  max_tones)` changes the countermeasures between two hops, and `step()` takes the same
  keywords. Evasion armed mid-run wraps the generator **where it stands** (no rewind to
  its seed) and reacts to the hop that just went by; decoy streams start, are re-drawn on
  a family / count change, and stop. The jammer's barrage is now planned on every hop
  (open loop too, where only the page draws it), so the loop can close at any hop with
  the jammer already in step; `_barrage` evaluates the page's rule on the record's own
  3-decimal numbers, so the barrage previewed in the NEXT column is exactly the one that
  goes live. The first hop a countermeasure is on, the engagement becomes a closed loop
  and stays one (`lit` / `next_lit` / `denied` from then on, so the hops after the radio
  stands down are still scored). Records gain `evade` / `deceive` (the levers on for that
  hop) and a `redteam` stamp on the hop they changed. A session created with the flags,
  or with none, produces the same records as before apart from those new keys.
- `fhew/evasion.py` — `AdaptiveEvasionGenerator(reset_base=False)` and
  `reset(base=False)` arm or clear the evasion layer without restarting the hop pattern.
- `dashboard/serve.py` — `/api/control/step` takes `evade`, `deceive`, `decoy`,
  `n_decoys`, `max_tones` (left out = keep the session's) and returns the levers in force.
- `dashboard/views/control.js` — every step carries the levers as they are, and toggling
  them no longer asks for a new session. The lever help says *Active*, *Takes effect on
  the next hop* (paused run) or *Starts with the radio*. A mid-run flip is marked on the
  hop chart (*evade on*, *decoys off*, …), shaded violet on the whole-session timeline
  and written to the event log; the banner switches to **jammer denial** and, once both
  kinds of hop exist, splits it into *while ignoring the jammer* vs *while fighting back*.
  Once the loop is closed a change of the "max transmit freqs" budget applies from the
  next hop rather than re-drawing the hops already played.
- Tests: 5 new in `tests/test_tracker.py` (evasion on / off mid-run; no rewind; the first
  live barrage is the one the page drew; deception on / changed / off; the step endpoint).
  Full suite 206 → 211. `ots_dashboard.html` rebuilt with `--reuse`.

Observed (M=16, perfect sensor, LFSR, evade switched on at hop 61 and off at hop 111):
jammed ≈ 100 % while passive, ≈ 24 % while evading, ≈ 100 % again after standing down.

---

## 2026-11-14 — "Did it work?" effectiveness scoreboard (Control room)

Makes the red-team payoff self-evident to any viewer: a one-click **head-to-head** that
runs the same radio against the same jammer twice — once ignoring it, once fighting back —
and reports the gain in plain language and bars, no EW background needed.

- `dashboard/control.py` — `ControlSession` gains a `jammer_live` flag that runs the
  predict-then-jam loop (barrage + per-hop `denied` scoring) against a **passive**
  transmitter, so a plain run can serve as the matched baseline the scoreboard measures
  against. The deception emitter now draws its decoys from a seed-derived **independent**
  RNG, so the carrier (true hop sequence) is identical with or without decoys and the only
  thing a baseline-vs-red-team pair differs by is the countermeasure.
- `dashboard/serve.py` — `/api/control/new` parses `jammer_live`.
- `dashboard/views/control.js` — a **"Did it work?"** card above the hop chart. It drives
  two matched shadow sessions (same seed, same algorithm — one passive, one with the
  chosen levers) in lockstep with a live progress bar, then shows: a plain headline
  (*"Fighting back cut the jammer's hits by 93% and stopped it from identifying your
  radio"*), a **Jammer jammed your signal** bar pair (ignoring vs fighting back), a
  **Jammer identified your radio** verdict pair (locked correctly / fooled onto a decoy /
  never locked), and a footer (fakes swallowed, a wrong commit, spread, exact-guess
  collapse). With no levers set it previews evasion + a contrasting decoy family.
- Tests: 2 new in `tests/test_tracker.py` (`jammer_live` scores a passive baseline;
  the scoreboard pair is matched/fair — deception leaves the carrier intact, evasion
  drops denial). Full suite 204 → 206.

Observed (M=16, perfect sensor, 120 hops, LFSR): passive radio jammed ≈ 99 % and
identified by hop 5–6; with evasion + one contrasting decoy, jammed ≈ 5–13 %, the jammer
locks onto the decoy's family (wrong radio), and its exact next-channel guess falls from
≈ 99 % to ≈ 4–10 % (blind ≈ 6 %).

---

## 2026-11-14 — Control room drives the closed-loop adversary (dashboard)

The red-team components (evasion, deception) are now playable in the dashboard's
**Control room**, so the two-sided engagement can be driven by hand, not only in the
batch experiments.

- `dashboard/control.py` — `ControlSession` gains `evade`, `deceive`, `decoy`,
  `n_decoys`, `max_tones`. With either adversary flag on it runs a genuine closed
  loop: the jammer's barrage for a hop is backend-authoritative (`_barrage`, the same
  spot↔barrage rule the UI uses), the transmitter is wrapped in
  `fhew.evasion.AdaptiveEvasionGenerator` and reacts to the *previous* hop's jamming
  (deflect / spread; a manual algorithm switch is the re-key, so auto-rekey is off),
  and `fhew.deception.DeceptionEmitter` overlays coherent decoys on the sensor
  stream. Each record now carries `lit` / `next_lit` / `denied` / `decoys` /
  `pressure`. With no flags the session is byte-for-byte the old open-loop one.
- `dashboard/serve.py` — `/api/control/new` parses the new flags.
- `dashboard/views/control.js` — a **Adversary · red team** settings section (Evade /
  Deceive toggles, decoy family + count); the barrage overlay and denial now read the
  backend's closed-loop plan (`lit` / `next_lit`); planted decoys are drawn as purple
  diamonds (legend + tooltip); the accuracy banner reframes to **jammer denial** with
  a "transmitter fighting back" line; the system view shows evasion pressure and
  decoys-per-hop; the event log notes the red-team mode. All closed-loop fields are
  session-scoped, so toggling one starts a new session (like channels/hops).
- CLI: `python -m dashboard.control --evade` / `--deceive --decoy lfsr --n-decoys 3`
  (prints a jammer-denial line). Tests: 4 new in `tests/test_tracker.py` (shape,
  back-compat, evasion escapes the jammer, deception drags the ID to a false break).

Observed in the Control room (M=16, perfect/strong sensor): evasion turns a fully
jammed LFSR (denial ≈ 1.0, next-hop ≈ 0.98) into one denied ≈ 0.15–0.22 with next-hop
≈ 0.10; three LFSR decoys flip a keyed CSPRNG's identification from the correct
*unknown* to a false *LFSR* break.

---

## 2026-11-14 — Closed-loop adversary: jammer evasion + counter-ID deception (exp26, exp27)

The whole repo up to here scores the OTS against a **fixed tape** — a hop sequence
drawn once and sensed, indifferent to the jammer. That is right for the
identification and prediction claims, but it leaves the system untested against the
thing a fielded emitter actually does: *fight back*. This revision adds the missing
half of the engagement — a reactive adversary — and the closed loop that pits it
against the OTS. Everything is additive; no existing module changed, and both sides
still move from history alone (no clairvoyance), so the games are fair, not replays.

### `fhew/evasion.py` — reactive anti-jam transmitter (jammer evasion)
A radio has a receiver, so it knows when it is being denied and (optionally) where
the jamming sits, and it adapts. `AdaptiveEvasionGenerator` wraps **any** base
generator and, from jamming feedback only (`JammingFeedback`: `denied` /
`effect_on_self`, and in `"spectrum"` mode a sensed `jammed_mask`), escalates on one
scalar **pressure** `P`:
- **deflection** off a decaying hot-channel map; **entropy escalation** (a sampling
  temperature that grows with `P`) that drives the OTS predictability `kappa` down;
  and a **re-key** (fresh seed via `rekey_factory`) that invalidates any lock the OTS
  holds on the old deterministic sequence.
- With no jamming it reproduces the base generator exactly (`NO_EVASION_CFG` is a
  passthrough), so switching evasion on never perturbs the baseline experiments.

### `fhew/deception.py` — counter-reconnaissance deception (counter-ID + counter-jam)
Deception is mounted at the one interface the OTS consumes — the `Observation`
stream. `DeceptionEmitter` overlays **time-coherent decoy detections** that follow a
chosen in-bank family (an LFSR), so to a single-emitter collector they look like a
second ordinary emitter rather than noise, plus optional unstructured `chaff`.
`make_deception_episode` wraps any episode; the hidden truth is untouched (scoring
only), decoys are tagged `DECOY_ID`.

### `fhew/duel.py` — the closed-loop engagement
`OTSJammer` (predictor + knapsack/conformal/reactive allocation) vs the adversary,
slot by slot: committed jam lands → sensor + deception → OTS re-predicts and
re-plans → emitter reacts to *this* slot's jamming and picks the next channel. Both
decide from history ≤ t; neither sees the other's current move. `run_duel` returns a
per-slot record and the headline aggregates (fraction denied, next-hop top-1, mean
`kappa`, tones, re-keys).

### Findings
- **exp26 (evasion).** Against the strong sensor, closed-loop evasion collapses the
  fraction of hops denied from **~1.00 → ~0.17** on an LFSR (`kappa` 0.95 → 0.02,
  several forced re-keys) and **~0.99 → ~0.14** on the held-out lagged-Fibonacci
  source; the CSPRNG control is unmoved (0.13 → 0.13 — already at the barrage floor,
  nothing to evade). *Predictable is not un-evadable.*
- **exp27 (deception).** *Counter-ID:* against a keyed CSPRNG (truth = unknown) with
  an LFSR decoy, a pairwise SPRT with **no `H_0`** is false-identified **100 %** at
  every decoy persistence, while the bank's mandatory `H_0` routes an intermittent
  decoy to *unknown* (hard-false-ID ≈ 0.03 at `p_present ≤ 0.35`). The honest limit:
  a near-always-on coherent decoy (`p ≥ 0.7`) embeds a real LFSR and defeats even
  `H_0` — the motivation for emitter-ID sorting (journal). *Counter-jam:* a handful
  of coherent decoys split the predictive jammer's belief and drive denial on the
  real hop from **~1.0 to ~0.1** (it preferentially chases the decoy, which under a
  lossy sensor is a *cleaner* signal than the real emitter), with tones wasted on
  ghosts.

Modules: `fhew/evasion.py`, `fhew/deception.py`, `fhew/duel.py`;
`experiments/exp26_evasion.py`, `experiments/exp27_deception.py`;
`tests/test_evasion.py` (13), `tests/test_deception.py` (9), `tests/test_duel.py` (7).
Lazy re-exports added to `fhew/__init__.py`. Figures in `docs/figures/exp26_*.png`,
`docs/figures/exp27_*.png`.

---

## 2026-11-10 — Conformal next-channel prediction sets + an identification converse (exp20, exp21)

Two new, additive contributions on top of the existing predictor and bank. Both
read only observations (information parity); the hidden truth is used only to
score. Nothing in the existing modules changed.

### exp20 — conformal next-channel sets, coupled to the jam plan (new in the literature)
The predictor emitted a point guess and a *fixed* `top-k` shortlist with no
coverage guarantee. `fhew/conformal.py` adds a **calibrated prediction set**
whose size adapts so the true next channel is covered with a controlled
long-run probability `1 - alpha`, on any emitter, with no distributional
assumption:
- `aps_set(p, level)` — the adaptive-prediction-set builder (smallest
  top-ranked set with cumulative mass ≥ level).
- `ConformalChannelPredictor` — wraps a `ChannelPredictor` with **Adaptive
  Conformal Inference** (Gibbs–Candès): an online effective level `alpha_t`
  updated by `alpha_{t+1} = clip(alpha_t + gamma*(alpha - err_t), 0, 1)`. The
  calibration bit is *erasure feedback* — it fires only on clean slots, which is
  all a passive node sees (the FH twist; standard split-conformal assumes
  exchangeability, which the stream violates).
- `jam_set_from_conformal(set, effect, budget)` — **D1**: the set *is* the
  multi-tone jam plan. Funding it makes the realised next hop denied at the
  coverage rate, so the fraction-of-hops-jammed inherits the distribution-free
  `1 - alpha` bound, with the tone count set by the data instead of a hand-set
  `max_tones`.

Measured (`exp20`, M=16, P_d=0.95, P_fa=0.01, target 0.90): conformal coverage
0.89–1.00 across LFSR/weak-seed/LCG/logistic/markov, the three **new algorithms**
and the CSPRNG, while a fixed top-3 under-covers badly on markov (0.51) and
CSPRNG (0.19). Set size tracks predictability: ~1 tone on a pinned-down LFSR
(κ≈0.95) up to ~14.4 on a CSPRNG (κ≈0.01). Jam-hit rate equals coverage (D1).

### exp21 — a lower bound (converse) on hops-to-identify
`exp11` showed the achievability side (E[τ] linear in log(1/δ) and 1/P_d).
`exp21` adds the matching **information-theoretic floor** no identifier can beat
— the sequential-test / change-of-measure bound
`E[τ] ≥ log((1-δ)/δ) / D`, with the per-slot posterior-log-odds drift `D ≈ P_d·KL*`
estimated directly from the runs (so it holds for the real sensor-aware
emission, detection-thinning included). Measured: the bank sits **at or above**
the floor at every operating point, efficiency ≈ 1.4–2.3× (mean 2.28×) — the
cost is within a small constant of optimal, and the bound rises as 1/P_d exactly
as the drift falls.

### Wiring / tests
- `experiments/exp20_conformal_sets.py`, `experiments/exp21_identification_converse.py`;
  both registered in `scripts/run_all.py` (+ `_headline`).
- `tests/test_conformal.py` — 10 tests (aps-set monotonicity, ACI direction,
  coverage≈target, set-size adaptivity, the D1 jam coupling, converse-is-a-bound).
- README experiments table, package layout and test count updated; methodology
  write-up gains Sections 5.19 (conformal sets) and 5.20 (converse).

Rebuild figures without re-simulating: `python -m experiments.exp20_conformal_sets --plot-only`.

---

## 2026-11-09 — Control room: run/pause on the chart, barrage calls when unsure

Two fixes to the Control room (`dashboard/views/control.js`, standalone rebuilt):
- **Run / Pause on the hop chart.** The run control was only in the settings
  panel, which is closed on many layouts, so the hops could not be stopped at a
  glance. A `❚❚ Pause` / `▶ Resume` button now sits in the hop-chart header. It
  shares one `toggleRun()` with the panel button and Space. Pressing an algorithm
  while paused switches the radio but leaves the run paused; only the first
  algorithm of a session starts it.
- **Barrage, not one channel, when unsure.** The system called a single channel
  even at 36% sure, so every miss on that one channel scored as wrong. Now: when the top channel is under
  90% (`SURE_P`) the system calls a barrage of at least two channels together,
  growing with uncertainty up to the "max transmit freqs" control (default 3). A
  sure call stays one channel (spot). The jammer lights exactly the barrage, the
  hop chart draws it (ring = top channel, amber bars = extras), and the tooltip
  and system view name it.
- **Accuracy scores the barrage.** A next-hop hit is "true channel ∈ barrage".
  The exact top-1 rate is shown beside it, and the random baseline is the chance
  of a barrage of that size. Measured on the real engine (4 plans × 2 sensors,
  300 hops, 16 channels, max 3): exact top-1 averages **51%**, the barrage
  **67%**, with an average barrage of 2.0 channels.

Checks: all 131 tests pass; a headless browser run confirmed pause stops the
hop counter, Space resumes, switching while paused stays paused, and every
sampled unsure call (top-1 under 90%) shows 2–3 channels.

## 2026-11-04 — Fixes from the novelty audit: clean-run feasibility, per-competitor e-process

Two correctness fixes found while checking the paper's claims against the literature
(audit: `reports/OTS novelty claims audit.md`).

### Feasibility (`fhew/feasibility.py`)
- `can_recover_exactly` credited `P_d²` of the hops as one clean run, but a run of
  `2L` hops is fully detected with probability `P_d^{2L}` (0.81 vs ≈0.23 at
  `L = 7`, `P_d = 0.9`). New `prob_clean_run(n, k, p)` gives the exact probability
  that `n` hops contain `k` detected in a row; exact recovery is feasible when a
  `2L` run is seen with probability ≥ `min_prob` (default 0.5).

### E-process (`fhew/stopping.py`)
- `EProcess` now defaults to the e-value against the strongest competitor,
  `p_k / max_{j≠k} p_j`, giving a Ville bound of `β` against *each* in-bank
  competitor (union: `(K−1)β` for any wrong one). The old prior-weighted mixture
  denominator, whose bound held only under that mixture, is kept as
  `EProcess(against="mixture")`. Stopping is stricter, so `τ` grows.

### Tests
- `tests/test_fhew.py` — 2 added: the max denominator ignores a competitor's prior
  weight; Monte-Carlo check that each wrong hypothesis crosses `1/β` at most `β`
  of the time.
- `tests/test_mixture_allocation.py` — 1 added: the clean-run probability and the
  exact-recovery rule at short/long windows and a lossy sensor.

**Not re-run:** exp9 (e-process) and exp17 (feasibility) figures and tables predate
these fixes. With exp17's Panel B base (`P_d = 0.55`, `L = 14`) the exact-recovery
band now vanishes; see `methodology_and_results.md` §5.17.

---

## 2026-11-03 — Structured sequence coverage: rule search, seed beam, wide BM

Closes the gaps in which hop-sequence types the predictor covers, aiming at the
fewest hops to lock. Results: [`methodology_and_results.md` §5.18](methodology_and_results.md).

### Generators (`fhew/generators.py`)
- `arithmetic`, `polynomial`, `linear_rec` (order-k affine), `nonlinear_rec`
  (bilinear order 2), `lookup_table`, `hybrid_sum` (table + drift),
  `hybrid_switch` (rule changes every `segment` hops), `noisy_rule` (affine rule
  with random jumps). `_PRIMITIVE_TAPS` gains a 16-bit polynomial.

### Experts (`fhew/experts.py`)
- `RuleSearchHypothesis` + `default_rule_library` — Bayesian program search over
  vectorised rule families (affine order 1–3, poly finite differences, quadratic,
  bilinear, XOR, rotate-XOR, lag-P tables), Occam family prior, pruning,
  restart-with-carry on rule switches, ghost-aware re-sync. `heavy=False` gives a
  ~10k-rule library.
- `SeedBeamHypothesis` — pruned full-keyspace seed search (`weak_seed`, `lcg`).
- `AdaptiveBMHypothesis` — Berlekamp-Massey with an adaptive window (LFSRs to
  length 32), drops a fit after two contradictions.
- `build_hypothesis` kinds: `rule_search`, `seed_beam`, `bm_adaptive`.

### Wiring
- `prediction_expert_specs(..., structured=True)` adds the four experts (BM only
  for power-of-two `M`); `structured=False` restores the old set.
- The switch tracker's universal experts swap `recurrence` for the light
  `rule_search` (shared read-only tables across segments).
- `STRUCTURED_GENERATORS`, target-family maps updated.

### Experiment & tests
- `exp19_sequence_coverage` (registered in `scripts/run_all.py`).
- `tests/test_sequences.py` (23 tests: generator laws, lock-hop budgets,
  lossy-sensor accuracy, rule-switch re-lock, CSPRNG humility, seed beam, BM).
- Fixed a Windows-only failure in
  `test_dashboard_standalone_inlines_every_local_asset` (read the page as UTF-8).

**Not re-run:** exp14/exp15/exp18 figures still show the pre-change predictor.

## 2026-10-31 — Control room: scrubbable hop chart, transmitter in the side panel

UI refinements to the Control room (`dashboard/views/control.js`):
- **Scrub past hops.** A slider under the hop chart scrolls back through earlier
  hops without stopping the run (`viewEnd` pins the window; `⏭` resumes
  following). The chart draws up to the scrubbed hop; the live run keeps
  recording underneath.
- **Transmitter moved into the side panel.** The algorithm picker + transport now
  live in the settings panel next to the sensor/jammer controls, freeing the main
  column for the chart (the redundant settings chip is dropped in that layout).
- **Jam tooltip clarified.** The per-hop `jam` line now reads "jam → next hop" and
  shows whether the lit tones actually caught the following hop (✓/✗). The jam is
  the plan for the *next* hop, not the current one, which the old label conflated.

## 2026-10-30 (latest) — Multiple transmit frequency: jam more channels when unsure

Implements "transmit on several frequencies at once when the prediction is not
confident, up to an operator-set maximum" — both in the allocator core and as a
live control in the Control room.

### Core (`fhew/allocator.py`)
- `tones_from_confidence(kappa, max_tones)` — the rule: a sharp prediction
  (`kappa→1`) collapses to one spot tone, a flat one (`kappa→0`) opens out to
  `max_tones`, linearly in between (clamped to `[1, max_tones]`).
- `greedy_knapsack(..., max_tones=None)` — caps the number of funded channels
  (transmit frequencies); `None` keeps the original budget-bounded behaviour, so
  nothing else changes.
- `predictability(p, channels)` — the `κ` of a predictive vector (matches the
  mixture's definition), so the allocator can read confidence on its own.
- `AllocationController(max_tones=…)` — in predictive mode the active tone count
  is `tones_from_confidence(κ, max_tones)` each slot; `AllocationStep` now carries
  `n_tones` and `kappa`. Default `max_tones=None` ⇒ backward compatible.

### Control room (the interactive "controls" surface)
- `dashboard/control.py` records a per-hop `jam` ranking (the most-likely next
  channels, best first) and reports `jam_cap = min(M, 8)` in the session info.
- `dashboard/views/control.js` adds a **"Jammer · max transmit freqs"** slider to
  the settings panel (1..`jam_cap`, display-only so it updates live without a
  re-run). The hop chart's NEXT column lights the extra transmit frequencies
  (amber) around the cyan top-1 call with a `jam ×N` tag; the system-view card
  shows "Jamming next: N frequencies" with the lit channels; the accuracy card
  shows a running multi-tone coverage stat (how often a lit tone caught the true
  next hop). The client's top-`n` selection equals the knapsack under the Control
  room's uniform per-channel cost, so the picture matches the allocator.

### Tests
- `tests/test_mixture_allocation.py` — 5 added: the confidence→tones mapping, the
  `max_tones` cap (and that `None` is unchanged), the `predictability` helper, and
  the controller's tone count following confidence (sharp→1, flat→max).

Rebuild the standalone with `python -m dashboard.build --reuse --standalone ots_dashboard.html`.

---

## 2026-10-30 (later) — Control-room settings panel; faster re-learning after a switch

### Settings in a side panel
The Control room's setup (channels, hops, sensor incl. *Perfect*, new session),
playback speed and chart overlays moved out of the page into a **settings panel
docked on the right**. "⇥ Pop in" hides it; the edge tab, the settings chip in the
transmitter card or `S` brings it back; the choice is remembered. Below 1100 px it
slides over the page as a drawer (`Esc` closes). The panel sits outside the page's
CSS query container, because a query container is the containing block of
`position: fixed` children, which the drawer and the tab need to escape.

### Accuracy after a switch
Measured first against an oracle restarted at the exact switch hop: with a perfect
sensor the tracker already matched it from hop 6, so the dip was the experts'
re-learning time, not switch handling (a higher switch prior did not help either).
Changes:
- `fhew/experts.py::RecurrenceHypothesis` — a zero-shot learner of modular linear
  recurrences `c_t = a1 c_{t-1} + a2 c_{t-2} + b (mod M)` (all rules at once; each
  re-syncs to clean detections and rolls its own prediction across missed hops;
  sensor-aware scoring; `|a| <= 8` above 32 channels). Added to the tracker's
  universal experts (`fhew/tracker.py::universal_specs`); it names no generator,
  so identification is unchanged. Lagged generator, perfect sensor: hops 6–10
  after a switch 5 % -> 90 %; full-state LCG under the typical sensor 0 % -> 100 %.
- `LCGCryptanalysisHypothesis` now drops leading outputs that do not fit before
  recovering `(a, c)`: a segment starting one hop before the LCG came on air no
  longer blocks recovery for good (it had cost exact identification once the
  recurrence learner made such segments competitive).
- `SwitchTracker(merge=20)`: a takeover within 20 hops of a detected switch
  re-dates it instead of counting a second switch.
- `exp18` now scores next-hop accuracy by hops since each switch (panel C).

Next-hop top-1 by hops since a switch (before -> after, same plans): perfect
6–10: 66 -> 79 %, 11–20: 64 -> 76 %; strong 11–20: 60 -> 74 %; typical 11–20:
58 -> 68 %, 21–40: 60 -> 72 %; contested about unchanged. Switches detected: perfect
93 -> 100 %, strong 90 -> 97 %, typical 90 -> 93 %. Dangerous locks unchanged (0 %,
contested 1 of 36). Typical-sensor false alarms 4 -> 6 per 2,400 hops.

Tests: 4 added (recurrence learner exact / noisy / no invented pattern; tracker
predicts a new lagged generator within 8 hops of the switch); 126 pass.

---

## 2026-10-30 — Control room: drive the transmitter yourself, switch algorithms mid-test

A new dashboard page where the operator chooses the hop algorithm the radio runs
— and switches it whenever they like — while the system, seeing only the sensor
output, has to notice the switch, name the new algorithm and keep predicting the
next hop. Channels, hops and the sensor (including a **perfect, 100%-accurate**
one) are chosen per session.

### Why a new tracker was needed
The identification bank's deterministic experts are anchored in time: candidate
`j` predicts `traj[j, t]` counted from the start of the engagement. A freshly keyed
weak-seed PRNG or truncated LCG switched in at hop 137 emits its own counter-0
output there, which no candidate anchored at hop 0 produces — and flushing on an
alarm (`forget`) cannot help because the alarm lands a few hops late, so the
anchor is still off. The existing `ChannelPredictor` + regime monitor therefore
re-pointed the *prediction* through its universal learner but could not
*re-identify* such generators after a switch.

### What was added
| Where | What |
| --- | --- |
| `fhew/tracker.py` | `SwitchTracker`: Bayesian online change-point detection whose run-length hypotheses each carry an **anchored segment** (a fresh identification bank + the universal context-mixing / phase-space experts, started at the hop the segment assumes the generator began). The run-length posterior is the switch detector (a switch is declared when ≥ 90 % of the mass sits on segments younger than the current regime; the most probable dates it), the identifier (family posterior **marginalised over segments**, so a newborn segment that fits a few noisy hops by luck cannot produce a false lock), and the predictor (run-length-weighted mixture of segment forecasts). Lock at 95 % with hysteresis (released below 80 %). Segments share the experts' read-only trajectory tables via an `ExpertLibrary` (built once per channel count; a segment birth is a cheap copy). Newborn segments are protected for `ceil(9 / clean-hop rate)` hops (10–32), so the segment born at a switch survives until it can lock under a worse sensor. Register experts are dropped for a non-power-of-two channel count. |
| `dashboard/control.py` | `ControlSession`: the transmitter you drive (re-keyed from the recce ranges on every switch), the sensor, the tracker, per-hop records (truth for the audience only), per-algorithm summary; library cache; CLI `python -m dashboard.control --channels 16 --hops 300 --sensor perfect --plan lfsr:0 weak_seed:80 markov:160`. |
| `dashboard/serve.py` | `GET /api/control/new` (channels, hops, p_d, p_fa, seed) and `GET /api/control/step` (session, algo, n); warms the 16-channel library at start. |
| `dashboard/views/control.js` | The **Control room** page: setup (channels 4–64, hops 20–1000, sensor Perfect / Strong / Typical / Contested / Custom), transmitter buttons grouped known / new / control (on-air indicator; register algorithms disabled off a power of two), run / pause / 1-hop / speed; hop chart with the system's belief band over the transmitter's truth band and switch / detection markers; the system's view (identification, lock, estimated start, recovered vs true secret, next-hop call, family race, switch posterior); whole-session timeline (truth vs belief + rolling hit rate); event log; per-algorithm table. Controls are built once and updated in place so a click is never lost to a re-render while running. Offline (standalone file) it explains how to start the live server. |
| `experiments/exp18_switch_tracking.py` | Random switch plans over all 13 algorithms per sensor: detection rate / delay, dating, false alarms, identification by the end of each regime, dangerous locks. Wired into `scripts/run_all.py`. Figure: `docs/figures/exp18_switch_tracking.png`. |
| `tests/test_tracker.py` | 12 tests: power-of-two bank specs, protection vs sensor, shared tables / private state, LFSR → weak-seed switch detected, dated exactly and re-identified, a noisy chaos → LCG switch, no false switch or algebraic claim on a CSPRNG, the control session end to end, channel-count and settings validation. |

### Measured (`exp18`, 6 random switch plans x 400 hops per sensor, `M=16`, 36 regimes / 30 switches each)
| Sensor | Switches detected | Delay (median / 90th pct) | Dated within ±1 hop | False alarms / 100 hops | Named exactly by regime end (+ closest family) | Correct lock (median hops) | Dangerous locks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Perfect (`P_d=1, P_fa=0`) | 93 % | 1 / 5 hops | 96 % | 0.04 | 81 % (+19 %) | 72 % of regimes (6) | 0 % |
| Strong (0.95, 0.01) | 90 % | 2 / 5 | 96 % | 0.08 | 72 % (+28 %) | 72 % (7) | 0 % |
| Typical (0.8, 0.02) | 90 % | 4 / 10 | 81 % | 0.17 | 75 % (+25 %) | 64 % (9) | 0 % |
| Contested (0.6, 0.05) | 90 % | 10 / 22 | 59 % | 0.08 | 75 % (+17 %) | 58 % (20) | 3 % (1 of 36) |

- **Every switch *into* an algorithm the bank has an expert for was detected**, on every
  sensor. All missed switches are between two sources with no exact structure for the
  bank (Markov → CSPRNG, CSPRNG → lagged generator), where the old segment's online
  learners simply adapt and the prediction carries on.
- "Closest family" is the graceful answer for the new algorithms (e.g. the
  quadratic PRNG described as a Markov hopper, the sine map as a chaotic map) and
  for the CSPRNG; it is never an algebraic claim.
- The one dangerous lock (contested sensor) is an LFSR candidate fitting a stretch
  of a Markov hopper's noisy hops, mostly through ghost detections — the bank's own
  residual false-ID rate under that sensor (exp13: hard false-ID <= 0.05), slightly
  amplified because a segment may start where the luck is best. Requiring the lock
  on two consecutive hops removed the perfect-sensor case (a candidate matching the
  first four hops after a switch to a CSPRNG exactly, by chance).
- Cost: 40–85 ms per hop at `M=16` (more segments are protected under a worse sensor).

Also: `index.html` registers the page after Live demo (shortcut hint now `1`–`8`);
`ots_dashboard.html` rebuilt with `--reuse`; README updated (dashboard table,
experiments table, a switch-tracker section, package layout, test count).

---

## 2026-10-23 (later) — Live demo: playable regime switches + prediction-accuracy readout

Made the adaptive behaviour playable in the **Live demo** page and surfaced a
running next-hop prediction accuracy on every run.

### Prediction accuracy (all live runs)
- An always-on **"Next-hop prediction"** banner shows the predictor's running
  accuracy (`X of Y right · Z%`) with a bar against the 1/M random baseline,
  updated hop by hop. Uses the already-recorded `fc_pred` (the Fixed-Share
  predictor's forecast) vs the truth.

### Playable regime-switch scenarios (the adaptive part, hop by hop)
- New picker group **"The radio changes recipe (adaptive)"** in the Live-demo
  settings, with two scenarios: `lfsr_to_markov` and `chaos_to_markov`. The radio
  switches its generator at hop 100; you watch accuracy dip and the predictor
  re-point.
- Scenario render mode in `dashboard/views/live.js`: scenario narration, an
  event log (on A → switched to B → change detected/memory flushed), the live
  dominant expert, and a **flush vs no-flush** accuracy comparison, plus an
  **accuracy-over-time** timeline with switch/flush markers. The bank
  identification race/verdict are swapped out for scenario traces.
- Data: `dashboard/traces.py::record_switch_scenario` runs the predictor twice on
  the same observations (monitor on/off) so the demo shows the flush recovers
  faster; `dashboard/build.py::build_scenarios` records them; metadata in
  `OTS_DATA.scenarios`. Scenarios are kept **out of `OTS.emitters`** so the
  scoreboard and other pages are unaffected.

### Enabling the context flush in the live predictor
- Added `FixedShareMixture.forget(retain)` to `fhew/experts.py` (the mixture the
  live `ChannelPredictor` uses) — flushes member contexts and re-flattens weights.
- `ChannelPredictor` (`fhew/predict.py`) gained an **opt-in regime monitor**
  (`monitor=True`): a CUSUM on the mixture surprise that flushes the context on a
  detected switch (`alarms` records the slots). Off by default, so stationary-source
  behaviour is unchanged.
- Tests: 2 added to `tests/test_mixture_allocation.py` (mixture forget; predictor
  monitor flush recovers at least as fast).

Rebuild the dashboard data + standalone with `python -m dashboard.build`
(`--scenario-seeds N`; `--quick` shrinks it).

---

## 2026-10-23 — Confidence-adaptive layer: mixture, regime monitor, allocation, dashboard

Built the Revision-3 layer on top of the conference identification bank. All of
it is **additive**: the gym core and the bank are untouched, and the bank enters
the mixture through its existing `Expert` interface.

### Why
Two behaviours the bank alone could not provide:
1. **Re-point without manual switching when the adversary changes generator
   mid-engagement.** The bank weights by *cumulative* evidence, so it stays stuck
   on the old winner. The gap flagged in review: a regime monitor that resets the
   mixture weights is not enough — the universal predictor's context is still full
   of the old generator's patterns and keeps mispredicting until it is forgotten.
2. **Act on a prediction.** A single next-channel prediction is not actionable;
   the action is a multi-tone power vector, and a long dwell is a separate weapon
   (reactive/follow jamming) that works even against an unpredictable radio.

### What was added (modules)
| Module | Purpose | Thesis |
| --- | --- | --- |
| `fhew/mixture.py` | Fixed-Share expert mixture (bank + universal context-mixing predictor + online Markov + barrage floor); share floor `>0` lets a dead expert recover | §4.2 |
| `fhew/regime.py` | CUSUM / BOCPD / conformal-e change detectors on the loss stream + controller that, on alarm, **resets weights AND flushes the universal predictor's context** (`forget(retain)`); `recovery_time` metric | §6.4 |
| `fhew/dwell.py` | Online dwell estimation: predictability feature + the reactive-jamming trigger | §7 |
| `fhew/allocator.py` | Threshold-aware greedy knapsack over the whole predictive (spot↔barrage from one CDT-calibrated knob `λ`), reactive/follower mode, water-filling baselines | §6.3 / §7 |
| `fhew/feasibility.py` | Strategy feasibility map; adds the reactive-follower region (dwell > reaction latency, regardless of κ) | §10 |
| `fhew/scenarios.py` | Regime-switch and long-dwell episode builders | §6.4 / §11 |
| `fhew/generators.py` | New `entropy_max` adversary (spreads channels; with short dwell defeats both weapons — the true predictability boundary) | §11 |
| `fhew/experts.py` | `forget(retain)` added to every stateful expert (context-mixing tables + window, Markov/occupancy counts, phase-space history, bank cumulative evidence) | §6.4 |

### Experiments (wired into `scripts/run_all`)
- `experiments/exp15_regime_switch.py` — recovery time after a switch: context flush vs weights-only vs bank-alone. **Flush recovers 1.2–2.3× faster**; monitor fires on ~78 % of switches, ~0.12 false alarms/episode. Figure: `docs/figures/exp15_regime_switch.png`.
- `experiments/exp16_allocation.py` — knapsack vs water-filling across predictability (knapsack holds a barrage floor where water-filling collapses to 0), and reactive jamming vs dwell on an uncrackable CSPRNG (reward 0.11→0.82 as dwell grows). Figure: `docs/figures/exp16_allocation.png`.
- `experiments/exp17_feasibility.py` — feasibility map with the reactive region (~71 % of the dwell/latency plane on a κ=0 hopper) + the classic three-band window/hop-rate map. Figure: `docs/figures/exp17_feasibility.png`.

### Dashboard
- New page **"Adapts & jams"** (`dashboard/views/adaptive.js`) rendering the three results above from real runs.
- Data producer `dashboard/adaptive.py`, wired into `dashboard/build.py` (`--regime-seeds`, `--alloc-seeds`; `--quick` shrinks them). Rebuild with `python -m dashboard.build` (or `python -m dashboard.build --standalone ots_dashboard.html`).

### Tests
- `tests/test_mixture_allocation.py` — 29 tests covering context forgetting (incl. a guard that an alarm actually flushes the context model), the share floor, the detectors, dwell, the allocator (spot/barrage/reactive/CDT) and the feasibility map.

### Notes for future changes
- Reconciled against the `next-channel prediction` + dashboard work already on the branch: these experiments are numbered **exp15/16/17** (exp14 is `next_channel_prediction`). Keep new experiments numbered sequentially and add a row to the README experiments table.
- Detector defaults (`exp15_regime_switch._DETECTOR`) were tuned for a low false-alarm rate; when the monitor does not fire, the flush config simply equals weights-only, so the context flush never hurts.

## Conference-paper additions: baselines, response result, compute time

Four standalone experiments back results added to the IEEE paper
(`docs/paper/ieee/`). They are not wired into `scripts/run_all` (exp23 trains an
LSTM per sensor and needs `torch`); run each with `python -m experiments.<name>`,
then `python -m scripts.paper_additions`.

- `exp22_id_baselines` — bank + `H_0` vs pairwise SPRT / fixed-length LRT / learned
  classifier, 2,000 episodes. Typical sensor: in-bank accuracy 0.99 / 0.98 / 0.94 /
  0.61; hard false-ID on out-of-bank emitters 0.005 / 0.235 / 0.230 / 0.482.
- `exp23_prediction_baselines` — Markov-1, PPM-C and a trained LSTM on exp14's
  episodes (450). Its `proposed` / `id_only` columns reproduce `extra_predict.json`.
  The LSTM reaches 1.00 on the in-family LFSR and 0.01–0.13 on the held-out
  lagged-Fibonacci and quadratic generators; PPM-C gets 0.74 / 0.42 / 0.21 on
  lagged-Fibonacci at the strong / typical / contested sensor.
- `exp24_denial` — fraction of hops denied vs tone budget on exp20's protocol, 540
  episodes. Unlimited budget: 0.90–1.00 denied for every generator; mean tones on
  the typical sensor 1.2 (LFSR) to 14.5 (CSPRNG).
- `exp25_runtime` — median per-slot time on one 2.1 GHz Xeon core, `M=16`: bank
  0.79 ms, predictor 1.86 ms (95th percentile 17 ms), conformal set 0.06 ms, switch
  tracker 46 ms.

### Paper text changes
- Abstract: the identification claim is qualified by sensor and excludes the
  full-state LCG; the episode total (15,690) is accounted for in Section IV.
- Table IV (prediction): the Strong column held the `P_fa = 0` numbers of the default
  exp14 run; it now holds the strong-sensor `(0.95, 0.01)` numbers from
  `data/extra_predict.json` (identification-only bank on lagged-Fibonacci 0.38, not
  0.35; quadratic 0.90, not 1.00).
- Fig. 2 (per-slot flowchart, a duplicate of Algorithm 1) was dropped and float
  spacing tightened to make room; the body fits six pages, the last references
  run onto a seventh.

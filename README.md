# fhew — Sensor-Aware Hypothesis Bank for FH Generator Identification

A reusable simulation codebase for the conference-paper slice of the
Confidence-Adaptive Multi-Channel EW thesis. The headline capability is
**predicting the next channel** a frequency-hopping emitter will hop to, from a
noisy passive sensor — and doing so **even when the emitter uses an algorithm the
bank has no expert for.** Identifying the known mechanism (in as few observed hops
as possible, and deciding when it is *not* in the bank) is the fast path that
makes that prediction sharp when a known generator is present.

**Primary metric: next-channel top-1 accuracy.** Because the bank is necessarily
limited, prediction rides a Fixed-Share expert mixture that always carries a
zero-shot *universal predictor*; on a brand-new generator it keeps predicting the
next channel where an identification-only bank collapses to the uniform floor (see
`exp14`, and `fhew.predict.ChannelPredictor`).

Everything here is software-only, and simulation-only except the real-data tests
`exp44`-`exp54` (recorded drone control links, Bluetooth LE, 6TiSCH, LoRaWAN and
classic-Bluetooth traces; see "Real data" below). The code is organised so
that the gym core, the generator registry, the HMM likelihood, and the bank
carry over unchanged into the full thesis (the journal adds experts, probing and
allocation *on top of* this, without editing it).

Everything built across all sessions, and what it can do, is summarised in [`WORK_SUMMARY.md`](WORK_SUMMARY.md).

---

## What this implements (conference paper)

A sensor-aware Bayesian hypothesis bank with anytime stopping:

1. **Sensor-aware likelihoods.** Every hypothesis is scored through the sensor
   model (detection probability `P_d`, false-alarm rate `P_fa`) with an HMM
   forward pass, so missed hops and phantom detections are handled *inside* the
   likelihood instead of corrupting it.
2. **A mandatory none-of-the-above class `H_0`.** Keeps the bank from naming the
   wrong generator with false confidence when the true one is absent (e.g. a
   keyed CSPRNG).
3. **Anytime, multi-hypothesis stopping.** A posterior over the whole bank with
   MSPRT stopping, plus an optional e-process rule whose false-identification
   bound holds whenever the run stops.

---

## Install

```bash
python -m pip install -e .            # core: numpy, scipy, pyyaml
python -m pip install -e ".[plot,dev]" # + matplotlib/pandas (figures) + pytest
# optional: ".[torch]" enables the LSTM baseline drop-in; a numpy classifier is used otherwise
```

Python ≥ 3.10.

## Quick start

```python
import numpy as np
from fhew import ChannelSet, SensorModel
from fhew.config import build_bank, default_bank_specs, in_bank_labels
from fhew.sim import make_episode, run_bank

ch = ChannelSet.of_size(16)
sensor = SensorModel(p_d=0.85, p_fa=0.02)            # lossy passive sensor
specs = default_bank_specs(16)                        # LFSR, weak-seed, LCG, Markov
bank = build_bank(ch, horizon=100, sensor=sensor, specs=specs)

rng = np.random.default_rng(0)
ep = make_episode("weak_seed", ch, sensor, 100, rng,
                  gen_params={"keyspace": 256}).set_target(in_bank_labels(specs))
result = run_bank(bank, ep)
print(result.decision_label, result.tau_stop, result.correct)   # e.g. weak_seed 6 True
```

### Predict the next channel (the headline use)

```python
from fhew import ChannelSet, SensorModel, ChannelPredictor

ch = ChannelSet.of_size(16)
sensor = SensorModel(p_d=0.95, p_fa=0.01)
predictor = ChannelPredictor(ch, sensor)      # carries a zero-shot universal predictor

for obs in stream:                            # the lossy sensor stream, slot by slot
    predictor.observe(obs)
    guess = predictor.predict_top1()          # best guess for the NEXT channel
    shortlist = predictor.predict_topk(3)     # or a few channels to cover
    kappa = predictor.predictability()        # 0 = unpredictable, 1 = pinned down
```

This keeps predicting for generators the identification bank has no family for
when their rule falls inside a family the prediction bank *searches* (e.g.
`lagged_fib`, an affine order-2 recurrence; `quadratic_cg`) or is simple enough for
in-context statistics; a hidden-state generator (`quadratic_cg_trunc`) and a keyed
CSPRNG stay at chance. It never sees the true channel — only `Observation`s.

## Reproduce the paper figures

```bash
python -m fhew.datagen --n-per-class 250         # train the learned baseline + grounding
python -m scripts.run_all                        # all 21 experiments -> results/ + results/figures/
python -m scripts.run_all --quick                # fast smoke run (fewer seeds)
python -m scripts.run_all --only exp1 exp3       # a subset
python -m experiments.exp1_hops_vs_pd --plot-only # re-render a figure from saved JSON (no re-sim)
```

Results land in `results/*.json` (regenerable figures from saved numbers),
figures in `results/figures/*.png`, and a consolidated `results/summary.json`.

---

## Demo dashboard

A presentation-ready dashboard built around the **Control room**, aimed at a
non-technical audience. Four pages: the Control room computes every hop live
through `python -m dashboard.serve`; Proof and How it works read real
`fhew.HypothesisBank` runs recorded by `python -m dashboard.build` and open offline;
The game replays the recorded RL game offline and plays new duels / PSRO steps live:

| Page | What it shows |
| --- | --- |
| **Control room** | *you* drive the transmitter (live server only): press an algorithm to put the radio on air, press another to switch it mid-test; the system has to notice the switch, name the new algorithm and keep predicting the next hop. When it is **not sure** of its top channel (below 90%) it calls a **barrage** of at least two channels together, up to a **"max transmit freqs"** you set in the panel (default 3); a sure call is one channel. The jammer lights exactly the barrage it calls, next-hop accuracy counts a hit when the true channel is in the barrage (the exact top-1 rate is shown alongside), and the hop chart draws each barrage. A **red-team** panel lets the transmitter **fight back**: turn on **Evade** (the radio senses the barrage and hops off jammed channels, spreading out to crush the system's confidence) and/or **Deceive** (inject 1–3 coherent decoys of a chosen family into the sensor stream to mislead the ID and waste jam tones). Both levers are **live**: flip them before the run or at any hop of it (a paused run picks the change up on its next hop), and switch them off again whenever you like — the radio carries on from where its hop sequence stands. From the first hop the transmitter fights back, the engagement is a real closed loop — both sides move from history only, and the accuracy banner reads out the **jammer denial** that evasion drives down, split into the hops the radio **ignored** the jammer and the hops it **fought back** once you have toggled mid-run; the hop chart marks each flip (*evade on*, *decoys off*, …), the whole-session timeline shades the fighting-back hops violet, and the event log records them; decoys are drawn as purple diamonds, and the system view shows the radio's evasion pressure and the decoys fed each hop. A **"Did it work?"** scoreboard above the chart makes the payoff obvious to anyone: one click runs the **same** radio against the **same** jammer twice — once ignoring it, once fighting back — and reports the difference in plain words and bars (*how often the jammer jammed your signal* and *whether it could identify your radio*, e.g. "cut the jammer's hits by 93% and stopped it from identifying your radio"). A **Run / Pause** button sits on the hop chart (Space works too). Channels, hops, sensor (including a perfect, 100%-accurate one), speed, the transmit-freq cap, the red-team options and chart overlays live in a settings side panel you can pop in and out; a switch there hides the amber extra-barrage boxes on hops the call caught (keeping only the extra channel that made the catch, if any) |
| **Proof** | the conference paper's latest evaluation, claim by claim: 13 claims in five chapters (name the radio · why it works · call the next channel · act on it · honest limits). Confusion matrices per sensor; OTS vs a pairwise SPRT, a fixed-length LRT and a learned classifier; the sensor-model ablation and textbook Berlekamp-Massey; a mis-specified sensor; the identification converse; new-algorithm prediction vs the bank alone, PPM-C and a trained LSTM; conformal coverage; hops denied and the tones it costs; switch tracking; per-hop compute time; evasion and deception; the stated limits. Each card has its own sensor switch, names its source file, and can show a data table |
| **How it works** | the method in plain words, one slide per section: one likelihood and four jobs, a pipeline diagram, six steps (sense, score, identify, predict, respond, watch) each shown on a real recorded run, the expert bank, the universal learners and the running vote, the predictor's real forecast turned into a jam plan, the two safety rules, fair play, a glossary |
| **The game** | page 4, the RL game (`fhew.rl`): a hop-by-hop replay of a hopper vs the OTS jammer — switch the radio to watch an *oblivious LFSR* get denied ~80% and a *learned hopper* escape to ~11% (κ pinned to 0), with play/pause/step; and the **PSRO exploitability certificate** (the curve falling toward the equilibrium, plus the denial payoff game with its meta-Nash support). Offline from `data.js`; served, a **New run** button plays a fresh live duel and **Step PSRO** trains a fresh best response per click |

```bash
python -m dashboard.serve      # http://127.0.0.1:8050 : opens on the Control room, every hop run live
python -m dashboard.build      # re-record the scoreboard, proofs and example runs -> dashboard/data.js
# dashboard/index.html also opens offline: Proof, How it works and The game need no server or external scripts
python -m dashboard.build --reuse   # keep the recorded runs, refresh the paper results (no simulator needed)
python -m dashboard.build --reuse --game   # ... and re-record only The game's RL block (~1 min)
python -m dashboard.build --reuse --standalone ots_demo.html   # one self-contained file to share
```

The Proof and How-it-works pages read the paper's saved results in
`docs/paper/ieee/data/*.json`, which `dashboard/paper.py` condenses into
`data.paper`; three results whose JSON is not committed (the exp21 converse, the
exp26/exp27 adversary) are quoted from the methodology write-up and labelled as
such on the page. Both pages have a **Present** button (or `P`): one claim or
section per slide, sized to the screen, full screen, `←`/`→` to move, `Esc` to leave.

`dashboard/data.js` is committed, so the pages open straight from a fresh clone.
The page menu can be docked on the left or the right and minimized to an icon rail
(buttons at the bottom of the menu, or `M`); the choice is remembered per browser.
Keys: `1`–`3` pages, `F` full screen, `M` minimize the menu, `P` present (Proof and
How it works); in the Control room `Space` run/pause, `→` one hop, `S` settings panel,
`T` sensor mistakes.

The dashboard build replays the exact episodes `experiments.common.episode_for` draws
for each seed (checked in the tests), runs the one-expert-per-family
identification bank of exp12/exp13 at MSPRT `δ = 0.05`, and keeps the bank on
observations only; the truth overlays and secrets are read from the generator
afterwards, for display. The two proof ablations in `dashboard/proof.py` follow
the exp6/exp7 protocols with the same seeds.

## Experiments ↔ paper sections

| Script | Paper | What it shows |
| --- | --- | --- |
| `exp1_hops_vs_pd` | §11.1 (headline) | Hops-to-identify vs `P_d`, per generator |
| `exp2_accuracy_vs_pfa` | §11.2 | Accuracy & false-ID vs `P_fa`, in/out-of-bank |
| `exp3_method_comparison` | §11.3 | Bank+MSPRT vs pairwise SPRT, fixed-length, learned (+ significance) |
| `exp4_none_of_the_above` | §11.4 | `H_0` vs a no-`H_0` SPRT on CSPRNG / out-of-bank |
| `exp5_stale_bank` | §11.5 | Degrade to blind, not to a false algebraic break |
| `exp6_bm_vs_filtered` | §11.6 / §10 | Plain BM vs gap-robust state-filtered recovery vs `P_d` |
| `exp7_sensor_ablation` | §11.7 | Sensor-aware vs naive likelihood |
| `exp8_nexthop` | §8 / §11.8 | Next-hop log-loss & top-k (logged for journal reuse) |
| `exp9_eprocess_bound` | §10 | Empirical false-ID stays under the nominal Ville bound |
| `exp10_calibration` | §11 metrics | Posterior reliability diagram + ECE |
| `exp11_stopping_law` | §10 | E[τ] ∝ log(1/δ) and ∝ 1/`P_d` (detection thinning) |
| `exp12_full_bank_confusion` | thesis §5 | Full expert-bank coverage confusion matrix (every expert fires on its target) |
| `exp13_coverage` | thesis §5 | Large-scale per-type identification over the whole library (7,500 episodes) |
| `exp14_next_channel_prediction` | thesis §4.2 / §12 (headline) | **Next-channel top-1 accuracy**, incl. new algorithms the bank has no expert for; proposed (universal) vs bank-only vs Markov vs uniform |
| `exp15_regime_switch` | thesis §4.2 / §6.4 | Recovery time after a mid-engagement generator switch: Fixed-Share + context flush vs weights-only vs bank-alone |
| `exp16_allocation` | thesis §6.3 / §7 | Multi-tone power allocation: spot↔barrage knapsack vs water-filling, and reactive/follower jamming vs dwell |
| `exp17_feasibility` | thesis §10 | Feasibility map with the reactive-jamming region (dwell vs reaction latency, and window vs hop rate) |
| `exp18_switch_tracking` | thesis §6.4 | Random switch plans over all 13 algorithms, per sensor (incl. perfect): switch detection rate/delay, false alarms, identification after each switch, dangerous locks |
| `exp19_sequence_coverage` | thesis §4.2 | Every structured sequence type (arithmetic, polynomial, linear/nonlinear recurrence, lookup table, hybrids, noisy rule) and secrets far outside the recce ranges: top-1 and **hops to lock**, before vs after the structured experts |
| `exp20_conformal_sets` | thesis §4.2 / §7 (new) | **Conformal next-channel prediction sets**: distribution-free coverage `1-α` with a data-driven set size, vs fixed top-k; the set funded as the multi-tone jam plan (coverage ⇒ jam-hit guarantee) |
| `exp21_identification_converse` | §10 (new) | A **lower bound** (converse) on hops-to-identify: measured `E[τ]` sits at or above the sequential-test floor `log((1-δ)/δ)/D`, within ≈2.3× |
| `exp22_id_baselines` | paper §V-A | Identification bank vs pairwise SPRT, fixed-length LRT and a learned classifier on identical episodes (in-bank accuracy, CSPRNG→unknown, hard false-ID, hops) |
| `exp23_prediction_baselines` | paper §V-D | External next-channel predictors on exp14's episodes: online Markov-1, PPM-C, and an LSTM trained on the in-bank families (needs `torch`) |
| `exp24_denial` | paper §V-E | Multi-tone response: fraction of hops denied vs tone budget per generator, with the conformal set as the tone plan |
| `exp25_runtime` | paper §V-F | Per-slot compute time of the bank, predictor, conformal set and switch tracker (per-expert breakdown, `M` = 16 and 64) |
| `exp26_evasion` | thesis §13 (new) | **Closed-loop jammer evasion**: fraction of hops denied, emitter oblivious vs reactive, per family and sensor; the evasion dividend and the game curve (denial & `kappa` vs aggressiveness) |
| `exp27_deception` | thesis §13 (new) | **Counter-reconnaissance deception**: induced false-ID vs decoy persistence (`H_0` vs no-`H_0`), and tones/denial vs number of coherent decoys in the closed loop |
| `exp41_online_conformal` | thesis §6 (new) | **Online calibrators**: plug-in / split CP / ACI / DtACI / SAOCP-style sets under shift (coverage, worst-window coverage, size); online CDT vs frozen batch CRC on `λ` across a switch; look-through self-blanking (naive vs look-through-only calibration) |
| `exp42_private_hopper` | thesis §13 (new) | **Differentially private hopper (negative result)**: input-perturbation DP Hedge vs a Kerckhoffs jammer that tracks its noise; identification vs `eps` (naive vs privacy-aware bank), throughput vs privacy (incl. Hedge's own sampling privacy), the `eta/eps` ridge, the `e^eps` evasion cap and stickiness |
| `exp43_propose_verify_mix` | thesis §13 (new) | **Propose→Verify→Mix**: a Transformer proposes generator programs (recurrence/LFSR/LCG) from the detection masks, the exact `(P_d,P_fa)` likelihood verifies each, survivors join Fixed-Share as experts; supervised + REINFORCE on the checked reward (needs `torch`) |
| `exp44_rfuav` | thesis §12 (new) | **Real radios (RFUAV)**: OTS on over-the-air IQ of 16 drone controllers: hop tracks recovered from the raw samples, real detections at three SNRs, next-hop top-1 vs five baselines, algebraic claims checked against each radio's own rule, switch tracking against the reference's table changes, conformal coverage, and six predictors from the literature (TCN, TCN-GRU, CNN-LSTM with transfer learning, CNN + attention, phase-space Transformer, BLE parameter recovery) trained on each recording's first half |
| `exp47_tampere_recordings` | — (new) | **Recorded drones**: the predictor, conformal sets and bank on hop sequences extracted from IQ recordings (Tampere, Zenodo 4264467), against one-line and PPM baselines, a shuffled-order control and simulated sensor loss |
| `exp48_recorded_like_hoppers` | — (new) | **Lock and claims**: finding and keeping hop rules of the recorded kinds (steps, reflected sweeps, step changes, tables, Bluetooth LE) with random parameters, from a clean to a contested sensor; false identifications and their withdrawal |
| `exp49_tampere_literature` | — (new) | **Published hop predictors on the recorded drones**: TCN, TCN-GRU, CNN-LSTM, CNN + attention, phase-space Transformer and Bluetooth LE recovery, each network trained on the recording's first half, on simulated hoppers, or both, against OTS on the same hops |
| `exp45_real_mavic3pro` | thesis §4.2 (new) | **Real hops**: the default predictor on the control link of a DJI Mavic 3 Pro (public RFUAV recordings, 1,973 hops): top-1 0.84 untrained; tied with PPM-C on clean data once both know which hops were out of band, ahead of it under added noise; next-25 ms overlap against re-implemented CNN predictors (needs `torch` for the networks) |
| `exp46_real_phantom3` | thesis §4.2 (new) | **Real hops, inferred rule**: the same predictor on a DJI Phantom 3 (public DroneRFa recordings, 2,375 hops, 20–150 m). The link hops +15 mod 37; from a cold start OTS has it after four hops, where PPM-C and Markov-1 score zero; 0.92 top-1 with state carried across the recording gaps, against 0.98 for a network trained on this link |
| `exp56_channel_count` | thesis §4.2 (new) | **Unknown channel count**: telling OTS 41 channels instead of 37–40 drops it from 0.93 to 0.63 on the Phantom 3; `prediction_expert_specs(M, any_modulus=True)` searches for the modulus and keeps it at 0.90–0.93 for any count from 36 to 48. Opt-in |
| `exp57_switch_baselines` | review item 12 | **Switch-tracking baselines at matched ARL**: CUSUM, BOCPD, conformal-e and e-SR restarts, the tracker under both rules, and an oracle; stated vs measured ARL (~18 min on 4 cores, opt-in) |
| `exp58_noisy_feedback` | theory, Remark 1 | **True-hop coverage under false-alarm labels**: plain vs debiased ACI, an adaptive hopper, and a mis-stated sensor (empirical) |
| `exp59_rule_ablation` | review item 8 | What the removed `affine2` / `quad1` rule families bought, in the default and the tracker's rule library |
| `exp60_jitter` | — (new) | **Timing jitter**: the slot-synchronous bank against an alignment-marginalised one when dwells jitter or the start phase is unknown |
| `exp61_prediction_ablation` | — | **Who predicts the new algorithms**: rule search, seed beam and universal experts switched off in turn, plus generators held out of every expert |
| `exp62_reject_option` | — | **Reject-option baseline**: the `H_0` class against a learned classifier allowed to abstain |
| `exp63_prediction_calibration` | — | **Calibration** of the next-hop distribution (ECE) |
| `exp64_robustness` | — | **Mis-specified and bursty sensor** (Gilbert-Elliott) |
| `exp65_channel_scaling` | — | **Scaling** beyond `M = 16` |
| `exp66_h0_floor_sweep` | — | **`H_0` prior floor** sweep |
| `exp67_model_converse` | — | **Model-based converse**: a lower bound on hops-to-identify computed from generator and sensor alone |
| `exp68_cam` | theory, Theorem 11 (new) | **Censoring-as-measurement**: coverage on the full stream when the jammer's own transmission hides the label |
| `exp69_tone_spend` | theory, Theorem 13 (new) | **Tone spend**: tones used against the minimax lower bound |
| `exp70_robust_risk` | theory, Proposition 14 (new) | **Robust risk control** when the sensor model is wrong |
| `exp72_rl_paper_protocol` | RL literature (new) | **Eleven published RL FH schemes at their papers' parameters**: reproduction of each paper's metric, then OTS prediction and closed loop |
| `exp73_rl_literature` | RL literature (new) | Published RL / deep-RL hoppers on a common 16 channels: passive prediction, scaling, closed loop, learning phase |
| `exp74_cam_real` | theory, Proposition 14 (new) | **CaM on real hop sequences and real detectors**, self-blanking emulated in software: nominal, robust (Proposition 14 box) and oracle CaM against ideal, naive, look-through and IPW on 18 recorded links and 12 recorded CSA#2 connections |
| `exp28_psro_exploitability` | thesis §9 / §13 (new) | **Exploitability certificate**: double-oracle PSRO with an exact LP meta-Nash and a library-augmented best-response oracle; exploitability (a *lower bound*, re-measured on held-out seeds) vs iteration, the final denial payoff game, the CSPRNG value and the random-barrage floor; the value settles at the uniform rate (~0.12) |
| `exp29_rl_jammer` | thesis §12 (new) | **End-to-end learned jammer** (policy-gradient, no identify/predict stage), trained on one key and scored on that key and on held-out keys: learns one Markov key's statistics but not the family, cannot crack the LFSR, floors on CSPRNG; learning curves |
| `exp50_ble_insectt` | real data (new) | **Next-channel prediction on real BLE hopping**: the InSecTT single-channel sniff dataset (18 connections, HackRF + Ubertooth on BLE channel 22); each connection's full hop sequence is rebuilt with the Bluetooth CSA#1/CSA#2 algorithms from its channel-22 sightings, then the predictor and the bank run on it (ideal and measured sensor). Needs the release zip: `python -m experiments.exp50_ble_insectt --data <InSecTT zip>` |
| `exp51_tsch_logatec` | real data (new) | **Next-channel prediction on real 6TiSCH hopping**: five days of LOG-a-TEC testbed logs (15 Contiki-NG devices, IEEE 802.15.4 TSCH over channels 11/15/20/26, Zenodo 7468518); the logged ASN and channel give the real hop sequence and the real gaps, nothing simulated. A network-wide listener and each single device, against the TSCH rule the logs follow. Needs the release zip: `python -m experiments.exp51_tsch_logatec --data <6tisch_dataset.zip>`; add `--literature` for the panel against the trained TCN, CNN + attention and BLE parameter recovery (exp44 protocol, about 30 min on 4 cores) |
| `exp52_share_rate` | real data (new) | **Fixed-Share share rate on real 6TiSCH**: re-runs the predictor on exp51's windows and segments for alpha 0.02 / 0.005 / 0.002 / 0.0005 / 0 and for the share step applied only on slots with a detection (`share_on_silence=False`), with accuracy split by slotframes since the last transmission. Same data as exp51: `python -m experiments.exp52_share_rate --data <6tisch_dataset.zip>` |
| `exp53_lorawan_loed` | real data (new) | **Next-channel prediction on real LoRaWAN uplinks**: LoED, nine London gateways (Zenodo 4121430); each device's FCnt is the hop index, so a missed uplink is a real miss; 40 devices with 3 or 8 EU868 channels. Known-rule reference: Semtech LoRaMac-node's `rand1() % n`, its 32-bit state recovered by exhaustive search. `python -m experiments.exp53_lorawan_loed --data <LoED_LoRaWAN_at_edge_dataset.zip>`; add `--literature` for the trained predictors |
| `exp54_bluetooth_rusins` | real data (new) | **Next-channel prediction on real classic-Bluetooth hopping, every hop observed**: the Rusins wearable dataset's decoded bursts (100 MS/s over the whole band); 113 piconets between a phone and 32 wearables, 64 of 79 channels visible. Ground truth: the BR/EDR hop kernel with the master's address, clock searched over 2^27, adaptive-hopping switch located. `python -m experiments.exp54_bluetooth_rusins --data <_decoded_data folder>`; add `--literature` |

### Headline findings (30 seeds, `M=16`, `T=100`)

- In-bank generators (LFSR, weak-seed, LCG) are identified in **4–13 hops** at
  100% accuracy; hops-to-identify rises as `P_d` falls, matching the
  stopping-time law.
- The bank **never falsely claims a deterministic/algebraic break** on a CSPRNG
  (0%) and almost never on out-of-bank or stale emitters (0–10%), while a
  pairwise SPRT with no `H_0` false-identifies **100%** of the time.
- Plain Berlekamp-Massey collapses the instant `P_d < 1` (any gap); the
  gap-robust state-filtered variant stays at 100% recovery.
- The e-process false-identification rate stays under the nominal `β` line.

### Next-channel prediction, including new algorithms (`exp14`)

- Known generators (LFSR/weak-seed/LCG) are predicted at **100% top-1**; a keyed
  CSPRNG collapses to chance (~1/16), the predictability boundary.
- On **`lagged_fib`**, an order-2 generator the *identification* bank has no family
  for, the predictor reaches **1.00 top-1** vs **0.35** for the identification-only
  bank (30 seeds), and 1.00 vs 0.37 under a typical sensor (P_d 0.8, P_fa 0.02).
  Attribution: the training-free universal experts alone give 0.84 / 0.34; the rest
  comes from the prediction bank's rule-search expert, whose order-3 affine and bilinear
  families contain the lag-2 Fibonacci rule as special cases, so this is a lookup and not
  generalisation (`exp59`). `quadratic_cg` is predicted by every bank
  (1.00 / 0.996), `sine_map` sits near 0.44 for every method, and the hidden-state
  `quadratic_cg_trunc` stays at chance for all of them — the "new algorithm" result
  holds for new rules inside a searched family, not for hidden-state generators.

### Structured sequence types (`exp19`)

The default predictor (`prediction_expert_specs`) also carries five experts that
cover the classic ways to build a hop sequence:

| Expert | Covers | Locks after (perfect sensor) |
| --- | --- | --- |
| `rule_search` (`RuleSearchHypothesis`) | arithmetic progressions, polynomials (degree ≤ 5), affine recurrences (order 1 and 3), bilinear / XOR / rotate rules, periodic lookup tables (period ≤ 64), table + drift and rule-switching hybrids, rules with random jumps | 3 hops (AP), ~d+3 (degree-d polynomial), P+1 (period-P table) |
| `seed_beam_weak` / `seed_beam_lcg` (`SeedBeamHypothesis`) | weak-seed PRNG with any seed in 2^18; the truncated LCG with *any* seed of its modulus | ~log_M(keyspace) clean hops |
| `bm_wide` (`AdaptiveBMHypothesis`) | LFSRs and other GF(2)-linear generators up to length 32 | ~(8/3)·L/b consecutive clean hops |
| `sweep` (`SweepHypothesis`) | a constant step, wrapped or reflected at the band edges, that may change (`exp48`) | 3 hops; needs no clean slots |
| `cycle` (`CycleHypothesis`) | any table that repeats within 128 hops (`exp48`) | one period; needs no clean slots |

What stays out of reach is reported, not hidden: keyed CSPRNGs (by design), and
filtered LFSRs with an unknown high-degree filter or long registers under a lossy
sensor (Berlekamp-Massey needs an unbroken clean run).

## The full thesis expert bank (beyond the conference slice)

The conference paper (exp1–exp11) uses one hypothesis per family. The **full
thesis expert bank** (thesis §5) implements every expert in the expert table,
each identifying its target across the whole generator library:

| Expert | Target | Implemented as |
| --- | --- | --- |
| Hypothesis bank | known candidates | `HypothesisBank` (posterior + MSPRT / e-process) |
| Berlekamp-Massey | LFSR | `AlgebraicLFSRHypothesis` (collapsing, needs ~2L clean *consecutive*) |
| State-filtered BM | LFSR through gaps | `DeterministicHypothesis` (particle filter over register states) |
| LCG cryptanalysis | linear congruential | `LCGCryptanalysisHypothesis` (algebraic `(a,c)` recovery on `lcg_full`) |
| Seed search | weak-seed PRNG | `DeterministicHypothesis` over the keyspace |
| Correlation attack | filtered LFSR | `DeterministicHypothesis` enumerating a known filter family's state |
| Parametric chaos ID | logistic / tent / Hénon | `MixtureHMMHypothesis` over induced symbolic-dynamics transitions |
| Phase-space predictor | unknown chaotic | `PhaseSpacePredictorHypothesis` (delay embedding + kNN) |
| Markov / n-gram | empirical regularity | `MarkovHypothesis` |
| Zero-shot neural | any learnable, gap-robust | `ContextMixingHypothesis` (training-free variable-order mixture) |
| Behaviour model | reactive / learned policy | `BehaviourHypothesis` (recency-weighted; reduced TD-MPC2 stand-in) |
| Prior-weighted barrage | none assumed | `BarrageHypothesis` (the zero-hop floor) |

Build it with `fhew.config.identification_bank_specs(M)` (one best expert per
family) or `full_bank_specs(M)` (all experts, for the coverage matrix).

### Full-bank findings (exp12 / exp13, 7,500-episode sweep)

- Every family is identified: at `P_d=0.95` the correct expert wins on **100%**
  of episodes for all 9 identifiable families; CSPRNG routes to `H_0`.
- Across 10 families × 5 `P_d` × 3 `P_fa` × 50 seeds, per-type accuracy stays
  **≥0.92** (LFSR/filtered-LFSR/LCG/weak-seed/chaos ≈ 1.0), with **hard
  (algebraic) false-ID ≤0.05 everywhere, mostly ≤0.01**.
- `lcg_full` degrades gracefully at low `P_d` (its period-16 cycle at `M=16` is
  legitimately caught by the Markov expert — a soft, non-dangerous miss).
- The chaotic maps (logistic, tent, Hénon) are all identified by the single
  parametric-chaos-ID expert, which recovers the map parameter.

---

## Confidence-adaptive mixture, regime monitor and allocation (thesis journal)

On top of the identification bank sit the pieces that let the system **track a
changing adversary** and **act** on a prediction. They are additive — the gym
core and the bank are untouched, and the bank enters the mixture through its
existing `Expert` interface.

| Component | Module | What it adds |
| --- | --- | --- |
| Fixed-Share mixture | `fhew/mixture.py` | Weights experts (bank + universal + Markov + barrage) by *recent* log-loss with a share floor `α>0`, so a dead expert recovers after a switch |
| Regime monitor | `fhew/regime.py` | CUSUM / BOCPD / conformal-e change detector on the loss stream; on an alarm **resets the weights AND flushes the universal predictor's context** (exponential forgetting) — closing the gap where a weights-only reset left stale context mispredicting |
| Dwell feature | `fhew/dwell.py` | Online dwell estimate; a predictability contribution and the reactive-jamming trigger |
| Multi-tone allocator | `fhew/allocator.py` | Threshold-aware greedy knapsack over the predictive; one knob `λ` is the **coverage-mass target** (fund by `p/c` until the funded mass reaches `λ`: spot at 0, barrage at 1), calibrated online by CDT on the effect forgone against the observed label (Proposition 7, with a saturation report when the target is infeasible); reactive/follower mode; water-filling baselines. The older **confidence-capped tone count** (`tones_from_confidence` + `max_tones`, `tone_rule="kappa"`) remains as an ablation and as the operator's `max_tones` cap in the Control room |
| Feasibility map | `fhew/feasibility.py` | Adds the reactive-follower region (dwell > reaction latency, regardless of κ) |
| Scenarios | `fhew/scenarios.py` | Regime-switch and long-dwell episode builders + the entropy-max adversary |

```python
from fhew import ChannelSet, SensorModel
from fhew.mixture import build_default_mixture
from fhew.regime import RegimeController, make_detector, recovery_time
from fhew.scenarios import make_switch_episode
import numpy as np

ch, sensor = ChannelSet.of_size(16), SensorModel(0.97, 0.01)
ep = make_switch_episode([("markov", {"alpha": 0.03}), ("markov", {"alpha": 0.03})],
                         ch, sensor, 240, np.random.default_rng(0), switch_at=120)
mix = build_default_mixture(ch, 240, sensor)
ctrl = RegimeController(mix, make_detector("cusum"), forget_context=True)  # flush on alarm
for o in ep.observations:
    ctrl.update(o)                      # drives mixture + monitor; flushes context on a switch
```

### Findings (exp15 / exp16 / exp17)

- **Regime switch (exp15).** On a near-deterministic Markov hopper that switches
  mid-engagement, resetting the weights **and** flushing the context recovers the
  top-1 prediction **1.2–2.3× faster** than resetting the weights alone; the
  cumulative bank is slowest. The CUSUM monitor fires on ≈ 78 % of switches with
  ≈ 0.12 false alarms per episode.
- **Allocation (exp16).** The knapsack tracks the best allocation across the
  predictability range and degrades to a barrage floor (reward ≈ 0.12) where
  water-filling collapses to 0. Against an *uncrackable* CSPRNG, reactive/follower
  jamming lifts reward from 0.12 (dwell 1) to 0.82 (dwell 8) — unpredictable is
  not un-jammable. Panel C traces the fixed-`λ` loss-vs-tones frontier (Markov: 0.67
  at one tone → 0.38 at five) and shows CDT landing on it at its target where feasible
  (`α = 0.55` → 0.51 with 2.9 tones) and reporting saturation where not (`α = 0.3`);
  on a cracked LFSR it keeps 1.1 tones where the spend-the-budget plan lights five.
- **Feasibility (exp17).** Against a `κ=0` hopper, ≈ 71 % of the dwell/latency
  plane is still jammable by detect-and-follow.

---

## Following a transmitter that switches algorithm (switch tracker)

The bank's deterministic experts are anchored in time (candidate `j` predicts
`traj[j, t]` counted from the start of the engagement), so after a mid-engagement
switch to a freshly keyed counter-based PRNG no candidate matches, and flushing on
an alarm cannot fix it because the alarm lands a few hops late. `fhew.tracker.SwitchTracker`
runs Bayesian online change-point detection whose run-length hypotheses each carry
an **anchored segment** — a fresh identification bank plus the universal predictors
(context mixing, phase space, and a modular linear-recurrence learner that pins down
rules like `c_t = c_{t-1} + c_{t-2} mod M` in a few hops), started at the hop that
segment assumes the current generator began:

- **switch detector** — a switch is declared once >= 90 % of the posterior sits on
  segments younger than the current regime; the most probable one dates it (a
  takeover within 20 hops of a detection re-dates it rather than counting twice);
- **identifier** — the family posterior *marginalised over segments* (so a newborn
  segment that fits a few noisy hops by luck cannot lock on its own), locked at 95 %
  on two consecutive hops, released below 80 %;
- **predictor** — the run-length-weighted mixture of every segment's forecast.

Segments share the experts' read-only trajectory tables (`ExpertLibrary`, built once
per channel count), and the newest are protected from pruning for longer under a
worse sensor so the segment born at a switch survives until it can lock. This is
what the dashboard's **Control room** runs, hop by hop, while you switch algorithms.

```python
from fhew import ChannelSet, SensorModel
from fhew.tracker import SwitchTracker

tracker = SwitchTracker(ChannelSet.of_size(16), SensorModel(1.0, 0.0), horizon=400)  # perfect sensor
for obs in stream:                       # observations only, as everywhere else
    step = tracker.observe(obs)
    step.ident.label, step.ident.p, step.ident.locked   # what it thinks the radio runs now
    step.switch_detected, step.ident.start_slot         # a switch, and the hop it began
    tracker.predict_top1()                              # the next channel
```

```bash
# the same thing from the command line, with a scripted switch plan
python -m dashboard.control --channels 16 --hops 300 --sensor perfect \
    --plan lfsr:0 weak_seed:80 markov:160 lagged_fib:240

# red team: the transmitter evades the jammer and/or feeds it coherent decoys
python -m dashboard.control --hops 150 --sensor perfect --plan lfsr:0 --evade
python -m dashboard.control --hops 150 --sensor clear  --plan csprng:0 \
    --deceive --decoy lfsr --n-decoys 3    # decoys drag the ID to a false LFSR break
```

### Findings (`exp18`, 6 random switch plans x 400 hops per sensor over all 13 algorithms, `M=16`)

| Sensor | Switches detected | Delay (median / 90th pct) | False alarms / 100 hops | Named exactly by regime end (+ closest family) | Dangerous locks |
| --- | --- | --- | --- | --- | --- |
| Perfect (`P_d=1, P_fa=0`) | 97 % | 0 / 5 hops | 0.04 | 81 % (+19 %) | 0 % |
| Strong (0.95, 0.01) | 93 % | 1 / 5 | 0.04 | 72 % (+28 %) | 0 % |
| Typical (0.8, 0.02) | 93 % | 4 / 9 | 0.08 | 75 % (+25 %) | 0 % |
| Contested (0.6, 0.05) | 90 % | 9 / 26 | 0.04 | 72 % (+19 %) | 3 % (1 of 36) |

Next-hop top-1 accuracy by hops since the switch (random guessing: 6 %; measured on the
merged code); in brackets, the same plans while rule search still carried the `affine2`
and `quad1` families, i.e. the exact rules of two generators counted as new (`exp59`):

| Sensor | hops 1–5 | 6–10 | 11–20 | 21–40 |
| --- | --- | --- | --- | --- |
| Perfect | 27 % (27) | 67 % (77) | 64 % (76) | 74 % (77) |
| Strong | 21 % (21) | 62 % (69) | 63 % (74) | 69 % (75) |
| Typical | 11 % (11) | 53 % (55) | 62 % (71) | 68 % (75) |
| Contested | 4 % (3) | 23 % (21) | 47 % (50) | 55 % (61) |

- From hop 6 on, the tracker matches an oracle restarted at the exact switch hop
  (`exp57`); hops 1–5 are the evidence any detector needs to notice the switch. What remains
  is each algorithm's own learning time — a Markov hopper's sparse transitions
  cannot be predicted before they are seen, and the quantised chaotic maps cap
  near 60 %.
- The misses in the 2026-12-05 run were between two sources with no exact structure for
  the bank (e.g. Markov → CSPRNG), where the old segment's learners just adapt.
- "Closest family" is the graceful answer for the new algorithms and the CSPRNG
  (e.g. the quadratic PRNG described as a Markov hopper); never an algebraic claim.
- The one dangerous lock (contested sensor) is an LFSR candidate fitting a stretch
  of a Markov hopper's noisy hops, mostly through ghost detections — the bank's own
  residual false-ID rate under that sensor (exp13: hard false-ID <= 0.05). Locks need
  two consecutive hops at 95 %, which removed a perfect-sensor case (a candidate
  matching the first four hops after a switch to a CSPRNG exactly, by chance).
- A switch from the CSPRNG to `lagged_fib` is now missed on all four sensors: without the
  rule itself, that generator looks unstructured for its first period.
- Cost: 40–90 ms per hop at `M=16` (more segments are protected under a worse sensor).

### Is the tracker worth its cost? (`exp57`)

Every detector is compared at the same measured average run length (ARL, hops to a false
alarm on a hopper that never switches) of at least 500, on 16 random plans per sensor with
the same experts. Accuracy is next-hop top-1 after the first switch.

| System | Top-1, strong | Top-1, typical | Switches detected (strong / typical) | ms per hop |
| --- | --- | --- | --- | --- |
| Fixed-Share, no restart | 0.38 | 0.33 | – | 2 |
| CUSUM + restart | 0.39 | 0.38 | 9 % / 20 % | 2 |
| BOCPD on the loss + restart | 0.39 | 0.38 | 4 % / 25 % | 2 |
| Conformal e-detector + restart | 0.60 | 0.38 | 70 % / 32 % | 2 |
| e-SR + restart | 0.63 | 0.55 | 82 % / 70 % | 2 |
| **SwitchTracker** (posterior or e-SR rule) | **0.71** | **0.68** | 95 % / 93 % | 44–50 |
| Oracle restart at the true switch | 0.72 | 0.69 | – | 2 |

- The tracker beats the best cheap alternative by 0.08 (95 % CI 0.04–0.12) on the strong
  sensor and 0.13 (0.06–0.21) on the typical one, and is within about 0.01 of the oracle.
  It costs about 25 times more per hop.
- `e_sr` is a Shiryaev-Roberts e-detector whose ARL is stated in advance
  (`docs/theory.md`, Proposition 15). It is the best detector for the cheap restart arm.
  Inside the tracker (`SwitchTracker(detector="e_sr", arl=...)`) it detects no better than
  the posterior rule and leaves the forecast unchanged; it only adds the stated ARL. That
  number holds pooled over algorithms up to about 1,100 hops, not for every algorithm.
- BOCPD on the loss reaches ARL 500 on the strong sensor only at settings that almost
  never fire, so its row there shows what it can do at that budget, not a tuned optimum.

```python
from fhew.predict import ChannelPredictor
from fhew.regime import RestartingPredictor, SREDetector

cheap = RestartingPredictor(ChannelPredictor(channels, sensor, alpha=1e-4), SREDetector(arl=500))
```

---

## The closed-loop adversary: jammer evasion and deception (red team)

Everything above scores the OTS against a **fixed tape** — a hop sequence drawn
once and sensed, indifferent to the jammer. That is the right setting for the
identification and prediction claims, but it never tests the system against what a
fielded emitter actually does: *fight back*. These modules add the missing half of
the engagement — a reactive adversary — and the closed loop that pits it against the
OTS. They are additive (no existing module changed), and **both sides move from
history alone** — neither sees the other's current move — so the games are fair, not
replays.

| Component | Module | What it adds |
| --- | --- | --- |
| Jammer **evasion** | `fhew/evasion.py` | `AdaptiveEvasionGenerator` wraps any base generator and, from jamming feedback only, escalates on one **pressure** scalar: **deflect** off a decaying hot-channel map, **spread** hops (a temperature that grows with pressure, driving the OTS `kappa` down), and **re-key** under sustained denial (a fresh seed that voids any lock). With no jamming it reproduces the base generator exactly. |
| Counter-ID **deception** | `fhew/deception.py` | `DeceptionEmitter` overlays **time-coherent decoy detections** (following an in-bank family) onto the observation stream, so a single-emitter collector is pushed toward naming the decoy and toward jamming channels no one uses. `make_deception_episode` wraps any episode; decoys are tagged, truth is untouched (scoring only). |
| The **duel** | `fhew/duel.py` | `OTSJammer` (predict + knapsack / conformal / reactive allocation) vs the adversary, slot by slot. `run_duel` returns a per-slot record and the headline aggregates (fraction denied, next-hop top-1, `kappa`, tones, re-keys). |

```python
from fhew import ChannelSet, SensorModel
from fhew.allocator import EffectModel
from fhew.evasion import AdaptiveEvasionGenerator, EvasionConfig
from fhew.deception import DeceptionEmitter, DeceptionConfig
from fhew.duel import OTSJammer, run_duel
from fhew.generators import make_generator
import numpy as np

ch, sensor = ChannelSet.of_size(16), SensorModel(0.95, 0.01)
rng = np.random.default_rng(0)

emitter = AdaptiveEvasionGenerator.from_family("lfsr", ch, rng, base_params={"length": 7})
jammer  = OTSJammer(ch, sensor, EffectModel(ch, tau=1.0), budget=3.0, max_tones=3)
decoy   = make_generator("lfsr", 16, rng=rng, length=6)
deception = DeceptionEmitter(decoy, ch, DeceptionConfig(n_decoys=2),
                             decoy_family="lfsr", decoy_params={"length": 6}, rng=rng)

result = run_duel(emitter, jammer, sensor, ch, rng, window=160, deception=deception)
print(result.aggregate())   # {'denied_frac': ..., 'nexthop_top1': ..., 'rekeys': ..., ...}
```

### Findings (`exp26` / `exp27`, `M=16`, strong sensor)

- **Evasion (`exp26`).** Closed-loop evasion collapses the fraction of hops denied
  from **~1.00 → ~0.17** on an LFSR (`kappa` 0.94 → 0.02, several forced re-keys)
  and **~0.99 → ~0.14** on the held-out lagged-Fibonacci source; the keyed CSPRNG
  control is unmoved (0.13 → 0.12 — already at the barrage floor, nothing to evade).
  *Predictable is not un-evadable.*
- **Deception, counter-ID (`exp27`).** Against a keyed CSPRNG (truth = unknown) with
  an LFSR decoy, a pairwise SPRT with **no `H_0`** is false-identified **100 %** at
  *every* decoy persistence, while the mandatory `H_0` routes an intermittent decoy
  to **unknown** (hard-false-ID ≤ 0.07 at `p_present ≤ 0.35`). The honest limit, shown
  not hidden: a near-always-on coherent decoy embeds a genuine LFSR and defeats even
  `H_0` — which is why emitter-ID sorting is the journal's next step. This is the
  active-adversary analogue of the passive `exp4` none-of-the-above result.
- **Deception, counter-jam (`exp27`).** A handful of coherent decoys split the
  predictive jammer's belief and drive denial on the real hop from **~1.0 to 0.13–0.18**:
  under a lossy sensor a persistent decoy is a *cleaner* signal than the real
  emitter, so the jammer preferentially chases ghosts and wastes tones on them.

```bash
python -m experiments.exp26_evasion --n-seeds 20      # evasion dividend + game curve
python -m experiments.exp27_deception --n-seeds 20    # counter-ID boundary + counter-jam
```

## Learned adversaries, a learned jammer, and the exploitability certificate (`fhew.rl`)

The scripted evasion/deception closed loop above answers "can a reactive radio
escape?"; the **RL layer** (`fhew/rl/`, pure numpy — no torch) answers the harder
thesis questions (§9, §11, §12): can the escape be *learned*, can the jammer be
*learned end to end*, and — the certificate a reviewer asks for — **have you only
tested against adversaries you wrote?**

- **Learned anti-jam hopper (§11).** `fhew.rl.hopper` turns the jamming feedback a
  real radio has (own-hop denial; the sensed jammed band) into a learned hopping
  policy: an offline PPO agent (`RLHopperAgent`) and an online bandit variant
  (`OnlineBanditHopper`) that needs no training phase. The bandit backs a registry
  generator, so `make_generator("rl_hopper", M)` is a first-class learned emitter.
- **End-to-end learned jammer (§12).** `fhew.rl.jammer.RLJammerAgent` maps the sensor
  stream straight to a multi-tone power vector with a policy gradient — no identify,
  no explicit predictor, no calibration. It trains on **one key** of a hopper family
  (fresh trajectory every episode, so it cannot replay a tape) and is scored on that
  key *and on held-out keys* (`exp29`, 30 seeds). On the training key it learns a
  peaky Markov hopper's transitions (denial 0.57 vs the pipeline's 0.75), but that is
  per-key memorisation: on held-out keys it falls to the barrage level (**0.12**)
  while the pipeline, which learns online, keeps **0.65**. It cannot crack an LFSR
  (0.14 vs 0.82) and both sit at the uniform ceiling `G* = 0.123` on a keyed CSPRNG.
  (An earlier version trained and scored on one fixed tape and reported the RL jammer
  "matching" the pipeline on Markov; that was tape memorisation.) A
  distributionally-robust (CVaR-over-adversaries) objective is included
  (`train_jammer_robust`, `PPOConfig.cvar_alpha`).
- **Exploitability certificate via PSRO (§9 / §13).** `fhew.rl.psro` runs a
  double-oracle loop: a payoff matrix of denial between hopper and jammer populations,
  an **exact LP meta-Nash** (`lp_nash`; fictitious play as fallback), and a
  best-response oracle that trains a fresh PPO policy *and* scores a library of
  hand-built strong strategies (reactive evasion radios, the EXP3 bandit, the
  pretrained DQN hopper; the conformal / reactive / kappa-rule OTS jammers, and a
  **history-independent random barrage**) against the meta. The random barrage
  (`RandomBarrageJammer`) plays the uniform-optimal tone plan on channels drawn afresh
  every slot, so no hopper can steer around it: it holds *every* hopper to the uniform
  rate (~2/16 here), the jammer-side mirror of Theorem 3. Scripted hoppers and the
  random barrage draw a fresh key every episode (common random numbers across
  strategies). **Exploitability** — the most any oracle candidate gains over the meta —
  is therefore a **lower bound** on the true exploitability, re-measured on held-out
  seeds to remove the best-of-noisy-candidates selection bias. In `exp28` (8 seeds,
  6 iterations, converged) it falls from **≥ 0.326** (held-out 0.37) at the oblivious
  seed populations to **0.000** (held-out 0.009), with the meta-Nash denial settling at
  **0.114** (held-out 0.126). The game value is pinned at the uniform rate from both
  sides: the random barrage gets **0.113** against the final meta hopper and an
  oblivious CSPRNG holds the final meta jammer to **0.128** (uniform ceiling
  `G* = 0.123`). The equilibrium jammer is **95% random barrage, 5% OTS knapsack**:
  every deterministic jammer, the pipeline included, is steerable by a reactive evader,
  so against a worst-case learned hopper the safe play is to give up on prediction.
  (Two earlier versions are retracted. The first used one noisy RL best response from a
  uniform start and called its gain "exploitability"; it was neither a bound nor
  reproducible. The second had no randomised jammer in its oracle and reported a
  meta-Nash denial of 0.074 with exploitability 0.001, *below* the barrage floor: that
  was an oracle gap — PSRO now finds the random barrage as the jammer best response at
  iteration 1 — not adaptive evasion beating Theorem 3.)

```bash
python -m experiments.exp28_psro_exploitability --n-iters 5   # exploitability certificate
python -m experiments.exp29_rl_jammer --n-seeds 12            # learned jammer vs the pipeline
python -m experiments.exp28_psro_exploitability --quick       # fast smoke run
```

```python
from fhew import ChannelSet, SensorModel
from fhew.allocator import EffectModel
from fhew.rl.psro import run_psro

ch, sensor, effect = ChannelSet.of_size(16), SensorModel(0.95, 0.01), EffectModel(ChannelSet.of_size(16))
res = run_psro(ch, sensor, effect, n_iters=5, include_unpredictable=False, progress=True)
print(res.exploitability)            # lower bound on exploitability per iteration
print(res.heldout_exploitability)    # the same, re-measured on held-out seeds
```

**See it in the dashboard.** The demo dashboard has a **The game** page that replays a
duel hop by hop (watch an oblivious LFSR get denied ~80% and a learned hopper escape to
~11%) next to the live exploitability certificate and the denial payoff game:

```bash
python -m dashboard.build          # records the Game block into data.js (~2 min; --no-game to skip)
# open dashboard/index.html  ->  the "The game" page (offline), or:
python -m dashboard.serve          # http://127.0.0.1:8050/#/game : live "New run" + "Step PSRO"
```

## Published RL frequency hoppers at their papers' parameters (`exp72`, `exp73`)

Recent anti-jamming FH work makes the hopper a reinforcement learner, and recent FH
*prediction* work makes the observer or jammer one. `fhew.rl.literature` and
`fhew.rl.lit_papers` re-implement these schemes from their papers, and `exp72` runs each
one **at its own paper's parameters and training budget**: channel count, state, action
set, reward, exploration schedule, network, episodes and jamming environment. The
docstrings quote the paper values and list every departure. A scheme is tested only
after it reproduces its paper's own metric (Part R). `exp73` is the companion
cross-test with every hopper on a common 16 channels.

| scheme (paper) | N | training budget (paper) | paper's metric: paper → ours (5 seeds) |
| --- | --- | --- | --- |
| WAH-DQN (Qi et al., IEEE TVT 2024) | 120 | 8000 nine-slot episodes, momentum SGD, batch 4000 every 40, ε 0.005 → 5e-5 | success ~0.80–0.90 → **0.954**; utility U ≈ 440 → 775 |
| WAH-QL (Qi et al. 2024) | 120 | 8000 episodes, α = γ = 0.5, Q(s, stay) = −H | success ~0.64 → **0.878** (ours is stronger than the paper's, see below) |
| HAQL / SARSA / ε-QL (Zhang et al., China Commun. 2026) | 60 | 20 000 iterations per decision, β = 4500, θ = 0.7, γ = 0.1 | runs at the optimum 0.97 / 0.80 / 0.82 → 0.85 / 0.97 / 0.99 (all within 0.3 % of the optimal EE; the ranking is not reproduced) |
| MA-DRQN (Cheng et al., IEEE OJ-COMS 2025) | 50 | 500 episodes, K = 20 AFS, 50 hops per slot, lr 1e-4, batch 8, pool 3000 | sweep jamming avoided (SINR 17.2 → 21.9 dB) → jammed hops **0.098 → 0.013** |
| DQN (Grekhov et al., arXiv 2026) | 16 | 1500 steps, 16-128-128-16, ε 0.9 → 0.05, target every 100 | cumulative success @200/600/1000/1400: 0.875/0.93/0.958/0.969 → 0.84/0.90/0.93/0.94 |
| Tsallis-INF (D-PACT-AFH env, arXiv 2026) | 12 | T = 10⁴, M = 1, occupancy 0.15, outage 3 dB | white-box hit rate 0.131 (EXP3) – 0.172 (LC-Tsallis) → **0.127**; goodput 2.34–3.23 → 2.42 Mbps |
| CGSP-DQN (Zhang, Wu, Hu, IEEE TVT 2026) | 10 | 100-hop episodes, lr 1e-4, batch 64, |D| = 1000, γ = 0.1, N_u = 1000 | throughput ~1.00 vs fixed jammers → **0.994** |
| SARSA + migration (Zhao et al., ICECE 2022) | 5 | r_com 100, r_hop 20, ε = 0.5, γ = 0.5, 50 iterations per retraining | good-quality rate 0.943–0.957 → **0.958** |
| RCL-DQN (Zhao et al., VTC2025-Fall) | 8 | α = 0.8, γ = 0.2, r_s 100, l_h 20, r₀ = 640 | no retraining when a past jamming recurs → 2.8 trainings for 3 patterns shown twice; good rate 0.97 on recurrence |
| DRLFHS sequence (Yang et al., IWSDA 2025) | 3 | q = 3, N = 16 | optimal FHS (Lempel bound) → H_a = 5 = bound |
| QFH radar (Ailiya et al., IEEE TVT 2022) | 600 | 500 pulse trains × 600 pulses, α = 0.001, γ = 0.9, ε = 0.1 | jammed / hops / interceptions per train ~31 / 59.5 / 12.5 → **29.7 / 59.6 / 12.3** |

Three results differ from their papers, and they are reported as measured rather than
tuned away. Our **WAH-QL** uses the paper's stated initialisation, Q(s, stay) = −H, and it
learns better than the paper's curves show (0.88 success, not ~0.64). It is therefore a
harder target for OTS, not an easier one. **HAQL**'s literal output rule (argmax Q under
a +5 "no worse" reward) cannot single out the optimum. Every learner reports the best
state it visited instead (the docstring explains why). All three then reach ≥ 99.7 % of
the optimal energy efficiency, but HAQL is not the best of the three as the paper's
Table 1 has it. **Grekhov**'s DQN sits about 3 points below the paper's curve. The paper
does not give a learning rate, batch size or γ, so those are assumed.
Block-shifted RL FH (Zhang & Wu, TVT 2023) and the waterfall DDQN have no open full
text. They stay in `exp73` with assumed parameters and are not part of the
paper-protocol table.


### Findings (`exp72`, 5 seeds per scheme, each scheme still learning while it is observed)

The sensor has the false-alarm load of a 16-channel `(P_d, P_fa) = (0.95, 0.01)` sensor at
every channel count (`P_fa = 0.16 / N`). A fixed per-channel `P_fa` would put ~6 false
detections in every slot at N = 600, which starves the count-based baselines of clean
slots. The ceiling is the **policy oracle**: it knows the learner's full internal state
and feedback, but not its key.

![exp72](docs/figures/exp72_rl_paper_protocol.png)

- **Passive prediction.** OTS is zero-shot and is within 0.03 of the policy oracle on
  WAH-DQN (0.87 / 0.89), HAQL (0.78 / 0.81), CGSP-DQN (0.92 / 0.95), RCL (0.96 / 1.00),
  the DRLFHS sequence (0.99 / 1.00) and the QFH radar (0.88 / 0.90). It beats the best
  competitor by +0.10 to +0.24 there (95 % CIs exclude 0). The competitors are PPM, CTW,
  Markov-1, frequency, and the DDPG predictor of Tuong et al. pretrained on the same scheme.
- **Where OTS is not ahead.** On **WAH-QL** (tabular, 9 × 240 states, a random restart
  every 9 slots), OTS gets 0.36 and PPM 0.46 (Δ −0.10 [−0.11, −0.09]). The oracle is
  0.89, but the policy is a lookup table whose states rarely recur in 2000 slots. On
  **MA-DRQN**, chaotic hopping inside a 20-channel set, every predictor sits near 1/20,
  and PPM is 0.03 above OTS. On **Tsallis-INF** every predictor is at the 0.16 level and
  the oracle is 0.19. On **Grekhov's DQN**, OTS leads (0.34 vs 0.29) but is far from the
  0.95 oracle: the greedy policy keeps changing as the Q-values move.
- **Closed loop** (3 tones per 16 channels; the scheme keeps learning and can react).
  OTS denies the most slots, or ties for the most, on every scheme but WAH-QL: WAH-DQN
  0.51 vs 0.26 (best competitor), HAQL 0.91 vs 0.72, Grekhov 0.51 vs 0.32, SARSA +
  migration 0.81 vs 0.30, radar 0.48 vs 0.35, DRLFHS 0.99 vs 0.82. It ties the Markov
  predictive jammer on RCL (0.76), Tsallis-INF (0.21) and MA-DRQN (0.46 vs 0.44), and
  CGSP-DQN is within the CI (0.36 vs 0.32). On WAH-QL nothing beats the random barrage
  (0.16). The surrogate black-box DQN jammer of Arif et al. never beats the Markov
  jammer except on the fixed DRLFHS sequence.
- **`exp73`** (all hoppers on 16 channels, quick run: 3 seeds, 30 % training budget) shows
  the same split. OTS is at the oracle on the WAH and HAQL families. Block-shifted RL,
  Tsallis-INF and the waterfall DDQN hold every predictor near the uniform level, and
  the closed loop denies them no more than the random barrage does.

```bash
python -m experiments.exp72_rl_paper_protocol --n-seeds 5 --jobs 4   # ~2.5 h on 4 cores
python -m experiments.exp72_rl_paper_protocol --papers grekhov_dqn zhao_rcl   # a subset
python -m experiments.exp73_rl_literature --quick                    # common-M cross-test
```

## Deep-learning components, active probing and emitter sorting (`exp30`–`exp34`)

The remaining DL/RL pieces the thesis names, built on one dependency-free numpy
autograd (`fhew/nn.py`; finite-difference checked) so the package still installs with
numpy + scipy alone. All are opt-in experiments (`--only exp30 ... exp34`).

- **Neural next-hop expert (§3.3 / §4.2, `exp30`).** `fhew.neural` gives a GRU
  (fallback), a causal Transformer and a Mamba-2-style selective state-space model one
  stateful interface, pretrains them across the adversary library with the sensor's
  `P_d` / `P_fa` randomised, and enters the result into the Fixed-Share mixture as
  **one more expert** (`NeuralPredictorHypothesis`, spec kind `"neural"`; the mixture
  is untouched). Opt in with `prediction_expert_specs(M, neural="mamba2")`. The
  held-out set is `lagged_fib`, the hidden-state `quadratic_cg_trunc` and `sine_map`,
  and no pretraining family may contain a held-out one as a parameter instance (a
  test pins this). Ablation: Mamba-2 has the lowest in-library log-loss (1.77 nats vs
  2.77 uniform), the GRU the lowest held-out log-loss (2.32) and is 9–17x faster per
  slot (0.06 ms). **Zero-shot the networks do not crack the held-out generators**:
  alone they score 0.19 on `lagged_fib`, 0.06 on `quadratic_cg_trunc` (chance) and
  0.39 on `sine_map`. In the light mixture the closed-loop duel and PSRO use, adding
  the network cuts log-loss by up to 1.3 nats/slot (arithmetic, logistic, sine map)
  and lifts top-1 modestly (logistic 0.39 -> 0.45, LFSR 0.80 -> 0.84); in the full
  proposed mixture it changes nothing beyond 0.03 nats, because rule search and the
  seed beam already cover those families. It cannot crack an LFSR on its own (0.18
  vs 1.00 for the algebraic expert) -- the answer to "why not just train a net?".
  (An earlier run reported the network predicting a held-out quadratic generator at
  1.00; that generator was one fixed 16-cycle, i.e. a pretraining `lookup_table`
  instance, so the number measured memorisation, not generalisation.)
- **Exact and learned allocators (§7.3, `exp31`).** `exact_dp` solves the
  threshold-aware allocation exactly on a power grid (multiple-choice knapsack with the
  tone cap); `MLPAllocator` is the small learned head (DP imitation, then trained
  directly on the effect model). The greedy knapsack averages **0.92** of the optimum
  (5th pct 0.76) at 0.05 ms; it leaves ~8% of expected denial unspent when the tone cap
  binds, because it funds a channel only to 1.3 tau. The MLP head averages **0.95**
  (0.996–1.0 on the predictives the system actually produces) at 0.3 ms vs 5 ms for the
  DP, with a worse tail on sharp predictions with ample budget.
- **Active probing (§8, `exp32`).** `fhew.probe` turns a brief denial burst on the
  predicted channel into a causal test of open-loop vs closed-loop (`AdaptivityTest`,
  composite reaction-strength prior, baseline hit rate calibrated on control slots)
  and decides when to probe from `V = q^b [I(A;O|x) + beta P(decide|x)] - lambda c`.
  Passive observation **never** decides (an un-jammed evader hops exactly like its
  base generator); on an LFSR the information-gain rule identifies the control loop
  0.97 / 1.00 (open / adaptive) with ~20 probe slots and spends **zero** probes on a
  CSPRNG, where always-probing wastes 48. A peaky Markov hopper stays hard for every
  policy (<= 0.27). The contextual bandit learns that probing pays only at high
  predictability (not at mid-uncertainty, as §8 guessed) but trails the analytic rule.
- **DQN and the hopper that refits when jammed (§11, `exp33`).** `fhew.rl.dqn` adds a
  DQN hopper (MLP Q-network, replay, double-DQN targets), a reactive variant that
  switches learning back on when its own denial climbs, and registry generators
  `rl_dqn_hopper` / `rl_ppo_hopper` / `rl_reactive_hopper`. Pretrained only on scripted
  jammers, the DQN escapes them best of all (denied 0.013 / 0.034), but a greedy
  Q-policy is deterministic, so the OTS pipeline learns it (0.257 against a 0.119
  CSPRNG floor); refitting cuts that to **0.172**, while stochastic PPO and EXP3 sit at
  the floor.
- **Layer-0 emitter sorting (§3.2, `exp34`).** `fhew.sorter` simulates moving,
  crossing and decoy emitters with bearing / power / RF-fingerprint detections, runs
  constant-velocity Kalman tracks, and associates detections with a graph-attention
  network over normalised innovations (baselines: tracker-only, hand-weighted
  tracker, Ward and DBSCAN clustering, and a classical track-oriented MHT). On
  interleaved, crossing and towed-decoy scenes the GAT sorter and the MHT both reach
  purity / completeness **1.00 / 1.00** with ~0 identity swaps. On the hard case — a
  decoy with a 2-sigma fingerprint gap — the **MHT is at least as good as the GAT**
  (0.99 / 0.99 vs 0.96 / 0.96, 2.6 vs 4.7 swaps) and degrades more gracefully as the
  fingerprints converge, so the learned sorter is not where the gain comes from; DBSCAN
  keeps completeness 1.00 but merges that decoy into the real emitter (purity 0.51).
  Sorting closes the `exp27` failure: hard false-ID of the real CSPRNG under an LFSR
  decoy drops from 0.77–1.00 (unsorted, persistence >= 0.7) to **0.00** with either
  the MHT or the GAT sorter.

```bash
python -m experiments.exp30_neural_expert      # pretrains 3 networks once (cached in results/models/)
python -m experiments.exp31_allocator_exact
python -m experiments.exp32_active_probing
python -m experiments.exp33_rl_adversaries
python -m experiments.exp34_emitter_sorting
python -m scripts.run_all --only exp30 exp31 exp32 exp33 exp34
```

## Inverse game: recover the adversary's latent utility from its play (`exp40`)

Identifying the *learning rule* says how the emitter updates; the inverse game recovers
*what it is optimising* (`fhew/inverse_game.py`). The emitter plays an entropy-regularised
best response to a latent utility weighting jam-avoidance, throughput / stickiness and a
reconnaissance preference; from its observed hops alone those weights are recovered, with
a finite-sample guarantee.

- **Convex recovery, consistent.** The quantal-response MLE is multinomial logistic
  regression in the weights (globally optimal); the recovery error falls like `1/sqrt(n)`
  in the number of observed slots.
- **Finite-sample guarantee (Proposition 6, `docs/theory.md`).** A Rademacher + McDiarmid
  bound certifies that a utility recovered from `n` slots predicts future play to within
  `2 R B / (tau sqrt(n)) + ...`; the held-out log-loss gap stays under the bound at every
  `n` in `exp40`, both shrinking like `1/sqrt(n)`.
- **Monotone inverse VI (SDP / LMI).** With a quadratic channel-interaction term the play
  solves a variational inequality whose operator must be monotone (`Q` PSD -- an LMI) for
  the inverse problem to be well-posed; `recover_monotone_ivi` solves the residual SDP by
  projected gradient onto the PSD cone (no external solver) and recovers a monotone game
  (eigmin `Q >= 0`) that reproduces held-out play to ~0.002.
- **Receding-horizon Tikhonov** tracks a *drifting* objective: when the adversary switches
  mid-engagement from jam-averse to sticky, the sliding-window estimator follows the change.
- **Identifiability note.** A feature constant across channels is a softmax constant and its
  weight is unrecoverable (the emitter uses a non-uniform reconnaissance prior); collinear
  features are jointly but not individually identified -- prediction is unaffected, which is
  why the guarantee is on held-out log-loss.

```bash
python -m experiments.exp40_inverse_game   # recovery consistency, Rademacher, drift, monotone IVI
```

## Learning-rule identification: put the learner in the bank (`exp39`)

The identification bank is extended from *oblivious* generators to *adaptive* emitters
by adding hypotheses over the emitter's **learning algorithm** -- EXP3, Exp3-IX,
epsilon-greedy Q-learning, Hedge and follower-avoid, each over a hyper-parameter grid
(`fhew/learners.py`). Each learner-hypothesis **replays the learner from the jammer's own
committed-power log** (information the jammer legitimately has), computes the reward the
emitter received through the shared effect model, and is scored by the *same*
detection-level likelihood as LFSR/LCG/Markov; the e-process then declares e.g. "EXP3
with eta ~ 0.3", with `H_0` still active. This answers "real adversaries adapt" directly:
one likelihood over oblivious *and* adaptive families.

- **It identifies the rule.** EXP3, Exp3-IX and Hedge are identified at 0.95-1.00 at a
  strong sensor; oblivious controls are never mislabeled as learners (LFSR/Markov 1.00 to
  their own family, CSPRNG 0.90 to *unknown*) -- adding learner hypotheses does not cost
  the none-of-the-above safety.
- **Identifiability = persistent excitation (Proposition 5, `docs/theory.md`).** Hedge's
  rate is recovered only when the jamming is persistently exciting: with a reactive
  jammer (excitation ~0.9) 0.40-0.80 of the time, with no jammer (excitation 0) **never**
  -- its weights cannot move without a non-zero loss, so the likelihood in eta is flat.
  The Fisher information of eta is `Var_{p_t}(cumulative loss)`, zero exactly on the
  unexcited slots. This gives the active probe (component 1) a sharper job than "reactive
  vs deterministic": **optimal input design for identification** -- maximise the loss
  spread the probe induces. (Gain-based EXP3 self-excites through its importance weights,
  so it is identified even without jamming -- shown as the contrast.)
- **Honest boundary.** Near-deterministic learners degrade like exact deterministic
  generators: epsilon-greedy Q-learning identifies perfectly at `P_d = 1` but cliffs to
  0 under a lossy sensor (the replay desyncs on missed hops), and follower-avoid is
  near-uniform and weakly separable from `H_0`.

```bash
python -m experiments.exp39_learner_identification   # confusion matrix, identifiability, robustness
```

## Theory, grounding, classical deinterleaving, scaling and statistics (`exp35`–`exp38`)

- **Theory** ([`docs/theory.md`](docs/theory.md); paper section "Theoretical
  Guarantees"; bounds in `fhew/theory.py`; checked per episode in `exp35` / `exp21`).
  *Proposition 1* — funding the ACI set denies the realised hop at rate
  `>= 1 - alpha - (alpha_1+gamma)/(gamma n) - mislabelled/n - infeasible/n` on the clean
  sub-stream, for every sequence; the transfer to the full stream needs erasures not to
  hide misses (stated explicitly). *Theorem 2* — the Fixed-Share tracking bound holds on
  the erasure stream for the delta-smoothed clean-slot log-loss plus a multi-detection
  penalty; the textbook bound on the true sequence is not licensed and fails on up to
  47 % of episodes, the corrected one on none. *Theorem 3* — against keyed
  counter-mode SHA-256 no jammer beats the uniform ceiling `G*` and no predictor beats
  `1/M` (PRF reduction), so barrage at `kappa -> 0` is optimal. *Proposition 4* — a
  change-of-measure identification converse with the sensor's Dobrushin coefficient
  `P_d - P_fa`; an oracle SPRT that knows the law needs 1.4–2.1x Lai's bound, the bank
  a further 6.6–8.6x to learn it online (this corrects an earlier "1.3–2.7x" claim).
  *Proposition 7* — the CDT knob `λ` (the knapsack's coverage-mass target) keeps the
  mean effect forgone on the clean sub-stream at or below `α + (1 - λ_1)/(ηT)` plus a
  *saturation term* that is zero whenever a safe band below `λ = 1` meets the target
  and otherwise reports the infeasibility; checked in exp35 panel D (holds on every
  duel; CSPRNG and evader targets correctly flagged as infeasible) and exp16 panel C
  (the loss-vs-tones frontier). Building the checks fixed three things: ACI now clips from above only, Fixed-Share
  scores experts by the forecast they reported, and the BM / LCG experts report a
  recovered prediction immediately.
- **Grounding** ([`docs/grounding.md`](docs/grounding.md); `fhew/grounding.py`;
  `data/rfuav_table4.csv`). Hop dwell, hop rate, hop-set size, hop-pattern period and
  capture SNR are now `calibrated:RFUAV` (37 controller models; M = 16 is the median
  non-overlapping hop-set size), `P_d` / `P_fa` are `derived:RFUAV` through an
  energy-detector ROC, and the rest stay `assumed`. The paper carries the provenance
  table.
- **Classical deinterleaver** (`MHTSorter` in `fhew/sorter.py`, `exp34`). A
  track-oriented multiple-hypothesis tracker over the same Kalman tracks, no learning:
  it matches the GAT sorter on the easy scenes and beats it on the close-fingerprint
  decoy (0.99 vs 0.96 purity / completeness), degrades more gracefully as decoy
  fingerprints converge, and on its own drives the exp27 decoy false-ID from 0.77–1.00
  to 0.00.
- **Scaling to M = 64 / 128** (`exp36`, 30 seeds, load-matched false alarms). What holds:
  deterministic families are identified with accuracy 1.00 and *faster* as M grows
  (4.5 -> 2.6 hops: more bits per hop) and predicted at >= 0.99; held-out lagged-Fibonacci
  stays at 0.99-1.00 and quadratic-CG (coefficients drawn per instance) at 0.87-1.00; ACI coverage stays at ~0.90; LFSR denial
  stays at 0.66-0.81; CSPRNG denial tracks Theorem 3's ceiling (0.181 / 0.047 / 0.019 vs
  0.188 / 0.047 / 0.023). What does not: first-order Markov hoppers, whose M x M law cannot
  be learned in 120 slots (identification 1.00 -> 0.63, prediction 0.28 -> 0.01 at M = 128),
  and at M = 128 the ungated bank names an algebraic family for 7 % of Markov emitters
  after a two-hop chance match. A 3-clean-hop evidence gate (`min_clean=3`) removes that
  (0.00) for ~1 extra hop of identification delay.
- **Full statistics** (`exp37`, `fhew/stats.py`). Every headline comparison is
  recomputed paired on identical episodes (>= 30 seeds), with bootstrap CIs, Wilcoxon
  p-values and Holm correction across the family. In the paper's settings the claims
  reproduce and survive correction: out-of-bank hard false-ID 0.000 vs 0.225 for the
  pairwise SPRT (CSPRNG: 0.000 vs 0.800), sensor-aware vs naive accuracy 0.978 vs 0.600
  at P_d = 0.5, held-out top-1 +0.22 over the identification-only bank, ACI coverage
  +0.23 over a fixed top-3, MHT sorting -1.00 on the decoy attack, reactive-refit DQN
  -0.08 denial, MLP head +0.028 optimality over greedy. Not significant after
  correction: in-bank accuracy vs the SPRT (tied), proposed vs PPM-C on held-out families
  (+0.014), and -- on the smaller four-family conference bank -- the bank-vs-SPRT safety
  gap (0.000 vs 0.033): its size depends on how many algebraic families the closed-set
  test can wrongly name.
- **Sensitivity** (`exp38`). ACI coverage tracks 1 - alpha for every gamma in
  [0.005, 0.1] (Proposition 1's bound holds in every cell; within 0.05 of target
  everywhere, and small gamma over-covers at alpha <= 0.1 -- slow adaptation away from
  the initial level -- as its 1/(gamma n) term allows). Any nonzero Fixed-Share share
  recovers after a switch equally (0.34 top-1 post-switch for shares 0.005-0.2; 0.06
  with none). An H_0 prior mass at or above the default 0.2 keeps out-of-bank hard
  false-ID at 0.000; below it the rate rises to 0.02-0.03; raising it trades hops
  (22 -> 27) for more "unknown" answers.
- **Label noise in the calibration label** (`exp38` panel D). A clean slot's single
  detection is a false alarm with probability eps = 0.008 / 0.07 / 0.35 (strong /
  typical / contested). Plain observed-label ACI must then cover random false alarms
  too, so on the contested sensor its set holds **10.0 tones on an LFSR** the predictor
  pins down (true coverage 1.00). The opt-in sensor-aware debiased update
  (`ConformalChannelPredictor(label_noise="auto")`, `docs/theory.md` Remark 1) cuts that
  to **3.9 tones** at the same true coverage (lagged-Fib 10.7 -> 6.0 at 0.97; typical
  LFSR 1.43 -> 1.25; Markov and CSPRNG unchanged). It trusts `P_d`/`P_fa`, so the
  distribution-free plain update stays the default.

```bash
python -m experiments.exp35_theory_checks       # Propositions 1-3 and 7, episode by episode
python -m experiments.exp21_identification_converse
python -m experiments.exp36_scaling             # M = 16 / 64 / 128
python -m experiments.exp37_headline_statistics # paired tests + Holm on every headline
python -m experiments.exp38_sensitivity         # alpha, gamma, Fixed-Share share, H_0 prior
python -m scripts.grounding_table               # regenerate the provenance table
```

## Online calibrators, batch vs online risk control, and look-through (`exp41`)

The spec names baselines for both online calibrators; `fhew/online_conformal.py`
implements them behind one interface and `exp41` compares them (10 seeds, `M = 16`,
strong sensor, every calibrator fed the *same* predictive trace and the same clean
observed labels).

Figure and method details: `docs/methodology_and_results.md` §5.21.

- **Set calibrators under shift (target 90 %).** On a stationary Markov hopper every
  calibrated rule lands near target (ACI 0.91, DtACI 0.92, SAOCP-style 0.89; split CP
  0.95) with ~10 channels per set, and the uncalibrated plug-in set over-covers (0.96)
  with ~13. Across a hard LFSR → CSPRNG → LFSR switch, **split conformal collapses**
  (worst 50-slot coverage 0.06: it froze an LFSR-sized threshold), plain ACI dips to
  0.68, and the strongly adaptive rules hold **0.80 (DtACI) / 0.83 (SAOCP-style)** at
  the same mean set size. Selectable in the jammer via
  `OTSJammer(plan="conformal", set_calibrator="dtaci"|"saocp")`.
- **Online CDT vs batch CRC on `λ` (target `α = 0.5`).** Batch conformal risk control
  freezes `λ̂` from the first 100 clean labels. On a stationary Markov hopper it is
  valid but conservative (loss 0.33 with 3.8 tones, because its window includes the
  predictor's learning phase) while CDT sits on target (0.50) with 2.1 tones. After an
  LFSR → Markov switch the frozen `λ̂ = 0` misses on every seed (0.74) while CDT
  re-targets (0.52); after Markov → LFSR both are fine on loss but CRC keeps 3.1 tones
  where CDT drops to 1.1.
- **Look-through (self-blanking).** A jammer cannot hear the channels it jams, so a
  clean label is censored exactly when the jam was on target. Calibrating on every
  clean slot (naive) makes CDT *believe* a loss of 0.42 on an LFSR whose true loss is
  0.08, and it doubles its spend (2.1 tones vs 1.0 unblanked); calibrating only on
  silent look-through slots (1 in 5) is unbiased (believed 0.10) and spends 1.2.
  Telling the predictor which channels were blanked (`Observation.blanked`) matters
  too: a blanking-unaware predictor spends 2.8. On a Markov hopper the budget binds
  either way, but the naive belief is still badly biased (0.87 vs a true 0.57).

```bash
python -m experiments.exp41_online_conformal          # ~4 min
```

## Censoring-as-measurement, the observability floor, and tone spend (`exp68`-`exp70`)

A jammer cannot hear the channels it jams, so the clean label is censored **exactly when
the jam was on target** (missing-not-at-random). `fhew/cam.py` replaces the clean-slot
label with a *measurement* of the conformal miss bit through the known sensor on every
slot, `ê = Σ_{j∉S} (D_j − P_fa)/Δ`, which is unbiased whatever the emitter does, and
feeds it to ACI (`OTSJammer(cam=CaMCalibrator(...))`, `run_duel(calibrate_on="cam")`).
`fhew/selfint.py` replaces binary blanking with a power- and channel-separation-dependent
sensor (isolation, adjacent-channel rejection, desensitisation, false-alarm rise).
Theory: `docs/theory.md`, Propositions 10, 14 and Theorems 11-13. Figures and numbers below
are 10 seeds, `M = 16`, target 90 %, fully funded tones (`exp70`: 10 seeds; `exp69`: 6
seeds, `M = 32`).

- **Full-stream coverage under self-blanking (`exp68` A).** The naive calibrator
  (clean slots only) saturates at the whole band (15.7-16 tones) on every hopper. CaM
  hits target on the full stream at the typical sensor (0.8, 0.02): LFSR 0.993 with
  2.6 tones (no-blanking ideal: 1.3), Markov 0.905, CSPRNG 0.902, reactive LFSR 0.891.
  Look-through 1-in-5 also controls coverage but loses the 20 % of slots it listens
  on (denial 0.72-0.80). The anytime-valid confidence sequence was never violated (0
  of 120 runs).
- **Observability floor (`exp68` B).** Monte Carlo matches the closed forms: CaM
  equals the HCR floor on hit slots and is within 2x on miss slots; Fisher efficiency
  0.6-0.96 across coverage rates. Every bound scales as `1/(P_d − P_fa)²`.
- **Partial desensitisation buys observability (`exp68` C).** With 20 dB own-channel
  isolation, using the partial evidence on transmit channels drops the worst-case
  measurement variance from 0.67 to 0.20 and the LFSR spend from 1.7 to 1.0 tones.
  Unmodelled receiver memory (recovery `ρ ≥ 0.6`) breaks the guarantee (CSPRNG coverage
  0.74 at `ρ = 0.6`). This is a stress test, not a supported regime.
- **Tone-spend converse (`exp69`).** On hoppers that are uniform on `L` of 32 channels,
  the oracle + ACI spends 1.63-1.69x the Theorem 13 floor (the predicted constant is
  1.76). The training-free OTS predictor spends 2.0-2.6x, and 6.3x on a hopper that
  switches its entropy budget.
- **Robust risk control (`exp70`).** With the true sensor anywhere in the box
  `P_d ∈ [0.7, 0.9]`, `P_fa ∈ [0.015, 0.025]`, the corner design holds 0.90-0.93
  coverage on Markov/CSPRNG while the nominal design drops to 0.87 at the worst corner
  and to 0.82 outside the box (CS violated in 10-70 % of runs). The price is set by
  `P_fa`, not by `P_d`. Widening the box by ±0.2 in `P_d` costs the LFSR 2.2 → 2.7 tones;
  widening it by ±0.01 in `P_fa` costs 2.2 → 8.2, because false-alarm error is
  multiplied by the number of observable channels. A CFAR detector is what makes
  robust control cheap.

```bash
python -m experiments.exp68_cam            # ~35 min
python -m experiments.exp69_tone_spend     # ~10 min
python -m experiments.exp70_robust_risk    # ~25 min
```

## CaM with real hop sequences and real detectors, self-blanking emulated (`exp74`)

**The hop sequences and the detections are real; the self-blanking is emulated.** No dataset
has a jammer in it, so on each slot the detections on the channels the jammer funds are
removed in software from the recording's detection mask (binary blanking). The jammer never
transmitted during any recording, so what its own transmission does to its receiver comes
from the blanking model, not from the air.

**Design.**

- **Emitters** (`fhew/replay.py`, `TapeEmitter`): recovered hop sequences, replayed slot
  for slot. Tampere DJI, constant step (8 links, 48-72 hops). Tampere DJI Mavic Pro, sweep
  (200 hops). RFUAV DJI, changing tables (5 records). RFUAV Futaba, an exact affine map
  (4 records). BLE CSA#2, keyed, as the CSPRNG-like control (12 recorded InSecTT
  connections). A replay does not react to the
  jam, so the adaptive case stays with `exp68`'s simulated reactive LFSR.
- **Detections**: each recording's own per-slot mask: the `exp44` front end for RFUAV at
  its three noise conditions, `fhew/recordings.py` for Tampere. `RecordedReceiver` applies
  the blanking. **The BLE rows' detector is mostly simulated.** Their hops are the 12 CSA#2
  connections of the InSecTT capture (Zenodo 7152044, first 400 events each), rebuilt from
  the channel-22 sightings as in exp50. The sniffer listened only on channel 22, so that
  column of the mask is the sniffer's and the other 36 are simulated at each connection's
  measured rates (`P_d` 0.89-1.00, strays near zero). Only 13-47 of each link's 400 hops land
  on channel 22.
- **Sensor parameters are estimated.** The first quarter of each recording (at least 12
  slots) is held out and never jammed. `P_d` and `P_fa` are measured there against the
  reference. CaM runs three ways: *nominal* (that point estimate), *robust* (the
  Proposition 14 box from two Clopper-Pearson intervals at 97.5 %, with the
  least-favourable-corner design), and *oracle* (the rates measured on the engagement
  stretch itself).
- **Arms**: ideal (no blanking, clean labels), naive, look-through 1/5, IPW (each clean
  label weighted by one over the running share of clean slots: the missing-at-random
  correction, `OTSJammer._ipw_step`), CaM nominal, CaM robust, CaM oracle.
- **Seeds**: the jammer has no internal randomisation, so each of the 30 seeds per link is
  a start offset: the engagement stretch is rotated cyclically, with one splice per run.
  For BLE the seed also redraws the simulated detections. That gives 10,080 runs. The BLE
  family was rerun on the recorded connections after the first full run, which had used a
  generated CSA#2 control; the other families were not rerun.
- **Statistics**: per link, then the mean over links with a 95 % bootstrap CI. Paired
  Wilcoxon tests against CaM robust use the 18 recorded links, with each RFUAV link's three
  conditions averaged so the link counts once. Holm adjusts over all 30 tests
  (`fhew/stats.py`). Denial was added to the tested family after the run: look-through's
  coverage counts its silent slots, and denial charges for them.
- **Assumption A1** is checked per link: lag-1 autocorrelation of misses and of the
  false-alarm count, same-channel false-alarm persistence (1 under A1), and the share of
  false alarms next to the hop.

**Results** (18 recorded links pooled, mean [95 % bootstrap CI]; full tables, per link, in
[`docs/cam_real/exp74_results.md`](docs/cam_real/exp74_results.md)).

| Arm | In-band coverage | Full-stream denial | Tones / channels | In-band bound violated (runs) |
| --- | --- | --- | --- | --- |
| ideal (no blanking) | 0.966 [0.952, 0.977] | 0.926 [0.888, 0.959] | 0.14 [0.09, 0.20] | -- |
| naive | 0.976 [0.966, 0.985] | 0.934 [0.907, 0.957] | 0.86 [0.81, 0.92] | -- |
| look-through 1/5 | 0.958 [0.946, 0.969] | 0.730 [0.700, 0.756] | 0.33 [0.23, 0.43] | -- |
| IPW | 0.993 [0.993, 0.994] | 0.952 [0.920, 0.980] | 0.97 [0.97, 0.98] | -- |
| CaM nominal | 0.916 [0.895, 0.936] | 0.880 [0.836, 0.919] | 0.46 [0.38, 0.54] | 167 / 1,440 |
| CaM robust | 0.933 [0.918, 0.946] | 0.895 [0.855, 0.931] | 0.54 [0.45, 0.63] | 7 / 1,440 |
| CaM oracle | 0.926 [0.909, 0.942] | 0.890 [0.847, 0.927] | 0.48 [0.39, 0.57] | 78 / 1,440 |

The violation counts cover all five families, BLE included (1,440 runs per arm); the other columns pool the 18 recorded links only.

- **On real detectors the nominal design fails; the robust design holds on all but one unit.** CaM nominal's
  anytime bound on the in-band miss rate was violated in 167 of 1,440 runs: 133 of 450 on
  RFUAV DJI and 34 of 360 on Futaba. CaM robust's was violated in 7 of 1,440 (7 of 450 on
  RFUAV DJI, inside the bound's 5 % level; none elsewhere). The nominal design covers less
  than the robust one (in-band coverage −0.017 [−0.027, −0.008], Holm p = 0.008) and
  spends fewer tones (−0.084 of the band, Holm p = 0.0002). The largest nominal failures
  trace to the estimate. The held-out `P_fa` was above the engagement stretch's on DJI MINI3
  noisy (0.021 vs 0.011: 30 of 30 runs) and Futaba T10J captured (0.049 vs 0.028: 20 of
  30). `P_d` drifted down on Futaba T16IZ very_noisy (0.99 held out vs 0.56: 14 of 30).
  On DJI MINI4 PRO (88 of 90) the cause is the unlabelled hops of the next point. As Proposition 14
  says, a false-alarm error is multiplied by the number of observable channels.
- **The oracle failed too, and the follow-up found why.** CaM oracle violated the bound
  in 78 of 450 RFUAV DJI runs, 30 of 30 on MINI4 PRO captured. On DJI MINI3, MINI4 PRO and
  Futaba T14SG, the slots the reference leaves empty are not empty: the detector fires on
  0.5-2.9 channels per such slot, probably hops the reference did not label. Counted as
  false alarms, they raise the oracle's `P_fa` (MINI4 PRO captured: 0.021 over all slots,
  0.0003 on in-band slots), and CaM then under-counts misses. A follow-up run, with its
  prediction written first, measured `P_fa` on in-band slots only. RFUAV DJI violations fell
  from 78 to 8 of 450 (MINI4 PRO captured: 30 to 0 of 30), and Futaba had 0 of 360. The
  robust design is protected against this by construction: it centres at the box's lower
  `P_fa`.
- **Expected failure modes, as they came out.** (1) *Few hops*: the Tampere links have
  36-54 engagement slots, so the `P_d` box reaches down to 0.69-0.78. Detection there is
  clean, so this cost tones (0.40 → 0.46 of the band), not coverage. With under 70 slots,
  the worst 50-slot window is the whole stream. (2) *`P_fa` far from 0.01*: Futaba T10J
  captured (held-out `P_fa` 0.049) pays 0.79 of the band robust against 0.40 nominal.
  Futaba very_noisy robust spends 0.87. (3) *The keyed link* (12 recorded CSA#2 connections):
  coverage holds (CaM robust 0.910 [0.908, 0.912], nominal 0.904; no bound violation in 360
  runs per CaM arm). The spend is correct only on the two full 37-channel maps: CaM funds
  33.7 channels, the ideal arm 33.4-33.6. On the eight 10-channel maps CaM funds 22-24 of the
  37 channels, about twice the ideal arm's 10.5-11. Our reading, not measured separately: a
  blanked jammer never hears the hops it covers, so its predictor learns slowly which
  channels the map leaves out. That is a cost of blanking on the predictor, not on the
  calibrator. Naive and IPW fund 0.99 of the band.
- **Failure modes that were not on the list.** (4) *Out-of-band hops*: up to 22 % of the
  RFUAV DJI slots have no in-band reference. CaM reads such a slot as covered (`fhew/replay.py`;
  Proposition 10 with one more unobservable state). Full-stream denial on RFUAV DJI is
  therefore 0.77-0.80 for CaM robust, and its bound on the *full-stream* miss rate was violated
  in 266 of 450 runs, as predicted before the run. The predicted in-band coverage
  `1 − α/(1 − π)` was within 0.03 of CaM robust on 9 of the 15 RFUAV DJI units. The misses
  go both ways: AVATA2 came out above it by up to 0.043 (unlabelled hops make CaM
  over-count), and MINI4 PRO very_noisy fell below it by 0.110. (5) *Detector drift
  inside a recording*: the held-out box missed the engagement-stretch rates on 8 of 39 units
  (all RFUAV). In the bundled T16IZ record the `noisy` and `very_noisy` masks are identical
  for the first 50 slots. On those 8 units the robust design's in-band bound was violated in
  1 of 240 runs (MINI3 noisy). That is an empirical result: Proposition 14 promises nothing
  once the truth is outside the box. (6) *Correlated misses*: the miss lag-1 autocorrelation reaches
  0.24-0.38 on DJI MINI4 PRO (noisy and very_noisy; captured has only 3 misses) and
  0.44-0.66 on Futaba T16IZ, whose drift shows up as correlation. exp64's Gilbert-Elliott
  sensor gives 0.21, and the simulated (independent) BLE detector gives −0.04 to 0.08.
  DJI MINI3's false alarms persist on the same channel: 11× and 28× the rate under A1, where
  the BLE detector's sampling noise reaches 2.9×. MINI4 PRO very_noisy (P_d 0.51, lag-1 0.24) is the one unit where even the
  robust design fails: 5 of 30 runs, in-band coverage 0.77 (7 of 30 for the follow-up's
  in-band-`P_fa` oracle).
- **What each baseline costs.** Ideal (which no blanked jammer can run) covers 0.033 more
  than CaM robust with 0.41 less of the band. Look-through covers 0.025 more with 0.22 less
  of the band, but denies 0.166 less, because it is silent on a fifth of the slots. Naive and
  IPW cover more only by funding nearly every channel (0.86 and 0.97 of the band). Our
  reading of IPW (not measured separately): under blanking almost every clean label is a
  miss, because a covered hop is never heard, so dividing by the overall share of clean slots
  books a miss rate near 1 and ACI funds the whole band. Every difference against CaM robust is significant
  after Holm (largest adjusted p = 0.034, CaM oracle's coverage).

Not claimed: the self-blanking is modelled, not measured; a replay is non-reactive; the BLE
rows' detector is simulated except on channel 22; 18 recorded links from two datasets are not
a population of radios; and the follow-up was designed after the first run had shown the
oracle failure.

```bash
python -m experiments.exp74_cam_real                  # ~70 min on 4 cores
python -m experiments.exp74_cam_real --followup       # ~6 min: the in-band P_fa follow-up
# BLE on the recorded InSecTT connections (zip from Zenodo record 7152044), merged in place
python -m experiments.exp74_cam_real --merge-ble --ble-data InSecTT_BLE_Channel_Sniff_Dataset-v1.1.1.zip
python -m experiments.exp74_cam_real --plot-only --report docs/cam_real/exp74_results.md
```

The run's JSON (every run, the follow-up included) is committed as
`docs/cam_real/exp74_cam_real.json.gz`. Unzip it to `results/exp74_cam_real.json` to redraw
the figure and tables without re-running.

## Does differential privacy protect an adaptive hopper? (`exp42`, a negative result)

`exp39` shows that an adaptive hopper is identifiable once the jammer excites it. The
obvious defence is to make the hopper differentially private in the feedback it learns
from. `fhew/private_learners.py` adds private Hedge, EXP3 and Exp3-IX: every sensed loss
entry passes through the Laplace mechanism before the learner sees it, so the hopper's
whole channel sequence is `eps`-DP in any single jam (Proposition 8 (a) in
[`docs/theory.md`](docs/theory.md)). The jammer is the strongest we can build. It knows
the mechanism (Kerckhoffs) and tracks the hopper's unknown noise with a Gaussian filter,
inside the same bank and under the same likelihood. `exp42` uses 20 seeds, `M = 16`, a
strong sensor and Hedge at `eta = 0.15`.

Figure and method details: `docs/methodology_and_results.md` §5.22.

- **Privacy does not hide the learner.** The exp39 bank has no private hypotheses, and
  it loses the rule as `eps` falls (1.00 → 0.70 → 0 → 0 at `eps = 10 / 3 / 1 / 0.3`).
  The privacy-aware bank recovers the rule at every `eps` (0.95–1.00) and recovers `eps`
  itself (0.95 at `eps = 1`, 1.00 at `eps = 0.3`). Its forecast gets *better* as the
  hopper gets more private: 0.09 nats/slot over uniform against the non-private hopper,
  1.10 against `eps = 0.3` (top-3 hit rate 0.32 → 0.77).
- **Strong privacy is worse than not learning.** With 4 of 16 channels interfered, the
  success rate against the follower jammer is 0.63 for uniform hopping and 0.74 for plain
  Hedge. Private Hedge gets 0.74 / 0.72 / 0.63 / 0.22 at `eps = 10 / 3 / 1 / 0.3`; at
  `eps = 0.3` the follower denies 76 % of slots. Plain Hedge already has some privacy
  from re-drawing its channel every slot, but over 200 slots it is weak (`eps ≈ 3` at
  `eta = 0.02`).
- **Why.** DP protects the *losses*, and the jammer already knows them: they are its own
  power plus the interference it senses. Without jamming the rate is confounded with
  `eps` (the law depends only on `eta / eps`, exactly, Prop. 8 (b)), and excitation
  breaks the tie. A jam can raise the chance of leaving the current channel by at most
  `e^eps`; that cap holds but is loose. The real damage is that input-perturbation noise
  is never re-drawn, so it accumulates into a random walk. The private hopper becomes a
  *sticky* perturbed leader: it stays put on 82 % of slots at `eps = 0.3`, against 8 %
  for non-private Hedge. That is exactly what a follower jammer exploits.

```bash
python -m experiments.exp42_private_hopper            # ~10 min; --quick for 8 seeds
```

## Propose → Verify → Mix: a neural program synthesiser for the hopper (`exp43`)

The enumeration / Berlekamp-Massey / rule-search experts crack *small* program spaces. An
`L`-bit LFSR is one of `2^L` programs (`L = 32` → 4.3×10⁹), far beyond the ~1.4×10⁵ rules
`RuleSearchHypothesis` enumerates. `fhew/pvm/` adds the learned route the journal asks for:

1. **Propose** — a seq2seq Transformer (`fhew/pvm/propose.py`, needs `torch`) reads the
   per-slot detection masks and writes a candidate program in a small grammar
   (`fhew/pvm/dsl.py`): recurrence coefficients, LFSR taps, or LCG parameters.
2. **Verify** — the exact sensor-aware likelihood (`fhew/pvm/verify.py`) seeds the
   candidate from the longest clean run, rolls it forward across gaps, and admits it only
   if it beats uniform by a margin and predicts the post-seed clean channels. This is the
   guarantee (Proposition 9, `docs/theory.md`): a checked program predicts its generator at
   top-1 = 1, and the false-accept rate on a structure-free stream is ~0.
3. **Mix** — survivors become point-mass `ProgramHypothesis` experts in Fixed-Share, so a
   discovered program competes under the same `log N` regret bound as the hand-built bank.

The proposer is trained the way the checker demands: **supervised** first, then
**REINFORCE** on the checked log-likelihood. RL is genuinely needed — the grammar is
redundant (distinct token sequences roll out the same channels) and the checker is
non-differentiable — so the reward is defined on *behaviour*, not tokens.

- **Why RL, not teacher forcing.** On held-out streams greedy *exact-token* match is **0%**
  while the *behavioural* accept rate (the checker accepts a sampled program) is **30%**:
  the model writes correct-but-differently-spelled programs. REINFORCE on the checked
  reward lifts the sampled reward over its run and the held-out behavioural accept to 32 %.
- **The checker is a free precision guarantee.** 0 false-accepts across 800 checks on
  CSPRNG streams (trained *and* random proposer); a verified program mixed in lifts
  next-hop top-1 to **1.00** from the universal predictor's 0.55–0.90 on arithmetic,
  lagged-Fibonacci, order-3 linear and bilinear recurrences, and leaves CSPRNG untouched.
- **Honest scaling caveat.** At `M = 16` the recurrence space is small enough that random
  proposal + the exact checker matches the CPU-trained proposer, and the universal
  predictor already covers these families. The learned proposer's advantage is for the
  large spaces above; reaching it needs larger-scale training (run it yourself — the
  implementation is complete and `exp43` trains a small model end-to-end in ~10 min CPU).

```bash
pip install torch
python -m experiments.exp43_propose_verify_mix          # ~10 min CPU; --quick for a smoke run
```

## Real data (`exp44`-`exp54`, `exp74`)

Five sessions tested OTS on recorded hopping links, each on its own branch; they are
merged here and renumbered so that every experiment has its own number. The consolidated
write-up is `docs/reports/OTS_real_data_results.docx`, with every number in
`docs/reports/OTS_real_data_results.xlsx`.

| Exp | Dataset | What is tested | Module | Data in the repo | Was |
| --- | --- | --- | --- | --- | --- |
| `exp44` | RFUAV (Hugging Face `kitofrank/RFUAV`), 16 drone controllers | IQ front end, next-hop vs baselines, identification, switch tracking, conformal, six literature predictors | `exp44_rfuav` | `data/rfuav_hops/` | `exp44`, `inspiring-feynman-bsrjoy` |
| `exp45` | RFUAV, DJI Mavic 3 Pro | next hop and 25 ms occupancy on 1,973 hops | `exp45_real_mavic3pro` | `data/rfuav_mavic3pro_hops.csv` | `exp44`, `busy-gates-o4uzw2` |
| `exp46` | DroneRFa, DJI Phantom 3 | the same, inferred hop rule | `exp46_real_phantom3` | `data/dronerfa_phantom3_hops.csv` | `exp45`, `busy-gates-o4uzw2` |
| `exp47` | Tampere (Zenodo 4264467), ten drones, 12 hopping links | next hop, conformal, bank, loss sweep | `exp47_tampere_recordings` | `data/tampere/hops/` | `exp44`, `elegant-volta-hzu7b2` |
| `exp48` | simulated hoppers of the recorded kinds | lock and claims with the sweep / cycle experts | `exp48_recorded_like_hoppers` | none | `exp45`, `elegant-volta-hzu7b2` |
| `exp49` | Tampere | the six literature predictors | `exp49_tampere_literature` | `data/tampere/hops/` | `exp46`, `elegant-volta-hzu7b2` |
| `exp50` | InSecTT BLE channel sniff (Zenodo), 18 connections | rebuilt CSA#1 / CSA#2 hop sequences | `exp50_ble_insectt` | archive needed (`--data`) | `exp28`, `vibrant-dirac-22pndv-qnhnkp` |
| `exp51` | LOG-a-TEC 6TiSCH traces (Zenodo 7468518) | real TSCH hopping, network and per node, literature panel | `exp51_tsch_logatec` | archive needed (`--data`) | `exp29`, `vibrant-dirac-22pndv-qnhnkp` |
| `exp52` | LOG-a-TEC | Fixed-Share share rate between switch recovery and silence | `exp52_share_rate` | archive needed (`--data`) | `exp30`, `vibrant-dirac-22pndv-qnhnkp` |
| `exp53` | LoED, LoRaWAN at the Edge (Zenodo 4121430), 40 devices | real uplink channel choice with real misses; LoRaMac-node rule recovery; literature panel | `exp53_lorawan_loed` | archive needed (`--data`) | new, `clever-volta-3wv11t` |
| `exp54` | Rusins wearable Bluetooth (Data 2024), 113 piconets | classic-Bluetooth hops, every hop observed; hop-kernel check; literature panel | `exp54_bluetooth_rusins` | decoded bursts needed (`--data`); addresses in `data/rusins_devices.json` | new, `clever-volta-3wv11t` |
| `exp74` | RFUAV and Tampere (bundled), plus 12 InSecTT CSA#2 connections (Zenodo) | CaM under self-blanking emulated on the recorded detections; Proposition 14 on estimated sensor rates | `exp74_cam_real` | `data/rfuav_hops/`, `data/tampere/hops/`; InSecTT archive for BLE (`--ble-data`) | new |

The Word reports those sessions wrote (`docs/OTS_full_results.docx`,
`docs/OTS_drone_results.docx`, `docs/Tampere_drone_dataset.docx`,
`docs/reports/FHBP_results_report.docx`) use the old numbers in the last column.
Their numbers, and those in the per-experiment sections below, were measured on each branch's
own code. The consolidated report re-ran every experiment on the merged code, which has the
Tampere branch's sweep and cycle experts and the DroneRFa branch's expert configuration. On
RFUAV the merged code raised OTS's mean from-cold top-1 from 0.90 to 0.92 as captured and from
0.77 to 0.81 very noisy (which change accounts for this was not separated).

Rebuild the consolidated report and workbook from `results/*.json` (Node with the `docx`
package for the `.docx`):

```bash
python -m scripts.real_data_report
```

## Real LoRaWAN and classic Bluetooth: LoED (`exp53`) and Rusins (`exp54`)

Both use hops a receiver actually logged, and both check the hop rule against the standard.

| Data | Streams | OTS | Best training-free | Best trained network | Known rule | Chance |
| --- | --- | --- | --- | --- | --- | --- |
| LoED LoRaWAN, all devices (exp53) | 40 | 0.40 | 0.38 (PPM-C) | 0.42 (CNN-LSTM, literature panel) | 1.00 on the 15 LoRaMac-node devices | 0.17 |
| LoED LoRaWAN, 8 channels | 32 | 0.41 | 0.39 (PPM-C) | 0.45 (CNN-LSTM) | 1.00 | 0.125 |
| LoED LoRaWAN, 3 channels | 8 | 0.36 | 0.36 (PPM-C) | 0.34 (TCN-GRU) | 1.00 (one device) | 0.33 |
| Rusins classic Bluetooth (exp54) | 100 | 0.24 | 0.13 (PPM-C) | 0.09 (TCN, literature panel) | 0.93 | 0.016 |

Top-1 over the second half of each window (400 frame counters for LoED, 800 slots for Rusins).
The trained networks are from each experiment's literature panel (12 LoED devices, 9 Bluetooth
segments; trained on the first half, scored on the second), so they are not on exactly the same
hops. "Known rule" re-implements the standard: LoRaMac-node's `rand1() % n` with its 32-bit state
found by exhaustive search from 40 heard uplinks; the BR/EDR hop kernel with the master's address
and its 27-bit clock found by search. The bank wrongly names a family in 5.5% of LoED windows and in
291 of 292 Bluetooth windows (see `docs/CHANGELOG.md`).

```bash
pip install .[realdata]                                     # pandas, numba
python -m experiments.exp53_lorawan_loed --data LoED_LoRaWAN_at_edge_dataset.zip --literature
python -m experiments.exp54_bluetooth_rusins --data _decoded_data --literature
```

## Improving the results, honestly (`exp55`, and the abstention fix)

The low prediction scores on exp53/exp54 are a property of the emitters, not of OTS: these are
keyed pseudo-random hoppers, and without the key most hops are unpredictable. Three follow-ups
(see `docs/CHANGELOG.md` for the numbers):

1. **The bank no longer over-declares.** The identification bank used to name a generator family
   on 291/292 Bluetooth windows and 156/200 LoRaWAN windows -- for hoppers it has no expert for.
   The flexible `chaos` and `markov` experts were fitting incidental low-order structure (a PRNG's
   short-period low bits, Bluetooth AFH's same-channel repeats) and being crowned by the posterior.
   They are now treated as part of the none-of-the-above floor, not as declarable answers
   (`floor_families`), so the bank declares a family only when an exact-recovery expert genuinely
   matches: exp54 now abstains on 290/292 windows, exp53 on 189/200. Prediction is unchanged, and
   every simulated-identification result is unchanged (the gate defaults off).

2. **Protocol experts, proven not to be leakage (`exp55`).** A protocol expert gets a published
   standard's hop *algorithm* and recovers its hidden state by search -- never the answer. The
   leave-one-protocol-out test runs the predictor with and without it: with the expert, LoRaWAN
   reaches 1.00 and Bluetooth up to 1.00 where the rule is recovered; without it, prediction falls
   back to the rule-blind number (0.44 / 0.26) and the protocol-free bank abstains (15/15, 20/20).
   The protocol score is therefore an oracle, reported separately, never OTS's own number.

   ```bash
   python -m experiments.exp55_leave_one_protocol_out --rusins-dir <decoded folder>
   ```

3. **The universal predictor is already near its ceiling.** Sharpening the context expert does not
   help (second-half top-1 stays ~0.40 on the LoRaMac-node devices across orders 4-8); the gap to
   the n-gram ceiling (0.55) is training data, not the model -- a 400-uplink cold-start window
   cannot fill an order-2 context. Longer windows recover part of it (0.46 -> 0.50), a data effect.

## Real radios: OTS on the RFUAV recordings (`exp44`)

Every other experiment draws its hop sequence from `fhew.generators`. `exp44` runs OTS on
over-the-air recordings instead: the raw IQ of RFUAV ([Shi et al., arXiv:2503.09033](https://arxiv.org/abs/2503.09033);
[data](https://huggingface.co/datasets/kitofrank/RFUAV), Apache-2.0), 100 MS/s from a
USRP X310 at close range.

**From IQ to observations** (`fhew/iq.py`). Averaged STFT, then bursts above a per-bin
noise floor, then the hopping emitter's bursts (many look-alikes moving in frequency on a
regular clock, which leaves out video links and Wi-Fi and keeps both antennas of a
two-antenna radio), then the channel raster, then the hop clock (a short timing frame of
1-3 hops, so a missed hop leaves an empty slot), then a per-slot, per-channel energy
detector on the raw samples at `P_fa = 0.01`. On the recording as captured this gives the
**reference** hop sequence; white noise added to the samples before the detector gives the
**observations** at lower SNR. OTS sees only observations, with sensor rates it estimates
from the detection counts (`fhew.iq.calibrate_sensor`; the reference plays no part). The
front end is checked on synthetic IQ with a known sequence (`tests/test_iq.py`).

**Data.** The Hugging Face repository has raw packs for 18 of the 37 models in the paper's
Table 4 (69 GB). The first 800 MB of each is used (1-4 s, 134-1,642 hops per radio). The
hop records derived from them are committed in `data/rfuav_hops/` (70 kB, provenance in
`source.json`), so `exp44` reruns without the IQ. Two radios are excluded: no hopper on a
regular clock was found in the DAUTEL EVO NANO capture, and the Herelink HX4's control
bursts stay on one frequency.

**What the radios do**, read from the reference alone (`structure()` in `exp44`):

| Radios | Channels | Hop rule |
| --- | --- | --- |
| FrSky X14, X20R, X9D+ 2019 | 47, 1.5 MHz apart | `x -> x + c (mod 47)`, an arithmetic progression (c = 31, 4, 45) |
| Futaba T14SG, T16IZ, T18SZ | 22 of 23, 3.07 MHz apart | `x -> 5x + c (mod 23)`; the one unused channel is the map's fixed point |
| Futaba T10J | 31, 2 MHz apart | `x -> 3x + 28 (mod 31)` on 30 channels, with the fixed point (17) inserted between 7 and 18 once per cycle |
| FlySky FS-i6X, NV14 / EL18 | 16 / 32 | a fixed permutation table, period 16 / 32 (the EL18 alternates two antennas) |
| DJI Avata 2, FPV, Mavic 3 Pro, Mini 3, Mini 4 Pro | 4-10 | a short table (period 8-12; Avata 2: 40) that changes every few dozen to few hundred hops |
| Devention Devo | 3 | each channel four times, period 12 |

**Results** (`docs/figures/exp44_rfuav.png`). Next-hop top-1 over up to six disjoint
120-slot engagements per radio, under three sensor conditions: as captured, and with
noise added until the weakest fifth of a radio's hops sit at the detector's textbook
`P_d` = 0.9 and 0.3 (measured `P_d` over all hops 0.82-1.00 and 0.46-0.82). Baselines:
repeat-the-best-lag (up to 64), PPM-C, Markov-1, stay on the last channel, most-used
channel.

- **Algebraic hoppers (FrSky, Futaba; 7 radios).** OTS **0.95** mean (0.83-0.98) as
  captured and **0.89** (0.77-0.96) very noisy; the best baseline per radio 0.65 and
  0.43. Rule search locks onto the affine rule within a few hops, while a table-based
  predictor needs one full period (22-47 hops) first and then loses it to missed hops.
- **Table hoppers (FlySky, DJI, Devo; 9 radios).** OTS ties repeat-the-best-lag as
  captured (0.85 vs 0.87 mean, -0.04 to +0.01 per radio) and trails it under heavy noise
  (0.67 vs 0.71; worst on the DJI Mavic 3 Pro, 0.46 vs 0.59). On these radios OTS adds
  nothing over repeating what came one period ago.
- **Identification.** 21 algebraic claims over all engagements and sensors; 18 hold (the
  bank's forecast after declaring is right on 90%+ of later hops): every `lcg_full` on
  FrSky and Futaba, which is literally true, since an affine map mod `M` is a full-state
  LCG. Three fail: `lcg_full` twice on the T10J (0.56 and 0.47 right after declaring;
  the inserted fixed point is not an LCG step) and `lfsr` once on the FS-i6X very noisy
  (0.49). Every other declaration is `markov` (graceful) or, once, `chaos`.
- **Switch tracking** (`SwitchTracker`, as captured, first 400 slots). All 13 table changes
  of the five DJI radios are found, each dated within one slot of the reference and raised
  at most 4 hops after it, with no false alarm on any DJI radio. Elsewhere it raises 7
  false alarms: 6 on the T10J, one per cycle at the inserted fixed point, and 1 on the
  FlySky EL18.
- **Conformal sets** (`alpha = 0.1`). Coverage 0.86-1.00, under target only on two DJI
  radios very noisy (0.86, 0.89); one channel on the algebraic hoppers as captured, up
  to 15 of 47 very noisy.
- Sensor rates estimated from the detection counts against the detector's design point
  change top-1 by at most 0.035.

**Against the literature's predictors** (`docs/figures/exp44_rfuav_literature.png`,
`experiments/rfuav_baselines.py`). No published hop predictor has been run on RFUAV. Six
are re-implemented from their abstracts (the full texts are paywalled), all on the numpy
autograd, all scored on next-hop top-1 over the channel raster:

| Method | After | Input here | Trained |
| --- | --- | --- | --- |
| TCN | Li et al., ISAES 2026 | detection map per slot | on the radio |
| TCN-GRU | Zhong et al., IEICE Trans. Fund. 2024 | detection map per slot | on the radio; 4 configurations searched on held-out data in place of the paper's Bayesian optimisation |
| CNN-LSTM | Basak et al., IEEE TCCN 2023 | detection map per slot | pretrained on simulated hoppers (14 library families), then fine-tuned on the radio (the paper's transfer learning) |
| CNN + attention | Li et al., CNIOT 2026 | 32-slot detection map + last 16 hop indices | on the radio |
| Transformer | Cao et al., 2025 | phase-space delay vectors of the hop values (m = 4, tau = 1) | on the radio |
| BLE recovery | Karoliny et al., ICC 2023 | clean hops | no training: recovers `h`, `N` of `u -> (u + h) mod N` by listening |

The papers' protocol is train-then-predict on the same emitter, so each recording is
split in time. The networks train on the first half (inputs: the detection maps of all
three sensor conditions; labels: the reference channels; three seeds, early stopping on
the last 15% of the half) and predict the second half. OTS, BLE recovery and repeat run
online over the whole stream without labels. All are scored on the same second-half
hops. Mean top-1:

| Radios | Condition | OTS | TCN | TCN-GRU | CNN-LSTM | CNN + attn | Transformer | BLE | repeat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FrSky + Futaba (7) | as captured | 0.98 | 0.99 | **1.00** | 0.96 | 0.89 | 0.85 | 0.45 | 0.94 |
| | very noisy | **0.90** | 0.88 | 0.88 | 0.73 | 0.55 | 0.24 | 0.36 | 0.63 |
| FlySky, DJI, Devo (9) | as captured | **0.95** | 0.57 | 0.62 | 0.58 | 0.59 | 0.61 | 0.21 | **0.95** |
| | very noisy | **0.85** | 0.57 | 0.60 | 0.54 | 0.52 | 0.53 | 0.18 | 0.81 |

- **TCN-GRU is the strongest trained model.** On the algebraic hoppers it reaches 1.00 as
  captured and ties the TCN under heavy noise (0.88 against OTS's 0.90). Both beat OTS on
  the Futaba T10J (0.98 and 0.97 against 0.89), whose 31-hop cycle they learn whole,
  inserted fixed point included. They need half the recording labelled; OTS needs
  neither.
- **Every trained network collapses on the DJI radios** (0.01-0.74 as captured; best the
  TCN-GRU's 0.40 on the Mavic 3 Pro): the hop table changes after the training half (the
  Mini 3 uses a channel in its second half that never occurs in its first), and a
  network trained on the old table keeps predicting it. CNN-LSTM's pretraining on
  simulated hoppers does not rescue it. OTS and repeat follow the change online.
- **The phase-space Transformer breaks under noise** (0.85 on the algebraic hoppers as
  captured, 0.24 very noisy; FrSky 0.05-0.17). Its input is built from clean hop values,
  and missed and false detections corrupt the delay vectors. Training three times longer
  did not change this (FrSky X9D held-out accuracy 0.37-0.41).
- **BLE recovery** fits only FrSky (1.00 as captured, 0.69-0.87 very noisy), whose hop rule
  is exactly channel selection #1 with `h = 4, 31, 45` mod 47. On the Devo it learns
  `h = 0` (0.75, the share of repeated hops); elsewhere it stays at or near chance.
- On the fixed tables (FlySky, Devo) every trained or repeating method is at 0.94-1.00
  as captured.
- In this protocol OTS has seen the first half before it is scored, which is why its
  numbers are higher than in the 120-slot engagements above.

**Limits.** The reference is the front end's reading of a high-SNR capture, not a
transmitter log, and the detector is given the reference's slot timing (as the simulator
assumes it). The lower SNRs are white noise added to real recordings: the interference
and multipath are real, the noise is not. Each radio contributes 1-4 s of its first
pack, so the FrSky, Futaba and DJI FPV numbers rest on one or two engagements (119-238
predictions each). The LFSR, weak-seed and chaos experts never met a real target: no
radio here hops that way, as far as its channel sequence shows.

```bash
python -m experiments.exp44_rfuav               # ~30 min on 4 cores, from data/rfuav_hops/
python -m experiments.exp44_rfuav --plot-only   # re-draw from results/exp44_rfuav.json
# a new record from IQ: the first 800 MB of a pack, unpacked (RAR5, e.g. bsdtar -xf)
curl -L -r 0-799999999 -o pack.rar "https://huggingface.co/datasets/kitofrank/RFUAV/resolve/main/FRSKY%20X20R.rar"
python -m experiments.exp44_rfuav --extract "FRSKY X20R/" --model "FRSKY X20R"
```

## OTS on recorded drone control links (`exp47`)

Everything above draws hop sequences from a simulator. `exp47` reads them from IQ
recordings of ten real drones, the Tampere dataset
([Zenodo 4264467](https://zenodo.org/records/4264467), CC BY 4.0). `fhew/recordings.py`
finds the bursts, the channel grid (`M`) and the slot clock, and hands `Observation` objects
to the predictor, the conformal sets and the bank.

```bash
python -m experiments.exp47_tampere_recordings    # needs only data/tampere/hops

# to extract the sequences again, with the .bin files in data/tampere/:
python -m scripts.extract_hops --inspect          # length, level, byte order
python -m scripts.extract_hops --overwrite
python -m scripts.extract_hops --selftest         # no data needed: render, extract, compare
```

The results of `exp47`, `exp48` and `exp49`, with graphs, are also in one Word file:
[`docs/OTS_drone_results.docx`](docs/OTS_drone_results.docx).

Everything in one place, the dataset, every result table and every graph, is in
[`docs/OTS_full_results.docx`](docs/OTS_full_results.docx).
The dataset itself (files, signals, format, limits) is described in
[`docs/Tampere_drone_dataset.docx`](docs/Tampere_drone_dataset.docx).

**What the drones do.** Eight of the ten hop, over twelve links, and every hop was recovered.

| Link | M | Hop interval | Hop rule |
|---|---|---|---|
| Inspire 2, Matrice 210 (2.4 GHz) | 45 | 14 ms | `c + 2` |
| Phantom 4 Pro Plus (2.4 GHz) | 45 | 14 ms | `c + 4` |
| Matrice 100 (2.4 GHz) | 39 | 14 ms | `c + 14` |
| Phantom 4 (2.4 GHz) | 34 | 14 ms | `c + 3` |
| Inspire 2, Matrice 210 (5.8 GHz) | 42 | 14 ms | `c + 5` |
| Phantom 4 Pro Plus (5.8 GHz) | 42 | 14 ms | `c + 11` |
| Mavic Pro (2.4 GHz) | 32 | 6 and 4 ms in turn | sweep reflected at the band edges, 3 channels per hop, then 5 from hop 128 on |
| Parrot Mambo control | 40 | 7.5 ms | Bluetooth LE: +11 over 37 data channels, unused ones remapped; repeats every 37 hops |
| Yuneec Typhoon H, two interleaved links | 15 | about 20.3 ms | irregular table, repeats every 64 hops |

The Mavic Mini, the Parrot Disco, the Mambo's video link and the Yuneec's 5.7 GHz link do not
hop, and the front end refuses them.

**How OTS does** (next-channel top-1; the figure has every link). The first run on these
recordings exposed four weaknesses, which are now fixed (next section). "First run" is the
code before the fixes, commit `702ae36`.

| | OTS, first run | OTS now | same step again | PPM |
|---|---|---|---|---|
| 8 constant-step DJI links, as recorded | 1.00 | 1.00 | 1.00 | 0.12 to 0.56 |
| ... light simulated loss (`P_d` 0.95) | 1.00 | 1.00 | 0.80 to 0.82 | 0.05 to 0.31 |
| ... contested simulated loss (`P_d` 0.6) | 0.56 to 0.80 | **0.94 to 0.97** | 0.10 to 0.16 | 0.01 to 0.02 |
| Mavic Pro, as recorded | 0.57 | **0.98** | 0.76 | 0.36 |
| Mambo, as recorded | 0.61 | **0.91** | 0.10 | 0.65 |
| Mambo, once a full cycle was heard | 0.61 | **0.99** | 0.10 | 0.86 |
| Yuneec strong / weak, as recorded | 0.20 / 0.21 | 0.21 / 0.21 | 0.09 / 0.09 | 0.24 / 0.21 |

![exp47](docs/figures/exp47_tampere_recordings.png)

- **As recorded, the constant-step links prove little**, since a one-line predictor also scores
  1.00. Under loss it does not, and OTS does.
- **On the Mavic Pro three hops are missed**, all of them just after the step changes from 3 to 5.
  The bank no longer names a family there.
- **An irregular table can only be learned by hearing it.** The Yuneec's files hold 64 hops plus a
  repeat of 12, so there is little to score, and OTS is no better than PPM. With the cycle
  replayed five times, OTS reaches 0.99 in the second half under light loss and 0.76 under
  contested loss (first run: 0.98 and 0.46).
- **Controls.** With the hops in random order OTS falls to 0.17 at most, below its score on every
  link. Conformal coverage is 0.93 to 1.00 as recorded and at least 0.91 under loss, for a
  target of 0.90. Both lossy conditions use the recorded sequence behind a *simulated*
  sensor, since the recordings were made in an anechoic chamber and have no misses of
  their own.
- **This is no longer a blind test of OTS.** The fixes were designed after looking at these links,
  so the gains above are a check. `exp48` is the test.

**Where the plan met reality**

- The bank does not run unchanged: `lfsr` and `filtered_lfsr` need a power-of-two `M`, and only the
  Mavic Pro has one. They are left out elsewhere.
- "The strongest channel in each slot is the true hop" fails twice. DJI video downlinks (10 to
  20 MHz wide, about 70 % duty) share the band and are excluded by width. Beside the Mambo a
  Bluetooth advertiser is sometimes the stronger signal. `configs/tampere.yaml` names its
  channels, which is outside knowledge that the signal alone does not give.
- Slots are not always even. The Mavic Pro's hops are 6 and 4 ms apart, so the raster keeps only
  the positions that are ever used.
- DJI and Mambo hop starts are within 10 us rms of the grid, the limit of the method. The Yuneec's
  stray by about 0.8 ms.
- `M`, the slot clock and the noise floor come from the whole recording. They stand in for the
  reconnaissance prior.

## Finding a hop rule, keeping it, and not over-claiming (`exp48`)

What the recordings showed was wrong, and what was done about it. All of it is on by default.

| Weakness | Cause | Fix |
|---|---|---|
| The right rule was discarded | The rule search dropped any rule 18 nats behind the best, including one still waiting for its first turn | A rule goes only once its *own* misses have cost it 12 nats |
| A known rule was lost under heavy loss | Two clean disagreements in a row overwrote a rule's history, and a third of clean slots can be ghosts | Each rule carries the log-odds that its history is right; ghosts and real jumps are weighed by their probabilities |
| No model of a sweep that turns at the band edges | — | `SweepHypothesis`: exact filter over every (step, position), wrapped or reflected, with step changes |
| Repeating tables needed clean slots | One ghost could spoil a table entry for good | `CycleHypothesis`: exact posterior over every table entry, for all periods up to 128 |
| The bank declared `lcg_full` on a reflected sweep | Six hops of a straight run fit an LCG with multiplier 1 | The claim waits until a clean hop has confirmed a wrap-around |
| A refuted claim stayed on record as if true | The posterior only ranks families *in* the bank | `bank.claim_stands` turns false when later hops break an exact claim more often than ghosts explain (anytime-valid, 1 % error). `declared` and `tau_stop` still record the first declaration |

`exp48` tests this on simulated hoppers of the recorded kinds with every parameter drawn afresh:
`M` from 20 to 59, step, phase, period, table, channel map. 30 episodes per cell, 240 slots,
top-1 over the second half. "Before" is commit `702ae36` on the same episodes.

| Contested sensor | OTS before | without the two filters | OTS now | same step | PPM |
|---|---|---|---|---|---|
| constant step | 0.76 | 0.98 | **1.00** | 0.15 | 0.14 |
| reflected sweep | 0.41 | 0.46 | **1.00** | 0.09 | 0.07 |
| ... step changes half way | 0.17 | 0.26 | **0.92** | 0.08 | 0.05 |
| random table, period 20 to 64 | 0.46 | 0.46 | **0.80** | 0.02 | 0.10 |
| Bluetooth LE | 0.49 | 0.70 | **0.93** | 0.08 | 0.18 |
| random hops (control) | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 |

![exp48](docs/figures/exp48_recorded_like_hoppers.png)

- **False identifications fall from 66 to 17** in 720 episodes, and one still stands at the end.
  Twelve of the 17 are `lcg_full` on Bluetooth LE hopping, which follows that rule except on
  remapped channels.
- **Everything else was re-measured.** No conclusion of the simulated experiments changes.
  Over the 27 older generator families (8 paired seeds, light and contested sensor) top-1
  falls by at most 0.004 on any family, and rises by more than 0.1 on twelve of them
  under the contested sensor.
- **Two results got slightly worse.** Conformal sets on an LFSR under the contested sensor grow from
  9.7 to 10.0 channels (3.2 to 3.9 with label-noise debiasing), since two more experts share the
  mixture. In `exp18` the tracker misses one of 30 switches under the contested sensor, where it
  had missed none, and finds the others sooner (median 9 hops, not 12).

```bash
python -m experiments.exp48_recorded_like_hoppers    # ~20 min on 4 cores
```

## Published hop predictors on the recorded drones (`exp49`)

Six methods from recent papers, re-implemented from their abstracts in `experiments/rfuav_baselines.py`, on the twelve links
of `exp47`. All are scored on the second half of each recording. "First half" is the papers' protocol, training on the start of the same
recording; "simulated" is training on random hoppers of the `exp48` kinds; "both" is one after the other.

| Mean top-1, 12 links | recorded: first half | recorded: simulated | recorded: both | contested: first half | contested: simulated | contested: both |
|---|---|---|---|---|---|---|
| **OTS** (no training) | | 0.88 | | | 0.82 | |
| BLE recovery (no training) | | 0.69 | | | 0.07 | |
| same step again (no training) | | 0.75 | | | 0.12 | |
| PPM (no training) | | 0.57 | | | 0.03 | |
| TCN | 0.55 | 0.74 | 0.86 | 0.36 | 0.40 | 0.51 |
| TCN-GRU | 0.56 | 0.73 | 0.79 | 0.37 | 0.30 | 0.38 |
| CNN-LSTM | 0.29 | 0.73 | 0.81 | 0.11 | 0.27 | 0.41 |
| CNN + attention | 0.22 | 0.75 | 0.81 | 0.09 | 0.34 | 0.37 |
| Transformer (phase space) | 0.08 | 0.40 | 0.25 | 0.04 | 0.05 | 0.07 |

Methods without training have one value per condition, shown in the middle column.

![exp49](docs/figures/exp49_tampere_literature.png)

- **As recorded, the best published method nearly ties OTS**: 0.86 for the TCN trained on both sources, 0.88
  for OTS, which needs neither training nor labels.
- **Under contested loss OTS leads by 0.82 to 0.51**, and on 9 of the 12 links it beats every method.
- **OTS is beaten** on the Mambo under contested loss (TCN trained on its own first half 0.82, a
  follower that knows the Bluetooth standard 0.74, OTS 0.68), and on the two Yuneec links, where nobody does
  well (as recorded PPM 0.36, OTS 0.29; contested TCN-GRU 0.20, OTS 0.09; chance 0.07).
- **The papers' own protocol cannot work on recordings this short.** On six links a quarter to three quarters of the test hops
  go to channels absent from the training half.

On 40 new simulated hoppers per cell (`M` = 32 and 45, second half, networks trained on simulated hoppers):

| Contested sensor | OTS | TCN | TCN-GRU | CNN-LSTM | CNN + attention | Transformer | PPM |
|---|---|---|---|---|---|---|---|
| constant step | **0.998** | 0.49 | 0.50 | 0.37 | 0.54 | 0.15 | 0.14 |
| reflected sweep | **0.996** | 0.46 | 0.44 | 0.40 | 0.43 | 0.13 | 0.12 |
| ... step changes half way | **0.93** | 0.40 | 0.34 | 0.33 | 0.34 | 0.08 | 0.06 |
| random table, period 20 to 64 | **0.80** | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.10 |
| Bluetooth LE | **0.94** | 0.31 | 0.37 | 0.25 | 0.41 | 0.14 | 0.19 |

**Limits.** The networks follow the papers' abstracts, not their code or settings, and see a window of 32
slots, shorter than most of the repeating tables. Each was trained once per channel count; a second run of the TCN moved
its means by at most 0.02. Two runs of the attention CNN failed on simulated data and were restarted (`SIM_RESTART`). The
Transformer is undertrained: three times the steps took it from 0.34 to 0.48 on simulated constant steps. OTS is told the
true sensor rates of the simulated loss; the networks were trained at those rates. OTS's fixes came after looking at these links.

```bash
python -m experiments.exp49_tampere_literature --cache results/models/exp49   # ~55 min on 4 cores; the cache lets it resume
```

## Package layout

Each concern is a single flat module in `fhew/` (the former subpackages were
merged into one file each; public import paths are unchanged — `from
fhew.generators import make_generator` still works).

```
fhew/
  channels.py        channel set C
  sensor.py          detection-level sensor + frozen observation schema v1
  generators.py      LFSR, filtered-LFSR, LCG, full-state LCG, weak-seed, Markov,
                     chaotic maps (logistic/tent/Hénon), CSPRNG, and the held-out
                     "new algorithm" families (lagged_fib/quadratic_cg/sine_map)
  recovery.py        Berlekamp-Massey + bit/channel expansion
  likelihood.py      reduced emission (sensor-aware / naive) + forward filter
  experts.py         Expert interface, the full thesis expert bank, H_0, the bank,
                     and the Fixed-Share mixture (next-channel predictor)
  predict.py         ChannelPredictor: the next-channel prediction front end
  conformal.py       conformal next-channel sets (ACI) + jam-plan coupling — §4.2/§7
  online_conformal.py  DtACI, SAOCP-style, split-CP and plug-in set calibrators + batch
                     CRC for the knapsack lambda (the spec's baselines; exp41) — §6
  stopping.py        MSPRT + e-process
  baselines.py       pairwise SPRT, fixed-length LRT, learned classifier (+ LSTM)
  sim.py             episode + end-to-end slot loop (paper Algorithm 1)
  metrics.py         identification / calibration / next-hop + CIs + significance
  config.py          dataclasses, YAML, bank builders (conference / id / full)
  datagen.py         training data + parameter grounding provenance
  mixture.py         Fixed-Share expert mixture (+ Expert adapter) — thesis §4.2
  regime.py          change detectors (CUSUM/BOCPD/conformal-e) + controller — §6.4
  dwell.py           dwell estimation: predictability feature + reactive trigger
  allocator.py       threshold-aware knapsack + reactive/follower + CDT knob — §7
  feasibility.py     strategy feasibility map incl. the reactive region — §10
  scenarios.py       regime-switch / long-dwell episode builders
  tracker.py         SwitchTracker: follow a transmitter that switches algorithm at
                     will (change-point posterior over anchored bank segments)
  evasion.py         AdaptiveEvasionGenerator: reactive anti-jam transmitter
                     (deflect / spread / re-key from jamming feedback) — thesis §13
  deception.py       DeceptionEmitter: time-coherent decoy injection on the
                     observation stream (counter-ID + counter-jam) — thesis §13
  duel.py            run_duel + OTSJammer: the closed-loop OTS-vs-adversary engagement
                     (optional look-through self-blanking; ACI / DtACI / SAOCP set calibrator)
  rl/                reinforcement-learning layer (numpy, no torch) — thesis §9/§11/§12:
    env.py           history-resolved engagement env + HopperPolicy/JammerPolicy
    agents.py        linear-softmax policy, PPO-clip update, value baseline, CVaR
    hopper.py        learned anti-jam hopper (PPO + online bandit) + rl_hopper generator
    jammer.py        end-to-end learned jammer (PPO / CVaR / group-robust)
    psro.py          empirical game, meta-Nash, PSRO loop, exploitability certificate
    dqn.py           DQN hopper, the hopper that refits when jammed, and the
                     rl_dqn_hopper / rl_ppo_hopper / rl_reactive_hopper generators
  nn.py              minimal numpy autograd + Module / Linear / MLP / Adam (no torch)
  neural.py          neural next-hop expert: GRU / Transformer / Mamba-2, pretraining
                     across the adversary library, weight cache — thesis §3.3 / §4.2
  probe.py           active probing: adaptivity test, I(A;O|x), probe policies — §8
  sorter.py          Layer-0 emitter sorting: scenes, Kalman tracks, GAT sorter, the
                     classical MHT deinterleaver, Ward and DBSCAN clustering — §3.2
  theory.py          computable bounds of the seven theoretical results (docs/theory.md)
  grounding.py       RFUAV-calibrated parameter ranges (data/rfuav_table4.csv)
  iq.py              raw IQ -> observations: spectrogram, bursts, hop track, channel
                     raster, hop clock, energy detector, sensor-rate estimate — exp44
  realdata.py        real hop slots: Mavic 3 Pro (data/rfuav_mavic3pro_hops.csv), added-noise
                     detections, overlap score — exp45; Phantom 3
                     (data/dronerfa_phantom3_hops.csv, CC BY-NC-SA 4.0) — exp46
  stats.py           paired bootstrap / Wilcoxon tests, Holm correction, Wilson CIs
  learners.py        learner-rule hypotheses (EXP3/Exp3-IX/Q-learning/Hedge/follower-avoid)
                     replayed from the jam log, in the same bank — thesis headline
  private_learners.py  differentially private hoppers (Laplace input perturbation on
                     Hedge/EXP3/Exp3-IX), DP accounting, and the privacy-aware jammer
                     hypotheses (Gaussian filter / particle filter) — exp42
  pvm/               Propose→Verify→Mix: program DSL, the exact-likelihood checker,
                     the Fixed-Share ProgramHypothesis, and the torch Transformer
                     proposer (supervised + REINFORCE) — exp43
  recordings.py      IQ recording -> bursts, channel grid, slot clock -> Observation stream,
                     hop-cycle analysis, synthetic IQ for the tests — exp47
  inverse_game.py    recover the emitter's latent utility from its play: QRE MLE,
                     monotone inverse VI (SDP/LMI), receding-horizon Tikhonov, Rademacher
configs/             conference.yaml, quick.yaml, tampere.yaml (recording formats)
experiments/         exp1..exp59 + shared style/harness; rfuav_baselines.py (the
                     re-implemented literature predictors used by exp44, exp49, exp51)
scripts/run_all.py   run everything (RL/DL exp28-exp34, exp36, exp39, exp40, exp42, exp43, exp56, exp57, the torch
                     baseline exp23, the runtime benchmark exp25 and the real-data tests
                     exp44-exp49 are opt-in via --only; exp50-exp54 run standalone with --data)
scripts/extract_hops.py     IQ recordings -> small .hops.json files (Tampere, exp47)
scripts/extract_rfuav_hops.py, extract_dronerfa_hops.py  hop slots for exp45 / exp46
scripts/grounding_table.py  regenerate the parameter-provenance table (LaTeX + Markdown)
scripts/extract_rfuav_hops.py  raw RFUAV IQ -> data/rfuav_mavic3pro_hops.csv
scripts/extract_dronerfa_hops.py  raw DroneRFa .mat -> data/dronerfa_phantom3_hops.csv (needs h5py)
dashboard/           demo dashboard: recorder, proofs, build, live server, pages,
                     control.py (the Control room session + CLI),
                     paper.py (the paper's saved results for the Proof / How pages)
tests/test_fhew.py                81 tests incl. the information-parity audit
tests/test_mixture_allocation.py  39 tests for the mixture / regime / allocator (incl. the CDT knob)
tests/test_tracker.py             27 tests for the switch tracker, recurrence learner, control room
tests/test_sequences.py           29 tests for the structured-sequence experts
tests/test_conformal.py           13 tests for the conformal sets (+ label-noise debiasing) + identification converse
tests/test_evasion.py             13 tests for the reactive evasion transmitter
tests/test_deception.py            9 tests for decoy injection + the counter-ID boundary
tests/test_private_learners.py    16 tests for the DP hoppers, accounting, exact-replay and ridge invariance
tests/test_pvm.py                 12 tests for Propose→Verify→Mix (1 torch test skips if absent)
tests/test_extended_generators.py 35 tests for the 16 extended FH families (coding-theory, hard keyed, new schemes)
tests/test_extended_experts.py   13 tests for the pary_bm / without_replacement / subband experts
tests/test_realdata.py            12 tests for the real hop tables, the noise model and exp45/45 scoring
tests/test_duel.py                 9 tests for the closed-loop engagement (fair-game checks)
tests/test_rl.py                  22 tests for the RL env, agents, learned hopper/jammer, PSRO (LP meta, no tape replay, random-barrage floor)
tests/test_dashboard_paper.py      5 tests for the dashboard's paper block and --reuse refresh
tests/test_nn.py                  13 finite-difference checks for the numpy autograd
tests/test_neural.py              16 tests for the neural expert (streaming = training, mixture, held-out hygiene)
tests/test_allocator_exact.py      6 tests for the exact DP and the MLP allocator head
tests/test_probe.py                8 tests for the adaptivity test and probe policies
tests/test_dqn.py                  6 tests for the DQN / reactive-refit hoppers + generators
tests/test_sorter.py              11 tests for scenes, Kalman tracks, the GAT sorter, the MHT and DBSCAN
tests/test_theory.py              20 numerical checks of the theoretical results (incl. Proposition 7, Remark 1)
tests/test_grounding.py            4 tests for the RFUAV grounding
tests/test_iq.py                  15 tests for the IQ front end on synthetic recordings
tests/test_exp44_rfuav.py          6 tests for the RFUAV hop records and exp44's pieces
tests/test_rfuav_baselines.py     17 tests for the six literature baselines (TCN, TCN-GRU, CNN-LSTM, CNN + attention, Transformer, BLE recovery)
tests/test_stats.py                4 tests for the statistics helpers and the evidence gate
tests/test_learners.py            11 tests for learner replay, rule identification, identifiability
tests/test_inverse_game.py         7 tests for utility recovery (MLE, monotone IVI, Rademacher)
tests/test_online_conformal.py    15 tests for DtACI / SAOCP / split CP / batch CRC and look-through
tests/test_paper_additions.py      4 tests for the conference-paper baselines and response set
tests/test_lock_and_claims.py     23 tests for the exact filters, the rule search's re-sync, and tested / refuted claims
tests/test_recordings.py          26 tests for the IQ front end (known sequences back exactly) and exp47
```

## Scope: what the architecture spec names that is *not* implemented

The Revision 3.1 architecture (`docs/Thesis_Architecture_Revision_3.1_prediction_first.md`)
names a few components this repository does not build. They are listed here so no
result is read as covering them:

- **Global PSRO.** `exp28` runs double-oracle PSRO with an exact LP meta-Nash and a
  library-augmented best-response oracle, and reports exploitability as a *lower bound*;
  it does not minimise population exploitability the way Global PSRO does, and the
  "Global PSRO vs vanilla PSRO" ablation is not run.
- **TD-MPC2.** No latent world-model / model-predictive agent; the learned agents are
  model-free (PPO, DQN, bandits).
- **Shared Mamba-2 latent with masked-hop pretraining.** `fhew.neural` has a
  Mamba-2-style selective SSM *expert* (pretrained by next-hop prediction, one expert
  in the Fixed-Share mixture), not a shared encoder whose latent `z` feeds the bank,
  the open-set score and the probe.
- **Open-set embedding score.** Out-of-library emitters are handled by the `H_0`
  (none-of-the-above) likelihood in the bank, not by a distance / energy score in an
  embedding.
- **HDW sorting baseline.** `exp34` compares against Ward and DBSCAN clustering, a
  tracker-only baseline, a fingerprint-gated tracker and a classical MHT; HDW is not
  implemented.
- **Self-tuned CDT step.** The CDT controller uses one step size `η`; the spec's
  DtACI-style grid over `η` is not implemented (the DtACI grid *is* implemented for
  the prediction-set threshold, `fhew.online_conformal`).
- **SAOCP as the default.** SAOCP / DtACI are implemented and selectable
  (`OTSJammer(set_calibrator=...)`); the jammer's default stays plain ACI, whose
  coverage bound (Proposition 1) is the one the theory checks verify. `exp41` shows
  where the adaptive rules help (worst-window coverage after a switch).

## Design rules that keep it reuse-ready (paper §12)

1. The bank has the same interface as every expert: `update(obs)`, `predict()`
   (next-hop distribution), `posterior()`, and a `declared` flag — so the thesis
   Fixed-Share mixture consumes it as one expert unchanged.
2. The next-hop distribution and its log-loss are logged in every run.
3. The sensor model and observation schema are frozen as **v1**, with the
   optional fields (`power`, `bearing`, `emitter_id`) the journal needs already
   present.
4. `H_0` is **pluggable** (`uniform` / `occupancy` / `markov`), so the journal
   swaps in a learned open-set score without touching the bank.
5. Generators live in a **registry**; everything runs from config with fixed
   seeds.
6. **Information parity** is enforced structurally (the bank sees only
   `Observation` objects and its own recce ranges) and audited in the tests.

## Information parity

No likelihood uses anything the modelled sensor cannot deliver — never the true
seed, register length, or generator family. The bank is built from the
reconnaissance *ranges*; a secret outside those ranges is provably not
identifiable (see the information-parity audit in `tests/test_fhew.py`). Recovery numbers obtained
with illegitimate side-information would be void, and this is the first place a
careful reviewer probes.

## Documentation

- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — running implementation log (what was built, where, and why); **append a dated entry for every change**.
- [`docs/methodology_and_results.md`](docs/methodology_and_results.md) — full methodology and per-experiment results with figures.

## Grounding & ethics

Parameter ranges are meant to be calibrated from public FHSS/drone-RF captures,
not trained on. `fhew/datagen.py::GROUNDING` labels every parameter *calibrated*
or *assumed*; replace the placeholder ranges with measured values before quoting
numbers as calibrated. This is offensive-EW-adjacent research: keep it generic
and simulation-only, and clear publication with your supervisor and institution.

## Tests

```bash
python -m pytest        # 491 tests (1 skips without torch)
```

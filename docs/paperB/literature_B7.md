# Paper B, task B7: literature search on real-data hop prediction

Search date: 2027-01-02. Keys in square brackets refer to `docs/paperB/references.bib`. Each key there was checked against Crossref or OpenAlex. arXiv DOIs (10.48550) and Zenodo DOIs were checked through OpenAlex, because arxiv.org is blocked from this session. `yu2024dronerfa` was checked only on the publisher's web page.

**How the search was done.**
- OpenAlex keyword search, from 2015 on, over about 30 queries: FH sequence prediction; LSTM/TCN/Transformer hop prediction; UAV FH prediction; zero-shot or training-free hop prediction; Bluetooth/BLE/TSCH hop prediction and sniffing; blind FH estimation and LFSR recovery.
- Consensus semantic search: 100 results on FH next-hop prediction and 40 on real-recording drone FH prediction.
- alphaXiv discovery: real-data hop prediction, and zero-shot or training-free hop prediction with recency priority.
- Firecrawl web search for dataset citations.
- Crossref/OpenAlex lookups by title and DOI for every cited item.

**Limits of the search.**
- The Google Scholar MCP failed to connect, and arxiv.org was unreachable.
- Most IEEE full texts are paywalled. For several papers the number of real emitters therefore comes from the abstract only, and is marked "not stated".
- Chinese-language venues (CNKI) were not searched directly.
- The conclusions below are "to our knowledge" statements.

---

## Q1. Is "the largest public real-data evaluation of hop prediction so far" true?

### Prior evaluations of hop / next-channel prediction on real over-the-air data

Scope: papers whose task is predicting future hop channels or frequencies (or future time-frequency occupancy) of a real FH emitter. Drone detection and classification papers, and pure parameter-estimation papers, are excluded. Protocol-sniffing papers are included because they predict hops, though from a known algorithm.

| # | Paper | Task / method | Trained? | Real data | # distinct real emitters / links | Public data? |
|---|---|---|---|---|---|---|
| 1 | Karoliny et al., ICC 2023 [karoliny2023predicting] | BLE CSA#1/#2 parameter recovery, then exact channel-access prediction from one sniffed channel | **No** (recovers the protocol state) | Ubertooth captures, nRF52840 devices | **3 BLE links** (6 devices); 400 s; first 100 s to estimate, 300 s to predict | **Yes**: InSecTT BLE Channel Sniff Dataset [karoliny2022insectt] (Paper B uses it) |
| 2 | Tuong et al., ICOIN 2026 [tuong2026predictive] | DDPG regressor of the future time-frequency location of hops | Yes, on the target's own signal | "Empirical signal data" from a DJI Mavic 3 Pro | **1 drone** | Not stated in abstract |
| 3 | Li et al., CNIOT 2026 [li2026short] | CNN + temporal attention with hop-index prior; short-term FHSS occupancy prediction | Yes | DroneRFa DJI Phantom 3 recordings | **1 drone** | **Yes** (DroneRFa [yu2024dronerfa]; Paper B uses the same recording) |
| 4 | Thiele et al., PIMRC 2023 [thiele2023machine] | CNN predicts the next 25 ms time-frequency picture from 50 ms of history | Yes | Measurements | **2 FHSS sources** | Not stated |
| 5 | Hulpus et al., ICASC 2026 [hulpus2026deep] | U-Net forecasts active channels (50 ms in, 25 ms out); IoU 71.7% | Yes | Commercial UAV C2 links recorded with an R&S analyser; 10,255 spectrograms | Not stated in abstract | Not stated |
| 6 | Basak et al., IEEE TCCN 2024 [basak2024spectrum] | CNN-LSTM spectrogram prediction; transfer learning to unseen hop rates and patterns | Yes (synthetic, then transfer) | "Performance validation is also performed using real drone RF signals" | Not stated in abstract (full text paywalled) | Not stated |
| 7 | Li et al., ISAES 2026 [li2026uav] | STFT + morphology hop coordinates, then TCN | Yes | "UAV FH signals"; source not stated in abstract | Not stated | Not stated |
| 8 | Sherazi, Iowa State creative component, 2026 [sherazi2026predicting] (not peer reviewed) | Ranks the *next observed* BLE channel from a passive receiver's record, modelling missed receptions and label errors; ExtraTrees model | Yes | 130 receiver sessions, 21,104 accepted records | Several devices and positions (exact count not in abstract); one protocol | Not stated |
| 9 | BlueEar, MobiSys 2016 / ToN 2019 [albazrqaoe2016practical; albazrqaoe2019practical] | Classic Bluetooth hop following and AFH-map inference with two Ubertooths; >90% capture | Protocol-specific, partly learned (AFH classifier) | Real devices | Not verified (full text not read) | No |
| 10 | Lee, Park & Roh, ICOIN 2021 / Energies 2021 [lee2021revisiting; lee2021revisitingafh] | Bluetooth AFH-map prediction with Ubertooth + SVM | Yes (classifier) | Real captures | Not stated in abstract | Not stated |
| 11 | Sarkar, Liu & Jovanov, GLOBECOM 2019 [sarkar2019robust] | Real-time sniffing of long-lived BLE (CSA#1) connections by recovering hop parameters | No | Real BLE | Not verified | Not stated |
| 12 | Cheng, Shi & Sha, ACM TOIT 2020 [cheng2020cracking] | Reverse-engineers TSCH channel-hopping sequences by observation | No | Testbed (per abstract framing; details not read) | Not verified | Not stated |
| 13 | Shin et al., WISA 2016 [shin2016security]; Kang & Choi, ETRI J. 2025 [kang2025multimodem] | Recover or follow the hop sequence of an FHSS drone controller for takeover | No (protocol analysis) | Real hardware | Not verified (likely 1 controller family each) | No |
| – | Simulation-only (for contrast): [gao2020lstm; li2021frequency; li2021chaotic; deng2022temporal; zhong2024novel; cao2025high; zhu2023deep; zhu2021rbf; deng2025nonlinear; strickland2023predicting; wang2023prediction] | LSTM / TCN / TCN-GRU / PSR-Transformer / CNN-GRU / RBF / HT-HMM / ANN | Yes | None (abstracts say "simulation") | 0 | – |

Drone RF datasets (RFUAV, DroneRFa, DroneRF, CardRF, Tampere, DRFF-R2, CageDroneRF) are used almost only for detection, classification and fingerprinting. No paper other than #3 was found that uses one of these public drone datasets for hop prediction. No paper found uses RFUAV or the Tampere recordings for hop prediction.

### Conclusion on Q1

- Every prior real-data hop-prediction paper found uses **one dataset** and **1–3 real emitters**, where the count is stated at all.
- The widest peer-reviewed ones are Karoliny (3 BLE links, public) and Thiele (2 sources). Sherazi (130 sessions, one protocol) is not peer reviewed.
- Paper B uses 5 predicted datasets plus 3 keyed-control datasets, with tens of distinct links (RFUAV 16 controllers, Tampere 12 links, plus Mavic 3 Pro, Phantom 3, BLE, 6TiSCH, LoRaWAN and classic BT).
- That is larger **in number of distinct real emitters and of independent public datasets** than anything found, probably by an order of magnitude.

**Caveats that make the unqualified claim unsafe:**
1. Emitter counts for Basak 2024, Hulpus 2026, Li ISAES 2026, BlueEar and the TSCH/BLE sniffing papers could not be read; one of them could use more devices.
2. Sherazi 2026 has more *sessions* (130) and records (21k) than some Paper B datasets. Never compare by "sessions" or "hours"; compare by distinct emitters and datasets.
3. The Bluetooth-sniffing literature evaluates hop following on real devices. It is protocol-specific, but a reviewer may count it as "hop prediction".
4. "Largest" must be counted over *public* data. Several priors use private captures, and they cannot be ruled out as larger in volume.

**Recommended wording for contribution 3.** Fill in N with the exact count of distinct links once B1 is frozen.

> "To our knowledge, the largest real-data evaluation of next-hop prediction reported to date, measured by the number of distinct real emitters (N links from 8 public datasets, spanning drone controllers, BLE, 6TiSCH, LoRaWAN and classic Bluetooth), and the first to compare training-free and trained hop predictors on the same public recordings. Prior real-data hop-prediction studies each use a single dataset with one to three emitters [karoliny2023predicting; thiele2023machine; tuong2026predictive; li2026short]."

Safer fallback, if a reviewer objects to "largest":

> "the first multi-dataset, multi-protocol evaluation of next-hop prediction on public real recordings"

Do **not** say:
- "largest ever" without "to our knowledge";
- "first real-data hop prediction" (Karoliny, Thiele, Tuong, Li CNIOT, Hulpus and BlueEar all precede it);
- "first training-free hop prediction on real data" (Karoliny, Sarkar, BlueEar and Cheng are training-free protocol recoveries).

---

## Q2. Related-work outline for Paper B, and where each reference goes

### 2.1 Hop / FH-sequence prediction with learned models

- **Early and simulated work:**
  - RBF/chaotic NN [zhu2021rbf];
  - LSTM [gao2020lstm; li2021frequency];
  - TCN on phase-space-reconstructed chaotic hops [li2021chaotic];
  - TCN with Bayesian optimisation and a state-space observation model of observed-vs-true discrepancy [deng2022temporal];
  - TCN-GRU on GO-CFAR detections [zhong2024novel];
  - PSR + Transformer [cao2025high];
  - CNN-GRU with transfer learning across FH sets [zhu2023deep];
  - HT-HMM for chaotic/nonlinear hops [deng2025nonlinear];
  - blind DL + clustering, with an NRMSE-MD metric for missed/false detections [wang2023prediction].
- **Real drone FHSS:**
  - CNN-LSTM with transfer learning, validated on real drones [basak2024spectrum];
  - CNN on 2 measured sources [thiele2023machine];
  - U-Net on commercial UAV C2 [hulpus2026deep];
  - DDPG on Mavic 3 Pro [tuong2026predictive];
  - CNN + attention on DroneRFa Phantom 3 [li2026short];
  - TCN [li2026uav].
- **Systems angle:** split/federated training on UAVs [zhang2025mutil; zhang2025multi].
- **Evaluation pitfalls:** [bhavsar2026jamming].
- **Neural identify-and-predict of LFSR jammers with an out-of-library decision:** [strickland2023predicting].
- **Differentiation line:** all are trained on the target or on synthetic hops and scored on clean or spectrogram targets. None reads a detection stream with known (P_d, P_fa), reports H_0 "unknown", or tests on more than one dataset. Paper B reimplements six of them (experiments/rfuav_baselines.py).

### 2.2 In-context / learned PRNG and sequence prediction

- Transformers predicting LCGs in context for unseen (a, c, m) [tao2025how], and PCGs [tao2026learning];
- deep symbolic regression of recurrences [dascoli2022deep].
- **Differentiation:** these need large pretraining and clean sequences. OTS is training-free, online, runs under detection loss, and names the generator family. Avoid the word "zero-shot" (see the audit).

### 2.3 Drone and RF datasets

- RFUAV [shi2025rfuav]; DroneRFa [yu2024dronerfa]; DroneRF [alsad2019rf; allahham2019dronerf]; CardRF [medaiyese2022hierarchical]; Ezuma et al. [ezuma2020detection]; Tampere recordings [vuorenmaa2020radio]; DRFF-R2 [zheng2026multi]; CageDroneRF [rostami2026cagedronerf].
- Non-drone datasets used: InSecTT BLE [karoliny2022insectt], LOG-a-TEC 6TiSCH [morano2022tisch], LoED [bhatia2020loed], Rusins et al. Bluetooth [rusins2024wearable].
- **Point to make:** these datasets were built for detection, classification and fingerprinting. Paper B repurposes them for hop prediction. DroneRFa Phantom 3 is the only one with prior prediction results [li2026short].
- The FHSS drone detection front end is context: [kaplan2021detection].

### 2.4 Bluetooth / BLE / TSCH hop recovery and sniffing

- Classic BT: BlueSniff/Ubertooth [spill2007bluesniff]; BlueEar [albazrqaoe2016practical; albazrqaoe2019practical]; AFH-map prediction [lee2021revisiting; lee2021revisitingafh]; BlueShift [chin2023blueshift].
- BLE: CSA#1 sniffing [sarkar2019robust]; CSA#1/#2 recovery and prediction [karoliny2023predicting]; injection into established connections, which needs hop following [cayre2021injectable]; passive next-observed-channel ranking [sherazi2026predicting].
- TSCH: cracking [cheng2020cracking].
- FHSS drone controllers: [shin2016security; kang2025multimodem].
- BTLEJack (GitHub tool; no peer-reviewed paper, so no bib entry, **UNVERIFIED** as a citable paper; cite as software by URL if used).
- **Differentiation:** these are protocol-specific inversions with the algorithm known. OTS is generator-agnostic and selects among families, with an "unknown" class. On BLE, Karoliny's exact CSA#2 recovery is the strong training-free baseline. Paper B should report it (it is already in rfuav_baselines.py as `BLERecovery`, CSA#1).

### 2.5 FH generator identification, LFSR recovery, blind FH estimation

- Berlekamp–Massey [massey1969shift]; noisy LFSR via fast correlation attacks [meier1989fast];
- LFSR spreading-code estimation with BM in non-cooperative settings [kim2025spreading];
- blind FHSS generation-polynomial and hop-pattern estimation from TF images, for UAVs [jeon2025blind; jeon2025time];
- sparse-regression FH parameter estimation [angelosante2010estimating]; HMM-BCS under missing observations [wang2022hopping].
- **Differentiation:** these estimate parameters for one assumed family. OTS scores many families jointly through one P_d/P_fa likelihood, with H_0.

### 2.6 Prediction with expert advice and universal prediction

- Fixed-Share [herbster1998tracking]; textbook [cesabianchi2006prediction];
- switching strategies [koolen2013universal]; context-tree switching [veness2012context]; CTW [willems1995context];
- universal prediction [feder1992universal; merhav1998universal]; under noise [weissman2001universal].
- **Caveat to state:** the Fixed-Share regret bound is for log-loss on the true sequence. Paper B scores on a lossy detection stream, so any bound claim must be qualified (see the novelty audit).

---

## Q3. Threats to novelty (2023–2026), in ranked order

**Direct threats (cite and differentiate; add as baselines where possible):**

1. **Tuong et al., ICOIN 2026 [tuong2026predictive]: same drone (DJI Mavic 3 Pro).**
   - Trained DDPG time-frequency predictor.
   - Paper B must cite it and state the trained-vs-training-free difference. Ideally report a DDPG-style baseline on the Mavic 3 Pro.
2. **Li et al., CNIOT 2026 [li2026short]: same public recording (DroneRFa Phantom 3).**
   - Trained CNN + attention, LP score 0.903.
   - Paper B reports that OTS loses to a TCN on Phantom 3, so this paper's number must be addressed directly; the metrics differ, so say so.
3. **Karoliny et al., ICC 2023 [karoliny2023predicting]: same public BLE dataset, training-free, exact prediction.**
   - Recovers CSA#2 fully.
   - Paper B cannot claim to be the first training-free hop predictor on real data, or the best on BLE. Frame it as generic vs protocol-specific.
   - Check whether Paper B's InSecTT results match those of a CSA#2 inversion. The current `BLERecovery` baseline implements CSA#1 only.
4. **Sherazi 2026 [sherazi2026predicting] (not peer reviewed): the closest conceptual overlap with Paper B's *observation model*.**
   - Passive receiver, missed receptions, label errors, next observed channel, top-1 metric, real BLE traces.
   - Reports that a trained model drops from 47.9% to 37.7% on held-out positions or devices. This is a cross-condition failure of a trained predictor, which supports Paper B but pre-empts "first to model missed detections in real hop prediction".
5. **Tao et al., ICML 2025 / ICLR 2026 [tao2025how; tao2026learning]: in-context prediction of unseen LCG/PCG generators.**
   - Pre-empts "zero-shot generator prediction".
   - Together with Strickland 2023 [strickland2023predicting] (identify LFSR family + out-of-library flag in ~25 samples), this bounds the "identify the generator, say unknown" claim to its sensor-aware, training-free, multi-family form.

**Threats to contribution 4, "trained nets collapse when tables change":**

6. Basak et al. 2024 [basak2024spectrum] and Zhu et al. 2023 [zhu2023deep] show that *transfer learning* carries trained predictors to unseen hop patterns and FH sets.
   - A reviewer will ask whether fine-tuning fixes the collapse.
   - Paper B should add a "fine-tune on k new hops" arm. Its CNN-LSTM baseline already pretrains and then fine-tunes; report it explicitly.
7. Thiele 2023 [thiele2023machine] and Hulpus 2026 [hulpus2026deep]: real measured UAV/FHSS prediction, with emitter counts not stated in the abstracts.
   - Read the full texts before claiming "largest".

**Lower threats / context:**

8. Protocol-sniffing precedent for the intercept-predict loop: BlueEar, Sarkar, Cheng TSCH, Shin, Kang.
9. Bhavsar 2026 [bhavsar2026jamming], an evaluation hazard in learned FH receivers. It supports Paper B's protocol care; it is not a threat.
10. RF foundation models (e.g. alphaXiv 2608.05793, Radio-FM) could in future claim zero-shot RF tasks. None found does hop prediction, and none is cited in the bib.

**Not found** (searched explicitly):
- any 2024–2026 paper doing *generic* (non-protocol-specific) training-free or zero-shot next-hop prediction on real data;
- any paper reporting explicitly that trained hop predictors fail when a drone's hop table changes.

Both remain open to our knowledge. The closest are Karoliny (training-free but BLE-specific) and Sherazi (held-out degradation, BLE, non-peer-reviewed).

---

## Actions for the writers

1. Fill in N (distinct real links) in the contribution-3 sentence. Count links, not recordings or sessions.
2. Obtain the full texts (institutional access) of basak2024spectrum, hulpus2026deep, thiele2023machine, li2026uav, tuong2026predictive and albazrqaoe2019practical. Record their emitter counts in the table above, and confirm none exceeds Paper B.
3. Add a CSA#2 inversion (Karoliny) baseline on InSecTT BLE, or state clearly why it is omitted.
4. Add a fine-tuning-after-table-change arm to answer items 6 and 7.
5. Replace "zero-shot" with "training-free, online" throughout; cite tao2025how as the closest in-context work.

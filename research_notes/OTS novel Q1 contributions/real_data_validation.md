# Real-Data Validation & Benchmark Opportunity for Passive FH Generator-ID (OTS/fhew)

Scope note: OTS watches ONE FH emitter through a lossy detection-level sensor (per-slot
detection set, detection prob P_d, per-channel false-alarm P_fa) and, from the detection
stream alone, (a) identifies the pseudo-random GENERATOR family (LFSR/LCG/weak-seed/
chaotic/Markov + none-of-the-above H_0), (b) predicts the next channel (falls to 1/M on a
keyed CSPRNG), (c) tracks mid-engagement algorithm switches, (d) forms conformal next-channel
sets. Its parameter ranges are calibrated to RFUAV Table 4 but it has NEVER touched real IQ
or real hop sequences. This file inventories real FH data, assesses the capture→hop-sequence→
identification pipeline, and proposes concrete real-data / benchmark contributions.

Verification status legend: [VERIFIED] fetched primary/authoritative page; [SECONDARY]
seen only via another paper/aggregator; [UNVERIFIED] could not confirm — check noted.

---

## KQ1: Which public datasets expose FH hop sequences or let you extract them?

### Takeaway
Exactly one open dataset is purpose-built to contain a **recoverable ground-truth hop
sequence** of a drone control link — **Vuorenmaa et al. (Tampere, Zenodo 4264467)** — and it
even comes with a natural periodic-vs-aperiodic split that maps onto OTS's "structured
generator vs H_0" distinction. A second tier (RFUAV, DroneRFa, DroneRFb, DRFF-R2, CageDroneRF)
ships raw IQ of the FHSS C2 link from which a hop sequence is extractable with modest signal
processing, but labels the data for drone *type/identity*, not the hop pattern. A large third
tier (original DroneRF, DroneDetect, CardRF, the RF-fingerprinting corpora) is fixed-channel /
activity-only and does NOT contain a recoverable hop pattern. BLE/Zigbee captures give a
*known* generator (BLE CSA#1/#2) and even a single-channel lossy-observer dataset that mirrors
OTS's sensor model.

### Cited Findings

**TIER 1 — recoverable ground-truth hop sequence (the prize)**

- **Vuorenmaa, Marin, Heino, Turunen, Riihonen (Tampere University); contrib. K. Pärlin (Rantelon). "Radio-Frequency Control and Video Signal Recordings of Drones." Zenodo, v1.0.1, 5 Nov 2020. DOI 10.5281/zenodo.4264467 [VERIFIED].** IQ-baseband recordings of **10 consumer/prosumer drones'** radio-control + video signals; interleaved int16 little-endian. Center freqs 2.44 GHz and 5.8 GHz (Yuneec Typhoon H at 5.7 GHz); "2G"/"5G" in filenames. **Sampling freq 120 MHz @2.44 GHz (120e6 samples = 1 s) and 200 MHz @5.8 GHz (100e6 samples = 0.5 s).** Anechoic chamber, drones on a turntable, controller beside drone, measurement antenna opposite. Models: DJI Inspire 2, Matrice 100, Matrice 210, Mavic Mini, Mavic Pro, Phantom 4, Phantom 4 Pro Plus, Parrot Disco, Parrot Mambo (+ Yuneec Typhoon H). Size ≈9 GB. — [Zenodo record](https://zenodo.org/records/4264467)
  - Verbatim: **"The published data are chosen in a way that a complete hopping sequence of the control signal is captured in each single recording, if possible."** For a few drones two (non-consecutive) recordings are given that can be combined to extract the sequence. **"Some drones also did not have a discernible pattern, or it was too long for our recording period."** — [Zenodo record](https://zenodo.org/records/4264467)
  - Independently characterized by the DRFF-R2 descriptor as "~9 GB, 10 UAVs/10 types, dual-band frequency-hopping signals acquired in controlled environments, 2.4/5.8 GHz, applicable to type classification + **frequency-hopping analysis**." — [arXiv:2603.00106v2, Table 1](https://arxiv.org/html/2603.00106v2)

**TIER 2 — raw IQ of the FHSS C2 link; hop sequence extractable, but labeled for type/ID**

- **RFUAV — "A Benchmark Dataset for UAV Detection and Identification." arXiv:2503.09033 [VERIFIED].** ≈1.3 TB raw complex IQ from **37 UAV types** (35 in the raw release), collected with USRPs, **100 MS/s complex sampling**, 2.4 & 5.8 GHz, XML metadata, open preprocessing tooling incl. utilities to synthesize controlled SNR. The paper's **Table 4** characterizes the FHSS control link per model: FHSBW (hop bandwidth), FHSDT (hop dwell/duration), FHSDC (duty-cycle/period), FHSPP (hop-pattern period), VSBW. Raw IQ supports "drone signal detection and identification directly on raw IQ data" (STFT/FFT/decode/demod). — [arXiv HTML](https://arxiv.org/html/2503.09033v2); [GitHub kitoweeknd/RFUAV](https://github.com/kitoweeknd/RFUAV); HF dataset `kitofrank/RFUAV`. Access: GitHub states raw data released; a HF commit history exists ([HF commit](https://huggingface.co/datasets/kitofrank/RFUAV/commit/7bf1c8e)). **License/exact gate: verify on the HF dataset card.** This is already OTS's calibration source — so re-using it for a *real-data run* is the most defensible continuity move.
- **DroneRFa — "A Large-scale Dataset of Drone RF Signals for Detecting Low-altitude Drones." J. Electronics & Information Technology (JEIT) 46(4):1147-1156, 2024 [SECONDARY/VERIFIED-metadata].** USRP-2955; drone↔remote-controller RF incl. FHSS C2. Reported as **24 classes** (9 outdoor flying + 15 indoor + 1 background) on the dataset page; DRFF-R2 Table 1 lists it as 16 UAVs/16 types, ~574 GB, 915 MHz/2.4/5.8 GHz; an unofficial Baidu mirror lists ScienceDB original ≈616 GB, 630 `.mat` files, 80 MSps, 2.4–2.48 GHz. — [DroneRFa summary](https://sinoailab.com/paper/dronerfa-a-large-scale-dataset-of-drone-radio-frequency-signals-for-detecting-low-altitude-dron-178414); [Baidu mirror readme](https://github.com/Star-hhy/DroneRFa-Dataset); [rfml-moe-hub metadata](https://github.com/r4d10n/rfml-moe-hub/blob/master/datasets/droneRFa.md). (Number/size discrepancies across sources — reconcile against the ScienceDB record before quoting.)
- **DroneRFb-DIR — "An RF Signal Dataset for Non-cooperative Drone Individual Identification." JEIT 47(3):573-581, 2025. DOI 10.11999/JEIT240804 [VERIFIED-metadata].** "First large-scale open-source RF dataset for non-cooperative drone individual identification": 6 drone types (18 individuals, 3 per type) + 1 background, urban LoS/NLoS + interference, 2.4 GHz, ~164 GB, 4,690 signal segments, annotated with individual identifiers and LoS/NLoS. — [JEIT page](https://jeit.ac.cn/en/article/doi/10.11999/JEIT240804); [summary](https://sinoailab.com/paper/dronerfb-dir-an-rf-signal-dataset-for-non-cooperative-drone-individual-identification-177554). Primary labels are device identity, not generator — hop sequence is extractable from raw IQ but not the headline task.
- **DroneRFx-FCSIQ — IEEE DataPort [VERIFIED-listing].** Derived from DroneRFa + DroneRFb-DIR: "detects, screens, and extracts IQ fragments corresponding to UAV **FCS (Flight Control Signal)** from raw complex baseband." I.e. someone has already done the detect-and-segment step on the FHSS bursts — a convenient pre-segmented input to a hop-sequence extractor. — [IEEE DataPort](https://ieee-dataport.org/documents/dronerfx-fcsiq)
- **DRFF-R2 — Zheng, Gao, Zhu, Huang, Jin, Matthaiou (Southeast Univ. + QUB). "A Multi-Scenario UAV RF Dataset with Real-World Acquisition and Signal Processing Benchmarking." Nature Scientific Data, s41597-026-08490-8, 2026; arXiv:2603.00106 [VERIFIED].** 26 UAVs/8 models, 2.4 & 5.8 GHz **dual-band frequency hopping + Wi-Fi interference**, Fs=100 MS/s, ~1.4×10^8 complex IQ/segment, 2× Ettus USRP-2943, 7 subsets, ~375 GB, multi-UAV co-channel, flight-state, cross-day/cross-receiver. **CC BY 4.0**, ScienceDB DOI 10.57760/sciencedb.36815. Headline task RFF/identity, but dual-band FH present. — [arXiv HTML](https://arxiv.org/html/2603.00106v2)
- **CageDroneRF (CDRF) — "A Large-Scale RF Benchmark and Toolkit for Drone Perception." arXiv:2601.03302, 2026 [VERIFIED].** 23 drone models / 39 classes, dual-environment (Faraday cage + outdoor), **raw I/Q + STFT spectrograms**, **20 MHz sampling rate** (deliberately narrow for edge-device feasibility — contrast RFUAV's 100 MS/s), YOLO detection toolkit with raw-IQ augmentation + SNR synthesis (AWGN/Rician/Rayleigh), domain-shift focus; explicitly discusses FHSS C2 params (hopping frequency/dwell/rate). Public: [GitHub DroneGoHome/U-RAPTOR-PUB](https://github.com/DroneGoHome/U-RAPTOR-PUB). — [arXiv HTML](https://arxiv.org/html/2601.03302v2). Note: 20 MHz < 83.5 MHz ISM band ⇒ **partial-band observation**, which is itself a realistic single-sensor limitation relevant to OTS's lossy model.
- **DRFF-R1 [SECONDARY]:** ~136 GB, 20 UAVs/7 models, 5.8 GHz, outdoor, Doppler-affected; RFF/individual-ID focus. — [arXiv:2603.00106v2, Table 1](https://arxiv.org/html/2603.00106v2)

**TIER — BLE / Zigbee (KNOWN generator; 2.4 GHz channel hopping)**

- **SDR4IoT BLE & Zigbee RF dataset — Zenodo 4639390 [VERIFIED-listing].** Raw IQ + demodulated BLE and Zigbee traffic, USRP N210, FED4Fire+ w-iLab.2 testbed, 2.4 GHz. — [Zenodo](https://zenodo.org/records/4639390); receiver code [Rtone/sdr4iot-zigbee-rx](https://github.com/Rtone/sdr4iot-zigbee-rx).
- **InSecTT BLE Channel Sniff Dataset — Zenodo 7152044 [VERIFIED-listing].** BLE measurements for a **single BLE channel** via SDR near several devices. Verbatim: "Since BLE uses channel hopping, not every message is detected if only a single channel is observed … we do not know the access address, the [channel map/hop]." — [Zenodo](https://zenodo.org/records/7152044). **This is an almost exact physical analogue of OTS's lossy single-sensor model** (partial detection of a hopper).
- Context: BLE uses 40 × 2 MHz channels with a **pseudo-random hop sequence defined by the Channel Selection Algorithm (CSA#1/CSA#2)**, keyed by the access address — i.e., a *publicly specified, reproducible generator* → known ground-truth generator for evaluation. — [SDR hacking notes](https://zerosday.com/post/sdr-hacking/sdr-hacking-supplemental-0593-advanced-ble-and-zigbee-observation)
- BLE device-fingerprinting corpus (31 BLE devices, raw IQ across days/locations/RX HW/channels) exists but is for *fingerprinting*, not hop recovery — [arXiv:2611.00332](https://arxiv.org/pdf/2611.00332).

**TIER — fixed-channel / activity-only (NOT FH-recoverable; use as contrast)**

- **DroneRF (Al-Sa'd, Al-Ali, Mohamed, Khattab, Erbad). "RF-based drone detection and identification using deep learning…" Future Generation Computer Systems, 2019; Mendeley DOI 10.17632/f4c2b4n755.1 [VERIFIED].** 2× NI-USRP-2943R covering the 2.4 GHz band; 3 drones (Parrot Bebop, Parrot AR, DJI Phantom) + background; modes off/on(+flying/video); ~40 GB, CC. Recorded as baseband activity segments for detection/mode classification — **no hop pattern recoverable.** — [project page](https://al-sad.github.io/DroneRF); [Mendeley](https://data.mendeley.com/datasets/f4c2b4n755/1); [data descriptor PMC6727013](https://pmc.ncbi.nlm.nih.gov/articles/PMC6727013)
- **DroneDetect (V2) (Swinney & Woods, 2021) [SECONDARY].** DJI-centric (Bluetooth/WiFi/OcuSync), 2.4 GHz, detection/classification. Not hop-sequence. — referenced in [s41597-026-71198-7 ref PDF](https://link.springer.com/content/pdf/10.1038/s41598-026-71198-7_reference.pdf)
- **CardRF (Cardinal RF) (Medaiyese et al.). IEEE DataPort DOI 10.21227/1xp7-ge95; arXiv:2107.04908 [VERIFIED-listing].** UAV (telemetry+control) + Bluetooth + WiFi RF, outdoor, >65 GB, captured with high-freq oscilloscope + directional grid antenna + LNA; for RF-based UAV detection/ID and **RF fingerprinting** (device hardware imperfections). Fixed-channel bursts — not hop-sequence. — [IEEE DataPort](https://dx.doi.org/10.21227/1xp7-ge95); [paper](https://arxiv.org/html/2107.04908)
- **"Drone Remote Controller RF Signal Dataset" — IEEE DataPort (open access) [VERIFIED-listing].** RF from RCs of different makes/models via oscilloscope + directional antenna + LNA; fingerprinting. — [IEEE DataPort](https://ieee-dataport.org/open-access/drone-remote-controller-rf-signal-dataset)
- Meta-resource: **kampfraum** aggregator indexes public drone-detection datasets (RF/acoustic/multimodal) with models/environment/size/license. — [GitHub gebruder/kampfraum](https://github.com/gebruder/kampfraum)

**Key scientific fact about real civil-drone FH (shapes what is honestly claimable)**

- "It is important to note that **the frequency sequence of FH signals is typically fixed in real-world civil UAV applications**. However, some communication systems conveying sensitive information may [use pseudo-random sequences]." — ["Fast and Reliable Detection of Multiple Narrowband FH Signals," PMC11314967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11314967). Corroborated by RFUAV's own finding that hop patterns repeat within 0.8–30.9 hops (median 7.3) for most models, 7 models showing no clear period — [OTS docs/grounding.md, from arXiv:2503.09033 Table 4].

### Inferences
- Only **Vuorenmaa** gives a hop sequence as an *intended, verifiable* artifact; everywhere else the hop sequence is an *emergent property of raw IQ* you must extract (STFT peak-tracking). The report should treat "recoverable hop sequence" as a spectrum: Vuorenmaa (designed-in) > RFUAV/DroneRFa/CDRF/DRFF-R2 (extractable from raw IQ) > DroneRFb-DIR (extractable but off-task) ≫ DroneRF/DroneDetect/CardRF/fingerprinting (not present).
- Because real civil drones mostly use **fixed/periodic** sequences, the honest real-data claim is about **next-hop prediction + periodic-structure identification + H_0 discrimination**, NOT "we recovered a DJI LFSR polynomial." True *generator-family* labels (LFSR vs LCG vs chaotic vs keyed-CSPRNG) only exist when you generate them yourself (semi-synthetic / BLE-CSA). This splits the validation cleanly: real drones validate prediction + H_0 + sensor model; semi-synthetic/BLE validate generator-family ID with ground-truth labels.
- Vuorenmaa's "some drones had no discernible pattern" is a ready-made real-data **H_0 positive-control set**: OTS should route those to H_0 and fall to ≈1/M on them.

### Gaps
- **RFUAV exact license / raw-data gate as of 2026-12:** GitHub historically said "raw free after acceptance"; DRFF-R2 calls it open-access. Confirm the HF dataset-card license before promising redistribution.
- **"Thiele et al. FHSS captures / Thiele 2023"** named in the assignment: I could not confirm a specific Thiele 2023 FHSS *dataset or paper*. The closest verified real-FHSS-link work is the NATO STO paper "Detection and Characterization of a UAS RF FHSS Communication Link" (STO-MP-MSG-SET-183, [PDF](https://publications.sto.nato.int/publications/STO%20Meeting%20Proceedings/STO-MP-MSG-SET-183/MP-MSG-SET-183-16.pdf)) — authorship not confirmed as Thiele. **Check the exact Thiele citation the assignment intends.**
- **"Li 2026 next-hop prediction on DroneRFa"** named in the assignment: not found. DroneRFa-based works I found are classification/fingerprinting (PeirceTriadicNet [MDPI drones 10/11/853], MD-Net [MDPI info 17/6/562], Zadoff-Chu RID [arXiv:2504.02844]), not next-hop prediction. **Treat the Li 2026 reference as UNVERIFIED.**
- DroneRFa headline counts/size differ across sources (24 classes vs 16 UAVs; 616 GB vs 574 GB) — reconcile with the ScienceDB primary record.

---

## KQ2: Realistic pipeline from a public capture to an OTS-consumable hop sequence; which dataset, and the honest expected result

### Takeaway
The pipeline is standard ES signal processing and modest: **raw IQ → STFT → per-time-slot
per-channel energy/CFAR detection → per-slot detection set (with a measurable P_d/P_fa traced
by sweeping the threshold against the high-SNR ground truth) → OTS identification / next-hop
prediction.** **Vuorenmaa** makes this feasible with the least effort and the cleanest ground
truth; RFUAV/DroneRFa scale it up. The honest headline: on **periodic DJI/Parrot controllers,
next-hop top-1 ≫ 1/M**, while **aperiodic drones correctly fall to H_0 / ≈1/M** — and the
*measured* detection ROC can be checked against OTS's RFUAV-derived ROC.

### Cited Findings
- OTS already *derives* the detection channel from an energy-detector ROC (non-central χ², time-bandwidth product FHSBW×FHSDT) over −20…+20 dB, giving P_d=0.5 at −12.5 dB and 0.9 at −10.5 dB at P_fa=0.01 — i.e., the front-end OTS assumes is exactly an energy detector per slot. So the extraction front-end and OTS's sensor model are already matched. — [OTS fhew/grounding.py and docs/grounding.md, grounded on arXiv:2503.09033 Table 4]
- The hop-structure parameters needed to set the channel grid (M), slot length (dwell FHSDT), and expected period are published per model in RFUAV Table 4 (dwell 0.25–10.73 ms, hop rate 30–538 Hz, non-overlapping channels 2–31 (median 17), pattern period 0.8–30.9 hops). — [OTS docs/grounding.md from arXiv:2503.09033]
- Vuorenmaa's anechoic high-SNR recordings mean the extracted hop sequence is essentially noise-free ground truth; you then *inject* controlled P_d/P_fa (or raise the detector threshold) to create the lossy detection stream OTS expects, and to trace a real ROC. — inference from [Zenodo 4264467] (anechoic chamber, turntable).
- Prior art that the "extract hop pattern from TFI" step works on FHSS: Jeon et al. segment a time-frequency image into hop regions, denoise by temporal marginalization, and read off the hopping pattern — [ICOIN 2025, DOI 10.1109/ICOIN63865.2025.10993178](https://store.computer.org/csdl/proceedings-article/icoin/2025/10993178/26JHNOhAU6Y); blind FHSS parameter/pattern estimation also demonstrated by [Khalaf et al., hal-05587432](https://hal.science/hal-05587432v1/document) and [STFT+PWVD joint estimation, IEEE 9391028](https://ieeexplore.ieee.org/document/9391028).
- Real-data next-hop *location* prediction on a real drone already exists: **Tuong, Nguyen-Trong, Dao, Cho. "Predictive Modeling of Frequency Hopping Signals via Deep Reinforcement Learning," ICOIN 2026** — a DDPG agent predicts future time-frequency locations, **trained on empirical signal data collected from a DJI Mavic 3 Pro**, for jamming. — [ICOIN 2026 B6-01 PDF](https://d2j16w31g89z0j.cloudfront.net/site/icoin2026/abs/B6-01.pdf). It predicts *where/when* the next hop is (regression), NOT *which generator* produced it and has no CSPRNG null — the exact gap OTS fills.

### Inferences / projected numbers (flagged as projections, not yet run)
- With FHSBW of a few MHz in the 2.4 GHz ISM band, M ≈ 10–40 non-overlapping channels ⇒ **1/M ≈ 2.5–10%**. For a periodic controller (period ≤ ~30 hops, as RFUAV Table 4 shows), once OTS's periodic/Markov experts lock, **top-1 next-hop should sit far above 1/M (projected 60–95% at high SNR)**; for the aperiodic Vuorenmaa drones, OTS should route to H_0 and sit at ≈1/M. This contrast (same pipeline, opposite outcomes) is the publishable real-data result.
- Measured P_d/P_fa: at anechoic SNR, P_d≈1 at low threshold; as the threshold rises the measured (P_fa, P_d) points should trace a curve close to OTS's derived energy-detector ROC — a direct **validation (or correction) of the simulator's grounding**, which is a stronger claim than "we ran on real data."
- Best first dataset = **Vuorenmaa** (least effort, cleanest truth, built-in H_0 set). RFUAV is the natural second (continuity with OTS's calibration; 37 models; lower per-recording SNR → exercises the lossy sensor more).

### Gaps
- Not every Vuorenmaa recording is FHSS with a short period (video links, and the "no discernible pattern" drones). Exact per-model period must be measured first; budget for drones that yield no usable sequence.
- The hop sequence is *extracted*, not independently labeled by the dataset authors → "ground truth" means "high-SNR STFT extraction, manually verified," which must be stated honestly.

---

## KQ3: Semi-synthetic known-generator OTA protocol — defensible, novel, and the minimal credible version

### Takeaway
Yes — transmitting **known generators** (LFSR/LCG/weak-seed/chaotic/Markov/keyed-CSPRNG)
over a real channel is the only way to get real-channel detection streams with **ground-truth
generator-family labels**, including a true **CSPRNG control that must fall to 1/M** (something
no captured drone can prove, because its real generator is proprietary/unknown). It is novel
because every existing generator-recovery result (Jeon et al.) is **simulation-only**. The
minimal credible version is a bench/cabled + indoor-OTA SDR capture; the scalable version uses
the free academic testbeds **POWDER** and **Colosseum**.

### Cited Findings
- Jeon et al.'s generation-polynomial (LFSR) recovery is explicitly **"Simulation results show…"** — no real channel. — [ICOIN 2025 abstract](https://store.computer.org/csdl/proceedings-article/icoin/2025/10993178/26JHNOhAU6Y). So a real-channel, ground-truth-labeled generator-ID evaluation is unoccupied.
- **POWDER** — "Platform for Open Wireless Data-driven Experimental Research": city-scale, remotely accessible, software-defined, X310 USRP radios; NSF PAWR; free for academic research. Automation via the **Shout** framework (TX/RX across nodes). — [powderwireless.net](https://powderwireless.net); [Shout/tx_rx_processing](https://github.com/npatwari/tx_rx_processing)
- **Colosseum** — open-access large-scale wireless testbed, 256 SDRs + a massive channel emulator (MCHEM) that can impose urban/mobility/multipath scenarios; also runs as a "digital twin." — [arXiv:2110.10617](https://arxiv.org/pdf/2110.10617); [digital-twin paper arXiv:2303.17063](https://arxiv.org/html/2303.17063v6). Lets you sweep *controlled* multipath/Doppler on a known-generator hop schedule.
- A real-world FHSS trace precedent exists for a different protocol: **LR-FHSS (LoRaWAN) real-world packet traces** — [arXiv:2312.13981](https://arxiv.org/html/2312.13981v1) — useful as an additional real-FHSS source and as evidence the community values real FHSS traces.
- BLE gives a *free, legal, ambient* known-generator source: CSA#2 is specified and reproducible; the single-channel InSecTT capture already embodies lossy observation. — [Zenodo 7152044](https://zenodo.org/records/7152044).

### Inferences
- **Minimal credible version:** generate hop schedules from each OTS generator → UHD/GNU Radio burst transmitter at drone-like dwell (0.25–10 ms) over M ISM channels → passive USRP/HackRF RX → energy detector → OTS. Run cabled (SMA loopback, attenuators) first (regulatory-safe, exact SNR control), then one indoor-OTA pass. This alone yields the first ground-truth-labeled real-channel generator-ID.
- **Scale/robustness version:** replay the same schedules on POWDER (true outdoor channels) and Colosseum (swept emulated multipath/mobility) to show identification + hops-to-identify degrade gracefully and the keyed-CSPRNG arm stays at 1/M within CI.
- Defensibility: because you own the generator, you can report *calibrated* metrics impossible with drones — exact hops-to-identify per family, exact CSPRNG indistinguishability, exact P_d/P_fa.

### Gaps
- Regulatory/RF-safety: intentional 2.4 GHz transmission needs ISM compliance / cabled / anechoic; document this. POWDER/Colosseum have their own transmit governance.
- Effort/learning curve for POWDER/Colosseum; account approval lead time.

---

## KQ4: A novel, adoptable open benchmark differentiated from existing RF-ML benchmarks

### Takeaway
The gap is clear: **no existing RF-ML benchmark targets identifying the pseudo-random
GENERATOR behind a single FH emitter's hop sequence from a lossy detection stream, with a
CSPRNG null and an H_0 class.** RFRL Gym is an RL/dynamic-spectrum-access *simulator*; RadioML
is modulation classification; the Turing Synthetic Radar Dataset / Deinterleaving Challenge is
*multi-emitter radar PDW separation*. A "PASS-FH" benchmark (passive FH generator-ID &
prediction) with a real+synthetic+semi-synthetic mix, a held-out red-team split, and
exploitability metrics is a genuinely new datasets/benchmarks contribution, and the Turing
dataset is the proven Q1 template to emulate structurally.

### Cited Findings
- **RFRL Gym (Virginia Tech).** "A Reinforcement Learning Testbed for Cognitive Radio Applications," arXiv:2401.05406 (Dec 2023); multi-agent extension arXiv:2410.21521 (2024); code [vtnsi/rfrl-gym](https://github.com/vtnsi/rfrl-gym). Purpose: training RL agents for **dynamic spectrum access / jamming** in a *simulated* spectrum. — [arXiv abstract](http://arxiv.org/abs/2401.05406v1). Different task (control/RL, not passive generator inference) and no real data.
- **Turing Synthetic Radar Dataset (TSRD) + Turing Deinterleaving Challenge (TDC)** (Alan Turing Institute, Defence AI). "The Turing Synthetic Radar Dataset: A dataset for pulse deinterleaving," arXiv:2602.03856 (Jan 2026); HF [alan-turing-institute/turing-synthetic-radar-dataset](https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset); [challenge repo](https://github.com/alan-turing-institute/turing-deinterleaving-challenge). 6000 pulse trains over 2 receiver configs, >4 billion pulses; benchmark for **separating interleaved PDWs from multiple radar emitters**. Synthetic. — the structural model (synthetic corpus + public challenge + HF hosting + unified metrics) to copy; the *task* (multi-emitter deinterleaving) is orthogonal to single-emitter generator-ID.
- RadioML (DeepSig 2016/2018) is the field's canonical benchmark but for **modulation recognition** — not sequence/generator inference. [general knowledge; verify DeepSig page if cited].
- Exploitability framing (predict-to-jam) is live and real-data: Tuong et al. ICOIN 2026 predict FH locations to jam a DJI Mavic 3 Pro — [B6-01 PDF](https://d2j16w31g89z0j.cloudfront.net/site/icoin2026/abs/B6-01.pdf) — so an "exploitability" metric (how much a predictor beats 1/M at the jamming task) is well-motivated.

### Inferences — what makes it Q1, not "yet another gym"
- **Task definitions (new):** (T1) generator-family classification incl. H_0; (T2) next-hop top-1 prediction; (T3) mid-engagement algorithm-switch detection/latency; (T4) conformal next-channel set with guaranteed coverage.
- **Data mix (new):** real split (hop/detection streams extracted from Vuorenmaa/RFUAV/DroneRFa), synthetic split (OTS generator simulator + sensor model), semi-synthetic split (KQ3 OTA known-generator), each shipped as **compact channel-index + per-slot-detection tables (CSV/NPZ), not TB of IQ** → adoptable; plus the energy-detector front-end so raw-IQ users regenerate streams.
- **Held-out red-team split (new):** unseen generators, keyed CSPRNG, and algorithm switches, to test generalization AND enforce the CSPRNG impossibility control.
- **Metrics (new, with the right null):** top-1 vs 1/M (the correct chance baseline), CSPRNG-control indistinguishability (CI around 1/M), P_d/P_fa sweep (robustness to the lossy sensor), **hops-to-identify** (sample efficiency), conformal coverage/size, and **exploitability** (predictor's jam-hit-rate gain over 1/M).
- Baselines to ship: 1/M random; n-gram/Markov predictor; Berlekamp–Massey/LFSR estimator (Jeon-style); OTS mixture. Expected leaderboard shape: OTS wins on structured families, **ties 1/M on keyed CSPRNG as it must**, aperiodic→H_0.

### Gaps
- Redistribution licensing of derived real sequences (Vuorenmaa/RFUAV/DroneRFa): confirm each source license permits sharing *derived channel-index tables* (CC BY for DRFF-R2 is clear; RFUAV/DroneRFa need checking). Fallback: ship extraction scripts + pointers.

---

## KQ5: Where real data creates a genuinely NEW scientific result (not just "we also ran on real data")

### Takeaway
Three places: (1) **first measurement of the real detection-channel statistics of drone
FHSS** (P_d(SNR), P_fa, dwell jitter, missed/extra-hop rates) and a demonstration that OTS's
**sensor-aware likelihood beats a sensor-naive identifier on real streams**; (2)
**generator/structure identification survives real multipath + timing jitter** (and the
aperiodic-drone H_0 control holds); (3) **a quantified simulator↔reality gap** that either
validates or corrects OTS's RFUAV-derived ROC grounding.

### Cited Findings
- OTS's central methodological claim is a *sensor-aware* likelihood derived from an energy-detector ROC; it is currently only ever exercised against its own simulator. — [OTS fhew/grounding.py; docs/grounding.md]. No published work measures real drone FHSS *detection-level* statistics (P_d/P_fa/jitter) and feeds them to a generator identifier — the detection-vs-reality link is assumed everywhere (incl. Jeon et al.'s clean-TFI assumption — [ICOIN 2025](https://store.computer.org/csdl/proceedings-article/icoin/2025/10993178/26JHNOhAU6Y)).
- Real drone FH is predictable enough to exploit (Tuong et al. DDPG on DJI Mavic 3 Pro — [B6-01](https://d2j16w31g89z0j.cloudfront.net/site/icoin2026/abs/B6-01.pdf)), and mostly periodic in civil use ([PMC11314967](https://pmc.ncbi.nlm.nih.gov/articles/PMC11314967)); so an ablation "sensor-aware vs naive on real periodic drones" has a real signal to separate.
- Real captures carry the imperfections a simulator omits — multipath (Colosseum MCHEM scenarios [arXiv:2110.10617]), Doppler (DRFF-R1), cross-receiver/cross-day drift (DRFF-R2 [arXiv:2603.00106v2]) — giving concrete stressors for a robustness result.

### Inferences
- The strongest *new science* is the pairing: measure real P_d/P_fa/jitter → show (a) the sensor-aware likelihood's advantage is real (ablation), and (b) the simulator is optimistic/pessimistic by a quantified margin. That reframes the paper from "we validated on real data" to "we measured the quantity everyone assumed and showed the model's key mechanism matters in reality."

### Gaps
- Measuring a true P_d/P_fa needs ground-truth hop timing; feasible in Vuorenmaa (anechoic) and in the semi-synthetic OTA (you own the schedule), harder in lower-SNR field sets.

---

## SYNTHESIZED PROPOSALS (concrete, novel, testable)

Ranked. P1 and P3 are the primary Q1 levers; P2 supplies ground-truth generator labels; P4 is
the pointed "new-science" result (can stand alone or augment P1).

### P1 — "FH-GEN-REAL": first real-channel generator-structure ID + next-hop prediction on recoverable drone hop sequences
1. **One-line claim.** OTS runs, for the first time, on *real over-the-air drone FH hop sequences with recoverable ground truth*, predicting next hop at top-1 ≫ 1/M on periodic controllers while correctly routing aperiodic emitters to H_0.
2. **Contribution.** A reproducible pipeline (raw IQ → STFT → per-slot CFAR detection → hop-channel sequence → OTS ID/prediction/conformal sets) + the first measured real-data numbers: per-drone structure-ID, hops-to-identify, top-1 next-hop vs 1/M, conformal coverage/size, and a *measured* per-channel ROC traced by threshold sweep.
3. **Dataset(s).** **Vuorenmaa (Zenodo 4264467)** — designed-in complete hop sequences + a built-in periodic/aperiodic (H_0) split; **RFUAV (arXiv:2503.09033)** and **DroneRFa** for scale and lower-SNR stress. (DroneRFx-FCSIQ gives pre-segmented FCS bursts to shortcut detection.)
4. **Test/build plan.** Extract hop sequence per recording (high-SNR STFT peak-track = ground truth, manually verified); set M/dwell from RFUAV Table 4 / measured FHSBW; sweep detector threshold to trace real (P_fa,P_d); feed detection stream to OTS. Baselines: 1/M, n-gram/Markov, Jeon-style LFSR/TFI estimator, Tuong-style location regressor. **Expected (projection):** periodic DJI/Parrot controllers top-1 ≈ 60–95% vs 1/M ≈ 2.5–10%; aperiodic drones ≈ 1/M → H_0; measured ROC ≈ OTS's derived energy-detector ROC.
5. **Q1 significance + venue.** Converts OTS from simulation-only to first-real-data; IEEE TIFS / TAES / Trans. Cognitive Comms & Networking, or ICASSP / MILCOM.
6. **Feasibility/risk.** **HIGH feasibility**: ~9 GB open data, SP + existing OTS, modest compute. Risks: extracted (not labeled) ground truth → state honestly; some recordings not usably periodic; grid/M choice sensitivity.

### P2 — "GEN-OTA": semi-synthetic known-generator over-the-air corpus → first *labeled* real-channel generator-family ID with a CSPRNG control
1. **One-line claim.** Transmitting LFSR/LCG/weak-seed/chaotic/Markov/keyed-CSPRNG hop schedules over a real channel yields the first ground-truth-*labeled* real-channel generator-ID, with a CSPRNG arm provably at 1/M.
2. **Contribution.** The protocol + released corpus + the result that OTS's identification accuracy/hops-to-identify degrade gracefully anechoic→multipath→mobility while the keyed-CSPRNG arm stays indistinguishable from uniform.
3. **Dataset(s).** Self-collected (USRP/HackRF cabled + indoor OTA — minimal); scaled on **POWDER** (X310 + Shout) and **Colosseum** (MCHEM swept multipath/mobility). Free academic testbeds.
4. **Test/build plan.** Generator → channel schedule → UHD/GNU Radio burst TX at 0.25–10 ms dwell over M ISM channels → passive RX energy detector → OTS. Sweep SNR/P_fa and channel scenario. Metrics: ID accuracy, hops-to-identify vs SNR/multipath, CSPRNG top-1 CI around 1/M, conformal coverage. Baseline: Jeon TFI/LFSR, 1/M. **Expected:** structured families identified within bounded hops; CSPRNG ≈ 1/M within CI; multipath/jitter raises hops-to-identify without breaking family ID.
5. **Q1 significance + venue.** Only way to get *true generator labels* on a real channel (drones can't, generator is proprietary) → isolates the mechanism. MILCOM / IEEE TIFS; corpus to IEEE DataPort.
6. **Feasibility/risk.** **MEDIUM**: needs SDR or testbed account. Risks: RF-regulatory (cabled/anechoic/ISM-compliant), testbed learning curve/approval lead time.

### P3 — "PASS-FH Bench": an open benchmark for Passive FH generator-ID & next-hop prediction
1. **One-line claim.** A reproducible benchmark defining the passive-FH generator-ID/prediction task over a real + synthetic + semi-synthetic mix, with a held-out red-team split and the correct CSPRNG null — differentiated from RFRL Gym, RadioML, and Turing's radar deinterleaving.
2. **Contribution.** Task defs (T1 family-ID incl. H_0; T2 next-hop; T3 switch-detection; T4 conformal sets) + compact hop/detection-stream data (CSV/NPZ, not TB of IQ) + metrics (top-1 vs 1/M, CSPRNG control, P_d/P_fa sweep, hops-to-identify, conformal coverage, exploitability) + baselines + an energy-detector front-end for raw-IQ regeneration.
3. **Dataset(s).** Real (Vuorenmaa/RFUAV/DroneRFa-derived streams) + synthetic (OTS simulator) + semi-synthetic (P2). Red-team split: unseen generators, keyed CSPRNG, algorithm switches.
4. **Test/build plan.** Ship data + harness + leaderboard; baselines 1/M, Markov/n-gram, Berlekamp–Massey/LFSR, OTS mixture. **Expected:** OTS leads on structured families, ties 1/M on CSPRNG (as required), aperiodic→H_0; sample-efficiency (hops-to-identify) separates methods.
5. **Q1 significance + venue.** NeurIPS Datasets & Benchmarks / Nature Scientific Data / IEEE DataPort + venue paper. Fills a task no RF benchmark covers; structurally modeled on the Q1-grade Turing TSRD/TDC.
6. **Feasibility/risk.** **MEDIUM-HIGH**: mostly curation + harness, leverages OTS. Risks: adoption; redistribution licensing of derived real sequences (ship scripts+pointers if blocked).

### P4 — "SENSOR-AWARE-IS-REAL": measuring real drone FHSS detection statistics + the sim↔reality gap
1. **One-line claim.** The real per-channel detection statistics of drone FHSS make OTS's sensor-aware likelihood beat a sensor-naive identifier on real streams, and we quantify how optimistic the simulator is.
2. **Contribution.** (i) First measurement of real drone FHSS detection-channel stats (P_d(SNR), P_fa, dwell jitter, missed/extra-hop rates) via a calibrated energy detector; (ii) ablation sensor-aware vs sensor-naive on real streams; (iii) a simulator↔reality gap table that validates/corrects the RFUAV-derived ROC.
3. **Dataset(s).** Vuorenmaa (anechoic, clean truth) + semi-synthetic OTA (owned schedule) for exact P_d/P_fa; RFUAV for lower-SNR behavior.
4. **Test/build plan.** Threshold-sweep the detector against ground-truth hop timing to measure (P_fa,P_d); run OTS with vs without the sensor-aware term; tabulate real-vs-simulated identification/prediction. **Expected:** sensor-aware gives a measurable edge (fewer hops-to-identify / higher accuracy at matched P_fa); simulator mildly optimistic by a quantified margin.
5. **Q1 significance + venue.** Reframes "ran on real data" into "measured the assumed quantity and proved the mechanism matters." IEEE Trans. SP / TAES / ICASSP. Can be a section of P1.
6. **Feasibility/risk.** **HIGH** given P1's pipeline. Risk: true P_d/P_fa needs ground-truth timing (fine in anechoic/semi-synthetic, harder in field sets).

---

## Cross-cutting notes for the report-writer
- Clean three-way split to assert throughout: **needs real data** (P1, P4 — sensor stats, multipath survival, prediction on real drones); **validated semi-synthetically with ground-truth generator labels** (P2 — family-ID, CSPRNG control); **simulator-only** (everything OTS does today; also the entire prior generator-recovery literature, incl. Jeon et al.).
- Strongest single, lowest-risk first result: **P1 on Vuorenmaa** (open ~9 GB, built-in H_0 set, continuity with OTS's RFUAV calibration). Pair with P4 for the "new-science" framing and P3 to bank a datasets/benchmarks paper.
- The competitive landscape to cite for differentiation: Jeon et al. ICOIN 2025 (LFSR recovery, **sim-only**, clean-TFI, single family); Tuong et al. ICOIN 2026 (real DJI Mavic 3, **location prediction for jamming**, no generator/CSPRNG); RFRL Gym (RL/DSA sim); Turing TSRD/TDC (multi-emitter radar deinterleaving). OTS's niche = **sensor-aware generator-family ID (+H_0, +CSPRNG null, +switch tracking) from a lossy detection stream on real data** — unoccupied.

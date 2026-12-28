# Q1 positioning, real-data validation and alternative research tracks for passive FH-emitter inference

Scope: venue fit and evidence bar, exemplar papers, open datasets and testbeds, RF foundation-model trends, saturation of six candidate tracks, reviewer objections, and a ranked recommendation. This note does not restate the 2026-11-21 and 2026-12-07 surveys. It goes beyond them on venues, real data, hardware, legal limits and track saturation.

Method and caveats:
- Quartiles come from the SCImago SJR **2025** edition (Scopus data), returned by the Researchfasttrack `get_journal_profile` tool. Clarivate JCR quartiles and impact factors are not available through any open API, so none are given here. Check them on the Master Journal List (mjl.clarivate.com) or in JCR before submitting.
- Direct fetching of arxiv.org and zenodo.org failed in this session: those hosts are not on the session's network allowlist. Facts about arXiv and Zenodo items therefore come from search-engine summaries of those pages and are marked "(search summary)". Allow those hosts to verify them first-hand.
- DOIs marked "Crossref-verified" were checked with `verify_reference` or `get_paper`.

---

## Q1. Which Q1 journals fit, and what is each one's evidence bar?

### Takeaway
Nine IEEE titles plus Elsevier *Signal Processing* are Q1 in SJR 2025 and fit at least one framing of this work. The best fits are **IEEE TIFS** (security and adversarial-inference framing), **IEEE TSP** (sequential-inference methods), **IEEE TAES** (ESM/EW application) and **IEEE TMLCN/TCCN** (model-based ML framing). **Digital Signal Processing** and **IET Radar, Sonar & Navigation** are *not* Q1 in SJR 2025. **Defence Technology** and the **Chinese Journal of Aeronautics** are Q1 only in mechanical, materials or aerospace categories, which makes them weak fits for a signal-inference paper. In the searches, no 2022–2026 Q1-journal paper had FH next-hop *prediction* as its main contribution: such papers sit in MDPI *Electronics*, IEICE letters and conferences. That leaves the niche open, but it also shows reviewers at Q1 journals have not yet accepted it as a stand-alone topic.

### Cited Findings

**SCImago SJR 2025 profile of each candidate venue** (SJR value, best quartile, categories):

| Venue | SJR 2025 | Quartile (SJR 2025) and categories | Route / APC | Source |
|---|---|---|---|---|
| IEEE TIFS | 2.193 | Q1: Computer Networks & Communications; Safety, Risk, Reliability & Quality | Hybrid, OA optional $2,645 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=4000149002&tip=sid) |
| IEEE TSP | 1.790 | Q1: Electrical & Electronic Eng.; Signal Processing | Hybrid, $2,645 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=17391&tip=sid) |
| IEEE TAES | 1.647 | Q1: Aerospace Eng.; Electrical & Electronic Eng. | Hybrid, $2,645 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=17336&tip=sid) |
| IEEE TWC | 3.684 | Q1: Applied Math.; CS Applications; Electrical & Electronic Eng. | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=18933&tip=sid) |
| IEEE TCOM | 2.973 | Q1: Electrical & Electronic Eng. | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=18931&tip=sid) |
| IEEE JSAC | 6.496 | Q1: Computer Networks & Comms; Electrical & Electronic Eng. | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=18902&tip=sid) |
| IEEE TCCN | 2.359 | Q1: Artificial Intelligence; Computer Networks & Comms; Hardware & Architecture | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100854831&tip=sid) |
| IEEE TMLCN | 1.267 | Q1 in all five categories (AI; Comp. Networks; CS Applications; Signal Processing; Software) | Fully OA, $2,075 required | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21101348159&tip=sid) |
| IEEE TVT | 2.052 | Q1 (incl. Aerospace Eng.; Comp. Networks; Electrical & Electronic Eng.) | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=17393&tip=sid) |
| IEEE IoT Journal | 2.144 | Q1 (incl. Signal Processing; Comp. Networks) | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100338350&tip=sid) |
| IEEE OJ-COMS | 1.723 | Q1: Computer Networks & Comms | Fully OA, $2,075 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21101070921&tip=sid) |
| IEEE TMC (for a Bluetooth/system track) | 2.397 | Q1: Comp. Networks; Electrical & Electronic Eng.; Software | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=25038&tip=sid) |
| IEEE Trans. Information Theory | 1.323 | Q1: CS Applications; Information Systems; Library & Information Sciences | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=15107&tip=sid) |
| Signal Processing (Elsevier) | 0.797 | Q1: Signal Processing; Electrical & Electronic Eng.; CV & Pattern Recognition (Q2 in Control & Systems Eng., Software) | Hybrid, $2,920 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=25548&tip=sid) |
| Digital Signal Processing (Elsevier) | 0.713 | **Q2 in every category** | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=24306&tip=sid) |
| Chinese Journal of Aeronautics | 1.404 | Q1: Aerospace Eng.; Mechanical Eng. only | Hybrid | [SCImago](https://www.scimagojr.com/journalsearch.php?q=13831&tip=sid) |
| Defence Technology | 1.010 | Q1 only in Ceramics & Composites, Computational Mechanics, Mechanical Eng., Metals & Alloys | Fully OA | [SCImago](https://www.scimagojr.com/journalsearch.php?q=21100823385&tip=sid) |
| IET Radar, Sonar & Navigation | 0.418 | **Q2**: Electrical & Electronic Eng. | Fully OA, $2,600 | [SCImago](https://www.scimagojr.com/journalsearch.php?q=5700165202&tip=sid) |
| IEEE/ACM Trans. Networking | – | Not found in SCImago 2025 by the tool; check scimagojr.com directly | Hybrid | [OpenAlex](https://openalex.org/S62238642) |

**Recent (2023–2026) papers close to this work, by venue**
- **TIFS:** Zhang & Wu (2025) model multiple cooperative jammers against a DRL-based FH user as a one-leader multi-follower Stackelberg game. They prove equilibrium existence through a potential game and approach the equilibrium with hierarchical DRL. The evaluation is simulation only. [doi:10.1109/tifs.2025.3604229](https://doi.org/10.1109/tifs.2025.3604229) (Crossref-verified). Boroujeni, de Abreu, Köpsell et al. (2026) design random frequency and PRI agility, keyed by channel-reciprocity key generation, "significantly hindering passive adversaries' ability to estimate radar parameters". This is the defender-side mirror of passive FH inference. [doi:10.1109/tifs.2026.3680069](https://doi.org/10.1109/tifs.2026.3680069)
- **TSP:** Fan, Jiu, Pu, Li, Li & Liu (2024), "Sensing Jamming Strategy From Limited Observations: An Imitation Learning Perspective", vol. 72, pp. 4098–4114. [doi:10.1109/tsp.2024.3443121](https://doi.org/10.1109/tsp.2024.3443121) (Crossref-verified). Older theory-led EW-inference exemplars in TSP: Krishnamurthy, Angley, Evans & Moran (2020), identifying cognitive radars through revealed preferences, [doi:10.1109/tsp.2020.3013516](https://doi.org/10.1109/tsp.2020.3013516); and Mattila, Rojas, Krishnamurthy & Wahlberg (2020) on inverse filtering for HMMs in counter-adversarial systems, [doi:10.1109/tsp.2020.3019177](https://doi.org/10.1109/tsp.2020.3019177).
- **TAES:** Kim, Jang & Yoon (2025) estimate LFSR spreading codes in non-cooperative settings by decimating an initial estimate and running Berlekamp–Massey on the subsequences. Validation is "through simulations" with accuracy and complexity analysis. [doi:10.1109/taes.2025.3551684](https://doi.org/10.1109/taes.2025.3551684). The same group followed up with Choi & Yoon (2026) on refining blind spreading-sequence estimation. [doi:10.1109/taes.2026.3660238](https://doi.org/10.1109/taes.2026.3660238). Li et al. (2022, TAES), "Deep-learning Hopping Capture Model for Automatic Modulation Classification", 44 citations. [Consensus record](https://consensus.app/papers/details/w:33305bed-0a0b-4059-99b3-fa1441938671/)
- **TWC:** Huynh et al. (2022) defeat super-reactive jammers by deception: modelling, an ML detector benchmarked against the maximum-likelihood detector, and theoretical analysis plus simulation. [doi:10.1109/twc.2022.3158189](https://doi.org/10.1109/twc.2022.3158189)
- **TCOM:** Hui et al. (2026), a semantic-aware FH framework for covert communications. [doi:10.1109/tcomm.2026.3716994](https://doi.org/10.1109/tcomm.2026.3716994). Wen et al. (2026), ICWLM, an in-context-learning wireless large model. [doi:10.1109/tcomm.2026.3655778](https://doi.org/10.1109/tcomm.2026.3655778)
- **JSAC:** Zhou et al. (2025), SpectrumFM, a spectrum foundation model pre-trained with masked reconstruction and *next-slot signal prediction*. [doi:10.1109/jsac.2025.3644783](https://doi.org/10.1109/jsac.2025.3644783)
- **TCCN:** Zhou et al. (2025), federated multi-agent DRL moving-target defence for UAV swarms, with frequency hopping as one of the moving-target actions. [doi:10.1109/tccn.2025.3630007](https://doi.org/10.1109/tccn.2025.3630007)
- **OJ-COMS (Q1, open access):** Cheng et al. (2025), DRL anti-jamming for fast FH systems, 39 citations. [Consensus record](https://consensus.app/papers/details/w:6dfb02f4-89c9-4e84-8957-f298fb5c08fe/). Lancho et al. (2025), "RF Challenge: The Data-Driven Radio Frequency Signal Separation Challenge". [Consensus record](https://consensus.app/papers/details/w:2489a72f-4fdb-4c06-9114-953f283060fe/)
- **IET RSN (Q2):** Xiao et al. (2026), an attention actor-critic FH strategy for radar anti-jamming, simulated against sweep and spot jamming and compared with DQN, DDQN, SARSA and PPO variants. [doi:10.1049/rsn2.70268](https://doi.org/10.1049/rsn2.70268)
- **Where FH next-hop prediction papers appear:** Zhu et al. (2023) CNN-GRU hop recovery in MDPI *Electronics* ([doi:10.3390/electronics12030496](https://doi.org/10.3390/electronics12030496)); Zhong et al. (2024) TCN-GRU in an *IEICE Trans. Fundamentals* letter ([J-STAGE](https://www.jstage.jst.go.jp/article/transfun/E107.A/9/E107.A_2023EAL2095/_article/-char/en)); Zhang et al. (2025) multi-UAV incremental learning in a CCIS volume ([doi:10.1007/978-981-96-2186-6_2](https://doi.org/10.1007/978-981-96-2186-6_2)); Hulpus et al. (2026) FHSS occupancy prediction for UAV C2 at ICASC ([doi:10.1109/icasc71360.2026.11815721](https://doi.org/10.1109/icasc71360.2026.11815721)). A web search for transformer-based FH prediction in IEEE Transactions (2024–2025) found none ([search summary; closest hit was IEICE](https://www.jstage.jst.go.jp/article/transfun/E107.A/9/E107.A_2023EAL2095/_article/-char/en)).

**Author-guideline facts found**
- TAES: "no limit on the number of manuscript pages", but "unnecessarily long manuscripts may receive unfavorable reviews"; accepted regular papers pay $200 per printed page beyond 10. [AESS author information](https://ieee-aess.org/publications/transactions-aes/author-information)
- TMLCN "particularly encourages the submission of papers that simultaneously advance both the fields of machine learning and wireless networking". It encourages, but does not require, sharing code and data through Code Ocean. [TMLCN information for authors](https://comsoc.org/publications/journals/ieee-tmlcn/ieee-transactions-machine-learning-communications-and-networking-information-authors)
- IEEE-wide policy encourages authors to share data and code "to facilitate verification and reproducibility". [IEEE Access reproducibility page](https://ieeeaccess.ieee.org/authors/reproducibility/)

### Inferences
- **Fit ranking for the current material:**
  1. TIFS: adversarial inference, PRF impossibility, abstention, privacy and tracking angle. Accepts simulation-plus-theory jamming games (Zhang & Wu 2025).
  2. TSP: sequential identification through a detection channel, anytime-valid stopping, learning-rule identifiability. Needs a method or theory result that stands outside FH.
  3. TAES: the ESM community. Accepts simulation-only non-cooperative estimation papers with analysis (Kim et al. 2025).
  4. TMLCN or TCCN, if the work is framed as model-based online ML with calibrated uncertainty.
  5. Elsevier *Signal Processing* as the Q1 fallback with the lowest bar.
  - OJ-COMS is a Q1 open-access fallback for comms-flavoured versions.
- **Drop from the Q1 list:** *Digital Signal Processing* and IET RSN (Q2 in SJR 2025). *Defence Technology* and CJA are Q1 only through non-signal-processing categories. Some institutions count any Q1 category, but a reviewer pool there is unlikely to value sequential-inference theory.
- **The evidence bar:**
  - Q1 IEEE transactions in this area accept simulation-only work only when it has either a formal result (equilibrium existence, convergence or complexity analysis, bounds) or a clearly new problem formulation, together with several strong baselines, adaptive ones included.
  - A 6-page conference draft needs roughly double the length, at least one non-trivial theorem whose proof is not a textbook restatement, and baselines from the venue's own literature (Kim 2025 for TAES, Fan 2024 and Krishnamurthy 2020 for TSP, Zhang & Wu 2025 for TIFS).

### Gaps
- JCR 2024/2025 impact factors and JIF quartiles: not obtainable via open APIs, and not verified.
- TIFS, TSP, TCCN and TMLCN page limits and overlength charges: not found in this session; check the IEEE Author Center.
- IEEE/ACM ToN's SJR 2025 status: the tool could not find it.
- No TMLCN paper close to FH-EW was found, so the TMLCN fit is judged from its scope only.

---

## Q2. Exemplar Q1 papers (2022–2026), and what made each publishable

### Takeaway
Accepted papers combine one formal result or new problem formulation with a broad baseline set and, where possible, real measurements. Simulation-only papers get into TIFS, TAES and TWC when the theory is real (equilibria, ML-optimality comparisons, complexity). Hop-recovery *systems* papers (Bluetooth, TSCH) are accepted on the strength of real devices and real captures, plus a countermeasure.

### Cited Findings
1. **Zhang & Wu, IEEE TIFS 2025, vol. 20, pp. 9220–9234** ([doi](https://doi.org/10.1109/tifs.2025.3604229)). One-leader multi-follower Stackelberg game; equilibrium existence proved through a potential game; HDRL solver. Baselines: traditional, reactive, DRL non-cooperative and multi-tone intelligent jamming, with reported gains of +35 %, +20 % and +15 %. It also tests against an opponent-modelling best-response user. Simulation only.
   - Publishable because of a theorem, a learned solver and an adaptive opponent among the baselines.
2. **Fan et al., IEEE TSP 2024** ([doi](https://doi.org/10.1109/tsp.2024.3443121)). The 2026-12-07 survey (row 75) describes it as learning a jammer's *policy* by behaviour cloning or GAIL from limited observations, without identifying its learning algorithm.
   - Publishable because it poses a new SP problem: inferring an adversary's strategy from sparse observations.
3. **Kim, Jang & Yoon, IEEE TAES 2025, vol. 61(4), pp. 10904–10912** ([doi](https://doi.org/10.1109/taes.2025.3551684)). Non-cooperative LFSR spreading-code estimation using the code's inherent linear relation, decimation and Berlekamp–Massey; simulation with an accuracy and complexity analysis.
   - Publishable as a classical algebraic idea applied to a non-cooperative EW estimation problem, with analysis. This is closest to OTS's recovery experts, and it shows TAES accepts this kind of work without real data.
4. **Boroujeni et al., IEEE TIFS 2026** ([doi](https://doi.org/10.1109/tifs.2026.3680069)). Frequency and PRI agility keyed by channel-reciprocity key generation to defeat passive parameter estimation; evaluated through ambiguity functions and BER.
   - Publishable as defender-side design with a security model. It is the template for track (iii).
5. **Huynh et al., IEEE TWC 2022** ([doi](https://doi.org/10.1109/twc.2022.3158189)). Deception against super-reactive jammers; an LSTM detector benchmarked against the maximum-likelihood detector; "simulation and theoretical results".
   - Publishable because of a system model, analysis, and a learned method compared with the optimal detector.
6. **Zhou et al., SpectrumFM, IEEE JSAC 2025** ([doi](https://doi.org/10.1109/jsac.2025.3644783)). Large-scale IQ pre-training with masked reconstruction and next-slot prediction; four downstream tasks (AMC +12.1 %, WTC +9.3 %, spectrum sensing AUC 0.97 at −4 dB, anomaly detection +10 %).
   - Publishable because of scale and multi-task, multi-benchmark breadth.
7. **Albazrqaoe, Huang & Xing, BlueEar, IEEE/ACM ToN 2019, vol. 27(1), pp. 71–84** (outside the window; canonical system exemplar) ([doi](https://doi.org/10.1109/tnet.2018.2880970)). Dual-radio sniffer that learns the hopping sequence of indiscoverable Bluetooth piconets and predicts adaptive (AFH) hopping. Packet capture rate above 90 % "consistently in real-world environments", plus a countermeasure that cuts capture to 20 %.
   - Publishable because of a real prototype, real interference, and attack plus defence.
8. **Cheng, Shi & Sha, ACM Trans. Internet Technology 2020, vol. 20(3)** (outside the window; conference precursor at IoTDI 2019) ([doi](https://doi.org/10.1145/3372881)). Reverse-engineers TSCH channel-hopping sequences and graph routes by "silently observing the transmission activities", with case studies on Orchestra and WirelessHART implementations.
   - Publishable as the first systematic vulnerability study under realistic settings.
9. **Karoliny, Blazek, Springer & Bernhard, IEEE ICC 2023, pp. 1756–1761** (a conference paper, so not a Q1 journal, but the closest technical neighbour) ([doi](https://doi.org/10.1109/icc45041.2023.10278628)). Passively estimates connection parameters of *multiple* unknown BLE connections and predicts their future channel access, validated "with measurements".
10. **Cheng et al., IEEE OJ-COMS 2025** (Q1, open access). DRL anti-jamming for fast FH. [Consensus record](https://consensus.app/papers/details/w:6dfb02f4-89c9-4e84-8957-f298fb5c08fe/)

A cautionary 2026 non-exemplar: Sherazi (Iowa State, 2026 report) asks whether a *passive receiver with missed receptions* can rank its next observed BLE channel ([doi:10.31274/cc-20261111-147](https://doi.org/10.31274/cc-20261111-147)).
- Data: 130 receiver sessions with 21,104 accepted records.
- Controlled sequences: CSA #1 is 100 % predictable, CSA #2 51.79 % with eight prior labels, and a uniform source 2.61 %.
- Real receiver records: ExtraTrees reaches 47.88 % top-1 on random splits, falling to about 37.7 % on position or device hold-outs.
- The author explicitly does *not* claim that connection state was recovered. This is almost the OTS problem (lossy passive sensor, next-channel ranking) on real BLE traces, as a non-peer-reviewed report.

### Inferences
- Pattern across items 1–6: one theorem or principled formulation, baselines including an adaptive or optimal reference, and a quantitative improvement on a recognised metric.
- Pattern across items 7–9: real hardware, real devices, and an attack–defence pair.
- OTS already has the theorems (Fixed-Share on erasures, PRF impossibility, the converse). It lacks two things: (a) a real-signal component, and (b) baselines taken from the target venue's own literature.
- Kim et al. 2025 (TAES) and Strickland et al. 2023 (SoutheastCon; 2026-12-07 survey, row 73) are the nearest neighbours for the LFSR or algebraic-recovery parts and must be cited and compared.
- Sherazi (2026) shows that someone has already started the "real BLE traces through a lossy receiver" version, but with off-the-shelf classifiers and no generator-level identification, guarantees or abstention. That is both a warning that the gap is closing and a ready-made weak baseline.

### Gaps
- Fan et al. 2024 TSP abstract not retrieved; its description relies on the previous survey.
- Li et al. 2022 TAES (hopping capture model) and Cheng et al. 2025 OJ-COMS: DOIs not captured (Consensus links only).
- No Q1 *journal* paper from 2022–2026 was found whose main contribution is FH next-hop prediction or generator identification; this is a negative search result, not proof of absence.

---

## Q3. Real-data validation: datasets, testbeds and legal constraints

### Takeaway
- **Best public source for real hop sequences:** the Tampere drone RF recordings (Zenodo, 2020), curated so that each recording contains a complete control-link hopping sequence where possible.
- **Other drone datasets** (DroneRF, DroneRFa, CardRF, DroneDetect, MPACT, RFUAV, DRFF-R2, CageDroneRF) carry *drone-class* labels, not hop labels. Hops would have to be extracted with a time-frequency detector, which is in fact the natural way to obtain empirical P_d/P_fa.
- **Bluetooth:** IQ datasets exist (labelled by device), and CSA #1/#2 are deterministic given connection parameters, so ground-truth hop sequences can be produced with owned devices.
- **Hardware path:** receive-only capture is legal in practice. Jamming must stay in emulation (Colosseum/eSWORD) or in a cabled or shielded set-up, because operating a jammer is illegal in the US under the Communications Act.

### Cited Findings

**Drone RF datasets**

| Dataset | What it contains | Hop information | Source |
|---|---|---|---|
| Tampere "Radio-Frequency Control and Video Signal Recordings of Drones" (Vuorenmaa, Marin, Heino, Turunen, Riihonen, 2020) | IQ recordings of 10 consumer/prosumer drones' control and video links, 16-bit integers; 2.44 GHz at 120 MS/s and 5.8 GHz at 200 MS/s; anechoic chamber | Files chosen so that "a complete hopping sequence of the control signal is captured in each single recording, if possible"; some drones have no discernible or too-long pattern; some need two non-consecutive recordings combined (search summary) | [Zenodo 4264467](https://zenodo.org/records/4264467); [dblp data record](https://dblp.uni-trier.de/rec/data/10/VuorenmaaMHTR20.html) |
| CardRF (Medaiyese et al.) | Outdoor UAV telemetry and control, Bluetooth and Wi-Fi signals, .mat, more than 65 GB; related paper in IEEE J. RFID 2022 | Class labels only (no hop labels reported) | [IEEE DataPort, DOI 10.21227/1xp7-ge95](https://ieee-dataport.org/documents/cardinal-rf-cardrf-outdoor-uavuas-rf-signals-bluetooth-and-wifi-signals-dataset) |
| DroneDetect (Swinney & Woods, Univ. of Essex) | Raw IQ from a BladeRF; 60 MS/s, 28 MHz bandwidth, centre 2.4375 GHz; four subsets (clean, with Bluetooth, with Wi-Fi, with both) | Class labels | [IEEE DataPort, DOI 10.21227/5jjj-1m32](https://ieee-dataport.org/documents/dronedetect-benchmark-uav-dataset-deep-learning-based-drone-detection) |
| MPACT Lab Drone RC RF dataset | 17 remote controllers from 8 manufacturers at 2.4 GHz, about 1,000 signals per controller, about 124 GB, passive capture with drones idle | Controller labels; authors not confirmed | [IEEE DataPort, DOI 10.21227/ss99-8d56](https://ieee-dataport.org/open-access/drone-remote-controller-rf-signal-dataset) |
| DroneRF (Allahham et al., Data in Brief 2019) | 3 drones plus background, 227 segments | Class labels | [PMC article](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6727013/); [Mendeley f4c2b4n755](https://data.mendeley.com/datasets/f4c2b4n755/1) |
| DroneRFa | About 9 outdoor + 15 indoor drone types + background; f_s = 100 MHz over 915 MHz, 2.4 GHz and 5.8 GHz; uplink control, downlink video, Wi-Fi and Bluetooth; per-packet SNR not given | Class labels | Described in [RFUAV arXiv:2503.09033](https://arxiv.org/abs/2503.09033v2) and [DRFF-R2 arXiv:2603.00106](https://arxiv.org/html/2603.00106v1) (search summaries); original publication **not verified** |
| RFUAV (2025) | About 1.3 TB of raw data from 37 UAVs, USRP, real-world environments; baseline code on GitHub (kitoweeknd/RFUAV) | Class labels (hop labels not reported) | [arXiv:2503.09033](https://arxiv.org/abs/2503.09033v2) (search summary) |
| DRFF-R2 (2026) | 26 airframes of 8 DJI models | Not reported | [arXiv:2603.00106](https://arxiv.org/html/2603.00106v1) (search summary) |
| CageDroneRF (2026) | Real captures plus systematically generated synthetic variants; data, code and models public | Not reported | [arXiv:2601.03302](https://arxiv.org/html/2601.03302) (search summary) |

**Bluetooth and BLE**
- Jagannath, Kane & Jagannath (2023): a 72 GB raw-IQ dataset of Wi-Fi and Bluetooth captures from commercial combo chipsets. [arXiv:2303.13538](https://arxiv.org/abs/2303.13538v1) (search summary)
- RF-Fingerprint-BT-IoT: a "real-world frequency hopping Bluetooth dataset" of complex64 IQ from IoT devices, labelled by device, Day 1 and Day 2; login required. [IEEE DataPort](https://ieee-dataport.org/documents/rf-fingerprint-bt-iot-real-world-frequency-hopping-bluetooth-dataset-iot-devices-rf)
- Wearable-device Bluetooth/BLE physical-layer dataset (MDPI *Data*, 2024): complete exchanges (advertising, connection, data exchange, disconnection) captured in an RF-isolated environment with an SDR at 100 MHz bandwidth. [MDPI Data 9(4):53](https://www.mdpi.com/2306-5729/9/4/53)
- Albousayri & Hamdaoui BLE RF-fingerprint datasets: two USRP B210 receivers recording raw IQ through GNU Radio. [Release note, Aug 2025](https://research.engr.oregonstate.edu/hamdaoui/sites/research.engr.oregonstate.edu.hamdaoui/files/release_note_datasets_ble_august2025_v1.pdf)

**Sub-GHz and LoRa**
- A multi-technology Sub-GHz IQ dataset (Sigfox, LoRa, 802.15.4g, 802.11ah) captured with an RTL-SDR at 2.048 MS/s; it has no LR-FHSS. [IEEE DataPort](https://ieee-dataport.org/node/10671)
- No public raw-IQ LR-FHSS (LoRaWAN frequency hopping) dataset was found. The nearest leads are an urban LR-FHSS-versus-LoRa campaign said to be public ([arXiv:2510.23152](https://arxiv.org/html/2510.23152v1)) and real LR-FHSS packet traces decoded by a software receiver ([arXiv:2312.13981](https://arxiv.org/html/2312.13981v1)); IQ content is unconfirmed for both.

**Synthetic suites**
- TorchSig / Sig53: 5 million synthetic samples over 53 classes (Boegner et al. 2022). [arXiv:2207.09918](https://arxiv.org/abs/2207.09918?context=cs)
- WidebandSig53: about 550 k samples containing about 2 million signals. TorchSig's `FrequencyHoppingDataset` overlays narrowband spectrograms onto a randomized hopping pattern. [TorchSig GitHub](https://github.com/TorchDSP/torchsig); [GRCon paper](https://pubs.gnuradio.org/index.php/grcon/article/download/147/125)
- ITALYSIG (2025, IEEE Access): an "open and high-fidelity I/Q signal database". [Consensus record](https://consensus.app/papers/details/w:f0935ecc-9f31-467b-86e5-d9d7d4d412c6/)

**Hop-recovery hardware and published SDR testbeds**
- BlueEar's scout radio is built from two Ubertooths. [BlueEar MobiSys'16 PDF](https://www.cs.cityu.edu.hk/~jhuan9/papers/blueear16mobisys.pdf)
- Sniffle supports BLE Channel Selection Algorithms #1 and #2 on TI CC1352/CC26x2 hardware. [nccgroup/sniffle](https://github.com/nccgroup/sniffle)
- CSA #2's channel depends on the Access Address, the negotiated channel map and the connection-event counter; Lexfo (2025) sniffs established connections with a HackRF. [Lexfo blog](https://blog.lexfo.fr/sniffing-ble-sdr.html)
- Cauquil's BtleJack sniffs, jams and hijacks under CSA #2. [Hackaday, 2019](https://hackaday.com/2019/08/10/new-bluetooth-5-channel-hopping-reverse-engineered-for-jamming-and-hijacking)
- Sarkar, Liu & Jovanov (2019): a single-channel, low-cost method that recovers the connection interval, hop increment and channel map of long-lived BLE connections. [ar5iv 1907.12782](https://ar5iv.arxiv.org/html/1907.12782)
- KAIST (Shin et al., WISA 2015): extracting the hopping sequence of FHSS drone controllers with a USRP. [PDF](https://syssec.kaist.ac.kr/pub/2015/shin_wisa2015.pdf)
- A GNU Radio train-control jamming testbed (Tx, Rx, repeater and jammer on USRP B210) run over a leaky-feeder/coaxial cable, an example of a cabled set-up. [arXiv:1808.01723](https://arxiv.org/pdf/1808.01723)
- A GNU Radio system on an ADALM-Pluto that detects FH signals and generates targeted jamming. [kbo-2025-0093](https://reference-global.com/download/article/10.2478/kbo-2025-0093.pdf) (search summary)
- The first FH-MIMO joint radar-communication platform, built from low-cost SDRs, found that "practical transceiver imperfections can cause many existing theoretical designs to fail". [Liu et al. 2024, Digital Communications and Networks, doi:10.1016/j.dcan.2023.12.008](https://doi.org/10.1016/j.dcan.2023.12.008)

**Emulation instead of over-the-air jamming**
- eSWORD integrates MITRE's METEOR EW threat emulator into the Colosseum emulator "to safely conduct real-time and controlled jamming experiments with hardware-in-the-loop", validated against an over-the-air testbed (the arXiv and NSF versions report the agreement differently). [arXiv:2301.09615](https://arxiv.org/pdf/2301.09615); [NSF PAR](https://par.nsf.gov/servlets/purl/10438223)
- "Colosseum as a Digital Twin" validates real-versus-emulated campaigns including Wi-Fi jamming; accepted to IEEE TMC (search summary). [arXiv:2303.17063](https://arxiv.org/pdf/2303.17063)

**Legal constraints (US example)**
- The FCC states that the Communications Act bars "the manufacture, importation, marketing, sale or operation of signal jammers within the United States" (§302(b)).
- §333 prohibits willful or malicious interference.
- Operating a jammer has been found to violate §§301 and 333; 2013 fines against two companies were $144,000 and $125,000.
- [FCC jammer enforcement](https://www.fcc.gov/general/jammer-enforcement)

### Inferences
- **Simulation-plus-public-data path (no hardware):**
  1. Run a time-frequency hop detector (STFT plus CFAR, as in the cited FHSS-extraction work) on the Tampere control-link recordings.
  2. Extract hop sequences for each drone.
  3. Use the detector's own operating point to *measure* P_d/P_fa, and its time-of-arrival scatter to *measure* jitter.
  4. Feed the resulting slot streams into OTS: identification (in-library or "none of the above"), prediction, conformal sets.
  - This turns the "RFUAV only grounds parameter ranges" weakness into "measured sensor model on real FHSS emitters".
  - The DroneRFa, MPACT and DroneDetect controllers can add realistic interference (Wi-Fi, Bluetooth) and more emitter types, but they carry no ground-truth hop labels, so they can test identification and abstention rather than exact recovery.
- **Hardware path (receive-only, legal):**
  - Own both ends of BLE links (e.g., two inexpensive BLE development boards) so that the true connection parameters and CSA #1/#2 sequences are logged as ground truth.
  - Capture with a HackRF, PlutoSDR, USRP B210 or a Sniffle-class dongle, and vary P_d through distance and attenuation and through receiver channel coverage.
  - This gives controlled-but-real P_d/P_fa sweeps, which is what reviewers ask for.
  - Bluetooth Classic AFH (BlueEar's setting) adds an *adaptive* hopper with real ground truth.
- **Jamming experiments:** keep them in Colosseum/eSWORD, in a coaxial set-up with attenuators, or in a shielded or anechoic room under the institution's authorisation. Report denial rates there, not over the air.

### Gaps
- Whether the Tampere files include hop annotations, and their licence: not confirmed (zenodo.org could not be fetched).
- DroneRFa's original citation (authors, journal, year): not verified.
- Whether RFUAV, DRFF-R2 or CageDroneRF contain FHSS controllers with extractable hop sequences: not verified.
- Jurisdictions outside the US (e.g., the user's country, the EU, the UK): not researched. Rules on intercepting traffic *content* (privacy and wiretap law) for receive-only Bluetooth capture: not researched; the BlueEar paper raises privacy implications.
- Hardware prices: not researched.
- Whether RadioML 2016/2018 contain any FH class: not verified in this session.

---

## Q4. RF foundation models and LLMs (2024–2026): threat, baseline or opportunity?

### Takeaway
Wireless and spectrum foundation models expanded quickly in 2024–2026: SpectrumFM (JSAC 2025), IQFM (OJ-COMS 2026), LWM (2024), multimodal WFMs (ICC 2026), in-context wireless large models (TCOM 2026). They work at the *waveform or representation* level (classification, sensing, localisation, channel prediction), not at generator-level identification of hop sequences.

- **Opportunity:** a foundation model can act as the hop-detection front-end that produces the slot-level P_d/P_fa stream OTS consumes.
- **Baseline:** in-context sequence models (Tao et al. 2025; ICWLM) are the obvious "why not a transformer?" baseline.
- **Threat:** reviewers will expect that comparison to be made.

The CSPRNG impossibility result applies to foundation models as much as to any other predictor, which is a defensible positioning statement.

### Cited Findings
- SpectrumFM: CNN plus multi-head self-attention encoder pre-trained on large-scale IQ with *masked reconstruction and next-slot signal prediction*; fine-tuned for AMC, WTC, spectrum sensing and anomaly detection. [doi:10.1109/jsac.2025.3644783](https://doi.org/10.1109/jsac.2025.3644783)
- Further foundation models:
  - IQFM, a wireless foundation model for IQ streams (OJ-COMS 2026). [doi:10.1109/ojcoms.2026.3661435](https://doi.org/10.1109/ojcoms.2026.3661435)
  - A foundation model for wireless technology recognition and localisation (OJ-COMS 2025). [doi:10.1109/ojcoms.2025.3636436](https://doi.org/10.1109/ojcoms.2025.3636436)
  - The first multimodal wireless foundation model, handling IQ plus spectrogram or CSI, with masked wireless modelling (ICC 2026). [doi:10.1109/icc59461.2026.11587642](https://doi.org/10.1109/icc59461.2026.11587642)
  - A knowledge-enhanced electromagnetic-signal foundation model (JSTSP 2026). [doi:10.1109/jstsp.2026.3754666](https://doi.org/10.1109/jstsp.2026.3754666)
- Large Wireless Model (LWM), billed as the "first foundation model for wireless channels", has 135 citations by 2026. [arXiv:2411.08872](https://doi.org/10.48550/arxiv.2411.08872)
- ICWLM uses in-context learning to adapt to unseen system configurations from a few demonstration pairs (TCOM 2026). [doi:10.1109/tcomm.2026.3655778](https://doi.org/10.1109/tcomm.2026.3655778)
- A wireless foundation model for multi-task prediction reports zero-shot performance on new tasks that surpasses full-shot baselines (JSTSP 2026). [doi:10.1109/jstsp.2026.3749769](https://doi.org/10.1109/jstsp.2026.3749769)
- An LLM front-end already appears in anti-jamming: a RAG-enhanced LLM predicts per-band jamming or eavesdropping intent distributions and the jammer's next trajectory, feeding a SAC agent that selects frequency hops (Ye et al., IEEE TNSE 2025). [doi:10.1109/tnse.2025.3647682](https://doi.org/10.1109/tnse.2025.3647682)
- Open-set abstention is arriving in RF language models: "Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists" (arXiv 2026). [doi:10.48550/arxiv.2611.40870](https://doi.org/10.48550/arxiv.2611.40870)
- Transformers learn LCG-type PRNGs in context: Tao et al., ICML 2025, as recorded in the 2026-11-21 survey. [PMLR v267](https://proceedings.mlr.press/v267/tao25a.html) (not in Crossref; listing not re-verified here)
- Surveys mark this as a fast-moving area: "Wireless Foundation Models: State-of-the-Art and Open Challenges" ([arXiv 2026](https://doi.org/10.48550/arxiv.2609.04707)) and "Large Language Models for Wireless Communications: From Adaptation to Autonomy" (IEEE Comm. Mag. 2026, 44 citations) ([doi:10.1109/mcom.001.2500476](https://doi.org/10.1109/mcom.001.2500476)).

### Inferences
- **Not a direct threat to generator-level identification.** No foundation-model paper found identifies the *algorithm* behind a hop sequence, issues anytime-valid stopping, or abstains on cryptographic generators.
- **Threats to manage:**
  - Next-slot pre-training (SpectrumFM) and in-context sequence learning (Tao et al.; ICWLM) will lead reviewers to ask for a transformer or ICL baseline on hop streams.
  - LLM-based abstention (arXiv 2026) overlaps conceptually with OTS's generative H_0.
- **Opportunities:**
  1. Use a pretrained foundation model, or a TorchSig-trained detector, as the *front-end* and state the system as "foundation-model detector → measured P_d/P_fa → OTS likelihood bank". This makes OTS complementary rather than competing.
  2. Use the PRF/CSPRNG theorem as a stated limit that no model, however large, can beat: barrage is optimal there.
  3. Include an in-context transformer baseline (Tao-style) trained on the generator library and report where it fails: held-out generators, low P_d.

### Gaps
- No foundation-model paper evaluated on FH hop sequences or hop prediction was found.
- No foundation model was found that outputs calibrated detection probabilities usable as P_d/P_fa.

---

## Q5. Alternative or reframed research tracks: saturation, venue and minimal evidence

### Takeaway
- **Least saturated and best-evidenced:**
  - (i) fundamental limits of predictability through a detection channel, which builds on the Weissman–Merhav noisy-prediction line and the Song et al. / Ding et al. Fano-predictability line;
  - (iv) a real-trace hop-recovery study on Bluetooth/BLE or drone FHSS (BlueEar, TSCH cracking, Karoliny 2023 and Sherazi 2026 show it is publishable and only partly occupied).
- **Moderate:**
  - (ii) calibrated prediction as a general method: conformal prediction itself is crowded, but the detection-channel feedback model is not;
  - (iii) defender-side unlearnable hopping: rising 2022–2026, much of it in low-tier venues, plus a 2026 TIFS waveform paper and a 2026 arXiv risk-constrained preprint.
- **Most crowded or weakest Q1 path:**
  - (vi) multi-emitter FH network sorting: active, mostly in Chinese EW and MDPI venues;
  - (v) a dataset-only paper: drone RF datasets are proliferating, and the Q1-journal path for pure datasets is thin.

### Cited Findings

**Saturation readings** (`check_gap_saturation`, 2016–2026 window; the strict concept count is followed by the tool's broad-match estimate; the tool warns that strict counts undercount):
- "information-theoretic limits of predicting FH sequences from passive noisy observations": strict 0; broad about 306.
- "conformal prediction for channel hopping or FH prediction under jamming": strict 0; broad about 237. "online conformal prediction adversarial sequences": strict 1 (Gupta et al., ITCS 2022, online multivalid prediction intervals against adversarial sequences, [doi:10.4230/lipics.itcs.2022.82](https://doi.org/10.4230/lipics.itcs.2022.82)); broad about 5,672.
- "FH pattern design robust against learning-based or predictive jammers": strict 15, rising from 1 per year (2016, 2019) to 2 per year (2022–2024), 3 (2025) and 4 (2026).
- "multiple FH network sorting": strict 10, with 3 in 2026 alone; broad about 11,239.
- "open benchmark dataset for FH recognition and prediction": strict 0; broad about 3,521.
- "sniffing and predicting BLE channel hopping": strict 0; broad about 200.

**(i) Fundamental limits of hop predictability**
- Weissman & Merhav (2001), "Universal prediction of individual binary sequences in the presence of noise", IEEE TIT 47(6):2151–2173. [doi:10.1109/18.945240](https://doi.org/10.1109/18.945240) (Crossref-verified)
- Weissman, Merhav & Somekh-Baruch (2001), twofold universal prediction achieving the finite-state predictability of a *noisy* individual sequence, IEEE TIT 47(5):1849–1866. [doi:10.1109/18.930923](https://doi.org/10.1109/18.930923)
- The journal follow-up (Annals of Applied Probability 2004) extends the Shannon–McMillan–Breiman theorem to noisy settings. [Technion PDF listing](https://www.ee.technion.ac.il/people/merhav/papers/predav.pdf) (search summary)
- Ding et al. (2015, IEEE Comm. Mag.) used entropy and Fano's inequality to bound predictability of real spectrum-state data, reporting predictability "as large as 90 percent". [doi:10.1109/mcom.2015.7158283](https://doi.org/10.1109/mcom.2015.7158283). Follow-up bounds: Sun et al. (2017, IEEE Access) [doi:10.1109/access.2017.2766076](https://doi.org/10.1109/access.2017.2766076).
- The cross-disciplinary origin is Song, Qu, Blumm & Barabási, "Limits of Predictability in Human Mobility", *Science* 327:1018–1021 (2010), 2,692 citations. [doi:10.1126/science.1177170](https://doi.org/10.1126/science.1177170)

**(ii) Calibrated prediction across hopping domains**
- TSCH channel hopping can be cracked by silent observation. [Cheng, Shi & Sha 2020, doi:10.1145/3372881](https://doi.org/10.1145/3372881)
- TSCH survey (2025). [Balbi, Doherty & Watteyne, JNCA, doi:10.1016/j.jnca.2025.104164](https://doi.org/10.1016/j.jnca.2025.104164)
- WirelessHART "can produce strong repetitive channel usage, making it vulnerable to channel cracking and jamming". [Permatasari et al., ICDCN 2025, doi:10.1145/3700838.3700852](https://doi.org/10.1145/3700838.3700852)
- MAB jammers "can effectively learn and predict channel hopping patterns". [Wang et al., TrustCom 2025, doi:10.1109/trustcom66490.2025.00332](https://doi.org/10.1109/trustcom66490.2025.00332)
- Moving-target-defence survey covering IP and port shuffling. [Cho et al., IEEE COMST 2020, doi:10.1109/comst.2019.2963791](https://doi.org/10.1109/comst.2019.2963791)
- Frequency-agile radar against jammers: mostly MDPI and Chinese-journal RL papers. [Sensors 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10892307/); [Remote Sensing 2023](https://doaj.org/article/163d7ea8bc7c43a8970353d006add4cc)

**(iii) Defender-side hopping that is hard to learn**
- Boroujeni et al. (TIFS 2026), listed above.
- Chen & Zhou, "Model-Adaptive and Risk-Constrained Frequency Hopping Against Predictive Jammers": a Tsallis-FTRL master, a KL projection enforcing a per-slot hit-risk budget, and an "exact conditional-risk guarantee". Preprint. [arXiv:2609.06514](https://doi.org/10.48550/arxiv.2609.06514)
- A DQN hopper in a 16-channel FHSS environment learns uniform random hopping against a first-order Markov reactive jammer. [Grekhov et al., arXiv:2601.06095](https://doi.org/10.48550/arxiv.2601.06095)
- Smart jamming beat incremental, random and smart channel hopping on a real testbed (at least 28.5 % packet loss). [Bout et al., ICC 2023, doi:10.1109/icc45041.2023.10279385](https://doi.org/10.1109/icc45041.2023.10279385)
- Low-tier "secure FH" proposals:
  - QRNG-based FHSS for drones (Future Internet 2024). [doi:10.3390/fi16110412](https://doi.org/10.3390/fi16110412)
  - Chaotic FH for UAVs (IEEE Access 2024). [doi:10.1109/access.2024.3375343](https://doi.org/10.1109/access.2024.3375343)

**(iv) Real-world Bluetooth/drone hop recovery**
- BlueEar (ToN 2019). [doi](https://doi.org/10.1109/tnet.2018.2880970)
- Karoliny et al. (ICC 2023). [doi](https://doi.org/10.1109/icc45041.2023.10278628)
- Sarkar et al. (2019). [ar5iv](https://ar5iv.arxiv.org/html/1907.12782)
- Sherazi (2026 report). [doi](https://doi.org/10.31274/cc-20261111-147)
- Shin et al. (WISA 2015). [PDF](https://syssec.kaist.ac.kr/pub/2015/shin_wisa2015.pdf)
- Real-world SDR reverse-engineering at a top security venue: Schiller et al., "Drone Security and the Mysterious Case of DJI's DroneID" (NDSS 2023), which built a full SDR receive and decode pipeline with "cheap COTS hardware" and released an open-source receiver. [NDSS paper](https://www.ndss-symposium.org/wp-content/uploads/2023-217-paper.pdf); [GitHub](https://github.com/RUB-SysSec/DroneSecurity)

**(v) Benchmark or dataset**
- RF Challenge (Lancho et al., OJ-COMS 2025). [Consensus](https://consensus.app/papers/details/w:2489a72f-4fdb-4c06-9114-953f283060fe/)
- TorchSig. [arXiv:2207.09918](https://arxiv.org/abs/2207.09918?context=cs)
- The drone dataset list in Q3; at least six public drone RF datasets were released in 2019–2026, none with hop labels found.

**(vi) Multi-emitter FH networks**
- Mao et al.: distributed passive positioning and sorting of multi-network FH-TDMA (Sensors 2024, [doi:10.3390/s24227168](https://doi.org/10.3390/s24227168)) and single-station positioning (JSEE 2026, [doi:10.23919/jsee.2025.000172](https://doi.org/10.23919/jsee.2025.000172)).
- Zhu et al. (2026, *Mathematics*): HDW plus clustering plus temporal sorting of 10 mixed networks. [doi:10.3390/math14030495](https://doi.org/10.3390/math14030495)
- Wan et al. (2026, IEEE Comm. Letters): polarization-feature dynamic-programming sorting, 82.3 % on three stations. [doi:10.1109/lcomm.2026.3763096](https://doi.org/10.1109/lcomm.2026.3763096)
- Ghosh et al. (2023, *Entropy*): blind separation of intermittent FH sources with HMM activity. [doi:10.3390/e25091292](https://doi.org/10.3390/e25091292)
- Wang et al. (2022, *China Comms*): atomic-norm multi-FH parameter estimation with missing observations. [doi:10.23919/jcc.2022.07.012](https://doi.org/10.23919/jcc.2022.07.012)

### Inferences

**Track-by-track judgement:**

- **(i) Fundamental limits** (low saturation for FH; mature theory nearby).
  - *Novelty beyond Weissman–Merhav:* M-ary hops observed through an *asymmetric detection channel* (erasures at rate 1−P_d, spurious detections at P_fa), with generator classes of known algebraic structure (LFSR/LCG/finite-state) contrasted against PRFs, and with an identification-time converse.
  - *Cross-disciplinary hook:* the Song/Ding Fano-predictability method, applied to real hop traces (Tampere drones, BLE). That gives "predictability through a sensor", a quantity reviewers have not seen for FH.
  - *Venues:* IEEE TIT if the bounds are tight and general; otherwise TSP or TIFS with an applied section.
  - *Minimum evidence:* two or three theorems (achievability, converse, a learnable-versus-PRF dichotomy with sample complexity in terms of linear complexity and P_d), simulations matching the bounds, and an empirical predictability estimate on at least one real dataset.
- **(ii) General methods paper** (moderate saturation).
  - *The case for it:* the same feedback structure (labels erased or censored by the observer's own sensor and actions) appears in BLE/TSCH sniffing, MTD port hopping and radar frequency agility.
  - *Risk:* without a theorem beyond the online-CP literature, ML reviewers will see an application.
  - *Venues:* TMLCN or TSP.
  - *Minimum evidence:* a coverage theorem under detection-channel feedback and censoring, and at least two domains, one of them real (BLE traces).
- **(iii) Defender side** (rising; the TIFS 2026 and arXiv 2026 neighbours exist).
  - *Opening:* "provably hard to learn for bounded learners" with a *quantified cost*: synchronisation, spectral and peak-to-average costs, versus a PRF-keyed sequence.
  - *Weakness:* cryptography already says "use a PRF", so the contribution must be the bounded-learner regime, where a cheap non-cryptographic hopper suffices against a given learner class (finite-state, in-context transformer, bandit).
  - *Venues:* TIFS or TWC.
  - *Minimum evidence:* a learnability lower bound for a named learner class, plus simulations against learned jammers (PPO, Tao-style transformers), ideally plus an SDR demo.
- **(iv) Real Bluetooth/drone system** (partially occupied; strongest route to real data).
  - *Novelty must be:* operating at low P_d with missed packets and multiple concurrent emitters; generator-level identification across protocols (CSA #1, CSA #2, Classic AFH, proprietary drone FHSS) through one likelihood; anytime-valid time-to-lock; abstention on unknown hoppers.
  - *Venues:* TIFS, TMC or IoT-J, or a top security conference.
  - *Minimum evidence:* own-device ground truth; several vendors; comparison against Sniffle/BtleJack-style trackers, the Karoliny estimator and a Sherazi-style ML ranker; a P_d sweep; a countermeasure section.
- **(v) Dataset or benchmark:** strongest as a *companion* artefact (a hop-labelled real-capture set plus the simulator) rather than the paper itself.
- **(vi) Multi-emitter:** crowded with mid-tier work and dependent on arrays or DOA; not recommended as the main track.

### Gaps
- The saturation counts are rough: strict concept matches are tiny and broad matches are huge, so they indicate trends but are not exact field sizes.
- Port-hopping MTD papers on *attacker prediction* specifically were not found in the top results (the search returned surveys); the MTD bridge is untested.
- Whether Chen & Zhou (2026) or Bhavsar et al. (2026) have been peer reviewed is unknown.

---

## Q6. Typical reviewer objections to simulation-only EW papers, and how accepted papers answer them

### Takeaway
The predictable objections are:
1. sim-to-real (hardware impairments, timing jitter, unrealistic sensor);
2. toy scale (M = 16, a single emitter, slot-synchronous);
3. weak or straw-man baselines;
4. inflated metrics from evaluation artefacts;
5. "the theory is textbook";
6. no reproducibility artefact.

Accepted papers pre-empt these with measured sensor models or real captures, emulated or cabled jamming, optimal or adaptive reference baselines, chance-level and negative controls, and shared code.

### Cited Findings
- **Hardware breaks idealised designs:** "practical transceiver imperfections can cause many existing theoretical designs to fail" (FH-MIMO JRC platform built on low-cost SDRs). [Liu et al. 2024](https://doi.org/10.1016/j.dcan.2023.12.008)
- **Over-the-air evaluation is the reference standard for RF deep learning** (O'Shea, Roy & Clancy, IEEE JSTSP 2018, 1,637 citations). [doi:10.1109/jstsp.2018.2797022](https://doi.org/10.1109/jstsp.2018.2797022)
- **Missed receptions break slot adjacency:** with a passive receiver, "two neighboring records can correspond to connection events that were not neighboring in time", and the empirical target becomes "the next accepted record". Real-trace accuracy drops from 47.88 % (random split) to about 37.7 % on position or device hold-outs. [Sherazi 2026](https://doi.org/10.31274/cc-20261111-147) This is direct evidence against OTS's slot-synchronous, no-jitter assumption.
- **Evaluation artefacts:** a learned FH hop detector scored 0.842 *with* a follower jammer against 0.712 without one, but only 1.8 % on decoy-conditioned packets, about the 1.6 % chance level of a 64-slot band. The authors recommend a decoy-conditioned control (Bhavsar et al., arXiv Dec 2026, preprint). [doi:10.48550/arxiv.2612.16376](https://doi.org/10.48550/arxiv.2612.16376)
- **How accepted simulation papers answer the objections:**
  - equilibrium-existence proofs plus adaptive best-response baselines ([Zhang & Wu, TIFS 2025](https://doi.org/10.1109/tifs.2025.3604229));
  - a learned detector compared with the ML-optimal detector ([Huynh et al., TWC 2022](https://doi.org/10.1109/twc.2022.3158189));
  - accuracy and complexity analysis ([Kim et al., TAES 2025](https://doi.org/10.1109/taes.2025.3551684)).
- **How accepted systems papers answer them:** real-world capture rates and a countermeasure ([BlueEar, ToN](https://doi.org/10.1109/tnet.2018.2880970)); measurements of unknown BLE connections ([Karoliny et al., ICC 2023](https://doi.org/10.1109/icc45041.2023.10278628)).
- **Emulated jamming as an accepted substitute for over-the-air jamming:** eSWORD/Colosseum, validated against an over-the-air testbed. [arXiv:2301.09615](https://arxiv.org/pdf/2301.09615)
- **Dataset-metadata criticism exists in this area:** the RFUAV paper notes that DroneRFa lacks per-packet SNR (search summary). [arXiv:2503.09033](https://arxiv.org/abs/2503.09033v2)
- **Code sharing** is encouraged at TMLCN (Code Ocean) and across IEEE. [TMLCN](https://comsoc.org/publications/journals/ieee-tmlcn/ieee-transactions-machine-learning-communications-and-networking-information-authors); [IEEE reproducibility](https://ieeeaccess.ieee.org/authors/reproducibility/)

### Inferences

**Objections specific to OTS, with the cheapest credible answer to each:**

| Objection | Cheapest answer |
|---|---|
| "P_d/P_fa i.i.d. and slot-synchronous" | Measure P_d/P_fa and hop-time jitter from a real detector on the Tampere recordings or own BLE captures; add a jitter and missed-slot-alignment model, i.e. adopt Sherazi's "accepted record" view. |
| "M = 16 is a toy" | Run the real channel counts of BLE and drone controllers; show complexity scaling. |
| "Single emitter" | State it as a scope limit and add a two-emitter interleaving experiment with real captures. |
| "Baselines are your own" | Add Kim 2025 (TAES) BM-decimation, Strickland 2023, a Tao-style in-context transformer, a Sherazi-style ExtraTrees ranker and an IMM-style switching bank (from the 2026-12-07 survey). |
| "Accuracy could be an artefact" | Keep the 1/M chance line and the CSPRNG negative control, and add held-out-device splits and a decoy-conditioned control wherever a jammer is in the loop. |
| "Jamming results are simulated" | Move denial results to Colosseum/eSWORD or a cabled set-up, or present them as model-based (the conformal-denial theorem) with emulation. |
| "Theorems are standard" | Keep only results whose proof needs the detection-channel structure (the Theorem 2 correction, the converse); move the rest to an appendix. |

### Gaps
- No editorial or review-guideline document from TIFS, TSP or TAES on simulation-only EW papers was found; the objections are inferred from accepted papers and from critiques in adjacent work.

---

## Q7. Ranked recommendation: two or three research tracks

### Takeaway
1. **Rank 1:** re-centre the work on *passive generator-level hop inference validated on real hop traces*, receive-only and legal: BLE CSA #1/#2 and Bluetooth Classic AFH with own-device ground truth, plus the Tampere drone FHSS recordings.
2. **Rank 2:** a *limits-of-predictability-through-a-detection-channel* theory paper that supplies both the attacker's floor and the defender's LPI design rule.
3. **Rank 3:** *active identification of adaptive hoppers* (excite-to-identify), as a TSP methods paper with emulation.

Tracks 1 and 2 can share the same real-data section, so the realistic plan is one strong journal paper per track over about 6–9 months.

### Cited Findings
- **Real-trace hop inference is publishable and only partly occupied:**
  - BlueEar (ToN; real-world capture above 90 %): [doi](https://doi.org/10.1109/tnet.2018.2880970)
  - TSCH cracking (ACM TOIT): [doi](https://doi.org/10.1145/3372881)
  - Karoliny et al. (ICC 2023; multi-connection passive BLE parameter estimation with measurements): [doi](https://doi.org/10.1109/icc45041.2023.10278628)
  - Sherazi (2026; real BLE receiver traces, generic ML ranker, no state recovery): [doi](https://doi.org/10.31274/cc-20261111-147)
- **A real FHSS source with complete control-link hop sequences:** Tampere drone recordings. [Zenodo 4264467](https://zenodo.org/records/4264467) (search summary)
- **Noisy-sequence predictability theory exists for the binary and additive case only:** Weissman & Merhav 2001 ([doi](https://doi.org/10.1109/18.945240)); Weissman, Merhav & Somekh-Baruch 2001 ([doi](https://doi.org/10.1109/18.930923)).
- **The Fano-predictability method has been applied to spectrum data but not to FH:** Ding et al. 2015 ([doi](https://doi.org/10.1109/mcom.2015.7158283)); Song et al. 2010 ([doi](https://doi.org/10.1126/science.1177170)).
- **TSP publishes adversary-inference work:** Krishnamurthy et al. 2020 ([doi](https://doi.org/10.1109/tsp.2020.3013516)); Fan et al. 2024 ([doi](https://doi.org/10.1109/tsp.2024.3443121)).
- **Jamming must be emulated or cabled:** [FCC](https://www.fcc.gov/general/jammer-enforcement); [eSWORD](https://arxiv.org/pdf/2301.09615)

### Inferences (effort figures are the author's estimates, not sourced)

**Rank 1: Passive generator-level identification and prediction of real FH emitters through a measured detection channel**
- **Framing:** "Anytime-valid identification, prediction and abstention for frequency-hopping emitters observed by a lossy passive receiver, validated on Bluetooth/BLE and drone FHSS captures." The FH-EW motivation stays. Civilian hoppers are the ground-truth-available proxies, a common move in security research (BlueEar, TSCH, DroneID).
- **Target venues:** IEEE TIFS first (passive reconnaissance and tracking, privacy countermeasure); IEEE TMC or IoT-J as the systems alternative; IEEE TAES if the ESM framing is kept.
- **Minimum evidence package:**
  1. *Real data, both kinds:*
     - (a) Own-device BLE links (CSA #1 and #2) and, if feasible, Classic AFH, captured with an SDR or Sniffle-class receiver at several P_d settings (distance, attenuation, channel coverage), with logged ground-truth parameters.
     - (b) Hop sequences extracted from the Tampere drone recordings.
  2. *Measured sensor model:* empirical P_d/P_fa and timing jitter, and a check that the slot-level likelihood stays calibrated when the i.i.d. assumption fails.
  3. *Theory:* keep the corrected Fixed-Share-on-erasures bound, the PRF impossibility and the identification-time converse. Add one new result on missed-event misalignment, the "accepted record" problem.
  4. *Baselines:* Karoliny-style parameter estimation; a Sniffle/BtleJack-style tracker as practical reference; Sherazi-style ExtraTrees; a Tao-style in-context transformer; BM/decimation (Kim 2025) for algebraic hoppers; an IMM-style switching bank.
  5. *Controls:* chance line, CSPRNG control, held-out-device splits.
  6. *A countermeasure section:* what hopping change defeats the method. This links to Rank 2.
- **Main risk:** BLE CSA #2 tracking is a solved engineering problem in sniffers. Novelty must come from the low-P_d, multi-protocol, guaranteed-and-abstaining regime, and from the *same* method working on drone FHSS. A second risk is that the Tampere recordings turn out to be too short or too sparse for a long hop sequence on some drones (the dataset description warns of this).
- **Effort:** about 4–6 months. Roughly 1 month for capture set-up and data, 1 month for extraction and the sensor model, 1–2 months for experiments and baselines, 1 month for writing. Hardware: one SDR or BLE sniffer plus two BLE development boards (low cost; prices not researched).

**Rank 2: Limits of hop predictability through a detection channel (attacker floor and LPI design rule)**
- **Framing:** a predictability Π(P_d, P_fa, M, generator class) for M-ary hop sequences observed through erasures and spurious detections.
  - *Achievability:* a universal or Fixed-Share predictor on the erasure stream.
  - *Converse:* Fano plus data processing, and a change-of-measure bound on identification time.
  - *Dichotomy:* algebraic or finite-state generators (sample complexity growing with linear complexity / P_d) versus PRF generators (Π = 1/M).
  - *Defender corollary:* the cheapest hopper that keeps Π below a target against a stated learner class, which covers track (iii).
  - *Empirical:* estimate predictability of real hop traces, following Ding et al. 2015 and Song et al. 2010.
- **Target venues:** IEEE TSP or TIFS. IEEE TIT only if the bounds are tight and protocol-agnostic.
- **Minimum evidence:**
  - three theorems with full proofs that use the detection-channel structure and go beyond Weissman–Merhav;
  - simulations showing bound tightness across P_d;
  - one real-trace predictability table (re-using Rank 1's data or the Tampere recordings);
  - comparison of achieved accuracy (OTS, transformer, LSTM) with the bound.
- **Main risk:** reviewers may judge the results to be direct corollaries of known universal-prediction and Fano arguments. Mitigate by making the detection-channel asymmetry and the identification-time converse the core, and by citing Weissman–Merhav up front.
- **Effort:** about 3–5 months, mostly theory; low cost; no hardware needed if the public Tampere data is used.

**Rank 3: Excite-to-identify adaptive hoppers (learning-rule identifiability under a lossy sensor)**
- **Framing:** the 2026-12-07 survey's Proposal 1, upgraded with:
  - a general identifiability theorem: Fisher information of a no-regret learner's parameters is zero without persistent excitation, for a learner class broader than Hedge;
  - an optimal or cost-aware probe-design rule (Chernoff / D-optimal);
  - a masking red-team.
- **Target venues:** IEEE TSP first (it publishes Krishnamurthy-style adversary inference and Fan 2024); TIFS second.
- **Minimum evidence:** the theorem, a probe-design comparison (none, random, designed) at matched exposure, robustness to masking, and a Colosseum/eSWORD or cabled GNU Radio demonstration with a real adaptive hopper implementation. Without that demonstration the paper is a pure-simulation TSP submission, which is acceptable only if the theory is strong.
- **Main risk:** the identifiability result may look elementary. A strong adaptive hopper (masking, or one that does not learn) reduces the effect. Emulation access (Colosseum) may need an account or proposal.
- **Effort:** about 3–4 months without emulation; plus 1–2 months with Colosseum or a cabled set-up.

**What to deprioritise:**
- multi-emitter sorting as a main track (crowded, mid-tier);
- a stand-alone dataset paper (weak Q1-journal path; better as a companion artefact);
- Q1 submissions to *Digital Signal Processing* or IET RSN, which are Q2 in SJR 2025.

### Gaps
- Effort and cost figures are judgements, not sourced.
- Colosseum access conditions for this user's institution: not researched.
- Whether TIFS editors consider civilian Bluetooth hop recovery in scope as "forensics and security" was not confirmed; BlueEar appeared in ToN, not TIFS.

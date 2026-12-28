# Cross-disciplinary methods for "infer a hidden agent's behavioural program and predict its next move from imperfect detections": tracking, ecology, neuroscience, Bayesian design, cognitive science, cybersecurity, econometrics and epidemiology

Scope note for the report writer. These notes go beyond the two earlier surveys on disk (2026-11-21 and 2026-12-07), which already cover IMM/MMAE, PDAF, revealed-preference cognitive radar, behavioural-game-theory learning-rule estimation (Camerer-Ho, Salmon, Wilcox), Wilson & Collins 2019, Ashwood et al. 2020 (NeurIPS), Mehra/Goodwin-Payne input design, Chernoff/Naghshvar-Javidi and cost-aware active hypothesis testing, amortised Bayesian model comparison, and transformer PRNG prediction. I do not repeat those. Bluetooth sniffing as a real-data source is treated at length in the sibling note `q1_positioning_real_data_alternative_tracks.md`; here it appears only from the cybersecurity angle.

How citations were checked (December 2026 session). arxiv.org, api.crossref.org, api.openalex.org and uvm.edu were not reachable from this session, so I verified through a Crossref lookup tool and through scholarly indexes. Tags after each source: **[C]** DOI, authors, volume and pages confirmed against Crossref in this session; **[W]** confirmed on a publisher, proceedings or USENIX page found by web search; **[S]** found in a scholarly index (OpenAlex, Consensus or SciSpace) with title, authors, year and venue, but the DOI or pages were not separately confirmed; **[U]** cited from memory and not verified in this session, so the report writer should check it or drop it. Codebase facts come from reading `fhew/` (`sensor.py`, `likelihood.py`, `probe.py`, `sorter.py`, `tracker.py`, `regime.py`, `pvm/`).

---

## Q1. Ecology and wildlife statistics: can occupancy, false-positive, HMM-movement and capture–recapture models let OTS estimate P_d and P_fa online instead of assuming them?

### Takeaway
Ecology has twenty-five years of statistics for the *same* observation channel OTS uses: a binary detection with false negatives (1 − P_d) and false positives (P_fa). It brings identifiability conditions, designs that make P_fa estimable (confirmed detections or calibration data), goodness-of-fit tests, Markov-dependent detection for bursty misses, misidentification models for interleaved emitters, and recent "continuous-score" and active-verification models for machine-learned detectors. Mapped onto FH, it shows that P_d and P_fa are already identifiable from the per-slot detection count when M ≥ 3. Once the generator is identified, the bank works like a "site-confirmation" design and the estimates become sharper still. OTS currently fixes both parameters in `SensorModel(p_d, p_fa)` and never learns them.

### Cited Findings
**Foundations (2002–2006)**
- MacKenzie et al. (2002) introduced site-occupancy estimation when detection probability is below one, using repeat visits to separate non-detection from absence (Ecology 83(8):2248–2255) — [MacKenzie et al. 2002](https://doi.org/10.1890/0012-9658(2002)083[2248:ESORWD]2.0.CO;2) [C].
- MacKenzie & Bailey (2004) gave the standard goodness-of-fit test for occupancy models: a parametric-bootstrap Pearson χ² on detection-history frequencies, with an overdispersion factor ĉ (JABES 9(3):300–318) — [MacKenzie & Bailey 2004](https://doi.org/10.1198/108571104X3361) [C].
- Royle (2004) introduced N-mixture models, which estimate abundance from replicated counts under imperfect detection (Biometrics 60(1):108–115) — [Royle 2004](https://doi.org/10.1111/j.0006-341X.2004.00142.x) [C].
- Royle & Link (2006) generalised occupancy to allow *both* false negatives and false positives. Detection probability depends on true state: p11 at occupied sites, p10 at unoccupied sites. MacKenzie's model is the special case p10 = 0 (Ecology 87(4):835–841) — [Royle & Link 2006](https://doi.org/10.1890/0012-9658(2006)87[835:GSOMAF]2.0.CO;2) [C]; parameter definitions confirmed via the [USGS record](https://www.usgs.gov/publications/generalized-site-occupancy-models-allowing-false-positive-and-false-negative-errors) and a web summary of the PDF. Whether the paper explicitly imposes p11 > p10 to break label switching could **not** be confirmed (the PDF host was unreachable).

**Making false positives estimable (2011–2018)**
- Miller et al. (2011) model non-detection and misidentification together. Estimation improves when a *subset* of detections comes from a method that cannot produce false positives ("certain" detections). Models with misidentification had lower AIC for two of three frog species and gave substantially different occupancy estimates (Ecology, doi 10.1890/10-1396.1) — [Miller et al. 2011](https://doi.org/10.1890/10-1396.1) [S].
- Miller et al. (2013) extended false-positive models to *dynamic* occupancy (colonisation and extinction), applied to wolf range dynamics from public reports — [Miller et al. 2013, PLoS ONE](https://doi.org/10.1371/journal.pone.0065808) [S].
- Chambert, Miller & Nichols (2015) organised false-positive occupancy into designs that restore identifiability: *site-confirmation* (multiple-method and multiple-state variants), *calibration*, and a new *observation-confirmation* design in which some detections are verified (Ecology 96(2):332–339) — [Chambert et al. 2015](https://doi.org/10.1890/14-1507.1) [C]; design classes as summarised in later literature and the [Ecological Archives supplement](https://esapubs.org/archive/ecol/E096/034/suppl-1.php). The supplement's simulations found the observation-confirmation model more precise only when detection and false-positive probabilities are both small — [appendix A](https://esapubs.org/archive/ecol/E096/034/appendix-A.pdf).
- Ferguson et al. (2015) added heterogeneity across sites and surveys to false-positive occupancy models (MEE 6(12):1395–1406) — [Ferguson et al. 2015](https://doi.org/10.1111/2041-210X.12442) [C]. Clement (2016) gives design guidance when false positives occur — [Clement 2016, MEE](https://doi.org/10.1111/2041-210x.12617) [S].
- Chambert et al. (2018a) built a framework for *automated acoustic detector* output, the closest ecological twin of an automated RF detector: occupancy estimation from detector counts, plus optimisation of how much post-processing (manual verification) to do (MEE 9(3):560–570) — [Chambert et al. 2018a](https://doi.org/10.1111/2041-210X.12910) [C].
- Chambert et al. (2018b) modelled two co-occurring species with mutual misidentification and non-detection (MEE 9(6):1468–1477) — [Chambert et al. 2018b](https://doi.org/10.1111/2041-210X.12985) [C]. Rempel et al. (2019) used multiple detection states from autonomous recordings to correct both error types — [Rempel et al. 2019](https://doi.org/10.5751/ACE-01374-140201) [C].

**Dependent (bursty) detections**
- Hines et al. (2010) built occupancy models for cluster sampling along trails, where detections on adjacent segments are not independent. One variant puts an underlying Markov model on spatial dependence; the other is a trap-response model with Markovian detections. Model selection strongly favoured the Markov spatial-dependence model (Ecol. Appl. 20(5):1456–1466) — [Hines et al. 2010](https://doi.org/10.1890/09-0321.1) [C]; model description via the [authors' PDF summary](https://www.uvm.edu/~tdonovan/Occupancy%20Exercises/Exercise18/Hines_et_al_2010_TigersOnTrails.pdf) and the [WCS record](https://library.wcs.org/en-us/doi/ctl/view/mid/33065/pubid/PUB13991.aspx).

**Misidentification of individuals (capture–recapture)**
- Link et al. (2010) handle misidentified individuals in mark–recapture with a *latent multinomial*: observed capture histories are a known linear map of latent true histories, sampled by MCMC (Biometrics 66(1):178–185) — [Link et al. 2010](https://doi.org/10.1111/j.1541-0420.2009.01244.x) [C].

**Machine-learned detectors, continuous scores and active verification (2022–2026)**
- Rhinehart, Turek & Kitzes (2022) built a *continuous-score* occupancy model. Classifier scores are a two-component Gaussian mixture (present vs absent), optionally with a few manually verified labels, and the model beat binary-threshold occupancy models in simulation (MEE, doi 10.1111/2041-210x.13905) — [Rhinehart et al. 2022](https://doi.org/10.1111/2041-210x.13905) [S].
- Katsis et al. (2025) compared four ways of feeding ML output into occupancy models. False-positive models were accurate only under specific conditions and were *sensitive to the decision threshold*; the detection-count and continuous-score models were computationally heavier — [Katsis et al. 2025, Sci. Rep.](https://doi.org/10.1038/s41598-025-95207-3) [S].
- Haucke et al. (2026, preprint) propose ACORN. It combines continuous-score occupancy with selection of which samples an expert should verify, by *expected information gain* for the downstream ecological estimate, and recovers fully labelled conclusions with far fewer reviews — [Haucke et al. 2026, arXiv 2609.25657](https://doi.org/10.48550/arxiv.2609.25657) [S].
- Provete et al. (2026, preprint) show that when false positives follow the environmental gradient of interest, a constant-rate false-positive model attenuates or reverses the estimated relationship, and verifying more sites does not fix it. Modelling the false-positive rate on the confounding covariate restores calibration, and cross-validation detected the structured confusion (R package `crywolf`) — [Provete et al. 2026, bioRxiv](https://doi.org/10.64898/2026.12.11.773427) [S].

**Hidden-Markov animal-movement models**
- Patterson et al. (2009) classified movement behaviour with HMMs whose state transitions depend on environmental covariates — [Patterson et al. 2009, J. Anim. Ecol.](https://doi.org/10.1111/j.1365-2656.2009.01583.x) [S].
- Langrock et al. (2012) set out HMM and hidden-semi-Markov extensions for telemetry, including flexible transition models, random effects and semi-Markov dwell-time distributions that "may substantially improve the goodness of fit" — [Langrock et al. 2012, Ecology](https://doi.org/10.1890/11-2241.1) [S].
- `moveHMM` (Michelot, Langrock & Patterson 2016) and `momentuHMM` (McClintock & Michelot 2018) are the standard R packages; momentuHMM covers multivariate data streams, covariates on transitions, and measurement error via multiple imputation — [Michelot et al. 2016](https://doi.org/10.1111/2041-210x.12578) [S]; [McClintock & Michelot 2018](https://doi.org/10.1111/2041-210x.12995) [S].
- Pohle et al. (2017) address *selecting the number of states* in HMMs, a standing problem because information criteria tend to favour extra states when the model is misspecified — [Pohle et al. 2017, JABES](https://doi.org/10.1007/s13253-017-0283-8) [S] (the "favour extra states" summary is my recollection of the paper's argument, not re-read here).
- Glennie et al. (2023) review pitfalls and opportunities of HMMs in ecology — [Glennie et al., MEE](https://doi.org/10.1111/2041-210x.13801) [S]. McClintock et al. (2020) review HMMs for ecological state dynamics generally — [McClintock et al. 2020, Ecol. Lett.](https://doi.org/10.1111/ele.13610) [S].
- Nicosia (2026, preprint) proposes *sequential predictive e-diagnostics* for animal-movement HMMs, i.e. anytime-valid model checking — [Nicosia 2026, bioRxiv](https://doi.org/10.64898/2026.07.07.737005) [S]. This is the closest ecological analogue to OTS's e-process stopping.

### Inferences
- **The exact analogy.** Treat each (slot, channel) cell as a "site". The emitter "occupies" exactly one channel per slot, which is a one-hot occupancy vector, stronger structure than ecology's independent sites. p11 ↔ P_d and p10 ↔ P_fa. What ecology lacks is the generator: OTS's deterministic hypotheses link the occupied cells across slots. Once a generator is identified, every slot has a *known* occupied channel, so the bank turns the problem into a Chambert-style **site-confirmation / calibration design** in which P_d and P_fa become simple binomial proportions.
- **Identifiability from counts alone (my calculation).** Let K_t be the number of channels detected in slot t. Then K_t = Bernoulli(P_d) + Binomial(M − 1, P_fa), whatever the generator does, so the count histogram (M + 1 cells, 2 parameters) identifies (P_d, P_fa) without any generator model. I checked this numerically (scratch script, P_d = 0.8, P_fa = 0.05):
  - At M = 2 there is an exact swap ambiguity, (0.8, 0.05) ↔ (0.05, 0.8). This is ecology's label-switching problem, and the ordering constraint P_d > P_fa removes it.
  - At M = 3, 8 and 16 the second moment-matching root falls outside [0, 1], so the solution was unique at the point tested. Uniqueness over the whole parameter space is not proven.
  - Cramér–Rao standard errors over 1,000 slots, counts only, are 0.0137 / 0.0166 / 0.0351 for P_d at M = 3 / 8 / 32. With the channel known they are 0.0126, so identifying the generator first makes P_d up to about 2.8× more precise at large M.
  - The P_fa errors are close in both cases.
  So a staged or joint estimator makes sense: count-based estimates first, then bank-posterior-weighted (EM or variational) refinement.
- **A free goodness-of-fit test for the sensor model.** For M ≥ 3 the count histogram has more cells than parameters. A MacKenzie–Bailey-style parametric bootstrap χ² or overdispersion ĉ on K_t tests the i.i.d. sensor assumption directly. Bursty fades (more K = 0 slots), interleaved emitters (excess K ≥ 2) and jammer leakage all show up as overdispersion. This addresses the known gap "slot-synchronous i.i.d. sensor" at almost no cost.
- **Bursty fades.** Copy Hines et al.: add a two-state Markov "sensor state" (good/faded) that modulates P_d, a Gilbert–Elliott detection channel. Run it as a product HMM with the generator state; for deterministic generators this only doubles the state space. `momentuHMM`-style covariates on the transition matrix (SNR, jam on/off) carry over directly.
- **Structured false positives.** The Provete et al. result predicts that if P_fa rises with the jammer's own activity (adjacent-channel leakage) or with co-channel interference, a constant-P_fa bank will be biased in a structured way, and more look-through will not fix it. Make P_fa a function of the jam plan.
- **Interleaved emitters and decoys.** Two-species misidentification (Chambert 2018b) and the latent multinomial (Link 2010) give a likelihood-based alternative to OTS's hard sorter (`sorter.py`). Observed detection histories become a known many-to-one map of latent per-emitter histories, sampled by MCMC or handled in the bank.
- **Soft detections.** Rhinehart's continuous-score model maps onto using the energy-detector statistic (or its SNR) as a two-component mixture instead of thresholding into binary detections. Katsis et al.'s threshold sensitivity is the ecological version of the CFAR-threshold problem. This is a cheap, publishable extension of `SensorAwareEmission`.
- **Choosing which slots to verify.** ACORN's expected-information-gain selection of samples to review maps onto choosing *which look-through slots to spend* (the jammer pauses to listen) so as to learn (P_d, P_fa) and the generator fastest.
- **Effort.** Count-based moment/ML estimator plus GOF: 1–2 weeks. Joint online (P_d, P_fa) with a Beta-Bernoulli EM or a (P_d, P_fa) grid as an outer bank: 3–5 weeks. Markov-detection fades: 2–3 weeks. Continuous-score emission: 2–4 weeks.
- **Capture–recapture for net size.** If several asynchronous narrowband looks each detect a subset of emitters in an FH network, closed-population capture–recapture (with Link's misidentification model when RF fingerprints are uncertain) estimates the *number of emitters*. I found no EW use of this (see Gaps).

### Gaps
- Could not read Royle & Link (2006) in full to confirm its identifiability discussion (multimodality, p11 > p10). Treat the "ecology needs an ordering constraint" statement as plausible, not verified.
- Could not confirm pages and volumes for Miller et al. 2011, Langrock et al. 2012 and Glennie et al. (online 2022, issue 2023).
- I did not find any paper that applies occupancy or false-positive occupancy models to RF spectrum sensing, ESM or frequency hopping. Absence in OpenAlex/Consensus/SciSpace searches is suggestive, not proof.
- N-mixture identifiability critiques (Barker et al. 2018, Biometrics; Kéry 2018, Ecology) are relevant to "how many emitters" but were not verified here [U].
- Spatial capture–recapture for acoustic detector arrays (Efford, Dawson & Borchers 2009) is the natural model for a multi-receiver ESM array but was not verified [U].

---

## Q2. Multi-target tracking (random finite sets, JPDA/MHT, track-before-detect): how would multi-emitter FH sorting plus per-emitter generator identification look as an RFS problem, and has it been done?

### Takeaway
RFS filters already give principled machinery for three things OTS fixes by hand:
- an unknown number of emitters (birth and death);
- an unknown and time-varying P_d and clutter rate (Beta- and Gamma-augmented states);
- a single emitter that may or may not be present (the Bernoulli filter).

FH-specific RFS work exists: multi-target FH spectrum tracking with a PHD filter (2024), a particle filter for an FH signal with unknown pattern (2009), and multi-emitter GLMB tracking from raw signals (2025). None makes the single-target state a *generator program*. A labelled-RFS filter whose per-label mode is a generator hypothesis (jump-Markov over the bank), with binomial clutter and channel collisions, appears to be new.

### Cited Findings
**Lineage**
- Mahler (2003) derived the PHD filter, which propagates the first moment of the multitarget posterior and handles multiple sensors, non-constant P_d, Poisson false alarms, and target birth, spawning and death (IEEE TAES 39(4):1152–1178) — [Mahler 2003](https://doi.org/10.1109/TAES.2003.1261119) [C]; abstract via [Consensus](https://consensus.app/papers/details/w:b2da90f2-c004-49b3-8b0e-5aebb6f47122/?utm_source=claude_desktop).
- Vo & Vo (2013) introduced labelled RFS and the GLMB conjugate prior, giving tracks identities (IEEE TSP 61(13):3460–3475) — [Vo & Vo 2013](https://doi.org/10.1109/TSP.2013.2259822) [C]. Vo, Vo & Phung (2014) gave the labelled-RFS Bayes multi-target tracking filter (IEEE TSP 62(24):6554–6567) — [Vo et al. 2014](https://doi.org/10.1109/TSP.2014.2364014) [C]. Vo, Vo & Hoang (2017) made GLMB efficient with joint prediction–update and Gibbs-sampling truncation, linear in measurements and quadratic in hypothesised objects — [Vo et al. 2017](https://doi.org/10.1109/tsp.2016.2641392) [S].
- García-Fernández et al. (2018) derived the PMBM filter directly and showed that δ-GLMB is a special case of a multi-Bernoulli mixture — [García-Fernández et al. 2018, IEEE TAES](https://doi.org/10.1109/taes.2018.2805153) [S]. Trajectory PMBM filters (2020, 2024) estimate whole trajectory sets — [García-Fernández et al. 2020, IEEE TSP](https://doi.org/10.1109/tsp.2020.3017046) [S]; [Granström et al. 2024, IEEE TAES](https://doi.org/10.1109/taes.2024.3517576) [S].
- Vo et al. (2024) give an overview of labelled RFS estimation, including trajectories, spawning and implementations — [Vo et al. 2024, IEEE TSP](https://consensus.app/papers/details/w:04469841-8c4a-4efb-a9fd-ab5d064bf9ac/?utm_source=claude_desktop) [S].
- Ristic, Vo, Vo & Farina (2013) is the tutorial on Bernoulli filters: one target that may be present or absent, with clutter and imperfect detection (IEEE TSP 61(13):3406–3430) — [Ristic et al. 2013](https://doi.org/10.1109/TSP.2013.2257765) [C].

**Unknown P_d and clutter (the online-calibration lineage)**
- Mahler, Vo & Vo (2011) proposed PHD/CPHD filters that *learn the clutter rate and detection profile while filtering*, with closed forms using Beta (for P_d) and Gaussian mixtures; parameter mismatch otherwise biases estimates (IEEE TSP; 261 citations in Consensus) — [Mahler, Vo & Vo 2011](https://consensus.app/papers/details/w:815dc843-6f2d-4cd3-8c4a-2d4af91d43a6/?utm_source=claude_desktop) [S].
- Punchihewa et al. (2018) made the GLMB filter learn clutter and detection parameters on the fly, provided they "do not fluctuate rapidly compared to the data rate" (IEEE TSP) — [Punchihewa et al. 2018](https://consensus.app/papers/details/w:e2975447-16cc-4e72-9ab3-8b07f66376f2/?utm_source=claude_desktop) [S].
- The same idea now exists for PMBM (Beta for P_d, 2023), JPDA (multi-Bernoulli estimation of P_d and clutter, 2017) and multi-sensor GLMB (2021) — [Xie et al. 2023, IEEE Sensors J.](https://consensus.app/papers/details/w:766f547d-56c5-4238-a37c-7e8eaa749994/?utm_source=claude_desktop) [S]; [He et al. 2017, MFI](https://consensus.app/papers/details/w:3aa85447-b8a3-43d3-8fe6-ad8536e4bd0c/?utm_source=claude_desktop) [S]; [Do et al. 2021, Signal Processing](https://consensus.app/papers/details/w:fc0bf199-1f45-4bc1-a465-ba5fa87cadc2/?utm_source=claude_desktop) [S].
- García-Fernández et al. (2023) proved PMBM is conjugate for *general* target-generated measurement models and *arbitrary* clutter, and implemented negative-binomial clutter with Gibbs-sampled association hypotheses — [García-Fernández et al. 2023, IEEE TSP](https://consensus.app/papers/details/w:e64e2fe6-cf55-44a8-afce-72edc0d951a0/?utm_source=claude_desktop) [S].
- Cao et al. (2026) extend PHD/CPHD to a *generic observation model* (merged or closely spaced observations, superpositional sensors) by KL projection — [Cao et al. 2026, IEEE TSP](https://consensus.app/papers/details/w:65ae1da8-9004-4168-a2cb-623facbe9d37/?utm_source=claude_desktop) [S].

**Jump-Markov (multiple-model) RFS and track-before-detect**
- A multiple-model PMBM over a jump Markov system exists for manoeuvring targets — [Li, Kong & Yi 2020, IEEE Sensors J.](https://doi.org/10.1109/jsen.2020.3022669) [S].
- Nguyen, Rezatofighi, Vo et al. (2019) built a track-before-detect labelled-RFS filter with a jump Markov system for multiple radio-tagged objects, with POMDP path planning for the sensing UAV. It beat detection-based filters at low SNR — [Nguyen et al. 2019, IEEE TSP](https://doi.org/10.1109/tsp.2019.2939076) [S].
- Papi et al. (2015) gave a GLMB approximation used for radar track-before-detect at low SNR — [Papi et al. 2015, IEEE TSP](https://doi.org/10.1109/tsp.2015.2454478) [S].

**FH- and emitter-specific RFS work (closest prior art)**
- Wang et al. (2024) propose a dynamic temporal-perception PHD (DTP-PHD) filter for *spectrum tracking of multiple targets with time-sparse FH signals*. It uses a periodicity-alignment likelihood ratio to estimate each target's time-transition function and extracts per-target spectrum tracks (IEEE SPL) — [Wang et al. 2024](https://consensus.app/papers/details/w:978af51d-acd2-48d1-abfe-e2077899396b/?utm_source=claude_desktop) [S].
- Valyrakis et al. (2009) track a frequency-hopped signal *without knowledge of its hopping pattern*, using a state-space model of random carrier and hop timing and Rao-Blackwellised particle filters, evaluated on simulated and measured data (IEEE TSP) — [Valyrakis et al. 2009](https://consensus.app/papers/details/w:5605c2bb-cb5b-462f-9fc4-0af9b5b795e4/?utm_source=claude_desktop) [S].
- Chen, Gao & Chisci (2025) track a time-varying number of non-cooperative emitters *directly from received signals* with a GLMB filter and a TDOA-based likelihood, avoiding detect-then-track (IEEE TSP) — [Chen et al. 2025](https://doi.org/10.1109/tsp.2025.3595842) [S].
- Eriksson (2025) derives single-detection-per-scan PHD, CPHD and PMB filters for passive radio emitters whose pulse rate, and so detection rate, varies with network activity (FUSION) — [Eriksson 2025](https://consensus.app/papers/details/w:645ab70a-65ef-4c95-bd54-909e1b563301/?utm_source=claude_desktop) [S].
- FH tracking and network sorting outside RFS uses compressed-sensing receivers (modulated wideband converters with dynamic-programming feedback) — [Lei et al. 2019, Appl. Sci.](https://consensus.app/papers/details/w:93609a23-91cc-419f-992a-40fc54a3204a/?utm_source=claude_desktop) [S]. It also uses HMM-enhanced Bayesian compressive sensing for hop timing with *missing observations* — [Wang et al. 2022, IEEE Commun. Lett.](https://scispace.com/papers/hopping-time-estimation-of-frequency-hopping-signals-based-9sz9mtaj?utm_source=claude&utm_medium=tool) [S]; [Liu et al. 2018, IEEE TSP](https://scispace.com/papers/structure-aware-bayesian-compressive-sensing-for-frequency-5g6clz6ohy?utm_source=claude&utm_medium=tool) [S]. Sidiropoulos, Swami & Sadler (2005) estimate hop period when "hops may be missed ... or the emitter may hop out of band" — [Sidiropoulos et al. 2005, IEEE TSP](https://scispace.com/papers/quasi-ml-period-estimation-from-incomplete-timing-data-3hymypcx2e?utm_source=claude&utm_medium=tool) [S].
- **Closest to OTS's LFSR bank:** Jeon, Choi & Yoon (2025) estimate the PN sequence behind an FHSS hop pattern from *partial-band* observation. They compare a time-frequency rank vector against PN sequences from *all primitive polynomial candidates* and report the minimum partial band needed (J. Korean Inst. Inf. Technol.) — [Jeon et al. 2025](https://scispace.com/papers/time-frequency-rank-vector-approach-for-fhss-signal-hop-n1ycmjx41qf2?utm_source=claude&utm_medium=tool) [S].

### Inferences
- **Proposed RFS formulation (my design).** Labelled multi-object state X_t = {(ℓ, g, s, φ)}:
  - ℓ is the label;
  - g ∈ bank ∪ {none} is the generator class, the jump-Markov mode;
  - s is the generator's internal state (register, seed and counter, or learner weights);
  - φ holds fingerprint and kinematic features (bearing, power, carrier-frequency offset), which `sorter.py` already simulates.

  Transitions are deterministic in s given g, with bank switching at BOCPD-style hazard; births and deaths are Poisson or Bernoulli. Each slot's measurement is the *set* of detected channels with marks. Each emitter yields at most one detection with unknown, Beta-augmented P_d. Clutter is Bernoulli per channel, so the clutter count is Binomial(M, P_fa), which is non-Poisson and under-dispersed for small M; García-Fernández et al. 2023's arbitrary-clutter PMBM covers this. Two emitters on one channel merge into one detection, a non-standard observation model of the kind Cao et al. 2026 address.

  The posterior then gives, in one object: the number of emitters, their associations, each emitter's generator posterior, P_d and P_fa, and a joint next-slot occupancy distribution. That distribution is what a multi-tone jam plan over several emitters needs.
- **What's new versus prior art.**
  - Wang 2024 models *periodicity* (time transitions) of FH targets, not generator programs.
  - Chen 2025 tracks emitter *positions*.
  - Nguyen 2019 uses jump-Markov *motion* modes.
  - Jeon 2025 does exhaustive LFSR matching for *one* emitter without a detection-error model.

  The single-object state as a *program with exact deterministic dynamics* inside a labelled-RFS posterior, with online P_d/P_fa, is the gap.
- **Implementation path in `fhew`.** Bernoulli filter first (single emitter that may be silent; replaces the implicit "always present" assumption), then GLMB with Gibbs truncation, using `SwitchTracker` or `HypothesisBank` as the per-label mode filter. Deterministic transitions make particle filters degenerate, so keep the discrete enumeration that OTS already does exactly. Report OSPA/GOSPA, which tracking reviewers expect.
- **Effort.** Bernoulli filter with Beta-augmented P_d: 3–4 weeks. Full multi-emitter GLMB/PMBM with collisions: 3–5 months.
- **Risk.** Hypothesis explosion: labels × associations × generator states. Mitigate with Gibbs truncation and gating on fingerprints.

### Gaps
- Not verified in this session: the CPHD (Mahler 2007), GM-PHD (Vo & Ma 2006), LMB (Reuter et al. 2014), Williams (2015) PMBM, MHT (Reid 1979) and JPDA (Fortmann et al. 1983) papers [U]. The report writer should add them from the earlier surveys or check them.
- The DOIs for Mahler-Vo-Vo 2011, Punchihewa 2018, Wang 2024 SPL and García-Fernández 2023 were not separately confirmed; Consensus links are given.
- Chinese-language literature on FH network sorting (跳频网台分选) is large and was not searched. An RFS-plus-generator formulation there cannot be excluded.

---

## Q3. Neuroscience and behaviour: what do spike sorting, point-process decoding with missed events, GLM-HMMs, learning-rule inference, model recovery and Bayesian-observer identification offer?

### Takeaway
Neuroscience solved three structurally identical problems:
- **Spike sorting:** attributing events to an unknown number of sources, which is emitter de-interleaving.
- **Decoding without sorting:** predicting a latent variable while marginalising source attribution, which is clusterless decoding.
- **Strategy identification:** inferring discrete, switching strategies and learning rules from choices, which is GLM-HMMs, model recovery and "observing the observer".

The most transferable items:
- clusterless marked-point-process decoding, as an alternative to OTS's sort-then-identify pipeline;
- input-driven HMMs, where switches depend on the jammer's actions;
- the model-recovery and parameter-recovery audit standard in computational psychiatry;
- Bayesian adaptive design for model discrimination (ADO), the direct ancestor of a principled probe.

### Cited Findings
- **Spike sorting.** Quiroga, Nadasdy & Ben-Shaul (2004) introduced unsupervised spike detection and sorting with wavelets and superparamagnetic clustering (Neural Comput. 16(8):1661–1687; about 2,000 citations) — [Quiroga et al. 2004](https://doi.org/10.1162/089976604774201631) [C]. Wood & Black (2008) gave a nonparametric-Bayesian (Dirichlet-process) alternative that infers the *number* of neurons and keeps sorting uncertainty (J. Neurosci. Methods 173(1):1–12) — [Wood & Black 2008](https://doi.org/10.1016/j.jneumeth.2008.04.030) [C].
- **Decoding without sorting.** Ventura (2008) decoded spike trains *without spike sorting* (Neural Comput. 20(4):923–963) — [Ventura 2008](https://doi.org/10.1162/neco.2008.02-07-478) [C]. Deng et al. (2015) decoded position from unsorted multiunit activity with a *marked point-process filter*, where spike waveform features are marks (Neural Comput. 27(7):1438–1460) — [Deng et al. 2015](https://doi.org/10.1162/neco_a_00744) [C].
- **Point-process decoding.** Brown et al. (1998) set out the statistical paradigm for Bayesian decoding of position from ensemble spike trains (J. Neurosci. 18(18):7411–7425) — [Brown et al. 1998](https://doi.org/10.1523/JNEUROSCI.18-18-07411.1998) [C]. Truccolo et al. (2005) built the point-process GLM framework relating spiking to its own history, the ensemble and covariates (J. Neurophysiol. 93(2):1074–1089) — [Truccolo et al. 2005](https://doi.org/10.1152/jn.00697.2004) [C].
- **GLM-HMM.** Ashwood et al. (2022) showed with GLM-HMMs that mice switch between discrete decision strategies (engaged, biased) within sessions. Each hidden state has its own GLM mapping stimuli to choice (Nat. Neurosci. 25(2):201–212) — [Ashwood et al. 2022](https://doi.org/10.1038/s41593-021-01007-z) [C].
- **Observing the observer.** Daunizeau et al. (2010) built a meta-Bayesian framework: the experimenter's Bayesian inference about a subject who is a Bayesian learner, identifying the subject's priors and learning model from behaviour (PLoS ONE 5(12):e15554), with a companion on deciding when to decide — [Daunizeau et al. 2010a](https://doi.org/10.1371/journal.pone.0015554) [C]; [Daunizeau et al. 2010b](https://doi.org/10.1371/journal.pone.0015555) [C].
- **Group model selection.** Stephan et al. (2009) introduced random-effects Bayesian model selection for groups, where different subjects may use different models (NeuroImage 46(4):1004–1017) — [Stephan et al. 2009](https://doi.org/10.1016/j.neuroimage.2009.03.025) [C]. Rigoux et al. (2014) revisited it with *protected exceedance probabilities*, which account for the chance that observed differences in model frequencies arise by chance (NeuroImage 84:971–985) — [Rigoux et al. 2014](https://doi.org/10.1016/j.neuroimage.2013.08.065) [C].
- **Adaptive design for model discrimination.** Cavagnaro, Myung, Pitt & Kujala (2010) choose each next stimulus to maximise mutual information between the model indicator and the response, so that cognitive models are discriminated with far fewer trials (Neural Comput. 22(4):887–905) — [Cavagnaro et al. 2010](https://doi.org/10.1162/neco.2009.02-09-959) [C].

### Inferences
- **Clusterless decoding versus OTS's sorter.**
  - Today OTS sorts detections into emitters (`sorter.py`: Kalman tracks plus a GAT), then runs the bank on the sorted stream.
  - The Deng/Ventura lesson is that hard sorting throws away attribution uncertainty, and that decoding directly from *marked* events can match or beat sort-then-decode.
  - The OTS version treats each detection's (bearing, power, CFO) as a mark. The bank's emission per slot becomes a mixture: real-emitter mark density × P_d versus decoy or clutter mark density × P_fa.
  - Tracking reviewers will point to PDA/JPDA as the classical form of "marginalise association". The neuroscience framing adds marks and the "decode the latent target, not the tracks" objective.
  - Effort: 3–5 weeks, reusing `deception.py` scenes.
- **Input-driven switching (GLM-HMM → reactive hopper).**
  - OTS's BOCPD treats generator switches as exogenous.
  - A GLM-HMM, or input-output HMM, makes the switching probability a function of inputs, here the jam plan and the probe history.
  - It then *estimates a reactive switching policy* ("switches generator after k consecutive jammed slots").
  - This sits between "oblivious" and "adaptive learner" in the bank and is directly testable with `probe.py` interventions.
  - Effort: 3–6 weeks.
- **Model and parameter recovery audit.** Computational psychiatry (Wilson & Collins 2019, already in prior surveys) expects:
  - a model-recovery confusion matrix: simulate each model, fit all, and report the probability of recovering the true one;
  - a parameter-recovery plot for each learner;
  - an "inversion matrix".

  Publishing these for OTS's bank (generator × P_d × P_fa × T, and EXP3/Hedge rate recovery with and without excitation) is cheap (1–2 weeks with existing experiments) and pre-empts identifiability critiques.
- **Fleet-level inference.** Random-effects BMS with protected exceedance probability (Stephan, Rigoux) suits a *population* of emitters, such as many radios of one make. It estimates what fraction run which generator, with a principled null of "all models equally frequent". That null is a population-level analogue of OTS's single-emitter none-of-the-above class.
- **Meta-Bayesian framing of the adaptive hopper.** An EXP3/Hedge hopper is a learner forming beliefs about the jammer; OTS's identification of its learning rule is exactly Daunizeau's "observing the observer". Citing it gives the learner-identification component a lineage outside game theory and supplies a variational toolbox (VBA) for continuous learner parameters.
- **ADO as the probe's ancestor.** Cavagnaro et al.'s mutual-information design for *model* discrimination is the cognitive-science version of what `probe.py` does with `expected_info_gain`. See Q4.

### Gaps
- No verified source found for point-process decoding that explicitly models *thinned* or *missed* spikes with an estimated detection probability. The analogy to P_d < 1 is my inference.
- Kilosort (Pachitariu et al.), Lewicki's 1998 spike-sorting review, Calhoun et al. 2019 (Nat. Neurosci.), Acerbi et al. 2014 (identifiability of Bayesian-observer models) and Palminteri et al. 2017 (falsification) were not verified [U].

---

## Q4. Bayesian optimal experimental design, active learning, sensor scheduling and search theory: how should OTS probe a reactive emitter and spend a narrowband sensing budget?

### Takeaway
OTS's probe value V = I(A;O|x) − λc is a one-step, myopic Lindley information-gain design. The 1956–2026 lineage offers:
- model-discrimination criteria (Box–Hill);
- non-myopic amortised policies that decide in milliseconds (Deep Adaptive Design and RL-based BOED);
- robust design under model misspecification;
- for a receiver that can watch only K < M channels, two classical OR answers: optimal search for a moving target (Koopman, Brown) and restless-bandit/POMDP spectrum sensing with proven myopic and Whittle-index optimality.

The research opportunity is that FH-ESM has *two* competing sensing goals: *find the hop* (search, for jamming) and *tell generators apart* (design, for identification). No found work trades them off.

### Cited Findings
- Lindley (1956) defined the expected information provided by an experiment, the basis of Bayesian design (Ann. Math. Stat. 27(4):986–1005) — [Lindley 1956](https://doi.org/10.1214/aoms/1177728069) [C].
- Box & Hill (1967) gave an entropy-based sequential design criterion to *discriminate among rival mechanistic models* (Technometrics 9(1):57–71) — [Box & Hill 1967](https://doi.org/10.1080/00401706.1967.10490441) [C].
- Chaloner & Verdinelli (1995) is the standard review of Bayesian experimental design (Stat. Sci. 10(3):273–304) — [Chaloner & Verdinelli 1995](https://doi.org/10.1214/ss/1177009939) [C].
- Foster, Ivanova, Malik & Rainforth (2021) introduced **Deep Adaptive Design (DAD)**: a design network trained offline with contrastive information bounds outputs each next design in a single forward pass, i.e. milliseconds per decision (ICML, PMLR 139:3384–3395) — [Foster et al. 2021](https://proceedings.mlr.press/v139/foster21a.html) [W].
- Blau et al. (2022) cast sequential BOED as an MDP solved with deep RL. It handles discrete design spaces and black-box models (ICML) — [Blau et al. 2022](https://proceedings.mlr.press/v162/blau22a/blau22a.pdf) [S]. Shen, Dong & Huan (2025) give variational sequential OED via RL, with model-discrimination objectives — [Shen et al. 2025, CMAME](https://doi.org/10.1016/j.cma.2025.118068) [S].
- Rainforth, Foster, Ivanova & Bickford Smith (2024) review modern BED (Stat. Sci. 39(1):100–114) — [Rainforth et al. 2024](https://doi.org/10.1214/23-STS915) [C].
- Recent frontier, all [S] preprints or new venues:
  - generalised-Bayesian (Gibbs) BOED for robustness to misspecification — [Barlas, Sloman & Kaski 2025](https://doi.org/10.48550/arxiv.2511.07671);
  - BED-LLM, which uses EIG to drive LLM question-asking in 20-Questions-style identification — [Choudhury et al., ICLR 2026](https://doi.org/10.48550/arxiv.2508.21184);
  - TestBED, an open-source BED toolkit and benchmark — [Kerrigan et al. 2026](https://doi.org/10.48550/arxiv.2611.06633).
- **Search theory.** Koopman (1956) founded the theory of search, starting with the kinematic bases of target detection (Oper. Res. 4(3):324–346; part II on target detection, 4(5):503–531) — [Koopman 1956a](https://doi.org/10.1287/opre.4.3.324) [C]; [Koopman 1956b](https://doi.org/10.1287/opre.4.5.503) [C]. Brown (1980) solved optimal search for a *moving* target in discrete time and space (Oper. Res. 28(6):1275–1289) — [Brown 1980](https://doi.org/10.1287/opre.28.6.1275) [C]. Stone, Royset & Washburn (2016) cover this in a chapter of *Optimal Search for Moving Targets* — [Stone et al. 2016](https://doi.org/10.1007/978-3-319-26899-6_3) [C].
- **Spectrum sensing as a restless bandit/POMDP.** Zhao & Krishnamachari (2007) studied the structure and optimality of myopic sensing for opportunistic spectrum access — [Zhao & Krishnamachari 2007, ICC](https://doi.org/10.1109/ICC.2007.1071) [C]. Ahmad, Liu, Javidi, Zhao & Krishnamachari (2009) proved optimality of myopic sensing in multichannel opportunistic access (IEEE TIT 55(9):4040–4050) — [Ahmad et al. 2009](https://doi.org/10.1109/TIT.2009.2025561) [C]. Liu & Zhao (2010) established indexability and optimality of the Whittle index for dynamic multichannel access (IEEE TIT 56(11):5547–5567) — [Liu & Zhao 2010](https://doi.org/10.1109/TIT.2010.2068950) [C]. The exact conditions (e.g. positively correlated Gilbert–Elliott channels) were not re-read in this session.
- Cavagnaro et al. (2010), mutual-information ADO for model discrimination, is in Q3 — [Cavagnaro et al. 2010](https://doi.org/10.1162/neco.2009.02-09-959) [C].

### Inferences
- **The two-objective sensing problem (core idea).** Suppose a narrowband receiver can watch only K of M channels per slot. Unwatched channels then yield *no observation*, which is missing by design and so ignorable in the likelihood: the per-slot likelihood is simply restricted to watched channels.
  - **Search objective (Koopman/Brown):** watch the K channels with the highest predicted probability under the bank's predictive distribution. This maximises P(detect the hop), which is what a follower jammer needs.
  - **Identification objective (Lindley/Box–Hill/Chernoff):** watch the channels where the *generator hypotheses disagree most*, maximising EIG about g.

  These can conflict. Early on, channels where two surviving LFSRs differ beat the single most likely channel. Formalise the trade-off as a POMDP with reward = jamming success + λ·information. Show that the greedy EIG policy beats search-only when the hypothesis posterior is diffuse, then hands over to search once identified. Restless-bandit results (Ahmad 2009; Liu & Zhao 2010) are baselines for the oblivious-Markov hopper and tell you when myopic is provably optimal.
- **Probe design upgrade.** Replace `probe.py`'s Beta(hits, misses) test with a Box–Hill / Cavagnaro mutual information between model indicator {oblivious, reactive-type-1..k, learner} and the predicted response, computed by the existing bank. Then amortise with DAD or Blau-style RL so the policy is non-myopic and runs at slot rate. Vershinin et al.'s cost-aware ratio criterion (prior survey) sets the cost term.
- **Robustness.** Generalised-Bayesian BOED is the principled answer to "what if the true emitter is outside the bank" during design, complementing the none-of-the-above class.
- **Codebase work.**
  - Add a `watch_mask` to `SensorModel.observe` and to `SensorAwareEmission` (skip unwatched channels).
  - Add policies: random, top-K predictive (search), greedy EIG (design), Whittle (restless bandit) and a DAD/RL policy.
  - Experiments: identification time and jam success versus K/M.
  - Effort: 3–4 weeks without DAD; +4–8 weeks for an amortised policy.

### Gaps
- Not verified in this session: Atkinson & Fedorov 1975 (T-optimality), Whittle 1988 (restless bandits), Krishnamurthy 2002 (HMM sensor scheduling) and Hero & Cochran 2011 (sensor-management review) [U].
- I found no paper combining a search objective and a model-discrimination objective for a hopping emitter. Absence in searches is not proof.

---

## Q5. Cognitive science and multi-agent AI: what do Bayesian theory of mind, I-POMDPs, type-based reasoning (HBA), machine ToM and in-context opponent modelling add?

### Takeaway
OTS's generator bank is a *type space* in the ad-hoc-teamwork sense, and its Bayesian posterior over types is exactly the Harsanyi–Bellman Ad hoc (HBA) belief. Multi-agent AI supplies four things OTS can use:
- convergence results for that belief, including when the true type is not in the space (Albrecht, Crandall & Ramamoorthy 2016);
- a frequentist test of whether *any* hypothesised behaviour fits, an alternative to a fixed none-of-the-above class (Albrecht & Ramamoorthy 2015);
- switch detection for non-stationary opponents;
- *safe exploitation*: exploit an identified opponent with bounded loss if the model is wrong.

Transformer in-context opponent modelling (2024–2026) is the neural analogue of the bank and is provably equivalent to posterior sampling over opponent policies.

### Cited Findings
- Baker, Saxe & Tenenbaum (2009) model action understanding as *inverse planning*: Bayesian inversion of a rational planner to infer goals (Cognition 113(3):329–349) — [Baker et al. 2009](https://doi.org/10.1016/j.cognition.2009.07.005) [C].
- Gmytrasiewicz & Doshi (2005) defined interactive POMDPs, with beliefs over other agents' models nested to finite depth (JAIR 24:49–79) — [Gmytrasiewicz & Doshi 2005](https://doi.org/10.1613/jair.1579) [C]. Doshi, Gmytrasiewicz & Durfee (2020) review recursive modelling of other agents (AIJ 279:103202) — [Doshi et al. 2020](https://doi.org/10.1016/j.artint.2019.103202) [C].
- Albrecht, Crandall & Ramamoorthy (2016) analyse beliefs over *hypothesised behaviours* (types) in HBA: when beliefs converge, and how wrong hypotheses affect them (AIJ 235:63–94) — [Albrecht et al. 2016](https://doi.org/10.1016/j.artint.2016.02.004) [C].
- Albrecht & Ramamoorthy (2015) propose a frequentist hypothesis test of whether an agent's observed behaviour matches a hypothesised model. It combines multiple metrics, learns the test distribution during interaction, and has asymptotic correctness guarantees (UAI 2015) — [PMLR r13 page](https://proceedings.mlr.press/r13/albrecht15a.html) [W]. Page numbers differ between sources (PMLR 79–88 vs lab listing 52–61), per the [Edinburgh record](https://www.research.ed.ac.uk/portal/en/publications/are-you-doing-what-i-think-you-are-doing-criticising-uncertain-agent-models(d4e6e4d8-aabb-4763-82fe-73dfdc8c832d).html).
- Nashed & Zilberstein (2022) survey opponent modelling in *adversarial* domains (JAIR 73:277–327) — [Nashed & Zilberstein 2022](https://doi.org/10.1613/jair.1.12889) [C]. Albrecht & Stone (2018, AIJ) is the general survey [U; not re-verified this session].
- Hernandez-Leal et al. (2017) detect *switches* of non-stationary opponents efficiently (JAAMAS 31(4):767–789), with a companion on exploration against such opponents (JAAMAS 31(5):971–1002) — [Hernandez-Leal et al. 2017a](https://doi.org/10.1007/s10458-016-9352-6) [C]; [Hernandez-Leal et al. 2017b](https://doi.org/10.1007/s10458-016-9347-3) [C].
- Ganzfried & Sandholm (2015) define *safe opponent exploitation*: exploit opponent weaknesses while guaranteeing at least the game value in expectation (ACM TEAC 3(2):1–28; EC 2012 version) — [Ganzfried & Sandholm 2015](https://doi.org/10.1145/2716322) [C]. Ganzfried & Sun (2018) do Bayesian opponent exploitation in imperfect-information games — [Ganzfried & Sun 2018, CIG](https://doi.org/10.1109/CIG.2018.8490452) [C].
- Rabinowitz et al. (2018) built ToMnet, a meta-learned network that forms a prior over agent types and infers an individual agent's characteristics from few observations. It models random, algorithmic and deep-RL agents and passes a false-belief test (ICML, PMLR 80:4218–4227) — [Rabinowitz et al. 2018](https://proceedings.mlr.press/v80/rabinowitz18a.html) [W].
- **In-context opponent modelling.**
  - TAO (Jing et al., ICLR 2024) does offline opponent modelling with transformer in-context learning, and proves equivalence to Bayesian posterior sampling over opponents and convergence of opponent-policy recognition — [Jing et al. 2024a](https://openalex.org/W7236514615) [S].
  - OMIS (NeurIPS 2024) adds decision-time search with an in-context opponent imitator — [Jing et al. 2024b](https://doi.org/10.52202/079017-1967) [S].
  - OEOM (AAAI 2025) generates diverse opponents by population-based training to reduce out-of-distribution failures — [Jing et al. 2025](https://doi.org/10.1609/aaai.v39i22.34488) [S].
  - StratFormer (2026 preprint) models and exploits opponents in Leduc poker while regularising toward equilibrium for safety — [Caen et al. 2026](https://doi.org/10.48550/arxiv.2604.25796) [S].
  - Transformers provably approximate Nash equilibria in context in two-player zero-sum games — [Shi et al., NeurIPS 2024](https://doi.org/10.52202/079017-4196) [S].

### Inferences
- **Vocabulary that buys credibility.** Present the bank as a *type space*, the posterior as an *HBA belief*, and the none-of-the-above class as a *model-criticism* problem (Albrecht & Ramamoorthy 2015). That puts OTS inside a mature AAMAS/AIJ line and lets the authors cite convergence results instead of re-deriving them.
- **Safe exploitation for the jam plan.** OTS's jam plan exploits the identified hopper. Ganzfried–Sandholm safe exploitation, or a restricted-Nash-response-style interpolation between the exploitative plan and the equilibrium (uniform) barrage, gives a *guarantee*: the jammer never does worse than the equilibrium value even if identification is wrong. That gives a precise answer to "what if the conformal set is confidently wrong". Effort: 3–5 weeks, using `allocator.py` and `inverse_game.py`.
- **I-POMDP for adaptive learners.** An EXP3 hopper modelling the jammer, which in turn models the hopper, is a level-2 I-POMDP. OTS's learner-identification plus persistent excitation is a tractable special case. Saying so frames the contribution for multi-agent reviewers.
- **In-context opponent models as the DL baseline.** TAO's "transformer ≈ posterior sampling over opponent types" is the neural twin of OTS's explicit bank and the right DL comparator. OEOM's population-generated opponents are the right *training-distribution* design for any neural expert in `pvm/`.

### Gaps
- Baker et al. 2017 (Nature Human Behaviour) and Albrecht & Stone 2018 (AIJ) were not verified in this session [U]. LOLA and opponent-shaping papers (Foerster et al. 2018 and successors) were not verified [U]; they are relevant if OTS steers an adaptive hopper's learning.
- No in-context opponent-modelling work found for RF or electronic warfare.

---

## Q6. Cybersecurity: what transfers from protocol reverse engineering, moving-target defence, PRNG state recovery, covert channels, concept-drift IDS, and honeypots and deception?

### Takeaway
Security research has done "recover a hidden generator from partial outputs and predict it" in practice for decades: TCP ISNs, PHP's Mersenne Twister, Linux `prandom`, Bluetooth hop selection. Four transfers matter for OTS:
- **Partial-output PRNG state recovery:** a channel index is a truncated PRNG output.
- **Active state-machine learning (model learning, L\*):** infer a reactive system's behaviour from input–output queries and fingerprint implementations by their state machines.
- **Conformal p-value drift detectors (Transcend):** a deployed classifier flags inputs that no known class explains, which is OTS's none-of-the-above problem.
- **Real FH systems with public specifications (Bluetooth AFH, BLE CSA#1/#2):** they have sniffing literature and datasets, and adaptive hopping that defeats naive sequence recovery.

### Cited Findings
**Protocol reverse engineering and model learning**
- Cui, Kannan & Wang (2007) introduced *Discoverer*, which infers message formats from network traces by recognising protocol idioms. Over 90% of inferred formats correspond to exactly one true format, covering over 95% of messages (USENIX Security, pp. 199–212) — [USENIX page](https://www.usenix.org/conference/16th-usenix-security-symposium/discoverer-automatic-protocol-reverse-engineering-network) [W].
- Kleber, Maile & Kargl (2019) survey protocol-RE algorithms for static traffic analysis and decompose the tools into mechanisms (IEEE COMST 21(1):526–561, doi 10.1109/COMST.2018.2867544) — [FAU record](https://cris.fau.de/publications/209863189) [W].
- De Ruiter & Poll (2015) infer TLS implementations' *state machines* by black-box active learning (an adapted L\*, Mealy-machine model). They found new flaws in GnuTLS, JSSE and OpenSSL, and noted that each implementation's state machine is distinct and so usable for *fingerprinting* (USENIX Security, pp. 193–206) — [USENIX page](https://www.usenix.org/conference/usenixsecurity15/technical-sessions/presentation/de-ruiter) [W]; [paper PDF](https://www.cs.ru.nl/~erikpoll/papers/tls_fuzzing.pdf) [W].

**PRNG state recovery**
- Argyros & Kiayias (2012) recover the internal state of PHP's Mersenne Twister and glibc's LFSR-based generator *even from truncated outputs*, and break password-reset tokens in MediaWiki, Joomla, Gallery and osCommerce (USENIX Security, pp. 81–96) — [USENIX page](https://www.usenix.org/conference/usenixsecurity12/technical-sessions/presentation/argyros) [W]; [paper](https://crypto.di.uoa.gr/CRYPTO.SEC/Randomness_Attacks_files/paper.pdf) [W].
- Klein (2021) showed that Linux's shared `prandom` PRNG lets an attacker rebuild state from one layer's outputs and predict another layer's values. Observed TCP/IPv6 flow labels, UDP source ports or IPv4 IP-IDs predict DNS source ports, speeding cache poisoning by about 3,000–6,000×; the same recovered state tracks devices (IEEE S&P 2021, pp. 1179–1196; doi 10.1109/SP40001.2021.00054) — [HUJI record](https://cris.huji.ac.il/en/publications/cross-layer-attacks-and-how-to-use-them-for-dns-cache-poisoning-d/) [W]; [CPS-VO entry](https://archive.cps-vo.org/node/83303) [W].

**Bluetooth hopping recovery: real, public FH generators**
- BlueEar (Albazrqaoe, Huang & Xing, MobiSys 2016, pp. 333–345) sniffs Bluetooth Classic with two cheap radios. It predicts *vendor-specific adaptive frequency hopping* with statistical models and lightweight ML, and proposes a master-side countermeasure that sharply lowers capture rate. Reported figures differ: a 70% reduction (thesis) versus capture falling to 20% (journal). An IEEE/ACM ToN version followed in 2019 (27(1):71–84) — [paper PDF](https://www.cs.cityu.edu.hk/~jhuan9/papers/blueear16mobisys.pdf) [W]; [code](https://github.com/albazrqa/BluEar) [W].
- Sarkar et al. (2019) estimate a BLE connection's interval, hop increment and channel map with a *single-channel* Ubertooth sniffer, reporting over 80% accuracy (GLOBECOM) — [Sarkar et al. 2019](https://scispace.com/papers/a-robust-algorithm-for-sniffing-ble-long-lived-connections-3a8idnuv2u?utm_source=claude&utm_medium=tool) [S].
- Karoliny, Blazek & Springer (2023) reconstruct the connection parameters and channel-selection algorithm of *multiple* BLE connections by passively listening to one channel, and predict future channel access. A public SDR dataset accompanies it (InSecTT BLE Channel Sniff Dataset, 2022) — [Karoliny et al. 2023](https://scispace.com/papers/predicting-the-channel-access-of-bluetooth-low-energy-12t9d8r4?utm_source=claude&utm_medium=tool) [S]; [dataset](https://scispace.com/papers/insectt-ble-channel-sniff-dataset-3zw2sp1maf?utm_source=claude&utm_medium=tool) [S].
- BLE Channel Selection Algorithm #2 derives the channel from the connection event counter and the access address, unlike CSA#1's hop-increment scheme — [MathWorks CSA documentation](https://www.mathworks.com/help/bluetooth/ug/bluetooth-le-channel-selection-algorithms.html) [W]. A practitioner issue on the open-source sniffer btlejack reports that hop-increment recovery is disrupted by frequent *channel-map updates* and fails on CSA#2 devices — [btlejack issue #77](https://www.github.com/virtualabs/btlejack/issues/77) [W, grey literature].
- ML-based AFH-map prediction has been revisited (SVM on spectrum-sensing features) — [Lee, Park & Roh 2021, Energies](https://scispace.com/papers/revisiting-adaptive-frequency-hopping-map-prediction-in-40mh1s4a55?utm_source=claude&utm_medium=tool) [S]. A GPU-based full-band BLE sniffer exists — [Cominelli, Patras & Gringoli 2020](https://scispace.com/papers/one-gpu-to-snoop-them-all-a-full-band-bluetooth-low-energy-34q3dbg2gm?utm_source=claude&utm_medium=tool) [S].

**Moving-target defence**
- Port and address hopping is "inspired by the well-known frequency hopping mechanism". Lee & Thing's (2004) random port hopping changes the server port as a function of time and a shared key, so predictability rests on key secrecy. RPAH layers source, service and time parameters — [IEICE paper on port-address hopping](https://www.jstage.jst.go.jp/article/transinf/E100.D/3/E100.D_2016EDP7304/_article/-char/en) [W]; summary of Lee & Thing and RPAH from web search snippets [U for the primary papers]. Sengupta et al. (2020) survey MTD for network security (IEEE COMST 22(3):1909–1941) — [Sengupta et al. 2020](https://doi.org/10.1109/COMST.2020.2982955) [C].
- I found no academic paper that specifically *attacks* port hopping by predicting the hop sequence (see Gaps).

**Covert channels and regularity tests**
- Gianvecchio & Wang (2007) detect covert timing channels with an entropy-based test (corrected conditional entropy) that flags *regularity* in inter-packet delays (CCS, pp. 307–316), with a journal version in IEEE TDSC 8(6):785–797 (2011) — [Gianvecchio & Wang 2007](https://doi.org/10.1145/1315245.1315284) [C]; [2011](https://doi.org/10.1109/TDSC.2010.46) [C].

**Concept drift with conformal evaluators**
- Transcend (Jordaney et al., USENIX Security 2017) detects concept drift in deployed malware classifiers using a *conformal evaluator*. Nonconformity-based p-values flag aging models before accuracy collapses — [USENIX PDF](https://s2lab.cs.ucl.ac.uk/downloads/sec17-jordaney.pdf) [W].
- "Transcending Transcend" (Barbero et al., IEEE S&P 2022) recasts it with inductive and cross-conformal evaluators — [IEEE Xplore 9833659](https://ieeexplore.ieee.org/document/9833659) [W].

**Defensive deception**
- Pawlick, Colbert & Zhu (2019) give a game-theoretic taxonomy of defensive deception: honeypots, obfuscation, moving target (ACM CSUR 52(4)) — [Pawlick et al. 2019](https://doi.org/10.1145/3337772) [C].

### Inferences
- **Partial-output recovery equals OTS's emission.** An FH channel index is the low log₂M bits, or a mod-M reduction, of a PRNG state. Argyros–Kiayias recover state from *truncated* MT and LFSR outputs, but noiselessly. OTS's contribution can be framed as *noisy* truncated-output state recovery: missing and spurious outputs, quantified by (P_d, P_fa). Klein's cross-layer result suggests a new threat model: if a device's FH generator shares state or key with another observable (a second radio, or packet IDs), recovering one predicts the other.
- **Active model learning for reactive hoppers.** Treat a reactive emitter as a Mealy machine: input = the jam/probe pattern in a slot, output = the next channel or switch. Probing becomes membership queries, and de Ruiter & Poll show distinct implementations yield distinct state machines that can be fingerprinted. OTS's `pvm/` (propose–verify–mix program synthesis) is the passive half of this. An active-learning loop with *noisy* outputs (P_d < 1) would be new. The catch is that classical L\* needs resets and equivalence queries, which a live adversary does not grant.
- **Transcend as precedent for conformal none-of-the-above.** OTS's conformal sets and none-of-the-above class do what Transcend does for malware families: flag observations no known class explains. Citing Transcend and its revisit shows the idea works in an adversarial, drifting domain. The TESSERACT-style temporal evaluation protocol (train only on the past) [U] gives an evaluation template.
- **Regularity tests as model-free H0 checks.** Corrected conditional entropy is a model-free "is there structure at all" test. It complements OTS's PRF-indistinguishability H0 and gives a baseline that needs no bank.
- **Bluetooth AFH as a real reactive hopper.** Classic Bluetooth AFH adapts its channel map to interference, which makes it a real reactive emitter. A bench experiment can inject narrowband interference on chosen channels (in a shielded enclosure or cabled setup) and test whether the hop set reacts. That is OTS's interventional reactivity test on a real system. BLE CSA#1 (hop-increment) versus CSA#2 (keyed PRNG) gives a real identification problem with known ground truth. The InSecTT single-channel dataset provides lossy, partial-band observations. Detailed planning is in the sibling note.
- **Effort.** Literature framing: days. Noisy-output active model learning with `pvm/`: 2–3 months. BLE/AFH validation: 1–3 months, depending on hardware.

### Gaps
- Not verified: Netzob (Bossert et al. 2014), Prospex (Comparetti et al. 2009), Angluin's L\* (1987), Vaandrager's "Model learning" (CACM 2017), TCP ISN prediction (Morris 1985; Bellovin 1989; Zalewski 2001), V8 `Math.random` (xorshift128+) recovery (grey literature only), TESSERACT (Pendlebury et al. 2019) and Cabuk et al. 2004 [U].
- No peer-reviewed attack on port/address hopping that *learns* the hop sequence was found. Only "sensitivity analysis of random port hopping" (Hari & Dohi) surfaced, as a title.
- Availability and licence of the InSecTT dataset were not checked.

---

## Q7. Econometrics and forecasting: what do regime switching, forecast combination, proper scoring and density-forecast evaluation, and the Model Confidence Set add, especially as an alternative to a single none-of-the-above class?

### Takeaway
Econometrics supplies three things:
- the ancestry of OTS's switching bank (Hamilton's Markov switching; forecast combination from Bates–Granger to dynamic model averaging);
- the evaluation language Q1 reviewers expect (strictly proper scores, calibration, anytime-valid forecast comparison);
- two principled alternatives to a hard-coded none-of-the-above class: the **Model Confidence Set** (keep every hypothesis not rejected at level α) and **optimal prediction pools**, which do not collapse onto one wrong model in the M-open case.

### Cited Findings
- Hamilton (1989) introduced Markov-switching regime models with the filter over discrete hidden regimes (Econometrica 57(2):357–384) — [Hamilton 1989](https://doi.org/10.2307/1912559) [C].
- Bates & Granger (1969) founded forecast combination (Oper. Res. Q. 20(4):451–468) — [Bates & Granger 1969](https://doi.org/10.1057/jors.1969.103) [C]. Timmermann (2006) is the handbook review of forecast combinations (Handbook of Economic Forecasting 1:135–196) — [Timmermann 2006](https://doi.org/10.1016/S1574-0706(05)01004-9) [C].
- Raftery, Kárný & Ettler (2010) introduced *dynamic model averaging* (DMA): online model averaging with forgetting so that weights track a changing best model (Technometrics 52(1):52–66) — [Raftery et al. 2010](https://doi.org/10.1198/TECH.2009.08104) [C].
- Geweke & Amisano (2011) introduced *optimal prediction pools*: linear pools with weights chosen to maximise the log predictive score, which assign positive weight to several models when none is true, unlike BMA (J. Econometrics 164(1):130–141) — [Geweke & Amisano 2011](https://doi.org/10.1016/j.jeconom.2011.02.017) [C]. The BMA-concentrates contrast is the paper's well-known message, stated from my knowledge of it.
- Gneiting & Raftery (2007) set out strictly proper scoring rules (log, Brier/quadratic, CRPS) and their use in estimation (JASA 102(477):359–378) — [Gneiting & Raftery 2007](https://doi.org/10.1198/016214506000001437) [C].
- Hansen, Lunde & Nason (2011) introduced the **Model Confidence Set**: a set of models containing the best one with a given confidence, obtained by sequential elimination tests on loss differences (Econometrica 79(2):453–497) — [Hansen et al. 2011](https://doi.org/10.3982/ECTA5771) [C].
- Henzi & Ziegel (2022) give *anytime-valid* sequential inference on probability-forecast performance (e-values for comparing forecasts) (Biometrika 109(3):647–663) — [Henzi & Ziegel 2022](https://doi.org/10.1093/biomet/asab047) [C]. Choe & Ramdas (2024) give anytime-valid confidence sequences and e-processes for comparing two sequential forecasters on proper scores (Oper. Res. 72(4):1368–1387) — [Choe & Ramdas 2024](https://doi.org/10.1287/opre.2021.0792) [C]. Dimitriadis et al. (2023) give honest calibration assessment for binary predictions (Biometrika 110(3):663–680) — [Dimitriadis et al. 2023](https://doi.org/10.1093/biomet/asac068) [C].

### Inferences
- **An anytime-valid Generator Confidence Set (GCS) instead of a single none-of-the-above class.**
  - Run pairwise or one-versus-rest e-processes on log-score differences among bank members (Choe–Ramdas, Henzi–Ziegel).
  - Eliminate any hypothesis whose e-value against the current best exceeds 1/α. The surviving set is an MCS with *time-uniform* coverage.
  - "None of the above" then becomes an *empty* set (every member rejected against a model-free comparator, such as the universal predictor or uniform), not a single extra class that competes in the posterior.
  - This fits OTS's e-process stopping, gives a reportable object ("the emitter is one of {LFSR-15 taps A, B}" at 95%), and connects to Albrecht & Ramamoorthy's agent-model criticism.
  - Effort: 3–5 weeks using `stopping.py`.
- **Fixed-Share as a dynamic pool.** Fixed-Share, DMA (forgetting) and Geweke–Amisano pools are three answers to "best model changes or none is true". A direct comparison (log score, calibration of the predictive, recovery time after a switch) is an inexpensive experiment that anchors the predictor in econometrics and online learning at once. My inference is that DMA's forgetting and Fixed-Share's uniform mixing are both tracking mechanisms, but their behaviour under a none-of-the-above truth may differ.
- **Evaluation.** For the categorical next-channel forecast, report log score and Brier score with anytime-valid comparisons against baselines (Choe–Ramdas), plus calibration curves of top-1 probability (Dimitriadis et al.). This is more convincing to Q1 statistics reviewers than accuracy curves alone.
- **Hamilton ancestry.** OTS's switching bank with a hazard is a discrete-regime filter. A Hamilton/IMM-style fixed-transition baseline was already recommended in the prior survey; time-varying transition probabilities (switching that depends on covariates such as jam state) are the econometric form of the GLM-HMM idea in Q3.

### Gaps
- Not verified in this session: Diebold, Gunther & Tay 1998 (PIT density-forecast evaluation), Czado, Gneiting & Held 2009 (randomised PIT for discrete forecasts), Giacomini & White 2006 (conditional predictive ability), Yao et al. 2018 (stacking) and Diebold–Lee–Weinbach 1994 (time-varying transition probabilities) [U].
- Whether an anytime-valid *Model Confidence Set* has been formally published (as opposed to pairwise anytime-valid comparisons) was not established.

---

## Q8. Surveillance and epidemiology: what does nowcasting under under-reporting and reporting delays offer for missed and delayed detections?

### Takeaway
Nowcasting faces OTS's two sensor gaps in another guise: *under-reporting* (P_d < 1) and *reporting delay* (timing jitter or latency between occurrence and detection). Its main lessons:
- Delay distributions can be estimated jointly with the latent process, including right-truncation.
- Under-reporting rates are only weakly identified without informative priors or validation data, which mirrors OTS's need for structure or look-through slots.
- Nowcasts are routinely judged with proper scoring rules.

### Cited Findings
- Höhle & an der Heiden (2014) built Bayesian nowcasting of occurred-but-not-yet-reported events. Right-truncation of the reporting-delay distribution is handled conjugately (generalised Dirichlet), extended to a hierarchical model with discrete-time survival for delays. Changes in the delay distribution occurred because of interventions, and proper scoring rules for counts were used for evaluation (Biometrics) — [Höhle & an der Heiden 2014](https://doi.org/10.1111/biom.12194) [S].
- McGough et al. (2020) proposed *Nowcasting by Bayesian Smoothing* (NobBS) for real-time epidemic tracking with reporting delays (PLoS Comput. Biol.) — [McGough et al. 2020](https://doi.org/10.1371/journal.pcbi.1007735) [S]. Günther et al. (2021) nowcast COVID-19 in Bavaria with time-varying delays — [Günther et al. 2021, Biom. J.](https://doi.org/10.1002/bimj.202000112) [S]. Bergström et al. (2022) add leading indicators to Bayesian nowcasting — [Bergström et al. 2022](https://doi.org/10.1371/journal.pcbi.1010767) [S]. Lison et al. (2024) nowcast with missing onset dates — [Lison et al. 2024](https://doi.org/10.1371/journal.pcbi.1012021) [S].
- Stoner, Economou & Drummond Marques da Silva (2019) built a hierarchical framework that *corrects under-reporting* in count data. The reporting probability is modelled jointly with the true count and needs informative priors to be identifiable (JASA 114(528):1481–1492) — [Stoner et al. 2019](https://doi.org/10.1080/01621459.2019.1573732) [C]. The "needs informative priors" point is my reading of the framework, not re-read in this session. Stoner & Economou (2020) extend this to multivariate delayed reporting (Biometrics 76(3):789–798) — [Stoner & Economou 2020](https://doi.org/10.1111/biom.13188) [C].

### Inferences
- **Delayed detections.** If a detection of the hop in slot t can be reported in slot t + d with a delay distribution π(d), for example because of channeliser latency or asynchronous hop timing, the OTS emission becomes a convolution over recent slots. Nowcasting's right-truncation machinery (Höhle) gives the estimator. Hop-timing jitter is a special case and addresses the "slot-synchronous" gap. Effort: 2–4 weeks for a fixed small maximum delay.
- **Under-reporting identifiability.** Stoner et al.'s need for prior or validation information matches the ecology result (Q1): without structure, under-reporting and true rate trade off. OTS's advantage is that a deterministic generator is the strongest possible "validation data". The paper should make that point explicitly.
- **Evaluation norm.** Epidemiological nowcasting uses proper scores (log or interval scores), another field converging on the evaluation style recommended in Q7.

### Gaps
- Lawless (1994), the classic reporting-delay adjustment paper, was not verified [U].
- No nowcasting paper found that handles *false-positive* reports jointly with delays; the false-positive side is better covered by ecology.

---

## Q9. Synthesis: which cross-disciplinary methods should OTS adapt, ranked by expected Q1 value per unit effort?

### Takeaway
The strongest Q1 contribution is to fix OTS's weakest assumption, a known and i.i.d. detection channel, with a **self-calibrating, identifiable detection model**. Imported from ecology's false-positive occupancy models and RFS's unknown-background filters, it comes with theory (identifiability from per-slot counts; the generator as calibration data) and a free goodness-of-fit test. Pair it with **two-objective active sensing** (search versus discrimination, from Koopman/Brown and Lindley/Box–Hill/DAD) and a **real-RF validation** (Bluetooth AFH/BLE). The **program-valued labelled-RFS** filter is the highest-novelty, highest-effort track if the user is willing to re-scope the paper around multi-emitter networks.

### Cited Findings
- Ecology makes false positives estimable through confirmed detections and calibration designs: [Miller et al. 2011](https://doi.org/10.1890/10-1396.1); [Chambert et al. 2015](https://doi.org/10.1890/14-1507.1); [Chambert et al. 2018a](https://doi.org/10.1111/2041-210X.12910). Markov-dependent detection is modelled by [Hines et al. 2010](https://doi.org/10.1890/09-0321.1), and continuous-score and active-verification models by [Rhinehart et al. 2022](https://doi.org/10.1111/2041-210x.13905) and [Haucke et al. 2026](https://doi.org/10.48550/arxiv.2609.25657).
- RFS filters learn P_d and clutter online: [Mahler, Vo & Vo 2011](https://consensus.app/papers/details/w:815dc843-6f2d-4cd3-8c4a-2d4af91d43a6/?utm_source=claude_desktop); [Punchihewa et al. 2018](https://consensus.app/papers/details/w:e2975447-16cc-4e72-9ab3-8b07f66376f2/?utm_source=claude_desktop). Arbitrary clutter is handled by [García-Fernández et al. 2023](https://consensus.app/papers/details/w:e64e2fe6-cf55-44a8-afce-72edc0d951a0/?utm_source=claude_desktop).
- The closest FH-RFS work tracks periodicity, not programs: [Wang et al. 2024](https://consensus.app/papers/details/w:978af51d-acd2-48d1-abfe-e2077899396b/?utm_source=claude_desktop). Exhaustive LFSR matching under partial-band observation exists, but without a detection-error model: [Jeon et al. 2025](https://scispace.com/papers/time-frequency-rank-vector-approach-for-fhss-signal-hop-n1ycmjx41qf2?utm_source=claude&utm_medium=tool).
- Amortised BOED and search theory: [Foster et al. 2021](https://proceedings.mlr.press/v139/foster21a.html); [Brown 1980](https://doi.org/10.1287/opre.28.6.1275); [Ahmad et al. 2009](https://doi.org/10.1109/TIT.2009.2025561).
- Real adaptive hoppers with sniffing literature: [BlueEar](https://www.cs.cityu.edu.hk/~jhuan9/papers/blueear16mobisys.pdf); [Karoliny et al. 2023](https://scispace.com/papers/predicting-the-channel-access-of-bluetooth-low-energy-12t9d8r4?utm_source=claude&utm_medium=tool).
- Anytime-valid model sets and comparisons: [Hansen et al. 2011](https://doi.org/10.3982/ECTA5771); [Choe & Ramdas 2024](https://doi.org/10.1287/opre.2021.0792).

### Inferences: ranked ideas
Effort assumes one researcher familiar with `fhew`.

**1. Self-calibrating, identifiable detection channel (online P_d and P_fa, bursty fades, GOF).**
- *What:* Estimate (P_d, P_fa) online, jointly with the generator posterior, in three tiers:
  - (a) A count-based estimator from K_t = Bernoulli(P_d) + Binomial(M − 1, P_fa), valid before any identification.
  - (b) EM or variational refinement using the bank's posterior over the true channel. Once identified, the generator plays the role of ecology's "confirmed detections".
  - (c) An exact outer bank over a (P_d, P_fa) grid.

  Add a two-state Markov (Gilbert–Elliott) detection state for bursty fades, a P_fa that depends on the jam plan (structured false positives), and a parametric-bootstrap goodness-of-fit test on the count histogram.
- *Fields:* ecology (Royle & Link 2006; Miller 2011; Chambert 2015/2018; Hines 2010; MacKenzie & Bailey 2004; Provete 2026) and tracking (Mahler-Vo-Vo 2011; Punchihewa 2018).
- *Why new in FH/EW:* FH estimation under missing observations treats missingness as a nuisance (Wang 2022; Liu 2018; Sidiropoulos 2005), and robust RFS learns P_d for kinematic targets. No found work estimates (P_d, P_fa) *jointly with a generator-program posterior*, states identifiability conditions (M ≥ 3 or the ordering P_d > P_fa; my calculation shows exact swap ambiguity at M = 2), or uses the over-identified count histogram as a sensor-model test.
- *Theorem candidates:*
  - identifiability from counts for M ≥ 3, under P_d > P_fa;
  - the precision gain from identification (Fisher information comparison; about 1.3–2.8× smaller SE for P_d at M = 8–32 in my check);
  - validity of the e-process with *predictable* plug-in estimates of (P_d, P_fa). This last point is standard e-process practice but was not verified here.
- *Codebase:*
  - an `AdaptiveSensorModel` in `sensor.py` holding Beta posteriors;
  - `SensorAwareEmission` reads current estimates;
  - a sensor-state HMM layered into `ChannelHMMFilter` and `DeterministicTrajectoryFilter`;
  - experiments: a misspecification sweep (assumed ≠ true P_d and P_fa), fades and jam-correlated P_fa.
  - Effort: 4–8 weeks.
- *Main risk:* weak identifiability when the truth is the uniform none-of-the-above class (no structure to confirm detections) and P_fa is high. Also, reviewers may call it "just EM" unless the identifiability and GOF theory are explicit.

**2. Two-objective active sensing and probing: search to jam versus design to identify.**
- *What:* For a receiver watching K < M channels, and for the probe, choose actions by a POMDP or greedy trade-off between search value (Koopman/Brown: P(detect the hop)) and identification value (Lindley/Box–Hill/Cavagnaro: EIG over generator and reactivity types). Amortise with DAD or RL-BOED for slot-rate decisions. Use Whittle-index and myopic sensing as baselines for Markov hoppers.
- *Fields:* BOED, search theory, cognitive-science ADO, opportunistic spectrum access.
- *Why new:* Cognitive-radar scheduling and opportunistic spectrum access optimise throughput or tracking. ADO and DAD discriminate models in labs. I found no work that trades "find the hop" against "identify the program" for a hopping emitter.
- *Codebase:* `watch_mask` in `SensorModel.observe` and the emission; policies in `probe.py` (replace the Beta-hits test with a model-indicator MI using the bank); DAD/RL in `rl/`. Effort: 3–4 weeks for greedy policies and experiments; +1–2 months for amortised policies.
- *Main risk:* greedy EIG may already be near-optimal, leaving the DL part as an engineering add-on. A clean result needs either a theorem (e.g. sample complexity of identification under K-of-M sensing) or a regime where non-myopic policies clearly win.

**3. Real-RF validation on Bluetooth AFH and BLE CSA#1/#2, including a bench reactivity test.**
- *What:* Use public FH systems with known generators as ground truth:
  - identify CSA#1 (hop increment) versus CSA#2 (keyed PRNG);
  - estimate P_d and P_fa from real single- or few-channel captures (InSecTT dataset or own SDR captures);
  - run OTS's interventional reactivity test on Bluetooth Classic AFH by injecting narrowband interference in a shielded or cabled setup and checking whether the hop set adapts.
- *Fields:* wireless security and sniffing (BlueEar; Sarkar 2019; Karoliny 2023).
- *Why new:* Sniffers recover BLE parameters or predict AFH maps with protocol-specific methods. None uses a generic generator bank with calibrated prediction sets, none estimates detection-channel parameters, and none runs a *causal* reactivity test.
- *Codebase:* a capture-to-`Observation` adapter (schema v1 already has slot, channel, power), BLE generator experts in `generators.py`/`experts.py`, and AFH as an adaptive-learner variant. Effort: 3–6 weeks with a public dataset; 2–3 months with hardware.
- *Main risk:* legal and ethical limits on interference (bench only), dataset licensing, and reviewers calling BLE "too easy" because its generator is public. Frame it as validation of the detection model and reactivity test, not as cryptanalysis. (See the sibling note for more.)

**4. Program-valued labelled-RFS filter for multi-emitter FH networks.**
- *What:* A GLMB/PMBM filter whose single-object state is (generator class, generator state, fingerprint). It has jump-Markov generator modes, a Beta-augmented P_d, binomial per-channel clutter and a collision (merged-detection) model, and outputs a joint next-slot occupancy distribution for multi-emitter jam plans. Start with the Bernoulli filter for the single, possibly silent emitter.
- *Field:* multi-target tracking (Vo & Vo 2013; García-Fernández 2018/2023; Punchihewa 2018; Nguyen 2019; Cao 2026).
- *Why new:* The closest works track FH periodicity (Wang 2024 SPL), emitter positions (Chen 2025 TSP) or manoeuvre modes (MM-PMBM, Nguyen 2019). None uses generator programs as modes.
- *Codebase:* replace the sort-then-identify pipeline (`sorter.py` → bank) with a GLMB using `SwitchTracker` as the per-label mode filter; report OSPA/GOSPA. Effort: 3–5 months.
- *Main risk:* combinatorial cost (labels × associations × generator states), deterministic transitions breaking SMC, and a heavy tracking-reviewer bar. Best as a separate journal paper (IEEE TSP/TAES) if the user re-scopes the track.

**5. Anytime-valid Generator Confidence Set (MCS plus e-processes) replacing the single none-of-the-above class.**
- *What:* Sequentially eliminate generator hypotheses with e-processes on log-score differences. Report the surviving set with time-uniform coverage; "none of the above" is an empty set against a model-free comparator.
- *Fields:* econometrics (Hansen-Lunde-Nason 2011), sequential statistics (Choe & Ramdas 2024; Henzi & Ziegel 2022) and agent-model criticism (Albrecht & Ramamoorthy 2015).
- *Why new:* EW identification reports a MAP class or a posterior. No found FH/EW work reports a confidence *set of generator programs* with anytime-valid coverage.
- *Codebase:* `stopping.py` and `experts.py`. Effort: 3–5 weeks.
- *Main risk:* may be read as incremental unless tied to a stopping-time theorem and compared head-to-head with the none-of-the-above class on misspecified emitters.

**6. Identifiability audit plus input-driven switching (GLM-HMM) for reactive hoppers.**
- *What:*
  - (a) Model-recovery confusion matrices and learner-rate parameter-recovery plots across (P_d, P_fa, T, excitation).
  - (b) An input-output HMM in which the generator-switch probability depends on the jam and probe history, identifying *reactive switching policies* between "oblivious" and "learner".
- *Fields:* computational neuroscience and psychiatry (Ashwood 2022; Daunizeau 2010; Rigoux 2014; Wilson & Collins 2019).
- *Why new:* EW mode-switch detection (BOCPD, SPRT) treats switches as exogenous; input-driven switching estimation was not found in FH/EW.
- *Codebase:* `regime.py`, `tracker.py` and `probe.py`. Effort: 1–2 weeks for the audit; 4–6 weeks for the IO-HMM.
- *Main risk:* low headline novelty. Its value is defensive (reviewer-proofing) plus one new reactive-type class.

**7. Clusterless (marked point-process) identification instead of hard sorting.**
- *What:* Fold detection-to-emitter attribution into the bank likelihood, using bearing, power and CFO as marks, so the real emitter's generator is identified and predicted without a hard sort.
- *Fields:* neuroscience (Ventura 2008; Deng 2015), with ecology's latent multinomial (Link 2010) as the likelihood-based alternative.
- *Why new:* OTS and the FH sorting literature sort first.
- *Codebase:* `likelihood.py` (mixture emission over marks) and `deception.py` scenes. Effort: 3–5 weeks.
- *Main risk:* overlap with PDA/JPDA, so the authors must position it as marked emission plus generator identification and compare against the GAT sorter.

**8. Safe exploitation for jam plans.**
- *What:* Interpolate between the exploitative jam plan for the identified hopper and the equilibrium barrage, so that worst-case loss is bounded if identification is wrong.
- *Field:* game AI (Ganzfried & Sandholm 2015; StratFormer 2026 as a neural variant).
- *Why new:* The prior surveys found EW jam allocation that exploits predictions, but no safe-exploitation guarantee tied to an identification posterior or conformal set.
- *Codebase:* `allocator.py` and `inverse_game.py`. Effort: 3–5 weeks.
- *Main risk:* needs a clear game model (value of the jamming game) to make "safe" meaningful.

**9. Noisy active model learning (L\*-style) for reactive emitters via `pvm/`.**
- *What:* Learn a reactive hopper's Mealy machine from probe and response pairs with lossy outputs; use the inferred machine to fingerprint implementations.
- *Field:* security protocol state fuzzing and model learning (de Ruiter & Poll 2015).
- *Why new:* not found in FH/EW.
- *Codebase:* `pvm/` and `probe.py`. Effort: 2–3 months.
- *Main risk:* resets and equivalence queries are unrealistic against a live adversary; noise-tolerant L\* is immature.

**10. Smaller add-ons.**
- (a) Capture–recapture or N-mixture estimation of FH-network *size* from multiple narrowband looks, with Link's misidentification model for fingerprint confusion (1–3 weeks).
- (b) A nowcasting-style delay convolution in the emission for hop-timing jitter (Höhle 2014) (2–4 weeks).
- (c) Continuous-score emission from energy-detector statistics (Rhinehart 2022) (2–4 weeks).
- (d) Gianvecchio–Wang entropy regularity test as a model-free baseline for "is there a generator at all" (days).

**Positioning advice (inference).**
- A Q1 paper built on ideas 1 + 2 + 3 has one statistical thesis: inferring a hidden hopping program through an *unknown*, imperfect detection channel. It has theory (identifiability, a precision gain, anytime validity), an active-sensing contribution, and real data.
- Ideas 4–9 are either a separate tracking-journal paper (4) or supporting sections (5–8).
- Citing the ecology and neuroscience lineages explicitly, as "the same observation problem solved elsewhere", strengthens the claim that the FH application with programs as hidden states is the new part. It also forestalls the "no algorithm is new" critique by moving the novelty to *identifiability and design under an unknown detection channel*.

### Gaps
- Each "not found in FH/EW" claim rests on OpenAlex, Consensus, SciSpace and web searches in English. Chinese and Korean EW literature was only lightly covered: one Korean LFSR-matching paper was found. A targeted duplication search (for example the Researchfasttrack duplication test) on ideas 1, 2 and 4 is advisable before writing.
- The quantitative identifiability check (my scratch computation) covers one parameter point (P_d = 0.8, P_fa = 0.05; M = 2, 3, 8, 16, 32). A general proof of uniqueness for M ≥ 3 is not provided.
- Validity of anytime-valid tests with plug-in (P_d, P_fa) estimates under a *composite* null (the nuisance appears under H0 too) needs a careful argument, for example universal inference or predictable plug-in. Sources for these were not verified in this session.

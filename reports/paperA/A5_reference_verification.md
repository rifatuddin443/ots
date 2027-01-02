# A5 — Reference verification for Paper A (CaM)

Checked 2027-01-02 against Crossref (`api.crossref.org`), OpenAlex (`api.openalex.org`), alphaXiv (arXiv IDs), and publisher landing pages (PMLR, IEEE Xplore, NEJSDS). Google Books and a review record were used for the two Artech House books. No field was filled in from memory. The BibTeX for every VERIFIED or CORRECTED entry is in `reports/paperA/paperA_refs.bib`, which has 40 entries.

Status key: **VERIFIED** means the metadata matches the repo's string. **CORRECTED** means the paper is real but the repo's string has an error that must be fixed. **NOT FOUND** means the paper could not be located.

## Summary

- 40 entries were checked, and each has one .bib record. The 40 include 4 positioning references added from the CaM table row, a separate Hoeffding entry and a second edition of ALRW.
- **32 VERIFIED.**
- **8 CORRECTED.** In six of these the repo string is actually wrong: wrong author, wrong arXiv ID, wrong title, wrong venue or wrong citation pairing. The other two only need details or a choice of edition.
- **0 NOT FOUND.**

## (a) docs/theory.md references used by Paper A

| Key | Status | Verified citation |
|---|---|---|
| gibbs2021aci | VERIFIED | I. Gibbs, E. J. Candès, "Adaptive conformal inference under distribution shift," *NeurIPS* 34, pp. 1660–1672, 2021. arXiv:2106.00170 |
| bennett1962 | **CORRECTED** | G. Bennett, "Probability inequalities for the sum of independent random variables," *JASA* 57(297):33–45, 1962. DOI 10.1080/01621459.1962.10482149. theory.md writes "W. Hoeffding / G. Bennett" against this title, but the paper is Bennett's alone. Hoeffding's is a separate paper: "Probability inequalities for sums of bounded random variables," *JASA* 58(301):13–30, 1963, DOI 10.1080/01621459.1963.10500830 (`hoeffding1963`, VERIFIED). |
| ville1939etude | VERIFIED | J. Ville, *Étude critique de la notion de collectif*, Monographies des Probabilités, fasc. 3, Gauthier-Villars, Paris, 1939. Confirmed through contemporary reviews (Doob, *Bull. AMS* 45(11), 1939, DOI 10.1090/S0002-9904-1939-07089-4; Piaggio, *Math. Gazette* 23(257), 1939). The book itself has no DOI. |
| howard2021timeuniform | VERIFIED | S. R. Howard, A. Ramdas, J. McAuliffe, J. Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences," *Ann. Statist.* 49(2):1055–1080, 2021. DOI 10.1214/20-AOS1991 |
| hammersley1950 | VERIFIED | J. M. Hammersley, "On estimating restricted parameters," *JRSS-B* 12(2):192–229, 1950. DOI 10.1111/j.2517-6161.1950.tb00056.x |
| chapman1951 | VERIFIED | D. G. Chapman, H. Robbins, "Minimum variance estimation without regularity assumptions," *Ann. Math. Statist.* 22(4):581–586, 1951. DOI 10.1214/aoms/1177729548 |
| cover2006elements | VERIFIED | T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006. DOI 10.1002/047174882X. Wiley lists the online date as 2005-09-16; the print year is 2006. |
| lekeufack2024cdt | VERIFIED | J. Lekeufack, A. N. Angelopoulos, A. Bajcsy, M. I. Jordan, J. Malik, "Conformal decision theory: Safe autonomous decisions from imperfect predictions," *Proc. IEEE ICRA*, Yokohama, pp. 11668–11675, 2024. DOI 10.1109/ICRA57147.2024.10610041 |
| shin2024edetectors | VERIFIED | J. Shin, A. Ramdas, A. Rinaldo, "E-detectors: A nonparametric framework for sequential change detection," *New England J. Statist. Data Sci.* 2(2):229–260, 2024. DOI 10.51387/23-NEJSDS51. The publisher page gives a first-online date of 2023-12-01; Crossref gives 2024. theory.md line 862 cites this only by author name. |

## (b) Q1 "Conformal / anytime-valid / online-learning" appendix

| Key | Status | Verified citation / what was wrong |
|---|---|---|
| hultberg2026avcrc | **CORRECTED** | B. Hultberg, D. Zachariah, A. H. Ribeiro, "Anytime-Valid Conformal Risk Control," arXiv:2602.04364, 2026. The repo names **Ribeiro** as first author. The first author is **Hultberg**; Ribeiro is last. No peer-reviewed venue was found (OpenAlex lists only arXiv and Uppsala DiVA), so cite it as a preprint. |
| waudbysmith2024betting | **CORRECTED** | I. Waudby-Smith, A. Ramdas, "Estimating means of bounded random variables by betting," *JRSS-B* 86(1):1–27, 2024 (discussion paper; issue dated Feb 2024, online 2023). DOI 10.1093/jrsssb/qkad009. The repo gives **arXiv:2102.00630, which is wrong**. The correct ID is **arXiv:2010.09686**. |
| noarov2023scope | **CORRECTED** | The repo calls arXiv:2302.08507 "Γ-multicalibration for elicitable properties." Its real title is "**The Scope of Multicalibration: Characterizing Multicalibration via Property Elicitation**," by G. Noarov and A. Roth, *ICML 2023*, PMLR 202:26283–26310. |
| gauthier2025evalues | VERIFIED | E. Gauthier, F. Bach, M. I. Jordan, "E-values expand the scope of conformal prediction," arXiv:2503.13050, 2025. Preprint only; no venue found. |
| vovk2025eprediction | VERIFIED | V. Vovk, "Conformal e-prediction," *Pattern Recognition* 166, art. 111674, 2025. DOI 10.1016/j.patcog.2025.111674 (arXiv:2001.05989) |
| bhatnagar2023saocp | VERIFIED | A. Bhatnagar, H. Wang, C. Xiong, Y. Bai, "Improved online conformal prediction via strongly adaptive online learning," *ICML 2023*, PMLR 202:2337–2363. arXiv:2302.07869 |
| (ACI) | VERIFIED | See `gibbs2021aci` above. |

## (c) PW/DR-OCP, and the CaM positioning row

The search of the repo for "DR-OCP / doubly robust / semi-bandit / IPW" resolved to `research_notes/OTS novel Q1 contributions/conformal_uncertainty.md` lines 60–64 and line 153. **"PW/DR-OCP" means a single paper, arXiv:2609.30811.**

| Key | Status | Verified citation |
|---|---|---|
| qiao2026counterfactualocp | VERIFIED | X. Qiao, Y. Lin, K. Ji, X. Wang, T. Yao, "Counterfactual Online Conformal Prediction Under Adaptive Logging," arXiv:2609.30811, 2026-09-25. It is the source of PW-OCP and DR-OCP. OpenAlex records the third author only in Chinese (冀凯宏); the raw author string is "Ji, Kaihong". Preprint, no venue. |
| yang2026advsemibandit | VERIFIED | J. Yang, K. Kim, S. Park, "Online conformal prediction with adversarial semi-bandit feedback via regret minimization," *ICLR 2026*. arXiv:2604.17984 |
| xi2025nrocp | VERIFIED | H. Xi, K. Liu, H. Zeng, W. Sun, H. Wei, "Exploring the noise robustness of online conformal prediction" (NR-OCP), *NeurIPS* 38, pp. 51854–51898, 2025. arXiv:2501.18363 |
| skalse2026ocpq | VERIFIED | J. Skalse, E. Pona, O. Simeone, N. Paoletti, "Online conformal prediction beyond feedback" (OCPQ), arXiv:2608.07139, 2026. Preprint. |

## (d) Additional references the paper will cite

| Key | Status | Verified citation / what was wrong |
|---|---|---|
| zaffran2022agaci | VERIFIED | M. Zaffran, O. Féron, Y. Goude, J. Josse, A. Dieuleveut, "Adaptive conformal predictions for time series," *ICML 2022*, PMLR 162:25834–25866. Author order checked on the PMLR page; OpenAlex's order is scrambled. |
| gibbs2024dtaci | **CORRECTED** (title) | DtACI is in I. Gibbs, E. J. Candès, "**Conformal inference for online prediction with arbitrary distribution shifts**," *JMLR* 25(162):1–36, 2024 (arXiv:2208.08401). The paper's title does not contain "DtACI"; do not cite it by that name. |
| angelopoulos2023pid | VERIFIED | A. N. Angelopoulos, E. J. Candès, R. J. Tibshirani, "Conformal PID control for time series prediction," *NeurIPS* 36, pp. 23047–23074, 2023. arXiv:2307.16895 |
| angelopoulos2024crc | VERIFIED | A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster, "Conformal risk control," *ICLR 2024*. arXiv:2208.02814 |
| ge2025semibandit | **CORRECTED** (venue/year) | H. Ge, H. Bastani, O. Bastani, "Stochastic online conformal prediction with semi-bandit feedback," *ICML 2025*, PMLR 267:18954–18965 (arXiv:2405.13268). Cite it as ICML 2025, not "2024": 2024 is only the arXiv year. |
| natarajan2013noisy | VERIFIED | N. Natarajan, I. S. Dhillon, P. Ravikumar, A. Tewari, "Learning with noisy labels," *NIPS* 26, pp. 1196–1204, 2013. NeurIPS proceedings have no DOI. |
| candes2023survival | VERIFIED | E. J. Candès, L. Lei, Z. Ren, "Conformalized survival analysis," *JRSS-B* 85(1):24–45, 2023. DOI 10.1093/jrsssb/qkac004 |
| lei2021counterfactual | VERIFIED | L. Lei, E. J. Candès, "Conformal inference of counterfactuals and individual treatment effects," *JRSS-B* 83(5):911–938, 2021. DOI 10.1111/rssb.12445 |
| tibshirani2019covshift | VERIFIED | R. J. Tibshirani, R. Foygel Barber, E. J. Candès, A. Ramdas, "Conformal prediction under covariate shift," *NeurIPS* 32, pp. 2526–2536, 2019. arXiv:1904.06019 |
| little2019missing | **CORRECTED** (edition unspecified) | R. J. A. Little, D. B. Rubin, *Statistical Analysis with Missing Data*, **3rd ed.**, Wiley, 2019, DOI 10.1002/9781119482260. The 2nd edition (2002, DOI 10.1002/9781119013563) also exists. The paper must name one edition; the .bib uses the 3rd. |
| robins1994aipw | VERIFIED | J. M. Robins, A. Rotnitzky, L. P. Zhao, "Estimation of regression coefficients when some regressors are not always observed," *JASA* 89(427):846–866, 1994. DOI 10.1080/01621459.1994.10476818 |
| kang2007demystifying | VERIFIED | J. D. Y. Kang, J. L. Schafer, "Demystifying double robustness: A comparison of alternative strategies for estimating a population mean from incomplete data," *Statist. Sci.* 22(4):523–539, 2007. DOI 10.1214/07-STS227 |
| poisel2011jamming | **CORRECTED** (edition) | R. A. Poisel, *Modern Communications Jamming Principles and Techniques*, **2nd ed.**, Artech House, 2011 (IEEE Xplore book 9100746; e-ISBN 9781608071661). The 1st edition is also Artech House, dated 2003 by OpenAlex and 2004 in common citations, and was not checked further. Cite the 2nd edition. The specific look-through section in Poisel was **not** checked. |
| adamy2001ew101 | VERIFIED | D. L. Adamy, *EW 101: A First Course in Electronic Warfare*, Artech House (Radar Library), Norwood, MA, 2001, ISBN 1-58053-169-5. Its table of contents has **§9.4.3 "Look-Through," p. 195**, a useful pinpoint for the look-through citation. |
| pelechrinis2011dos | VERIFIED | K. Pelechrinis, M. Iliofotou, S. V. Krishnamurthy, "Denial of service attacks in wireless networks: The case of jammers," *IEEE Commun. Surveys Tuts.* 13(2):245–257, 2011. DOI 10.1109/SURV.2011.041110.00022 |
| xu2005jamming | VERIFIED | W. Xu, W. Trappe, Y. Zhang, T. Wood, "The feasibility of launching and detecting jamming attacks in wireless networks," *Proc. ACM MobiHoc*, pp. 46–57, 2005. DOI 10.1145/1062689.1062697 |
| hajek1972lam | VERIFIED | J. Hájek, "Local asymptotic minimax and admissibility in estimation," *Proc. Sixth Berkeley Symp. Math. Statist. Probab.*, Vol. 1, Univ. California Press, pp. 175–194, 1972. DOI 10.1525/9780520325883-012 |
| lecam1986asymptotic | VERIFIED | L. Le Cam, *Asymptotic Methods in Statistical Decision Theory*, Springer Series in Statistics, Springer, New York, 1986. DOI 10.1007/978-1-4612-4946-7. The task did not name a specific Le Cam work; this is the standard source for the LAM theorem. |
| vovk2022alrw / vovk2005alrw | VERIFIED | V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, 2nd ed., Springer, Cham, 2022, DOI 10.1007/978-3-031-06649-8. The 1st edition is Springer, New York, 2005, DOI 10.1007/b106715. Cite one; the 2nd is recommended. |

## Notes, and what must change in the draft or repo strings

1. **Bennett / Hoeffding:** do not cite "W. Hoeffding / G. Bennett" under a single title. Cite `bennett1962`, and `hoeffding1963` separately if it is needed.
2. **AV-CRC (arXiv:2602.04364):** the first author is Hultberg, not Ribeiro. It is a preprint with no venue.
3. **Waudby-Smith & Ramdas:** the arXiv ID is 2010.09686, not 2102.00630. The journal is JRSS-B 86(1), 2024.
4. **arXiv:2302.08507** is Noarov & Roth, *The Scope of Multicalibration* (ICML 2023). Do not cite it as "Γ-multicalibration for elicitable properties."
5. **DtACI:** the JMLR 2024 paper is titled "Conformal inference for online prediction with arbitrary distribution shifts."
6. **Ge, Bastani & Bastani:** cite as ICML 2025, not 2024.
7. **Little & Rubin, Poisel, ALRW:** pin one edition for each. The .bib uses 2019 (3rd), 2011 (2nd) and 2022 (2nd).
8. **Preprints without a venue as of 2027-01-02:** Hultberg et al. 2026, Qiao et al. 2026 (PW/DR-OCP), Skalse et al. 2026 (OCPQ), Gauthier et al. 2025. IEEE reviewers accept arXiv citations, but recheck for venues before submission.
9. **Pages for NeurIPS/ICLR entries** come from OpenAlex and PMLR. PMLR pages were checked on the publisher page for Zaffran; the other PMLR and NeurIPS page ranges come from OpenAlex's biblio fields.
10. **Not checked:** the content claims themselves. For example, that AV-CRC assumes clean exchangeable calibration, or that PW/DR-OCP treats MAR missingness only, still come from the repo notes. Only the bibliographic metadata and identity were checked here.

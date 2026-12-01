# Parameter provenance (grounding)

Source: RFUAV, arXiv:2503.09033, Table 4 (vendored as `data/rfuav_table4.csv`, provenance in `data/rfuav_table4.source.json`). Regenerate with `python -m scripts.grounding_table`.

| Parameter | Range | Source | Obtained from | Note |
|---|---|---|---|---|
| Hop-set size M | 2--31 (med. 17) | `calibrated:RFUAV` | non-overlapping channels = ISM band / FHSBW | non-overlapping hop channels = ISM band / FHSBW; M=16 sits inside the measured range, M=64/128 bound it from above (overlapping hop sets) |
| Hop rate (Hz) | 29.8--537.6 (med. 130) | `calibrated:RFUAV` | 1000 / hop period (FHSDC, or FHSDT+FHSDC) | 1000/period with period = FHSDC or FHSDT+FHSDC (the table's FHSDC is ambiguous; union of both readings) |
| Dwell (ms) | 0.25--10.73 (med. 1.45) | `calibrated:RFUAV` | FHSDT | FHSDT over 37 models (RFUAV, arXiv:2503.09033, Table 4) |
| Pattern period (hops) | 0.8--30.9 (med. 7.3) | `calibrated:RFUAV` | FHSPP / hop period | FHSPP / hop period; 7 models show no clear period (paper) |
| Capture SNR (dB) | 10--48 | `calibrated:RFUAV` | reference SNR | reference capture SNR per model (close range) |
| P_d | 0.029--1 | `derived:RFUAV` | energy-detector ROC, RFUAV TBP, -20..20 dB | energy-detector ROC at the 10th-pct RFUAV time-bandwidth product, P_fa=0.01, over RFUAV's -20..+20 dB benchmark SNR sweep; P_d=0.5 at -12.5 dB, 0.9 at -10.5 dB |
| P_{fa} (per channel) | 0.001--0.05 | `derived:RFUAV` | CFAR design point | detector design choice (CFAR); P_d above is quoted per P_fa |
| Window (slots) | 40--150 | `assumed` | scenario | short-engagement window; at the RFUAV-calibrated hop rates (30-540 Hz) 40-150 slots is ~0.07-5 s |
| LFSR length | 5--9 | `assumed` | recce prior | register length searched by the recce prior |
| Weak-seed keyspace | 64--4096 | `assumed` | recce prior | seed keyspace size; grades key strength |

## What the dataset says

- Dwell (FHSDT) spans 0.25-10.73 ms over 37 models (median 1.45 ms).
- Hop rate spans 30-538 Hz (median 130 Hz) across both readings of FHSDC; 1 model has FHSDC < FHSDT, so FHSDC cannot always be the hop period.
- Non-overlapping hop channels: 2-31 (median 17); M = 16 sits at the median.
- Hop patterns repeat within 0.8-30.9 hops (median 7.3); 7 models show no clear period -- short periodic patterns are inside the rule-search expert's 64-lag coverage.
- Energy detector at the 10th-percentile time-bandwidth product, P_fa = 0.01: P_d = 0.5 at -12.5 dB and 0.9 at -10.5 dB, so the simulated P_d in [0.5, 1] corresponds to operating SNRs above about -12.5 dB.

Not grounded (no public data): engagement window, LFSR length, weak-seed keyspace.

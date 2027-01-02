# Paper B, tasks B2 and B3: unified table and difficulty analysis

Status: 2027-01-02, 13:00 UTC. Of the B1 re-run, only exp47 had finished (commit 1c05216, per `results/paperB_logs/code_version.txt`). exp48 was running, then exp46, 45, 44 and 49. Both scripts are re-runnable and pick up whatever JSONs exist. **Every number below is provisional.**

## Commands

```bash
python -m experiments.paperB_tables       # B2 -> results/paperB_unified_table.{json,csv}, docs/paperB/tables/unified.tex
python -m experiments.paperB_difficulty   # B3 -> results/paperB_difficulty.json, results/figures/paperB_difficulty.png
python -m pytest -q tests/test_paperB_tables.py
```

Each script runs in one process. `paperB_tables` takes about 2 s. `paperB_difficulty` takes about 15 s on an idle machine.

## B2: `experiments/paperB_tables.py`

**Rows.** Each row is one dataset × condition × protocol.
- `cold start`: every method runs online from nothing.
- `train-then-predict`: networks train on labelled hops, and every method is scored on the same later hops.

**Columns.**
- n (the number of links).
- Chance.
- OTS mean top-1, with a bootstrap 95% CI over links (`fhew.stats.mean_ci`).
- The best training-free baseline and the best trained network, with their CIs. "Best" means the single method with the highest mean over the row's links. This is chosen after the fact, which favours the baseline. The JSON also gives the per-link oracle maximum (`per_link_best_mean`), but it is not tested.
- The paired difference OTS − best over links (`fhew.stats.paired_test`, bootstrap p). Holm correction (`fhew.stats.holm`) runs over every test in the table.

**What each experiment contributes.**

| Exp. | Cold-start rows | Train-then-predict rows |
|---|---|---|
| exp44 | sensors panel | literature panel, 2nd half |
| exp45 | Mavic 3 Pro; the TCN is trained on the other capture | — |
| exp46 | Phantom 3 `cold` | Phantom 3 `carry` (TCN trained on the other distances) |
| exp47 | measured / light / contested | — |
| exp48 | simulated kinds (unit = kind, flagged `simulated`) | — |
| exp49 | — | 5 nets × {half, sim, tuned}; best of the 15 |
| exp50 | ideal / measured | — |
| exp51 | nodes | literature |
| exp53 | devices | literature |
| exp54 | piconets | literature |

- **Single-radio rows (exp45, exp46).** A CI over links does not exist for one radio. These rows use the experiment's own unit (12-slot cycles, or 0.1 s stretches) and its own paired tests, and the `unit` column says so.
- **Left out of the baselines.** OTS variants (`ots_design`, `id_only`, `monitor`, `tracker`, OTS with a different M) and protocol oracles (`rule`, `ble_follower`).
- **Not rows.** exp52 (share-rate ablation) and exp55 (oracle ablation) have no baseline comparison.

**Version flags.** Each row records which code version produced it:
- "B1 re-run (commit)": the JSON is newer than that experiment's start line in `timing.txt`, and the run ended with rc=0.
- "earlier code version (docs/reports/data)": marked † in the LaTeX.
- "not part of the B1 re-run": marked ‡.
- `missing`: the row is a spanning line.
- `unreadable`: the JSON's schema did not parse.

**Findings so far** (OTS minus the best training-free baseline; Holm over the 7 tests that existed at the time):

| Row | OTS top-1 [95% CI] | Δ (Holm p) | Source |
|---|---|---|---|
| Tampere, exp47, measured, n=12 | 0.860 [0.671, 0.997] | +0.107 vs same_step (p=0.15, not significant) | B1 re-run |
| Tampere, exp47, light (simulated sensor) | 0.853 | +0.249 (p=0.001) | B1 re-run |
| Tampere, exp47, contested (simulated sensor) | 0.777 | +0.664 (p<0.001) | B1 re-run |
| LoED, exp53, cold start, n=40 | 0.379 | +0.018 vs ppm | † earlier code version |
| LoED, exp53, train-then-predict, n=12 | — | vs cnn_lstm: −0.025 (significant; OTS loses) | † earlier code version |
| Rusins, exp54, cold start, n=100 | 0.222 | +0.133 vs ppm | † earlier code version |
| Rusins, exp54, train-then-predict, n=9 | — | vs ppm: +0.012 (p=0.2); vs tcn: +0.274 | † earlier code version |

The exp44, 45, 46, 48 and 49 builders were smoke-tested on synthetic JSONs that follow each experiment's save code. They have not yet been run on real output.

## B3: `experiments/paperB_difficulty.py`

**Links.** There are 33 reference streams, reusing the experiments' own loaders:
- 16 RFUAV controllers (2 more are excluded by exp44);
- 2 Mavic 3 Pro captures;
- the Phantom 3, pooled over its 12 scored recordings, because exp46 reports only a pooled score;
- 14 Tampere recordings. 2 of them have `problems()` (98–100% empty slots), and exp47 skips those 2.

**Descriptors**, computed from the reference sequence only:
- `h0`, `h1`, `h2`: conditional entropy of the next hop given the previous k hops, with the Miller-Madow correction `+(K_joint − K_ctx)/(2N ln 2)`. Windows never cross empty slots or recording gaps. Each is normalised by log2 M.
- `h1_shuffled_norm`, `h2_shuffled_norm`: the same estimator on 20 random permutations of the link's slots. This is a sample-size null.
- Step entropy.
- An exact-rule oracle on a sliding 16-slot window, fitted on the clean reference. The rule families are affine `a·x+c mod M` (which includes the constant step) and repeat with a period of at most 64. It reports `rule_hit`, `rule_coverage`, and `rule_break_rate` (the change rate).
- exp44's `pattern_breaks` per 100 hops (only for single-segment links).
- `min_period`: the smallest lag with at least 90% agreement.
- Hops, empty fraction, M and the number of channels used.

**Primary descriptor.** `rule_miss = 1 − rule_hit`. I switched to it from `h1_norm` after seeing that `h1` carries no information on the short Tampere links (see Caveats). The other descriptors are secondary, with Holm correction within each panel.

**Join.** The per-link margin is OTS minus the per-link best method of a family, for each condition:
- cold-start margins against training-free baselines come from exp44, 45, 46 and 47;
- margins against trained networks come from exp44-literature, exp45-tcn, exp46-tcn and exp49.

Conditions are grouped as as-recorded / noisy / very noisy. For each panel the script gives Spearman ρ with a bootstrap 95% CI over links, and the mean margin in difficulty bands of `rule_miss`: easy <0.2, medium 0.2–0.8, hard ≥0.8. I set these bands after seeing the exp47 links. Experiments whose JSON is missing are listed under `skipped`, and a block whose schema does not parse is skipped with its reason.

**Stress panel.** exp71's sequences are redrawn with its own seeds (710+13s). The panel plots them against OTS top-1 and the first-order oracle ceiling, because exp71 has no baselines.

### Findings so far

**1. Most real hoppers are simple in the sequence sense.** On 26 of the 31 scored links, an exact rule fitted on the previous 16 clean hops predicts at least 0.72 of the hops (the exceptions are Phantom 3, Mavic Pro 2G, Parrot Mambo and the 2 Yuneec links), and the rule that fitted the window almost never breaks (`rule_break_rate` ≤ 0.04 everywhere).
- FrSky, the 9 Tampere DJI links and the Phantom 3 are constant steps (step entropy 0–0.06).
- FlySky and Futaba are permutation tables: `h1` = 0, against 0.6–0.99 under the shuffle null, with periods of 16–47.
- The hardest links are DJI Mavic Pro 2G, a reflected sweep (`rule_hit` 0.29), and Yuneec Typhoon H (`rule_hit` 0.08, with `h1` the same as its shuffle value). So the objection holds for the clean sequences: the difficulty of these links comes from the sensor and the cold start, not from the hop rule.

**2. Margin against difficulty (Tampere only so far, n=12).** The relation is an inverted U, not monotone.

| Condition | Spearman ρ(rule_miss) [95% CI] | Easy (8 links) | Medium (2: Mavic Pro sweep, Parrot BLE) | Hard (2: Yuneec) |
|---|---|---|---|---|
| As recorded | +0.07 [−0.63, 0.78] | 0.000 (everything at 1.0) | +0.24 | −0.01 (all near 3× chance) |
| Noisy | −0.21 [−0.81, 0.60] | +0.20 | +0.41 | +0.05 |
| Very noisy | −0.53 [−0.94, 0.19] | +0.83 | +0.64 | +0.00 |

So the answer to "anything works" is:
- On a clean reference, yes: simple rules tie with OTS on easy links.
- Under sensor loss, OTS's margin is largest on exactly the easy links. Its value is robust inference of a simple rule from lossy detections, not the complexity of the sequence.
- Where there is no structure (Yuneec), nothing wins.

**3. exp71 stress set (M=16).**

| Family | Result |
|---|---|
| nhz_fhs | OTS 0.99, 0.97, 0.84 (strong / typical / contested) |
| lorenz | OTS 0.35, against a first-order ceiling of 0.36 |
| widegap_rsr | OTS 0.12, against a ceiling of 0.15 |
| markov | OTS 0.29, against a ceiling of 0.39 |
| csprng | at chance (0.06) |

## Caveats

- **Only exp47 comes from the B1 re-run.** exp53 and exp54 are earlier-version JSONs, and the exp48/49 and exp44–46 rows are missing. Rerun both scripts when the runs end. The version label reads the commit from `code_version.txt`; the restarted driver may not have rewritten that file, so check it.
- **The entropies are not usable on short links.** On the Tampere links (50–200 hops on 32–45 channels) `h1` and `h2` are about 0 because almost every context appears once, and the shuffle null is also low (0.06–0.28). Miller-Madow corrects only the first-order bias. This is why the primary descriptor is the rule oracle.
- **The rule oracle's families are limited.** It has no reflection at the band edges, so the Mavic Pro sweep counts as "medium". It also needs 6 valid pairs in the window, so the Phantom 3's 14-slot stretches are only 37% covered. Its `rule_hit` of 0.35 is a coverage artefact; its break rate is 0.04.
- **The correlations are weak evidence.** They use 12 links, many ties at top-1 = 1.0, and bootstrap CIs that sometimes degenerate to [−1, 1]. The bands were chosen after seeing the data. Links are repeated across conditions, so each panel is analysed separately.
- **Margins are against the per-link best baseline in B3** (an oracle choice, strict for OTS). B2 uses instead the single best method per row.
- **The B2 p-values are paired bootstraps over links** (Wilcoxon is in the JSON). With n ≤ 12 the bootstrap p is optimistic, so read the Holm column as a guide.
- **The exp48 "links" are hopper kinds** (n=6, including the random control), because exp48 does not save per-episode scores.

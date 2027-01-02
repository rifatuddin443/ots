# B8: release of code and extracted hop streams

Build: `python -m scripts.paperB_release` writes `release/paperB_hop_streams/` and a zip
(about 0.4 MB; `release/` is git-ignored, rebuild it).

Contents: the derived files exactly as the experiments read them (`original/`), one plain
`slot,channel` CSV per link (`streams/<dataset>/`; `-1` = no hop seen), `LICENSES.md` and
`MANIFEST.json` (SHA-256 per file, dataset, licence, source commit).

| Dataset | Bundled | Licence of the derived files |
| --- | --- | --- |
| RFUAV (16 radios + Mavic 3 Pro long captures) | yes | Apache-2.0 (dataset card) |
| DroneRFa Phantom 3 | yes | CC BY-NC-SA 4.0: non-commercial, share alike; must NOT be relicensed under the code licence |
| Tampere (12 links) | yes | CC BY 4.0 |
| InSecTT BLE, LOG-a-TEC 6TiSCH, LoED LoRaWAN, Rusins Bluetooth | no | need the Zenodo / source archives in this environment; check each licence before bundling |

Before release (needs the author):
1. `pyproject.toml` declares MIT but the repository has no `LICENSE` file. Add one with the
   copyright holder's name; the authors field currently reads "Ehsan" - confirm it.
2. Add a `CITATION.cff` after the paper has an arXiv id.
3. Deposit the zip on Zenodo (gives a DOI for the paper's data-availability statement);
   keep DroneRFa-derived files in a separate, CC BY-NC-SA record if the host requires one
   licence per record.
4. The RFUAV dataset card's Apache-2.0 applies to the raw data; state in the README that the
   derived records are redistributed under it, with attribution.

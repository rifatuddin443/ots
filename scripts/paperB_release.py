"""Paper B, task B8: build the release bundle of the extracted hop streams.

Usage::

    python -m scripts.paperB_release            # writes release/paperB_hop_streams[.zip]

The bundle holds, for every real link used in Paper B whose derived data is in this
repository:

* ``original/``  the derived files exactly as the experiments read them (data/...);
* ``streams/<dataset>/<link>.csv``  one plain reference sequence per link,
  ``slot,channel`` with ``channel = -1`` where the front end saw no hop;
* ``LICENSES.md``  the licence and required attribution of each source dataset;
* ``MANIFEST.json``  file list with SHA-256, the dataset each file comes from, its
  licence, and the git commit the bundle was built from.

Licences differ per dataset. DroneRFa is CC BY-NC-SA 4.0, so its derived table is
released under the same licence (non-commercial, share alike), not under the code's
licence. The raw IQ of any dataset is NOT redistributed.

Datasets whose derived data needs the Zenodo archives (InSecTT BLE, LOG-a-TEC 6TiSCH,
LoED LoRaWAN) are listed in the manifest as "not bundled" until those are extracted.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "paperB_hop_streams"

DATASETS = {
    "rfuav": {
        "files": sorted((ROOT / "data" / "rfuav_hops").glob("*.json.gz"))
        + [ROOT / "data" / "rfuav_hops" / "source.json",
           ROOT / "data" / "rfuav_mavic3pro_hops.csv",
           ROOT / "data" / "rfuav_mavic3pro_hops.source.json",
           ROOT / "data" / "rfuav_table4.csv",
           ROOT / "data" / "rfuav_table4.source.json"],
        "licence": "Apache-2.0 (RFUAV dataset card)",
        "cite": "R. Shi et al., \"RFUAV: A Benchmark Dataset for Unmanned Aerial Vehicle "
                "Detection and Identification\", arXiv:2503.09033; "
                "https://huggingface.co/datasets/kitofrank/RFUAV",
    },
    "dronerfa": {
        "files": [ROOT / "data" / "dronerfa_phantom3_hops.csv",
                  ROOT / "data" / "dronerfa_phantom3_holdout_hops.csv",
                  ROOT / "data" / "dronerfa_phantom3_hops.source.json"],
        "licence": "CC BY-NC-SA 4.0 (derived table shared under the same licence)",
        "cite": "N. Yu et al., \"DroneRFa: A Large-scale Dataset of Drone Radio Frequency "
                "Signals for Detecting Low-altitude Drones\", J. Electronics & Information "
                "Technology 46(4):1147-1156, 2024, doi:10.11999/JEIT230570",
    },
    "tampere": {
        "files": sorted((ROOT / "data" / "tampere" / "hops").glob("*.hops.json"))
        + [ROOT / "data" / "tampere" / "README.md"],
        "licence": "CC BY 4.0",
        "cite": "M. Vuorenmaa, J. Marin, M. Heino, M. Turunen, T. Riihonen, \"Radio-Frequency "
                "Control and Video Signal Recordings of Drones\", Zenodo 4264467",
    },
}
NOT_BUNDLED = {
    "insectt_ble": "needs Zenodo 7152044 (CC BY 4.0); run exp50 with --data, then re-build",
    "logatec_6tisch": "needs Zenodo 7468518 (CC BY 4.0); run exp51 with --data, then re-build",
    "loed_lorawan": "needs Zenodo 4121430; check its licence before bundling",
    "rusins_bluetooth": "needs the Rusins dataset; check its licence before bundling",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reference_streams() -> dict[str, dict[str, list[int]]]:
    """Reference channel per slot for every bundled link (-1 = no hop seen)."""
    out: dict[str, dict[str, list[int]]] = {"rfuav": {}, "dronerfa": {}, "tampere": {}}
    for f in sorted((ROOT / "data" / "rfuav_hops").glob("*.json.gz")):
        rec = json.loads(gzip.decompress(f.read_bytes()))
        if "true" not in rec:          # excluded radios (no hopping control link found)
            continue
        out["rfuav"][f.name.removesuffix(".json.gz")] = [int(c) for c in rec["true"]]
    for path, ds, key in ((ROOT / "data" / "rfuav_mavic3pro_hops.csv", "rfuav", "capture"),
                          (ROOT / "data" / "dronerfa_phantom3_hops.csv", "dronerfa", "capture")):
        with path.open() as fh:
            for row in csv.DictReader(fh):
                name = ("dji_mavic3_pro_long_" if ds == "rfuav" else "phantom3_") + row[key]
                if ds == "dronerfa":
                    name += f"_s{int(row['stretch']):03d}"
                ch = row["channel"].strip()
                out[ds].setdefault(name, []).append(int(ch) if ch else -1)
    for f in sorted((ROOT / "data" / "tampere" / "hops").glob("*.hops.json")):
        d = json.loads(f.read_text())
        seq = [max(s, key=lambda c: c[1])[0] if s else -1 for s in d["slots"]]
        out["tampere"][d["name"]] = [int(c) for c in seq]
    return out


def build(out: Path = OUT, *, zip_it: bool = True) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "original").mkdir(parents=True)
    manifest = {"built_from_commit": subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "files": [], "not_bundled": NOT_BUNDLED}
    for ds, spec in DATASETS.items():
        for f in spec["files"]:
            if not f.exists():
                continue
            rel = f.relative_to(ROOT)
            dst = out / "original" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            manifest["files"].append({"path": str(Path("original") / rel), "dataset": ds,
                                      "licence": spec["licence"], "sha256": sha256(dst)})
    for ds, links in reference_streams().items():
        d = out / "streams" / ds
        d.mkdir(parents=True, exist_ok=True)
        for name, seq in links.items():
            p = d / f"{name}.csv"
            p.write_text("slot,channel\n" + "".join(f"{i},{c}\n" for i, c in enumerate(seq)))
            manifest["files"].append({"path": str(p.relative_to(out)), "dataset": ds,
                                      "licence": DATASETS[ds]["licence"], "sha256": sha256(p)})
    lic = ["# Licences of the source datasets\n",
           "The code that produced these files is licensed separately (see the repository). "
           "Each derived file below keeps the licence of the dataset it was derived from. "
           "No raw IQ is redistributed.\n"]
    for ds, spec in DATASETS.items():
        lic.append(f"\n## {ds}\n\n- Licence: {spec['licence']}\n- Cite: {spec['cite']}\n")
    lic.append("\n## Not bundled\n\n" + "".join(f"- {k}: {v}\n" for k, v in NOT_BUNDLED.items()))
    (out / "LICENSES.md").write_text("".join(lic))
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    if zip_it:
        shutil.make_archive(str(out), "zip", out.parent, out.name)
    return out


if __name__ == "__main__":
    p = build()
    m = json.loads((p / "MANIFEST.json").read_text())
    print(p, len(m["files"]), "files")

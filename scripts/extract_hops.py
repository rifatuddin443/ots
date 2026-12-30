"""Turn IQ recordings into small ``*.hops.json`` files that exp47 can run on.

    python -m scripts.extract_hops --inspect             # check the files, extract nothing
    python -m scripts.extract_hops                       # extract everything new
    python -m scripts.extract_hops --selftest            # no data: render, extract, compare

Files are looked up in ``--data-dir`` (default ``data/tampere``) and described by
``--config`` (default ``configs/tampere.yaml``). Each output is a few kB, so it can be moved
to another machine and used there without the recordings.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import replace
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from fhew.config import load_yaml
from fhew.recordings import (
    EMPTY,
    IQFormat,
    RecordingError,
    extract_recordings,
    inspect_iq,
    write_synthetic_iq,
)

NOT_IQ = {".json", ".yaml", ".yml", ".md", ".txt", ".pdf", ".png", ".csv", ".m", ".py", ".part",
          ".crdownload"}
#: the dataset splits some sequences: "<drone>_2G_1of2.bin", "<drone>_2G_2of2.bin"
SPLIT = re.compile(r"_\d+of\d+$")
ARCHIVES = {".zip", ".7z", ".gz", ".tar", ".rar", ".xz"}


def iq_format(overrides: dict, base: IQFormat = IQFormat()) -> IQFormat:
    casts = {"sample_rate": float, "center_hz": float, "offset_bytes": int}
    return replace(base, **{k: casts.get(k, lambda v: v)(v) for k, v in overrides.items()})


def emitter_options(entry: dict) -> dict:
    """Which of several transmitters to follow, from one ``recordings`` entry."""
    out = {}
    if entry.get("other_emitter_mhz"):
        out["other_emitter_hz"] = [float(f) * 1e6 for f in entry["other_emitter_mhz"]]
    if entry.get("pair"):
        out["pair"] = (float(entry["pair"]["gap_ms"]) * 1e-3, str(entry["pair"]["take"]))
    return out


def plan(data_dir: Path, config: dict) -> list[dict]:
    """The recordings to extract: configured entries first, then every other recording.

    Files named as parts of one recording (``_1of2``, ``_2of2``) are taken together.
    """
    base = iq_format(config.get("format") or {})
    bands = config.get("bands") or {}

    def fmt_for(path: Path, extra: dict | None = None) -> IQFormat:
        fmt = base
        for pattern, overrides in bands.items():
            if fnmatch(path.name, pattern):
                fmt = iq_format(overrides, fmt)
        return iq_format(extra or {}, fmt)

    skip = config.get("skip") or []
    files = [p for p in sorted(data_dir.iterdir())
             if p.is_file() and p.suffix.lower() not in NOT_IQ and not p.name.startswith(".")
             and not any(fnmatch(p.name, s) for s in skip)]
    for p in [p for p in files if p.suffix.lower() in ARCHIVES]:
        print(f"note: {p.name} is an archive; unpack it first")
        files.remove(p)
    jobs, used = [], set()
    for entry in config.get("recordings") or []:
        mine = [p for p in files if any(fnmatch(p.name, pat) for pat in entry["files"])]
        used.update(mine)
        if not mine:
            continue
        period = entry.get("hop_period_ms")
        jobs.append({"name": entry.get("name", mine[0].stem), "paths": mine,
                     "fmt": fmt_for(mine[0], entry.get("format")),
                     "hop_period_s": None if period is None else float(period) * 1e-3,
                     **emitter_options(entry)})
    groups: dict[str, list[Path]] = {}
    for p in files:
        if p not in used:
            groups.setdefault(SPLIT.sub("", p.stem), []).append(p)
    jobs += [{"name": name, "paths": paths, "fmt": fmt_for(paths[0]), "hop_period_s": None}
             for name, paths in groups.items()]
    return jobs


def inspect(jobs: list[dict]) -> None:
    for job in jobs:
        for p in job["paths"]:
            d = inspect_iq(p, job["fmt"])
            print(f"{d['file']}: {d['bytes'] / 1e9:.2f} GB = {d['seconds']:.3f} s at "
                  f"{job['fmt'].sample_rate / 1e6:g} MS/s, level {d['rms_dbfs']:.1f} dBFS, "
                  f"clipped {d['clipped_fraction']:.2%}"
                  + ("" if d["byte_order_ok"] else "  <-- looks like the other byte order"))


def describe(rec) -> str:
    q, t = rec.quality(), rec.timing
    text = (f"M={rec.M} ({rec.grid.occupied} used, {rec.grid.spacing_hz / 1e6:.3f} MHz apart), "
            f"slot {t.period_s * 1e3:.3f} ms, {q['hops_detected']} hops in {q['n_slots']} slots, "
            f"jitter {t.jitter_rms_s * 1e6:.0f} us rms")
    wide = rec.info.get("wideband")
    if wide:
        text += (f"\n    left out: a {wide['bandwidth_hz'] / 1e6:.0f} MHz wide signal at "
                 f"{wide['center_hz'] / 1e6:.0f} MHz, on air {wide['duty']:.0%} of the time")
    if rec.info.get("schedule"):
        s = rec.info["schedule"]
        text += (f"\n    uneven schedule: hops at {', '.join(f'{1e3 * t:g}' for t in np.round(s['hops_at_s'], 5))}"
                 f" ms of every {1e3 * s['frame_s']:.0f} ms frame")
    if "joined" in rec.info:
        j = rec.info["joined"]
        text += (f"\n    joined {' and '.join(rec.info['files'])}: {j['matches']} of "
                 f"{j['overlap_slots']} overlapping slots agree")
    for p in rec.problems():
        text += f"\n    problem: {p}"
    return text


def extract(jobs: list[dict], out_dir: Path, *, overwrite: bool, max_seconds: float | None) -> int:
    failures = 0
    for job in jobs:
        # one job can give several files, when two recordings do not overlap
        existing = list(out_dir.glob(f"{job['name']}.hops.json")) + list(
            out_dir.glob(f"{job['name']}.part*.hops.json"))
        if existing and not overwrite:
            print(f"{job['name']}: already extracted (--overwrite to redo)")
            continue
        t0 = time.time()
        try:
            options = {k: v for k, v in job.items() if k not in ("paths", "fmt")}
            recs = extract_recordings(job["paths"], job["fmt"], max_seconds=max_seconds,
                                      **options)
        except RecordingError as exc:
            failures += 1
            print(f"{job['name']}: FAILED: {exc}")
            continue
        for old in existing:
            old.unlink()
        if len(recs) > 1:
            print(f"{job['name']}: the {len(recs)} recordings do not overlap; kept separate")
        for i, rec in enumerate(recs):
            suffix = "" if len(recs) == 1 else f".part{i + 1}"
            path = rec.save(out_dir / f"{job['name']}{suffix}.hops.json")
            print(f"{path.name} ({time.time() - t0:.0f} s): {describe(rec)}")
    return failures


def selftest(work_dir: Path) -> bool:
    """Render a known sequence at the dataset's own format and check what comes back."""
    rng = np.random.default_rng(0)
    truth = np.tile(rng.integers(0, 40, 45), 3)[:100]
    truth[[17, 60]] = EMPTY
    path = write_synthetic_iq(work_dir / "selftest.iq", truth, first_hz=2.4015e9,
                              spacing_hz=2e6, period_s=5e-3, on_s=2e-3, bandwidth_hz=1.4e6,
                              jitter_s=30e-6, video_hz=2.4165e9)
    rec = extract_recordings([path], source="synthetic")[0]
    path.unlink()
    seen = truth[truth != EMPTY]
    want = np.where(truth == EMPTY, EMPTY, truth - seen.min())
    ok = np.array_equal(rec.reference(), want)
    print(f"self-test (synthetic, 120 MS/s): {describe(rec)}\n"
          f"  hop sequence recovered: {'yes, every slot' if ok else 'NO'}")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data/tampere"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/hops")
    p.add_argument("--config", type=Path, default=Path("configs/tampere.yaml"))
    p.add_argument("--inspect", action="store_true", help="print file facts and stop")
    p.add_argument("--selftest", action="store_true", help="run on a rendered recording")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None, help="read only the start")
    args = p.parse_args(argv)
    if args.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            return 0 if selftest(Path(tmp)) else 1
    if not args.data_dir.is_dir():
        p.error(f"{args.data_dir} does not exist; put the control-link recordings there")
    jobs = plan(args.data_dir, load_yaml(args.config) or {})
    if not jobs:
        p.error(f"no recordings in {args.data_dir}")
    if args.inspect:
        inspect(jobs)
        return 0
    return 1 if extract(jobs, args.out_dir or args.data_dir / "hops", overwrite=args.overwrite,
                        max_seconds=args.max_seconds) else 0


if __name__ == "__main__":
    raise SystemExit(main())

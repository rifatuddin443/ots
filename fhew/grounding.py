"""Grounding the simulator's parameter ranges in a public drone-RF dataset (RFUAV).

The thesis says the gym is "calibrated against public data"; until now every entry of
:data:`fhew.datagen.GROUNDING` was ``"assumed"``. This module ties the ones a public
dataset can actually speak to -- hop dwell, hop rate, hop-set size, hop-pattern period,
capture SNR -- to **RFUAV** (Shi et al., *RFUAV: A Benchmark Dataset for Unmanned Aerial
Vehicle Detection and Identification*, arXiv:2503.09033, Table 4), which characterises
the frequency-hopping (FHSS) control link of the 37 drone / remote-controller models it
records. The table is vendored as ``data/rfuav_table4.csv`` with its provenance in
``data/rfuav_table4.source.json``, so every calibrated number here is recomputed from
the source on demand -- nothing is typed in by hand.

What each grounded quantity is, and how it is derived (all honest about what the table
does and does not measure):

* **dwell** -- ``FHSDT`` (frequency-hopping signal duration time, ms) is the on-air time
  of one hop: the dwell, directly.
* **hop rate** -- the table's ``FHSDC`` ("duty cycle", reported in ms) is a time, not a
  ratio. For most models ``FHSDC > FHSDT``, consistent with ``FHSDC`` being the hop
  *period*; for one model (WFLY WFT09SII) ``FHSDC < FHSDT``, consistent with it being the
  *gap* between hops. We therefore report the hop rate under both readings -- period
  ``= FHSDC`` and period ``= FHSDT + FHSDC`` -- and calibrate to the union range.
* **hop-set size** -- not reported directly. The number of *non-overlapping* hop channels
  is bounded by the ISM band width over the hop bandwidth ``FHSBW`` (83.5 MHz at 2.4 GHz,
  125 MHz at 5.8 GHz); we report that bound as the channel-count range.
* **pattern period in hops** -- ``FHSPP / period``: how many hops before a model's hop
  pattern repeats (models with no clear period are excluded, as the paper notes).
* **P_d / P_fa** -- the table gives capture SNRs, not detection rates. We *derive* the
  per-hop detection probability of an energy detector (non-central chi-square ROC, time-
  bandwidth product ``FHSBW x FHSDT`` from the table) over the SNR range RFUAV evaluates
  on (-20 to +20 dB, its benchmark sweep) at fixed per-channel false-alarm rates. This is
  labelled ``derived:``, not ``calibrated:``, because no detector output was measured.

Quantities the dataset cannot speak to (LFSR length, weak-seed keyspace, the engagement
window) stay ``"assumed"`` -- the grounding report says so.
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TABLE = DATA_DIR / "rfuav_table4.csv"
SOURCE = DATA_DIR / "rfuav_table4.source.json"
DATASET = "RFUAV"
CITATION = "RFUAV, arXiv:2503.09033, Table 4"

#: ISM band widths used for the non-overlapping hop-channel bound (MHz)
BAND_MHZ = {2.4: 83.5, 5.8: 125.0}
#: SNR range RFUAV's own benchmark sweeps (dB) -- the operating range for P_d
BENCH_SNR_DB = (-20.0, 20.0)


def _f(x: str) -> float | None:
    return float(x) if x not in ("", "-", None) else None


@lru_cache(maxsize=1)
def load_rfuav_table(path: str | None = None) -> list[dict]:
    """The vendored RFUAV Table 4 as a list of dicts (numbers as floats, missing None)."""
    with open(path or TABLE, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        out.append({"model": r["model"], **{k: _f(v) for k, v in r.items() if k != "model"}})
    return out


def source_info() -> dict:
    return json.loads(SOURCE.read_text()) if SOURCE.exists() else {"citation": CITATION}


def _band(mf_ghz: float) -> float:
    return BAND_MHZ[5.8] if mf_ghz >= 5.0 else BAND_MHZ[2.4]


def _summary(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return {"n": int(v.size), "min": float(v.min()), "p10": float(np.percentile(v, 10)),
            "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


def per_model() -> list[dict]:
    """Derived per-model quantities (dwell, hop rates, channel bound, pattern hops)."""
    out = []
    for r in load_rfuav_table():
        dt, dc, pp, bw = r["fhs_dt_ms"], r["fhs_dc_ms"], r["fhs_pp_ms"], r["fhs_bw_mhz"]
        period_a = dc                              # reading A: FHSDC is the hop period
        period_b = dt + dc if dt and dc else None  # reading B: FHSDC is the gap
        row = {"model": r["model"], "dwell_ms": dt, "snr_db": r["snr_db"],
               "band_ghz": 5.8 if r["mf_ghz"] >= 5.0 else 2.4,
               "hop_rate_hz_period": 1000.0 / period_a if period_a else None,
               "hop_rate_hz_gap": 1000.0 / period_b if period_b else None,
               "n_channels_nonoverlap": (int(_band(r["mf_ghz"]) // bw) if bw else None),
               "pattern_hops_period": (pp / period_a if pp and period_a else None),
               "pattern_hops_gap": (pp / period_b if pp and period_b else None),
               "tbp": (bw * 1e6) * (dt * 1e-3) if bw and dt else None,
               "dc_less_than_dt": bool(dt and dc and dc < dt)}
        out.append(row)
    return out


def energy_detector_pd(snr_db, tbp, p_fa: float) -> np.ndarray:
    """Per-hop detection probability of an energy detector at a given false-alarm rate.

    Under noise only, ``2 E / N0`` is central chi-square with ``2N`` degrees of freedom
    (``N`` = time-bandwidth product); with signal it is non-central with non-centrality
    ``2 N SNR``. The threshold is set for the per-channel ``p_fa``.
    """
    from scipy import stats

    snr = 10.0 ** (np.asarray(snr_db, dtype=float) / 10.0)
    N = np.maximum(1.0, np.asarray(tbp, dtype=float))
    thr = stats.chi2.isf(p_fa, 2 * N)
    return stats.ncx2.sf(thr, 2 * N, 2 * N * snr)


def pd_range(p_fa_grid=(0.001, 0.01, 0.05), snr_db=BENCH_SNR_DB, quantile_tbp: float = 0.1
             ) -> dict:
    """P_d across RFUAV's benchmark SNR range at the dataset's time-bandwidth products.

    Uses the ``quantile_tbp`` (default 10th-percentile, conservative) and median
    time-bandwidth products across models; returns P_d at the low / high SNR ends and the
    SNR at which P_d = 0.5 and 0.9, per false-alarm rate.
    """
    tbps = np.array([m["tbp"] for m in per_model() if m["tbp"]])
    out = {}
    grid = np.linspace(-30.0, 20.0, 501)
    for name, tbp in (("tbp_p10", float(np.percentile(tbps, quantile_tbp * 100))),
                      ("tbp_median", float(np.median(tbps)))):
        rows = {}
        for pfa in p_fa_grid:
            pd = energy_detector_pd(grid, tbp, pfa)
            rows[str(pfa)] = {
                "pd_at_low_snr": float(energy_detector_pd(snr_db[0], tbp, pfa)),
                "pd_at_high_snr": float(energy_detector_pd(snr_db[1], tbp, pfa)),
                "snr_db_for_pd_0.5": float(grid[np.argmax(pd >= 0.5)]),
                "snr_db_for_pd_0.9": float(grid[np.argmax(pd >= 0.9)]),
            }
        out[name] = {"tbp": tbp, "by_pfa": rows}
    return out


def calibrated_ranges() -> dict:
    """Every grounded quantity, recomputed from the vendored table."""
    pm = per_model()
    rates = ([m["hop_rate_hz_period"] for m in pm if m["hop_rate_hz_period"]]
             + [m["hop_rate_hz_gap"] for m in pm if m["hop_rate_hz_gap"]])
    pattern = ([m["pattern_hops_period"] for m in pm if m["pattern_hops_period"]]
               + [m["pattern_hops_gap"] for m in pm if m["pattern_hops_gap"]])
    return {
        "dwell_ms": _summary([m["dwell_ms"] for m in pm]),
        "hop_rate_hz_period_reading": _summary([m["hop_rate_hz_period"] for m in pm]),
        "hop_rate_hz_gap_reading": _summary([m["hop_rate_hz_gap"] for m in pm]),
        "hop_rate_hz": _summary(rates),
        "n_channels_nonoverlap": _summary([m["n_channels_nonoverlap"] for m in pm]),
        "pattern_period_hops": _summary(pattern),
        "snr_db": _summary([m["snr_db"] for m in pm]),
        "n_models": len(pm),
        "n_models_no_clear_pattern": sum(1 for r in load_rfuav_table()
                                         if r["fhs_pp_ms"] is None),
        "n_models_dc_less_than_dt": sum(m["dc_less_than_dt"] for m in pm),
    }


def grounding_entries() -> dict:
    """GROUNDING-table entries for the quantities RFUAV grounds (ranges = min..max)."""
    c = calibrated_ranges()
    pdr = pd_range()
    src = f"calibrated:{DATASET}"

    def rng(key, nd=3):
        return [round(c[key]["min"], nd), round(c[key]["max"], nd)]

    lo = pdr["tbp_p10"]["by_pfa"]
    return {
        "dwell_ms": {"range": rng("dwell_ms"), "median": round(c["dwell_ms"]["median"], 3),
                     "source": src, "note": f"FHSDT over {c['n_models']} models ({CITATION})"},
        "hop_rate_hz": {"range": rng("hop_rate_hz", 1),
                        "median": round(c["hop_rate_hz"]["median"], 1), "source": src,
                        "note": "1000/period with period = FHSDC or FHSDT+FHSDC (the "
                                "table's FHSDC is ambiguous; union of both readings)"},
        "n_channels": {"value": 16, "range": rng("n_channels_nonoverlap", 0),
                       "median": round(c["n_channels_nonoverlap"]["median"], 1),
                       "source": src,
                       "note": "non-overlapping hop channels = ISM band / FHSBW; M=16 sits "
                               "inside the measured range, M=64/128 bound it from above "
                               "(overlapping hop sets)"},
        "pattern_period_hops": {"range": rng("pattern_period_hops", 1),
                                "median": round(c["pattern_period_hops"]["median"], 1),
                                "source": src,
                                "note": f"FHSPP / hop period; {c['n_models_no_clear_pattern']}"
                                        " models show no clear period (paper)"},
        "snr_db": {"range": rng("snr_db", 1), "source": src,
                   "note": "reference capture SNR per model (close range)"},
        "p_d": {"range": [round(lo["0.01"]["pd_at_low_snr"], 3),
                          round(lo["0.01"]["pd_at_high_snr"], 3)],
                "source": f"derived:{DATASET}",
                "note": "energy-detector ROC at the 10th-pct RFUAV time-bandwidth product, "
                        "P_fa=0.01, over RFUAV's -20..+20 dB benchmark SNR sweep; P_d=0.5 "
                        f"at {lo['0.01']['snr_db_for_pd_0.5']:.1f} dB, 0.9 at "
                        f"{lo['0.01']['snr_db_for_pd_0.9']:.1f} dB"},
        "p_fa": {"range": [0.001, 0.05], "source": f"derived:{DATASET}",
                 "note": "detector design choice (CFAR); P_d above is quoted per P_fa"},
    }

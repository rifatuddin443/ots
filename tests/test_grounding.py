"""RFUAV grounding: the vendored table, derived quantities and the GROUNDING entries."""

import numpy as np
import pytest

from fhew import grounding as G
from fhew.datagen import GROUNDING, grounding_report


def test_table_is_complete_and_well_formed():
    rows = G.load_rfuav_table()
    assert len(rows) == 37
    assert all(r["fhs_dt_ms"] and r["fhs_dc_ms"] and r["fhs_bw_mhz"] for r in rows)
    names = {r["model"] for r in rows}
    assert {"FLYSKY EL 18", "FLYSKY NV 14", "DJI MINI4 PRO"} <= names
    assert G.source_info()["url"].startswith("https://arxiv.org/abs/2503.09033")


def test_derived_quantities_match_the_table():
    pm = {m["model"]: m for m in G.per_model()}
    jt = pm["JUMPER T14"]                       # FHSDT 10.73 ms, FHSDC 20.14 ms
    assert jt["dwell_ms"] == pytest.approx(10.73)
    assert jt["hop_rate_hz_period"] == pytest.approx(1000 / 20.14)
    assert jt["hop_rate_hz_gap"] == pytest.approx(1000 / (10.73 + 20.14))
    assert pm["WFLY WFT09SII"]["dc_less_than_dt"]        # the ambiguous FHSDC row
    assert pm["DJI AVTA2"]["band_ghz"] == 5.8 and pm["Herelink HX4"]["band_ghz"] == 2.4
    c = G.calibrated_ranges()
    assert c["dwell_ms"]["min"] == pytest.approx(0.25) and c["dwell_ms"]["max"] == pytest.approx(10.73)
    assert c["n_models_no_clear_pattern"] == 7


def test_energy_detector_roc_is_monotone_and_calibrated():
    snr = np.linspace(-25, 5, 31)
    pd = G.energy_detector_pd(snr, 2000.0, 0.01)
    assert np.all(np.diff(pd) >= -1e-12)
    assert pd[0] < 0.05 and pd[-1] > 0.999
    assert G.energy_detector_pd(-60.0, 2000.0, 0.01) == pytest.approx(0.01, rel=0.05)


def test_grounding_table_is_flipped_with_provenance():
    rep = grounding_report()
    assert set(rep["calibrated"]) >= {"dwell_ms", "hop_rate_hz", "n_channels"}
    assert set(rep["derived"]) == {"p_d", "p_fa"}
    assert "lfsr_length" in rep["assumed"]
    assert GROUNDING["n_channels"]["range"][0] <= 16 <= GROUNDING["n_channels"]["range"][1]
    for k in rep["calibrated"]:
        assert GROUNDING[k]["source"] == "calibrated:RFUAV"

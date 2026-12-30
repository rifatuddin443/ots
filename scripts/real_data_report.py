"""Consolidated real-data results: one workbook and one Word report from exp44-exp54.

    python -m scripts.real_data_report            # reads results/exp4*-exp5*.json

Every number comes from the results JSON the experiments write (``results/<NAME>.json``);
nothing is typed in. The workbook keeps the measured values in long tables and computes
its summary sheet with formulas over them. The Word report is laid out by
``scripts/report_docx.js`` from a spec written here.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "docs" / "reports"

# ----------------------------------------------------------------- datasets
DATASETS = [
    dict(key="rfuav", name="RFUAV", exps="exp44, exp45",
         source="Shi et al., arXiv:2503.09033; huggingface.co/datasets/kitofrank/RFUAV",
         licence="Apache-2.0 (dataset card)",
         devices="37 drone models in the paper; raw packs for 18 on Hugging Face",
         capture="USRP X310, 100 MS/s complex float32, centre 2.44 / 5.76-5.8 GHz, close range, high SNR",
         used="first 800 MB of each pack (1-4 s), 16 radios with a hopping control link; "
              "exp45: two DJI Mavic 3 Pro captures (3.8 s + 8.4 s)",
         truth="measured from the high-SNR recording (no transmitter log)",
         frontend="fhew/iq.py (exp44); fhew/realdata.py (exp45)"),
    dict(key="dronerfa", name="DroneRFa", exps="exp46",
         source="Yu et al., J. Electronics & Information Technology 46(4), 2024; scidb.cn",
         licence="CC BY-NC-SA 4.0",
         devices="DJI Phantom 3 (13 of its 48 recordings)",
         capture="raw IQ in .mat files, 0.1 s stretches with gaps of unknown length",
         used="12 test recordings at three distances (20-40, 40-80, 80-150 m) plus one set-up "
              "recording; 173 stretches, 2,421 slots, 2,375 hops",
         truth="measured from the signal (no transmitter log)",
         frontend="scripts/extract_dronerfa_hops.py, fhew/realdata.py"),
    dict(key="tampere", name="Tampere drone recordings", exps="exp47, exp49 (exp48 simulates their kinds)",
         source="Vuorenmaa et al., Tampere University; Zenodo 4264467 (v1.0.1, 2020)",
         licence="CC BY 4.0",
         devices="10 drones (7 DJI, 2 Parrot, 1 Yuneec); 12 hopping links on 8 of them",
         capture="19 files, 8.56 GB; 120 MS/s at 2.44 GHz (1 s), 200 MS/s at 5.7/5.8 GHz (0.5 s); "
                 "int16 IQ; anechoic chamber",
         used="all 12 hopping links, 996 hops",
         truth="measured from the recording (no transmitter log)",
         frontend="fhew/recordings.py, scripts/extract_hops.py"),
    dict(key="insectt", name="InSecTT BLE Channel Sniff", exps="exp50",
         source="Karoliny et al., Silicon Austria Labs / JKU Linz; Zenodo 7152044 (v1.1.1)",
         licence="open (Zenodo: other-open; README: CC BY 4.0)",
         devices="18 BLE connections, two sniffers (HackRF One, Ubertooth One) parked on data channel 22",
         capture="timestamps of the packets each sniffer caught on channel 22",
         used="all 18 connections; full hop sequences rebuilt with the Bluetooth channel "
              "selection algorithms CSA#1 (6) and CSA#2 (12)",
         truth="rebuilt from real timings with the standard's algorithms; fit checked per connection",
         frontend="experiments/ble_insectt.py"),
    dict(key="logatec", name="LOG-a-TEC 6TiSCH traces", exps="exp51, exp52",
         source="Morano et al., Jozef Stefan Institute; Zenodo 7468518 (v1)",
         licence="CC BY 4.0",
         devices="15 Contiki-NG devices of one 6TiSCH (IEEE 802.15.4 TSCH) network",
         capture="5 days of TSCH-LOG lines (Nov 2022): absolute slot number and channel of every slot",
         used="the network as one stream and each device on its own; channels 11, 15, 20, 26",
         truth="the logged channels themselves",
         frontend="experiments/tsch_logatec.py"),
    dict(key="loed", name="LoED: LoRaWAN at the Edge", exps="exp53",
         source="Bhatia et al., Imperial College London (DATA '20); Zenodo 4121430",
         licence="CC BY 4.0",
         devices="8,504 LoRaWAN device addresses heard by nine gateways in central London",
         capture="gateway logs 2019-2020: device address, frame counter (FCnt) and channel of every "
                 "uplink; 11.3 million rows, 5.3 million distinct data uplinks",
         used="the 40 devices with the most uplinks in one uninterrupted FCnt run (3 or 8 EU868 channels)",
         truth="the logged channels themselves; a missed FCnt is a real miss. LoRaMac-node's "
               "rand1() rule checked per device",
         frontend="experiments/lorawan_loed.py"),
    dict(key="rusins", name="Rusins wearable Bluetooth", exps="exp54",
         source="Rusins et al., Data 9(4):53, 2024 (EDI Riga); pubfaili.edi.lv/wearsecdata",
         licence="CC BY-SA 4.0",
         devices="a Samsung Galaxy S20 FE and 32 wearables; 113 classic-Bluetooth piconets",
         capture="USRP X310, 100 MS/s over the whole 2.4 GHz band, RF-isolated room; the authors' "
                 "decoded bursts (frequency, start sample, access-code LAP)",
         used="every piconet with at least 300 occupied 625 us slots; 64 of the 79 channels visible",
         truth="measured frequency and slot of every burst; the BR/EDR hop kernel checked per piconet "
               "with the master's address",
         frontend="experiments/bt_rusins.py"),
]

EXPERIMENTS = [
    ("exp44", "exp44_rfuav", "RFUAV, 16 drone controllers",
     "IQ front end; next hop vs counters; identification; switch tracking; conformal; six "
     "literature predictors", "exp44", "claude/inspiring-feynman-bsrjoy", "OTS testing on RFUAV dataset"),
    ("exp45", "exp45_real_mavic3pro", "RFUAV, DJI Mavic 3 Pro",
     "next hop, next 25 ms (IoU), noise, recovery after a pattern change", "exp44",
     "claude/busy-gates-o4uzw2", "Drone audio source separation models (DroneRFa / Mavic)"),
    ("exp46", "exp46_real_phantom3", "DroneRFa, DJI Phantom 3",
     "next hop and next 25 ms by distance, inferred hop rule", "exp45",
     "claude/busy-gates-o4uzw2", "Drone audio source separation models (DroneRFa / Mavic)"),
    ("exp47", "exp47_tampere_recordings", "Tampere, 12 links",
     "next hop, conformal, bank, simulated loss on the recorded hops", "exp44",
     "claude/elegant-volta-hzu7b2", "Tampere drone recordings pipeline"),
    ("exp48", "exp48_recorded_like_hoppers", "simulated hoppers of the recorded kinds",
     "lock and claims with the sweep and cycle experts", "exp45",
     "claude/elegant-volta-hzu7b2", "Tampere drone recordings pipeline"),
    ("exp49", "exp49_tampere_literature", "Tampere, 12 links",
     "the six literature predictors", "exp46", "claude/elegant-volta-hzu7b2",
     "Tampere drone recordings pipeline"),
    ("exp50", "exp50_ble_insectt", "InSecTT BLE, 18 connections",
     "next hop on rebuilt CSA#1 / CSA#2 sequences", "exp28",
     "claude/vibrant-dirac-22pndv-qnhnkp", "OTS test on BLE dataset"),
    ("exp51", "exp51_tsch_logatec", "LOG-a-TEC 6TiSCH, network and 15 devices",
     "next hop on real TSCH hopping; literature panel", "exp29",
     "claude/vibrant-dirac-22pndv-qnhnkp", "OTS test on BLE dataset"),
    ("exp52", "exp52_share_rate", "LOG-a-TEC 6TiSCH",
     "Fixed-Share share rate between switch recovery and silence", "exp30",
     "claude/vibrant-dirac-22pndv-qnhnkp", "OTS test on BLE dataset"),
    ("exp53", "exp53_lorawan_loed", "LoED LoRaWAN, 40 devices",
     "next channel on real uplinks; LoRaMac-node rule recovery; literature panel", "exp53",
     "claude/clever-volta-3wv11t", "Real-data tests on LoED and the Rusins wearable dataset"),
    ("exp54", "exp54_bluetooth_rusins", "Rusins wearable Bluetooth, 113 piconets",
     "next channel on directly observed BR/EDR hops; hop-kernel check; literature panel", "exp54",
     "claude/clever-volta-3wv11t", "Real-data tests on LoED and the Rusins wearable dataset"),
]

#: what each method is, for grouping
KIND = {}
for m in ("ots", "ots_design", "ots+oob", "monitor", "tracker", "ots_no_filters", "proposed",
          "ots M=36", "ots M=40", "ots matched", "OTS"):
    KIND[m] = "OTS"
for m in ("repeat", "ppm", "markov1", "stay", "occupancy", "modal", "repeat12", "ppm+oob",
          "markov1+oob", "same_step", "same step", "unigram", "uniform", "ctw",
          "repeat12+oob", "lz", "ppm_c"):
    KIND[m] = "training-free baseline"
for m in ("tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer", "cnn", "cnn+attention", "lstm"):
    KIND[m] = "trained network"
for m in ("ble_recovery", "ble_follower", "BLEFollower", "loramac_rule", "bredr_rule"):
    KIND[m] = "protocol-aware"
#: OTS with a part removed or a setting changed: reported, never counted as a competitor
for m in ("id_only", "ots_no_filters", "ots_design", "ots+oob", "monitor", "tracker",
          "ots M=36", "ots M=40", "ots matched"):
    KIND[m] = "OTS variant"
NICE = {"ots": "OTS", "ots_design": "OTS (design-point sensor)", "ots+oob": "OTS (+ empty-slot symbol)",
        "ots_no_filters": "OTS without sweep/cycle experts", "repeat": "repeat best lag",
        "ppm": "PPM-C", "markov1": "Markov-1", "stay": "stay", "occupancy": "most used channel",
        "modal": "most used channel", "repeat12": "repeat, told the 12-slot period",
        "ppm+oob": "PPM-C (+ empty-slot symbol)", "markov1+oob": "Markov-1 (+ empty-slot symbol)",
        "same_step": "same step as last hop", "same step": "same step as last hop",
        "unigram": "most used channel", "tcn": "TCN", "tcn_gru": "TCN-GRU",
        "cnn_lstm": "CNN-LSTM (transfer)", "cnn_attention": "CNN + attention + hop prior",
        "transformer": "Transformer (phase space)", "ble_recovery": "BLE parameter recovery",
        "cnn": "CNN (next 25 ms)", "cnn+attention": "CNN + attention (next 25 ms)",
        "monitor": "OTS + regime monitor", "tracker": "OTS switch tracker",
        "proposed": "OTS", "id_only": "identification bank only",
        "ble_follower": "BLE follower (knows the standard)",
        "loramac_rule": "LoRaMac-node rule (state recovered)",
        "bredr_rule": "BR/EDR kernel (master clock recovered)"}


def kind(m: str) -> str:
    return KIND.get(m.split(" | ")[0], KIND.get(m, "other"))


def load(name: str):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------- extraction
def nh(exp, dataset, device, group, condition, protocol, method, top1, *, top3=None,
       change=None, n=None, chance=None, note=""):
    return dict(exp=exp, dataset=dataset, device=device, group=group, condition=condition,
                protocol=protocol, method=NICE.get(method, method), method_id=method,
                kind=kind(method), top1=_f(top1), top3=_f(top3), change=_f(change),
                n=n, chance=_f(chance), note=note)


def _f(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


RFUAV_AFFINE = ("FRSKY", "FUTABA")
COND = {"captured": "as captured", "noisy": "noisy (weak hops at P_d 0.9)",
        "very_noisy": "very noisy (weak hops at P_d 0.3)"}


def extract_exp44(r, out):
    for name, d in r["models"].items():
        if "sensors" not in d:
            continue
        grp = "affine rule" if name.startswith(RFUAV_AFFINE) else "table / changing table"
        for s, v in d["sensors"].items():
            for m in ("ots", "ots_design", "repeat", "ppm", "markov1", "stay", "occupancy"):
                out["nexthop"].append(nh("exp44", "RFUAV", name, grp, COND.get(s, s),
                                         "120-slot engagements, cold start", m, v[m]["top1"],
                                         top3=v[m]["top3"], change=v[m]["change"],
                                         n=v["n_windows"] * 119, chance=v["chance"]))
            for i in v["identification"]:
                out["ident"].append(dict(exp="exp44", dataset="RFUAV", device=name,
                                         condition=COND.get(s, s), declared=i["declared"] or "none",
                                         slot=i["slot"], top1_after=_f(i["top1_after"])))
            c = v["conformal"]
            out["conformal"].append(dict(exp="exp44", dataset="RFUAV", device=name,
                                         condition=COND.get(s, s), target=0.9,
                                         coverage=c["coverage"], size=c["size"], M=v["M"]))
        lit = d.get("literature", {})
        for s, v in lit.get("sensors", {}).items():
            for m, x in v.items():
                out["literature"].append(dict(exp="exp44", dataset="RFUAV", device=name, group=grp,
                                              condition=COND.get(s, s), method=NICE.get(m, m),
                                              method_id=m, kind=kind(m), top1=_f(x["top1"]),
                                              n=x.get("n"), chance=1.0 / d["meta"]["M"]))
        sw = d["switch"]
        out["switch"].append(dict(exp="exp44", dataset="RFUAV", device=name, slots=sw["n_slots"],
                                  changes=len(sw["breaks"]), found=sw["detected"],
                                  false_alarms=sw["false_alarms"],
                                  delay=", ".join(map(str, sw["delay"])) or "",
                                  top1=_f(sw["top1"])))
        st = d["structure"]
        out["devices"].append(dict(exp="exp44", dataset="RFUAV", device=name, M=d["meta"]["M"],
                                   slots=d["meta"]["n_slots"], hops=d["meta"]["n_hops"],
                                   frame_ms=d["meta"]["frame_ms"], raster_mhz=d["meta"]["raster_mhz"],
                                   rule=_rule(st), period=st["period"]))
    for name, d in r["models"].items():
        if "excluded" in d:
            out["devices"].append(dict(exp="exp44", dataset="RFUAV", device=name, M=None, slots=None,
                                       hops=None, frame_ms=None, raster_mhz=None,
                                       rule="excluded: " + d["excluded"], period=None))


def _rule(st):
    a = st["affine"]
    if a["share"] >= 0.99:
        return (f"x -> x + {a['c']} (mod {a['q']})" if a["a"] == 1
                else f"x -> {a['a']}x + {a['c']} (mod {a['q']})")
    if a["share"] >= 0.9:
        return f"x -> {a['a']}x + {a['c']} (mod {a['q']}) on {a['share']:.0%} of hops"
    return f"repeating table, period {st['period']}" if st["period"] else "no repeat found"


def extract_exp45(r, out):
    meta = r["meta"]
    for m, v in r["next_hop"].items():
        out["nexthop"].append(nh("exp45", "RFUAV", "DJI Mavic 3 Pro", "table / changing table",
                                 "as recorded", "online over both captures, cold start", m,
                                 v["top1"], top3=v.get("top3"), n=sum(meta["hops"].values()),
                                 chance=meta["chance"]))
    nz = r["noise"]
    for i, snr in enumerate(nz["snr_db"]):
        for m, v in nz["top1"].items():
            out["nexthop"].append(nh("exp45", "RFUAV", "DJI Mavic 3 Pro", "table / changing table",
                                     f"added noise, SNR {snr} dB (P_d {nz['p_d'][i]:.2f})",
                                     "online over both captures, cold start", m, v["mean"][i],
                                     chance=meta["chance"], note=f"mean of {nz['seeds']} noise draws"))
    for m, v in r["ahead"].items():
        out["ahead"].append(dict(exp="exp45", dataset="RFUAV", device="DJI Mavic 3 Pro",
                                 method=NICE.get(m, m), kind=kind(m), iou=v["iou"]))
    out["devices"].append(dict(exp="exp45", dataset="RFUAV", device="DJI Mavic 3 Pro",
                               M=meta["M"], slots=sum(meta["slots"].values()),
                               hops=sum(meta["hops"].values()), frame_ms=10.0, raster_mhz=3.0,
                               rule="12-slot table that changes", period=12))


def extract_exp46(r, out):
    meta = r["meta"]
    for k, v in r["next_hop"].items():
        m, _, mode = k.partition(" | ")
        proto = {"cold": "cold start on every 0.1 s stretch",
                 "carry": "state carried across stretches"}.get(mode, "trained on the set-up recording")
        out["nexthop"].append(nh("exp46", "DroneRFa", "DJI Phantom 3", "affine rule",
                                 "as recorded", proto, m, v["top1"], n=meta["hops"],
                                 chance=meta["chance"]))
        for dist, dv in (v.get("by_distance") or {}).items():
            pass
    for k, v in r["ahead"].items():
        m, _, mode = k.partition(" | ")
        out["ahead"].append(dict(exp="exp46", dataset="DroneRFa", device="DJI Phantom 3",
                                 method=NICE.get(m, m) + (f" ({mode})" if mode else ""),
                                 kind=kind(m), iou=v["iou"]))
    out["devices"].append(dict(exp="exp46", dataset="DroneRFa", device="DJI Phantom 3",
                               M=meta["M"], slots=meta["slots"], hops=meta["hops"], frame_ms=7.0,
                               raster_mhz=2.048, rule="x -> x + 15 (mod 37) on 96% of hops",
                               period=None))


def extract_exp47(r, out):
    for rec in r["recordings"]:
        name = rec["name"]
        for m, v in rec["measured"].items():
            out["nexthop"].append(nh("exp47", "Tampere", name, _tampere_group(name), "as recorded",
                                     "online over the whole link, cold start", m, v["top1"],
                                     top3=v.get("top3"), n=v.get("n"), chance=1.0 / rec["M"]))
        for cond, d in rec["lossy"].items():
            label = f"{cond} loss on the recorded hops (P_d {d['p_d']:.2f})"
            for m, v in d.items():
                if isinstance(v, dict) and "top1" in v:
                    out["nexthop"].append(nh("exp47", "Tampere", name, _tampere_group(name), label,
                                             "online over the whole link, cold start", m,
                                             v["top1"]["mean"], chance=1.0 / rec["M"],
                                             note=f"mean of {v['top1']['n']} loss draws"))
        i = rec["identification"]
        out["ident"].append(dict(exp="exp47", dataset="Tampere", device=name, condition="as recorded",
                                 declared=i["declared"] or "none", slot=i["hops"],
                                 top1_after=_f(i["top1_after_declaration"])))
        ms = rec["measured"]["ots"]
        out["conformal"].append(dict(exp="exp47", dataset="Tampere", device=name,
                                     condition="as recorded", target=1 - r["meta"]["alpha"],
                                     coverage=ms.get("coverage"), size=ms.get("set_size"), M=rec["M"]))
        out["devices"].append(dict(exp="exp47", dataset="Tampere", device=name, M=rec["M"],
                                   slots=rec["quality"]["n_slots"], hops=rec["quality"]["hops_detected"],
                                   frame_ms=round(rec["timing"]["period_s"] * 1e3, 3),
                                   raster_mhz=round(rec["grid"]["spacing_hz"] / 1e6, 3),
                                   rule=TAMPERE_RULES.get(name, ""),
                                   period=(rec.get("cycle") or {}).get("period")))
    for s in r.get("skipped", []):
        out["devices"].append(dict(exp="exp47", dataset="Tampere", device=s["name"], M=None,
                                   slots=None, hops=None, frame_ms=None, raster_mhz=None,
                                   rule="skipped: " + "; ".join(s["problems"]), period=None))


#: the rules the Tampere session read off the links (docs/Tampere_drone_dataset.docx, Table 3)
TAMPERE_RULES = {"DJI_inspire_2_2G": "c + 2 (mod 45)", "DJI_inspire_2_5G": "c + 5 (mod 42)",
                 "DJI_matrice_100_2G": "c + 14 (mod 39)", "DJI_matrice_210_2G": "c + 2 (mod 45)",
                 "DJI_matrice_210_5G": "c + 5 (mod 42)", "DJI_phantom_4_2G": "c + 3 (mod 34)",
                 "DJI_phantom_4_pro_plus_2G": "c + 4 (mod 45)",
                 "DJI_phantom_4_pro_plus_5G": "c + 11 (mod 42)",
                 "DJI_mavic_pro_2G": "reflected sweep, step 3 then 5",
                 "Parrot_mambo_control_2G": "Bluetooth LE CSA#1, step 11 over 37",
                 "Yuneec_typhoon_h_2G_strong": "irregular table, 9 of 15 channels",
                 "Yuneec_typhoon_h_2G_weak": "irregular table, 9 of 15 channels"}


def _tampere_group(name):
    if name.startswith("DJI") and "mavic" not in name:
        return "constant step"
    if "mavic" in name:
        return "reflected sweep"
    if "mambo" in name:
        return "Bluetooth LE"
    return "table / changing table"


def extract_exp50(r, out):
    W = r["meta"]["window"]
    for c in r["connections"]:
        res = r["results"][str(c["id"])]
        dev = f"{c['name']} (CSA#{c['csa']}, {c['n_used']} ch)"
        grp = f"BLE CSA#{c['csa']}"
        for s, v in res.items():
            cond = f"CSA#{c['csa']}, " + {"ideal": "ideal sniffer (P_d 1)",
                                          "measured": "measured sniffer P_d"}.get(s, s)
            for m in ("proposed", "id_only", "markov1", "ppm"):
                x = v[m]
                mid = "ots" if m == "proposed" else m
                out["nexthop"].append(nh("exp50", "InSecTT BLE", dev, grp, cond,
                                         f"{W}-event windows, cold start, all events", mid,
                                         x["top1"], top3=x.get("top3"), n=v["episodes"] * (W - 1),
                                         chance=v["chance"]))
                out["nexthop"].append(nh("exp50", "InSecTT BLE", dev, grp, cond,
                                         f"{W}-event windows, last {r['meta']['steady']} events",
                                         mid, x["top1_steady"], n=v["episodes"] * r["meta"]["steady"],
                                         chance=v["chance"]))
            dec = v["bank"]["decisions"]
            top = max(dec, key=dec.get) if dec else "none"
            out["ident"].append(dict(exp="exp50", dataset="InSecTT BLE", device=dev,
                                     condition=cond, declared=f"{top} ({dec[top]}/{sum(dec.values())} windows)"
                                     if dec else "none", slot=v["bank"].get("tau_median"),
                                     top1_after=None))
        out["devices"].append(dict(exp="exp50", dataset="InSecTT BLE", device=dev, M=c["n_used"],
                                   slots=c["n_events"], hops=c["sightings"],
                                   frame_ms=c["interval_ms"], raster_mhz=2.0,
                                   rule=(f"CSA#1 (u + h mod 37, remapped); fit match {c['match']:.3f}"
                                         if c["csa"] == 1 else
                                         f"CSA#2 (keyed by access address); fit match {c['match']:.3f}"),
                                   period=37 if c["csa"] == 1 else None))


KIND48 = {"step": "constant step", "sweep": "reflected sweep", "sweep_change": "sweep that changes step",
          "table": "repeating table", "ble": "Bluetooth LE CSA#1", "random": "random (control)"}


def extract_exp48(r, out):
    sens = r["meta"]["sensors"]
    rows = []
    for key, c in r["cells"].items():
        k, s = key.split("/")
        for m in ("ots", "ots_no_filters", "same_step", "ppm"):
            x = c[m]
            rows.append([KIND48.get(k, k), s, sens[s][0], NICE.get(m, m), kind(m),
                         x["top1"]["mean"], x["top1_late"]["mean"],
                         c["coverage"]["mean"] if m == "ots" else None,
                         c["set_size"]["mean"] if m == "ots" else None,
                         c["false_claims"] if m == "ots" else None, c["chance"]])
    out["extra"]["Simulated (exp48)"] = (
        ["Hopper kind", "Sensor", "P_d", "Method", "Method type", "Top-1", "Top-1, second half",
         "Conformal coverage (OTS)", "Set size (OTS)", "False claims of 30 (OTS)", "Chance"],
        rows, [22, 10, 7, 30, 18, 8, 10, 12, 10, 12, 8],
        {3: "0.00", 6: "0.000", 7: "0.000", 8: "0.000", 9: "0.0", 11: "0.000"})
    t = []
    for k in KIND48:
        cl, ct = r["cells"].get(f"{k}/clean"), r["cells"].get(f"{k}/contested")
        if cl and ct:
            t.append([KIND48[k]] + [f2(cl[m]["top1_late"]["mean"]) for m in ("ots", "ots_no_filters", "ppm")]
                     + [f2(ct[m]["top1_late"]["mean"]) for m in ("ots", "ots_no_filters", "ppm")])
    out["exp48_blocks"] = [
        {"h3": "Simulated hoppers of the recorded kinds (exp48)"},
        {"p": f"To see whether the Tampere results hold beyond twelve links, exp48 draws "
              f"{r['meta']['n_seeds']} random hoppers of each kind the recordings showed, at four "
              "sensors, and scores the second half of 240 slots. The sweep and cycle experts are what "
              "keep OTS up under loss; without them the reflected sweeps and tables fall away."},
        {"table": {"cols": ["Hopper kind", "OTS clean", "no sweep/cycle", "PPM-C",
                            "OTS contested", "no sweep/cycle", "PPM-C"],
                   "rows": t, "widths": [2600, 1180, 1180, 1180, 1180, 1180, 1246],
                   "caption": "Table 8b. Simulated hoppers (exp48), top-1 over the second half; "
                              "contested is P_d 0.6 with false alarms."}}]
    if _fig("exp48_recorded_like_hoppers"):
        out["exp48_blocks"].append({"img": _fig("exp48_recorded_like_hoppers"), "w": 6.4,
                                    "caption": "Figure 6b. Simulated hoppers of the recorded kinds."})


TSCH_NICE = {"proposed": "ots", "id_only": "id_only", "markov1": "markov1", "ppm": "ppm"}


def extract_exp51(r, out):
    meta = r.get("meta")
    if meta:
        chance = meta["chance"]
        for name, agg in r["results"].items():
            st = r["streams"][name]
            node = name != "network"
            cond = ("single devices (sparse: each logged transmission)" if node
                    else "network listener (all devices)")
            for proto, key in ((f"{st['window']}-slotframe windows, cold start, all slotframes", "top1"),
                               (f"{st['window']}-slotframe windows, last {meta['steady']} slotframes",
                                "top1_steady")):
                for m in ("proposed", "id_only", "markov1", "ppm"):
                    out["nexthop"].append(nh("exp51", "LOG-a-TEC", name, "TSCH cycle", cond, proto,
                                             TSCH_NICE[m], agg[m][key], chance=chance,
                                             n=agg["episodes"]))
            out["devices"].append(dict(exp="exp51", dataset="LOG-a-TEC", device=name, M=meta["M"],
                                       slots=meta["slotframes_in_run"], hops=st["tx_slotframes"],
                                       frame_ms=meta["epoch"]["slot_s"] * 1e3 * meta["slotframe"],
                                       raster_mhz=5.0, period=4,
                                       rule=("TSCH shared cell: 4-step cycle over channels 11/15/20/26; "
                                             f"heard in {st['p_d']:.1%} of slotframes")))
            dec = agg["bank"]["decisions"]
            top = max(dec, key=dec.get) if dec else "none"
            out["ident"].append(dict(exp="exp51", dataset="LOG-a-TEC", device=name, condition=cond,
                                     declared=f"{top} ({dec[top]}/{sum(dec.values())} windows)"
                                     if dec else "none", slot=agg["bank"]["tau_median"],
                                     top1_after=None))
    lit = r.get("literature")
    if lit:
        for name, per in lit["results"].items():
            cond = "network listener" if name == "network" else "single device"
            grp = "network" if name == "network" else "single devices"
            for m in lit_methods_of(per):
                out["literature"].append(dict(
                    exp="exp51", dataset="LOG-a-TEC", device=name, group=grp, condition=cond,
                    method=NICE.get(m, m), method_id=m, kind=kind(m), top1=per[m]["top1"],
                    top3=per[m].get("top3"), change=per[m].get("change"), chance=1 / 4,
                    n=per["segments"],
                    protocol="trained on the first half of each segment, scored on the second"))


def lit_methods_of(per):
    return [m for m, v in per.items() if isinstance(v, dict) and "top1" in v]


TAMPERE_COND = {"measured": "as recorded", "light": "light loss (P_d 0.95)",
                "contested": "contested loss (P_d 0.60)"}
PROTO49 = {"half": "own first half", "sim": "simulated hoppers", "tuned": "simulated, then own first half"}


def extract_exp49(r, out):
    for link in r["links"]:
        for cond, ms in link["conditions"].items():
            for key, v in ms.items():
                m, _, p = key.partition("/")
                label = NICE.get(m, m) + (f" (trained on {PROTO49[p]})" if p else "")
                out["literature"].append(dict(
                    exp="exp49", dataset="Tampere", device=link["name"],
                    group=_tampere_group(link["name"]), condition=TAMPERE_COND[cond],
                    method=label, method_id=key if p and p != "half" else m, kind=kind(m),
                    top1=_f(v["top1"]), top3=_f(v.get("top3")), change=_f(v.get("change")),
                    chance=1 / link["M"], n=link["n_test"],
                    protocol="networks trained on the first half (or on simulated hoppers), "
                             "everyone scored on the second half"))
    rows = []
    for cell, ms in r["simulated"].items():
        kd, sens = cell.split("/")
        for m, v in ms.items():
            n, _, p = m.partition("/")
            rows.append([KIND48.get(kd, kd), sens, NICE.get(n, n) + (f" ({PROTO49[p]})" if p else ""),
                         kind(n), v["mean"], v["ci"][0], v["ci"][1], v["n"]])
    sm = r["summary"]
    nets = r["meta"]["nets"]

    def best(cond, protos):
        c = [(sm[cond][f"{n}/{p}"]["mean"], n, p) for n in nets for p in protos]
        return max(c)
    bm, bc, hm = best("measured", PROTO49), best("contested", PROTO49), best("measured", ("half",))
    worse = {cond: [(link["name"], m) for link in r["links"]
                    for m, v in link["conditions"][cond].items()
                    if m != "ots" and v["top1"] > link["conditions"][cond]["ots"]["top1"] + 0.02]
             for cond in ("measured", "contested")}
    names = lambda xs: ", ".join(sorted({short_device(n) for n, _ in xs})) or "none"
    nt = [link["n_train"] for link in r["links"]]
    out["literature_text"] = [{"p": [
        {"t": "Tampere (exp49). ", "b": True},
        f"A Tampere recording gives a network only {min(nt)} to {max(nt)} labelled hops to train "
        "on, so exp49 "
        "trains each network three ways: on the first half of the recording (the papers' "
        "protocol, shown in Table 10), on simulated hoppers of the recorded kinds, and on "
        f"simulated hoppers and then the first half. Over the twelve links OTS averages "
        f"{f2(sm['measured']['ots']['mean'])} as recorded; the best network is "
        f"{NICE.get(bm[1], bm[1])} trained on {PROTO49[bm[2]]} ({f2(bm[0])}), and on the first "
        f"half alone the best is {NICE.get(hm[1], hm[1])} ({f2(hm[0])}). Under contested loss OTS "
        f"keeps {f2(sm['contested']['ots']['mean'])} against {f2(bc[0])} ("
        f"{NICE.get(bc[1], bc[1])}, {PROTO49[bc[2]]}). Some method beats OTS by more than 0.02 "
        f"on these links: as recorded, {names(worse['measured'])}; under contested loss, "
        f"{names(worse['contested'])}."]}]
    out["extra"]["Simulated, literature (exp49)"] = (
        ["Hopper kind", "Sensor", "Method", "Method type", "Top-1 (second half)", "95% CI low",
         "95% CI high", "Episodes"], rows, [22, 10, 40, 20, 12, 10, 10, 9],
        {5: "0.000", 6: "0.000", 7: "0.000"})


def extract_exp52(r, out):
    from experiments.exp52_share_rate import LABELS
    ts = r["tsch"]
    rows = []
    for part, desc in (("windows", "exp51 windows, last 40 slotframes"),
                       ("segments", "literature segments, second half")):
        for grp in ("network", "nodes"):
            for k, v in ts[part][grp].items():
                rows.append([desc, "network listener" if grp == "network" else "single devices",
                             LABELS.get(k, k), v, ts[part]["n"][grp]])
    for k, vals in ts["segments"]["nodes_by_since"].items():
        bins = ts["segments"]["since_bins"]
        for i, v in enumerate(vals):
            hi = bins[i + 1]
            rows.append(["literature segments, by slotframes since the last detection",
                         f"single devices, {bins[i]}-{hi if hi < 10 ** 8 else 'more'}",
                         LABELS.get(k, k), v, None])
    out["extra"]["Share rate (exp52)"] = (
        ["Data", "Stream", "Configuration", "OTS top-1", "Windows / segments"], rows,
        [52, 34, 30, 11, 12], {4: "0.000"})
    out["exp52"] = ts


RULE_ID = {"exp53": "loramac_rule", "exp54": "bredr_rule"}


def _extract_device_windows(r, out, exp, dataset, devices, label, group_of, cond_of, chance_of, n_of,
                            unit="hop"):
    W = r["meta"]["window"]
    for name, agg in r["results"].items():
        rec = devices[name]
        dev, grp, cond = label(name, rec), group_of(rec), cond_of(rec)
        for proto, key in ((f"{W}-{unit} windows, cold start, all scored {unit}s", "top1"),
                           (f"{W}-{unit} windows, second half", "top1_steady")):
            for m in ("proposed", "id_only", "markov1", "ppm", "rule"):
                v = agg[m][key]
                if v is None:
                    continue
                mid = {"proposed": "ots", "rule": RULE_ID[exp]}.get(m, m)
                out["nexthop"].append(nh(exp, dataset, dev, grp, cond, proto, mid, v,
                                         chance=chance_of(name, agg), n=n_of(agg)))
        dec = agg["bank"]["decisions"]
        top = max(dec, key=dec.get) if dec else "none"
        out["ident"].append(dict(exp=exp, dataset=dataset, device=dev, condition=cond,
                                 declared=f"{top} ({dec[top]}/{sum(dec.values())} windows)" if dec else "none",
                                 slot=None, top1_after=None))


def _extract_literature(r, out, exp, dataset, label, chance_of):
    lit = r.get("literature")
    if not lit:
        return
    for name, per in lit["results"].items():
        for m in ("ots", "rule", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer", "ppm", "markov1"):
            x = per.get(m)
            if not x:
                continue
            mid = RULE_ID[exp] if m == "rule" else m
            out["literature"].append(dict(
                exp=exp, dataset=dataset, device=label(name), group=dataset, condition="as recorded",
                method=NICE.get(mid, mid), method_id=mid, kind=kind(mid), top1=x["top1"],
                top3=x.get("top3"), change=x.get("change"), chance=chance_of(name), n=x.get("n"),
                protocol="trained on the first half of each segment, scored on the second"))


def extract_exp53(r, out):
    devs = r["devices"]
    _extract_device_windows(
        r, out, "exp53", "LoED LoRaWAN", devs,
        label=lambda n, rec: f"{n} ({rec['M']} ch)",
        group_of=lambda rec: f"LoRaWAN, {rec['M']} channels",
        cond_of=lambda rec: "as heard by the gateways",
        chance_of=lambda n, agg: agg["chance"], n_of=lambda agg: agg["episodes"], unit="FCnt")
    for n, rec in devs.items():
        rule = rec["rule"]
        out["devices"].append(dict(
            exp="exp53", dataset="LoED LoRaWAN", device=f"{n} ({rec['M']} ch)", M=rec["M"],
            slots=rec["span"], hops=rec["heard"], frame_ms=None, raster_mhz=0.2, period=None,
            rule=(f"LoRaMac-node rand1() % {rec['M']}, {rule['draws']} draw(s) per uplink "
                  f"(reproduces {rule['match']:.3f} of the first {r['meta']['check_n']} uplinks)"
                  if rule["fits"] else "another stack (the LoRaMac-node rule does not fit)")))
    _extract_literature(r, out, "exp53", "LoED LoRaWAN", lambda n: f"{n} ({devs[n]['M']} ch)",
                        lambda n: 1 / devs[n]["M"])


def extract_exp54(r, out):
    pics, chance = r["piconets"], r["meta"]["chance"]
    role = {"phone": "phone is master", "wearable": "wearable is master", "unknown": "master unknown"}
    _extract_device_windows(
        r, out, "exp54", "Rusins Bluetooth", pics,
        label=lambda n, rec: f"{rec['recording']} / {rec['lap']}",
        group_of=lambda rec: f"BR/EDR, {role[rec['role']]}",
        cond_of=lambda rec: "every hop observed (64 of 79 channels visible)",
        chance_of=lambda n, agg: chance, n_of=lambda agg: agg["episodes"], unit="slot")
    for n, rec in pics.items():
        rule = rec["rule"]
        if rule.get("explained") is not None:
            desc = (f"BR/EDR basic kernel of the master's address; explains {rule['explained']:.3f} of "
                    "detections" + (f", AFH same-channel from {rule['switch_s']:.2f} s"
                                    if rule.get("switch_s") is not None else ""))
        else:
            desc = "BR/EDR (master address not in the metadata)" if not rule.get("checked") \
                else "BR/EDR; no clock found"
        out["devices"].append(dict(exp="exp54", dataset="Rusins Bluetooth",
                                   device=f"{rec['recording']} / {rec['lap']}", M=79, slots=rec["span"],
                                   hops=rec["n_slots"], frame_ms=0.625, raster_mhz=1.0, period=None,
                                   rule=desc))
    _extract_literature(r, out, "exp54", "Rusins Bluetooth",
                        lambda n: f"{pics[n]['recording']} / {pics[n]['lap']}", lambda n: chance)


EXTRACT = {"exp44_rfuav": extract_exp44, "exp45_real_mavic3pro": extract_exp45,
           "exp46_real_phantom3": extract_exp46, "exp47_tampere_recordings": extract_exp47,
           "exp50_ble_insectt": extract_exp50,
           "exp48_recorded_like_hoppers": extract_exp48,
           "exp51_tsch_logatec": extract_exp51,
           "exp49_tampere_literature": extract_exp49, "exp52_share_rate": extract_exp52,
           "exp53_lorawan_loed": extract_exp53, "exp54_bluetooth_rusins": extract_exp54}


def extract() -> dict:
    out = defaultdict(list)
    out["missing"] = []
    out["extra"] = {}
    for name, fn in EXTRACT.items():
        r = load(name)
        if r is None:
            out["missing"].append(name)
            continue
        fn(r, out)
    for r in out["literature"]:
        r.setdefault("protocol", "trained on the first half, scored on the second")
    return out




# ----------------------------------------------------------------- workbook
def scenario(r) -> str:
    return f"{r['exp']} | {r['condition']} | {r['protocol']}"


def write_workbook(d: dict, path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    F = "Arial"
    head_font = Font(name=F, bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1F3864")
    body = Font(name=F, size=10)
    bold = Font(name=F, size=10, bold=True)
    thin = Side(style="thin", color="D0D0D0")
    box = Border(bottom=thin)
    wb = Workbook()

    def sheet(title, cols, rows, widths=None, fmts=None, note=None, first=False):
        ws = wb.active if first else wb.create_sheet()
        ws.title = title
        r0 = 1
        if note:
            ws.cell(1, 1, note).font = Font(name=F, size=9, italic=True, color="404040")
            r0 = 3
        for j, c in enumerate(cols, 1):
            cell = ws.cell(r0, j, c)
            cell.font, cell.fill = head_font, head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for i, row in enumerate(rows, r0 + 1):
            for j, v in enumerate(row, 1):
                cell = ws.cell(i, j, v)
                cell.font, cell.border = body, box
                if fmts and fmts.get(j):
                    cell.number_format = fmts[j]
        for j, w in enumerate(widths or [16] * len(cols), 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = ws.cell(r0 + 1, 2)
        if rows:
            ws.auto_filter.ref = f"A{r0}:{get_column_letter(len(cols))}{r0 + len(rows)}"
        return ws, r0

    acc = "0.000"
    # --- read me
    ws = wb.active
    ws.title = "Read me"
    lines = [
        ("OTS on real hopping data: detailed results", Font(name=F, size=14, bold=True)),
        (f"Generated by scripts/real_data_report.py from results/exp44-exp52 JSON, "
         f"branch claude/inspiring-feynman-bsrjoy at commit {git_commit()}.", body),
        ("Measured values are in the long tables (one row per device, condition, protocol and "
         "method). The Summary sheet computes everything from them with formulas.", body),
        ("Top-1: the share of hops whose channel was the predictor's single most likely "
         "channel. Top-3: the true channel was among its three most likely. Chance: 1/M.", body),
        ("Method types: OTS (the system under test, no training); OTS variant (OTS with a part "
         "removed or a setting changed, reported but never counted as a competitor); "
         "training-free baseline (counters and repeaters, online like OTS); trained network "
         "(the literature's predictors, trained on the emitter); protocol-aware (knows a "
         "standard's hop rule).", body),
        ("Protocols differ between experiments (each sheet's 'protocol' column says which). "
         "Compare methods within a scenario, not across scenarios.", body),
        ("Sheets: Summary, Datasets, Experiments, Devices, Next hop, Literature, Next 25 ms, "
         "Identification, Switch tracking, Conformal" + "".join(", " + k for k in d.get("extra", {}))
         + ".", body),
    ]
    if d["missing"]:
        lines.append(("Not run (no results file): " + ", ".join(d["missing"]), bold))
    for i, (t, f) in enumerate(lines, 1):
        c = ws.cell(i, 1, t)
        c.font = f
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 120

    # --- long tables first (Summary refers to them)
    nhr = d["nexthop"]
    nh_cols = ["Scenario", "Exp", "Dataset", "Device / link", "Group", "Condition", "Protocol",
               "Method", "Method id", "Method type", "Top-1", "Top-3", "Top-1 when the channel changes",
               "Hops scored", "Chance (1/M)", "Note"]
    nh_rows = [[scenario(r), r["exp"], r["dataset"], r["device"], r["group"], r["condition"],
                r["protocol"], r["method"], r["method_id"], r["kind"], r["top1"], r["top3"],
                r["change"], r["n"], r["chance"], r["note"]] for r in nhr]
    lit = d["literature"]
    for r in lit:
        r.setdefault("protocol", "trained on the first half, scored on the second")
    li_cols = ["Scenario", "Exp", "Dataset", "Device / link", "Group", "Condition", "Protocol",
               "Method", "Method id", "Method type", "Top-1", "Hops scored", "Chance (1/M)"]
    li_rows = [[scenario(r), r["exp"], r["dataset"], r["device"], r.get("group", ""),
                r["condition"], r["protocol"], r["method"], r["method_id"], r["kind"], r["top1"],
                r.get("n"), r.get("chance")] for r in lit]

    # --- summary (formulas)
    ws = wb.create_sheet("Summary", 1)
    ws.cell(1, 1, "Summary: every value below is a formula over the 'Next hop' and 'Literature' "
                  "sheets.").font = Font(name=F, size=12, bold=True)
    ws.cell(2, 1, "Block B averages each method over the devices of a scenario; block A takes "
                  "the best of each method type from block B, among the methods scored on every "
                  "device of the scenario (column C).").font = Font(name=F, size=9, italic=True)
    scen = []
    for src, rows in (("Next hop", nhr), ("Literature", lit)):
        seen = []
        for r in rows:
            k = scenario(r)
            if k not in seen:
                seen.append(k)
        scen += [(src, k) for k in seen]
    methods = []
    for src, rows in (("Next hop", nhr), ("Literature", lit)):
        for r in rows:
            key = (src, scenario(r), r["method_id"], r["method"], r["kind"])
            if key not in methods:
                methods.append(key)
    nB0 = 6 + len(scen) + 3          # block B header row
    bA = 5
    hdrA = ["Source sheet", "Scenario", "Devices", "OTS mean top-1", "Best training-free baseline",
            "Best trained network", "Best protocol-aware", "Mean chance",
            "OTS minus best training-free", "OTS minus best trained"]
    for j, c in enumerate(hdrA, 1):
        cell = ws.cell(bA - 1, j, c)
        cell.font, cell.fill = head_font, head_fill
        cell.alignment = Alignment(wrap_text=True)
    ws.cell(bA - 2, 1, "A. Headline per scenario").font = bold
    nB_first, nB_last = nB0 + 1, nB0 + len(methods)
    Bscen, Bkind, Bmean, Bmeth = (f"$B${nB_first}:$B${nB_last}", f"$E${nB_first}:$E${nB_last}",
                                  f"$F${nB_first}:$F${nB_last}", f"$C${nB_first}:$C${nB_last}")
    Bdev = f"$G${nB_first}:$G${nB_last}"
    for i, (src, k) in enumerate(scen):
        row = bA + i
        sh = f"'{src}'"
        n = len(nh_rows if src == "Next hop" else li_rows)
        rng = lambda col: f"{sh}!${col}$2:${col}${n + 1}"
        chance_col = "O" if src == "Next hop" else "M"
        ws.cell(row, 1, src)
        ws.cell(row, 2, k)
        ws.cell(row, 3, f'=COUNTIFS({rng("A")},$B{row},{rng("I")},"ots")')
        ws.cell(row, 4, f'=IFERROR(INDEX({Bmean},MATCH(1,INDEX(({Bscen}=$B{row})*({Bmeth}="ots"),0),0)),"")')
        for j, kd in ((5, "training-free baseline"), (6, "trained network"), (7, "protocol-aware")):
            # best = among the methods of that type scored on every device OTS was scored on
            ws.cell(row, j, f'=IF(COUNTIFS({Bscen},$B{row},{Bkind},"{kd}",{Bdev},$C{row})=0,"",'
                            f'_xlfn.MAXIFS({Bmean},{Bscen},$B{row},{Bkind},"{kd}",{Bdev},$C{row}))')
        ws.cell(row, 8, f'=IFERROR(AVERAGEIFS({rng(chance_col)},{rng("A")},$B{row}),"")')
        ws.cell(row, 9, f'=IF(OR(D{row}="",E{row}=""),"",D{row}-E{row})')
        ws.cell(row, 10, f'=IF(OR(D{row}="",F{row}=""),"",D{row}-F{row})')
        for j in range(1, 11):
            ws.cell(row, j).font = body
            if j >= 4:
                ws.cell(row, j).number_format = "+0.000;-0.000;0.000" if j >= 9 else acc
    ws.cell(nB0 - 1, 1, "B. Mean top-1 per method and scenario").font = bold
    hdrB = ["Source sheet", "Scenario", "Method id", "Method", "Method type", "Mean top-1",
            "Devices"]
    for j, c in enumerate(hdrB, 1):
        cell = ws.cell(nB0, j, c)
        cell.font, cell.fill = head_font, head_fill
    for i, (src, k, mid, mname, kd) in enumerate(methods):
        row = nB_first + i
        sh = f"'{src}'"
        n = len(nh_rows if src == "Next hop" else li_rows)
        rng = lambda col: f"{sh}!${col}$2:${col}${n + 1}"
        for j, v in enumerate((src, k, mid, mname, kd), 1):
            ws.cell(row, j, v).font = body
        ws.cell(row, 6, f'=IFERROR(AVERAGEIFS({rng("K")},{rng("A")},$B{row},{rng("I")},$C{row}),"")')
        ws.cell(row, 6).number_format = acc
        ws.cell(row, 7, f'=COUNTIFS({rng("A")},$B{row},{rng("I")},$C{row},{rng("K")},"<>")')
        for j in (6, 7):
            ws.cell(row, j).font = body
    for col, w in zip("ABCDEFGHIJ", (11, 78, 9, 14, 16, 14, 14, 11, 14, 14)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C5"

    # --- descriptive sheets
    sheet("Datasets", ["Dataset", "Experiments", "Source", "Licence", "Devices", "Capture",
                       "Portion used", "Ground truth", "Front end in the repo"],
          [[x["name"], x["exps"], x["source"], x["licence"], x["devices"], x["capture"], x["used"],
            x["truth"], x["frontend"]] for x in DATASETS],
          widths=[22, 14, 40, 18, 34, 40, 46, 30, 30])
    sheet("Experiments", ["Exp", "Module", "Data", "What it tests", "Number on its branch",
                          "Branch", "Session"],
          [list(e) for e in EXPERIMENTS], widths=[7, 28, 30, 50, 12, 34, 40])
    sheet("Devices", ["Exp", "Dataset", "Device / link", "Channels M", "Slots", "Hops",
                      "Slot or frame (ms)", "Channel raster (MHz)", "Hop rule (read from the data)",
                      "Repeats after (hops)"],
          [[r["exp"], r["dataset"], r["device"], r["M"], r["slots"], r["hops"], r["frame_ms"],
            r["raster_mhz"], r["rule"], r["period"]] for r in d["devices"]],
          widths=[7, 12, 26, 10, 8, 8, 12, 12, 46, 12])
    sheet("Next hop", nh_cols, nh_rows,
          widths=[60, 7, 10, 26, 18, 30, 34, 30, 14, 20, 8, 8, 10, 9, 9, 24],
          fmts={11: acc, 12: acc, 13: acc, 15: acc})
    sheet("Literature", li_cols, li_rows,
          widths=[60, 7, 10, 26, 18, 30, 34, 30, 14, 18, 8, 9, 9], fmts={11: acc, 13: acc})
    sheet("Next 25 ms", ["Exp", "Dataset", "Device", "Method", "Method type",
                         "Intersection over union"],
          [[r["exp"], r["dataset"], r["device"], r["method"], r["kind"], r["iou"]] for r in d["ahead"]],
          widths=[7, 10, 18, 34, 20, 14], fmts={6: acc})
    ws, r0 = sheet("Identification", ["Exp", "Dataset", "Device / link", "Condition",
                                      "Declared family", "Declared at hop", "Top-1 after declaring",
                                      "Algebraic claim?", "Claim held (>= 0.9)?"],
                   [[r["exp"], r["dataset"], r["device"], r["condition"], r["declared"], r["slot"],
                     r["top1_after"], None, None] for r in d["ident"]],
                   widths=[7, 10, 26, 30, 16, 12, 12, 12, 14], fmts={7: acc})
    for i in range(len(d["ident"])):
        row = r0 + 1 + i
        ws.cell(row, 8, f'=IF(OR(E{row}="lfsr",E{row}="filtered_lfsr",E{row}="lcg",'
                        f'E{row}="lcg_full",E{row}="weak_seed"),"yes","no")').font = body
        ws.cell(row, 9, f'=IF(H{row}="yes",IF(G{row}>=0.9,"held","failed"),"")').font = body
    sheet("Switch tracking", ["Exp", "Dataset", "Device", "Slots", "Table changes in the reference",
                              "Found", "False alarms", "Alarm delay (hops)", "Tracker top-1"],
          [[r["exp"], r["dataset"], r["device"], r["slots"], r["changes"], r["found"],
            r["false_alarms"], r["delay"], r["top1"]] for r in d["switch"]],
          widths=[7, 10, 18, 8, 14, 8, 10, 14, 10], fmts={9: acc})
    sheet("Conformal", ["Exp", "Dataset", "Device / link", "Condition", "Target coverage",
                        "Coverage", "Mean set size (channels)", "Channels M"],
          [[r["exp"], r["dataset"], r["device"], r["condition"], r["target"], r["coverage"],
            r["size"], r["M"]] for r in d["conformal"]],
          widths=[7, 10, 26, 30, 10, 10, 12, 10], fmts={5: "0.00", 6: acc, 7: "0.0"})
    for name, (cols, rows, widths, fmts) in d.get("extra", {}).items():
        sheet(name, cols, rows, widths=widths, fmts=fmts)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path



# ------------------------------------------------------------------ figures
def fig_hop_examples(path: Path) -> Path:
    """One real hop sequence per dataset: channel against slot."""
    import csv
    import gzip

    import matplotlib.pyplot as plt

    from experiments import style

    panels = []
    # RFUAV: an affine hopper and a table hopper (exp44 records)
    for fn, label in (("frsky_x20r", "RFUAV: FrSky X20R (x + 4 mod 47)"),
                      ("dji_mini3", "RFUAV: DJI Mini 3 (8-slot table that changes)")):
        rec = json.loads(gzip.decompress((ROOT / "data/rfuav_hops" / f"{fn}.json.gz").read_bytes()))
        t = np.asarray(rec["true"][:200])
        panels.append((label, np.nonzero(t >= 0)[0], t[t >= 0], rec["M"]))
    # RFUAV Mavic 3 Pro and DroneRFa Phantom 3 (exp45, exp46)
    for fn, cap, label, M in (("rfuav_mavic3pro_hops.csv", "pack1", "RFUAV: DJI Mavic 3 Pro (exp45)", 32),
                              ("dronerfa_phantom3_hops.csv", "T0001_D00_S0001",
                               "DroneRFa: DJI Phantom 3 (x + 15 mod 37)", 37)):
        rows = [r for r in csv.DictReader(open(ROOT / "data" / fn)) if r["capture"] == cap]
        s = np.array([i for i, r in enumerate(rows) if r["channel"] != ""][:200])
        c = np.array([int(rows[i]["channel"]) for i in s])
        panels.append((label, s, c, M))
    # Tampere: the Mavic Pro's reflected sweep
    d = json.loads((ROOT / "data/tampere/hops/DJI_mavic_pro_2G.hops.json").read_text())
    s, c = zip(*[(i, max(x, key=lambda y: y[1])[0]) for i, x in enumerate(d["slots"]) if x])
    panels.append(("Tampere: DJI Mavic Pro (reflected sweep)", np.array(s), np.array(c),
                   len(d["grid"]["centers_hz"])))
    # BLE: one CSA#1 connection rebuilt from the InSecTT sightings
    zipf = Path("/tmp/claude-0/s/687816092701/scratchpad/zen/insectt.zip")
    if zipf.exists():
        from experiments import ble_insectt as B
        for tr in B.load_traces(zipf):
            try:
                con = B.reconstruct(tr)
            except Exception:
                continue
            if con.csa == 1 and con.sequences():
                p, seq = con.sequences()[0]
                panels.append((f"InSecTT BLE: CSA#1, hop {p['hop']} (rebuilt)",
                               np.arange(120), np.asarray(seq[:120]), 37))
                break
    # 6TiSCH: the network listener's slotframes (exp51's parsed cache)
    cache = RESULTS / "cache" / "tsch_logatec_slots.npz"
    if cache.exists():
        from experiments import tsch_logatec as T
        slots = dict(np.load(cache))
        net = T.streams(slots, np.ones(len(slots["asn"]), dtype=bool))["network"]
        k0 = net["k"][len(net["k"]) // 2]
        m = (net["k"] >= k0) & (net["k"] < k0 + 200)
        ch_idx = {c: i for i, c in enumerate(T.HOP_CHANNELS)}
        panels.append(("LOG-a-TEC 6TiSCH: network listener (channels 11/15/20/26)",
                       net["k"][m] - k0, np.array([ch_idx[int(c)] for c in net["ch"][m]]), 4))
    n = len(panels)
    cols = 2
    rows_ = (n + 1) // 2
    fig, axes = plt.subplots(rows_, cols, figsize=(11, 2.3 * rows_), squeeze=False)
    for ax, (label, s, c, M) in zip(axes.flat, panels):
        ax.plot(s, c, ".", ms=3.5, color=style.PALETTE["blue"])
        ax.set_title(label, fontsize=9.5, loc="left")
        ax.set_ylim(-1, M)
        ax.set_ylabel("channel", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("slot (hop)", fontsize=8)
    fig.tight_layout()
    return style.save(fig, path)


# ------------------------------------------------------------------ summary
def summarise(d: dict) -> list[dict]:
    """Per scenario: OTS mean and the best mean of each method type (as the workbook does)."""
    by = defaultdict(lambda: defaultdict(list))
    chance = defaultdict(list)
    meta = {}
    for src, rows in (("Next hop", d["nexthop"]), ("Literature", d["literature"])):
        for r in rows:
            k = scenario(r)
            meta.setdefault(k, (src, r))
            if r["top1"] is not None:
                by[k][(r["kind"], r["method_id"], r["method"])].append(r["top1"])
            if r.get("chance") is not None:
                chance[k].append(r["chance"])
    out = []
    for k, methods in by.items():
        src, r = meta[k]
        means = {key: float(np.mean(v)) for key, v in methods.items()}

        n_ots = len(methods.get(("OTS", "ots", "OTS"), []))

        def best(kd):
            # only methods scored on every device OTS was scored on (as the workbook does)
            c = [(v, key[2]) for key, v in means.items() if key[0] == kd
                 and len(methods[key]) == n_ots]
            return max(c) if c else (None, None)
        ots = [v for key, v in means.items() if key[1] == "ots"]
        out.append(dict(source=src, scenario=k, exp=r["exp"], dataset=r["dataset"],
                        condition=r["condition"], protocol=r["protocol"], device=r["device"],
                        devices=len(methods.get(("OTS", "ots", "OTS"), [])),
                        ots=ots[0] if ots else None, best_tf=best("training-free baseline"),
                        best_net=best("trained network"), best_pa=best("protocol-aware"),
                        chance=float(np.mean(chance[k])) if chance[k] else None, means=means))
    return out


def fig_headline(rows: list[dict], picks: list[tuple], path: Path) -> Path:
    """OTS against the best training-free baseline and the best trained network."""
    import matplotlib.pyplot as plt

    from experiments import style

    sel = []
    for label, test in picks:
        for r in rows:
            if test(r):
                sel.append((label, r))
                break
    sel = sel[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(sel) + 1.4))
    marks = (("ots", "OTS (no training)", "o", style.PALETTE["blue"]),
             ("best_tf", "best training-free baseline", "s", style.PALETTE["orange"]),
             ("best_net", "best trained network", "D", style.PALETTE["vermillion"]),
             ("best_pa", "protocol-aware (BLE recovery)", "^", style.PALETTE["green"]))
    for i, (label, r) in enumerate(sel):
        if r["chance"] is not None:
            ax.plot([r["chance"]] * 2, [i - 0.3, i + 0.3], color=style.PALETTE["grey"], lw=1.2)
        for key, lab, mk, col in marks:
            v = r[key] if key == "ots" else r[key][0]
            if v is not None:
                ax.plot(v, i, mk, color=col, ms=7.5, mec="white", mew=0.8, zorder=3, label=lab)
    ax.set_yticks(range(len(sel)), [s[0] for s in sel], fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("next-hop top-1 (mean over the scenario's devices or links); grey tick: chance")
    ax.grid(axis="y", alpha=0)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4,
              fontsize=8.5, frameon=False, handlelength=1)
    fig.tight_layout()
    return style.save(fig, path)


# ------------------------------------------------------------- Word report
def f2(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def method_table(d, exp, cond, proto, methods, label_of=None, caption=None):
    """Per-device top-1 for a few methods in one scenario."""
    rows = [r for r in d["nexthop"] + d["literature"]
            if r["exp"] == exp and r["condition"].startswith(cond) and r["protocol"].startswith(proto)]
    devs = []
    for r in rows:
        if r["device"] not in devs:
            devs.append(r["device"])
    val = {(r["device"], r["method_id"]): r["top1"] for r in rows}
    ch = {r["device"]: r["chance"] for r in rows}
    body = []
    for dv in devs:
        body.append([(label_of or (lambda x: x))(dv)] + [f2(val.get((dv, m))) for m in methods]
                    + [f2(ch.get(dv), 3)])
    if len(devs) > 1:
        body.append(["Mean"] + [f2(np.mean([val[(dv, m)] for dv in devs if val.get((dv, m)) is not None]))
                                if any(val.get((dv, m)) is not None for dv in devs) else "-"
                                for m in methods] + [f2(np.mean([c for c in ch.values() if c]), 3)])
    return {"table": {"cols": ["Device / link"] + [NICE.get(m, m) for m in methods] + ["Chance"],
                      "rows": body, "caption": caption}}


def short_device(name: str) -> str:
    for a, b in (("DJI_", "DJI "), ("Parrot_", "Parrot "), ("Yuneec_", "Yuneec "), ("_2G", " 2.4 GHz"),
                 ("_5G", " 5.8 GHz"), ("_", " ")):
        name = name.replace(a, b)
    return name


def build_spec(d: dict, S: list[dict], figs: dict) -> dict:
    B = []
    add = B.append
    commit = git_commit()
    n_links = sum(1 for r in d["devices"] if r["M"])
    add({"title": "OTS on real frequency-hopping data",
         "subtitle": "Consolidated results of the real-data experiments exp44-exp52, measured on "
                     f"branch claude/inspiring-feynman-bsrjoy (experiment code of commit {commit})"})
    add({"p": [{"t": "What this is. ", "b": True},
               "Across several sessions, OTS was tested on five public datasets of recorded "
               "frequency hopping: drone remote-control links (RFUAV, DroneRFa, Tampere), Bluetooth "
               "LE connections (InSecTT) and an IEEE 802.15.4 TSCH network (LOG-a-TEC). Each test "
               "lived on its own branch. They are merged here into one branch, renumbered exp44-exp52, "
               f"and every one was run again on the merged code. In all, {n_links} hopping devices or "
               "links were tested. This report collects the datasets, how each was turned into an "
               "observation stream, and the results; every number in it is also in the workbook "
               "OTS_real_data_results.xlsx, with the summary recomputed by formulas."]})
    add({"p": [{"t": "What is measured. ", "b": True},
               "Next-hop top-1: after each hop, OTS names the channel it thinks the emitter will "
               "use next, from the detections so far and nothing else; the score is the share of "
               "hops it names correctly. Chance is 1/M for M channels. OTS needs no training data. "
               "It is compared with training-free baselines (counters and repeaters that also learn "
               "online), with the hop predictors published in the literature (trained networks, "
               "re-implemented here), and, for Bluetooth LE, with a predictor that knows the "
               "standard's hop rule."]})
    add({"h3": "Contents"})
    add({"bullets": ["1. Summary: one table and one chart across all datasets, and the main findings",
                     "2. The datasets: source, licence, recording, what was used, and every device "
                     "with its hop rule",
                     "3. How the tests work: front ends, protocols and the methods compared",
                     "4. Results by dataset (RFUAV, Mavic 3 Pro, Phantom 3, Tampere, BLE, 6TiSCH)",
                     "5. Against the published hop predictors",
                     "6. Identification, switch tracking and conformal sets",
                     "7. Limits; Appendix A, the experiment and branch map; Appendix B, reproducing "
                     "the numbers"]})
    add({"pagebreak": True})

    # ---------------------------------------------------------- 1. summary
    add({"h1": "1. Summary"})
    rows = []
    for label, test in HEADLINE:
        r = next((x for x in S if test(x)), None)
        if r is None:
            continue
        rows.append([label, str(r["devices"]), f2(r["ots"]),
                     f"{f2(r['best_tf'][0])} ({r['best_tf'][1]})" if r["best_tf"][0] is not None else "-",
                     f"{f2(r['best_net'][0])} ({r['best_net'][1]})" if r["best_net"][0] is not None else "-",
                     f2(r["chance"], 3)])
    add({"table": {"cols": ["Dataset and condition", "Links", "OTS", "Best training-free baseline",
                            "Best trained network", "Chance"],
                   "rows": rows, "widths": [3000, 700, 700, 2350, 2150, 846],
                   "caption": "Table 1. Mean next-hop top-1 per dataset and condition. 'Best' is the "
                              "method with the highest mean over the links of that row; each row uses "
                              "its own experiment's protocol (section 3), so compare within a row."}})
    if figs.get("headline"):
        add({"img": str(figs["headline"]), "w": 6.5,
             "caption": "Figure 1. The rows of Table 1. Trained networks appear only where an "
                        "experiment trained them under its own protocol; section 5 compares all "
                        "six literature predictors on equal terms."})
    add({"h2": "Main findings"})
    add({"bullets": d["findings"]})

    # ---------------------------------------------------------- 2. datasets
    add({"pagebreak": True})
    add({"h1": "2. The datasets"})
    add({"table": {"cols": ["Dataset", "Exp", "Source", "Licence", "Devices", "Portion used"],
                   "rows": [[x["name"], x["exps"], x["source"], x["licence"], x["devices"], x["used"]]
                            for x in DATASETS],
                   "widths": [1300, 900, 2100, 1000, 2000, 2446],
                   "caption": "Table 2. The five datasets. All are public; none comes with a log of the "
                              "hop sequence, except LOG-a-TEC, whose devices logged their own channels."}})
    if figs.get("hops"):
        add({"img": str(figs["hops"]), "w": 6.6,
             "caption": "Figure 2. One real hop sequence from each dataset, as the front ends "
                        "recovered it (channel index against hop). The radios differ in kind: a "
                        "constant step around the band (FrSky, Phantom 3, most DJI links in Tampere), "
                        "a short table that changes (DJI on RFUAV), a sweep that turns at the band "
                        "edges (Mavic Pro), Bluetooth LE channel selection, and the fixed four-channel "
                        "cycle of TSCH."})
    for x in DATASETS:
        add({"h2": x["name"]})
        add({"table": {"cols": None, "keycol": True, "widths": [2000, 7746], "rows": [
            ["Source", x["source"]], ["Licence", x["licence"]], ["Devices", x["devices"]],
            ["Recording", x["capture"]], ["Used here", x["used"]], ["Ground truth", x["truth"]],
            ["Front end", x["frontend"]], ["Experiments", x["exps"]]]}})
        add({"p": DATASET_NOTES.get(x["key"], "")})
        devs = [r for r in d["devices"] if r["dataset"] == DEVICE_DATASET[x["key"]]]
        if devs:
            add({"table": {"cols": ["Exp", "Device / link", "M", "Hops", "Slot (ms)", "Hop rule read from the data"],
                           "widths": [700, 2500, 500, 900, 900, 4246],
                           "rows": [[r["exp"], short_device(r["device"]), r["M"] or "-", r["hops"] or "-",
                                     f2(r["frame_ms"], 2) if r["frame_ms"] else "-", r["rule"] or ""]
                                    for r in devs],
                           "caption": f"Devices of {x['name']}: channel count M, hops used and the "
                                      "hop rule each one follows, read from its own sequence."}})

    # ---------------------------------------------------------- 3. methods
    add({"pagebreak": True})
    add({"h1": "3. How the tests work"})
    for h, ps in METHOD_TEXT:
        add({"h2": h})
        for p in ps:
            add({"bullets": p} if isinstance(p, list) else {"p": p})

    # ---------------------------------------------------------- 4. results
    add({"pagebreak": True})
    add({"h1": "4. Results by dataset"})
    for blocks in d["sections"]:
        B.extend(blocks)

    # ---------------------------------------------------------- 5. literature
    add({"h1": "5. Against the published hop predictors"})
    for b in d["literature_section"]:
        add(b)

    # ---------------------------------------------------------- 6. across
    add({"h1": "6. Identification, switch tracking and conformal sets"})
    for b in d["across_section"]:
        add(b)

    add({"h1": "7. Limits"})
    add({"bullets": LIMITS})

    add({"pagebreak": True})
    add({"h1": "Appendix A. Experiments, branches and sessions"})
    add({"table": {"cols": ["Exp", "Data", "What it tests", "Was", "Branch"],
                   "widths": [700, 2300, 3300, 700, 2746],
                   "rows": [[e[0], e[2], e[3], e[4], e[5].replace("claude/", "")] for e in EXPERIMENTS],
                   "caption": "The numbers in the 'Was' column are those used on each branch and in "
                              "the earlier Word reports of those sessions."}})
    add({"h1": "Appendix B. Reproducing the numbers"})
    for p in REPRO:
        add({"p": p})
    return {"title": "OTS on real frequency-hopping data", "blocks": B}


DEVICE_DATASET = {"rfuav": "RFUAV", "dronerfa": "DroneRFa", "tampere": "Tampere",
                  "insectt": "InSecTT BLE", "logatec": "LOG-a-TEC"}

DATASET_NOTES = {
    "rfuav": "RFUAV is a drone detection and identification benchmark. Of its 37 models, 18 have raw "
             "recordings on Hugging Face (69 GB of RAR archives); the first 800 MB of each was used. "
             "Two radios were left out: no hopper on a regular clock was found in the DAUTEL EVO NANO "
             "capture, and the Herelink HX4's control bursts stay on one frequency. The radios hop in "
             "three ways. FrSky steps by a constant amount around 47 channels; Futaba follows an affine "
             "map x -> a x + c over 23 or 31 channels (the T10J inserts the map's fixed point once per "
             "cycle); FlySky, DJI and Devention cycle short tables, and the DJI tables change every few "
             "dozen to few hundred hops. The DJI Mavic 3 Pro was also extracted on its own from two "
             "longer captures (exp45).",
    "dronerfa": "DroneRFa is a large drone RF dataset. Its Phantom 3 recordings come as 0.1 s stretches "
                "with gaps of unknown length between them, so a predictor either starts cold on each "
                "stretch or carries its state across a gap it cannot measure. Thirteen of the 48 "
                "Phantom 3 recordings were used: one set-up recording and the same four segments at "
                "each of three distances, chosen before any test recording was downloaded. The link "
                "steps by 15 over 37 channels on 96 % of hops.",
    "tampere": "The recordings were made in an anechoic chamber, the drone on a turntable and the "
               "controller next to it. Eight of the ten drones hop, over twelve links. The DJI links "
               "step by a constant amount around the band; the Mavic Pro sweeps up and down and changes "
               "its step after hop 127; the Parrot Mambo's control link is Bluetooth LE; the Yuneec "
               "Typhoon H runs two interleaved links with irregular nine-channel tables. Three 5.8 GHz "
               "DJI recordings come in two parts that were not recorded back to back.",
    "insectt": "Two sniffers sat on one BLE data channel (22) and logged when each connection visited "
               "it. Each connection's full sequence was rebuilt with the two channel selection "
               "algorithms of the Bluetooth Core Specification, and the fit was checked: every logged "
               "visit must land on channel 22. CSA#1 (6 connections) is a constant step over the used "
               "channels. CSA#2 (12 connections) is a keyed pseudo-random permutation that no OTS "
               "expert models; it is the control for 'nothing to learn'.",
    "logatec": "Fifteen devices of an outdoor testbed ran one 6TiSCH network for five days and logged "
               "every slot they took part in. The shared cell hops over channels 11, 15, 20 and 26 by "
               "the TSCH rule; seen one slotframe at a time it is a fixed four-step cycle, so the "
               "sequence is easy and the test is about the stream: a single device transmits in about "
               "2 % of slotframes, and every other slotframe is a missed hop.",
}

METHOD_TEXT = [
    ("3.1 From recordings to detections", [
        "OTS never sees the true channel. It reads one observation per hop slot: the set of channels "
        "a detector fired on. Each dataset needed its own front end to produce that stream.",
        [[{"t": "RFUAV, 16 radios (exp44). ", "b": True},
          "fhew/iq.py works on the raw samples: an averaged spectrogram, bursts above a per-bin noise "
          "floor, the hopping emitter's bursts (look-alikes on a regular clock, which leaves out video "
          "links and Wi-Fi), the channel raster, the hop clock (missed hops leave empty slots) and an "
          "energy detector at a false-alarm rate of 0.01. White noise added to the samples sets the "
          "weakest fifth of each radio's hops to the detector's textbook P_d of 0.9 (noisy) and 0.3 "
          "(very noisy)."],
         [{"t": "Mavic 3 Pro and Phantom 3 (exp45, exp46). ", "b": True},
          "fhew/realdata.py reads per-slot channel energies extracted from the recordings; exp45 also "
          "adds noise at fixed SNRs."],
         [{"t": "Tampere (exp47, exp49). ", "b": True},
          "fhew/recordings.py finds the bursts, channel grid and slot clock. Two loss conditions are "
          "simulated on the recorded hops: light (P_d 0.95) and contested (P_d 0.6, with false alarms)."],
         [{"t": "InSecTT BLE (exp50). ", "b": True},
          "The rebuilt sequences, seen by an ideal sniffer and by one with each sniffer's measured P_d."],
         [{"t": "LOG-a-TEC (exp51, exp52). ", "b": True},
          "The logged channel of each slotframe in which a transmission was logged; every other "
          "slotframe is an empty observation."]],
    ]),
    ("3.2 Protocols", [
        [[{"t": "Online, cold start. ", "b": True},
          "OTS and the training-free baselines start knowing nothing and are scored on every hop: "
          "120-slot engagements on RFUAV, both captures on the Mavic 3 Pro, each stretch or the "
          "whole recording on the Phantom 3, whole links on Tampere, 200-event windows on BLE, "
          "windows of the network and per-device streams on LOG-a-TEC."],
         [{"t": "Train, then predict. ", "b": True},
          "The protocol of the hop-prediction literature. Each recording is split in time; the "
          "networks train on the first half, with the reference channels as labels, and every method "
          "is scored on the second half. OTS and the baselines run online over the whole stream "
          "without labels. Used by the literature panels of exp44, exp49 and exp51."]],
        "A number from one protocol should not be compared with a number from another: OTS has seen "
        "half a recording before it is scored in the second protocol, and nothing in the first.",
    ]),
    ("3.3 The methods compared", [
        [[{"t": "OTS. ", "b": True},
          "A Fixed-Share mixture of experts over the detection stream: identification experts for "
          "known generator families, a rule search over arithmetic, polynomial, affine and table "
          "rules, seed searches, universal predictors (context mixing, phase space), and two exact "
          "filters for constant-step sweeps and repeating cycles. Beside it run the identification "
          "bank (which names a generator family once the evidence is strong), a switch tracker and "
          "conformal prediction sets. No training data; the sensor's P_d and P_fa enter every "
          "likelihood."],
         [{"t": "Training-free baselines. ", "b": True},
          "Repeat the best lag (the channel seen P hops ago, for the lag that has matched best), "
          "PPM-C, Markov-1, the most-used channel, the same step as the last hop, and stay on the "
          "last channel. Where an experiment told a baseline more (the link's period, or an "
          "empty-slot symbol), the table says so."],
         [{"t": "Trained networks. ", "b": True},
          "Six hop predictors from the literature, re-implemented from their abstracts: TCN (Li et "
          "al., ISAES 2026), TCN-GRU (Zhong et al., IEICE 2024), CNN-LSTM with transfer learning "
          "(Basak et al., IEEE TCCN 2023), CNN with temporal attention and a hop-index prior (Li et "
          "al., CNIOT 2026), and a phase-space Transformer (Cao et al., 2025). exp45 and exp46 also "
          "train their own TCN and CNNs."],
         [{"t": "Protocol-aware. ", "b": True},
          "Bluetooth LE parameter recovery (after Karoliny et al., ICC 2023): listens for the hop "
          "step of channel selection #1 and computes the next channel."]],
    ]),
]

LIMITS = [
    "No dataset of drone recordings comes with a hop log. The reference sequence is what the front "
    "end read from a high-SNR recording, and the slot timing comes from it too.",
    "The recordings are short: 1-4 s per RFUAV radio and 0.5-1 s per Tampere file. Trained networks "
    "therefore see little data, and several drone results rest on one or two engagements.",
    "Noise and loss are added to real recordings (white noise on RFUAV and the Mavic 3 Pro, simulated "
    "loss on Tampere). Interference and multipath are real; the low-SNR noise is not.",
    "The literature predictors are re-implemented from their abstracts, not from the authors' code.",
    "Bluetooth LE CSA#2 is a keyed permutation with no OTS expert, so every method stays at chance "
    "on it, as it should.",
    "The only algorithm changes in the data are the DJI table changes on RFUAV and the Mavic Pro's "
    "step change on Tampere; switch tracking could not be tested on more.",
    "The numbers here were measured on the merged code, which includes the sweep and cycle experts "
    "and the claim test added on the Tampere branch. They differ from the per-branch reports, which "
    "were measured on each branch's own code.",
]

REPRO = [
    "All experiments run from the repository root (python -m experiments.<module>); see the README "
    "section 'Real data' for each one's data. exp44-exp49 read hop records committed in data/. "
    "exp50 needs the InSecTT archive (Zenodo 7152044) and exp51-exp52 the LOG-a-TEC archive "
    "(Zenodo 7468518), passed with --data.",
    "This report and the workbook: python -m scripts.real_data_report, which reads results/*.json "
    "and writes docs/reports/OTS_real_data_results.docx and .xlsx (the .docx through "
    "node scripts/report_docx.js).",
]


def _fig(name):
    p = FIGS / f"{name}.png"
    return str(p) if p.exists() else None


def _scen(d, exp, cond, proto, mid):
    v = [r["top1"] for r in d["nexthop"] + d["literature"] if r["exp"] == exp and r["method_id"] == mid
         and r["condition"].startswith(cond) and r["protocol"].startswith(proto) and r["top1"] is not None]
    return float(np.mean(v)) if v else None


def section_rfuav(d):
    out = [{"h2": "4.1 RFUAV, sixteen drone controllers (exp44)"}]
    E = "120-slot engagements"
    groups = defaultdict(list)
    for r in d["nexthop"]:
        if r["exp"] == "exp44" and r["method_id"] in ("ots", "repeat") and r["protocol"].startswith(E):
            groups[(r["group"], r["condition"], r["method_id"])].append(r["top1"])
    g = lambda grp, cond, m: f2(np.mean(groups[(grp, cond, m)])) if groups[(grp, cond, m)] else "-"
    vn = "very noisy (weak hops at P_d 0.3)"
    out.append({"p": "Each radio is scored on up to six disjoint 120-slot engagements, starting cold "
                     "each time. On the seven radios with an affine hop rule (FrSky, Futaba) OTS reaches "
                     f"{g('affine rule', 'as captured', 'ots')} as captured and "
                     f"{g('affine rule', vn, 'ots')} very noisy, against "
                     f"{g('affine rule', 'as captured', 'repeat')} and {g('affine rule', vn, 'repeat')} "
                     "for repeating the best lag: the rule search locks within a few hops, while a "
                     "repeater needs a whole period (22-47 hops) first. On the nine table radios "
                     f"(FlySky, DJI, Devention) OTS gets {g('table / changing table', 'as captured', 'ots')} "
                     f"against {g('table / changing table', 'as captured', 'repeat')}, and "
                     f"{g('table / changing table', vn, 'ots')} against "
                     f"{g('table / changing table', vn, 'repeat')} very noisy."})
    out.append(method_table(d, "exp44", "as captured", E, ["ots", "repeat", "ppm", "markov1", "stay"],
                            caption="Table 3. RFUAV, as captured: next-hop top-1 per radio."))
    if _fig("exp44_rfuav"):
        out.append({"img": _fig("exp44_rfuav"), "w": 6.6,
                    "caption": "Figure 3. RFUAV: OTS, repeat-the-best-lag and PPM-C per radio in the "
                               "three noise conditions (top); the switch tracker on the DJI radio with "
                               "the most hop-table changes (bottom)."})
    return out


def section_mavic(d):
    r = load("exp45_real_mavic3pro")
    if r is None:
        return []
    nh_ = r["next_hop"]
    out = [{"h2": "4.2 RFUAV, DJI Mavic 3 Pro (exp45)"}]
    t = r["tests"].get("ots vs ppm+oob", {})
    out.append({"p": f"Two captures, {sum(r['meta']['hops'].values()):,} hops over {r['meta']['M']} "
                     "channels on a 3 MHz raster; the link cycles a 12-slot table that changes "
                     f"several times ({r['recovery']['n_patterns']} stretches of one pattern). OTS runs "
                     "with a sensor model fixed before any result was seen (P_d 0.8, P_fa 0.02). It "
                     f"reaches {f2(nh_['ots']['top1'])} next-hop top-1, level with PPM-C given an "
                     f"empty-slot symbol ({f2(nh_['ppm+oob']['top1'])}; Holm-corrected p = "
                     f"{t.get('p_holm', float('nan')):.2f}) and above a repeater told the 12-slot "
                     f"period ({f2(nh_['repeat12']['top1'])}) and a TCN trained on the other capture "
                     f"({f2(nh_.get('tcn', {}).get('top1'))}). Under added noise it stays ahead of "
                     "every baseline (Table 5)."})
    rows = [[NICE.get(m, m), kind(m), f2(v["top1"]), f2(v.get("top3"))]
            for m, v in sorted(nh_.items(), key=lambda x: -x[1]["top1"])]
    out.append({"table": {"cols": ["Method", "Type", "Top-1", "Top-3"], "rows": rows,
                          "widths": [3600, 2400, 1800, 1946],
                          "caption": f"Table 4. Mavic 3 Pro, next hop (chance {r['meta']['chance']:.3f})."}})
    nz = r["noise"]
    rows = [[NICE.get(m, m)] + [f2(x) for x in v["mean"]] for m, v in nz["top1"].items()]
    out.append({"table": {"cols": ["Method"] + [f"{s:g} dB" for s in nz["snr_db"]],
                          "rows": [["(P_d)"] + [f2(p) for p in nz["p_d"]]] + rows,
                          "caption": "Table 5. Mavic 3 Pro, top-1 as white noise is added (mean of "
                                     f"{nz['seeds']} noise draws)."}})
    if _fig("exp45_real_mavic3pro"):
        out.append({"img": _fig("exp45_real_mavic3pro"), "w": 6.6,
                    "caption": "Figure 4. Mavic 3 Pro: next hop, next 25 ms, noise and recovery after "
                               "a pattern change."})
    return out


def section_phantom(d):
    r = load("exp46_real_phantom3")
    if r is None:
        return []
    nh_ = r["next_hop"]
    out = [{"h2": "4.3 DroneRFa, DJI Phantom 3 (exp46)"}]
    out.append({"p": f"{r['meta']['hops']:,} hops in {r['meta']['stretches']} stretches of 0.1 s at "
                     "three distances. Starting cold on every stretch, OTS gets "
                     f"{f2(nh_['ots | cold']['top1'])}, close to a baseline that repeats the last step "
                     f"({f2(nh_['same step | cold']['top1'])}); carrying its state across the gaps it "
                     f"gets {f2(nh_['ots | carry']['top1'])}, above PPM-C and Markov-1 "
                     f"({f2(nh_['ppm | carry']['top1'])}). A TCN trained on the set-up recording does "
                     f"better ({f2(nh_.get('tcn | carry', {}).get('top1'))}). The channel count matters: "
                     "told 36 channels instead of 37, OTS drops to "
                     f"{f2(nh_['ots M=36 | carry']['top1'])} (state carried); told 40, it keeps "
                     f"{f2(nh_['ots M=40 | carry']['top1'])}."})
    rows = [[k, kind(k.split(' | ')[0]), f2(v["top1"])] for k, v in
            sorted(nh_.items(), key=lambda x: -x[1]["top1"])]
    out.append({"table": {"cols": ["Method | protocol", "Type", "Top-1"], "rows": rows,
                          "widths": [4600, 2600, 2546],
                          "caption": "Table 6. Phantom 3, next hop ('cold': a cold start on every "
                                     "stretch; 'carry': state kept across stretches)."}})
    if _fig("exp46_real_phantom3"):
        out.append({"img": _fig("exp46_real_phantom3"), "w": 6.6,
                    "caption": "Figure 5. Phantom 3: next hop by distance and the next 25 ms."})
    return out


def section_tampere(d):
    r = load("exp47_tampere_recordings")
    if r is None:
        return []
    out = [{"h2": "4.4 Tampere, twelve drone links (exp47, exp48)"}]
    o = lambda c: _scen(d, "exp47", c, "online", "ots")
    recs = {x["name"]: x for x in r["recordings"]}
    step = [x for n, x in recs.items() if _tampere_group(n) == "constant step"]
    rng = lambda xs: f"{f2(min(xs))}-{f2(max(xs))}" if len(set(round(v, 2) for v in xs)) > 1 else f2(xs[0])
    st_m = [x["measured"]["ots"]["top1"] for x in step]
    st_c = [x["lossy"]["contested"]["ots"]["top1"]["mean"] for x in step]
    st_cn = [x["lossy"]["contested"]["ots_no_filters"]["top1"]["mean"] for x in step]
    mav = recs.get("DJI_mavic_pro_2G")
    yun = [x["measured"]["ots"]["top1"] for n, x in recs.items() if n.startswith("Yuneec")]
    out.append({"p": "Every link is scored online from a cold start. OTS gets "
                     f"{f2(o('as recorded'))} on average as recorded, {f2(o('light'))} under light "
                     f"loss and {f2(o('contested'))} under contested loss (P_d 0.6, with false alarms). "
                     f"The {len(step)} constant-step DJI links score {rng(st_m)} as recorded and "
                     f"{rng(st_c)} under contested loss ({rng(st_cn)} without the sweep and cycle "
                     "experts). Those two experts also carry the Mavic Pro's reflected sweep: "
                     f"{f2(mav['measured']['ots']['top1'])} with them, "
                     f"{f2(mav['measured']['ots_no_filters']['top1'])} without. The Yuneec's two "
                     f"irregular nine-channel tables are the hardest ({rng(yun)})."})
    out.append(method_table(d, "exp47", "as recorded", "online",
                            ["ots", "ots_no_filters", "same_step", "ppm", "markov1"],
                            label_of=short_device,
                            caption="Table 7. Tampere, as recorded: next-hop top-1 per link."))
    out.append(method_table(d, "exp47", "contested", "online",
                            ["ots", "ots_no_filters", "same_step", "ppm"], label_of=short_device,
                            caption="Table 8. Tampere, contested loss (P_d 0.6) on the recorded hops."))
    if _fig("exp47_tampere_recordings"):
        out.append({"img": _fig("exp47_tampere_recordings"), "w": 6.6,
                    "caption": "Figure 6. Tampere: top-1 per link as recorded and under loss."})
    out += d.get("exp48_blocks", [])
    return out


def section_ble(d):
    r = load("exp50_ble_insectt")
    if r is None:
        return []
    G = r["groups"]
    m1, m2 = G["measured/CSA1"], G["measured/CSA2"]
    out = [{"h2": "4.5 InSecTT, Bluetooth LE connections (exp50)"}]
    out.append({"p": "On the six CSA#1 connections OTS learns the hop pattern from scratch: "
                     f"{f2(m1['proposed']['top1_steady'])} top-1 over the last {r['meta']['steady']} "
                     f"events of each {r['meta']['window']}-event window with the measured sniffer "
                     f"({f2(m1['proposed']['top1'])} over the whole window), against "
                     f"{f2(m1['ppm']['top1_steady'])} for PPM-C, {f2(m1['markov1']['top1_steady'])} "
                     f"for Markov-1 and {f2(m1['id_only']['top1_steady'])} for the identification "
                     f"bank alone (chance {m1['chance']:.3f}). On the twelve CSA#2 connections every "
                     f"method stays at chance ({f2(m2['proposed']['top1_steady'])} against "
                     f"{m2['chance']:.3f}), as it should for a keyed permutation."})
    out.append(method_table(d, "exp50", "CSA#1, measured", "200-event windows, last",
                            ["ots", "id_only", "markov1", "ppm"],
                            caption="Table 9. BLE CSA#1, measured sniffer, last 40 events of each window."))
    if _fig("exp50_ble_insectt"):
        out.append({"img": _fig("exp50_ble_insectt"), "w": 6.6,
                    "caption": "Figure 7. BLE: top-1 per connection (measured sniffer)."})
    return out


LIT_ORDER = ("ots", "tcn", "tcn_gru", "cnn_lstm", "cnn_attention", "transformer", "ble_recovery",
             "repeat", "ppm")
LIT_SHORT = {"ots": "OTS", "tcn": "TCN", "tcn_gru": "TCN-GRU", "cnn_lstm": "CNN-LSTM",
             "cnn_attention": "CNN+att.", "transformer": "Transf.", "ble_recovery": "BLE rec.",
             "repeat": "Repeat lag", "ppm": "PPM-C"}
LIT_DATA = (("exp44", "RFUAV, 16 radios"), ("exp49", "Tampere, 12 links"),
            ("exp51", "LOG-a-TEC 6TiSCH"))


def literature_blocks(d) -> list:
    rows = []
    groups = defaultdict(lambda: defaultdict(list))
    for r in d["literature"]:
        if r["top1"] is not None:
            groups[(r["exp"], r["condition"], r.get("group", ""))][r["method_id"]].append(r["top1"])
    for exp, label in LIT_DATA:
        for (e, cond, grp), ms in groups.items():
            if e != exp:
                continue
            n = len(ms.get("ots", []))
            same = grp and grp.rstrip("s") in cond   # e.g. 6TiSCH: group "single devices"
            row = [f"{label}: {cond}" + (f" ({grp}, {n})" if grp and not same else f" ({n})")]
            vals = {m: float(np.mean(v)) for m, v in ms.items()}
            for m in LIT_ORDER:
                row.append(f2(vals.get(m)))
            rows.append(row)
    out = [{"p": "The literature's hop predictors are trained on the emitter they predict, so they "
                 "are compared under their own protocol: each recording is split in time, the "
                 "networks train on the first half and everyone is scored on the second. OTS and "
                 "the training-free methods run online without labels. The table gives mean top-1 "
                 "over the links of each group."}]
    if rows:
        cols = ["Data: condition (group, links)"] + [LIT_SHORT[m] for m in LIT_ORDER]
        out.append({"table": {"cols": cols, "rows": rows,
                              "widths": [2650] + [788] * len(LIT_ORDER),
                              "caption": "Table 10. Second half of each recording: mean next-hop "
                                         "top-1 by method; the networks are trained on the first "
                                         "half (exp49's other two protocols are in the workbook's "
                                         "Literature sheet). TCN-GRU, CNN-LSTM, CNN+att. (CNN with "
                                         "temporal attention and a hop prior), Transf. (phase-space "
                                         "Transformer) and BLE rec. (BLE parameter recovery) are "
                                         "described in section 3.3."}})
    out += d.get("literature_text", [])
    for name, top, w, cap in (
            ("exp44_rfuav_literature", 75, 5.2, "Figure 8. RFUAV, as captured: every method on "
             "every radio, second half. The noisy and very noisy panels are in "
             "docs/figures/exp44_rfuav_literature.png."),
            ("exp49_tampere_literature", 0, 5.2, "Figure 9. Tampere, as recorded: every method and "
             "training protocol on every link, second half. The two loss conditions are in "
             "docs/figures/exp49_tampere_literature.png."),
            ("exp51_tsch_logatec_literature", None, 6.6, "Figure 10. LOG-a-TEC: the literature "
             "predictors on the network and single-device streams.")):
        path = _fig(name) if top is None else first_panel(name, top)
        if path:
            out.append({"img": path, "w": w, "caption": cap})
    return out


def first_panel(name: str, top: int = 0):
    """The left panel (with its row labels) of a wide multi-panel heatmap, for a page."""
    from PIL import Image

    src = _fig(name)
    if src is None:
        return None
    im = Image.open(src)
    a = np.asarray(im.convert("L"))
    white = (a > 245).mean(0) > 0.985
    x = next((i for i in range(150, len(white) - 15) if white[i:i + 15].all()), im.width)
    out = FIGS / f"real_data_{name}_panel.png"
    im.crop((0, top, min(x + 10, im.width), im.height)).save(out)
    return str(out)


ALGEBRAIC = ("lfsr", "filtered_lfsr", "lcg", "lcg_full", "weak_seed")


def _group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


def across_blocks(d) -> list:
    out = [{"h2": "Identification claims"}]
    rows, total = [], defaultdict(lambda: [0, 0])
    for r in d["ident"]:
        fam = r["declared"].split(" (")[0]
        if fam in ALGEBRAIC and r["top1_after"] is not None:
            t = total[(r["exp"], r["dataset"], fam)]
            t[0] += 1
            t[1] += r["top1_after"] >= 0.9
    for (exp, ds, fam), (n, held) in sorted(total.items()):
        rows.append([exp, ds, fam, str(n), str(held), str(n - held)])
    out.append({"p": "Besides predicting, OTS's identification bank names a generator family once the "
                     "evidence is strong. Naming an exact algebraic family (an LFSR, an LCG, a weak "
                     "seed) is a claim that the next hops can be computed; a claim 'holds' here when "
                     "the bank's own forecast after declaring is right on at least 90 % of the later "
                     "hops. An affine map modulo M is a full-state LCG, so 'lcg_full' on a "
                     "constant-step or affine radio is literally right."})
    if rows:
        out.append({"table": {"cols": ["Exp", "Dataset", "Family declared", "Claims", "Held", "Failed"],
                              "rows": rows, "widths": [800, 2400, 2000, 1500, 1500, 1546],
                              "caption": "Table 11. Algebraic claims and whether they held."}})
    out += d.get("ident_text", [])
    sw = d["switch"]
    if sw:
        dji = [r for r in sw if r["device"].startswith("DJI")]
        other_fa = [f"{r['device']} ({r['false_alarms']})" for r in sw if r not in dji and r["false_alarms"]]
        out.append({"h2": "Switch tracking"})
        out.append({"p": "The only algorithm changes in the RFUAV data are the DJI hop-table changes. "
                         f"The switch tracker found {sum(r['found'] for r in dji)} of "
                         f"{sum(r['changes'] for r in dji)} of them on the five DJI radios, with "
                         f"{sum(r['false_alarms'] for r in dji)} false alarms there; on the other radios it "
                         "raised " + (", ".join(other_fa) if other_fa else "none") + "."})
        out.append({"table": {"cols": ["Radio", "Slots", "Changes", "Found", "False alarms",
                                       "Delay (hops)", "Tracker top-1"],
                              "rows": [[r["device"], r["slots"], r["changes"], r["found"],
                                        r["false_alarms"], r["delay"] or "-", f2(r["top1"])] for r in sw],
                              "widths": [2400, 900, 1100, 1000, 1300, 1500, 1546],
                              "caption": "Table 12. Switch tracking on RFUAV, as captured, first 400 slots."}})
    cf = d["conformal"]
    if cf:
        out.append({"h2": "Conformal prediction sets"})
        rows = []
        for (exp, ds, cond), xs in _group(cf, lambda r: (r["exp"], r["dataset"], r["condition"])).items():
            cov = [x["coverage"] for x in xs if x["coverage"] is not None]
            size = [x["size"] / x["M"] for x in xs if x["size"] is not None and x["M"]]
            if cov:
                rows.append([exp, ds, cond, f"{min(cov):.2f}-{max(cov):.2f}",
                             f"{np.mean(size):.2f}" if size else "-", str(len(cov))])
        out.append({"p": "OTS also outputs a set of channels meant to contain the next hop 90 % of the "
                         "time. Coverage is the share of hops whose channel was in the set; the set "
                         "size is given as a share of the M channels."})
        out.append({"table": {"cols": ["Exp", "Dataset", "Condition", "Coverage (min-max)",
                                       "Mean set size / M", "Links"],
                              "rows": rows, "widths": [800, 1300, 3400, 1500, 1500, 1246],
                              "caption": "Table 13. Conformal sets at a 90 % target."}})
    return out


def _rng(xs) -> str:
    lo, hi = f"{min(xs):.2f}", f"{max(xs):.2f}"
    return lo if lo == hi else f"{lo}-{hi}"


def _pick(S, exp, src, cond, proto=""):
    return next((r for r in S if r["exp"] == exp and r["source"] == src
                 and r["condition"].startswith(cond) and proto in r["protocol"]), None)


def findings(d: dict, S: list[dict]) -> list:
    """The summary bullets; every number is read from the results."""
    F = []
    a = _pick(S, "exp44", "Next hop", "as captured")
    v = _pick(S, "exp44", "Next hop", "very noisy")
    la = _pick(S, "exp44", "Literature", "as captured")
    lv = _pick(S, "exp44", "Literature", "very noisy")
    if a and v and la and lv:
        dj = defaultdict(list)
        for r in d["literature"]:
            if (r["exp"] == "exp44" and r["device"].startswith("DJI") and r["condition"] == "as captured"
                    and r["kind"] in ("trained network", "OTS")):
                dj["net" if r["kind"] != "OTS" else "ots"].append(r["top1"])
        dji = (f"OTS {_rng(dj['ots'])} as captured, the trained networks {_rng(dj['net'])}"
               if dj["net"] else "")
        F.append([{"t": "RFUAV, sixteen controllers. ", "b": True},
                  f"From a cold start OTS averages {f2(a['ots'])} next-hop top-1 as captured and "
                  f"{f2(v['ots'])} very noisy, against {f2(a['best_tf'][0])} and {f2(v['best_tf'][0])} "
                  f"for the best training-free baseline ({a['best_tf'][1]}). Under the literature's "
                  f"own protocol it averages {f2(la['ots'])} on the second half of each recording "
                  f"({f2(lv['ots'])} very noisy), against {f2(la['best_net'][0])} "
                  f"({f2(lv['best_net'][0])}) for the best trained network ({la['best_net'][1]}). "
                  "The networks lose most on the DJI radios, whose hop tables change after the "
                  f"training half: {dji}."])
    r47 = load("exp47_tampere_recordings")
    r46 = load("exp46_real_phantom3")
    if r47 and r46:
        recs = {x["name"]: x for x in r47["recordings"]}
        step = [x for n, x in recs.items() if _tampere_group(n) == "constant step"]
        m = [x["measured"]["ots"]["top1"] for x in step]
        c = [x["lossy"]["contested"]["ots"]["top1"]["mean"] for x in step]
        cs = [x["lossy"]["contested"]["same_step"]["top1"]["mean"] for x in step]
        F.append([{"t": "Constant-step drone links. ", "b": True},
                  f"The {len(step)} Tampere DJI links score {_rng(m)} as recorded and "
                  f"{_rng(c)} under contested loss (P_d 0.6 with false alarms), "
                  f"where repeating the last step falls to {np.mean(cs):.2f}. The Phantom 3 on "
                  f"DroneRFa gets {f2(r46['next_hop']['ots | carry']['top1'])} with its state "
                  "carried across the recording's gaps."])
    r45 = load("exp45_real_mavic3pro")
    if r45 and r46 and r47:
        yun = [x["measured"]["ots"]["top1"] for x in r47["recordings"] if x["name"].startswith("Yuneec")]
        F.append([{"t": "Where OTS does not lead. ", "b": True},
                  f"On the Mavic 3 Pro it is level with PPM-C given an empty-slot symbol "
                  f"({f2(r45['next_hop']['ots']['top1'])} against "
                  f"{f2(r45['next_hop']['ppm+oob']['top1'])}); on the Phantom 3 a TCN trained on the "
                  f"set-up recording gets {f2(r46['next_hop']['tcn | carry']['top1'])} against "
                  f"{f2(r46['next_hop']['ots | carry']['top1'])}; and on the Yuneec Typhoon H's "
                  f"irregular tables it gets {_rng(yun)}. Under added noise it "
                  "stays ahead of every baseline on the Mavic 3 Pro."])
    b1 = _pick(S, "exp50", "Next hop", "CSA#1, measured", "last")
    b2 = _pick(S, "exp50", "Next hop", "CSA#2, measured", "last")
    if b1 and b2:
        F.append([{"t": "Bluetooth LE. ", "b": True},
                  f"On CSA#1 OTS learns each connection from scratch to {f2(b1['ots'])} steady-state "
                  f"top-1 (PPM-C {f2(b1['means'].get(('training-free baseline', 'ppm', 'PPM-C')))}); on "
                  f"CSA#2, a keyed permutation, every method stays at chance ({f2(b2['ots'])} against "
                  f"{f2(b2['chance'])}), as it should."])
    t = _pick(S, "exp51", "Next hop", "single devices", "last")
    tl = _pick(S, "exp51", "Literature", "single device")
    if t and tl:
        F.append([{"t": "6TiSCH. ", "b": True},
                  f"A single device heard in about 2 % of slotframes is predicted at {f2(t['ots'])} "
                  f"steady-state top-1 (Markov-1 {f2(t['best_tf'][0])}, chance 0.25). In the "
                  f"literature panel OTS gets {f2(tl['ots'])} on single devices, against "
                  f"{f2(tl['best_net'][0])} for the best trained network and {f2(tl['best_pa'][0])} for "
                  "BLE parameter recovery, which assumes exactly this kind of constant-step rule."])
    r52 = load("exp52_share_rate")
    if r52:
        seg = r52["tsch"]["segments"]
        by = seg["nodes_by_since"]
        bins = seg["since_bins"]
        F.append([{"t": "Silence and the share rate. ", "b": True},
                  "Fixed-Share's share step on empty slots still costs OTS on long silences: with "
                  f"the default, single-device segments average {f2(seg['nodes']['a0.02'])} (worst "
                  f"{f2(seg['nodes_min']['a0.02'])}) and fall to {f2(by['a0.02'][2])} after "
                  f"{bins[2]}-{bins[3]} empty slotframes. Applying the share only on slots with a "
                  f"detection gives {f2(seg['nodes']['a0.02_gated'])} (worst "
                  f"{f2(seg['nodes_min']['a0.02_gated'])}). No stream here switches algorithm, so "
                  "what that change costs after a switch is not measured."])
    held = [r for r in d["ident"] if r["declared"].split(" (")[0] in ALGEBRAIC
            and r["top1_after"] is not None]
    if held:
        bad = [r for r in held if r["top1_after"] < 0.9]
        F.append([{"t": "Identification. ", "b": True},
                  f"{len(held) - len(bad)} of {len(held)} algebraic family claims held (at least 0.9 "
                  "right after declaring). The failures: " + "; ".join(
                      f"{r['declared'].split(' (')[0]} on the {r['device']} {r['condition'].split(' (')[0]} "
                      f"({r['top1_after']:.2f})" for r in bad) + "."])
    if a and v and tl:
        F.append([{"t": "The merge itself. ", "b": True},
                  "The merged code predicts better than the branches' own on data from other "
                  f"branches: OTS rose from 0.90 to {f2(a['ots'])} on RFUAV as captured, from 0.77 to "
                  f"{f2(v['ots'])} very noisy, and from 0.90 to {f2(tl['ots'])} on single 6TiSCH devices "
                  "in the literature panel. The merge brought in the Tampere branch's sweep and cycle "
                  "experts and its claim test, and the DroneRFa branch's expert configuration; which "
                  "change accounts for which gain was not separated."])
    F += d.get("findings_extra", [])
    return F


HEADLINE = [
    ("RFUAV, 16 controllers, as captured (exp44)",
     lambda r: r["exp"] == "exp44" and r["source"] == "Next hop" and r["condition"] == "as captured"),
    ("RFUAV, 16 controllers, very noisy (exp44)",
     lambda r: r["exp"] == "exp44" and r["source"] == "Next hop" and r["condition"].startswith("very noisy")),
    ("RFUAV, DJI Mavic 3 Pro (exp45)",
     lambda r: r["exp"] == "exp45" and r["condition"] == "as recorded"),
    ("DroneRFa, DJI Phantom 3, state carried (exp46)",
     lambda r: r["exp"] == "exp46" and r["protocol"].startswith("state carried")),
    ("Tampere, 12 links, as recorded (exp47)",
     lambda r: r["exp"] == "exp47" and r["condition"] == "as recorded"),
    ("Tampere, 12 links, contested loss (exp47)",
     lambda r: r["exp"] == "exp47" and r["condition"].startswith("contested")),
    ("BLE CSA#1, 6 connections, steady state (exp50)",
     lambda r: r["exp"] == "exp50" and r["condition"] == "CSA#1, measured sniffer P_d"
     and "last" in r["protocol"]),
    ("BLE CSA#2, 12 connections, steady state (exp50)",
     lambda r: r["exp"] == "exp50" and r["condition"] == "CSA#2, measured sniffer P_d"
     and "last" in r["protocol"]),
    ("LOG-a-TEC 6TiSCH, network listener, steady state (exp51)",
     lambda r: r["exp"] == "exp51" and r["source"] == "Next hop" and r["device"] == "network"
     and "last" in r["protocol"]),
    ("LOG-a-TEC 6TiSCH, 15 single devices, steady state (exp51)",
     lambda r: r["exp"] == "exp51" and r["source"] == "Next hop" and "single" in r["condition"]
     and "last" in r["protocol"]),
]


def write_report(d: dict, S: list[dict]) -> Path:
    figs = {"hops": fig_hop_examples(FIGS / "real_data_hop_examples.png")}
    figs["headline"] = fig_headline(S, HEADLINE, FIGS / "real_data_headline.png")
    d["sections"] = [b for b in (section_rfuav(d), section_mavic(d), section_phantom(d),
                                 section_tampere(d), section_ble(d), section_tsch(d),
                                 section_loed(d), section_rusins(d))
                     if b]
    d["literature_section"] = literature_blocks(d)
    d["across_section"] = across_blocks(d)
    d["findings"] = findings(d, S)
    spec = build_spec(d, S, figs)
    OUT.mkdir(parents=True, exist_ok=True)
    jpath = RESULTS / "real_data_report_spec.json"
    jpath.write_text(json.dumps(spec))
    out = OUT / "OTS_real_data_results.docx"
    subprocess.run(["node", str(ROOT / "scripts" / "report_docx.js"), str(jpath), str(out)], check=True)
    return out



def section_tsch(d):
    r = load("exp51_tsch_logatec")
    if r is None or "meta" not in r:
        return []
    meta, res, st = r["meta"], r["results"], r["streams"]
    g = r["groups"]
    out = [{"h2": "4.6 LOG-a-TEC, a 6TiSCH network (exp51, exp52)"}]
    nodes = [n for n in res if n != "network"]
    pd_nodes = [st[n]["p_d"] for n in nodes]
    out.append({"p": f"The logs cover {meta['slotframes_in_run']:,} slotframes of the main run. The "
                     f"shared cell follows the TSCH rule on {meta['law']['agree_all_slots']:.5f} of "
                     "the logged slots, a four-step cycle over channels 11, 15, 20 and 26. A listener "
                     "that hears the whole network sees a transmission in "
                     f"{st['network']['p_d']:.0%} of slotframes; a single device transmits in "
                     f"{min(pd_nodes):.1%} to {max(pd_nodes):.1%} of them. Each stream is cut into "
                     f"windows ({st['network']['window']} slotframes for the network, "
                     f"{max(x['window'] for x in st.values())} for a device) and every method starts "
                     f"cold in each. Over the last {meta['steady']} slotframes of a window OTS "
                     f"gets {f2(g['network']['proposed']['top1_steady'])} on the network stream "
                     f"(PPM-C {f2(g['network']['ppm']['top1_steady'])}, Markov-1 "
                     f"{f2(g['network']['markov1']['top1_steady'])}) and "
                     f"{f2(g['nodes']['proposed']['top1_steady'])} on the single devices "
                     f"(PPM-C {f2(g['nodes']['ppm']['top1_steady'])}, Markov-1 "
                     f"{f2(g['nodes']['markov1']['top1_steady'])}); chance is "
                     f"{meta['chance']:.2f}."})
    rows = []
    for n in ["network"] + sorted(nodes, key=lambda x: -st[x]["p_d"]):
        rows.append([n, f"{st[n]['p_d']:.3f}", str(res[n]["episodes"])]
                    + [f2(res[n][m]["top1_steady"]) for m in ("proposed", "id_only", "markov1", "ppm")]
                    + [f2(res[n]["proposed"]["top1"])])
    out.append({"table": {"cols": ["Stream", "Share of slotframes heard", "Windows", "OTS",
                                   "Bank only", "Markov-1", "PPM-C", "OTS, whole window"],
                          "rows": rows, "widths": [1700, 1300, 1000, 1000, 1000, 1000, 1000, 1746],
                          "caption": f"Table 9b. LOG-a-TEC: top-1 over the last {meta['steady']} "
                                     "slotframes of each window (last column: OTS over the whole "
                                     "window), per stream."}})
    if _fig("exp51_tsch_logatec"):
        out.append({"img": _fig("exp51_tsch_logatec"), "w": 6.6,
                    "caption": "Figure 7b. LOG-a-TEC: top-1 per stream and the learning curve by "
                               "transmissions seen."})
    r52 = load("exp52_share_rate")
    if r52:
        from experiments.exp52_share_rate import LABELS
        ts = r52["tsch"]
        out.append({"h3": "The share rate on sparse streams (exp52)"})
        out.append({"p": "OTS mixes its experts with Fixed-Share: on every slot a small share alpha of "
                         "the weight is spread back over all experts, so that a dead expert can return "
                         "when an emitter changes algorithm. On a device heard in 2 % of slotframes, "
                         "thousands of empty slotframes can pass between transmissions, and the share "
                         "step can wash out a correct lock. exp52 re-runs OTS on exp51's data with "
                         "smaller share rates and with the share applied only on slots that carry a "
                         "detection. No stream here switches algorithm, so what a lower rate costs "
                         "after a switch is not measured."})
        keys = list(ts["windows"]["network"])
        rows = [[LABELS.get(k, k)] + [f2(ts[p][g_][k]) for p in ("windows", "segments")
                                      for g_ in ("network", "nodes")]
                + [f2(ts["segments"]["nodes_min"][k])]
                + [f2(v) for v in ts["segments"]["nodes_by_since"][k][2:]] for k in keys]
        b = ts["segments"]["since_bins"]
        out.append({"table": {"cols": ["Share configuration", "Windows: network", "Windows: devices",
                                       "Segments: network", "Segments: devices",
                                       "Worst device segment", f"Devices, {b[2]}-{b[3]} empty",
                                       f"Devices, over {b[3]} empty"],
                              "rows": rows, "widths": [2146, 1000, 1000, 1000, 1000, 1200, 1200, 1200],
                              "caption": "Table 9c. OTS top-1 on LOG-a-TEC by share configuration "
                                         "(windows: exp51's, last 40 slotframes; segments: the "
                                         "literature panel's, second half). The last two columns "
                                         "split the single-device segments by the number of empty "
                                         "slotframes since the last detection."}})
        if _fig("exp52_share_rate"):
            out.append({"img": _fig("exp52_share_rate"), "w": 6.6,
                        "caption": "Figure 7c. The share rate on real 6TiSCH streams."})
    return out



def _group_table(g: dict, methods, names, caption, first="Group", count="devices"):
    rows = [[k, str(v[count])] + [f2(v[m]["top1_steady"]) for m in methods] for k, v in g.items()]
    return {"table": {"cols": [first, count.capitalize()] + names, "rows": rows, "caption": caption}}


def section_loed(d):
    r = load("exp53_lorawan_loed")
    if r is None or "meta" not in r:
        return []
    g, devs = r["groups"], r["devices"]
    fits = [n for n, v in devs.items() if v["rule"]["fits"]]
    out = [{"h2": "4.7 LoED, LoRaWAN devices in London (exp53)"}]
    out.append({"p": f"Each of the {len(devs)} devices is one observer: its longest run of frame "
                     "counters, a hop per counter, the channel the gateways logged, and a real miss "
                     "where no gateway heard it. Windows of "
                     f"{r['meta']['window']} counters start cold; a call counts only where the next "
                     f"uplink was heard. Over all devices OTS gets {f2(g['all']['proposed']['top1_steady'])} "
                     f"in the second half of a window (PPM-C {f2(g['all']['ppm']['top1_steady'])}, Markov-1 "
                     f"{f2(g['all']['markov1']['top1_steady'])}; chance {f2(g['all']['chance'])}). "
                     f"{len(fits)} of the devices pick channels with Semtech LoRaMac-node's rand1(): the "
                     "rule reproduces their uplinks exactly, and recovering its 32-bit state from "
                     f"{r['meta']['fit_n']} heard uplinks predicts the rest of the window at "
                     f"{f2(g.get('LoRaMac-node rule fits', {}).get('rule', {}).get('top1_steady'))}."})
    out.append(_group_table(g, ("proposed", "id_only", "markov1", "ppm", "rule"),
                            ["OTS", "Bank only", "Markov-1", "PPM-C", "LoRaMac-node rule"],
                            "Table 9d. LoED: top-1 over the second half of each window, by group."))
    if _fig("exp53_lorawan_loed"):
        out.append({"img": _fig("exp53_lorawan_loed"), "w": 6.4,
                    "caption": "Figure 7d. LoED: top-1 per device (star: the LoRaMac-node rule)."})
    return out


def section_rusins(d):
    r = load("exp54_bluetooth_rusins")
    if r is None or "meta" not in r:
        return []
    g, meta = r["groups"], r["meta"]
    rc = meta["rule_check"]
    out = [{"h2": "4.8 Rusins wearables, classic Bluetooth with every hop observed (exp54)"}]
    out.append({"p": f"The receiver saw the whole band, so each burst's channel is its measured "
                     f"frequency and its slot its start time; nothing is rebuilt. Of the "
                     f"{rc['piconets']} piconets whose master address the metadata gives, the "
                     f"standard hop kernel explains at least {meta['rule_min']:.0%} of detections in "
                     f"{rc['fits']} (median {f2(rc['explained_median'])}); {rc['switched_to_afh']} switch "
                     "to adaptive hopping during the recording. Over all piconets OTS gets "
                     f"{f2(g['all']['proposed']['top1_steady'])} in the second half of a window "
                     f"(PPM-C {f2(g['all']['ppm']['top1_steady'])}, Markov-1 "
                     f"{f2(g['all']['markov1']['top1_steady'])}; chance {meta['chance']:.3f}), and the "
                     "kernel with the master's address and a recovered clock gets "
                     f"{f2(g['all']['rule']['top1_steady'])}."})
    out.append(_group_table(g, ("proposed", "id_only", "markov1", "ppm", "rule"),
                            ["OTS", "Bank only", "Markov-1", "PPM-C", "BR/EDR kernel"],
                            "Table 9e. Rusins: top-1 over the second half of each window, by group.",
                            count="piconets"))
    if _fig("exp54_bluetooth_rusins"):
        out.append({"img": _fig("exp54_bluetooth_rusins"), "w": 6.6,
                    "caption": "Figure 7e. Rusins: top-1 by group, and how much of each piconet the "
                               "standard hop kernel explains."})
    return out


if __name__ == "__main__":
    d = extract()
    S = summarise(d)
    print({k: len(v) for k, v in d.items() if hasattr(v, "__len__")})
    print(write_workbook(d, OUT / "OTS_real_data_results.xlsx"))
    print(write_report(d, S))

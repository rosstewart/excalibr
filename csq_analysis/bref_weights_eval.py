"""Benign reference framework, 1e (plan 2026-12-09): real-data comparison of the weighted benign references.

Every arm is a calib_bref.py calibration at the dataset's production prior, out of bag for the controls, production
point ranges for every other row, both mappings. Compared against the current average C (all B/LB and the
synonymous sample, 0.5 / 0.5):

  missense P/LP:     A bref_misB_pp, B bref_Ball_pp, C bref_Ballsyn_pp (reference), D bref_syn_pp,
                     X25 / X75 (X * B + (1 - X) * syn), W2 (pooled, overlap once), W2d (pooled, overlap twice),
                     W4 (MSE shrinkage X*), Bclean (all B/LB with its pathogenic-excess part removed)
  synonymous calibration (pooled P/LP, synonymous prior arm composition, production prior):
                     synBsyn (B/LB synonymous only), synS (synonymous sample), synC (average, reference)

Per dataset x arm x mapping: right / wrong evidence on the control groups (P/LP: >= +1 right, <= -1 wrong; benign:
the reverse), VUS evidence rates, and changes vs the reference arm (controls and VUS whose evidence class
changes, mean |points change| over VUS).

    python -m csq_analysis.bref_weights_eval [--workers 8]
-> final/strata/metrics/recommend/bref_weights_by_dataset_20261210.csv, bref_weights_summary_20261210.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
TAG = "20261210"
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
MAPPINGS = ("tavtigian", "lp_anchored")
MIS = {"A": "bref_misB_pp", "B": "bref_Ball_pp", "C": "bref_Ballsyn_pp", "D": "bref_syn_pp",
       "X25": "bref_X25_pp", "X75": "bref_X75_pp", "W2": "bref_W2_pp", "W2d": "bref_W2d_pp", "W4": "bref_W4_pp",
       "Bclean": "bref_Bclean_pp"}
SYN = {"synBsyn": "bref_synBsyn_pp", "synS": "bref_synS_pp", "synC": "bref_synC_pp"}
FAMILIES = {"missense": (MIS, "C"), "synonymous": (SYN, "synC")}


def _groups(r):
    ok = ~(r.plp & r.blb)
    mis, syn = r.csq.eq("missense"), r.csq.eq("synonymous")
    return {
        "missense": {"P/LP missense": (r.plp & ok & mis, True), "B/LB missense": (r.blb & ok & mis, False),
                     "B/LB other": (r.blb & ok & ~mis, False)},
        "synonymous": {"P/LP synonymous": (r.plp & ok & syn, True), "B/LB synonymous": (r.blb & ok & syn, False)},
    }, {"missense": r.vus & mis, "synonymous": syn & ~r.plp & ~r.blb}


def _points(c, x):
    from src.assay_calibration.fit_utils.fit import assign_points
    if not c or c.get("status") != "ok":
        return None
    rg = {int(k): [(float(a), float(b)) for a, b in v] for k, v in c["point_ranges"].items() if v}
    p = np.full(len(x), np.nan)
    fin = np.isfinite(x)
    p[fin] = np.asarray(assign_points(x[fin], rg), float)
    o = c.get("oob")
    if o is not None:
        p[np.asarray(o["rows"], int)] = np.asarray(o["points"], float)
    return p


def _cls(p):
    return np.sign(np.where(np.abs(p) >= 1, p, 0))


def one(ds):
    from csq_analysis.calibrate import load
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(F / ROWS_FILE)
    r = rows[rows.dataset == ds].reset_index(drop=True)
    x = r.score.to_numpy(float)
    G, V = _groups(r)
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    out = []
    for fam, (arms, ref) in FAMILIES.items():
        for m in MAPPINGS:
            cals = {k: load(F, cfg, a, m, ds) for k, a in arms.items()}
            pts = {k: _points(c, x) for k, c in cals.items()}
            pr = pts[ref]
            for k, p in pts.items():
                c = cals[k] or {}
                row = dict(dataset=ds, family=fam, mapping=m, option=k, status=c.get("status", "missing"),
                           prior=c.get("prior"))
                if p is None:
                    out.append(row)
                    continue
                ctl = np.zeros(len(x), bool)
                for g, (mask, plp) in G[fam].items():
                    v = p[mask.to_numpy(bool)]
                    v = v[np.isfinite(v)]
                    row[f"{g}|n"] = len(v)
                    row[f"{g}|right"] = int((v >= 1).sum() if plp else (v <= -1).sum())
                    row[f"{g}|wrong"] = int((v <= -1).sum() if plp else (v >= 1).sum())
                    ctl |= mask.to_numpy(bool)
                vm = V[fam].to_numpy(bool) & np.isfinite(p)
                row["vus|n"] = int(vm.sum())
                row["vus|path"] = int((p[vm] >= 1).sum())
                row["vus|ben"] = int((p[vm] <= -1).sum())
                row["vus|mean_path_pts"] = float(np.clip(p[vm], 0, None).mean()) if vm.any() else np.nan
                if pr is not None:
                    both = np.isfinite(p) & np.isfinite(pr)
                    row["ctl_class_changed"] = int((_cls(p) != _cls(pr))[both & ctl].sum())
                    vb = vm & both
                    row["vus_class_changed"] = int((_cls(p) != _cls(pr))[vb].sum())
                    row["vus_mean_abs_d"] = float(np.abs(p - pr)[vb].mean()) if vb.any() else np.nan
                    row["vus_d_ge2"] = int((np.abs(p - pr)[vb] >= 2).sum())
                out.append(row)
    return out


def summarise(t):
    num = [c for c in t.columns if "|" in c or c in ("ctl_class_changed", "vus_class_changed", "vus_d_ge2")]
    ok = t[t.status == "ok"]
    s = ok.groupby(["family", "mapping", "option"])[num].sum(min_count=1)
    s["n_datasets"] = ok.groupby(["family", "mapping", "option"]).size()
    s["ds_with_ctl_change"] = ok.assign(a=ok.ctl_class_changed > 0).groupby(["family", "mapping", "option"]).a.sum()
    s["vus_mean_abs_d_median_ds"] = ok.groupby(["family", "mapping", "option"]).vus_mean_abs_d.median()
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    dss = json.loads((F / "bundle.json").read_text())["datasets"]
    res = Parallel(n_jobs=a.workers, verbose=2)(delayed(one)(d) for d in dss)
    t = pd.DataFrame([row for rr in res for row in rr])
    t.to_csv(REC / f"bref_weights_by_dataset_{TAG}.csv", index=False)
    s = summarise(t)
    s.to_csv(REC / f"bref_weights_summary_{TAG}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

"""1i on real data (plan 2026-12-09): statistical unmixing (M3, production pathomechanism correction
`subtraction_grid`, arm mis_Ball_pm) vs no correction (M0, arm mis_Ball), missense P/LP, own (gnomAD missense) prior,
OOB for controls, both mappings. M3 changes only the pathogenic side (pathogenic-direction LR f_D / f_B' and prior
P(Y = 1, M = 1)); benign evidence uses the uncorrected curve, as in production.

Per dataset: gamma-hat (measured-mechanism share of the P/LP, subtraction or grid), pathogenic evidence of P/LP
missense (by phenotype-based mechanism label where available: annotations/plp_mechanism_labels_20261210.csv), B/LB
missense with pathogenic evidence, missense VUS with pathogenic evidence and their mean pathogenic points.

    python -m csq_analysis.mech_real   -> final/strata/metrics/recommend/mech_real_by_dataset_20261210.csv,
                                          mech_real_summary_20261210.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
LABELS = Path("/data/ross/assay_calibration/consequence_paper/annotations/plp_mechanism_labels_20261210.csv")
TAG = "20261210"
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
MAPPINGS = ("tavtigian", "lp_anchored")
ARMS = {"M0": "mis_Ball", "M3": "mis_Ball_pm"}


def one(ds, lab):
    from csq_analysis.calibrate import load
    from csq_analysis.csq_routing import _points
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(F / ROWS_FILE)
    r = rows[rows.dataset == ds].reset_index(drop=True)
    x = r.score.to_numpy(float)
    mis = r.csq.eq("missense").to_numpy(bool)
    plp = (r.plp & ~r.blb).to_numpy(bool) & mis
    blb = (r.blb & ~r.plp).to_numpy(bool) & mis
    vus = (~r.plp & ~r.blb).to_numpy(bool) & mis
    lab_ds = lab[lab.dataset == ds].set_index("variant_id").label if lab is not None else pd.Series(dtype=object)
    lbl = r.variant_id.map(lab_ds).fillna("none").to_numpy()
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    out = []
    for m in MAPPINGS:
        cal = {k: load(F, cfg, a, m, ds) for k, a in ARMS.items()}
        pts = {k: _points(c, x) for k, c in cal.items()}
        row = dict(dataset=ds, mapping=m, n_plp=int(plp.sum()), n_blb=int(blb.sum()), n_vus=int(vus.sum()),
                   n_labelled=int((lbl[plp] != "none").sum()), n_matched=int((lbl[plp] == "matched").sum()),
                   n_unmatched=int((lbl[plp] == "unmatched").sum()))
        c3 = cal["M3"] or {}
        row.update(status_M0=(cal["M0"] or {}).get("status", "missing"), status_M3=c3.get("status", "missing"),
                   gamma_hat=c3.get("gamma_hat_diagnostic"), gamma_p5=c3.get("gamma_hat_diagnostic_p5"),
                   gamma_p95=c3.get("gamma_hat_diagnostic_p95"), gamma_est=c3.get("gamma_hat_diagnostic_estimator"),
                   ref_n=c3.get("gamma_hat_diagnostic_ref_n"), prior_M0=(cal["M0"] or {}).get("prior"),
                   prior_M3=c3.get("prior"))
        for k, p in pts.items():
            if p is None:
                continue
            row[f"{k}_plp_path"] = int((p[plp] >= 1).sum())
            row[f"{k}_plp_benign"] = int((p[plp] <= -1).sum())
            row[f"{k}_plp_mean_path_pts"] = float(np.clip(p[plp], 0, None).mean()) if plp.any() else np.nan
            row[f"{k}_blb_path"] = int((p[blb] >= 1).sum())
            row[f"{k}_vus_path"] = int((p[vus] >= 1).sum())
            row[f"{k}_vus_benign"] = int((p[vus] <= -1).sum())
            row[f"{k}_vus_path_pts"] = float(np.clip(p[vus], 0, None).sum())
            for g in ("matched", "unmatched", "unknown"):
                s = plp & (lbl == g)
                if s.any():
                    row[f"{k}_{g}_path"] = int((p[s] >= 1).sum())
                    row[f"{k}_{g}_benign"] = int((p[s] <= -1).sum())
        if pts["M0"] is not None and pts["M3"] is not None:
            d = pts["M3"] - pts["M0"]
            fin = np.isfinite(d)
            row["vus_pts_changed"] = int((d[vus & fin] != 0).sum())
            row["vus_pts_up"] = int((d[vus & fin] > 0).sum())
            row["vus_pts_down"] = int((d[vus & fin] < 0).sum())
            row["ctl_pts_changed"] = int((d[(plp | blb) & fin] != 0).sum())
        out.append(row)
    return out


def main():
    from joblib import Parallel, delayed
    lab = pd.read_csv(LABELS) if LABELS.exists() else None
    dss = json.loads((F / "bundle.json").read_text())["datasets"]
    res = Parallel(n_jobs=8, verbose=2)(delayed(one)(d, lab) for d in dss)
    t = pd.DataFrame([x for rr in res for x in rr])
    t.to_csv(REC / f"mech_real_by_dataset_{TAG}.csv", index=False)
    ok = t[(t.status_M0 == "ok") & (t.status_M3 == "ok")]
    num = [c for c in ok.columns if c.startswith(("M0_", "M3_")) and "mean" not in c] + \
          ["vus_pts_changed", "vus_pts_up", "vus_pts_down", "ctl_pts_changed", "n_plp", "n_blb", "n_vus"]
    s = ok.groupby("mapping")[num].sum()
    s["n_datasets"] = ok.groupby("mapping").size()
    s["ds_gamma_lt_0.9"] = ok.assign(a=ok.gamma_hat < 0.9).groupby("mapping").a.sum()
    s["ds_any_change"] = ok.assign(a=(ok.vus_pts_changed + ok.ctl_pts_changed) > 0).groupby("mapping").a.sum()
    s = s.reset_index()
    s.to_csv(REC / f"mech_real_summary_{TAG}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(s.T.to_string())


if __name__ == "__main__":
    main()

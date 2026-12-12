"""SV simulation (bootstrap spread; Ross 2026-12-07): does the strata model narrow the bootstrap spread of the LR at
identical data, and if so does its evidence-setting bound still cover the true LR?

Each data replicate (seed_id x rep) is fit three ways on the same draws: strata with stratum resampling (S1_m5, the
paper model), strata with composite resampling (S0_m5, ExCALIBR-equivalent resampling) and the standard model
(std_*, on the S1 row). Calibrations compared per replicate (paired):
    pooled P/LP     S1 pool  vs  S0 pool  vs  std_pool
    missense P/LP   S1 mis   vs  S0 mis   vs  std_misctl  (all B/LB are missense in SV)
Metrics (csq_analysis.sim.evaluate, on 10k held-out draws of the consequence): llr_width (median p95 - p5 log LR),
cov_ben / cov_path (share of truly benign-leaning / pathogenic-leaning draws whose true log LR is inside the bound that
sets evidence: p95 on the benign side, p5 on the pathogenic side; nominal 0.95), _tail versions (|true log LR| > ln 2),
pts_over_ben / pts_over_path (estimated points beyond truth toward benign / pathogenic), ben_benev / path_pathev
(benign draws with benign evidence, pathogenic draws with pathogenic evidence).

    python -m csq_analysis.sv_analysis [--mapping tavtigian]  -> sim_sv_20261207/analysis/sv_*.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/data/ross/assay_calibration/consequence_paper/sim_sv_20261207")
METRICS = ("llr_width", "cov_ben", "cov_path", "cov_ben_tail", "cov_path_tail", "pts_over_ben", "pts_over_path",
           "ben_benev", "path_pathev", "llr_mae")
COMPS = {"pooled": {"S1": "pool", "S0": "pool", "std": "std_pool"},
         "missense": {"S1": "mis", "S0": "mis", "std": "std_misctl"}}
FACTORS = ["sv_nplp", "sv_nblb", "sv_overlap", "sv_bref"]


def load():
    r = pd.read_csv(D / "results.csv.gz")
    return r[r.status.eq("ok")]


def long(r, mapping="tavtigian", csq="missense"):
    """One row per replicate x comparison x fit, metric columns."""
    s1 = r[r.fit_config.eq("S1_m5")].set_index(["seed_id", "rep"])
    s0 = r[r.fit_config.eq("S0_m5")].set_index(["seed_id", "rep"])
    out = []
    for comp, arms in COMPS.items():
        for fit, src, arm in (("S1", s1, arms["S1"]), ("S0", s0, arms["S0"]), ("std", s1, arms["std"])):
            cols = {f"{arm}__{mapping}__{csq}_{m}": m for m in METRICS}
            cols = {k: v for k, v in cols.items() if k in src}
            d = src[FACTORS].join(src[list(cols)].rename(columns=cols))
            d["comp"], d["fit"] = comp, fit
            out.append(d.reset_index())
    return pd.concat(out, ignore_index=True)


def paired(L, by):
    """Per factor group: mean of each fit and paired differences S1 - S0, S1 - std, with 95% normal CI."""
    w = L.pivot_table(index=["comp", "seed_id", "rep"] + FACTORS, columns="fit", values=list(METRICS)).reset_index()
    rows = []
    for key, g in w.groupby(["comp"] + by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(["comp"] + by, key), n=len(g))
        for m in METRICS:
            if (m, "S1") not in g:
                continue
            for f in ("S1", "S0", "std"):
                row[f"{m}_{f}"] = float(np.nanmean(g[(m, f)]))
            for f in ("S0", "std"):
                dd = (g[(m, "S1")] - g[(m, f)]).dropna()
                row[f"{m}_S1_minus_{f}"] = float(dd.mean()) if len(dd) else np.nan
                row[f"{m}_S1_minus_{f}_ci"] = float(1.96 * dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", default="tavtigian")
    a = ap.parse_args()
    r = load()
    L = long(r, a.mapping)
    out = D / "analysis"
    out.mkdir(exist_ok=True)
    L.to_csv(out / f"sv_long_{a.mapping}.csv.gz", index=False)
    for name, by in (("overall", []), ("by_nblb_bref", ["sv_bref", "sv_nblb"]), ("by_cell", FACTORS)):
        paired(L, by).to_csv(out / f"sv_{name}_{a.mapping}.csv", index=False)
    print(f"{len(L)} rows -> {out}")


if __name__ == "__main__":
    main()

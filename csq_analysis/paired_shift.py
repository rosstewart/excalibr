"""Is a pooled -> consequence-specific evidence change an effect or lost power? Paired bootstrap comparison.

All three review arms (pool_mp, mis_mp, ptv_mp) are compositions of the same strata fits at the same fixed prior, so
bootstrap b gives a pooled and a consequence-specific LR+ curve from the same fit. Per control score x:
- the paired difference d_b(x) = points_arm_b(x) - points_pool_b(x) across bootstraps: if its 5-95% range excludes 0,
  the consequence-specific P/LP really have a different distribution there (an effect); if it straddles 0, the
  curves agree and any change in the conservative points comes from
- band width: the 5-95% band of the arm vs the pooled band (power: fewer P/LP -> wider band -> conservative edge moves
  toward 0).
The change in the conservative edge (5th percentile on the pathogenic side, 95th on the benign side, as used for
points) splits exactly into a median shift (effect) plus a change in edge-to-median distance (power).

    python -m csq_analysis.paired_shift run [--datasets ..] [--workers 12]

Writes <F>/paired_shift/<dataset>.pkl.gz: one row per (control, arm) with dataset, variant_id, csq, plp, blb, score,
arm (mis_mp / ptv_mp), n_pair, pool_p5/p50/p95, arm_p5/p50/p95, d_p5/d_p50/d_p95 (points, continuous lp_anchored).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
MAPPING = "lp_anchored"
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
NO_MIS_PRIOR = ("PALB2_Boonen_2026_SGE", "XRCC2_IGVF")
ARMS = ("pool_mp", "mis_mp", "ptv_mp")


def to_points(llr, prior):
    """Natural log LR+ -> continuous lp_anchored points (as the review page)."""
    from src.assay_calibration.fit_utils.evidence_thresholds import TAVTIGIAN_C, lp_anchored_constant
    cp = np.log(lp_anchored_constant(prior))
    llr = np.asarray(llr, float)
    return np.where(llr >= 0, 8 * llr / cp, 8 * llr / np.log(TAVTIGIAN_C))


def _curves(res, x):
    """Per-bootstrap log LR+ at scores x, keyed by bootstrap seed."""
    sr = np.asarray(res["score_range"], float)
    llr = np.asarray(res["log_fp"], float) - np.asarray(res["log_fb"], float)
    o = np.argsort(sr)
    sr, llr = sr[o], llr[:, o]
    seeds = [int(s) for s in res["valid_bootstrap_seeds"]]
    at = np.stack([np.interp(x, sr, row) for row in llr])
    return dict(zip(seeds, at))


def one(ds, n_jobs=4):
    from csq_analysis.calibrate import _calibrate_arm, load, production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    out_f = F / "paired_shift" / f"{ds}.pkl.gz"
    if out_f.exists():
        return ds, "cached"
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    records, meta = load_fits(F, cfg, ds)
    us, kw = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    st = production_settings(ds)
    src = "pool_gmis" if ds in NO_MIS_PRIOR else "mis_Ball"
    base = load(F, cfg, src, MAPPING, ds)
    if not base or base.get("status") != "ok":
        return ds, "no prior"
    prior = float(base["prior"])
    r = us.rows.iloc[np.flatnonzero(us.fitted)]
    ctrl = (r.plp | r.blb | (r.csq == "synonymous")).to_numpy()
    r = r[ctrl]
    x = r.score.to_numpy(float)
    cur = {}
    for arm in ARMS:
        info, res = _calibrate_arm(us, records, arm, MAPPING, st, manual_prior=prior, n_jobs=n_jobs, oob=False, kw=kw)
        cur[arm] = _curves(res, x) if res is not None else None
    if cur["pool_mp"] is None:
        return ds, "no pooled calibration"
    rows = []
    for arm in ("mis_mp", "ptv_mp"):
        if cur[arm] is None:
            continue
        common = sorted(set(cur["pool_mp"]) & set(cur[arm]))
        P = to_points(np.stack([cur["pool_mp"][s] for s in common]), prior)
        A = to_points(np.stack([cur[arm][s] for s in common]), prior)
        q = lambda m: np.nanpercentile(m, [5, 50, 95], axis=0)
        pq, aq, dq = q(P), q(A), q(A - P)
        t = r[["dataset", "variant_id", "csq", "plp", "blb", "score"]].reset_index(drop=True).copy()
        t["arm"], t["n_pair"], t["prior"] = arm, len(common), prior
        for nm, m in (("pool", pq), ("arm", aq), ("d", dq)):
            for i, p in enumerate((5, 50, 95)):
                t[f"{nm}_p{p}"] = m[i]
        rows.append(t)
    t = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame([dict(dataset=ds, status="no arm")])
    out_f.parent.mkdir(parents=True, exist_ok=True)
    t.to_pickle(out_f)
    return ds, "ok"


def run(datasets=None, workers=12, inner=4):
    from joblib import Parallel, delayed
    logging.disable(logging.WARNING)
    from csq_analysis import recommend
    dss = datasets or sorted(recommend.load_crit(F, "S1_m5_R20_full_20261204"))
    for ds, s in Parallel(n_jobs=workers)(delayed(one)(d, inner) for d in dss):
        print(ds, s, flush=True)


def load_all():
    fs = sorted((F / "paired_shift").glob("*.pkl.gz"))
    return pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def summarise(t):
    """Per dataset x arm, over the controls of that arm's consequence that get pathogenic (P/LP) or benign
    (B/LB, synonymous) evidence under either arm: median paired shift and share of controls whose paired 90% range
    excludes 0, plus the band-width ratio arm/pooled and the conservative-edge change split into effect + power."""
    t = t[t.get("status").isna()] if "status" in t else t
    out = []
    for (ds, arm), g in t.groupby(["dataset", "arm"]):
        c = "missense" if arm == "mis_mp" else "PTV"
        for side, m in (("P/LP " + c, g.plp & (g.csq == c)), ("benign", g.blb | (g.csq == "synonymous"))):
            h = g[m]
            if h.empty:
                continue
            path = side.startswith("P/LP")
            pe, ae = (h.pool_p5, h.arm_p5) if path else (h.pool_p95, h.arm_p95)
            out.append(dict(
                dataset=ds, arm=arm, controls=side, n=len(h),
                shift_median=float(np.median(h.d_p50)),
                frac_effect=float(np.mean((h.d_p5 > 0) | (h.d_p95 < 0))),
                width_ratio=float(np.median((h.arm_p95 - h.arm_p5) / (h.pool_p95 - h.pool_p5))),
                edge_change=float(np.median(ae - pe)),
                edge_from_median=float(np.median(h.arm_p50 - h.pool_p50)),
                edge_from_width=float(np.median((ae - h.arm_p50) - (pe - h.pool_p50))),
            ))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--datasets", default=None)
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--inner", type=int, default=4)
    a = ap.parse_args()
    run(a.datasets.split(",") if a.datasets else None, a.workers, a.inner)


if __name__ == "__main__":
    main()

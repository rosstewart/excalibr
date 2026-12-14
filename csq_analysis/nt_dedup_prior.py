"""Missense all-possible-variants prior in nucleotide-level libraries, deduplicated by protein change (Ross 2026-12-13).

Nucleotide-level libraries measure every SNV, so a protein change reachable by 2-3 SNVs enters csq_priors'
measured_snv prior 2-3 times, while amino-acid-level libraries count it once. Composition only, existing final strata
fits, same calibration as csq_analysis.csq_priors (f_P = missense P/LP composite when >= 4, else pooled; f_B =
production reference), label-shift EM per bootstrap fit. Options over SNV-reachable missense rows:

  per_snv          weight 1 per SNV (= csq_priors measured_snv)
  dedup_w          weight 1 / (SNVs measured for that protein change): each protein change counts once, scores kept
  dedup_avg        one point per protein change at the mean score of its SNVs
  nosai            per_snv without SpliceAI-flagged SNVs (max delta score > 0.2)
  nosai_dedup_w    dedup_w after dropping flagged SNVs
  nosai_dedup_avg  dedup_avg after dropping flagged SNVs

    python -m csq_analysis.nt_dedup_prior [--n-jobs 16] [--fits 200]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from csq_analysis import csq_priors as CP

TAG = "20261213"
OUT = CP.REC / f"csq_nt_dedup_prior_{TAG}.csv"
SAI = 0.2


def one(ds, master, windows, n_fits=200, seed=0):
    from scipy.stats import skewnorm
    from csq_analysis.bref_framework import sample_masks, _row_M
    from csq_analysis.calibrate import production_settings
    from src.assay_calibration.fit_utils.strata import compose_weights
    L = CP._load(ds, master, windows)
    if not L["nt_level"]:
        return []
    st = production_settings(ds)
    K, bm = st["K"], st["benign_method"]
    us, r, reach = L["us"], L["r"], L["reach"]
    x = r.score.to_numpy(float)
    fin = np.isfinite(x)
    mis = (r.csq.to_numpy() == "missense") & fin & reach
    key = (r.aa_pos.astype(str) + ":" + r.aa_alt.astype(str)).to_numpy()
    ok_key = r.aa_pos.notna().to_numpy() & r.aa_alt.notna().to_numpy()
    mis &= ok_key
    sai = r.spliceai_max.to_numpy(float) if "spliceai_max" in r else np.full(len(r), np.nan)
    flag = np.nan_to_num(sai, nan=0.0) > SAI
    masks = sample_masks(r)
    M_P = _row_M(us, masks["P/LP (pooled)"])
    M_B = _row_M(us, masks["B/LB all"])
    M_S = _row_M(us, masks["synonymous (reference)"])
    plp_c = masks["P/LP (pooled)"].to_numpy(bool) & (r.csq.to_numpy() == "missense") & (us.stratum >= 0)
    routed = int(plp_c.sum()) >= 4
    M_Pc = _row_M(us, plp_c) if routed else M_P

    def rowsets(sel):
        """Per-row weights (1/k) and group index arrays for averaged scores, over rows in sel."""
        idx = np.flatnonzero(sel)
        k = pd.Series(key[idx])
        cnt = k.map(k.value_counts()).to_numpy(float)
        w = np.zeros(len(r))
        w[idx] = 1.0 / cnt
        codes, uniq = pd.factorize(k)
        xbar = pd.Series(x[idx]).groupby(codes).mean().to_numpy()
        return w, xbar, len(uniq)

    keep = mis & ~flag
    w_all, xbar_all, n_aa = rowsets(mis)
    w_ns, xbar_ns, n_aa_ns = rowsets(keep)
    opts_rows = {"per_snv": mis.astype(float), "dedup_w": w_all, "nosai": keep.astype(float), "nosai_dedup_w": w_ns}
    opts_avg = {"dedup_avg": xbar_all, "nosai_dedup_avg": xbar_ns}
    fits = [q.get(f"{K}c") for q in L["rec"].values() if q]
    fits = [q for q in fits if q and "fit" in q]
    rng = np.random.default_rng(seed)
    if len(fits) > n_fits:
        fits = [fits[i] for i in sorted(rng.choice(len(fits), n_fits, replace=False))]
    est = {k: [] for k in list(opts_rows) + list(opts_avg)}
    for q in fits:
        Wf = np.asarray(q["fit"]["weights"], float)
        prm = np.asarray(q["fit"]["component_params"], float)
        wP = CP._norm(compose_weights(Wf, M_Pc)[0]) if M_Pc.sum() > 0 else None
        wB = CP._norm(compose_weights(Wf, M_B)[0]) if M_B.sum() > 0 else None
        wS = CP._norm(compose_weights(Wf, M_S)[0]) if M_S.sum() > 0 else None
        if bm == "avg" and wB is not None and wS is not None:
            wref = CP._norm(wB + wS)
        elif bm == "synonymous" and wS is not None:
            wref = wS
        else:
            wref = wB if wB is not None else wS
        if wP is None or wref is None:
            continue

        def dens(v):
            ph = np.array([skewnorm.pdf(v, a, l, s) for a, l, s in prm])
            return wP @ ph, wref @ ph

        fP, fB = dens(np.where(fin, x, 0.0))
        for k, a in opts_rows.items():
            m = a > 0
            est[k].append(CP.prior_em(fP[m], fB[m], a[m]) if m.any() else np.nan)
        for k, v in opts_avg.items():
            if len(v):
                p, b = dens(v)
                est[k].append(CP.prior_em(p, b, np.ones(len(v))))
            else:
                est[k].append(np.nan)
    row = dict(dataset=L["base"], plp_routed=routed, production_benign_method=bm, n_fits=len(fits),
               n_snv=int(mis.sum()), n_aa=n_aa, snv_per_aa=float(mis.sum() / max(n_aa, 1)),
               n_flagged=int((mis & flag).sum()), share_flagged=float((mis & flag).sum() / max(mis.sum(), 1)),
               n_aa_nosai=n_aa_ns, sai_missing=float(np.isnan(sai[mis]).mean()) if mis.any() else np.nan)
    for k, v in est.items():
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        row[f"prior_{k}"] = float(np.median(v[ok])) if ok.any() else np.nan
        row[f"prior_{k}_p5"] = float(np.percentile(v[ok], 5)) if ok.any() else np.nan
        row[f"prior_{k}_p95"] = float(np.percentile(v[ok], 95)) if ok.any() else np.nan
    return [row]


def _safe(ds, master, windows, n_fits):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        return one(ds, master, windows, n_fits)
    except Exception as e:                       # recorded, not raised
        return [dict(dataset=ds.replace("_clinvar_2018", ""), status=f"error: {type(e).__name__}: {e}"[:300])]


def main():
    from joblib import Parallel, delayed
    from csq_analysis import config as C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--fits", type=int, default=200)
    ap.add_argument("--datasets", nargs="*")
    a = ap.parse_args()
    master = pd.read_csv(CP.MASTER, sep="\t", usecols=CP.MCOLS, low_memory=False)
    import pickle
    from analysis.missense_sensitivity.mutrate_prior import WINDOWS
    windows = pickle.load(open(WINDOWS, "rb"))
    dss = a.datasets or C.canonical_datasets()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(_safe)(ds, master[master.Dataset == ds.replace("_clinvar_2018", "")], windows, a.fits) for ds in dss)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()

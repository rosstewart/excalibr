"""VUS-population prior per dataset and consequence (Ross 2026-12-13). Composition only, existing final strata fits.

Scenario "reclassify existing VUS": the prior is the pathogenic share among the dataset's ClinVar VUS of consequence c,
estimated by the same label-shift EM over the VUS scores as csq_analysis.csq_priors (f_P,c = c's P/LP composite when
it has >= 4 P/LP, else pooled P/LP; f_B = the production benign reference), per bootstrap fit. ClinVar release matched
to the dataset (2025; 2018 for the *_clinvar_2018 datasets, BRCA1 / PTEN / MSH2 / TP53).

  vus        "Uncertain significance" (incl. "/Uncertain risk allele")
  vus_conf   vus + "Conflicting classifications / interpretations of pathogenicity"
  measured   all measured rows of c (as csq_priors), for side-by-side comparison
  gnomad_c   gnomAD rows of c (as csq_priors)

Caveats (reported, not corrected): VUS are selected for being unresolved by the other evidence; some may already
carry functional evidence from this assay (circular); counts per dataset are small.

    python -m csq_analysis.vus_prior [--n-jobs 16] [--fits 200]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from csq_analysis import csq_priors as CP

TAG = "20261213"
OUT = CP.REC / f"csq_vus_prior_{TAG}.csv"
VUS = ("Uncertain significance", "Uncertain significance/Uncertain risk allele")
CONF = ("Conflicting classifications of pathogenicity", "Conflicting interpretations of pathogenicity")


def one(ds, master, n_fits=200, seed=0):
    from scipy.stats import skewnorm
    from csq_analysis.bref_framework import sample_masks, _row_M
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    cfg = "S1_m5_R100" if ds in CP.R100 else "S1_m5_R20"
    st = production_settings(ds)
    K, bm = st["K"], st["benign_method"]
    rec, _ = load_fits(CP.F, cfg, ds)
    us, _ = layout(CP.F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    r = us.rows.copy()
    base = ds.replace("_clinvar_2018", "")
    rel = "2018" if ds.endswith("_clinvar_2018") else "2025"
    mm = master[master.Dataset == base].drop_duplicates("hgvs_c").set_index("hgvs_c")
    sig = r.variant_id.str.extract(CP.HGVS)[0].map(mm[f"clinvar_sig_{rel}"]).astype(str)
    is_vus = sig.isin(VUS).to_numpy()
    is_conf = sig.isin(CONF).to_numpy()
    x = r.score.to_numpy(float)
    fin = np.isfinite(x)
    masks = sample_masks(r)
    M_P = _row_M(us, masks["P/LP (pooled)"])
    M_B = _row_M(us, masks["B/LB all"])
    M_S = _row_M(us, masks["synonymous (reference)"])
    fits = [q.get(f"{K}c") for q in rec.values() if q]
    fits = [q for q in fits if q and "fit" in q]
    rng = np.random.default_rng(seed)
    if len(fits) > n_fits:
        fits = [fits[i] for i in sorted(rng.choice(len(fits), n_fits, replace=False))]
    csq = r.csq.to_numpy()
    pop = r["pop"].to_numpy(bool)
    out = []
    for c in CP.CSQS:
        rows_c = (csq == c) & fin
        if rows_c.sum() < 5:
            continue
        plp_c = masks["P/LP (pooled)"].to_numpy(bool) & (csq == c) & (us.stratum >= 0)
        routed = int(plp_c.sum()) >= 4
        M_Pc = _row_M(us, plp_c) if routed else M_P
        opts = {"vus": rows_c & is_vus, "vus_conf": rows_c & (is_vus | is_conf), "measured": rows_c,
                "gnomad_c": rows_c & pop}
        est = {k: [] for k in opts}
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
            ph = np.array([skewnorm.pdf(np.where(fin, x, 0.0), a, l, s) for a, l, s in prm])
            fP, fB = wP @ ph, wref @ ph
            for k, m in opts.items():
                est[k].append(CP.prior_em(fP[m], fB[m], np.ones(int(m.sum()))) if m.sum() >= 1 else np.nan)
        row = dict(dataset=base, csq=c, clinvar_release=rel, production_benign_method=bm, plp_routed=routed,
                   n_plp_c=int(plp_c.sum()), n_fits=len(fits))
        for k, m in opts.items():
            v = np.asarray(est[k], float)
            ok = np.isfinite(v)
            row[f"n_{k}"] = int(m.sum())
            row[f"prior_{k}"] = float(np.median(v[ok])) if ok.any() else np.nan
            row[f"prior_{k}_p5"] = float(np.percentile(v[ok], 5)) if ok.any() else np.nan
            row[f"prior_{k}_p95"] = float(np.percentile(v[ok], 95)) if ok.any() else np.nan
        out.append(row)
    return out


def _safe(ds, master, n_fits):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        return one(ds, master, n_fits)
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
    cols = ["Dataset", "hgvs_c", "clinvar_sig_2025", "clinvar_sig_2018"]
    master = pd.read_csv(CP.MASTER, sep="\t", usecols=cols, low_memory=False)
    dss = a.datasets or C.canonical_datasets()
    res = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(_safe)(ds, master, a.fits) for ds in dss)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()

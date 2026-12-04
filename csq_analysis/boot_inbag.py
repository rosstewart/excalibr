"""Effect of estimating each bootstrap's prior and gamma from that bootstrap's own training data instead of the full
data (analysis only; production is unchanged).

Production (pipeline/visualize.process_component_fits) passes the FULL scoreset to get_fit_prior for every bootstrap
fit, so each bootstrap's prior EM runs on all gnomAD scores and only the fitted components vary; the
pathomechanism gamma takes the full-data P/LP scores the same way (csq_analysis.criteria.one_fit). Here every
bootstrap's training sample is regenerated deterministically from its seed (Fit.generate_fit_jobs, as Fit.run drew
it) and the prior / gamma are recomputed on it ("inbag") next to the production-style value ("fixed").

Per dataset and bootstrap: prior of the arms pool, pool_gmis, mis_Ball (composed as csq_analysis.calibrate does,
production benign method) and gamma_missense / gamma_PTV / d_gamma (csq_analysis.criteria). Summaries: median,
5th / 95th percentile, both ways.

    python -m csq_analysis.boot_inbag <fit_dir> [--config S1_m5_R20] [--datasets-file f] [--workers 16] [--max-seeds N]
writes <fit_dir>/metrics/boot_inbag_<config>.csv (one row per dataset x quantity) and _per_boot.pkl.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("pool", "pool_gmis", "mis_Ball")
GAMMAS = ("gamma_missense", "gamma_PTV", "d_gamma")


def _arm_inputs(us, arm, bm_default):
    from csq_analysis import strata_uni as U
    from csq_analysis.calibrate import _benign_method
    ss, _, roles = U.arm_scoreset(us, arm)
    if 0 not in roles:
        return None
    M = us.composition(arm)[roles]                    # (kept roles, strata)
    idx = {r: (roles.index(r) if r in roles else None) for r in range(4)}
    bm = _benign_method(arm, roles, bm_default)
    return dict(ss=ss, M=M, idx=idx, bm=bm, roles=roles, keep_extreme=bool(U.arm_options(arm).get("keep_extreme")))


def _prior(fit, x, a, A):
    from src.assay_calibration.fit_utils.point_ranges import get_fit_prior
    i = A["idx"]
    p = get_fit_prior(fit, x, A["bm"], pathogenic_idx=i[0], benign_idx=i[1], gnomad_idx=i[2], synonymous_idx=i[3],
                      sample_assignments=a, keep_extreme_prior=A["keep_extreme"])
    return float(p[0] if isinstance(p, tuple) else p)


def dataset(fit_dir, config, ds, max_seeds=None):
    from csq_analysis import criteria as CR
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit
    from src.assay_calibration.fit_utils.strata import compose_weights
    records, meta = load_fits(fit_dir, config, ds)
    us, kw = layout(fit_dir, ds, FIT_CONFIGS[config_of(config)], sub_of(config))
    assert us.names == meta["names"], f"{ds}: strata changed since the fits were made"
    st = production_settings(ds)
    K = st["K"]
    arms = {a: _arm_inputs(us, a, st["benign_method"]) for a in ARMS}
    S = CR.setup(us, st["benign_method"])
    fitter = Fit(BasicScoreset(us.rows.score.to_numpy(float)[us.fitted], us.onehot, sample_names=list(us.names)))
    fit_kw = {k: v for k, v in kw.items() if k != "force_gaussian"}
    seeds = sorted((int(s) for s, r in records.items() if r and f"{K}c" in r and "fit" in r[f"{K}c"]))
    if max_seeds:
        seeds = seeds[:max_seeds]
    rows = []
    for s in seeds:
        raw = records[str(s)][f"{K}c"]["fit"]
        W = np.asarray(raw["weights"], float)
        base = {k: v for k, v in raw.items() if k not in ("weights", "val_variant_indices", "train_variant_indices")}
        job = fitter.generate_fit_jobs([K], bootstrap=True, bootstrap_seed=s, num_fits=1, master_seed=0,
                                       check_monotonic=True, **fit_kw)[0]
        xb = np.asarray(job["train_observations"], float).ravel()
        ab = np.asarray(job["train_sample_assignments"], float)      # (in-bag rows, strata)
        r = dict(dataset=ds, seed=s)
        for a, A in arms.items():
            if A is None:
                continue
            fit = {"fit": dict(base, weights=compose_weights(W, A["M"]))}
            for lab, (x, sa) in (("fixed", (A["ss"].scores, A["ss"].sample_assignments)),
                                 ("inbag", (xb, (ab @ A["M"].T) > 0))):
                try:
                    r[f"prior_{a}_{lab}"] = _prior(fit, x, np.asarray(sa, bool), A)
                except Exception:
                    r[f"prior_{a}_{lab}"] = np.nan
        g_fixed = CR.one_fit(raw, S)
        g_in = CR.one_fit(raw, S, {c: xb[(ab @ d["m"]) > 0] for c, d in S["cs"].items()})
        for k in GAMMAS:
            r[f"{k}_fixed"], r[f"{k}_inbag"] = g_fixed.get(k, np.nan), g_in.get(k, np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(per):
    out = []
    qs = [c[:-6] for c in per.columns if c.endswith("_fixed")]
    for ds, g in per.groupby("dataset"):
        for q in qs:
            r = dict(dataset=ds, quantity=q, n_boot=len(g))
            for lab in ("fixed", "inbag"):
                a = g[f"{q}_{lab}"].to_numpy(float)
                a = a[np.isfinite(a)]
                r[f"{lab}_med"], r[f"{lab}_q05"], r[f"{lab}_q95"] = \
                    (np.median(a), *np.quantile(a, [0.05, 0.95])) if len(a) else (np.nan,) * 3
            r["width_ratio"] = (r["inbag_q95"] - r["inbag_q05"]) / (r["fixed_q95"] - r["fixed_q05"]) \
                if (r["fixed_q95"] - r["fixed_q05"]) > 0 else np.nan
            r["med_shift"] = r["inbag_med"] - r["fixed_med"]
            out.append(r)
    return pd.DataFrame(out)


def _safe(fit_dir, config, ds, max_seeds):
    import os
    import warnings
    warnings.filterwarnings("ignore")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    try:
        return dataset(fit_dir, config, ds, max_seeds)
    except Exception as e:  # recorded, not raised
        return pd.DataFrame([dict(dataset=ds, error=repr(e)[:300])])


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--config", default="S1_m5_R20")
    ap.add_argument("--datasets-file", default=None)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-seeds", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.datasets:
        dss = a.datasets.split(",")
    else:
        dss = [l.strip() for l in open(a.datasets_file) if l.strip()]
    res = Parallel(n_jobs=a.workers, verbose=5)(delayed(_safe)(a.fit_dir, a.config, d, a.max_seeds) for d in dss)
    per = pd.concat(res, ignore_index=True)
    out = Path(a.fit_dir) / "metrics"
    tag = f"_{a.tag}" if a.tag else ""
    per.to_pickle(out / f"boot_inbag_{a.config}{tag}_per_boot.pkl.gz")
    ok = per[per.get("error").isna()] if "error" in per else per
    summarise(ok).to_csv(out / f"boot_inbag_{a.config}{tag}.csv", index=False)
    print(f"{per.dataset.nunique()} datasets, errors: {per.get('error', pd.Series(dtype=str)).notna().sum()} -> {out}")


if __name__ == "__main__":
    main()

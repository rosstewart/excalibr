"""Out-of-bag log LR+ of every control under strata arms (real data), for scoring in LR space (Cllr) rather than points.

The calibration JSONs (csq_analysis.calibrate --oob) keep only OOB points. This recomposes each arm from the stored
fits (process_component_fits, as calibrate does; the LR+ curves and the prior do not depend on the points mapping or
percentile) and, for each control row (P/LP xor B/LB) that was fitted, takes the bootstraps where it was out of bag
(the fits' val_variant_indices, as calibrate._oob), keeps those with a valid prior (0 < prior < 1, as production
_process_variant_oob), and records its log LR+ (natural log) at PCTS across them plus the OOB median prior.

    python -m csq_analysis.real_llr run <fit_dir> --config S1_m5_R20 --arms pool,pool_gmis,mis_Ball,mis [--datasets ..]

Writes <fit_dir>/llr/<config>/<arm>/<dataset>.pkl.gz: one row per control with dataset, variant_id, row (position in
the layout rows), csq, plp, blb, score, n_oob, oob_prior, prior (full in-bag median), llr_p<q> for q in PCTS. A failed
arm writes a one-row frame with a status column instead.
"""
from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import strata_uni as U

PCTS = (5, 10, 25, 50, 75, 90, 95)


def _arm_res(us, records, arm, st, n_jobs):
    """process_component_fits result of one arm (calibrate._calibrate_arm without points or OOB), or None."""
    from csq_analysis.calibrate import _calibrate_arm
    out, res = _calibrate_arm(us, records, arm, "tavtigian", st, manual_prior=U.arm_options(arm).get("manual_prior"),
                              n_jobs=n_jobs, oob=False)
    return out, res


def oob_llr(us, res, records, K, kw=None):
    """One row per fitted control: OOB log LR+ percentiles and the OOB median prior."""
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.pipeline.variant_evidence import _build_oob_mapping
    fit_rows = np.flatnonzero(us.fitted)
    r = us.rows.iloc[fit_rows]
    ctrl = (r.plp ^ r.blb).to_numpy()
    fss = BasicScoreset(r.score.to_numpy(float), us.onehot, sample_names=list(us.names))
    splits = {}
    for s, rec in records.items():
        x = (rec or {}).get(f"{K}c") or {}
        if "fit" in x:
            val = x.get("val_variant_indices")
            if not val:
                from csq_analysis.fits import regenerate_val
                val = regenerate_val(us, kw or {}, K, s)
            splits[int(s)] = {"val_variant_indices": [int(v) for v in val if ctrl[v]]}
    oob_map = _build_oob_mapping(fss, splits, np.asarray(res["valid_bootstrap_seeds"]))
    pri = np.asarray(res["priors"], float)
    deg = res.get("prior_degenerate")
    deg = np.asarray(deg, bool) if deg is not None and len(deg) == len(pri) else np.zeros(len(pri), bool)
    sr = np.asarray(res["score_range"], float)
    llr = np.asarray(res["log_fp"], float) - np.asarray(res["log_fb"], float)
    order = np.argsort(sr)
    sr, llr = sr[order], llr[:, order]
    x = r.score.to_numpy(float)
    rows = []
    for k, idx in sorted(oob_map.items()):
        idx = np.asarray(idx, int)
        ok = np.isfinite(pri[idx]) & (pri[idx] > 0) & (pri[idx] < 1)
        idx, d = idx[ok], deg[idx][ok]
        rec = dict(row=int(fit_rows[k]), n_oob=len(idx))
        if len(idx):
            rec["oob_prior"] = float(np.nanmedian(pri[idx][~d] if (~d).any() else pri[idx]))
            j = int(np.clip(np.searchsorted(sr, x[k]), 1, len(sr) - 1))
            w = (x[k] - sr[j - 1]) / (sr[j] - sr[j - 1]) if sr[j] > sr[j - 1] else 0.0
            w = float(np.clip(w, 0, 1))
            v = (1 - w) * llr[idx, j - 1] + w * llr[idx, j]
            if np.isfinite(v).any():
                rec.update({f"llr_p{q}": float(p) for q, p in zip(PCTS, np.nanpercentile(v, PCTS))})
        rows.append(rec)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    rr = us.rows.iloc[t.row.to_numpy()]
    for c in ("dataset", "variant_id", "csq", "plp", "blb", "score"):
        t[c] = rr[c].to_numpy()
    t["prior"] = float(res["prior"])
    return t


def _one(fit_dir, cfgname, ds, arms, n_jobs):
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    out = Path(fit_dir) / "llr" / cfgname
    todo = [a for a in arms if not (out / a / f"{ds}.pkl.gz").exists()]
    if not todo:
        return
    records, meta = load_fits(fit_dir, cfgname, ds)
    us, kw = layout(fit_dir, ds, FIT_CONFIGS[config_of(cfgname)], sub_of(cfgname))
    assert us.names == meta["names"], f"{ds}/{cfgname}: strata changed since the fits were made"
    st = production_settings(ds)
    for a in todo:
        try:
            info, res = _arm_res(us, records, a, st, n_jobs)
            t = (oob_llr(us, res, records, st["K"], kw) if res is not None
                 else pd.DataFrame([dict(dataset=ds, status=info.get("status"))]))
        except Exception as e:
            t = pd.DataFrame([dict(dataset=ds, status=f"error: {repr(e)[:300]}")])
        (out / a).mkdir(parents=True, exist_ok=True)
        t.assign(arm=a).to_pickle(out / a / f"{ds}.pkl.gz")


def run(fit_dir, cfgname, arms, workers=8, inner=2, datasets=None):
    from joblib import Parallel, delayed
    logging.disable(logging.WARNING)
    dss = datasets or sorted({p.name.split("__")[0] for p in (Path(fit_dir) / "fits" / cfgname).glob("*.json.gz")})
    Parallel(n_jobs=workers, verbose=5)(delayed(_one)(fit_dir, cfgname, d, arms, inner) for d in dss)


def load(fit_dir, cfgname, arm):
    """All datasets of one arm (rows with a status column are failed arms)."""
    fs = sorted((Path(fit_dir) / "llr" / cfgname / arm).glob("*.pkl.gz"))
    return pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("fit_dir")
    r.add_argument("--config", default="S1_m5_R20")
    r.add_argument("--arms", default="pool,pool_gmis,mis_Ball,mis")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--inner", type=int, default=2)
    r.add_argument("--datasets", default=None)
    a = ap.parse_args()
    run(a.fit_dir, a.config, a.arms.split(","), a.workers, a.inner, a.datasets.split(",") if a.datasets else None)


if __name__ == "__main__":
    main()

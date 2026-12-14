"""Plan 1j analysis: per-consequence all-assayed fits (Mmis, Mmis_Kp1, Mptv) on real data, and the SQ simulation.

Real data (bundle csq_components_20261210, 15 datasets, B 100 x R 20). Every calibration uses bootstrap seeds 0-99 of
its fits, so the strata baseline is the final S1_m5 fit restricted to seeds 0-99 (same budget). In-bag points (pilot
convention; the two-model fallbacks have no out-of-bag form). Calibrations, both mappings:
  strata baselines (final S1_m5_R20/R100, seeds 0-99): mis, mis_Ball, pool, ptv_fix10
  per-consequence single fits: mis on Mmis / Mmis_Kp1 (missense P/LP vs B/LB missense on missense components)
  two-model fallbacks (csq_analysis.calibrate.calibrate_hybrid):
    hybB_<M>   P/LP + gnomAD missense from the per-consequence fit, benign reference from the strata model (mis_Ball)
    hybP_<M>   pooled P/LP from the strata model, B/LB + gnomAD missense from the per-consequence fit
    ptvB       PTV P/LP from Mptv, benign reference from the strata model (pool), fixed prior 0.1
               (the per-consequence PTV fit has no benign rows, so a single-fit PTV calibration is not valid)
Scoring per dataset x mapping x calibration: missense (PTV for ptvB / ptv_fix10) P/LP and B/LB with pathogenic /
benign points, MCC per side at the calibration's own operating point, VUS with pathogenic / benign points and VUS
whose points change vs the strata calibration of the same role. Routing statistic: held-out log-likelihood of the
consequence's unlabelled variants under the per-consequence fit's "assayed|c" stratum, per bootstrap (OOB rows), vs
the same under the all-assayed strata fit (S1_m5_U of strata_assayed_pilot_20261209) when its fits are present.

SQ simulation: runs/*.csv -> |log LR error| on missense by calibration, split by truth / n assayed / missense P/LP n /
B/LB missense n; overstatement and wrong-direction evidence separately (SQ_METRICS).

    python -m csq_analysis.csq_components calib <bundle> [--datasets a,b] [--workers 4] [--inner 4]
    python -m csq_analysis.csq_components score <bundle> [--tag 2026121x]
    python -m csq_analysis.csq_components sq <bundle> [--tag 2026121x]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
ASSAYED = Path("/data/ross/assay_calibration/consequence_paper/strata_assayed_pilot_20261209")
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
MAPPINGS = ("tavtigian", "lp_anchored")
SEEDS = range(100)
M_LABELS = ("Mmis_R20", "Mmis_Kp1_R20")
PTV_LABEL = "Mptv_R20"
BASE_ARMS = ("mis", "mis_Ball", "pool", "ptv_fix10")
PTV_PRIOR = 0.1


def _final_label(ds):
    return "S1_m5_R100" if ds in R100 else "S1_m5_R20"


def _sub(records):
    return {k: v for k, v in records.items() if int(k) in SEEDS}


def _load(fit_dir, lab, ds):
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of, fit_k
    records, meta = load_fits(fit_dir, lab, ds)
    us, kw = layout(fit_dir, ds, FIT_CONFIGS[config_of(lab)], sub_of(lab))
    assert us.names == meta["names"], f"{ds}/{lab}: strata changed since the fits were made"
    return us, _sub(records), fit_k(ds, config_of(lab)), kw


def _compact(cal, res, extra=None):
    out = dict(cal)
    if res is not None:
        out["point_ranges"] = {str(k): (np.asarray(v, float).tolist() if len(v) else []) for k, v in
                               res["point_ranges"].items()}
        out["prior"] = float(res["prior"])
    out.update(extra or {})
    return out


def _dir(st, ds, arm):
    """Decided own-direction rule (Ross 2026-12-07): PTV calibrations in csq_priors.PTV_FLIPPED datasets use the PTV
    direction, not the dataset's (fixed 2026-12-14: before, TP53 Giacomelli p53WT Nutlin3 PTV arms used the dataset's
    direction and their points were artefacts)."""
    from csq_analysis.csq_priors import PTV_FLIPPED
    if ds in PTV_FLIPPED and (arm.startswith("ptv") or arm == "ptvB"):
        return dict(st, flipped=PTV_FLIPPED[ds])
    return st


def calib_one(bundle, ds, inner=4):
    from csq_analysis.calibrate import calibrate_arm, calibrate_hybrid, production_settings
    out = Path(bundle) / "calib_1j"
    st = production_settings(ds)
    srcs = {}
    fl = _final_label(ds)
    us_s, rec_s, K_s, kw_s = _load(FINAL, fl, ds)
    srcs["S1_m5"] = (us_s, rec_s, K_s)
    for lab in M_LABELS + (PTV_LABEL,):
        try:
            us, rec, K, _ = _load(bundle, lab, ds)
        except FileNotFoundError:
            continue
        assert len(us.rows) == len(us_s.rows) and (us.rows.variant_id.to_numpy() == us_s.rows.variant_id.to_numpy()).all(), \
            f"{ds}: {lab} rows differ from the strata fit's rows"
        srcs[lab] = (us, rec, K)
    jobs = [("S1_m5", a) for a in BASE_ARMS] + [(lab, "mis") for lab in M_LABELS if lab in srcs]
    hyb = {}
    for lab in M_LABELS:
        if lab in srcs:
            hyb[f"hybB_{lab}"] = ({0: (lab, "mis"), 2: (lab, "mis"), 1: ("S1_m5", "mis_Ball"), 3: ("S1_m5", "mis_Ball")},
                                  "mis_Ball", None)
            hyb[f"hybP_{lab}"] = ({0: ("S1_m5", "pool"), 1: (lab, "mis"), 2: (lab, "mis")}, "mis", None)
    if PTV_LABEL in srcs:
        # the pipeline needs a population sample even at a fixed prior (not used for it): gnomAD PTV from the PTV
        # fit, or the strata model's population sample where the PTV fit has none (ptvB_g)
        hyb["ptvB"] = ({0: (PTV_LABEL, "ptv_gall"), 2: (PTV_LABEL, "ptv_gall"), 1: ("S1_m5", "pool"),
                        3: ("S1_m5", "pool")}, "pool", PTV_PRIOR)
    for m in MAPPINGS:
        for src, arm in jobs:
            f = out / f"{src}__{arm}" / m / f"{ds}.json"
            if f.exists():
                continue
            us, rec, K = srcs[src]
            from csq_analysis import strata_uni as U
            mp = U.arm_options(arm).get("manual_prior")
            try:
                cal, res = calibrate_arm(us, rec, arm, m, dict(_dir(st, ds, arm), K=K), manual_prior=mp, n_jobs=inner,
                                         return_res=True)
                cal = _compact(cal, res, dict(source=src, n_seeds=len(rec)))
            except Exception as e:
                cal = dict(status=f"error: {repr(e)[:300]}")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(cal))
        for name, (ra, bm_arm, mp) in hyb.items():
            f = out / name / m / f"{ds}.json"
            if f.exists():
                continue
            use = {k: srcs[k] for k in sorted({v[0] for v in ra.values()})}
            try:
                try:
                    cal, res = calibrate_hybrid(use, ra, m, _dir(st, ds, name), bm_arm, manual_prior=mp, n_jobs=inner,
                                                name=name)
                except ValueError as e:
                    if name != "ptvB" or "population" not in str(e):
                        raise
                    ra = {**ra, 2: ("S1_m5", "pool")}
                    use = {k: srcs[k] for k in sorted({v[0] for v in ra.values()})}
                    cal, res = calibrate_hybrid(use, ra, m, _dir(st, ds, name), bm_arm, manual_prior=mp, n_jobs=inner,
                                                name=name)
                    cal["population_from"] = "strata pool"
                cal = _compact(cal, res, dict(role_arms={str(k): v for k, v in ra.items()}))
            except Exception as e:
                cal = dict(status=f"error: {repr(e)[:300]}")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(cal))
    return ds


def heldout_ll(bundle, ds):
    """Per bootstrap: mean log density of the consequence's unlabelled out-of-bag rows under that fit's
    'assayed|<c>' stratum mixture. Per-consequence fits (Mmis, Mptv) and, if present, the all-assayed strata fit
    (S1_m5_U_R20 of the all-assayed pilot). Returns rows (dataset, fit, csq, seed, n_rows, mean_ll)."""
    import scipy.stats as sps
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, fit_k
    out = []
    cands = [(Path(bundle), "Mmis_R20", "missense"), (Path(bundle), "Mmis_Kp1_R20", "missense"),
             (Path(bundle), "Mptv_R20", "PTV")]
    for lab in ("S1_m5_U_R20", "S1_m5_U_Kp1_R20"):
        if (ASSAYED / "fits" / lab).exists():
            cands += [(ASSAYED, lab, "missense"), (ASSAYED, lab, "PTV")]
    for fit_dir, lab, csq in cands:
        try:
            records, meta = load_fits(fit_dir, lab, ds)
        except FileNotFoundError:
            continue
        us, _ = layout(fit_dir, ds, FIT_CONFIGS[config_of(lab)])
        names = list(us.names)
        st = [i for i, n in enumerate(names) if n == f"assayed|{csq}"]
        if not st:
            continue
        j = st[0]
        fit_rows = np.flatnonzero(us.fitted)
        x_fit = us.rows.score.to_numpy(float)[fit_rows]
        in_st = np.asarray(us.onehot)[:, j].astype(bool)
        K = fit_k(ds, config_of(lab))
        for s, rec in _sub(records).items():
            r = (rec or {}).get(f"{K}c") or {}
            if "fit" not in r:
                continue
            val = np.asarray(r.get("val_variant_indices") or [], int)
            val = val[in_st[val]]
            if not len(val):
                continue
            params = r["fit"]["component_params"]
            w = np.asarray(r["fit"]["weights"], float)[j]
            dens = np.zeros(len(val))
            for k, p in enumerate(params):
                a, loc, scale = (p if len(p) == 3 else (0.0, p[0], p[1]))
                dens += w[k] * sps.skewnorm.pdf(x_fit[val], a, loc, scale)
            out.append(dict(dataset=ds, fit=lab, csq=csq, seed=int(s), n_rows=len(val),
                            mean_ll=float(np.mean(np.log(np.clip(dens, 1e-300, None))))))
    return out


def _points(cal, x):
    from src.assay_calibration.fit_utils.fit import assign_points
    if not cal or cal.get("status") != "ok" or "point_ranges" not in cal:
        return None
    rg = {int(k): [(float(a), float(b)) for a, b in v] for k, v in cal["point_ranges"].items() if v}
    p = np.full(len(x), np.nan)
    fin = np.isfinite(x)
    p[fin] = np.asarray(assign_points(x[fin], rg), float)
    return p


def _mcc(tp, fn, fp, tn):
    d = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d > 0 else np.nan


# calibration -> (consequence it calibrates, strata calibration it is compared with)
ROLES = {"S1_m5__mis": ("missense", None), "S1_m5__mis_Ball": ("missense", None), "S1_m5__pool": ("missense", None),
         "S1_m5__ptv_fix10": ("PTV", None), "ptvB": ("PTV", "S1_m5__ptv_fix10")}
for _l in M_LABELS:
    ROLES[f"{_l}__mis"] = ("missense", "S1_m5__mis")
    ROLES[f"hybB_{_l}"] = ("missense", "S1_m5__mis_Ball")
    ROLES[f"hybP_{_l}"] = ("missense", "S1_m5__pool")


def score(bundle, tag):
    from csq_analysis.fits import ROWS_FILE
    b = Path(bundle)
    rows = pd.read_pickle(b / ROWS_FILE)
    dss = json.loads((b / "bundle.json").read_text())["datasets"]
    recs, var = [], []
    for ds in dss:
        r = rows[rows.dataset == ds].reset_index(drop=True)
        x = r.score.to_numpy(float)
        for m in MAPPINGS:
            pts = {}
            for name in ROLES:
                f = b / "calib_1j" / name / m / f"{ds}.json"
                if f.exists():
                    p = _points(json.loads(f.read_text()), x)
                    if p is not None:
                        pts[name] = p
            for name, p in pts.items():
                csq, ref = ROLES[name]
                c = r.csq.eq(csq).to_numpy(bool)
                plp = (r.plp & ~r.blb).to_numpy(bool) & c
                blb = (r.blb & ~r.plp).to_numpy(bool) & c
                vus = (~r.plp & ~r.blb).to_numpy(bool) & c
                tp, fn = int((p[plp] >= 1).sum()), int((p[plp] < 1).sum())
                fp, tn = int((p[blb] >= 1).sum()), int((p[blb] < 1).sum())
                btp, bfn = int((p[blb] <= -1).sum()), int((p[blb] > -1).sum())
                bfp, btn = int((p[plp] <= -1).sum()), int((p[plp] > -1).sum())
                row = dict(dataset=ds, mapping=m, calibration=name, csq=csq, n_plp=int(plp.sum()), n_blb=int(blb.sum()),
                           n_vus=int(vus.sum()), plp_path=tp, plp_benign=bfp, blb_path=fp, blb_benign=btp,
                           mcc_path=_mcc(tp, fn, fp, tn), mcc_benign=_mcc(btp, bfn, bfp, btn),
                           vus_path=int((p[vus] >= 1).sum()), vus_benign=int((p[vus] <= -1).sum()))
                if ref and ref in pts:
                    d = p - pts[ref]
                    row.update(ref=ref, vus_changed=int((d[vus] != 0).sum()), vus_up=int((d[vus] > 0).sum()),
                               vus_down=int((d[vus] < 0).sum()), ctl_changed=int((d[plp | blb] != 0).sum()))
                recs.append(row)
            if pts:
                v = r[["dataset", "variant_id", "csq", "plp", "blb", "score"]].copy()
                v["mapping"] = m
                for name, p in pts.items():
                    v[name] = p
                var.append(v)
    by = pd.DataFrame(recs)
    out = FINAL / "metrics/recommend"
    by.to_csv(out / f"csq_components_by_dataset_{tag}.csv", index=False)
    if var:
        pd.concat(var, ignore_index=True).to_pickle(out / f"csq_components_variants_{tag}.pkl")
    ll = [x for ds in dss for x in heldout_ll(bundle, ds)]
    if ll:
        pd.DataFrame(ll).to_csv(out / f"csq_components_heldout_ll_{tag}.csv", index=False)
    if len(by):
        cols = ["plp_path", "plp_benign", "blb_path", "blb_benign", "vus_path", "vus_benign", "vus_changed",
                "vus_up", "vus_down"]
        print(by.groupby(["mapping", "calibration"])[[c for c in cols if c in by]].sum().to_string())
    return by


# |log LR error| (all / tail), posterior error and overstatement, points overstated on true pathogenic / benign,
# true pathogenic with benign evidence / pathogenic evidence and true benign with benign / pathogenic evidence
SQ_METRICS = ("llr_mae", "llr_mae_tail", "post_mae", "post_over", "pts_over_path", "pts_over_ben", "path_benev",
              "path_pathev", "ben_benev", "ben_pathev")


def sq(bundle, tag):
    """SQ runs -> long table (cell factors, calibration, mapping, metric) and a summary of mean |log LR error|."""
    b = Path(bundle)
    fs = sorted((b / "runs").glob("SQ__*.csv"))
    if not fs:
        print("no SQ runs")
        return None
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df = df[df.status.eq("ok")]
    keys = ["cell_id", "rep", "sq_truth", "sq_nassayed", "sy_nplp", "sq_nblb"]
    mets = [c for c in df.columns if c.split("__")[-1] in ("missense_" + m for m in SQ_METRICS)]
    long = df[keys + mets].melt(id_vars=keys, var_name="col", value_name="value")
    sp = long.col.str.split("__", expand=True)
    long["calibration"], long["mapping"], long["metric"] = sp[0], sp[1], sp[2].str.replace("missense_", "", regex=False)
    long = long.drop(columns="col")
    out = FINAL / "metrics/recommend"
    long.to_csv(out / f"sq_long_{tag}.csv.gz", index=False)
    s = (long[long.metric.eq("llr_mae")].groupby(["mapping", "sq_truth", "sy_nplp", "sq_nblb", "calibration"])
         .value.mean().unstack("calibration"))
    s.to_csv(out / f"sq_summary_{tag}.csv")
    print(f"{len(fs)} runs, {df.cell_id.nunique()} cells")
    print(s.round(3).to_string())
    return long


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib")
    c.add_argument("bundle")
    c.add_argument("--datasets", default=None)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--inner", type=int, default=4)
    for n in ("score", "sq"):
        s = sub.add_parser(n)
        s.add_argument("bundle")
        s.add_argument("--tag", default="pilot")
    a = ap.parse_args()
    if a.cmd == "calib":
        from joblib import Parallel, delayed
        dss = a.datasets.split(",") if a.datasets else json.loads((Path(a.bundle) / "bundle.json").read_text())["datasets"]
        Parallel(n_jobs=a.workers, verbose=5)(delayed(calib_one)(a.bundle, d, a.inner) for d in dss)
    elif a.cmd == "score":
        score(a.bundle, a.tag)
    else:
        sq(a.bundle, a.tag)


if __name__ == "__main__":
    main()

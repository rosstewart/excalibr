"""Calibrate paper arms from strata fits: compose -> production process_component_fits, under both mappings.

For each (fit config, dataset, arm, mapping) writes calib/<config>/<arm>/<mapping>/<dataset>.json with the prior
(median and 5/95%), point ranges, the gamma_hat diagnostic, the composite sizes and the fits kept. In-bag only here
by default (pilots); --oob adds every control's out-of-bag points (production _compute_oob_evidence on the fitted
rows with the fits' stored splits), stored under "oob" in the same JSON.

Per-dataset settings follow the production calibration: K (dataset config), benign_method (production, unless the
arm fixes it), liberal_monotonicity; mappings tavtigian (clinician-facing) and lp_anchored (internal). A mapping
label '<mapping>@p<p>' uses the p / 100 - p bootstrap percentiles instead of 5 / 95 (e.g. tavtigian@p50: medians).

    python -m csq_analysis.calibrate run <fit_dir> --configs S1_m5 --arms pool,mis [--mappings tavtigian,lp_anchored]
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path

import numpy as np

from csq_analysis import strata_uni as U

MAPPINGS = ("tavtigian", "lp_anchored", "lp_anchored_lb50")


def production_settings(ds):
    from analysis import config as acfg
    from csq_analysis import config as C
    K, bm = C.dataset_k(ds)
    f = glob.glob(f"{acfg.OUTPUT_DIR}/{ds}/*_calibration.json")
    cal = json.load(open(f[0])) if f else {}
    return dict(K=K, benign_method=cal.get("benign_method", bm),
                liberal_monotonicity=bool(cal.get("liberal_monotonicity", 1)),
                clinvar_release="2018" if (cal.get("clinvar_2018") or ds.endswith("_clinvar_2018")) else "2025",
                # the dataset's production score direction, so composed arms don't re-guess it from their own P/LP
                # mean (e.g. RHO Wan PTV P/LP: 5 of 9 score above the benign mean -> PTV arm inverted; 2026-12-07)
                flipped=None if cal.get("scoreset_flipped") is None else bool(cal["scoreset_flipped"]))


def _benign_method(arm, roles, prod_bm):
    bm = U.ARMS[arm][1] or prod_bm
    has_b, has_s = 1 in roles, 3 in roles
    if bm == "avg" and not has_s:
        bm = "benign"
    if bm == "avg" and not has_b:
        bm = "synonymous"
    if bm == "benign" and not has_b and has_s:
        bm = "synonymous"
    if bm == "synonymous" and not has_s and has_b:
        bm = "benign"
    return bm


def _oob(us, res, records, K, cfg, lg, kw=None):
    """Out-of-bag points of every control row (P/LP xor B/LB) under this arm's calibration.

    Fit records store their OOB rows as positions among the FITTED rows (us.fitted), so production
    _compute_oob_evidence runs unchanged on a scoreset of the fitted rows, with the splits restricted to control
    rows. OOB-ness is a property of the fit, not the arm: every arm composed from one fit shares its splits, so a
    control is held out of the shared components and of every composite in the same bootstraps.
    Returns {"rows": positions in us.rows, "points": OOB points, "n_oob": OOB bootstraps used}."""
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.pipeline.variant_evidence import _compute_oob_evidence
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
    out = _compute_oob_evidence(fss, res, splits, cfg, logger=lg)
    pos = {int(k.rsplit("_", 1)[1]): v for k, v in out.items()}
    keys = sorted(pos)
    return dict(rows=[int(fit_rows[k]) for k in keys], points=[int(pos[k]["points"]) for k in keys],
                n_oob=[int(pos[k]["n_oob"]) for k in keys])


def split_mapping(mapping):
    """'tavtigian' -> ('tavtigian', None); 'tavtigian@p50' -> ('tavtigian', 50.0): the mapping label may carry the
    conservative bootstrap percentile (pathogenic side p, benign side 100 - p; default 5/95). The label is the
    output folder, so metrics / compare take it as --mapping unchanged."""
    if "@p" in mapping:
        m, p = mapping.split("@p")
        return m, min(float(p), 49.99)          # production needs pathogenic < benign percentile: p50 = 49.99 / 50.01
    return mapping, None


def calibrate_arm(us, records, arm, mapping, settings, manual_prior=None, n_jobs=8, oob=False, kw=None,
                  return_res=False):
    """records: {seed: {"<K>c": record}} from csq_analysis.fits. Returns a compact calibration dict, plus the
    controls' out-of-bag points when oob (fits must carry val_variant_indices). return_res: (compact, full
    process_component_fits result or None), for evaluation against truth (csq_analysis.sim)."""
    out = _calibrate_arm(us, records, arm, mapping, settings, manual_prior, n_jobs, oob, kw)
    return out if return_res else out[0]


def _lr_side(res, frac=0.02):
    """Side of the score range ('low' / 'high') where the median-over-bootstraps log LR+ is higher, averaged over the
    outer `frac` of the score grid at each end; None if no curve or a tie."""
    if res is None or res.get("score_range") is None:
        return None
    sr = np.asarray(res["score_range"], float)
    llr = np.nanmedian(np.asarray(res["log_fp"], float) - np.asarray(res["log_fb"], float), axis=0)
    o = np.argsort(sr)
    llr = llr[o]
    k = max(1, int(frac * len(llr)))
    lo, hi = np.nanmean(llr[:k]), np.nanmean(llr[-k:])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo == hi:
        return None
    return "low" if lo > hi else "high"


def _calibrate_arm(us, records, arm, mapping, settings, manual_prior=None, n_jobs=8, oob=False, kw=None):
    import tempfile
    from src.assay_calibration.fit_utils.strata import compose_weights
    from src.assay_calibration.pipeline.config import PipelineConfig
    from src.assay_calibration.pipeline.visualize import process_component_fits
    from csq_analysis.varms import VIRTUAL
    K = settings["K"]
    spec = VIRTUAL.get(arm)                      # virtual arm (2026-12-09): base arm + per-fit composite transform
    base = spec["base"] if spec else arm
    ss, idx, roles = U.arm_scoreset(us, base)
    if 0 not in roles:
        return dict(status="no P/LP composite"), None
    M = us.composition(base)[roles]
    ctx = spec["prep"](us, records, K, M, roles) if spec and spec.get("prep") else None
    fits, seeds = [], []
    for s, rec in sorted(records.items(), key=lambda kv: int(kv[0])):
        r = rec.get(f"{K}c") if rec else None
        if not r or "fit" not in r:
            continue
        W = np.asarray(r["fit"]["weights"], float)
        fit = {k: v for k, v in r["fit"].items() if k not in ("weights", "val_variant_indices", "train_variant_indices")}
        fit["weights"] = compose_weights(W, M)
        if spec and spec.get("post"):
            fit["weights"] = spec["post"](fit["weights"], W, roles, ctx)
        fits.append({"fit": fit})
        seeds.append(int(s))
    if not fits:
        return dict(status="no fits"), None
    bm = (spec.get("bm") if spec else None) or _benign_method(base, roles, settings["benign_method"])
    acmg, pct = split_mapping(mapping)
    lg = logging.getLogger(f"csq.{us.dataset}.{arm}")
    lg.setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig(dataset_csv="", dataset_name=us.dataset, output_dir=tmp, components=[K], benign_method=bm,
                             use_median_prior=True, use_2c_equation=False, point_values=list(range(1, 9)),
                             n_jobs=n_jobs, acmg_mapping_method=acmg, manual_prior=manual_prior,
                             **({} if pct is None else dict(pathogenic_percentile=pct, benign_percentile=100 - pct)),
                             liberal_monotonicity=settings["liberal_monotonicity"],
                             clinvar_release=settings["clinvar_release"],
                             keep_extreme_prior_fits=bool(U.arm_options(arm).get("keep_extreme")),
                             scoreset_flipped_override=settings.get("flipped"),
                             **((spec or {}).get("cfg") or {}))
        res = process_component_fits(fits=fits, scoreset=ss, config=cfg, n_c=K, logger=lg,
                                     bootstrap_seeds=np.asarray(seeds))
        # Score direction (2026-12-07): every arm uses the dataset's production direction (settings["flipped"]);
        # production's own mean-score guess fails on bimodal P/LP (RHO Wan PTV P/LP: 5 of 9 above the benign mean ->
        # inverted points). Diagnostic only: the end of the score range where this arm's median LR+ curve is higher.
        # A consequence whose curve points the other way (TP53 Giacomelli WT Nutlin PTV P/LP score low while missense
        # score high) is flagged, not flipped (Ross decides whether arms may have their own direction).
        lr_side = _lr_side(res)
        oob_pts = _oob(us, res, records, K, cfg, lg, kw) if (oob and res is not None) else None
    if res is None:
        return dict(status="no valid priors", dataset=us.dataset, arm=arm, mapping=mapping, n_fits=len(fits)), None
    pri = np.asarray(res.get("priors"), float) if res.get("priors") is not None else np.array([])
    pri = pri[np.isfinite(pri)]
    return dict(status="ok", dataset=us.dataset, arm=arm, mapping=mapping, K=K, benign_method=bm,
                **({"virtual_ctx": {k: v for k, v in ctx.items() if isinstance(v, float)}} if ctx else {}),
                scoreset_flipped=settings.get("flipped"), lr_side=lr_side,
                direction_conflict=(lr_side is not None and settings.get("flipped") is not None
                                    and lr_side != ("high" if settings["flipped"] else "low")),
                manual_prior=manual_prior,
                n_composite={U.ROLES[i]: int(M[j].sum()) for j, i in enumerate(roles)},
                prior=float(res["prior"]), prior_p5=float(np.percentile(pri, 5)) if len(pri) else None,
                prior_p95=float(np.percentile(pri, 95)) if len(pri) else None,
                frac_prior_extreme=float(np.mean((pri <= 1e-3) | (pri >= 1 - 1e-3))) if len(pri) else None,
                point_ranges={str(k): v for k, v in res["point_ranges"].items()},
                pct_bootstraps_kept=res.get("pct_bootstraps_kept"), n_fits=len(fits),
                **{k: res.get(k) for k in res if str(k).startswith("gamma_hat_diagnostic")},
                **({"oob": oob_pts} if oob_pts is not None else {})), res


def calibrate_hybrid(sources, role_arms, mapping, settings, bm_arm, manual_prior=None, n_jobs=1, name="hybrid"):
    """Calibration whose composites come from DIFFERENT fits (Ross 2026-12-10: a consequence's own-component fit for
    the sides with enough labels, the strata model's pooled density for the others). sources: {src: (us, records, K)}
    with layouts over the same rows (same row order); role_arms: {role index (0 P, 1 B, 2 g, 3 s): (src, arm)},
    roles left out are empty. Each bootstrap seed present in every source gives one combined record: the sources'
    components side by side (K = sum of the K's), each composite weighted only on its own source's components (zeros
    on the others), so production process_component_fits evaluates f_P and f_B from their own fits. Seeds pair by
    index (independent resamples per fit). bm_arm: the arm whose benign method applies. Returns (compact, res)."""
    import tempfile
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.strata import compose_weights
    from src.assay_calibration.pipeline.config import PipelineConfig
    from src.assay_calibration.pipeline.visualize import process_component_fits
    srcs = list(sources)
    off = np.cumsum([0] + [sources[k][2] for k in srcs])
    Ktot = int(off[-1])
    us0 = sources[srcs[0]][0]
    n = len(us0.rows)
    mask = np.zeros((n, len(U.ROLES)), bool)
    for r, (src, arm) in role_arms.items():
        us = sources[src][0]
        assert len(us.rows) == n, "hybrid sources must share rows"
        recs_ = us.rows.to_dict("records")
        mask[:, r] = [U._role_in(arm, U.ROLES[r], f, fitted=bool(fi)) for f, fi in zip(recs_, us.fitted)]
    roles = [i for i in range(len(U.ROLES)) if mask[:, i].any()]
    if 0 not in roles:
        return dict(status="no P/LP composite"), None
    keep = mask[:, roles].any(1)
    ss = BasicScoreset(us0.rows.score.to_numpy(float)[keep], mask[keep], sample_names=[U.ROLE_NAMES[x] for x in U.ROLES])
    Ms = {r: sources[src][0].composition(arm)[r:r + 1] for r, (src, arm) in role_arms.items() if r in roles}
    seeds_all = [set(int(k) for k, v in sources[k2][1].items() if v and f"{sources[k2][2]}c" in v
                     and "fit" in v[f"{sources[k2][2]}c"]) for k2 in srcs]
    common = sorted(set.intersection(*seeds_all))
    fits, seeds = [], []
    for sd in common:
        recs = {k: sources[k][1][str(sd)][f"{sources[k][2]}c"]["fit"] for k in srcs}
        params = sum((list(recs[k]["component_params"]) for k in srcs), [])
        Wc = np.zeros((len(roles), Ktot))
        ok = True
        for j, r in enumerate(roles):
            src = role_arms[r][0]
            w = compose_weights(np.asarray(recs[src]["weights"], float), Ms[r])[0]
            if not np.isfinite(w).all():
                ok = False
                break
            i0 = srcs.index(src)
            Wc[j, off[i0]:off[i0 + 1]] = w
        if not ok:
            continue
        xl = np.array([recs[k]["xlims"] for k in srcs], float)
        fits.append({"fit": {"component_params": params, "weights": Wc,
                             "xlims": [float(xl[:, 0].min()), float(xl[:, 1].max())]}})
        seeds.append(sd)
    if not fits:
        return dict(status="no fits"), None
    bm = _benign_method(bm_arm, roles, settings["benign_method"])
    acmg, pct = split_mapping(mapping)
    lg = logging.getLogger(f"csq.{us0.dataset}.{name}")
    lg.setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig(dataset_csv="", dataset_name=us0.dataset, output_dir=tmp, components=[Ktot],
                             benign_method=bm, use_median_prior=True, use_2c_equation=False,
                             point_values=list(range(1, 9)), n_jobs=n_jobs, acmg_mapping_method=acmg,
                             manual_prior=manual_prior,
                             **({} if pct is None else dict(pathogenic_percentile=pct, benign_percentile=100 - pct)),
                             liberal_monotonicity=settings["liberal_monotonicity"],
                             clinvar_release=settings["clinvar_release"],
                             scoreset_flipped_override=settings.get("flipped"))
        res = process_component_fits(fits=fits, scoreset=ss, config=cfg, n_c=Ktot, logger=lg,
                                     bootstrap_seeds=np.asarray(seeds))
    if res is None:
        return dict(status="no valid priors", n_fits=len(fits)), None
    return dict(status="ok", arm=name, mapping=mapping, K=Ktot, benign_method=bm, n_fits=len(fits),
                prior=float(res["prior"])), res


def _one(fit_dir, cfgname, ds, arms, mappings, n_jobs, oob=False):
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    out = Path(fit_dir) / "calib" / cfgname
    def done(a, m):
        f = out / a / m / f"{ds}.json"
        if not f.exists():
            return False
        r = json.loads(f.read_text())
        return not oob or "oob" in r or r.get("status") != "ok"      # an in-bag-only file is redone for --oob
    todo = [(a, m) for a in arms for m in mappings if not done(a, m)]
    if not todo:
        return
    records, meta = load_fits(fit_dir, cfgname, ds)
    us, kw = layout(fit_dir, ds, FIT_CONFIGS[config_of(cfgname)], sub_of(cfgname))
    assert us.names == meta["names"], f"{ds}/{cfgname}: strata changed since the fits were made"
    st = production_settings(ds)
    from csq_analysis.fits import fit_k
    st["K"] = fit_k(ds, config_of(cfgname))     # production K + the config's k_plus (all-assayed pilot)
    # arms whose prior is fixed at another arm's prior run after it
    todo.sort(key=lambda am: bool(U.arm_options(am[0]).get("manual_prior_from")))
    for a, m in todo:
        src = U.arm_options(a).get("manual_prior_from")
        mp = U.arm_options(a).get("manual_prior")
        if src:
            base = load(fit_dir, cfgname, src, m, ds)
            if base is None:
                base = calibrate_arm(us, records, src, m, st, n_jobs=n_jobs, oob=oob, kw=kw)
                (out / src / m).mkdir(parents=True, exist_ok=True)
                (out / src / m / f"{ds}.json").write_text(json.dumps(base))
            mp = base.get("prior") if base.get("status") == "ok" else None
        try:
            r = (calibrate_arm(us, records, a, m, st, manual_prior=mp, n_jobs=n_jobs, oob=oob, kw=kw) if (mp or not src)
                 else dict(status=f"no {src} prior", dataset=ds, arm=a, mapping=m))
        except Exception as e:
            r = dict(status=f"error: {repr(e)[:300]}", dataset=ds, arm=a, mapping=m)
        f = out / a / m / f"{ds}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r))


def run(fit_dir, configs, arms, mappings, workers=8, inner=8, datasets=None, oob=False):
    from joblib import Parallel, delayed
    bundle = json.loads((Path(fit_dir) / "bundle.json").read_text())
    dss = datasets or bundle["datasets"]
    configs = [c for c in configs if any((Path(fit_dir) / "fits" / c).glob("*.json.gz"))] or configs
    # labels may cover a subset of datasets (restart panel, downsampling): only (label, dataset) pairs with fits
    jobs = [(c, d) for c in configs for d in dss if any((Path(fit_dir) / "fits" / c).glob(f"{d}__*.json.gz"))]
    Parallel(n_jobs=workers, verbose=5)(delayed(_one)(fit_dir, c, d, arms, mappings, inner, oob) for c, d in jobs)


def load(fit_dir, cfgname, arm, mapping, ds):
    f = Path(fit_dir) / "calib" / cfgname / arm / mapping / f"{ds}.json"
    return json.loads(f.read_text()) if f.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("fit_dir")
    r.add_argument("--configs", default="S1_m5")
    r.add_argument("--arms", default=",".join(U.ARMS))
    r.add_argument("--mappings", default=",".join(MAPPINGS))
    r.add_argument("--datasets", default=None)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--inner", type=int, default=8)
    r.add_argument("--oob", action="store_true", help="also out-of-bag points of every control (final runs)")
    a = ap.parse_args()
    run(a.fit_dir, a.configs.split(","), a.arms.split(","), a.mappings.split(","), a.workers, a.inner,
        a.datasets.split(",") if a.datasets else None, a.oob)


if __name__ == "__main__":
    main()

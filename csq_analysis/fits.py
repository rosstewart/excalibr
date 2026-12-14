"""Strata-model bootstrap fits for the consequence paper: task bundles (make) and workers (run).

One task = one (fit configuration, dataset, block of bootstrap seeds). Fits use the production univariate fitter
(Fit.run, check_monotonic, master_seed 0, the dataset's production K) on the strata one-hot of csq_analysis.strata_uni.
Each task writes fits/<config>/<dataset>__<s0>-<s1>.json.gz = {seed: {"<K>c": record}} (production record shape, so
composition and calibration reuse production code), and the stratum layout once per (config, dataset) under strata/.

Fit configurations (plan F1-F4, F7):
    S1_m5     stratum bootstrap, thin strata (< 5) merged into a same-role sibling (default)
    S1_m1     stratum bootstrap, no merging
    S1_m10    stratum bootstrap, merge below 10
    S0_m5     composite (ExCALIBR-equivalent) resampling of the pooled composites
    S2n{3,5,10}_m1   no fit merging; strata below n resampled jointly with their same-role sibling
Restart budget is per bundle (--R); the restart pilot uses a dataset panel (--datasets).

    python -m csq_analysis.fits make <out> --configs S1_m5,S0_m5 --B 100 --R 20 [--datasets a,b] [--per-task 10]
    python -m csq_analysis.fits merge <out> <bundle_a> <bundle_b> ... [--n-index 50]   (one job dir for several
        bundles; csq_analysis.sim bundles may be included, their tasks run from the same array)
    python -m csq_analysis.fits run <out> --index 0 --per-index 16 --workers 16
Outputs are keyed by label = <config>_R<restarts>, so restart variants of one config never collide.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

FIT_CONFIGS = {
    "S1_m5": dict(min_stratum=5),
    "S1_m1": dict(min_stratum=1),
    "S1_m10": dict(min_stratum=10),
    "S0_m5": dict(min_stratum=5, scheme="composite"),
    "S2n3_m1": dict(min_stratum=1, scheme="groups", n_min=3),
    "S2n5_m1": dict(min_stratum=1, scheme="groups", n_min=5),
    "S2n10_m1": dict(min_stratum=1, scheme="groups", n_min=10),
}
# all-assayed pilot (Ross 2026-12-09): unlabeled assayed rows as extra strata (unlabeled=True), optionally capped
# (aux_lambda: the capped group's total M-step pull = lambda x the full-weight group's row count, never upweighted;
# aux_full: which rows keep full weight, "cg" = clinical (P/LP or B/LB) + gnomAD, "c" = clinical only (gnomAD-only and
# synonymous rows capped with the unlabeled), "cgs" = clinical + gnomAD + synonymous; everything else is capped), and
# extra components (k_plus: K = production K + k_plus).
AUX_FULL = {"cg": ("plp", "blb", "pop"), "c": ("plp", "blb"), "cgs": ("plp", "blb", "pop", "syn")}
for _kp in (0, 1, 2):
    _ks = f"_Kp{_kp}" if _kp else ""
    if _kp:
        FIT_CONFIGS[f"S1_m5{_ks}"] = dict(min_stratum=5, k_plus=_kp)
    FIT_CONFIGS[f"S1_m5_U{_ks}"] = dict(min_stratum=5, unlabeled=True, k_plus=_kp)
    for _full in AUX_FULL:
        for _lam in (0.5, 1.0):
            FIT_CONFIGS[f"S1_m5_U{_full}{int(_lam * 100)}{_ks}"] = dict(min_stratum=5, unlabeled=True, k_plus=_kp,
                                                                     aux_lambda=_lam, aux_full=_full)
# consequence-specific components (plan 1j, Ross 2026-12-10): fit only consequence c's rows + the default benign
# reference samples (strata_uni.build csq_keep). _L = labeled only (isolates dropping the other consequences);
# without _L also c's unlabeled assayed variants (uncapped: an unselected sample of c's score distribution).
for _c, _tag in (("missense", "mis"), ("PTV", "ptv")):
    FIT_CONFIGS[f"S1_m5_C{_tag}_L"] = dict(min_stratum=5, csq_keep=_c)
    for _kp in (0, 1):
        FIT_CONFIGS[f"S1_m5_C{_tag}" + (f"_Kp{_kp}" if _kp else "")] = dict(min_stratum=5, unlabeled=True,
                                                                        csq_keep=_c, k_plus=_kp)
# Consequence component pool (plan 1j option C2 as Ross specified it, 2026-12-10): per bootstrap, (1) the components
# are fitted to every assayed variant of consequence c (labeled or not, one sample; nothing of other consequences and
# no benign reference), then (2) every stratum's mixing weights are estimated with those components frozen
# (fixed-density EM), so P/LP_c, B/LB_c, gnomAD_c and the reference samples all get weights on c's own components.
# Layout: unlabeled=True (all scored rows), min_stratum=1 (no merging, so no stratum mixes consequences). The record
# has the production shape (weights = strata x K), so every arm composes and calibrates unchanged; arms built on
# other consequences' samples there are those samples re-weighted on c's components (the one-model fallback).
for _c, _tag in (("missense", "mis"), ("PTV", "ptv")):
    for _kp in (0, 1):
        FIT_CONFIGS[f"P{_tag}" + (f"_Kp{_kp}" if _kp else "")] = dict(min_stratum=1, unlabeled=True, pool_csq=_c,
                                                                      k_plus=_kp)
# Per-consequence all-assayed fit (Ross 2026-12-10, replaces the staged P configs above as the design): the standard
# strata model on consequence c's rows only, using all assayed (strata_uni.build csq_keep + csq_only):
# c's unlabeled assayed variants (labeled ones excluded, each row in one stratum) + P/LP_c + B/LB_c + gnomAD_c, every
# sample's weights estimated throughout. The staged P configs differ only in splitting the labeled rows among the
# components with the pooled weights while fitting (kept as a comparator, not in any bundle).
for _c, _tag in (("missense", "mis"), ("PTV", "ptv")):
    for _kp in (0, 1):
        FIT_CONFIGS[f"M{_tag}" + (f"_Kp{_kp}" if _kp else "")] = dict(min_stratum=5, unlabeled=True, csq_keep=_c,
                                                                      csq_only=True, k_plus=_kp)
# K - 1 per-consequence fits (Ross 2026-12-13, SK real-data counterpart): a single consequence may need fewer components
# than the pooled data (e.g. PTVs: normal + LoF); with the K and K + 1 fits, held-out likelihood picks K per consequence.
# Only for datasets whose production K is >= 3 (K - 1 >= 2).
for _c, _tag in (("missense", "mis"), ("PTV", "ptv")):
    FIT_CONFIGS[f"M{_tag}_Km1"] = dict(min_stratum=5, unlabeled=True, csq_keep=_c, csq_only=True, k_plus=-1)
ROWS_FILE = "rows.pkl"


def fit_k(ds, cfg_name):
    """Number of components of a fit configuration on a dataset: production K + the config's k_plus."""
    from csq_analysis import config as C
    # STRATA_K_OVERRIDE applies to the final strata model (S1_m5) only; pilots and per-consequence fits were made at
    # production K (+ k_plus)
    return C.dataset_k(ds, production=cfg_name != "S1_m5")[0] + int(FIT_CONFIGS.get(cfg_name, {}).get("k_plus", 0))


def aux_weights(us, cfg):
    """sample_proportions over strata for a capped all-assayed config (None if uncapped): full-weight strata keep
    p_s = n_s; capped strata get p_s = f n_s with f = min(1, lambda N_full / N_capped). With anchor_weight_scale the
    capped rows keep per-row weight 1 and full-weight rows get 1 / f (only the ratio matters for the component
    means; the ridge / low-mass guards then see the full-weight rows' count inflated by 1 / f)."""
    lam = cfg.get("aux_lambda")
    if lam is None:
        return None
    cols = AUX_FULL[cfg["aux_full"]]
    r = us.rows[us.fitted]
    full_row = r[list(cols)].any(axis=1).to_numpy()
    st = us.stratum[us.fitted]
    S = len(us.names)
    full = np.zeros(S, bool)
    for c in range(S):
        v = full_row[st == c]
        if len(v) and v.any() != v.all():
            raise ValueError(f"stratum {us.names[c]} mixes full-weight and capped rows")
        full[c] = bool(len(v) and v.all())
    n = np.asarray(us.counts, float)
    n_full, n_cap = n[full].sum(), n[~full].sum()
    f = 1.0 if n_cap == 0 else min(1.0, lam * n_full / n_cap)
    p = np.where(full, n, f * n)
    return dict(sample_proportions=p.tolist(), anchor_weight_scale=True, weighted_val_ll=True), dict(
        f=f, n_full=int(n_full), n_capped=int(n_cap), full_strata=[us.names[c] for c in range(S) if full[c]])


def label(cfg, R, sub=None):
    """Output name of a (fit config, restart count[, missense subsample]) task, e.g. S1_m5_R20 or S1_m5_R8__n10r2."""
    from csq_analysis.downsample import sub_tag
    return f"{cfg}_R{int(R)}" + (f"__{sub_tag(sub)}" if sub else "")


def config_of(lab):
    """Fit configuration name of an output label (labels without an _R suffix are bare config names)."""
    base, _, r = lab.split("__")[0].rpartition("_R")
    return base if base in FIT_CONFIGS and r.isdigit() else lab


def sub_of(lab):
    """Missense subsample {"n", "rep"} of an output label, or None."""
    from csq_analysis.downsample import parse_tag
    parts = lab.split("__")
    return parse_tag(parts[1]) if len(parts) > 1 else None


def _rows(out_dir, ds, sub=None):
    import pandas as pd
    r = pd.read_pickle(Path(out_dir) / ROWS_FILE)
    r = r[r.dataset == ds]
    if sub:
        from csq_analysis.downsample import subsample
        r = subsample(r, ds, sub["n"], sub["rep"])
    return r


def layout(out_dir, ds, cfg, sub=None):
    """Strata of `ds` under fit config `cfg` (missense controls subsampled per `sub`), plus resampling kwargs."""
    return layout_rows(ds, _rows(out_dir, ds, sub), cfg)


def layout_rows(ds, rows, cfg):
    """layout() on rows already in memory (csq_analysis.annotate format; also csq_analysis.sim replicates)."""
    from csq_analysis import strata_uni as U
    us = U.build(ds, rows, min_stratum=cfg["min_stratum"], unlabeled=bool(cfg.get("unlabeled", False)),
                 csq_keep=cfg.get("csq_keep"), csq_only=bool(cfg.get("csq_only", False)))
    kw = {}
    aw = aux_weights(us, cfg)
    if aw is not None:
        kw.update(aw[0])
    scheme = cfg.get("scheme")
    fitted = us.fitted
    if scheme == "composite":
        M = us.composition("pool")
        inc = M[:, us.stratum[fitted]] > 0                     # (4, n_fitted): row in composite r
        kw = dict(uni_bootstrap_scheme="composite", bootstrap_assignments=inc.T)
    elif scheme == "groups":
        g = U.build(ds, rows, min_stratum=cfg["n_min"])        # same rows/order; merging only for resampling
        kw = dict(uni_bootstrap_scheme="groups", bootstrap_groups=g.stratum[fitted])
    return us, kw


def _strata_meta(us, cfg=None):
    d = dict(dataset=us.dataset, names=us.names, counts=us.counts.tolist(), merges=us.merges,
             fitted_variant_ids=us.rows.variant_id[us.fitted].tolist())
    aw = aux_weights(us, cfg) if cfg else None
    if aw is not None:
        d["aux_weights"] = dict(aw[1], sample_proportions=aw[0]["sample_proportions"])
    return d


def make(out_dir, configs, B, R, datasets=None, per_task=10, rows_src=None, subs=None):
    from csq_analysis import config as C
    import shutil
    out = Path(out_dir)
    (out / "fits").mkdir(parents=True, exist_ok=True)
    src = Path(rows_src) if rows_src else C.ANNOT / "rows.pkl"
    shutil.copy(src, out / ROWS_FILE)
    dss = datasets or C.canonical_datasets()
    tasks = []
    for cfg in configs:
        if cfg not in FIT_CONFIGS:
            raise ValueError(f"unknown fit config {cfg}")
        for ds in dss:
            K = fit_k(ds, cfg)
            for sub in (subs or [None]):
                if not np.count_nonzero(layout(out, ds, FIT_CONFIGS[cfg], sub)[0].fitted):
                    print(f"  skip {label(cfg, R, sub)} / {ds}: empty layout (no fitted rows)")
                    continue
                for s0 in range(0, B, per_task):
                    t = dict(config=cfg, label=label(cfg, R, sub), dataset=ds, K=K,
                             seeds=list(range(s0, min(B, s0 + per_task))), R=R)
                    if sub:
                        t["sub"] = sub
                    tasks.append(t)
    (out / "tasks.json").write_text(json.dumps(tasks))
    (out / "bundle.json").write_text(json.dumps(dict(configs=configs, B=B, R=R, datasets=dss, per_task=per_task,
                                                     fit_configs={c: FIT_CONFIGS[c] for c in configs}, subs=subs)))
    print(f"{len(tasks)} tasks ({len(configs)} configs x {len(dss)} datasets x {len(subs or [None])} subsamples x "
          f"{-(-B // per_task)} seed blocks, R={R}) "
          f"-> {out / 'tasks.json'}")


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    out = Path(out_dir)
    ds, cfgname, K, seeds = t["dataset"], t["config"], int(t["K"]), t["seeds"]
    lab = t.get("label", cfgname)
    f = out / "fits" / lab / f"{ds}__{seeds[0]}-{seeds[-1]}.json.gz"
    if f.exists():
        return "skip"
    us, kw = layout(out, ds, FIT_CONFIGS[cfgname], t.get("sub"))
    meta = out / "strata" / lab / f"{ds}.json"
    if not meta.exists():
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(_strata_meta(us, FIT_CONFIGS[cfgname])))
    if not np.count_nonzero(us.fitted):    # e.g. a PTV-only config on a dataset with no PTV rows: nothing to fit
        print(f"empty layout: {lab} / {ds} has no fitted rows; skipped", flush=True)
        return "empty"
    rec = fit_records(us, kw, K, seeds, int(t["R"]), ds, cfgname)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(rec, fh)
    tmp.rename(f)
    return "ok"


def fit_records(us, kw, K, seeds, R, ds, cfgname):
    """{seed: {"<K>c": record}} of one strata layout: one best-of-R fit per bootstrap seed (failed bootstraps kept as
    {"error"}), with each bootstrap's out-of-bag rows (positions among the fitted rows). Consequence-pool configs
    (pool_csq) go through fit_records_pool."""
    if FIT_CONFIGS.get(cfgname, {}).get("pool_csq"):
        return fit_records_pool(us, kw, K, seeds, R, ds, cfgname)
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit
    ss = BasicScoreset(us.rows.score.to_numpy(float)[us.fitted], us.onehot, sample_names=list(us.names))
    fitter = Fit(ss)
    fit_kw = {k: v for k, v in kw.items() if k != "force_gaussian"}
    rec = {}
    for b in seeds:
        try:
            models, best, val_ll = fitter.run([K], bootstrap=True, bootstrap_seed=int(b), num_fits=int(R),
                                              master_seed=0, check_monotonic=True, core_limit=1, verbose=False, **kw)
        except Exception as e:      # a failed bootstrap is dropped, as in production
            rec[str(b)] = {"error": repr(e)[:300]}
            continue
        if best is None:
            rec[str(b)] = {"error": "no valid restart"}
            continue
        fit = {k: v for k, v in models[best].items() if k not in ("history", "likelihoods")}
        fit = json.loads(json.dumps(fit, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        # out-of-bag rows of this bootstrap (positions among the FITTED rows, i.e. strata.json fitted_variant_ids):
        # Fit.run keeps them only in its internal job dicts, so regenerate the (deterministic) split once
        job = fitter.generate_fit_jobs([K], bootstrap=True, bootstrap_seed=int(b), num_fits=1, master_seed=0,
                                       check_monotonic=True, **fit_kw)[0]
        val = job.get("val_variant_indices")
        rec[str(b)] = {f"{K}c": dict(dataset_name=ds, bootstrap_seed=int(b), num_components=K, fit_idx=int(best),
                                     fit=fit, val_ll=float(val_ll), strata_config=cfgname, restarts=int(R),
                                     val_variant_indices=(np.asarray(val, int).tolist() if val is not None else []))}
    return rec


def pool_strata(us, csq):
    """(S,) bool: strata made only of consequence `csq` rows (raises if a stratum mixes consequences)."""
    st = us.stratum[us.fitted]
    cs = us.rows.csq.to_numpy()[us.fitted]
    out = np.zeros(len(us.names), bool)
    for s in range(len(us.names)):
        v = cs[st == s] == csq
        if len(v) and v.any() != v.all():
            raise ValueError(f"stratum {us.names[s]} mixes {csq} and other consequences")
        out[s] = bool(len(v) and v.all())
    return out


def frozen_weights(x, A, params, n_iter=5000, tol=1e-9):
    """(S, K) mixing weights of each sample (column of the one-hot A) with the univariate skew-normal components
    `params` frozen: fixed-density EM per sample (uniform start). A sample with no rows gets NaN weights."""
    from scipy.stats import skewnorm
    x = np.asarray(x, float).ravel()
    lp = np.stack([skewnorm.logpdf(x, *p) for p in params])          # (K, n)
    f = np.exp(lp - lp.max(axis=0, keepdims=True))                   # per-row rescale cancels in responsibilities
    K, S = len(params), A.shape[1]
    W = np.full((S, K), np.nan)
    for s in range(S):
        m = A[:, s]
        if not m.any():
            continue
        fs = f[:, m]
        a = np.full(K, 1.0 / K)
        for _ in range(n_iter):
            num = a[:, None] * fs
            new = (num / np.maximum(num.sum(axis=0), 1e-300)).mean(axis=1)
            done = np.abs(new - a).max() < tol
            a = new
            if done:
                break
        W[s] = a
    return W


def fit_records_pool(us, kw, K, seeds, R, ds, cfgname):
    """fit_records for a consequence-pool config (FIT_CONFIGS[...]["pool_csq"]; Ross 2026-12-10). Per bootstrap seed:
    the production restart jobs of the strata layout (same stratum bootstrap, splits, inits and seeds as Fit.run),
    each restart fitted to the train rows of consequence c only (one sample); the restart with the best held-out
    log-likelihood on c's out-of-bag rows wins; then every stratum's weights with its components frozen
    (frozen_weights on the train rows). Record as fit_records, plus fit["pool_weights"] (c's own mixture) and
    fit["pool_csq"]."""
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit, tryToFit, _weighted_val_ll
    csq = FIT_CONFIGS[cfgname]["pool_csq"]
    pool = pool_strata(us, csq)
    if not pool.any():
        return {str(b): {"error": f"no {csq} rows"} for b in seeds}
    ss = BasicScoreset(us.rows.score.to_numpy(float)[us.fitted], us.onehot, sample_names=list(us.names))
    fitter = Fit(ss)
    rec = {}
    for b in seeds:
        try:
            jobs = fitter.generate_fit_jobs([K], bootstrap=True, bootstrap_seed=int(b), num_fits=int(R), master_seed=0,
                                            check_monotonic=True, verbose=False, **kw)
            best, best_ll = None, -np.inf
            for i, job in enumerate(jobs):
                A = np.asarray(job["train_sample_assignments"], bool)
                x = np.asarray(job["train_observations"], float).ravel()
                pm = A[:, pool].any(axis=1)
                try:
                    m = tryToFit(x[pm], np.ones((int(pm.sum()), 1), bool), job["num_components"], job["constrained"],
                                 job["init_method"], job["init_constraint_adjustment"], multivariate=False,
                                 **job["kwargs"])
                except Exception:
                    continue
                if m is None or m.get("component_params") is None or m.get("weights") is None:
                    continue
                vo, va = job.get("val_observations"), job.get("val_sample_assignments")
                if vo is not None and len(vo):
                    vm = np.asarray(va, bool)[:, pool].any(axis=1)
                    xo, n1 = (np.asarray(vo, float).ravel()[vm], int(vm.sum())) if vm.any() else (x[pm], int(pm.sum()))
                else:
                    xo, n1 = x[pm], int(pm.sum())
                try:
                    ll = _weighted_val_ll(xo, np.ones((n1, 1), bool), m["component_params"], m["weights"], False, {})
                except Exception:
                    ll = -np.inf
                if np.isfinite(ll) and ll > best_ll:
                    best, best_ll = (i, m, A, x), ll
            if best is None:
                rec[str(b)] = {"error": "no valid restart"}
                continue
            i, m, A, x = best
            fit = {k: v for k, v in m.items() if k not in ("history", "likelihoods")}
            fit["pool_weights"] = np.asarray(m["weights"], float)[0].tolist()
            fit["weights"] = frozen_weights(x, A, m["component_params"])
            fit["pool_csq"] = csq
            fit["pool_xlims"] = fit.get("xlims")
            fit["xlims"] = [float(np.min(x)), float(np.max(x))]   # score range of all train rows, as the strata fits
            fit = json.loads(json.dumps(fit, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            val = jobs[0].get("val_variant_indices")
            rec[str(b)] = {f"{K}c": dict(dataset_name=ds, bootstrap_seed=int(b), num_components=K, fit_idx=int(i),
                                         fit=fit, val_ll=float(best_ll), strata_config=cfgname, restarts=int(R),
                                         val_variant_indices=(np.asarray(val, int).tolist() if val is not None else []))}
        except Exception as e:
            rec[str(b)] = {"error": repr(e)[:300]}
    return rec


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    mine = tasks[index * per_index:(index + 1) * per_index]
    res = Parallel(n_jobs=workers or 1, verbose=5)(delayed(run_safely)(_run_any, out_dir, t) for t in mine)
    report_run(res, mine)


def task_name(t):
    if "cell" in t:
        return f"{t['cell'].get('cell_id', '?')}__rep{t.get('rep')}"
    return f"{t.get('label', t.get('config'))}/{t.get('dataset')}__{t['seeds'][0]}-{t['seeds'][-1]}"


def run_safely(fn, out_dir, t):
    """fn(out_dir, t), with any exception logged (task + traceback) and returned as "error: ..." instead of raised:
    joblib otherwise cancels every other task of the array index on the first failure."""
    import sys
    import traceback
    try:
        return fn(out_dir, t)
    except Exception as e:  # noqa: BLE001
        print(f"TASK FAILED {task_name(t)}: {type(e).__name__}: {e}\n{traceback.format_exc()}", file=sys.stderr,
              flush=True)
        return f"error: {type(e).__name__}: {e}"


def report_run(res, mine):
    """Summary of one array index; exits 1 if any task failed (so sacct shows FAILED) after all others finished."""
    import collections
    import sys
    bad = [(task_name(t), r) for t, r in zip(mine, res) if isinstance(r, str) and r.startswith("error")]
    kinds = collections.Counter("error" if isinstance(r, str) and r.startswith("error") else str(r) for r in res)
    print(f"index done: {dict(kinds)}", flush=True)
    for n, r in bad:
        print(f"  failed {n}: {r}", file=sys.stderr, flush=True)
    if bad:
        sys.exit(1)


def _run_any(out_dir, t):
    """One task of a (possibly mixed) bundle: simulation tasks (module "sim", from merge) go to csq_analysis.sim and
    write runs/<task>.csv; everything else is a strata fit task."""
    if t.get("module") == "sim":
        from csq_analysis import sim
        return sim._run_one(out_dir, t)
    return _run_one(out_dir, t)


def regenerate_val(us, kw, K, seed):
    """OOB rows (positions among fitted rows) of one bootstrap seed, regenerated exactly as _run_one stores them;
    for fit records made before val_variant_indices were stored."""
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit
    ss = BasicScoreset(us.rows.score.to_numpy(float)[us.fitted], us.onehot, sample_names=list(us.names))
    job = Fit(ss).generate_fit_jobs([int(K)], bootstrap=True, bootstrap_seed=int(seed), num_fits=1, master_seed=0,
                                    check_monotonic=True, **kw)[0]
    return np.asarray(job.get("val_variant_indices"), int).tolist()


def load_fits(out_dir, lab, ds):
    """{seed: record} of every finished block of (output label, dataset), plus the strata metadata."""
    out = Path(out_dir)
    recs = {}
    for f in sorted((out / "fits" / lab).glob(f"{ds}__*.json.gz")):
        with gzip.open(f, "rt") as fh:
            recs.update(json.load(fh))
    meta = json.loads((out / "strata" / lab / f"{ds}.json").read_text())
    return recs, meta


def merge(out_dir, sources, n_index=None):
    """One bundle from several made bundles (task order kept, source by source). Every task carries its own label
    and restart count, so bundles with different R or datasets share one fits/ tree without collisions.
    Simulation bundles (csq_analysis.sim make; tasks with a "cell") can be merged in too: their tasks are tagged
    module "sim" and write runs/<task>.csv in the same job dir, so fits and simulations go out as one array.
    n_index: order the tasks for that many array indices (submit_csq.sh N_ARRAYS): every index gets a near-equal
    share of the simulation tasks, largest n_assayed first, dealt round-robin and placed at the front of its slice
    (joblib starts them first), then fit tasks fill the slices round-robin."""
    import shutil
    out = Path(out_dir)
    (out / "fits").mkdir(parents=True, exist_ok=True)
    tasks, groups, dss = [], [], []
    for src in sources:
        src = Path(src)
        t = json.loads((src / "tasks.json").read_text())
        b = json.loads((src / "bundle.json").read_text())
        if t and "cell" in t[0]:
            for x in t:
                x["module"] = "sim"
            groups.append(dict(source=src.name, module="csq_analysis.sim", n_tasks=len(t),
                               **{k: v for k, v in b.items() if k not in ("cells", "module", "source", "n_tasks")}))
            tasks += t
            continue
        for x in t:
            x.setdefault("label", label(x["config"], x["R"], x.get("sub")))
        tasks += t
        groups.append(dict(source=src.name, configs=b["configs"], B=b["B"], R=b["R"], datasets=b["datasets"],
                           n_tasks=len(t), labels=sorted({x["label"] for x in t})))
        dss += [d for d in b["datasets"] if d not in dss]
        if not (out / ROWS_FILE).exists():
            shutil.copy(src / ROWS_FILE, out / ROWS_FILE)
    fit_t = [x for x in tasks if x.get("module") != "sim"]
    sim_t = [x for x in tasks if x.get("module") == "sim"]
    keys = [(x["label"], x["dataset"], x["seeds"][0]) for x in fit_t]
    assert len(keys) == len(set(keys)), "duplicate (label, dataset, seed block) across sources"
    sim_ids = [f"{x['cell']['cell_id']}__rep{x['rep']}" for x in sim_t]
    assert len(sim_ids) == len(set(sim_ids)), "duplicate simulation task across sources"
    if n_index and sim_t:
        n = len(tasks)
        per = -(-n // n_index)
        n_idx = -(-n // per)
        cap = [per] * (n_idx - 1) + [n - per * (n_idx - 1)]
        slots = [[] for _ in range(n_idx)]
        order = sorted(range(len(sim_t)), key=lambda i: -int(sim_t[i]["cell"].get("n_assayed") or 0))
        for j, i in enumerate(order):
            slots[j % n_idx].append(sim_t[i])
        k = 0
        for x in fit_t:
            while len(slots[k % n_idx]) >= cap[k % n_idx]:
                k += 1
            slots[k % n_idx].append(x)
            k += 1
        assert [len(s_) for s_ in slots] == cap
        tasks = [x for s_ in slots for x in s_]
    (out / "tasks.json").write_text(json.dumps(tasks))
    (out / "bundle.json").write_text(json.dumps(dict(groups=groups, datasets=dss,
                                                     labels=sorted({x["label"] for x in fit_t}),
                                                     n_index=n_index, fit_configs=FIT_CONFIGS)))
    print(f"{len(tasks)} tasks from {len(sources)} bundles -> {out}")
    for g in groups:
        print(f"  {g['source']}: {g['n_tasks']} tasks" + (f", labels {g['labels']}" if "labels" in g else " (sim)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out_dir")
    m.add_argument("--configs", default="S1_m5")
    m.add_argument("--B", type=int, default=100)
    m.add_argument("--R", type=int, default=20)
    m.add_argument("--datasets", default=None)
    m.add_argument("--per-task", type=int, default=10)
    g = sub.add_parser("merge")
    g.add_argument("out_dir")
    g.add_argument("sources", nargs="+")
    g.add_argument("--n-index", type=int, default=None)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True)
    r.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.out_dir, a.configs.split(","), a.B, a.R, a.datasets.split(",") if a.datasets else None, a.per_task)
    elif a.cmd == "merge":
        merge(a.out_dir, a.sources, a.n_index)
    else:
        run(a.out_dir, a.index, a.per_index, a.workers)


if __name__ == "__main__":
    main()

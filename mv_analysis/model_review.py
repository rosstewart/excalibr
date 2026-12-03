"""Per-dataset model review for MV v2 (standard vs strata vs staged all-assayed,
K, and the K-screen arms): data for a LABEL-seq-style review page, plus a
per-readout fit check.

    python -m mv_analysis.model_review one <condition dir> <dataset> <out dir> [--figs <dir>] [--n-fq 10]
    python -m mv_analysis.model_review run <label>=<condition dir> [...] --out <dir> [--workers 6]
    python -m mv_analysis.model_review build <out dir> <stage-1 root>

``one`` (own process: config reads MV_PAPER_FITS_DIR at import; set
MV_EXTRA_SAMPLE=all_assayed for staged conditions) writes <out>/<dataset>.json:
the rows (sorted-SNV-atom key, scores, sample flags), and per config the
in-sample p5/p95 points of every row, bootstrap 0's components (moments and
role weights; strata fits as the scoring arm's composites) and the fit check.

Fit check: Yang distance (the univariate paper's fit metric; bad fit above 0.2
in sample) between each readout's empirical CDF and the fitted marginal CDF,
per readout x sample (P/LP, B/LB, population, synonymous, all assayed):
  yang_w     the sample's fitted weights (the univariate definition)
  yang_meas  weights averaged over the component posteriors of just the rows
             measured on that readout (a functional readout measured on a
             subset of the sample, as in combined datasets, is judged
             against the components those rows sit in)
  yang_oob   yang_w on the bootstrap's held-out rows only
for the first n_fq bootstraps. Component marginals are exact (the library's
density with the other dimensions missing), integrated on a grid.

``build`` maps every model onto the stage-1 standard rows by key, adds the
out-of-bag points (bootscheme_oob*.csv) and writes the page's data files.
"""
import argparse
import contextlib
import gzip
import io
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ["P/LP", "B/LB", "population", "synonymous", "all assayed"]
PREDICTORS = {"REVEL", "MutPred2", "AlphaMissense", "VARITY_R", "VARITY", "ESM1b", "CADD", "PrimateAI",
              "MPC", "BayesDel", "EVE", "PolyPhen2", "SIFT", "VEST4", "MetaRNN", "ClinPred", "PROVEAN"}


def _key(atom_row):
    return "|".join(sorted(":".join(map(str, a)) for a in atom_row))


def _is_predictor(name):
    return name in PREDICTORS or name.split("_")[0] in PREDICTORS


def _yang(model_cdf, emp_cdf):
    x, y = np.asarray(model_cdf), np.asarray(emp_cdf)
    gt = x >= y
    d = ((x[gt] - y[gt]).sum() ** 2 + (y[~gt] - x[~gt]).sum() ** 2) ** 0.5
    return float(d / np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(x - y)).sum())


def _yang_sample(u, F):
    """Yang distance of fitted CDF F (callable) to the empirical CDF of scores
    u, as fit_utils/fit.py computes it (unique sorted scores)."""
    u = np.unique(u)
    if len(u) < 2:
        return np.nan
    return _yang(F(u), np.arange(1, len(u) + 1) / len(u))


def _points_at_percentile(r, q):
    """Points from one analysis result: q-th percentile of log LR+ over the
    fits against the pathogenic thresholds, (100 - q)-th against the benign
    (as labelseq_report._points_at_percentile; that module can't be imported
    alongside config)."""
    L = np.asarray(r["lr_matrix"], float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(L, q, axis=0), np.nanpercentile(L, 100 - q, axis=0)
    tp, tb = np.asarray(r["tau_p_log"]), np.asarray(r["tau_b_log"])
    pts = np.zeros(L.shape[1])
    for pv in range(1, len(tp) + 1):
        pts[lo >= tp[pv - 1]] = pv
    for pv in range(1, len(tb) + 1):
        pts[hi <= tb[pv - 1]] = -pv
    return np.where(np.isfinite(lo) & np.isfinite(hi), pts, np.nan)


def fit_check(an, X, cfgs, seeds, oob_rows, n_grid=800):
    """Long table of Yang distances: cfg, seed, readout, role, n, yang_w,
    yang_meas, yang_oob."""
    from scipy.integrate import cumulative_trapezoid
    from scipy.special import logsumexp
    from src.assay_calibration.multivariate_analysis import mv_calibration as mvc
    from mv_analysis.k_advisor import _component_moments
    sa = np.asarray(an.ms.sample_assignments, bool)
    N, D = X.shape
    names = list(an.ms.dataset_names)
    out = []
    for cfg in cfgs:
        for seed in seeds:
            rec = (an.raw_boots.get(str(seed)) or {}).get(cfg)
            if not rec:
                continue
            fit = an._reconstitute_params(rec.get("fit", rec))
            if fit is None:
                continue
            P, W = fit["component_params"], fit["weights"]
            K = len(P)
            S = min(sa.shape[1], W.shape[0], len(ROLES))
            with np.errstate(all="ignore"):
                full = np.array([mvc._comp_logpdf(X, P, c) for c in range(K)])  # K x N
            oob = np.zeros(N, bool)
            if seed in oob_rows:
                oob[oob_rows[seed]] = True
            spec = getattr(P, "cat_spec", None)
            cont = list(spec.cont_positions) if spec is not None else list(range(D))
            for j, d in enumerate(cont):  # categorical readouts are skipped
                meas = ~np.isnan(X[:, d])
                if meas.sum() < 10:
                    continue
                mom = [_component_moments(P, c, [j]) for c in range(K)]
                lo = min(np.nanmin(X[:, d]), min(m[0][0] - 8 * np.sqrt(m[1][0, 0]) for m in mom))
                hi = max(np.nanmax(X[:, d]), max(m[0][0] + 8 * np.sqrt(m[1][0, 0]) for m in mom))
                g = np.linspace(lo, hi, n_grid)
                x2 = np.full((n_grid, D), np.nan)
                x2[:, d] = g
                with np.errstate(all="ignore"):
                    pdf = np.exp(np.array([mvc._comp_logpdf(x2, P, c) for c in range(K)]))
                C = cumulative_trapezoid(pdf, g, axis=1, initial=0)
                C = C / np.maximum(C[:, -1:], 1e-300)

                def mix(w):
                    w = np.asarray(w, float) / max(np.sum(w), 1e-300)
                    return lambda u: np.interp(u, g, w @ C)
                for s in range(S):
                    rows = np.flatnonzero(sa[:, s] & meas)
                    if len(rows) < 10:
                        continue
                    lp = full[:, rows] + np.log(np.maximum(W[s], 1e-300))[:, None]
                    rbar = np.exp(lp - logsumexp(lp, axis=0)).mean(1)
                    ro = rows[oob[rows]]
                    out.append(dict(config=cfg, seed=int(seed), readout=names[d], predictor=_is_predictor(names[d]),
                                    role=ROLES[s], n=len(rows), n_oob=len(ro),
                                    yang_w=_yang_sample(X[rows, d], mix(W[s])),
                                    yang_meas=_yang_sample(X[rows, d], mix(rbar)),
                                    yang_oob=_yang_sample(X[ro, d], mix(W[s])) if len(ro) >= 10 else np.nan))
    return pd.DataFrame(out)


def one(cond, ds, out_dir, figs=None, n_fq=10):
    cond, out_dir = Path(cond), Path(out_dir)
    os.environ["MV_PAPER_FITS_DIR"] = str(cond)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mv_analysis import config, report
    from mv_analysis.bootscheme_compare import _ds_parse, _row_classes
    from mv_analysis.comparison_methods.pknn_runs import job_pickle_oob_splits
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.k_advisor import _component_moments
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    t0 = time.time()
    rj = config.PAPER_RESULTS_JSON
    gene, gs, cl = _ds_parse(ds)
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(gs, gene, cluster_idx=cl, results_json=rj)
        ann = _row_classes(ms, gene)
        an = build_gene_set_analysis(ms, gene.lower(), rj, dataset_name=ds, gene_set=gs)
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=4, **DEFAULT_RUN_KWARGS)
    X = np.asarray(an.ms.scores, float)
    sa = np.asarray(an.ms.sample_assignments, bool)
    atoms = ms._row_atoms if getattr(ms, "_row_atoms", None) is not None else [[str(v)] for v in ms.kept_variants]
    ev, lab = report._eval_labels(an.ms, an.p_idx, an.b_idx, gene_set=gs)
    label = np.full(len(X), -1)
    label[np.flatnonzero(ev)] = lab
    cfgs = [c for c in an.configs if an.results.get(c) is not None]
    seeds = sorted(int(s) for s in an.raw_boots)[:n_fq]
    try:
        oob_rows = job_pickle_oob_splits(ds, seeds, fits_dir=cond)
    except Exception:
        oob_rows = {}
    fq = fit_check(an, X, cfgs, seeds, oob_rows)
    models = {}
    for cfg in cfgs:
        r = an.results[cfg]
        pts = {q: [None if not np.isfinite(v) else int(v) for v in _points_at_percentile(r, q)] for q in (5, 50)}
        comps = []
        rec = an.raw_boots[str(min(int(s) for s in an.raw_boots if (an.raw_boots[s] or {}).get(cfg)))][cfg]
        fit = an._reconstitute_params(rec.get("fit", rec))
        W = fit["weights"]
        spec = getattr(fit["component_params"], "cat_spec", None)
        cont = list(spec.cont_positions) if spec is not None else list(range(X.shape[1]))
        for c in range(len(fit["component_params"])):
            mu, Sg = _component_moments(fit["component_params"], c, range(len(cont)))
            comps.append(dict(dims=cont, mean=np.round(mu, 4).tolist(), cov=np.round(Sg, 5).tolist(),
                              w={ROLES[s]: round(float(W[s, c]), 4) for s in range(min(W.shape[0], len(ROLES)))}))
        n_boot = sum(1 for b in an.raw_boots.values() if (b or {}).get(cfg))
        models[cfg] = dict(points=pts, components=comps, n_boot=n_boot,
                           median_prior=round(float(r["median_prior"]), 4))
    fig_done = []
    if figs:
        figs = Path(figs)
        figs.mkdir(parents=True, exist_ok=True)
        todo = [c for c in cfgs if not (figs / f"{c}.webp").exists()]
        if todo:
            import matplotlib
            matplotlib.use("Agg")
            from mv_analysis.k_review import _trim_and_webp
            from src.assay_calibration.multivariate_analysis.report_gene import generate_gene_report
            tmp = figs / "_png"
            with contextlib.redirect_stdout(io.StringIO()):
                generate_gene_report(an, gene, str(tmp), configs=todo, cache_dir=False)
            for png in tmp.glob(f"{gene}_*_mv_calibration.png"):
                c = png.name[len(gene) + 1:-len("_mv_calibration.png")]
                _trim_and_webp(png, figs / f"{c}.webp")
                fig_done.append(c)
            for f in tmp.iterdir():
                f.unlink()
            tmp.rmdir()
    out = dict(dataset=ds, gene_set=gs, cond=str(cond), readouts=list(an.ms.dataset_names),
               rows=dict(key=[_key(a) for a in atoms], X=[[None if np.isnan(v) else round(float(v), 4) for v in x] for x in X],
                         samples=[[int(s) for s in np.flatnonzero(r)] for r in sa], label=label.tolist(),
                         consequence=ann["consequence"].astype(str).tolist()),
               models=models, fit=fq.to_dict("list"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{ds}.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"{ds}: {len(cfgs)} configs, {len(fq)} fit rows, figures {fig_done}, {time.time() - t0:.0f}s", flush=True)


def run(conds, out, workers=6, figs=True, extra_env=None):
    """conds: {label: condition dir}. One process per (condition, dataset);
    staged conditions (label starting 'staged') get MV_EXTRA_SAMPLE=all_assayed."""
    out = Path(out)
    jobs = []
    for label, cond in conds.items():
        cond = Path(cond)
        with gzip.open(cond / "bootstrap_results.json.gz", "rt") as f:
            dss = sorted(json.load(f).keys())
        for ds in dss:
            od = out / "jobs" / label
            if (od / f"{ds}.json").exists():
                continue
            fd = out / "fig" / label / ds if figs else None
            jobs.append((label, cond, ds, od, fd))
    print(f"{len(jobs)} jobs", flush=True)
    base = dict(os.environ, LOKY_MAX_CPU_COUNT="8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running = []
    while jobs or running:
        while jobs and len(running) < workers:
            label, cond, ds, od, fd = jobs.pop(0)
            od.mkdir(parents=True, exist_ok=True)
            env = dict(base)
            if label.startswith("staged"):
                env["MV_EXTRA_SAMPLE"] = "all_assayed"
            else:
                env.pop("MV_EXTRA_SAMPLE", None)
            cmd = ["nice", "-n", "19", sys.executable, "-m", "mv_analysis.model_review", "one", str(cond), ds, str(od)]
            if fd is not None:
                cmd += ["--figs", str(fd)]
            log = open(od / f"{ds}.log", "w")
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 cwd=str(Path(__file__).resolve().parents[1]))
            running.append((p, label, ds, log))
        for item in list(running):
            p, label, ds, log = item
            if p.poll() is not None:
                log.close()
                print(f"{label}/{ds}: exit {p.returncode}", flush=True)
                running.remove(item)
        if running:
            time.sleep(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("one"); a.add_argument("cond"); a.add_argument("ds"); a.add_argument("out")
    a.add_argument("--figs"); a.add_argument("--n-fq", type=int, default=10)
    a = sub.add_parser("run"); a.add_argument("conds", nargs="+"); a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=6); a.add_argument("--no-figs", action="store_true")
    a = sub.add_parser("build"); a.add_argument("out"); a.add_argument("s1")
    a = ap.parse_args()
    if a.cmd == "one":
        one(a.cond, a.ds, a.out, a.figs, a.n_fq)
    elif a.cmd == "run":
        run(dict(c.split("=", 1) for c in a.conds), a.out, a.workers, not a.no_figs)
    else:
        from mv_analysis.model_review_build import build
        build(a.out, a.s1)

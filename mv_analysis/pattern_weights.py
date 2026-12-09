"""Pattern-specific sample weights for partially measured variants (Ross 2026-12-03).

Production scores every variant with one global weight vector per sample
(P/LP, B/LB, ...), fitted on all of the sample's rows, and the component
densities marginalised onto the variant's measured readouts. A P/LP variant
whose pattern is rare (e.g. TP53 tetramerization-domain variants measured on
KawOligo) is then scored against weights set by the common pattern. Here the
same stored fits are rescored with weights re-estimated, per observation
pattern, on the sample's rows measured on every readout of that pattern
(components fixed; mv_calibration's reestimate_marginal_weights):

    global   production (no re-estimation)
    onestep  existing option: one E-step from the global weights
    em       weights-only EM to convergence
    em_min<n> em, but keep the global vector when a sample has < n rows on the pattern
    support<X> / mincov<X> / lrt<p>   em only where the trigger rule fires (per sample)
    *_min<n> the rule, and only for samples with >= n rows measured on the pattern
             (n in MIN_ROWS; with _train, n counts the fit's training rows)
    *_loo    the same, each row scored with weights re-estimated without itself
    *_train  re-estimated from each bootstrap fit's own training resample only

    python -m mv_analysis.pattern_weights one <cond dir> <dataset> <mode> <out.json>
    python -m mv_analysis.pattern_weights run <out dir> <label>=<cond dir>:<dataset>[,<dataset>] ...
    python -m mv_analysis.pattern_weights grid <out dir> <spec file> [workers]
    python -m mv_analysis.pattern_weights summary <out dir>
"""
import contextlib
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

_EM = {"MV_MARGINAL_WEIGHT_ITERS": "1000"}
# Row guards (Ross 2026-12-04: 10 was ad hoc; compare several, on the same fits)
MIN_ROWS = ("3", "5", "10", "20")
MODES = {"global": None, "onestep": {"MV_MARGINAL_WEIGHT_ITERS": "1"}, "em": dict(_EM)}
MODES.update({f"em_min{_n}": dict(_EM, MV_MARGINAL_WEIGHT_MIN_ROWS=_n) for _n in MIN_ROWS})
# Trigger rules (per pattern x sample; mv_calibration's MV_MARGINAL_WEIGHT_RULE),
# each also leave-one-out (_loo) so a control never sets its own weights.
for _r, _ts in (("support", ("0.05", "0.1", "0.2", "0.3")), ("mincov", ("0.05", "0.1", "0.2", "0.3")),
                ("lrt", ("0.05", "0.001")), ("gsupport", ("0.02", "0.05", "0.1"))):
    for _t in _ts:
        MODES[f"{_r}{_t}"] = dict(_EM, MV_MARGINAL_WEIGHT_RULE=_r, MV_MARGINAL_WEIGHT_THRESH=_t)
# _min<n>: the same rules, but a sample keeps its global weights when fewer than
# n of its rows are measured on the pattern (PTEN: the B/LB weights of the
# Mighell-only pattern were otherwise re-estimated from 1 B/LB row)
for _k in [k for k in MODES if k.startswith(("support", "mincov", "lrt", "gsupport"))]:
    for _n in MIN_ROWS:
        MODES[f"{_k}_min{_n}"] = dict(MODES[_k], MV_MARGINAL_WEIGHT_MIN_ROWS=_n)
for _k in [k for k in MODES if k != "global"]:
    MODES[f"{_k}_loo"] = dict(MODES[_k], MV_MARGINAL_WEIGHT_LOO="1")
# _train: re-estimate each bootstrap's weights from that fit's own training
# resample (job pickles), not from every row of the sample (Ross 2026-12-03:
# using rows the fit never saw is leakage)
for _k in [k for k in MODES if k.endswith("_loo")]:
    MODES[f"{_k}_train"] = dict(MODES[_k], MV_MARGINAL_WEIGHT_TRAIN="1")


def train_rows(cond, ds, ms):
    """{seed: {sample: scoreset rows, with repeats}} of each bootstrap fit's
    training resample, recovered from the run's job pickles. The pickles keep
    the training rows' (standardized) scores with a one-hot sample label: a
    variant in two samples is resampled separately for each. Rows are matched
    on their de-standardized scores among the scoreset rows of that sample
    (identical rows are interchangeable for the weights). Also returns
    {seed: {sample: [rows per readout]}} counts and the number unmatched."""
    import pickle
    X = np.asarray(ms.scores, float)
    SA = np.asarray(ms.sample_assignments, bool)
    c = Path(cond).resolve()
    for anc in [c, *list(c.parents)[:7]]:  # combined bundles keep jobs/ at fits/, 6 levels up
        if (anc / "jobs" / "job_index.json").exists() and any((anc / "jobs").glob("array_*.pkl")):
            jd, rel = anc / "jobs", c.relative_to(anc).as_posix()
            break
    else:
        raise FileNotFoundError(f"no job pickles above {cond}")
    key = lambda a: np.round(np.nan_to_num(a, nan=-1e9), 5).tobytes()
    by_sample = {s: {} for s in range(SA.shape[1])}
    for i in np.flatnonzero(SA.any(axis=1)):
        for s in np.flatnonzero(SA[i]):
            by_sample[s].setdefault(key(X[i]), []).append(i)
    rows, counts, miss = {}, {}, 0
    for a in sorted(jd.glob("array_*.pkl")):
        for j in pickle.load(open(a, "rb")):
            if j["dataset_name"] != ds or (rel != "." and j.get("condition") not in (None, rel)):
                continue
            sd = j["shared_data"]
            kw = j[[k for k in j if k.startswith("jobs_")][0]][0].get("kwargs", {})
            T = np.asarray(sd["train_observations"], float) * np.asarray(kw.get("_scale_std", 1.0)) \
                + np.asarray(kw.get("_scale_mean", 0.0))
            TS = np.asarray(sd["train_sample_assignments"], bool)
            if TS.shape[1] != SA.shape[1]:
                raise ValueError(f"{ds}: fit has {TS.shape[1]} samples, scoreset {SA.shape[1]}")
            r = {s: [] for s in range(SA.shape[1])}
            for t_ in range(len(T)):
                for s in np.flatnonzero(TS[t_]):
                    cand = by_sample[s].get(key(T[t_]))
                    if cand:
                        r[s].append(cand[len(r[s]) % len(cand)])
                    else:
                        miss += 1
            seed = str(int(j["bootstrap_seed"]))
            rows[seed] = {s: np.asarray(v, int) for s, v in r.items()}
            counts[seed] = {s: (~np.isnan(X[v])).sum(axis=0).tolist() if len(v) else [0] * X.shape[1]
                            for s, v in rows[seed].items()}
    return rows, counts, miss


_TRAIN_ROWS_CACHE = {}


def provide_train_rows(an):
    """MV_TRAIN_ROWS_PROVIDER for the paper scoring rule: the training rows of
    each bootstrap fit of analysis `an`. The job pickles sit above the pick's
    source condition when MV_PAPER_FITS_DIR is a merged paper root
    (paper_models.json), else above MV_PAPER_FITS_DIR itself."""
    from mv_analysis import config
    ds = an.dataset_name
    cond = Path(config.PAPER_FITS_DIR)
    models = cond / "paper_models.json"
    if models.exists():
        src = {m["dataset_key"]: m["source"] for m in json.load(open(models)).values()}
        if ds not in src:
            raise KeyError(f"{ds} is not a pick in {models}: no training rows for pattern weights")
        cond = Path(src[ds])
    X = np.nan_to_num(np.asarray(an.ms.scores, float), nan=-1e9)
    key = (str(cond), ds, X.shape, hash(X.tobytes()))
    if key not in _TRAIN_ROWS_CACHE:
        rows, _, miss = train_rows(cond, ds, an.ms)
        if miss:
            print(f"  [pattern weights] {ds}: {miss} training rows not matched to the scoreset", flush=True)
        _TRAIN_ROWS_CACHE[key] = rows
    return _TRAIN_ROWS_CACHE[key]


def one(cond, ds, mode, out):
    cond = Path(cond)
    os.environ["MV_PAPER_FITS_DIR"] = str(cond)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    os.environ.update(MODES[mode] or {})
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mv_analysis import config, report
    from mv_analysis.bootscheme_compare import _ds_parse
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.model_review import _points_at_percentile
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    t0 = time.time()
    rj = config.PAPER_RESULTS_JSON
    gene, gs, cl = _ds_parse(ds)
    kw = dict(DEFAULT_RUN_KWARGS, reestimate_marginal_weights=MODES[mode] is not None)
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(gs, gene, cluster_idx=cl, results_json=rj)
        an = build_gene_set_analysis(ms, gene.lower(), rj, dataset_name=ds, gene_set=gs)
        tr_counts, tr_miss = None, None
        if (MODES[mode] or {}).get("MV_MARGINAL_WEIGHT_TRAIN") == "1":
            an.boot_train_rows, tr_counts, tr_miss = train_rows(cond, ds, an.ms)
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=8, **kw)
    X = np.asarray(an.ms.scores, float)
    ev, lab = report._eval_labels(an.ms, an.p_idx, an.b_idx, gene_set=gs)
    label = np.full(len(X), -1)
    label[np.flatnonzero(ev)] = lab
    res, lrq, prior = {}, {}, {}
    keep_lr = os.environ.get("PW_KEEP_LR") == "1" or bool(os.environ.get("MV_SIM_SCORES"))
    for cfg in an.configs:
        r = an.results.get(cfg)
        if r is None:
            continue
        p = _points_at_percentile(r, 5)
        res[cfg] = [None if not np.isfinite(v) else int(v) for v in p]
        prior[cfg] = float(r["median_prior"])
        if keep_lr:  # per row p5 / p95 / median log LR+ over the fits (simulation scoring)
            L = np.asarray(r["lr_matrix"], float)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q = np.nanpercentile(L, [5, 95, 50], axis=0)
            lrq[cfg] = [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in q]
    oracle = None
    if os.environ.get("MV_SIM_SCORES"):  # bootstrap-design simulation: the truth for every row
        from analysis.bootstrap_design_sim.real_scenarios import oracle_for
        o = oracle_for(ds, an.ms, os.environ["MV_SIM_SCORES"])
        oracle = dict(true_class=o.true_class.astype(int).tolist(), gnomad=o.gnomad.astype(int).tolist(),
                      true_log_lr=[None if not np.isfinite(v) else round(float(v), 4) for v in o.true_log_lr],
                      true_prior=float(o.true_prior.iat[0]))
    json.dump(dict(dataset=ds, cond=str(cond), mode=mode, readouts=list(an.ms.dataset_names),
                   measured=(~np.isnan(X)).astype(int).tolist(), label=label.tolist(), points=res,
                   train_counts=tr_counts, train_unmatched=tr_miss, median_prior=prior,
                   lr_q=lrq or None, oracle=oracle,
                   sample_names=list(getattr(an.ms, "sample_names", []) or []),
                   seconds=round(time.time() - t0)), open(out, "w"))


# The modes run on every dataset (2026-12-03): production plus each trigger
# rule with leave-one-out, and leave-one-out EM on every pattern.
GRID = ["global", "em_loo", "support0.05_loo", "support0.1_loo", "support0.2_loo", "support0.3_loo",
        "mincov0.05_loo", "mincov0.1_loo", "mincov0.2_loo", "mincov0.3_loo", "lrt0.05_loo", "lrt0.001_loo",
        "gsupport0.02_loo", "gsupport0.05_loo", "gsupport0.1_loo"]


def run(out, specs, workers=4, modes=None):
    out = Path(out)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in specs:
        label, rest = spec.split("=", 1)
        cond, dss = rest.rsplit(":", 1)
        for ds in dss.split(","):
            for mode in (modes or MODES):
                f = out / "jobs" / f"{label}__{ds}__{mode}.json"
                # PW_SKIP_STARTED=1: also skip jobs another runner already
                # started (log present), e.g. when re-queueing in a new order
                started = os.environ.get("PW_SKIP_STARTED") == "1" and f.with_suffix(".log").exists()
                # PW_SKIP_JOBS=<name>,<name>: jobs (file stem) still running under another runner
                started = started or f.stem in os.environ.get("PW_SKIP_JOBS", "").split(",")
                if not f.exists() and not started:
                    jobs.append((cond, ds, mode, f))
    running = []
    while jobs or running:
        while jobs and len(running) < workers:
            cond, ds, mode, f = jobs.pop(0)
            log = open(f.with_suffix(".log"), "w")
            env = dict(os.environ)
            if f.name.startswith("staged"):
                env["MV_EXTRA_SAMPLE"] = "all_assayed"
            p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-m", "mv_analysis.pattern_weights",
                                  "one", cond, ds, mode, str(f)], stdout=log, stderr=subprocess.STDOUT,
                                 cwd=str(Path(__file__).resolve().parents[1]), env=env)
            running.append((p, f))
        time.sleep(5)
        for item in list(running):
            p, f = item
            if p.poll() is not None:
                running.remove(item)
                print(f"{f.name}: exit {p.returncode}", flush=True)


def _metrics(pts, lab, sel):
    p = np.array([np.nan if v is None else v for v in pts], float)
    m = sel & (lab >= 0) & np.isfinite(p)
    P, B = p[m & (lab == 1)], p[m & (lab == 0)]
    tp, fn = int((P > 0).sum()), int((P < 0).sum())
    tn, fp = int((B < 0).sum()), int((B > 0).sum())
    nP, nB = len(P), len(B)
    with np.errstate(all="ignore"):
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / den if den > 0 else np.nan
    mesP = P.mean() if nP else np.nan
    mesB = -B.mean() if nB else np.nan

    def m21(w, a):
        Pw = np.where(P < 0, w * P, P).mean() if nP else np.nan
        Bw = np.where(B > 0, -w * B, -B).mean() if nB else np.nan
        return (a * Pw + Bw) / (a + 1) if nP and nB else (Pw if nP else Bw)
    return dict(nP=nP, nB=nB, plp_recall=tp / nP if nP else np.nan, blb_recall=tn / nB if nB else np.nan,
                fn=fn, fp=fp, errors=fn + fp, determinate=(tp + fn + tn + fp) / (nP + nB) if nP + nB else np.nan,
                mcc=mcc, mes_plp=mesP, mes_blb=mesB, mes21=m21(1, 2), mes31x2=m21(2, 3))


def summary(out):
    out = Path(out)
    rows = []
    for f in sorted((out / "jobs").glob("*.json")):
        J = json.load(open(f))
        label = f.name.split("__")[0]
        lab = np.array(J["label"])
        M = np.array(J["measured"], bool)
        for cfg, pts in J["points"].items():
            base = dict(label=label, dataset=J["dataset"], cfg=cfg, mode=J["mode"])
            rows.append(dict(base, readout="all", **_metrics(pts, lab, np.ones(len(lab), bool))))
            for d, name in enumerate(J["readouts"]):
                rows.append(dict(base, readout=name, **_metrics(pts, lab, M[:, d])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "pattern_weights_metrics.csv", index=False)
    return df


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "one":
        one(*a[1:5])
    elif a[0] == "run":
        run(a[1], a[2:])
    elif a[0] == "grid":
        # grid <out dir> <spec file: one label=cond:dataset per line> [workers]
        run(a[1], [l.strip() for l in open(a[2]) if l.strip()], workers=int(a[3]) if len(a) > 3 else 6,
            modes=GRID)
    elif a[0] == "summary":
        print(summary(a[1]).to_string())

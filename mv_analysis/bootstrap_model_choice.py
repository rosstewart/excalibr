"""Per-bootstrap model choice by held-out likelihood vs Ross's picks (2026-12-03).

ARCHIVED 2026-12-03 (Ross): per-dataset picks are kept. Mixing models across
bootstraps widened the p5/p95 spread (2:1 MES lower for 27/35). Outputs:
/data/ross/assay_calibration/multivariate/archive_bootstrap_model_choice_120326/
(prepare/run with that dir to reproduce).

Instead of one model per dataset, each bootstrap uses whichever of its fits
(any K, any arm, any restart: a stored fit is already the best of its 3
restarts by held-out log-likelihood) has the highest held-out log-likelihood
(val_ll, mean per held-out row). Evidence then comes from that mix of fits.

val_ll is only comparable between fits that hold out the same rows on the
same data, so the choice is made within a family:
    standard  stage-1 K3-5 + K-screen arms (K6, K7, Gauss K8/K16, row balance)
    strata    the same arms, consequence-stratified (its resamples differ)
    staged    staged all-assayed K3-6 (extra all-assayed sample; label-free
              pool likelihood)
Per family the merged results file holds these configs:
    bestll     per seed, the fit with the highest val_ll among all arms
    bestll_s1  the same among stage-1 K3-5 only (where screen arms exist)
    meanll     the single config with the highest median val_ll over seeds
               (median: a few SQUAREM held-out outliers, down to -700 per
               row, dominate the mean on strata fits)
    pick       Ross's pick, if it is in this family
and is scored by the production pipeline (in-sample p5/p95 points, global
weights), so priors and thresholds come from the mixed fits themselves.

    python -m mv_analysis.bootstrap_model_choice prepare <out dir>
    python -m mv_analysis.bootstrap_model_choice one <cond dir> <dataset> <merged json> <out.json>
    python -m mv_analysis.bootstrap_model_choice run <out dir> [workers]
    python -m mv_analysis.bootstrap_model_choice summary <out dir>
"""
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

M = Path("/data/ross/assay_calibration/multivariate")
S1 = M / "jobs_v2_production_3to5c_50b_3f_112726"
SCREEN = M / "jobs_v2_kscreen_50b_3f_120126"
STAGED = M / "jobs_v2_staged_3to6c_50b_3f_120126" / "staged_allassayed" / "standard" / "integrated" / "tau_0.1"
PICKS = M / "model_review_v2_120226" / "picks_ross_120226.json"
ARMS = ["k6", "k7", "gauss8", "gauss16", "bal05", "bal10"]
DROPPED = {"BRCA2_combined_cluster2_mv", "SCN5A_combined_mv"}
_CACHE = {}


def _load(cond):
    if cond not in _CACHE:
        with gzip.open(cond / "bootstrap_results.json.gz", "rt") as f:
            _CACHE[cond] = json.load(f)
    return _CACHE[cond]


def display(ds):
    return ds.replace("_clinvar_2018", "")


def _pick_key(pick):
    """Ross's pick ("standard K5", "staged K3", "standard Gauss K8") -> (family, arm__cfg)."""
    fam, rest = pick.split(" ", 1)
    k = int(rest.split("K")[1])
    if fam == "staged":
        return "staged", f"staged__{k}c_unc"
    if rest.startswith("Gauss"):
        return fam, f"gauss{k}__{k}c_unc"
    return fam, (f"s1__{k}c_unc" if k <= 5 else f"k{k}__{k}c_unc")


def families(ds):
    """{family: {arm: condition dir}} for an internal dataset name."""
    from mv_analysis.bootscheme_compare import _ds_parse
    gs = _ds_parse(ds)[1]
    fam = {}
    for model in ("standard", "strata"):
        conds = {}
        for arm, root in [("s1", S1)] + [(a, SCREEN / a) for a in ARMS]:
            c = root / model / gs / "tau_0.1"
            if (c / "bootstrap_results.json.gz").exists() and ds in _load(c):
                conds[arm] = c
        if conds:
            fam[model] = conds
    if gs == "integrated" and ds in _load(STAGED):
        fam["staged"] = {"staged": STAGED}
    return fam


def merge(ds, conds, pick_cfg=None):
    """Merged {seed: {config: fit}} and the long val_ll table for one family."""
    rows = []
    for arm, c in conds.items():
        for seed, cfgs in _load(c)[ds].items():
            for cfg, r in cfgs.items():
                v = r.get("val_ll")
                rows.append(dict(seed=int(seed), arm=arm, cfg=cfg, key=f"{arm}__{cfg}",
                                 val_ll=v if v is not None and np.isfinite(v) else np.nan))
    V = pd.DataFrame(rows)
    fit = {(r.seed, r.key): _load(conds[r.arm])[ds][str(r.seed)][r.cfg] for r in V.itertuples()}
    ok = V.dropna(subset=["val_ll"])
    mean = ok.groupby("key").val_ll.median()
    # meanll over the keys present in (nearly) every seed, so an arm with few
    # bootstraps can't win on a lucky subset
    n = ok.groupby("key").seed.nunique()
    meanll = mean[n >= 0.9 * n.max()].idxmax()
    merged, choice = {}, []
    for seed, g in ok.groupby("seed"):
        best = g.loc[g.val_ll.idxmax()]
        d = {"bestll": fit[(seed, best.key)], "meanll": fit.get((seed, meanll))}
        row = dict(seed=seed, bestll=best.key, bestll_val=best.val_ll, n_cands=len(g))
        s1 = g[g.arm == "s1"]
        if len(conds) > 1 and len(s1):
            b1 = s1.loc[s1.val_ll.idxmax()]
            d["bestll_s1"] = fit[(seed, b1.key)]
            row["bestll_s1"] = b1.key
        if pick_cfg:
            d["pick"] = fit.get((seed, pick_cfg))
        merged[str(seed)] = {k: v for k, v in d.items() if v is not None}
        choice.append(row)
    return merged, V, pd.DataFrame(choice), meanll


def prepare(out):
    """Write the merged results file per dataset x family, the val_ll and choice
    tables, and the job list (jobs.tsv)."""
    out = Path(out)
    (out / "merged").mkdir(parents=True, exist_ok=True)
    picks = json.load(open(PICKS))
    names = set()
    for c in [S1 / m / gs / "tau_0.1" for m in ("standard",) for gs in
              ("combined", "fgfr", "integrated", "predictor", "tp53", "tsc2")]:
        names |= set(_load(c))
    jobs, vals, chs, meta = [], [], [], []
    for ds in sorted(names):
        if display(ds) in DROPPED or display(ds) not in picks:
            continue
        pfam, pcfg = _pick_key(picks[display(ds)])
        for fam, conds in families(ds).items():
            merged, V, C, meanll = merge(ds, conds, pcfg if fam == pfam else None)
            f = out / "merged" / f"{display(ds)}__{fam}.json.gz"
            with gzip.open(f, "wt") as fh:
                json.dump({ds: merged}, fh)
            cond = conds.get("s1", conds.get("staged"))
            jobs.append(dict(dataset=ds, family=fam, cond=str(cond), merged=str(f)))
            vals.append(V.assign(dataset=display(ds), family=fam))
            chs.append(C.assign(dataset=display(ds), family=fam))
            meta.append(dict(dataset=display(ds), family=fam, pick=picks[display(ds)],
                             pick_in_family=fam == pfam, pick_key=pcfg if fam == pfam else None, meanll=meanll))
    pd.DataFrame(jobs).to_csv(out / "jobs.tsv", sep="\t", index=False)
    pd.concat(vals).to_csv(out / "val_ll_long.csv", index=False)
    pd.concat(chs).to_csv(out / "choices.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "families.csv", index=False)
    print(f"{len(jobs)} dataset x family jobs -> {out}")


def one(cond, ds, merged, out):
    os.environ["MV_PAPER_FITS_DIR"] = str(cond)
    os.environ["MV_PAPER_RESULTS_JSON"] = str(merged)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import contextlib
    import io
    import warnings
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
    assert str(rj) == str(merged), rj
    gene, gs, cl = _ds_parse(ds)
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(gs, gene, cluster_idx=cl, results_json=rj)
        an = build_gene_set_analysis(ms, gene.lower(), rj, dataset_name=ds, gene_set=gs)
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=8, **DEFAULT_RUN_KWARGS)
    X = np.asarray(an.ms.scores, float)
    ev, lab = report._eval_labels(an.ms, an.p_idx, an.b_idx, gene_set=gs)
    label = np.full(len(X), -1)
    label[np.flatnonzero(ev)] = lab
    res, prior = {}, {}
    for cfg in an.configs:
        r = an.results.get(cfg)
        if r is None:
            continue
        p = _points_at_percentile(r, 5)
        res[cfg] = [None if not np.isfinite(v) else int(v) for v in p]
        prior[cfg] = float(r["median_prior"])
    json.dump(dict(dataset=ds, cond=str(cond), readouts=list(an.ms.dataset_names),
                   measured=(~np.isnan(X)).astype(int).tolist(), label=label.tolist(), points=res,
                   median_prior=prior, seconds=round(time.time() - t0)), open(out, "w"))


def run(out, workers=4):
    out = Path(out)
    (out / "jobs").mkdir(exist_ok=True)
    todo = []
    for r in pd.read_csv(out / "jobs.tsv", sep="\t").itertuples():
        f = out / "jobs" / f"{display(r.dataset)}__{r.family}.json"
        if not f.exists():
            todo.append((r, f))
    running = []
    while todo or running:
        while todo and len(running) < workers:
            r, f = todo.pop(0)
            env = dict(os.environ)
            if r.family == "staged":
                env["MV_EXTRA_SAMPLE"] = "all_assayed"
            log = open(f.with_suffix(".log"), "w")
            p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-m", "mv_analysis.bootstrap_model_choice",
                                  "one", r.cond, r.dataset, r.merged, str(f)], stdout=log, stderr=subprocess.STDOUT,
                                 cwd=str(Path(__file__).resolve().parents[1]), env=env)
            running.append((p, f))
        time.sleep(5)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                print(f"{item[1].name}: exit {item[0].returncode}", flush=True)


def summary(out):
    """bootstrap_model_choice_metrics.csv: one row per dataset x family x config
    (in-sample, all controls on the evaluation set), plus the pick and how
    often each fit wins."""
    from mv_analysis.pattern_weights import _metrics
    out = Path(out)
    fam = pd.read_csv(out / "families.csv")
    rows = []
    for f in sorted((out / "jobs").glob("*.json")):
        J = json.load(open(f))
        ds, family = f.stem.split("__")
        lab = np.array(J["label"])
        for cfg, pts in J["points"].items():
            rows.append(dict(dataset=ds, family=family, cfg=cfg, median_prior=J["median_prior"].get(cfg),
                             **_metrics(pts, lab, np.ones(len(lab), bool))))
    df = pd.DataFrame(rows).merge(fam, on=["dataset", "family"], how="left")
    df.to_csv(out / "bootstrap_model_choice_metrics.csv", index=False)
    C = pd.read_csv(out / "choices.csv")
    W = (C.groupby(["dataset", "family", "bestll"]).size().rename("n_seeds").reset_index()
         .sort_values(["dataset", "family", "n_seeds"], ascending=[True, True, False]))
    W.to_csv(out / "bestll_winners.csv", index=False)
    return df


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prepare":
        prepare(a[1])
    elif a[0] == "one":
        one(*a[1:5])
    elif a[0] == "run":
        run(a[1], int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "summary":
        print(summary(a[1]).to_string())

"""Per-dataset K review material for a v2 production stage-1 run (both models).

For every model x dataset x K: the standard per-gene calibration figure
(report_gene.generate_gene_report: composite-sample marginals with the fitted
mixture and its components, marginal LR+ curves, point regions), plus a data
file for the review page:
  * composite build-up: per K, the median weight of each component in the
    P/LP, B/LB and population composites, components ordered per bootstrap by
    pathogenic enrichment log(w_P / w_B) (so ranks are comparable across
    bootstraps despite label switching);
  * out-of-bag evidence: counts of P/LP and B/LB controls at each point value,
    with zero points split by reason (median LR inside the threshold vs the
    bootstrap spread);
  * metrics and the draft choice from k_choice_table.csv.

    python -m mv_analysis.k_review figures <root> [--workers 2] [--models strata standard]
    python -m mv_analysis.k_review data <root>

Writes under <root>/k_review/: <model>/<dataset>/<config>.webp, k_review_data.json.
The figures are in-sample (all bootstraps); the metrics and evidence counts are
out of bag, as in k_choice. Review aid only; nothing reads its output.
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

ROLE_NAMES = ["P/LP", "B/LB", "population"]


def _conditions(root):
    return sorted(p.parent for p in Path(root).glob("*/*/tau_0.1/bootstrap_results.json.gz"))


def _datasets(cond):
    with gzip.open(cond / "bootstrap_results.json.gz", "rt") as f:
        return sorted(json.load(f).keys())


def _trim_and_webp(png, out, quality=80, keep=24):
    """Drop horizontal bands of blank rows taller than ``keep`` px (the D>3
    layout reserves an empty pairwise area) and save as WebP."""
    from PIL import Image
    im = Image.open(png).convert("RGB")
    a = np.asarray(im)
    blank = (a > 245).all(axis=(1, 2))
    rows, run = [], 0
    for i, b in enumerate(blank):
        run = run + 1 if b else 0
        if run <= keep:
            rows.append(i)
    Image.fromarray(a[rows]).save(out, "WEBP", quality=quality)


def one(cond, ds, out_dir):
    """Figures for one dataset at every K (run in its own process: config
    reads MV_PAPER_FITS_DIR at import)."""
    os.environ["MV_PAPER_FITS_DIR"] = str(cond)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib
    matplotlib.use("Agg")
    from mv_analysis import config
    from mv_analysis.bootscheme_compare import _ds_parse
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    from src.assay_calibration.multivariate_analysis.report_gene import generate_gene_report
    rj = config.PAPER_RESULTS_JSON
    gene, gs, cl = _ds_parse(ds)
    out_dir = Path(out_dir)
    tmp = out_dir / "_png"
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(gs, gene, cluster_idx=cl, results_json=rj)
        an = build_gene_set_analysis(ms, gene.lower(), rj, dataset_name=ds, gene_set=gs)
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=8, **DEFAULT_RUN_KWARGS)
        generate_gene_report(an, gene, str(tmp), configs=None, cache_dir=False)
    for png in tmp.glob(f"{gene}_*_mv_calibration.png"):
        cfg = png.name[len(gene) + 1:-len("_mv_calibration.png")]
        _trim_and_webp(png, out_dir / f"{cfg}.webp")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


def figures(root, workers=2, models=None):
    root = Path(root)
    jobs = []
    for cond in _conditions(root):
        model = cond.parent.parent.name
        if models and model not in models:
            continue
        for ds in _datasets(cond):
            out = root / "k_review" / model / ds
            if len(list(out.glob("*c_unc.webp"))) >= 3:
                continue
            out.mkdir(parents=True, exist_ok=True)
            jobs.append((cond, ds, out))
    print(f"{len(jobs)} datasets to draw", flush=True)
    env = dict(os.environ, LOKY_MAX_CPU_COUNT="16", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    running = []
    while jobs or running:
        while jobs and len(running) < workers:
            cond, ds, out = jobs.pop(0)
            log = open(out / "figures.log", "w")
            p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-m", "mv_analysis.k_review", "one",
                                  str(cond), ds, str(out)], stdout=log, stderr=subprocess.STDOUT, env=env,
                                 cwd=str(Path(__file__).resolve().parents[1]))
            running.append((p, ds, out, log))
        for item in list(running):
            p, ds, out, log = item
            if p.poll() is not None:
                log.close()
                n = len(list(out.glob("*c_unc.webp")))
                print(f"{out.parent.name}/{ds}: exit {p.returncode}, {n} figures", flush=True)
                running.remove(item)
        if running:
            time.sleep(2)


def _arm(gs):
    return "missense" if gs == "combined" else "pooled"


def _composites(fit, M):
    W = np.asarray(fit["weights"], float)
    if M is not None:
        W = (M @ W) / np.maximum(M.sum(1, keepdims=True), 1e-300)
    return W[:3]


def composite_buildup(cond):
    """{dataset: {config: {"ranks": K, role: [median weight per rank]}}}."""
    gs = cond.parent.name
    with gzip.open(cond / "bootstrap_results.json.gz", "rt") as f:
        res = json.load(f)
    out = {}
    for ds, boots in res.items():
        lay = cond / "strata" / f"{ds}.json"
        M = np.array(json.load(open(lay))["compositions"][_arm(gs)], float) if lay.exists() else None
        per = {}
        for seed, cfgs in boots.items():
            for cfg, r in cfgs.items():
                W = _composites(r["fit"], M)
                enr = np.log((W[0] + 1e-6) / (W[1] + 1e-6))
                per.setdefault(cfg, []).append(W[:, np.argsort(enr)])
        out[ds] = {cfg: {role: np.median(np.stack(v), 0)[i].round(4).tolist() for i, role in enumerate(ROLE_NAMES)}
                   for cfg, v in per.items()}
    return out


def evidence_counts(cond):
    d = pd.read_csv(cond / "bootscheme_oob.csv")
    out = {}
    for (ds, cfg), g in d.groupby(["dataset", "config"]):
        rec = {}
        for lab, name in ((1, "P/LP"), (0, "B/LB")):
            h = g[g.label == lab]
            vc = h.points.astype(int).value_counts()
            rec[name] = {str(int(k)): int(v) for k, v in vc.items() if k != 0}
            z = h[h.points == 0]
            rec[name + "_zero"] = {"median": int((z.withheld == "median").sum()),
                                   "spread": int((z.withheld == "spread").sum())}
            rec[name + "_zero"]["other"] = int(len(z)) - sum(rec[name + "_zero"].values())
        out.setdefault(ds, {})[cfg] = rec
    return out


def data(root):
    root = Path(root)
    T = pd.read_csv(root / "k_choice_table.csv")
    recs = {}
    for cond in _conditions(root):
        model, gs = cond.parent.parent.name, cond.parent.name
        build = composite_buildup(cond)
        ev = evidence_counts(cond)
        for ds in build:
            t = T[(T.model == model) & (T.dataset == ds)]
            metrics = {r.config: {k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else
                                                                  bool(v) if isinstance(v, (bool, np.bool_)) else v))
                                  for k, v in r._asdict().items()
                                  if k in ("n_controls", "mcc", "determinate", "errors", "accuracy", "collapse",
                                           "empty", "spike", "eligible", "chosen", "mcc_only", "fixed",
                                           "all_k_collapse", "n_plp", "n_blb", "tp", "tn", "fp", "fn", "mes_plp", "mes_blb", "mes_avg",
                                           "pick_mes_plp", "pick_mes_avg", "heldout", "heldout_diff",
                                           "heldout_diff_se", "heldout_best", "heldout_1se", "heldout_outlier")}
                       for r in t.itertuples()}
            figs = sorted(p.stem for p in (root / "k_review" / model / ds).glob("*c_unc.webp"))
            recs.setdefault(ds, {"gene_set": gs})[model] = dict(build=build[ds], evidence=ev.get(ds, {}),
                                                               metrics=metrics, figures=figs)
    with open(root / "k_review" / "k_review_data.json", "w") as f:
        json.dump(recs, f, separators=(",", ":"))
    print(f"{len(recs)} datasets -> {root / 'k_review' / 'k_review_data.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("figures"); a.add_argument("root"); a.add_argument("--workers", type=int, default=2)
    a.add_argument("--models", nargs="+")
    a = sub.add_parser("data"); a.add_argument("root")
    a = sub.add_parser("one"); a.add_argument("cond"); a.add_argument("ds"); a.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "figures":
        figures(a.root, a.workers, a.models)
    elif a.cmd == "data":
        data(a.root)
    else:
        one(Path(a.cond), a.ds, a.out)

"""Pattern-weight simulation (Ross 2026-12-03): does re-estimating a sample's
mixture weights for a sparse readout pattern give better evidence than the
production model's one weight vector per sample?

Why: the MV mixture uses one weight vector per sample (P/LP, B/LB, ...) for
every readout. A variant measured on only some readouts is scored with those
weights marginalised onto its readouts, which assumes the sample's rows on a
sparse readout look like the sample as a whole. TP53 KawOligo breaks this:
its 12 P/LP are tetramerisation-domain variants (WT-like on transactivation,
monomeric), and with global weights none gets pathogenic evidence. Post-hoc
re-estimation of the weights on the pattern's rows (mv_calibration,
MV_MARGINAL_WEIGHT_*) is the candidate fix; it cannot be checked on real data
where a pattern has (almost) no controls (PTEN: 1 B/LB on Mighell), so it is
checked here against a known truth.

Truths (analysis.bootstrap_design_sim.real_scenarios; each dataset keeps its
real rows, readout patterns and samples, scores are redrawn):
  mar        setting "main": a class looks the same whichever readouts a
             variant was measured on. Re-estimation should gain nothing here.
  subset     setting "subset": each class has a domain part (TP53: rows
             measured on KawOligo; PTEN: rows missing Matreyek) and a core
             part, each with densities fitted to the real rows of that part;
             for PTEN the domain benign rows are WT-like on Mighell
             (SUBSET_B_CLEAN).
  marovl,    the same with ovl_mid's class contamination (10% of P / 5% of B
  subsetovl  gnomAD rows look like the other class): the clean truths are
             almost perfectly separated (TP53 at +-8 points), so overstatement
             cannot show there; these cap the true evidence near +4 / -3.
The true log LR of every row is exact (oracle).

Fits: production code (hpc/prepare.py with MV_SIM_SCORES, run_array_task,
aggregate_results), standard 4-sample model, sample x pattern bootstrap, 3
fits per bootstrap, at Ross's K (TP53_tp53 K6, PTEN K3 standard).
Pilot (2026-12-03/04, patternw_sim_120326): mar + subset, 2 reps x 10 boots,
fitted locally (PTEN only; TP53 K6 fits are cluster-sized). Cluster run
(Ross 2026-12-04): all four truths, 3 reps x 50 boots x 3 fits, one bundle.

Scoring (mv_analysis.pattern_weights one, MV_SIM_SCORES set): every mode in
MODES below on the same fits:
  global                 production
  support0.1_loo         re-estimate where the pattern holds < 10% of the
                         sample's rows, from all rows (current option)
  support0.1_loo_train   the same from each fit's own training resample
  em_loo / em_loo_train  re-estimate every partial pattern
  *_min<n>_*             keep the global weights for a sample with < n rows
                         on the pattern (n = 3, 5, 10, 20)
Evaluation (evaluate): per truth x dataset x replicate x mode, on the
unlabelled rows with a known true class (gnomAD) and on the labelled
controls, overall and for the domain rows: points at the TRUE prior
(production rule on the p5 / p95 log LR) against the oracle's points --
overstatement (more points than the oracle, same direction), wrong
direction, understatement (fewer), oracle recall (share of oracle-
determinate rows given same-direction points) -- and the log-LR error of
the median (bias, mean absolute error), each split by the true class.

    python -m analysis.bootstrap_design_sim.pattern_weight_sim simulate <root> --reps 2
    python -m analysis.bootstrap_design_sim.pattern_weight_sim build <root> --reps 2 --boots 10
    python -m analysis.bootstrap_design_sim.pattern_weight_sim fit <root> --workers 4 --cpus 16
  or, for the cluster (one bundle at <root>/fits; results copied back there):
    python -m analysis.bootstrap_design_sim.pattern_weight_sim bundle <root> --reps 3 --boots 50
    (copy the returned results into <root>/fits, then)
    python -m analysis.bootstrap_design_sim.pattern_weight_sim aggregate <root> --boots 50
    python -m analysis.bootstrap_design_sim.pattern_weight_sim score <root> --workers 6
    python -m analysis.bootstrap_design_sim.pattern_weight_sim evaluate <root>

<root>/dump holds the real rows (MV_SIM_DUMP run of hpc/prepare.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
# truth name (no underscore): (simulation dir <root>/sim_<dir>, setting).
# Settings sharing a truth pickle share a dir (main / ovl_mid; subset / subset_ovl_mid).
TRUTHS = {"mar": ("mar", "main"), "subset": ("subset", "subset"),
          "marovl": ("mar", "ovl_mid"), "subsetovl": ("subset", "subset_ovl_mid")}
PILOT_TRUTHS = ["mar", "subset"]
# dataset label: (subrun, pipelines, gene, K)
DATASETS = {"TP53_tp53_mv": ("tp53", ["tp53"], "TP53", 6),
            "PTEN_mv_clinvar_2018": ("integrated", ["integrated"], "PTEN", 3)}
# production; the support-10% rule and EM on every partial pattern, each from
# all rows or from the fit's own training rows (_train), with no row guard or
# a guard of 3 / 5 / 10 / 20 rows (Ross 2026-12-04: 10 alone was ad hoc).
# Guards and rules are applied when scoring, so they cost no extra fits.
MODES = ["global"] + [f"{r}{g}_loo{t}" for r in ("support0.1", "em") for g in ("", "_min3", "_min5", "_min10", "_min20")
                      for t in ("", "_train")]


def simulate(root, reps, truths=None):
    from analysis.bootstrap_design_sim import real_scenarios as rs
    root = Path(root)
    by_dir = {}
    for t in truths or TRUTHS:
        d, setting = TRUTHS[t]
        by_dir.setdefault(d, []).append(setting)
    for d, settings in by_dir.items():
        rs.simulate(root / "dump", root / f"sim_{d}", reps, tuple(settings), workers=2)


def build(root, reps, boots, n_fits=3, truths=None, fits="fits"):
    """One bundle per truth x dataset at <root>/<fits>/<truth>_<gene>."""
    sys.path.insert(0, str(REPO / "hpc"))
    import build_v2_bundles as B
    root = Path(root)
    out = []
    for name in truths or PILOT_TRUTHS:
        d, setting = TRUTHS[name]
        for ds, (sub, pipes, gene, K) in DATASETS.items():
            b = root / fits / f"{name}_{gene.lower()}"
            B.sim(b, root / f"sim_{d}", {"standard": "none", "strata": "none"},
                  reps, settings=(setting,), n_boot=boots, n_fits=n_fits, candidates=["standard_pattern"],
                  subruns={sub: pipes}, genes={sub: [gene]}, ks=[K])
            out.append(b)
    return out


def bundle(root, reps, boots, n_fits=3):
    """The cluster bundle: every truth x dataset built under <root>/parts, then
    combined into one job array at <root>/fits (conditions
    <truth>_<gene>/standard_pattern/<setting>/rep_<r>/<subrun>/tau_0.1, the
    layout score/evaluate read). Tar <root>/fits only."""
    sys.path.insert(0, str(REPO / "hpc"))
    import build_v2_bundles as B
    root = Path(root)
    parts = build(root, reps, boots, n_fits, truths=list(TRUTHS), fits="parts")
    B.combine(root / "fits", [(p.name, p) for p in parts])


def _pool(cmds, workers, env_extra=None):
    """Run (cmd, log, env) tuples, `workers` at a time."""
    todo, running = list(cmds), []
    while todo or running:
        while todo and len(running) < workers:
            cmd, log, env = todo.pop(0)
            running.append((subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=str(REPO),
                                             env={**os.environ, **(env or {})}), log))
        time.sleep(5)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                print(f"{Path(item[1]).name}: exit {item[0].returncode}", flush=True)


def fit(root, workers=4, cpus=16):
    """Every array task of every bundle, locally; then aggregate each condition."""
    root = Path(root)
    cmds = []
    for b in sorted((root / "fits").iterdir()):
        for a in sorted((b / "jobs").glob("array_*.pkl")):
            i = int(a.stem.split("_")[1])
            cmds.append((["nice", "-n", "19", sys.executable, str(REPO / "hpc" / "run_array_task.py"), str(b), str(i)],
                         str(b / f"fit_{i:04d}.log"), {"SLURM_CPUS_PER_TASK": str(cpus), "OMP_NUM_THREADS": "1"}))
    _pool(cmds, workers)
    aggregate(root)


def aggregate(root, boots=None):
    """hpc/aggregate_results.py on each condition (tau_0.1) dir separately:
    every condition holds the same dataset name, so one run over fits/ would
    collide them. Reports the seeds per condition (and short ones vs boots)."""
    conds = _conditions(root, need_results=False)
    for cond in conds:
        seeds = sorted({int(p.stem.split("_")[1]) for p in cond.glob("*/bootstrap_*_best_fits.pkl")})
        short = boots is not None and len(seeds) < boots
        print(f"{cond.relative_to(Path(root, 'fits'))}: {len(seeds)} seeds{'  << SHORT' if short else ''}", flush=True)
        if not seeds:
            continue
        subprocess.run(["nice", "-n", "19", sys.executable, str(REPO / "hpc" / "aggregate_results.py"), str(cond)],
                       cwd=str(REPO), stdout=subprocess.DEVNULL, check=True)
    print(f"{len(conds)} conditions", flush=True)


def _conditions(root, need_results=True):
    """Condition dirs: fits/<truth>_<gene>/<candidate>/<setting>/rep_<r>/<subrun>/tau_0.1."""
    out = []
    for c in sorted(Path(root, "fits").glob("*/*/*/rep_*/*/tau_0.1")):
        if not need_results or (c / "bootstrap_results.json.gz").exists():
            out.append(c)
    return out


def score(root, workers=6, modes=None):
    import gzip
    root = Path(root)
    (root / "scores").mkdir(exist_ok=True)
    cmds = []
    for c in _conditions(root):
        truth = c.parts[-6].rsplit("_", 1)[0]
        setting, rep = c.parts[-4], c.parts[-3]
        assert TRUTHS[truth][1] == setting, (truth, setting)
        with gzip.open(c / "bootstrap_results.json.gz", "rt") as f:
            dss = list(json.load(f))
        for ds in dss:
            for m in modes or MODES:
                out = root / "scores" / f"{truth}__{ds}__{rep}__{m}.json"
                if out.exists():
                    continue
                cmds.append((["nice", "-n", "19", sys.executable, "-m", "mv_analysis.pattern_weights", "one", str(c), ds, m,
                              str(out)], str(out.with_suffix(".log")),
                             {"MV_SIM_SCORES": str(root / f"sim_{TRUTHS[truth][0]}" / setting / rep),
                              "OMP_NUM_THREADS": "1"}))
    _pool(cmds, workers)


def _pts(lo, hi, lc):
    from analysis.bootstrap_design_sim.real_scenarios import _pts as p
    lo, hi = np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=0.0)
    return p(lo, hi, lc)


def evaluate(root):
    from analysis.bootstrap_design_sim.real_scenarios import SUBSET_SPLIT, _subset_spec, domain_rows
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    root = Path(root)
    rows = []
    for f in sorted((root / "scores").glob("*.json")):
        truth, ds, rep, mode = f.stem.split("__")
        J = json.load(open(f))
        if not J.get("oracle") or not J.get("lr_q"):
            continue
        O = J["oracle"]
        tll = np.array([np.nan if v is None else v for v in O["true_log_lr"]], float)
        tc = np.array(O["true_class"])
        gm = np.array(O["gnomad"], bool)
        lab = np.array(J["label"])
        meas = np.array(J["measured"], bool)
        X = np.where(meas, 0.0, np.nan)
        dom = domain_rows(J["readouts"], X, _subset_spec(ds, SUBSET_SPLIT))
        lc = float(np.log(get_tavtigian_constant(round(O["true_prior"], 4))))
        orc = _pts(tll, tll, lc)
        for cfg, q in J["lr_q"].items():
            p5, p95, med = (np.array([np.nan if v is None else v for v in r], float) for r in q)
            pts = _pts(p5, p95, lc)
            ok = np.isfinite(tll) & np.isfinite(med)
            for grp, gmask in (("all", ok), ("domain", ok & dom), ("core", ok & ~dom)):
                for who, wm in (("gnomAD", gm), ("controls", lab >= 0)):
                    for cls in (1, 0):
                        cl = (tc == cls) if who == "gnomAD" else (lab == cls)
                        m = gmask & wm & cl
                        if not m.any():
                            continue
                        same = np.sign(pts[m]) == np.sign(orc[m])
                        det = orc[m] != 0
                        rows.append(dict(
                            truth=truth, dataset=ds, rep=rep, mode=mode, config=cfg, group=grp, rows=who,
                            true_class="P" if cls == 1 else "B", n=int(m.sum()),
                            oracle_recall=float((same & (pts[m] != 0))[det].mean()) if det.any() else np.nan,
                            correct_points=float((np.sign(pts[m]) == (1 if cls == 1 else -1)).mean()),
                            wrong_points=float((np.sign(pts[m]) == (-1 if cls == 1 else 1)).mean()),
                            overstatement=float(((np.abs(pts[m]) > np.abs(orc[m])) & same & (pts[m] != 0)).mean()),
                            wrong_direction=float(((pts[m] != 0) & (orc[m] != 0) & ~same).mean()),
                            understatement=float(((np.abs(pts[m]) < np.abs(orc[m])) & (np.sign(pts[m]) != -np.sign(orc[m]))).mean()),
                            lr_bias=float(np.mean(med[m] - tll[m])), lr_mae=float(np.mean(np.abs(med[m] - tll[m]))),
                            mean_points=float(pts[m].mean()), mean_oracle_points=float(orc[m].mean())))
    E = pd.DataFrame(rows)
    E.to_csv(root / "pw_sim_eval.csv", index=False)
    S = (E.groupby(["truth", "dataset", "group", "rows", "true_class", "mode"])
         .mean(numeric_only=True).round(3).reset_index())
    S.to_csv(root / "pw_sim_eval_summary.csv", index=False)
    return E, S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "build", "bundle", "fit", "aggregate", "score", "evaluate"])
    ap.add_argument("root")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--boots", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cpus", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "simulate":
        simulate(a.root, a.reps)
    elif a.cmd == "build":
        build(a.root, a.reps, a.boots)
    elif a.cmd == "bundle":
        bundle(a.root, a.reps, a.boots)
    elif a.cmd == "fit":
        fit(a.root, a.workers, a.cpus)
    elif a.cmd == "aggregate":
        aggregate(a.root, a.boots)
    elif a.cmd == "score":
        score(a.root, a.workers)
    else:
        print(evaluate(a.root)[1].to_string())

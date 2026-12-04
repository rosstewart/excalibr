"""Percentile-rule simulation (LABEL-seq plan 2026-12-04, Steps 1-2;
~/.claude/plans/logical-launching-teapot.md).

Question: at which bootstrap percentile q does multivariate (MV) evidence
overstate as rarely as univariate ExCALIBR does at its 5th/95th percentile?
The answer q* may depend on the number of readouts, their correlation, the
information each adds, missingness and sample sizes, so the design varies
one factor at a time from a LABEL-seq-like baseline (as the calibration-
quality and prior simulations do).

Generative model (Gaussian, closed-form truth). D readouts with unit
variance and within-class correlation rho (Sigma = (1 - rho) I + rho 11'):
    benign                   N(0, Sigma)
    pathogenic, measured     N(-kappa a, Sigma)   (share gamma of pathogenic)
    pathogenic, unmeasured   N(0, Sigma)
with a the information profile (equal: a_j = 1; one_strong: 1, 0.3, 0.3, ...;
decay: 0.6^j). The true LR of an observed sub-vector x_S is
    [gamma N(x_S; -kappa a_S, Sigma_SS) + (1 - gamma) N(x_S; 0, Sigma_SS)] / N(x_S; 0, Sigma_SS).

Samples: P/LP (n_p pathogenic), B/LB (n_b benign), gnomAD (n_g, pathogenic
with probability pi), synonymous (n_s benign) and, for the staged
all-assayed arm only, n_a further unlabelled assayed variants (pathogenic
with probability pi); the all-assayed pool is every row. Missingness:
none; mcar (each readout but the first missing with probability f); block
(readouts 2..D missing together with probability f); region (coverage of
readouts 2..D depends on a position drawn Beta(4, 4) for pathogenic
variants, uniform otherwise, so coverage tracks pathogenicity). The first
readout is always observed.

Fits are the production MV fitter in-process (fit_utils/fit.Fit on a minimal
multiscoreset, as Arm A), configured like the LABEL-seq bundles: 3 restarts
(Gaussian, 1-direction, 2-direction skew), SQUAREM, pathogenic share 0.1
for the standard arm, staged start + all-assayed component pool for the
staged arm (production staged jobs carry no pathogenic-share weighting).
Class weights follow production (benign = mean of the B/LB and synonymous
rows), and bootstraps are kept as production keeps them (per-bootstrap
prior estimate in (0, 1); collapsed fits, LR = 1 everywhere, are kept and
counted). Evidence uses the TRUE prior, so differences reflect the
bootstrap spread and the fit, not prior estimation.

Evaluation: held-out draws per class (P/LP mix, B/LB, population) with the
design's missingness. Per percentile q in PCT_GRID, pathogenic points from
the q-th and benign points from the (100 - q)-th percentile of the
bootstrap log LR+. Metrics (evidence_metrics) per class and q: overstatement
(beyond the truth on the side claimed, wrong direction included, as
calibration_quality.run.compare; split by the estimate's direction), the
same-sign-only version (Arm A's), understatement (short of the truth on the
truth's side; split by the truth's direction), wrong direction, mean |points|.

Univariate reference (same draw): each readout alone through the production
univariate pipeline (calibration_quality.run fit_arm / calibrate, Gaussian
K 2, monotone, true prior), at its own 5th/95th percentile, scored against
that readout's own exact LR with the same metrics.

    python -m analysis.bootstrap_design_sim.percentile_sim pilot <out_dir> [--cells baseline D6 rho0.85] [--reps 1] [--B 20]
    python -m analysis.bootstrap_design_sim.percentile_sim make <out_dir> [--reps 20] [--B 100]
    python -m analysis.bootstrap_design_sim.percentile_sim run <out_dir> --index 0 --per-index 4 --workers 16
    python -m analysis.bootstrap_design_sim.percentile_sim collect <out_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

PCT_GRID = (2.5, 5, 7.5, 10, 15, 20, 25, 30, 40, 50)
N_EVAL = 2000          # held-out draws per class
TAU = 0.1              # pathogenic share (standard arm), as the LABEL-seq bundles
N_FITS = 3             # restarts per bootstrap: Gaussian, q1, q2 (never fewer)

BASE = dict(D=3, n_p=25, n_b=100, n_g=500, n_s=200, n_a=1000, kappa=1.5, info="equal", rho=0.3,
            miss="mcar", missfrac=0.1, gamma=1.0, pi=0.25)
SLICES = {
    "D": (2, 3, 4, 6, 8),       # D = 1 has no MV fit (production sends it to univariate ExCALIBR)
    "n_p": (5, 10, 25, 50, 100),
    "n_b": (25, 100, 300),
    "kappa": (1.0, 1.5, 2.5),
    "rho": (0.0, 0.3, 0.6, 0.85),
    "info": ("equal", "one_strong", "decay"),
    "missing": (("none", 0.0), ("mcar", 0.1), ("mcar", 0.3), ("mcar", 0.6), ("block", 0.3), ("region", 0.0)),
    "gamma": (1.0, 0.5),
}
ARMS = {"standard": dict(), "staged": dict(init_strategy="staged", component_pool="all_assayed")}
KS = (2, 4)            # truth-appropriate K, and a larger one
# Restart set per bootstrap. "gaussian": 3 Gaussian restarts (Fit gaussian_only), matched to the
# Gaussian truth and ~50x cheaper. "production": the production Gaussian / q1 / q2 mix (the q2
# restart alone takes ~150 s at K2 here and loses on held-out likelihood). The pilot compares them.
RESTARTS = ("gaussian", "production")


# ── design ───────────────────────────────────────────────────────────────

def cell_id(c):
    return (f"D{c['D']}_np{c['n_p']}_nb{c['n_b']}_k{c['kappa']:g}_{c['info']}_r{c['rho']:g}"
            f"_{c['miss']}{c['missfrac']:g}_g{c['gamma']:g}")


def design():
    cells = {}
    for factor, levels in SLICES.items():
        for lv in levels:
            c = dict(BASE)
            if factor == "missing":
                c["miss"], c["missfrac"] = lv
            else:
                c[factor] = lv
            c["cell_id"] = cell_id(c)
            c.setdefault("factor", factor)
            cells.setdefault(c["cell_id"], c)
    return list(cells.values())


def rng_for(cell, rep):
    return np.random.default_rng([zlib.crc32(cell["cell_id"].encode()), int(rep)])


def profile(c):
    D = c["D"]
    if c["info"] == "one_strong":
        return np.r_[1.0, np.full(D - 1, 0.3)]
    if c["info"] == "decay":
        return 0.6 ** np.arange(D)
    return np.ones(D)


def sigma(c):
    D, rho = c["D"], c["rho"]
    return (1 - rho) * np.eye(D) + rho * np.ones((D, D))


def _draw(rng, n, c, path_frac):
    is_path = rng.random(n) < path_frac
    measured = is_path & (rng.random(n) < c["gamma"])
    X = rng.multivariate_normal(np.zeros(c["D"]), sigma(c), size=n)
    X[measured] -= c["kappa"] * profile(c)
    return X, is_path


def _mask(rng, n, c, is_path):
    D, f = c["D"], c["missfrac"]
    obs = np.ones((n, D), bool)
    if D == 1 or c["miss"] == "none":
        return obs
    if c["miss"] == "mcar":
        obs[:, 1:] = rng.random((n, D - 1)) >= f
    elif c["miss"] == "block":
        obs[:, 1:] = (rng.random(n) >= f)[:, None]
    elif c["miss"] == "region":
        u = np.where(is_path, rng.beta(4, 4, n), rng.random(n))
        for j in range(1, D):
            a = (j - 1) / D * 0.6
            obs[:, j] = (u >= a) & (u <= a + 0.6)
    return obs


def _rows(rng, n, c, path_frac):
    X, ip = _draw(rng, n, c, path_frac)
    X[~_mask(rng, n, c, ip)] = np.nan
    return X, ip


def make_data(rng, c):
    """Samples in a fixed order (P/LP, B/LB, gnomAD, synonymous, unlabelled
    assayed), plus held-out draws per class."""
    parts = [_rows(rng, c["n_p"], c, 1.0), _rows(rng, c["n_b"], c, 0.0), _rows(rng, c["n_g"], c, c["pi"]),
             _rows(rng, c["n_s"], c, 0.0), _rows(rng, c["n_a"], c, c["pi"])]
    X = np.vstack([p[0] for p in parts])
    sample = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])
    ev = {"P/LP": _rows(rng, N_EVAL, c, 1.0)[0], "B/LB": _rows(rng, N_EVAL, c, 0.0)[0]}
    Xp, ip = _rows(rng, N_EVAL, c, c["pi"])
    ev["population"] = Xp
    return dict(X=X, sample=sample, eval=ev, eval_pop_is_path=ip)


def true_log_lr(X, c, dims=None):
    """Exact log LR+ (pathogenic mix gamma vs benign) on each row's observed
    readouts; dims restricts to those readouts (univariate reference)."""
    from scipy.stats import multivariate_normal as mvn
    S, mu = sigma(c), -c["kappa"] * profile(c)
    if dims is not None:
        S, mu = S[np.ix_(dims, dims)], mu[dims]
    out = np.full(len(X), np.nan)
    obs = ~np.isnan(X)
    pats = {}
    for i, o in enumerate(obs):
        if o.any():
            pats.setdefault(o.tobytes(), []).append(i)
    g = c["gamma"]
    for _, idx in pats.items():
        d = np.flatnonzero(obs[idx[0]])
        Xs = X[np.ix_(idx, d)]
        l0 = np.atleast_1d(mvn(np.zeros(len(d)), S[np.ix_(d, d)]).logpdf(Xs))
        l1m = np.atleast_1d(mvn(mu[d], S[np.ix_(d, d)]).logpdf(Xs))
        l1 = np.logaddexp(np.log(g) + l1m, np.log1p(-g) + l0) if g < 1 else l1m
        out[idx] = l1 - l0
    return out


# ── shared evidence metric ───────────────────────────────────────────────

def points(lo, hi, lc):
    """Production rule: pathogenic points where the lower bound of log LR+
    passes a threshold, benign where the upper bound does (Tavtigian)."""
    pts = np.zeros(len(lo), int)
    for pv in range(1, 9):
        pts[lo >= pv / 8 * lc] = pv
    for pv in range(1, 9):
        pts[hi <= -pv / 8 * lc] = -pv
    return pts


def evidence_metrics(est, ref):
    """Estimated vs true points on the same variants (two-sided)."""
    est, ref = np.asarray(est), np.asarray(ref)
    over_p = est > np.maximum(ref, 0)
    over_b = est < np.minimum(ref, 0)
    wrong = ((est > 0) & (ref < 0)) | ((est < 0) & (ref > 0))
    same = (np.sign(est) == np.sign(ref)) & (est != 0)
    tp, tb = ref > 0, ref < 0
    return dict(
        over=float((over_p | over_b).mean()), over_path=float(over_p.mean()), over_ben=float(over_b.mean()),
        over_same_sign=float((same & (np.abs(est) > np.abs(ref))).mean()),
        over_pts=float(np.where(over_p, est - np.maximum(ref, 0), np.where(over_b, np.minimum(ref, 0) - est, 0)).mean()),
        under_path=float((tp & (est < ref)).mean()), under_ben=float((tb & (est > ref)).mean()),
        under_pts=float(np.where(tp, np.clip(ref - est, 0, None), np.where(tb, np.clip(est - ref, 0, None), 0)).mean()),
        wrong=float(wrong.mean()), determinate=float((est != 0).mean()),
        mean_abs=float(np.abs(est).mean()), truth_mean_abs=float(np.abs(ref).mean()),
        truth_determinate=float((ref != 0).mean()))


# ── MV fits ──────────────────────────────────────────────────────────────

NAMES = ["Pathogenic/Likely Pathogenic", "Benign/Likely Benign", "gnomAD", "Synonymous"]


class _SimMS:
    """Minimal multiscoreset for Fit (as Arm A's), with an optional
    all_assayed pool sample (multi-hot: every row)."""

    def __init__(self, X, members, names):
        self._scores = np.asarray(X, float)
        self._sample_assignments = np.asarray(members, bool)
        self._names = list(names)
        self.sample_counts = self._sample_assignments.sum(axis=0)
        D = self._scores.shape[1]
        self.dataset_names = [f"r{j}" for j in range(D)]
        self.kept_variants = [f"v{i}" for i in range(len(X))]
        self.categorical_dims = {}
        self.is_multivariate = True
        self.n_assays = D

    @property
    def scores(self):
        return self._scores

    @property
    def sample_assignments(self):
        return self._sample_assignments[:, self.sample_counts > 0]

    @property
    def sample_names(self):
        return [x for x, k in zip(self._names, self.sample_counts) if k > 0]


def build_ms(data, arm):
    s = data["sample"]
    if arm == "standard":
        keep = s < 4
        M = np.zeros((keep.sum(), 4), bool)
        M[np.arange(keep.sum()), s[keep]] = True
        return _SimMS(data["X"][keep], M, NAMES)
    M = np.zeros((len(s), 5), bool)
    lab = s < 4
    M[np.flatnonzero(lab), s[lab]] = True
    M[:, 4] = True
    return _SimMS(data["X"], M, NAMES + ["all_assayed"])


def share_proportions(ms, tau):
    """prepare.pathogenic_share_proportions for the four standard samples."""
    obs = ~np.isnan(ms.scores).all(axis=1)
    n = ms.sample_assignments[obs].sum(axis=0).astype(float)
    names = ms.sample_names
    path = [i for i, x in enumerate(names) if x == NAMES[0]]
    ref = [i for i, x in enumerate(names) if x in NAMES[1:]]
    if not path or not ref or n[path].sum() == 0:
        return None
    f = max(1.0, tau * n[ref].sum() / n[path].sum())
    if f == 1.0:
        return None
    p = n.copy()
    p[path] *= f
    return p.tolist()


def _log_mix(params, w, X):
    from scipy.special import logsumexp
    from src.assay_calibration.multivariate_analysis.mv_calibration import _comp_logpdf
    lf = np.stack([_comp_logpdf(X, params, k) for k in range(len(params))])
    return logsumexp(np.log(np.asarray(w) + 1e-300)[:, None] + lf, axis=0)


def _log_lr(params, wP, wB, X):
    return _log_mix(params, wP, X) - _log_mix(params, wB, X)


def class_weights(W):
    """Production class weights (benign_method "avg"): pathogenic = P/LP
    row, benign = mean of the B/LB and synonymous rows (sample order NAMES;
    every sample is non-empty here, so rows are not compacted)."""
    return W[0], (W[1] + W[3]) / 2


def production_prior(params, wP, wB, Xg):
    """The production per-bootstrap prior (MVCalibrationAnalysis.
    _compute_prior_em, standard mode) on the gnomAD rows; production drops
    the bootstrap when it is not in (0, 1). Evidence here still uses the
    true prior."""
    from src.assay_calibration.fit_utils.point_ranges import estimate_prior_from_class_densities
    Xg = Xg[~np.isnan(Xg).all(axis=1)]
    f1, f2 = np.exp(_log_mix(params, wP, Xg)), np.exp(_log_mix(params, wB, Xg))
    ok = np.isfinite(f1) & np.isfinite(f2)
    return float(estimate_prior_from_class_densities(f1[ok], f2[ok], mode="standard"))


def mv_bootstrap_lr(ms, arm, K, B, Xe, restarts="gaussian"):
    """(n_boot, n_eval) log LR+ of the best restart per bootstrap, keeping
    the bootstraps production keeps, plus counts: dropped (no fit or prior
    outside (0, 1)) and collapsed (kept, but P/LP and benign weights equal,
    so LR = 1 everywhere, as production would keep them too)."""
    from src.assay_calibration.fit_utils.fit import Fit
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    kw = dict(ARMS[arm])
    if arm == "standard":
        sp = share_proportions(ms, TAU)
        if sp is not None:
            kw.update(sample_proportions=sp, anchor_weight_scale=True)
    kw.setdefault("init_strategy", "kmeans")
    if restarts == "gaussian":
        kw["gaussian_only"] = True
    Xg = ms.scores[ms.sample_assignments[:, ms.sample_names.index(NAMES[2])]]
    L, priors, info = [], [], dict(dropped=0, collapsed=0)
    for b in range(B):
        jobs = Fit(ms).generate_fit_jobs([K], bootstrap_seed=b, master_seed=0, num_fits=N_FITS, latent_q=2,
                                         check_monotonic=False, min_overlap_rows=1, verbose_overlap=False,
                                         em_accelerator="squarem", **kw)
        res = [Fit.execute_fit_job(j) for j in jobs]
        res = [r for r in res if r is not None and np.isfinite(r.get("val_ll", -np.inf))]
        fit = (MVCalibrationAnalysis._reconstitute_params(None, max(res, key=lambda r: r["val_ll"])["fit"])
               if res else None)
        if fit is None:
            info["dropped"] += 1
            continue
        wP, wB = class_weights(np.asarray(fit["weights"], float))
        prior = production_prior(fit["component_params"], wP, wB, Xg)
        if not np.isfinite(prior) or prior <= 0 or prior >= 1:
            info["dropped"] += 1
            continue
        info["collapsed"] += int(np.abs(wP - wB).max() < 1e-3)
        priors.append(prior)
        L.append(_log_lr(fit["component_params"], wP, wB, Xe))
    info["median_fitted_prior"] = float(np.median(priors)) if priors else np.nan
    return np.asarray(L), info


# ── univariate reference ─────────────────────────────────────────────────

def univariate_reference(data, c, B, R, lc, readouts=None):
    """Each readout alone (or those in `readouts`), production univariate
    pipeline at p5/p95 and the true prior; metrics vs that readout's own
    exact LR."""
    from analysis.calibration_quality.run import build_scoreset, calibrate, fit_arm, points_of
    rows = []
    s, X = data["sample"], data["X"]
    for j in (range(c["D"]) if readouts is None else readouts):
        samples = [X[(s == k) & ~np.isnan(X[:, j]), j] for k in range(4)]
        ss, _ = build_scoreset(samples)
        fits, seeds = fit_arm(ss, B, R)
        cal = calibrate(ss, fits, seeds, manual_prior=c["pi"]) if fits else None
        for cls, Xe in data["eval"].items():
            o = ~np.isnan(Xe[:, j])
            ref = points(*(2 * [true_log_lr(Xe[o][:, [j]], c, dims=[j])]), lc)
            est = points_of(cal, Xe[o, j]) if cal is not None else np.zeros(o.sum(), int)
            rows.append(dict(method="univariate", readout=j, eval=cls, q=5.0, n_boot=len(fits),
                             no_calibration=cal is None, **evidence_metrics(est, ref)))
    return rows


# ── one replicate ────────────────────────────────────────────────────────

def run_cell(cell, rep, B=100, R=4, arms=None, ks=None, univariate=True, restarts="gaussian", readouts=None):
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    warnings.filterwarnings("ignore")
    t0 = time.time()
    data = make_data(rng_for(cell, rep), cell)
    lc = float(np.log(get_tavtigian_constant(round(cell["pi"], 4))))
    Xe = np.vstack(list(data["eval"].values()))
    cls = np.concatenate([np.full(len(v), k) for k, v in data["eval"].items()])
    ref = points(*(2 * [true_log_lr(Xe, cell)]), lc)
    out = []
    for arm in (ARMS if arms is None else arms):
        for K in (KS if ks is None else ks):
            t = time.time()
            L, info = mv_bootstrap_lr(build_ms(data, arm), arm, K, B, Xe, restarts)
            base = dict(method="mv", arm=arm, K=K, restarts=restarts, n_boot=len(L), **info,
                        fit_seconds=round(time.time() - t, 1))
            if not len(L):
                out.append(dict(base, status="no fits"))
                continue
            spread = np.nanmedian(np.nanpercentile(L, 95, 0) - np.nanpercentile(L, 5, 0))
            for q in PCT_GRID:
                pts = points(np.nanpercentile(L, q, 0), np.nanpercentile(L, 100 - q, 0), lc)
                for k in data["eval"]:
                    m = cls == k
                    out.append(dict(base, eval=k, q=q, spread=float(spread), **evidence_metrics(pts[m], ref[m])))
    if univariate:
        out += univariate_reference(data, cell, B, R, lc, readouts)
    for r in out:
        r.update(cell_id=cell["cell_id"], factor=cell.get("factor"), rep=int(rep), B=B,
                 **{k: cell[k] for k in BASE}, seconds=round(time.time() - t0, 1))
    return out


# ── task runner (as analysis.bootstrap_design_sim.tasks) ─────────────────

def _task_id(t):
    tail = "" if t["part"].startswith("univariate") else f"_{t.get('restarts', 'gaussian')}"
    return f"{t['cell']['cell_id']}__rep{t['rep']}__{t['part']}{tail}"


def _parts(cell):
    """MV parts (arm x K) and one univariate part per readout."""
    return [f"{a}_K{k}" for a in ARMS for k in KS] + [f"univariate_r{j}" for j in range(cell["D"])]


def make(out_dir, reps, B, R, restarts="gaussian"):
    """One task per cell x replicate x part (each arm x K, and the
    univariate reference); every part sees the same data. Replicate-major
    order, so a partial run covers every cell."""
    tasks = [dict(cell=c, rep=r, B=B, R=R, part=p, restarts=restarts) for r in range(reps) for c in design()
             for p in _parts(c)]
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "tasks.json").write_text(json.dumps(tasks))
    print(f"{len(tasks)} tasks ({len(design())} cells x {reps} reps; per cell 4 MV parts + 1 per readout) -> {out / 'tasks.json'}")


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    f = Path(out_dir) / "runs" / f"{_task_id(t)}.csv"
    if f.exists():
        return
    if t["part"].startswith("univariate"):
        j = t["part"].rsplit("_r", 1)
        rows = run_cell(t["cell"], t["rep"], t["B"], t["R"], arms=[], univariate=True,
                        readouts=[int(j[1])] if len(j) == 2 else None)
    else:
        arm, k = t["part"].rsplit("_K", 1)
        rows = run_cell(t["cell"], t["rep"], t["B"], t["R"], arms=[arm], ks=[int(k)], univariate=False,
                        restarts=t.get("restarts", "gaussian"))
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, f)


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    (Path(out_dir) / "runs").mkdir(exist_ok=True)
    mine = tasks[index * per_index:(index + 1) * per_index]
    Parallel(n_jobs=workers or 1, verbose=5)(delayed(_run_one)(out_dir, t) for t in mine)


def collect(out_dir):
    out = Path(out_dir)
    fs = sorted((out / "runs").glob("*.csv"))
    n = len(json.loads((out / "tasks.json").read_text()))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    df.to_csv(out / "results.csv", index=False)
    print(f"{len(fs)} of {n} tasks finished -> {out / 'results.csv'}")
    return df


def pilot(out_dir, cells=None, reps=1, B=20, R=4, workers=1, restarts=("gaussian",)):
    """Local timing and code check: named cells ("baseline" or a factor and
    level, e.g. D6, rho0.85, mcar0.6), every part."""
    from joblib import Parallel, delayed
    all_cells = design()
    pick = []
    for name in cells or ["baseline"]:
        if name == "baseline":
            pick.append(next(c for c in all_cells if c["cell_id"] == cell_id(dict(BASE))))
            continue
        pick.append(next(c for c in all_cells if name in c["cell_id"].split("_") or c["cell_id"].endswith(name)
                         or f"_{name}_" in f"_{c['cell_id']}_"))
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    tasks = [dict(cell=c, rep=r, B=B, R=R, part=p, restarts=rs) for c in pick for r in range(reps)
             for rs in restarts for p in _parts(c) if not (p.startswith("univariate") and rs != restarts[0])]
    (out / "tasks.json").write_text(json.dumps(tasks))
    Parallel(n_jobs=workers, verbose=5)(delayed(_run_one)(out_dir, t) for t in tasks)
    return collect(out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pilot"); p.add_argument("out_dir"); p.add_argument("--cells", nargs="+")
    p.add_argument("--reps", type=int, default=1); p.add_argument("--B", type=int, default=20)
    p.add_argument("--R", type=int, default=4); p.add_argument("--workers", type=int, default=1)
    p.add_argument("--restarts", nargs="+", default=["gaussian"], choices=RESTARTS)
    m = sp.add_parser("make"); m.add_argument("out_dir"); m.add_argument("--reps", type=int, default=20)
    m.add_argument("--B", type=int, default=100); m.add_argument("--R", type=int, default=4)
    m.add_argument("--restarts", default="gaussian", choices=RESTARTS)
    r = sp.add_parser("run"); r.add_argument("out_dir"); r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True); r.add_argument("--workers", type=int, default=1)
    c = sp.add_parser("collect"); c.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot(a.out_dir, a.cells, a.reps, a.B, a.R, a.workers, tuple(a.restarts))
    elif a.cmd == "make":
        make(a.out_dir, a.reps, a.B, a.R, a.restarts)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    else:
        collect(a.out_dir)

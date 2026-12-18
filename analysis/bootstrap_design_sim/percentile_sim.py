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

import itertools
import numpy as np
import pandas as pd

PCT_GRID = (2.5, 5, 7.5, 10, 15, 20, 25, 30, 40, 50)
N_EVAL = 2000          # held-out draws per class
TAU = 0.1              # pathogenic share (standard arm), as the LABEL-seq bundles
N_FITS = 3             # restarts per bootstrap: Gaussian, q1, q2 (never fewer)

BASE = dict(D=3, n_p=25, n_b=100, n_g=500, n_s=200, n_a=1000, kappa=1.5, info="equal", rho=0.3,
            miss="mcar", missfrac=0.1, gamma=1.0, pi=0.25, plp_rep="none")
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
# P/LP representation (design v2, 2026-12-07; "none" = design v1, bit for bit). The labelled
# P/LP need not look like the pathogenic variants of the population (and of the all-assayed pool):
#   asc_*   ascertainment: labelled P/LP are the clearer pathogenic variants, accepted with
#           probability Phi((t - t_c) / (s sd_t)), t = true log LR+ of the full score vector,
#           t_c its c-quantile among pathogenic variants;
#   rare_*  the pathogenic class is a main mode (-kappa a) plus a rare mode (+2 kappa on readout
#           1, gain-of-function-like) with population share s_r; the labelled P/LP draw a share
#           m_r from the rare mode (m_r > s_r: enriched among controls, scarce in the pool).
# The truth is the population's class densities; the P/LP eval set is drawn like the controls.
REP = {
    "none": dict(kind="none"),
    "asc_mod": dict(kind="asc", c=0.5, s=1.0),
    "asc_strong": dict(kind="asc", c=0.7, s=0.25),
    "rare_rep": dict(kind="rare", s_r=0.1, m_r=0.1),
    "rare_enr": dict(kind="rare", s_r=0.1, m_r=0.5),
    "rare_scarce": dict(kind="rare", s_r=0.02, m_r=0.5),
}
ARMS = {"standard": dict(), "staged": dict(init_strategy="staged", component_pool="all_assayed")}
# All-assayed standard-pool fits (fitted_truth_sim MV loader; hpc/build_v2_bundles LABELSEQ_ARMS
# kmeans_standard_allassayed, standard_allassayed, standard_allassayed_e, standard_allassayed_tail):
# the all_assayed sample beside the labelled samples in the usual EM, share proportions as standard.
_AAS = dict(component_pool="all_assayed", pool_fit="standard")
ARMS.update({"aa_km": dict(_AAS), "aa_st": dict(_AAS, init_strategy="staged"),
             "aa_st_e": dict(_AAS, init_strategy="staged", staged_estep=True),
             "aa_tl": dict(_AAS, init_strategy="staged", staged_estep=True, staged_source="tail"),
             # one-hot standard fits from a staged start (hpc/build_v2_bundles staged_standard(_e))
             "st": dict(init_strategy="staged"), "st_e": dict(init_strategy="staged", staged_estep=True)})
STANDARD_LAYOUT = ("standard", "st", "st_e")  # arms fitted on the four labelled samples only
KS = (2, 4)            # truth-appropriate K, and a larger one
# Restart set per bootstrap. "gaussian": 3 Gaussian restarts (Fit gaussian_only), matched to the
# Gaussian truth and ~50x cheaper. "production": the production Gaussian / q1 / q2 mix (the q2
# restart alone takes ~150 s at K2 here and loses on held-out likelihood). The pilot compares them.
RESTARTS = ("gaussian", "production")


# ── design ───────────────────────────────────────────────────────────────

def cell_id(c):
    rep = c.get("plp_rep", "none")
    return (f"D{c['D']}_np{c['n_p']}_nb{c['n_b']}_k{c['kappa']:g}_{c['info']}_r{c['rho']:g}"
            f"_{c['miss']}{c['missfrac']:g}_g{c['gamma']:g}" + ("" if rep == "none" else f"_{rep}")
            + ("" if c.get("n_a", 1000) == 1000 else f"_na{c['n_a']}"))


# Design v2 (2026-12-07): cells added to v1, which is kept as is (same ids, data and results).
# v1's baseline overlap (kappa 1.5) is outside the staged arm's working range: the all-assayed
# mixture cannot split the classes, so its P/LP weights swing between bootstraps (collapse up to
# 40%, mean |points| ~0), while real LABEL-seq staged fits collapse in 0-2% of bootstraps, as at
# kappa 2.5. So the P/LP representation factor is crossed with kappa 1.5 and 2.5, and the
# sample-size factors that set staged's bias/variance trade-off (n P/LP, pool size) are added at
# kappa 2.5.
V2_CELLS = (
    [dict(factor="plp_rep", kappa=k, plp_rep=r) for k in (1.5, 2.5) for r in REP if r != "none"]
    + [dict(factor="plp_rep_np", kappa=2.5, n_p=n, plp_rep=r) for n in (10, 50) for r in ("none", "asc_mod", "rare_enr")]
    + [dict(factor="kappa", kappa=2.0)]
    + [dict(factor="n_a", kappa=2.5, n_a=n) for n in (250, 4000)]
)
DESIGNS = ("v1", "v2")


def design(version="v1"):
    """v1: the one-factor slices around BASE. v2: v1 plus V2_CELLS (v1's
    cells first, unchanged)."""
    cells = {}
    if version not in DESIGNS:
        raise ValueError(version)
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
    if version == "v2":
        for o in V2_CELLS:
            c = dict(BASE, **o)
            c["cell_id"] = cell_id(c)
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


def rare_mean(c):
    mu = np.zeros(c["D"])
    mu[0] = 2 * c["kappa"]
    return mu


def path_modes(c, labelled=False):
    """[(weight, mean)] of the pathogenic class: the population's, or the
    labelled P/LP's (rare-mode share m_r instead of s_r); unmeasured
    pathogenic variants (1 - gamma) look benign."""
    r = REP[c.get("plp_rep", "none")]
    g, main = c["gamma"], -c["kappa"] * profile(c)
    if r["kind"] != "rare":
        return [(g, main), (1 - g, np.zeros(c["D"]))]
    sh = r["m_r"] if labelled else r["s_r"]
    return [(g * (1 - sh), main), (g * sh, rare_mean(c)), (1 - g, np.zeros(c["D"]))]


def _draw_path(rng, n, c, labelled):
    """n pathogenic rows: the population's mixture, or the labelled P/LP
    (rare-mode share m_r; ascertained by clarity for asc_*)."""
    r = REP[c["plp_rep"]]
    modes = [(w, m) for w, m in path_modes(c, labelled) if w > 0]
    if r["kind"] != "asc" or not labelled:
        k = rng.choice(len(modes), size=n, p=np.array([w for w, _ in modes]) / sum(w for w, _ in modes))
        X = rng.multivariate_normal(np.zeros(c["D"]), sigma(c), size=n)
        return X + np.array([m for _, m in modes])[k]
    t_c, sd = _asc_threshold(c)
    out = []
    while sum(len(x) for x in out) < n:
        X = _draw_path(rng, 4 * n, c, False)
        t = true_log_lr(X, c)
        keep = rng.random(len(X)) < _phi((t - t_c) / (r["s"] * sd))
        out.append(X[keep])
    return np.vstack(out)[:n]


def _phi(z):
    from scipy.stats import norm
    return norm.cdf(z)


def _asc_threshold(c):
    """(c-quantile, sd) of the true log LR+ among population pathogenic rows
    (fixed draw, its own generator: the cell's draws are unaffected)."""
    rng = np.random.default_rng(12345)
    t = true_log_lr(_draw_path(rng, 20000, dict(c, plp_rep="none"), False), dict(c, plp_rep="none"))
    return float(np.quantile(t, REP[c["plp_rep"]]["c"])), float(np.std(t))


def _rows(rng, n, c, path_frac, labelled=False):
    if c.get("plp_rep", "none") == "none":  # design v1, bit for bit
        X, ip = _draw(rng, n, c, path_frac)
        X[~_mask(rng, n, c, ip)] = np.nan
        return X, ip
    ip = rng.random(n) < path_frac
    X = rng.multivariate_normal(np.zeros(c["D"]), sigma(c), size=n)
    if ip.any():
        X[ip] = _draw_path(rng, int(ip.sum()), c, labelled)
    X[~_mask(rng, n, c, ip)] = np.nan
    return X, ip


def make_data(rng, c):
    """Samples in a fixed order (P/LP, B/LB, gnomAD, synonymous, unlabelled
    assayed), plus held-out draws per class."""
    parts = [_rows(rng, c["n_p"], c, 1.0, labelled=True), _rows(rng, c["n_b"], c, 0.0),
             _rows(rng, c["n_g"], c, c["pi"]), _rows(rng, c["n_s"], c, 0.0), _rows(rng, c["n_a"], c, c["pi"])]
    X = np.vstack([p[0] for p in parts])
    sample = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])
    ev = {"P/LP": _rows(rng, N_EVAL, c, 1.0, labelled=True)[0], "B/LB": _rows(rng, N_EVAL, c, 0.0)[0]}
    Xp, ip = _rows(rng, N_EVAL, c, c["pi"])
    ev["population"] = Xp
    return dict(X=X, sample=sample, eval=ev, eval_pop_is_path=ip)


def true_log_lr(X, c, dims=None):
    """Exact log LR+ (pathogenic mix gamma vs benign) on each row's observed
    readouts; dims restricts to those readouts (univariate reference)."""
    from scipy.stats import multivariate_normal as mvn
    if c.get("plp_rep", "none") != "none":
        return _true_log_lr_modes(X, c, dims)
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


def _true_log_lr_modes(X, c, dims=None):
    """true_log_lr for design v2: the population's pathogenic mixture
    (path_modes) against N(0, Sigma), on each row's observed readouts."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal as mvn
    S = sigma(c)
    modes = [(w, m) for w, m in path_modes(c) if w > 0]
    if dims is not None:
        S = S[np.ix_(dims, dims)]
        modes = [(w, m[dims]) for w, m in modes]
    out = np.full(len(X), np.nan)
    obs = ~np.isnan(X)
    pats = {}
    for i, o in enumerate(obs):
        if o.any():
            pats.setdefault(o.tobytes(), []).append(i)
    for _, idx in pats.items():
        d = np.flatnonzero(obs[idx[0]])
        Xs, Sd = X[np.ix_(idx, d)], S[np.ix_(d, d)]
        l0 = np.atleast_1d(mvn(np.zeros(len(d)), Sd).logpdf(Xs))
        l1 = logsumexp([np.log(w) + np.atleast_1d(mvn(m[d], Sd).logpdf(Xs)) for w, m in modes], axis=0)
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


LR_CAP = 8.0  # continuous points are clipped to the evidence scale (+-8)


def reported_log_lr(lo, hi):
    """The log LR+ production reports: the lower bound where it is above 0
    (pathogenic evidence), else the upper bound where it is below 0 (benign
    evidence), else 0 (the interval crosses 0)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.where(lo > 0, lo, np.where(hi < 0, hi, 0.0))


def lr_error_metrics(est_llr, true_llr, lc, cap=LR_CAP):
    """Estimated vs true log LR+ on the same variants, in continuous points
    (8 log LR / log c, clipped to +-cap; Ross 2026-12-09: match univariate
    by LR error, not by the share of variants overstated, so crossing a
    points threshold by a hair costs a hair). Two-sided, as evidence_metrics:
    overstatement beyond the truth on the side the estimate claims (wrong
    direction included), split by the estimate's direction; understatement
    short of the truth on the truth's side, split by the truth's direction;
    lr_abs = mean |est - truth|. lr_share_over* = share of variants
    overstated by any amount on the continuous scale (coverage of the
    reported bound), vs evidence_metrics' over* (by at least one point)."""
    e = np.clip(8 * np.asarray(est_llr, float) / lc, -cap, cap)
    r = np.clip(8 * np.asarray(true_llr, float) / lc, -cap, cap)
    op = np.where(e > 0, np.clip(e - np.maximum(r, 0), 0, None), 0.0)
    ob = np.where(e < 0, np.clip(np.minimum(r, 0) - e, 0, None), 0.0)
    up = np.where(r > 0, np.clip(r - np.maximum(e, 0), 0, None), 0.0)
    ub = np.where(r < 0, np.clip(np.minimum(e, 0) - r, 0, None), 0.0)
    return dict(lr_over=float((op + ob).mean()), lr_over_path=float(op.mean()), lr_over_ben=float(ob.mean()),
                lr_under=float((up + ub).mean()), lr_under_path=float(up.mean()), lr_under_ben=float(ub.mean()),
                lr_abs=float(np.abs(e - r).mean()), lr_mean_abs=float(np.abs(e).mean()),
                lr_truth_mean_abs=float(np.abs(r).mean()),
                lr_share_over=float(((op + ob) > 0).mean()), lr_share_over_path=float((op > 0).mean()),
                lr_share_over_ben=float((ob > 0).mean()),
                # share overstated by >= 1 continuous point, no flooring to whole points (Ross 2026-12-13)
                lr_share_over1=float(((op + ob) >= 1).mean()), lr_share_over1_path=float((op >= 1).mean()),
                lr_share_over1_ben=float((ob >= 1).mean()), **_nats_metrics(est_llr, true_llr))


def _nats_metrics(est_llr, true_llr):
    """lr_error_metrics' overshoot / undershoot in uncapped log LR+ (nats):
    the only fully prior-free version (Ross 2026-12-10); the capped points
    version equals it x 8 / log c up to the +-8 cap."""
    e, r = np.asarray(est_llr, float), np.asarray(true_llr, float)
    op = np.where(e > 0, np.clip(e - np.maximum(r, 0), 0, None), 0.0)
    ob = np.where(e < 0, np.clip(np.minimum(r, 0) - e, 0, None), 0.0)
    up = np.where(r > 0, np.clip(r - np.maximum(e, 0), 0, None), 0.0)
    ub = np.where(r < 0, np.clip(np.minimum(e, 0) - r, 0, None), 0.0)
    return dict(nats_over=float((op + ob).mean()), nats_over_path=float(op.mean()), nats_over_ben=float(ob.mean()),
                nats_under=float((up + ub).mean()), nats_under_path=float(up.mean()), nats_under_ben=float(ub.mean()),
                nats_abs=float(np.abs(e - r).mean()))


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
    """The fit's MultiScoreset. Labelled samples with no rows are left out (ExCALIBR-MV predictor models
    have no synonymous sample, as their production fits); with all four present this is unchanged."""
    s = data["sample"]
    present = [k for k in range(4) if (s == k).any()]
    if arm in STANDARD_LAYOUT:
        keep = s < 4
        M = np.zeros((keep.sum(), 4), bool)
        M[np.arange(keep.sum()), s[keep]] = True
        if len(present) < 4:
            return _SimMS(data["X"][keep], M[:, present], [NAMES[k] for k in present])
        return _SimMS(data["X"][keep], M, NAMES)
    M = np.zeros((len(s), 5), bool)
    lab = s < 4
    M[np.flatnonzero(lab), s[lab]] = True
    M[:, 4] = True
    if len(present) < 4:
        return _SimMS(data["X"], M[:, present + [4]], [NAMES[k] for k in present] + ["all_assayed"])
    return _SimMS(data["X"], M, NAMES + ["all_assayed"])


def share_proportions(ms, tau, include_pool=False):
    """prepare.pathogenic_share_proportions for the four standard samples.
    include_pool (opt-in, default off; Ross 2026-12-17 test): the all_assayed
    sample's count joins the reference (B/LB + population + synonymous)."""
    obs = ~np.isnan(ms.scores).all(axis=1)
    n = ms.sample_assignments[obs].sum(axis=0).astype(float)
    names = ms.sample_names
    path = [i for i, x in enumerate(names) if x == NAMES[0]]
    ref = [i for i, x in enumerate(names) if x in NAMES[1:] or (include_pool and x.startswith("all_"))]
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


def class_weights(W, names=None):
    """Production class weights (benign_method "avg"): pathogenic = P/LP
    row, benign = mean of the B/LB and synonymous rows (sample order NAMES;
    every sample is non-empty here, so rows are not compacted). With names
    (the fit's sample names) and no synonymous sample, benign = the B/LB row
    (ExCALIBR-MV predictor models)."""
    if names is not None and "Synonymous" not in list(names):
        names = list(names)
        return W[names.index(NAMES[0])], W[names.index(NAMES[1])]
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


def mv_fit_kwargs(ms, arm, restarts="gaussian"):
    """Fit.generate_fit_jobs keyword arguments of an arm (and restart set)."""
    kw = dict(ARMS[arm])
    if arm in STANDARD_LAYOUT or arm.startswith("aa_"):
        sp = share_proportions(ms, TAU)
        if sp is not None:
            kw.update(sample_proportions=sp, anchor_weight_scale=True)
    kw.setdefault("init_strategy", "kmeans")
    if restarts == "gaussian":
        kw["gaussian_only"] = True
    return kw


def mv_boot_one(ms, K, b, Xe, kw, Xg):
    """One bootstrap (seed b): the best restart's log LR+ on Xe with its prior
    and post-fit separation, or None when production would drop it (no fit, or
    prior outside (0, 1))."""
    from src.assay_calibration.fit_utils.fit import Fit
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    jobs = Fit(ms).generate_fit_jobs([K], bootstrap_seed=b, master_seed=0, num_fits=N_FITS, latent_q=2,
                                     check_monotonic=False, min_overlap_rows=1, verbose_overlap=False,
                                     em_accelerator="squarem", **kw)
    res = [Fit.execute_fit_job(j) for j in jobs]
    res = [r for r in res if r is not None and np.isfinite(r.get("val_ll", -np.inf))]
    if not res:
        return None
    fit = MVCalibrationAnalysis._reconstitute_params(None, max(res, key=lambda r: r["val_ll"])["fit"])
    wP, wB = class_weights(np.asarray(fit["weights"], float), ms.sample_names)
    prior = production_prior(fit["component_params"], wP, wB, Xg)
    if not np.isfinite(prior) or prior <= 0 or prior >= 1:
        return None
    return dict(L=_log_lr(fit["component_params"], wP, wB, Xe), prior=prior,
                collapsed=bool(np.abs(wP - wB).max() < 1e-3), tv=0.5 * np.abs(wP - wB).sum(),
                plp_ben=wP[wB > wP].sum())


def mv_bootstrap_lr(ms, arm, K, B, Xe, restarts="gaussian"):
    """(n_boot, n_eval) log LR+ of the best restart per bootstrap, keeping
    the bootstraps production keeps, plus counts: dropped (no fit or prior
    outside (0, 1)) and collapsed (kept, but P/LP and benign weights equal,
    so LR = 1 everywhere, as production would keep them too)."""
    kw = mv_fit_kwargs(ms, arm, restarts)
    Xg = ms.scores[ms.sample_assignments[:, ms.sample_names.index(NAMES[2])]]
    L, priors, info, tv, plp_ben = [], [], dict(dropped=0, collapsed=0), [], []
    for b in range(B):
        r = mv_boot_one(ms, K, b, Xe, kw, Xg)
        if r is None:
            info["dropped"] += 1
            continue
        info["collapsed"] += int(r["collapsed"])
        tv.append(r["tv"])
        plp_ben.append(r["plp_ben"])
        priors.append(r["prior"])
        L.append(r["L"])
    info["median_fitted_prior"] = float(np.median(priors)) if priors else np.nan
    # post-fit separation (design v2; computable on real fits too): total variation between the
    # P/LP and benign component weights per bootstrap (0 = collapsed), and the P/LP weight on
    # components the benign class weights more (P/LP the fit treats as benign-like)
    info.update(tv_median=float(np.median(tv)) if tv else np.nan, tv_p10=float(np.percentile(tv, 10)) if tv else np.nan,
                tv_lt05=float(np.mean(np.asarray(tv) < 0.05)) if tv else np.nan,
                plp_benign_mass=float(np.median(plp_ben)) if plp_ben else np.nan)
    return np.asarray(L), info


# ── univariate reference ─────────────────────────────────────────────────

UV_MODELS = {"gauss2": dict(K=2, force_gaussian=True),   # calibration-quality reference (Gaussian truth)
             "skew3": dict(K=3, force_gaussian=False)}  # production univariate default (PipelineConfig components [3])


def _uv_fit(ss, B, R, model):
    """calibration_quality.run.fit_arm with the model's K and skew setting."""
    from src.assay_calibration.fit_utils.fit import Fit
    spec = UV_MODELS[model]
    fitter = Fit(ss)
    fits, seeds = [], []
    for b in range(B):
        try:
            models, best, _ = fitter.run([spec["K"]], bootstrap=True, bootstrap_seed=b, num_fits=R, master_seed=0,
                                         check_monotonic=True, force_gaussian=spec["force_gaussian"], core_limit=1,
                                         verbose=False)
            # a bootstrap whose restarts all failed can return a fit without weights: drop it like no fit
            if best is None or models[best].get("weights") is None:
                continue
            fits.append({"fit": models[best]})
            seeds.append(b)
        except Exception:
            continue
    return fits, np.array(seeds, int)


def _uv_calibrate(ss, fits, seeds, model, manual_prior):
    """calibration_quality.run.calibrate with the model's K."""
    import logging
    from analysis.calibration_quality.run import POINTS
    from src.assay_calibration.pipeline.config import PipelineConfig
    from src.assay_calibration.pipeline.visualize import process_component_fits
    K = UV_MODELS[model]["K"]
    cfg = PipelineConfig(dataset_csv="", dataset_name="sim", output_dir="/tmp", components=[K],
                         benign_method="avg", use_median_prior=True, use_2c_equation=False,
                         point_values=POINTS, n_jobs=1, acmg_mapping_method="tavtigian", manual_prior=manual_prior)
    lg = logging.getLogger("calqual")
    lg.setLevel(logging.ERROR)
    return process_component_fits(fits=fits, scoreset=ss, config=cfg, n_c=K, logger=lg, bootstrap_seeds=seeds)


def univariate_reference(data, c, B, R, lc, readouts=None, truth=None, lr=False, model="gauss2", store=None):
    """Each readout alone (or those in `readouts`), production univariate
    pipeline at p5/p95 and the true prior (c["pi"]); metrics vs that
    readout's own exact LR: truth(X_one_column, [j]) -> log LR+ (default the
    Gaussian closed form, true_log_lr). lr=True adds lr_error_metrics of the
    reported log LR+ (bootstrap p5/p95 of the curves, calibration_quality
    lr_bounds). model: UV_MODELS key (default gauss2, the original
    reference; skew3 = production's univariate default, for skewed truths).
    store: optional list; with lr=True each (readout, class) appends its
    per-variant reported and true log LR+ and points, so later metrics need
    no refit."""
    truth = truth or (lambda X, dims: true_log_lr(X, c, dims=dims))
    from analysis.calibration_quality.run import build_scoreset, calibrate, fit_arm, lr_bounds, points_of
    rows = []
    s, X = data["sample"], data["X"]
    for j in (range(c["D"]) if readouts is None else readouts):
        samples = [X[(s == k) & ~np.isnan(X[:, j]), j] for k in range(4)]
        ss, _ = build_scoreset(samples)
        if model == "gauss2":
            fits, seeds = fit_arm(ss, B, R)
            cal = calibrate(ss, fits, seeds, manual_prior=c["pi"]) if fits else None
        else:
            fits, seeds = _uv_fit(ss, B, R, model)
            cal = _uv_calibrate(ss, fits, seeds, model, c["pi"]) if fits else None
        if store is not None and lr and cal is not None:
            # the fit's bootstrap log LR+ curves on its score grid (any prior's points can be redone from these)
            store.append(dict(readout=j, eval="curves", uv_model=model,
                              score_range=np.asarray(cal["score_range"], np.float32),
                              log_lr_plus=np.asarray(cal["log_lr_plus"], np.float32)))
        for cls, Xe in data["eval"].items():
            o = ~np.isnan(Xe[:, j])
            t = truth(Xe[o][:, [j]], [j])
            ref = points(*(2 * [t]), lc)
            est = points_of(cal, Xe[o, j]) if cal is not None else np.zeros(o.sum(), int)
            row = dict(method="univariate", readout=j, eval=cls, q=5.0, n_boot=len(fits),
                       no_calibration=cal is None, **evidence_metrics(est, ref))
            if lr or model != "gauss2":
                row["uv_model"] = model
            if lr:
                if cal is not None:
                    lo, _, hi = lr_bounds(cal, Xe[o, j])
                    e = reported_log_lr(lo, hi)
                else:
                    e = np.zeros(o.sum())
                row.update(lr_error_metrics(e, t, lc))
                if store is not None:
                    store.append(dict(readout=j, eval=cls, uv_model=model, est_llr=np.asarray(e, float),
                                      true_llr=np.asarray(t, float), est_pts=np.asarray(est), ref_pts=np.asarray(ref),
                                      x=np.asarray(Xe[o, j], np.float32)))
            rows.append(row)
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


# ── pre-fit diagnostics (design v2) ──────────────────────────────────────

def prefit_diagnostics(X, sample, ks=KS, n_boot=20, seed=0):
    """Data-only diagnostics of whether the staged all-assayed fit can help,
    computable on real data too (sample codes as make_data: 0 P/LP, 1 B/LB,
    2 gnomAD, 3 synonymous, 4 unlabelled assayed). Complete cases only
    (sklearn mixtures take no missing values); n and shares say how many.
      sample size   P/LP observed and complete, P/LP per mixture parameter;
      auc_controls  cross-validated AUC of P/LP vs benign controls (logistic):
                    how separable the classes are where labels exist;
      rep_gap       mean over P/LP of log f_P/LP(x) - log f_pool(x), f_P/LP a
                    leave-one-out Gaussian (Ledoit-Wolf) on the P/LP, f_pool a
                    mixture (K by BIC) on every other row; rep_share =
                    exp(-rep_gap) is the share of the pool that looks like
                    the P/LP (small: P/LP poorly represented in the pool);
      pool_tv_K     a K-component mixture fitted to all rows (as the staged
                    pool), then each control sample's mixing weights by
                    maximum likelihood on those fixed components (as the fit
                    estimates them), benign = mean of B/LB and synonymous;
                    total variation between P/LP and benign weights: how well
                    components fixed by the pool split the controls (0: no
                    split, the staged LR is ~1); median, 10th percentile and
                    share < 0.05 over n_boot bootstrap resamples of all rows."""
    from sklearn.covariance import LedoitWolf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from scipy.stats import multivariate_normal as mvn
    warnings.filterwarnings("ignore")
    X, s = np.asarray(X, float), np.asarray(sample)
    D = X.shape[1]
    cc, obs = ~np.isnan(X).any(axis=1), ~np.isnan(X).all(axis=1)
    plp, ben = s == 0, (s == 1) | (s == 3)
    out = dict(n_plp=int((plp & obs).sum()), n_plp_complete=int((plp & cc).sum()),
               plp_obs_share=float(np.isfinite(X[plp]).mean()), n_rows=int(obs.sum()), n_complete=int(cc.sum()))
    for K in ks:
        out[f"plp_per_param_K{K}"] = out["n_plp"] / (K * (D + D * (D + 1) / 2) + K - 1)
    m = cc & (plp | ben)
    y = plp[m].astype(int)
    folds = int(min(5, y.sum(), (1 - y).sum()))
    if folds >= 2:
        pr = cross_val_predict(LogisticRegression(max_iter=1000), X[m], y, method="predict_proba",
                               cv=StratifiedKFold(folds, shuffle=True, random_state=seed))[:, 1]
        out["auc_controls"] = float(roc_auc_score(y, pr))
    Xp, Xo = X[cc & plp], X[cc & ~plp]
    if len(Xp) > D + 1:
        bic = [GaussianMixture(k, n_init=2, random_state=seed).fit(Xo) for k in range(1, 6)]
        gm = min(bic, key=lambda g: g.bic(Xo))
        lp = np.array([mvn(np.delete(Xp, i, 0).mean(0), LedoitWolf().fit(np.delete(Xp, i, 0)).covariance_)
                       .logpdf(Xp[i]) for i in range(len(Xp))])
        out.update(rep_gap=float(np.mean(lp - gm.score_samples(Xp))), pool_k_bic=int(gm.n_components))
        out["rep_share"] = float(np.exp(-out["rep_gap"]))
    rng = np.random.default_rng(seed)
    Xa, sa = X[cc], s[cc]
    for K in ks:
        tv = []
        for b in range(n_boot + 1):  # b = 0: the data as they are
            i = np.arange(len(Xa)) if b == 0 else rng.integers(0, len(Xa), len(Xa))
            Xb, sb = Xa[i], sa[i]
            if not (sb == 0).any() or not (sb == 1).any() or not (sb == 3).any():
                continue
            g = GaussianMixture(K, n_init=2, random_state=seed + b).fit(Xb)
            F = np.exp(g._estimate_log_prob(Xb))  # per-component densities
            w = {k: _mle_weights(F[sb == k]) for k in (0, 1, 3)}
            tv.append(0.5 * np.abs(w[0] - (w[1] + w[3]) / 2).sum())
        if tv:
            out[f"pool_tv_K{K}"] = float(tv[0])
            bt = np.asarray(tv[1:]) if len(tv) > 1 else np.asarray(tv)
            out.update({f"pool_tv_K{K}_median": float(np.median(bt)), f"pool_tv_K{K}_p10": float(np.percentile(bt, 10)),
                        f"pool_tv_K{K}_lt05": float(np.mean(bt < 0.05))})
    return out


def _mle_weights(F, n_iter=500, tol=1e-8):
    """Maximum-likelihood mixing weights of rows with component densities F
    (rows x K), components fixed (EM on the weights alone)."""
    w = np.full(F.shape[1], 1.0 / F.shape[1])
    for _ in range(n_iter):
        R = w * F
        R /= np.maximum(R.sum(1, keepdims=True), 1e-300)
        new = R.mean(0)
        if np.abs(new - w).max() < tol:
            return new
        w = new
    return w


def _diag_one(cell, rep, n_boot):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    d = make_data(rng_for(cell, rep), cell)
    return dict(cell_id=cell["cell_id"], factor=cell.get("factor"), rep=int(rep),
                **prefit_diagnostics(d["X"], d["sample"], n_boot=n_boot, seed=int(rep)))


def diagnose(out_dir, version="v2", reps=20, n_boot=20, workers=1):
    """Pre-fit diagnostics for every cell x replicate (data only, cheap, run
    locally; the data are rebuilt from rng_for, identical to the fits')."""
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=workers, verbose=2)(delayed(_diag_one)(c, r, n_boot)
                                                for r in range(reps) for c in design(version))
    an = Path(out_dir) / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(an / "diagnostics.csv", index=False)
    print(f"{len(rows)} rows -> {an / 'diagnostics.csv'}")


REAL_MODELS = Path("/data/ross/assay_calibration/labelseq/paper/models")  # labelseq_paper model stage


def real_sample_codes(sa, names):
    """make_data's sample codes for a real gene's all-assayed rows: P/LP 0,
    B/LB 1, population 2, synonymous 3, otherwise 4 (unlabelled assayed);
    a row in several samples takes the first of P/LP, B/LB, synonymous,
    population."""
    names = [str(n) for n in names]
    code = np.full(len(sa), 4)
    for nm, c in (("population", 2), ("Synonymous", 3), ("Benign/Likely Benign", 1),
                  ("Pathogenic/Likely Pathogenic", 0)):
        if nm in names:
            code[np.asarray(sa[:, names.index(nm)], bool)] = c
    return code


def real_diagnostics(out_dir, models_dir=REAL_MODELS, n_boot=20, workers=1):
    """prefit_diagnostics on the real LABEL-seq genes (every assayed variant
    of each picked model's scoreset), to place them among the simulated
    cells. Writes <out_dir>/analysis/real_diagnostics.csv."""
    from joblib import Parallel, delayed

    def one(f):
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        m = np.load(f, allow_pickle=True)
        info = json.loads(f.with_suffix(".json").read_text())
        X, code = np.asarray(m["X"], float), real_sample_codes(m["sa"], m["sample_names"])
        K = int(info["spec"]["K"])
        d = prefit_diagnostics(X, code, ks=tuple(sorted({2, 4, K})), n_boot=n_boot, seed=0)
        return dict(gene=f.stem.upper(), arm=info["spec"]["arm"], K_pick=K, D=X.shape[1],
                    complete_share=float((~np.isnan(X).any(1)).mean()), **d)

    rows = Parallel(n_jobs=workers)(delayed(one)(f) for f in sorted(Path(models_dir).glob("*.npz")))
    an = Path(out_dir) / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(an / "real_diagnostics.csv", index=False)
    print(f"{len(rows)} genes -> {an / 'real_diagnostics.csv'}")


# ── task runner (as analysis.bootstrap_design_sim.tasks) ─────────────────

def _task_id(t):
    tail = "" if t["part"].startswith("univariate") else f"_{t.get('restarts', 'gaussian')}"
    return f"{t['cell']['cell_id']}__rep{t['rep']}__{t['part']}{tail}"


def _parts(cell):
    """MV parts (arm x K) and one univariate part per readout."""
    return [f"{a}_K{k}" for a in ARMS for k in KS] + [f"univariate_r{j}" for j in range(cell["D"])]


def make(out_dir, reps, B, R, restarts="gaussian", version="v1", new_only=True):
    """One task per cell x replicate x part (each arm x K, and the
    univariate reference); every part sees the same data. Replicate-major
    order, so a partial run covers every cell. For v2 with new_only, only the
    cells v1 lacks (v1's results are reused: analyze reads both run dirs)."""
    old = {c["cell_id"] for c in design("v1")} if version != "v1" and new_only else set()
    cells = [c for c in design(version) if c["cell_id"] not in old]
    tasks = [dict(cell=c, rep=r, B=B, R=R, part=p, restarts=restarts) for r in range(reps) for c in cells
             for p in _parts(c)]
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "tasks.json").write_text(json.dumps(tasks))
    print(f"{len(tasks)} tasks ({len(cells)} cells x {reps} reps; per cell 4 MV parts + 1 per readout) -> {out / 'tasks.json'}")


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


def pilot(out_dir, cells=None, reps=1, B=20, R=4, workers=1, restarts=("gaussian",), version="v1"):
    """Local timing and code check: named cells ("baseline", a factor and
    level, e.g. D6, rho0.85, mcar0.6, or a full cell id), every part."""
    from joblib import Parallel, delayed
    all_cells = design(version)
    pick = []
    for name in cells or ["baseline"]:
        if name == "baseline":
            pick.append(next(c for c in all_cells if c["cell_id"] == cell_id(dict(BASE))))
            continue
        pick.append(next(c for c in all_cells if c["cell_id"] == name or name in c["cell_id"].split("_")
                         or c["cell_id"].endswith(name)
                         or f"_{name}_" in f"_{c['cell_id']}_"))
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    tasks = [dict(cell=c, rep=r, B=B, R=R, part=p, restarts=rs) for c in pick for r in range(reps)
             for rs in restarts for p in _parts(c) if not (p.startswith("univariate") and rs != restarts[0])]
    (out / "tasks.json").write_text(json.dumps(tasks))
    Parallel(n_jobs=workers, verbose=5)(delayed(_run_one)(out_dir, t) for t in tasks)
    return collect(out_dir)


def _qstar(curve, target, grid):
    """Most lenient q on the grid whose overstatement stays <= target at that q
    and every stricter q; 0 when even the strictest q exceeds it (no q works)."""
    best = 0.0
    for q in grid:
        if curve[q] <= target + 1e-12:
            best = q
        else:
            break
    return best


SIDES = {"one": ("over", "over"), "path": ("over_path", "over_path"), "ben": ("over_ben", "over_ben")}


def _load_results(out_dir, extra_dirs=()):
    """results.csv of out_dir and of earlier designs' run dirs (v2 reuses
    v1's), deduplicated by task (later dirs never override out_dir)."""
    dfs = [pd.read_csv(Path(d) / "results.csv") for d in (out_dir, *extra_dirs)]
    df = pd.concat(dfs, ignore_index=True)
    key = ["cell_id", "rep", "method", "arm", "K", "readout", "eval", "q"]
    key = [k for k in key if k in df]
    return df.drop_duplicates(key, keep="first")


# one-q rule for every eval set: results hold metrics for symmetric (q, 100 - q) bounds only, so
# understatement under separate pathogenic / benign q* cannot be scored from them
CONTRAST = (("P/LP", "one"), ("B/LB", "one"), ("population", "one"))


def arm_contrast(M, U, grid, n_resample=1000, seed=0):
    """Staged vs standard at matched overstatement: each arm at its own q*
    (one-q rule: the most lenient q whose overstatement in either direction
    stays within the same draws' univariate rate), then the evidence each
    recovers there, per eval set. gain = standard's understatement (mean
    points short of the truth on the truth's side) minus staged's: > 0
    means staged gives more correct evidence at the same overstatement. An
    arm with q* = 0 cannot meet the target at any q; it is scored at
    q = 2.5 and flagged, and `better` names the arm that meets the target
    when only one does. 90% intervals from resampling replicates, paired
    across arms and the univariate draw."""
    rng = np.random.default_rng(seed)
    col = {"path": "over_path", "ben": "over_ben", "one": "over"}
    rows = []
    cells = M.index.get_level_values("cell_id").unique()
    for c in cells:
        ks = {a: sorted(M.loc[c].xs(a, level="arm").index.get_level_values("K").unique())
              if a in M.loc[c].index.get_level_values("arm") else [] for a in ARMS}
        common = sorted(set.intersection(*[set(v) for v in ks.values()]))
        # same K for both arms (synthetic grid); else each arm at its own K (fitted-truth design)
        pairs = [{a: k for a in ARMS} for k in common] or [dict(zip(ARMS, kk)) for kk in
                                                            itertools.product(*ks.values())]
        for kp in pairs:
            k = kp["standard"] if len(set(kp.values())) > 1 else next(iter(kp.values()))
            for ev, side in CONTRAST:
                try:
                    g = {a: M.loc[(c, a, kp[a], ev)] for a in ARMS}
                    u = U.loc[(c, ev)]
                except KeyError:
                    continue
                reps = sorted(set.intersection(*[set(x.index.get_level_values("rep")) for x in g.values()],
                                               set(u.index)))
                if not reps:
                    continue
                cube = {a: {x: np.array([[g[a].loc[(q, r), x] for r in reps] for q in grid])
                            for x in (col[side], "under_pts", "mean_abs", "determinate")} for a in ARMS}
                tgt = u.loc[reps, col[side]].to_numpy()

                def at_qstar(idx):
                    o = {}
                    for a in ARMS:
                        qs = _qstar(dict(zip(grid, cube[a][col[side]][:, idx].mean(1))), tgt[idx].mean(), grid)
                        j = grid.index(qs) if qs > 0 else 0
                        o[a] = (qs, cube[a]["under_pts"][j, idx].mean(), cube[a]["mean_abs"][j, idx].mean(),
                                cube[a]["determinate"][j, idx].mean())
                    return o

                est = at_qstar(np.arange(len(reps)))
                gains = []
                for _ in range(n_resample):
                    o = at_qstar(rng.integers(0, len(reps), len(reps)))
                    gains.append(o["standard"][1] - o["staged"][1])
                r = dict(cell_id=c, K=int(k), K_standard=int(kp["standard"]), K_staged=int(kp["staged"]),
                         eval=ev, side=side, n_reps=len(reps), target=float(tgt.mean()),
                         uv_under_pts=float(u.loc[reps, "under_pts"].mean()),
                         uv_mean_abs=float(u.loc[reps, "mean_abs"].mean()))
                for a in ARMS:
                    r.update({f"{a}_qstar": est[a][0], f"{a}_meets": est[a][0] > 0, f"{a}_under_pts": est[a][1],
                              f"{a}_mean_abs": est[a][2], f"{a}_determinate": est[a][3],
                              # overstatement beyond the target at the strictest q (> 0: cannot meet it)
                              f"{a}_excess_q2_5": float(cube[a][col[side]][0].mean() - tgt.mean())})
                r.update(gain=est["standard"][1] - est["staged"][1], gain_lo=float(np.percentile(gains, 5)),
                         gain_hi=float(np.percentile(gains, 95)))
                ms, mt = r["staged_meets"], r["standard_meets"]
                r["better"] = ("neither meets target" if not (ms or mt) else "staged (only one meeting target)"
                               if ms and not mt else "standard (only one meeting target)" if mt and not ms else
                               "staged" if r["gain_lo"] > 0 else "standard" if r["gain_hi"] < 0 else "tie")
                rows.append(r)
    return pd.DataFrame(rows)


DIAG_COLS = ("auc_controls", "rep_share", "rep_gap", "n_plp", "plp_obs_share", "plp_per_param_K2",
             "pool_tv_K2_median", "pool_tv_K2_p10", "pool_tv_K4_median", "pool_tv_K4_p10")
POSTFIT_COLS = ("tv_median", "tv_p10", "tv_lt05", "plp_benign_mass", "collapsed")


def diag_association(arms, diag, M_post):
    """Spearman correlation across cells between the staged-vs-standard gain
    and each pre-fit diagnostic (cell means over replicates) and each
    post-fit one (per arm, at K), per K and eval set; plus the cell table."""
    from scipy.stats import spearmanr
    dm = diag.groupby("cell_id")[[c for c in DIAG_COLS if c in diag]].mean()
    tab = arms.join(dm, on="cell_id")
    if M_post is not None:
        pm = M_post.unstack("arm")
        pm.columns = [f"{a}_{x}" for x, a in pm.columns]
        tab = tab.join(pm, on=["cell_id", "K"])
    rows = []
    for (k, ev), g in tab.groupby(["K", "eval"]):
        for x in [c for c in tab.columns if c in DIAG_COLS or any(c.endswith(p) for p in POSTFIT_COLS)]:
            ok = g[[x, "gain"]].dropna()
            if len(ok) >= 5 and ok[x].nunique() > 1:
                rho, pv = spearmanr(ok[x], ok["gain"])
                rows.append(dict(K=k, eval=ev, diagnostic=x, n_cells=len(ok), spearman=rho, p=pv))
    return tab, pd.DataFrame(rows)


def analyze(out_dir, n_resample=1000, seed=0, extra_dirs=()):
    """q*(cell, arm, K, eval set, side) from results.csv: the most lenient
    percentile whose MV overstatement rate stays at or below the same draws'
    univariate ExCALIBR rate at p5/p95 (mean over readouts), for the one-q
    rule (both bounds at q / 100 - q; overstatement in either direction) and
    per side (pathogenic bound vs pathogenic overstatement, benign bound vs
    benign overstatement: separable, since a variant gets pathogenic points
    only from the lower bound and benign only from the upper). q* = 0 means
    no q on the grid works (overstatement above target already at q = 2.5:
    bias, not spread); 50 means the median is still within target. 90%
    intervals from resampling replicates (MV and univariate paired by
    replicate). Also the evidence at q* and at q = 5 (understatement on the
    truth's side, determinate share, mean |points|) next to the univariate
    reference. Writes <out_dir>/analysis/{qstar.csv, curves.csv}."""
    out = Path(out_dir)
    df = _load_results(out_dir, extra_dirs)
    an = out / "analysis"
    an.mkdir(exist_ok=True)
    mv, uv = df[df.method == "mv"], df[df.method == "univariate"]
    keys = ["over", "over_path", "over_ben", "over_same_sign", "over_pts", "under_path", "under_ben", "under_pts",
            "determinate", "mean_abs", "truth_mean_abs"]
    U = uv.groupby(["cell_id", "eval", "rep"])[keys].mean()  # mean over readouts, per replicate
    M = mv.groupby(["cell_id", "arm", "K", "eval", "q", "rep"])[keys + ["collapsed"]].mean()
    grid = sorted(mv.q.unique())
    cells = df.drop_duplicates("cell_id").set_index("cell_id")[
        [x for x in ("factor", "D", "n_p", "n_b", "n_a", "kappa", "info", "rho", "miss", "missfrac", "gamma")
         if x in df]]
    # design v2 labels: representation scenario from the cell id (v1 rows have no such column)
    cells["representation"] = [next((r for r in REP if r != "none" and f"_{r}" in c), "none") for c in cells.index]
    rng = np.random.default_rng(seed)
    rows, curves = [], []
    for (c, arm, k, ev), g in M.groupby(level=["cell_id", "arm", "K", "eval"]):
        g = g.droplevel(["cell_id", "arm", "K", "eval"])  # index (q, rep)
        u = U.loc[(c, ev)]
        reps = sorted(set(g.index.get_level_values("rep")) & set(u.index))
        mean_q = g.groupby(level="q").mean()
        ut = u.loc[reps].mean()
        for q in grid:
            curves.append(dict(cell_id=c, arm=arm, K=int(k), eval=ev, q=q, n_reps=len(reps),
                               **{f"mv_{x}": mean_q.loc[q, x] for x in keys + ["collapsed"]},
                               **{f"uv_{x}": ut[x] for x in keys}))
        # replicate resamples, paired
        cube = {x: np.array([[g.loc[(q, r), x] for r in reps] for q in grid]) for x in ("over", "over_path", "over_ben")}
        ucol = {x: u.loc[reps, x].to_numpy() for x in ("over", "over_path", "over_ben")}
        for side, (mcol, ucol_name) in SIDES.items():
            est = _qstar(dict(zip(grid, cube[mcol].mean(1))), ucol[ucol_name].mean(), grid)
            boot = []
            for _ in range(n_resample):
                idx = rng.integers(0, len(reps), len(reps))
                boot.append(_qstar(dict(zip(grid, cube[mcol][:, idx].mean(1))), ucol[ucol_name][idx].mean(), grid))
            qs = est if est > 0 else None
            at = mean_q.loc[est] if est > 0 else None
            rows.append(dict(
                cell_id=c, arm=arm, K=int(k), eval=ev, side=side, n_reps=len(reps), q_star=est,
                q_lo=float(np.percentile(boot, 5)), q_hi=float(np.percentile(boot, 95)),
                target=ut[ucol_name], over_q2_5=mean_q.loc[grid[0], mcol], over_q5=mean_q.loc[5.0, mcol],
                over_at_qstar=None if at is None else at[mcol],
                under_path_q5=mean_q.loc[5.0, "under_path"], under_ben_q5=mean_q.loc[5.0, "under_ben"],
                under_path_qstar=None if at is None else at["under_path"],
                under_ben_qstar=None if at is None else at["under_ben"],
                mean_abs_q5=mean_q.loc[5.0, "mean_abs"], mean_abs_qstar=None if at is None else at["mean_abs"],
                determinate_q5=mean_q.loc[5.0, "determinate"],
                determinate_qstar=None if at is None else at["determinate"],
                uv_under_path=ut["under_path"], uv_under_ben=ut["under_ben"], uv_mean_abs=ut["mean_abs"],
                uv_determinate=ut["determinate"], truth_mean_abs=mean_q.loc[5.0, "truth_mean_abs"],
                collapsed_per_100=mean_q.loc[5.0, "collapsed"], q_star_label=(
                    "none (<2.5)" if qs is None else ("≥50" if est == grid[-1] else f"{est:g}"))))
    R = pd.DataFrame(rows).join(cells, on="cell_id")
    R.to_csv(an / "qstar.csv", index=False)
    pd.DataFrame(curves).join(cells, on="cell_id").to_csv(an / "curves.csv", index=False)
    print(f"{len(R)} q* rows -> {an / 'qstar.csv'}; curves -> {an / 'curves.csv'}")
    A = arm_contrast(M, U, grid, n_resample, seed).join(cells, on="cell_id")
    A.to_csv(an / "arms.csv", index=False)
    print(f"{len(A)} staged-vs-standard rows -> {an / 'arms.csv'}")
    if (an / "diagnostics.csv").exists():
        post = [x for x in POSTFIT_COLS if x in mv]
        Mp = mv.drop_duplicates(["cell_id", "arm", "K", "rep"]).groupby(["cell_id", "K", "arm"])[post].mean() if post else None
        tab, assoc = diag_association(A, pd.read_csv(an / "diagnostics.csv"), Mp)
        tab.to_csv(an / "arms_diagnostics.csv", index=False)
        assoc.to_csv(an / "diag_association.csv", index=False)
        print(f"diagnostic association -> {an / 'diag_association.csv'}")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pilot"); p.add_argument("out_dir"); p.add_argument("--cells", nargs="+")
    p.add_argument("--reps", type=int, default=1); p.add_argument("--B", type=int, default=20)
    p.add_argument("--R", type=int, default=4); p.add_argument("--workers", type=int, default=1)
    p.add_argument("--restarts", nargs="+", default=["gaussian"], choices=RESTARTS)
    p.add_argument("--design", default="v1", choices=DESIGNS)
    m = sp.add_parser("make"); m.add_argument("out_dir"); m.add_argument("--reps", type=int, default=20)
    m.add_argument("--B", type=int, default=100); m.add_argument("--R", type=int, default=4)
    m.add_argument("--restarts", default="gaussian", choices=RESTARTS)
    m.add_argument("--design", default="v1", choices=DESIGNS)
    m.add_argument("--all-cells", action="store_true", help="v2: also the v1 cells (default: only new cells)")
    r = sp.add_parser("run"); r.add_argument("out_dir"); r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True); r.add_argument("--workers", type=int, default=1)
    c = sp.add_parser("collect"); c.add_argument("out_dir")
    z = sp.add_parser("analyze"); z.add_argument("out_dir"); z.add_argument("--resamples", type=int, default=1000)
    z.add_argument("--also", nargs="*", default=[], help="earlier designs' run dirs to reuse (v2: the v1 dir)")
    g = sp.add_parser("diagnose"); g.add_argument("out_dir"); g.add_argument("--design", default="v2", choices=DESIGNS)
    g.add_argument("--reps", type=int, default=20); g.add_argument("--n-boot", type=int, default=20)
    g.add_argument("--workers", type=int, default=1)
    rd = sp.add_parser("real-diagnose"); rd.add_argument("out_dir"); rd.add_argument("--n-boot", type=int, default=20)
    rd.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot(a.out_dir, a.cells, a.reps, a.B, a.R, a.workers, tuple(a.restarts), a.design)
    elif a.cmd == "make":
        make(a.out_dir, a.reps, a.B, a.R, a.restarts, a.design, not a.all_cells)
    elif a.cmd == "real-diagnose":
        real_diagnostics(a.out_dir, n_boot=a.n_boot, workers=a.workers)
    elif a.cmd == "diagnose":
        diagnose(a.out_dir, a.design, a.reps, a.n_boot, a.workers)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    elif a.cmd == "analyze":
        analyze(a.out_dir, a.resamples, extra_dirs=a.also)
    else:
        collect(a.out_dir)

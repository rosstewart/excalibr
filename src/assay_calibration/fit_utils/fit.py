"""
Fitting routines for skew-normal mixture models.

Supports univariate, restricted multivariate (q=1), and CFUSN (q>=1).

To use CFUSN, pass latent_q=2 (or any q>1) in kwargs to Fit.run() or
Fit.generate_fit_jobs(). This propagates to initialization and EM steps.

Key kwargs for CFUSN:
    latent_q : int (default 1) — latent dimension q
    n_mc_truncated : int (default 500) — MC samples for truncated MVN moments
"""

import sys
from pathlib import Path
import os
import json

sys.path.append(str(Path(__file__).resolve().parents[2]))
from assay_calibration.data_utils.dataset import Scoreset, BasicScoreset, MultiScoreset
from scipy.stats import skewnorm
import numpy as np
from typing import Tuple, List, Dict
from .evidence_thresholds import get_tavtigian_constant
import logging
import sys
from joblib import Parallel, delayed
from .cfusn.fit import single_fit, compute_sample_weights
from .cfusn.density_utils import (
    get_likelihood, get_sample_likelihood,
    msn_logpdf_alternate_missing, cfusn_logpdf_alternate_missing,
    mixture_pdf, log_joint_densities, _ensure_matrix_delta, get_q,
)
from .utils import serialize_dict
import time
from tqdm.auto import tqdm

logging.basicConfig()
logging.root.setLevel(logging.ERROR)
logger = logging.getLogger(__name__)


def _unstandardize_component_params(component_params, mean, std):
    """Map (mu, Delta, Gamma) tuples fit in standardized space back to raw
    units: X_raw = mean + std ⊙ X_std, an exact affine transform for the
    skew-normal/CFUSN family (mu -> mu*std + mean, each row d of Delta
    scaled by std[d], Gamma -> diag(std) @ Gamma @ diag(std)).
    """
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    unscaled = []
    for mu, Delta, Gamma in component_params:
        mu = np.asarray(mu, dtype=float)
        Delta = np.asarray(Delta, dtype=float)
        Gamma = np.asarray(Gamma, dtype=float)
        mu_raw = mu * std + mean
        Delta_raw = Delta * std if Delta.ndim == 1 else Delta * std[:, None]
        Gamma_raw = Gamma * np.outer(std, std)
        unscaled.append((mu_raw, Delta_raw, Gamma_raw))
    return unscaled


def _standardize_component_params(component_params, mean, std):
    """Inverse of _unstandardize_component_params: raw-unit (mu, Delta,
    Gamma) -> the standardized space the EM runs in."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    out = []
    for mu, Delta, Gamma in component_params:
        mu = np.asarray(mu, dtype=float)
        Delta = np.asarray(Delta, dtype=float)
        Gamma = np.asarray(Gamma, dtype=float)
        out.append(((mu - mean) / std, Delta / std if Delta.ndim == 1 else Delta / std[:, None],
                    Gamma / np.outer(std, std)))
    return out


# ── Warm-start restart (EXPERIMENTAL, opt-in; LABEL-seq 2026-12-09) ──────
# One extra restart per bootstrap that starts the EM from a given fit (e.g.
# the full-data fit), so a bootstrap whose own restarts land in a different
# optimum still has the full-data basin as a candidate. The components stay
# free; held-out selection among all restarts is unchanged. Nothing calls
# this unless asked.

def warm_start_job(base_job, component_params, weights, fit_idx=None, tol_zero=1e-10):
    """A restart job like ``base_job`` (one of a bootstrap's MV restart jobs,
    shared rows already merged or not) that starts from ``component_params``
    (raw units, nominal-q shaped as fits are returned) and per-sample
    ``weights`` (S x K, the job's sample columns). The restart family follows
    the start: all-zero Delta -> Gaussian restart (force_gaussian); zero
    second Delta column -> q = 1; else the nominal q. fit_idx defaults to one
    past the base job's. Standard (non-pool, non-staged) jobs only."""
    import copy
    if base_job.get("pool_cfg") is not None or base_job.get("kwargs", {}).get("init_strategy") == "staged":
        raise ValueError("warm_start_job: standard (k-means, no component pool) jobs only")
    job = copy.deepcopy({k: v for k, v in base_job.items()
                         if not k.startswith(("train_", "val_"))})
    job.update({k: v for k, v in base_job.items() if k.startswith(("train_", "val_"))})
    kw = job["kwargs"]
    W = np.asarray(weights, dtype=float)
    K = len(component_params)
    if W.shape[1] != K or K != job["num_components"]:
        raise ValueError(f"warm_start_job: {K} components / weights {W.shape} for a K={job['num_components']} job")
    D = [np.asarray(p[1], float).reshape(len(np.asarray(p[0])), -1) for p in component_params]
    if all(np.abs(d).max() < tol_zero for d in D):
        q, gauss = int(job.get("nominal_latent_q") or kw.get("latent_q", 2)), True
    elif all(d.shape[1] < 2 or np.abs(d[:, 1:]).max() < tol_zero for d in D):
        q, gauss = 1, False
    else:
        q, gauss = int(job.get("nominal_latent_q") or kw.get("latent_q", 2)), False
    params = [(np.asarray(mu, float), d[:, :q] if not gauss else np.zeros((len(d), q)), np.asarray(G, float))
              for (mu, _, G), d in zip(component_params, D)]
    if kw.get("_scale_mean") is not None:
        params = _standardize_component_params(params, kw["_scale_mean"], kw["_scale_std"])
    W = np.clip(W, 1e-12, None)
    W = W / W.sum(axis=1, keepdims=True)
    kw.update(latent_q=q, force_gaussian=gauss, initial_params=params, initial_weights=W, lambdaIndex=0)
    job["fit_idx"] = int(base_job["fit_idx"]) + 1 if fit_idx is None else int(fit_idx)
    job["job_id"] = f"{base_job.get('job_id', 'job')}_warm"
    job["init_method"] = "warm"
    job["warm_start"] = {"family": "gaussian" if gauss else f"q{q}"}
    return job


# Sanity bound for _mv_fit_is_degenerate. Deliberately far above any
# legitimate fitted value on standardized score dimensions (production TP53
# fits post-magnitude-cap top out around row-norm ~4.5, confirmed directly
# against a real saved production result: max row-norm 1.995 across all 6
# components) but well below the confirmed runaway regime (row norms
# ~150-270) -- not tuned tightly, just enough headroom to not false-positive
# on real skew while still catching genuine divergence.
#
# A Gamma near-singularity/condition-number check was tried and dropped: it
# false-positived on that same real production result (every component
# legitimately has a near-zero Gamma eigenvalue there, most likely real
# collinearity among TP53's 16 correlated dims, not a bug) -- no absolute or
# simple relative eigenvalue threshold is robust across datasets with
# different natural collinearity, so Delta magnitude alone is the check.
_DEGENERATE_DELTA_ROW_NORM = 20.0


def _mv_fit_is_degenerate(component_params):
    """True if any component's Delta indicates EM ran away to a
    self-consistent but nonsensical regime (non-finite or absurd magnitude)
    -- see execute_fit_job's call site for the reproducer and root-cause
    discussion. Only meaningful for CFUSN (mu, Delta, Gamma) component
    tuples; callers must gate this on mv=True.
    """
    for p in component_params:
        if len(p) < 3:
            continue
        _, Delta, Gamma = p
        Delta = np.asarray(Delta, dtype=float)
        Gamma = np.asarray(Gamma, dtype=float)
        if not (np.all(np.isfinite(Delta)) and np.all(np.isfinite(Gamma))):
            return True
        # q=1 Delta is 1-D (P,) -- one scalar per dimension, not a matrix of
        # rows to take a vector norm over; q>=2 Delta is (P,q) -- use the
        # per-dimension row norm across latent directions instead.
        row_mags = np.abs(Delta) if Delta.ndim == 1 else np.linalg.norm(Delta, axis=-1)
        if row_mags.max() > _DEGENERATE_DELTA_ROW_NORM:
            return True
    return False


def _pad_component_params_to_q(component_params, target_q):
    """Zero-pad each component's Delta up to target_q latent columns.

    EXACT, not approximate: a q=1 CFUSN component (Delta=[d]) is the same
    distribution as a q=2 component with Delta=[d, 0]. Proof: Omega =
    Gamma + Delta@Delta.T is identical either way (the zero column
    contributes nothing to the outer product); the truncated-normal block
    D = I - Delta'*Omega_inv*Delta becomes block-diagonal (the zero
    column decouples completely, giving an untruncated standard normal
    in that direction); the bivariate CDF term then factors as
    Phi_1(eta_1; d_11) * Phi_1(0; 1) = Phi_1(eta_1; d_11) * 0.5; and q=2's
    2^q=4 density prefactor exactly cancels that extra factor of 0.5
    against q=1's own prefactor of 2. Net log-density is identical to
    q=1's own restricted-MSN formula (spot-checked numerically against
    cfusn_logpdf_alternate).

    Used so a winning q=1 restart (from mixed q=1/q=2 restart selection,
    see generate_fit_jobs) can be returned in uniform q=2 shape -- every
    downstream consumer of component_params only ever sees the shape it
    already expects, with no changes needed anywhere else.
    """
    padded = []
    for p in component_params:
        if len(p) < 3:
            padded.append(p)
            continue
        mu, Delta, Gamma = p
        Delta = np.atleast_1d(np.asarray(Delta, dtype=float))
        if Delta.ndim == 1:
            Delta = Delta[:, None]
        if Delta.shape[1] < target_q:
            pad = np.zeros((Delta.shape[0], target_q - Delta.shape[1]))
            Delta = np.hstack([Delta, pad])
        padded.append((mu, Delta, Gamma))
    return padded


# Restart-mode weights for generate_fit_jobs's mixed q=1/q=2/Gaussian
# restart pool: (gaussian, q=1, q=2) = (1, 2, 4). Motivated by each mode's
# actual sign-pattern search space (n_patterns = min((2**q)**K, 100)):
# Gaussian has none at all, q=1 has 2^K patterns, q=2 has 4^K -- so q=2
# both needs the most restarts to adequately search its space AND (per
# tests/cfusn_simulations/sim_mixed_q1q2_strategy.py and
# sim_gaussian_restart_strategy.py) carries the highest EM-divergence risk,
# meriting the largest share; Gaussian has no sign ambiguity to search at
# all, meriting the smallest.
_RESTART_MODE_WEIGHTS = (("gaussian", 1), ("q1", 2), ("q2", 4))


# ── Component pool / staged init (EXPERIMENTAL, opt-in; LABEL-seq model
# development 2026-12; plan ~/.claude/plans/logical-launching-teapot.md, A) ──
# component_pool="all_assayed": the components are fit label-free on every
# assayed variant (the scoreset's "all_assayed" extra sample, multi-hot with
# the labelled samples), then each labelled sample's weights are refit with
# the components frozen. init_strategy="staged": the EM starts from 1 k-means
# component on the B/LB + synonymous rows and K-1 on the P/LP rows (with
# unlabelled low-benign-density rows added when P/LP are too few to cluster).
# Both default off; without them no job, kwarg or result changes.
# pool_fit (with component_pool="all_assayed"; Ross 2026-12-10):
#   "staged"   (default) staged all-assayed: the EM runs on the pool alone
#              (one sample), then the labelled samples' weights are refit with
#              the components frozen; held-out score = pool rows, pool weights.
#   "standard" standard all-assayed: the all-assayed sample (assayed minus
#              labelled) sits beside the labelled samples in the usual EM, each
#              sample with its own weights; no frozen refit; held-out score =
#              every held-out row under its own sample's weights.
POOL_SAMPLE_NAMES = {"all_assayed": "all_assayed"}
POOL_FIT_MODES = ("staged", "standard")
STAGED_PATHOGENIC_NAME = "Pathogenic/Likely Pathogenic"
STAGED_BENIGN_NAMES = ("Benign/Likely Benign", "Synonymous")


def resolve_pool_config(sample_names, n_cols, component_pool="standard", staged=False, pool_fit="staged"):
    """Column indices (into the scoreset's sample_assignments) for the pool
    sample and the staged-init roles. Raises if a needed sample is missing."""
    if pool_fit not in POOL_FIT_MODES:
        raise ValueError(f"pool_fit={pool_fit!r}: expected one of {POOL_FIT_MODES}")
    if pool_fit != "staged" and component_pool == "standard":
        raise ValueError("pool_fit='standard' needs component_pool='all_assayed'")
    names = list(sample_names or [])
    if len(names) != n_cols:
        raise ValueError(f"component_pool/staged init need sample names for all {n_cols} "
                         f"sample columns, got {names}")
    pool_idx = None
    if component_pool != "standard":
        want = POOL_SAMPLE_NAMES.get(component_pool, component_pool)
        if want not in names:
            raise ValueError(f"component_pool={component_pool!r}: no {want!r} sample in {names} "
                             f"(build the scoreset with --extra-sample {want})")
        pool_idx = names.index(want)
    path_idx = names.index(STAGED_PATHOGENIC_NAME) if STAGED_PATHOGENIC_NAME in names else None
    benign_idx = [names.index(n) for n in STAGED_BENIGN_NAMES if n in names]
    if staged and (path_idx is None or not benign_idx):
        raise ValueError(f"init_strategy='staged' needs P/LP and B/LB or synonymous samples, got {names}")
    cfg = {"component_pool": component_pool, "pool_idx": pool_idx, "staged": bool(staged),
           "pathogenic_idx": path_idx, "benign_idx": benign_idx}
    if pool_fit != "staged":  # key only when non-default: staged jobs stay byte-identical
        cfg["pool_fit"] = pool_fit
    return cfg


def converge_sample_weights(observations, sample_indicators, component_params, seed_weights,
                            tol=1e-6, max_iters=50):
    """Each sample's mixing weights with the components frozen: frozen-params
    E-steps (get_sample_weights) iterated to convergence. A sample with no
    rows keeps its seed weights. Indicators may be multi-hot (each sample's
    weights depend only on its own rows). Returns (weights, n_iters)."""
    from .cfusn.update_steps import get_sample_weights
    sample_indicators = np.asarray(sample_indicators, dtype=bool)
    weights = np.array(seed_weights, dtype=float)
    nonempty = sample_indicators.any(axis=0)
    if not nonempty.any():
        return weights, 0
    sub = weights[nonempty]
    ind = sample_indicators[:, nonempty]
    for it in range(max_iters):
        new = get_sample_weights(observations, ind, component_params, sub, multivariate=True)
        delta = np.max(np.abs(new - sub))
        sub = new
        if delta < tol:
            weights[nonempty] = sub
            return weights, it + 1
    weights[nonempty] = sub
    return weights, max_iters


def _gauss_marginal_logpdf(X, mu, cov):
    """Gaussian log-density of each row over its observed dims."""
    out = np.full(len(X), np.nan)
    obs = ~np.isnan(X)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    for p_i, pat in enumerate(pats):
        rows = np.flatnonzero(inv.ravel() == p_i)
        if not pat.any():
            continue
        S = cov[np.ix_(pat, pat)] + 1e-9 * np.eye(pat.sum())
        diff = X[np.ix_(rows, pat)] - mu[pat]
        sign, logdet = np.linalg.slogdet(S)
        maha = np.einsum("ij,ij->i", diff @ np.linalg.inv(S), diff)
        out[rows] = -0.5 * (maha + logdet + pat.sum() * np.log(2 * np.pi))
    return out


def _gauss_marginal_logtail(X, mu, cov):
    """log P(chi2_k > Mahalanobis^2) of each row under a Gaussian over its k
    observed dims: the row's benign tail probability. Unit-free and comparable
    across missingness patterns (log for resolution far in the tail)."""
    from scipy.stats import chi2
    out = np.full(len(X), np.nan)
    obs = ~np.isnan(X)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    for p_i, pat in enumerate(pats):
        rows = np.flatnonzero(inv.ravel() == p_i)
        if not pat.any():
            continue
        S = cov[np.ix_(pat, pat)] + 1e-9 * np.eye(pat.sum())
        diff = X[np.ix_(rows, pat)] - mu[pat]
        maha = np.einsum("ij,ij->i", diff @ np.linalg.inv(S), diff)
        out[rows] = chi2.logsf(maha, int(pat.sum()))
    return out


def _kmeans_init_observed(Xs, Xref, **kw):
    """kmeans_init_mv on the rows Xs, robust to readouts with no observed value
    in Xs (MV main 2026-12-11: PTEN bootstraps whose B/LB + synonymous rows
    miss the Mighell readout gave a NaN benign start). Such readouts are left
    out of the k-means and given every row's (Xref) mean and variance, no skew
    and no covariance with the other readouts. All readouts observed -> the
    plain call, unchanged."""
    from .cfusn.initializations import kmeans_init_mv
    obs = ~np.isnan(Xs).all(axis=0)
    if obs.all():
        return kmeans_init_mv(Xs, **kw)
    d = Xs.shape[1]
    mu_ref = np.nanmean(Xref, axis=0)
    var_ref = np.nanvar(Xref, axis=0)
    var_ref = np.where(np.isfinite(var_ref) & (var_ref > 0), var_ref, 1.0)
    mu_ref = np.where(np.isfinite(mu_ref), mu_ref, 0.0)
    if obs.any():
        sub, km = kmeans_init_mv(Xs[:, obs], **kw)
    else:
        sub, km = [(np.zeros(0), np.zeros((0, max(int(kw.get("latent_q", 1)), 1))), np.zeros((0, 0)))] \
            * int(kw.get("n_clusters", 1)), None
    out = []
    for mu_s, De_s, G_s in sub:
        mu = mu_ref.copy()
        mu[obs] = np.asarray(mu_s, float)
        De_s = np.asarray(De_s, float)
        De = np.zeros((d,) + De_s.shape[1:])
        De[obs] = De_s
        G = np.diag(var_ref)
        G[np.ix_(obs, obs)] = np.asarray(G_s, float)
        out.append((mu, De, G))
    return out, km


def staged_initial_params(X, membership, n_components, latent_q, rng, pathogenic_idx, benign_idx,
                          candidate_mask=None, outlier_quantile=10.0, lambda_index=0, source="plp",
                          tail_alpha=0.01):
    """Staged starting point: 1 k-means component on the benign rows (B/LB +
    synonymous), K-1 on the P/LP rows. When there are fewer P/LP rows than
    max(10, d+2) per pathogenic component, the shortfall is filled from the
    candidate (unlabelled) rows in the bottom ``outlier_quantile`` % of benign
    log-density (Gaussian of the benign start, observed dims): the ones
    nearest a P/LP row (RMS over shared dims), so the padding stays where the
    P/LP are and never outnumbers what is missing.
    ``lambda_index``: the restart's skew-sign pattern, decoded as in
    kmeans_init_mv over the K components (2**latent_q patterns per component):
    digit 0 -> the benign component, the rest -> the K-1 P/LP components; 0
    keeps every data-driven sign (the start before restarts searched signs).
    ``source="tail"`` (opt-in, Ross 2026-12-10: often too few P/LP): the K-1
    components come from k-means on the P/LP rows plus EVERY candidate row in
    the bottom ``outlier_quantile`` % of benign log-density (the abnormal tail
    of the assayed variants), not only the shortfall nearest the P/LP.
    Unit-free tail rules (opt-in, Ross 2026-12-14; the log-density ranking
    of "tail" depends on units across missingness patterns): candidates are
    ranked by their benign tail probability (chi-square on the Mahalanobis
    distance to the benign start, df = observed readouts).
    ``source="tail_pq"``: the ``outlier_quantile`` % of candidates with the
    smallest tail probability. ``source="tail_pa"``: every candidate with tail
    probability < ``tail_alpha``.
    Returns (params, info)."""
    membership = np.asarray(membership, dtype=bool)
    d = X.shape[1]
    ben = membership[:, list(benign_idx)].any(axis=1)
    pth = membership[:, pathogenic_idx]
    n_sign = 2 ** int(latent_q)
    lambda_index = int(lambda_index or 0)
    benign_params, _ = _kmeans_init_observed(X[ben], X, n_clusters=1, constrained=False, latent_q=latent_q,
                                             rng=rng, lambdaIndex=lambda_index % n_sign)
    mu_b = np.asarray(benign_params[0][0], float)
    De = np.asarray(benign_params[0][1], float).reshape(d, -1)
    cov_b = np.asarray(benign_params[0][2], float) + De @ De.T
    P = X[pth]
    need = max(10, d + 2) * (n_components - 1)
    n_aug = 0
    if source not in ("plp", "tail", "tail_pq", "tail_pa"):
        raise ValueError(f"staged source {source!r}: expected 'plp', 'tail', 'tail_pq' or 'tail_pa'")
    if source == "tail" and n_components > 1 and candidate_mask is not None:
        cand = np.flatnonzero(np.asarray(candidate_mask, bool) & ~ben & ~pth)
        ll = _gauss_marginal_logpdf(X[cand], mu_b, cov_b) if len(cand) else np.array([])
        ok = np.isfinite(ll)
        if ok.any():
            low = cand[ok][ll[ok] <= np.percentile(ll[ok], outlier_quantile)]
            P = np.vstack([P, X[low]])
            n_aug = int(len(low))
    elif source in ("tail_pq", "tail_pa") and n_components > 1 and candidate_mask is not None:
        cand = np.flatnonzero(np.asarray(candidate_mask, bool) & ~ben & ~pth)
        lt = _gauss_marginal_logtail(X[cand], mu_b, cov_b) if len(cand) else np.array([])
        ok = ~np.isnan(lt)  # -inf (tail probability underflow) ranks as the most extreme
        if ok.any():
            if source == "tail_pq":
                low = cand[ok][lt[ok] <= np.percentile(lt[ok], outlier_quantile)]
            else:
                low = cand[ok][lt[ok] < np.log(tail_alpha)]
            P = np.vstack([P, X[low]])
            n_aug = int(len(low))
    elif n_components > 1 and pth.sum() < need and candidate_mask is not None:
        cand = np.flatnonzero(np.asarray(candidate_mask, bool) & ~ben & ~pth)
        if len(cand):
            ll = _gauss_marginal_logpdf(X[cand], mu_b, cov_b)
            ok = np.isfinite(ll)
            if ok.any():
                low = cand[ok][ll[ok] <= np.percentile(ll[ok], outlier_quantile)]
                Xp = X[pth]
                dist = np.full(len(low), np.inf)
                for i, r in enumerate(X[low]):
                    m = ~np.isnan(r) & ~np.isnan(Xp)
                    k = m.sum(1)
                    dd = np.sqrt(np.where(m, (Xp - r) ** 2, 0).sum(1) / np.maximum(k, 1))
                    dd[k == 0] = np.inf
                    dist[i] = dd.min() if len(dd) else np.inf
                n_add = int(need - pth.sum())
                take = low[np.argsort(dist, kind="stable")[:n_add]]
                take = take[np.isfinite(dist[np.argsort(dist, kind="stable")[:n_add]])]
                P = np.vstack([P, X[take]])
                n_aug = int(len(take))
    params = list(benign_params)
    if n_components > 1:
        path_params, _ = _kmeans_init_observed(P, X, n_clusters=n_components - 1, constrained=False,
                                               latent_q=latent_q, rng=rng, lambdaIndex=lambda_index // n_sign)
        params += list(path_params)
    info = {"benign_mu_init": mu_b.tolist(), "n_plp_rows": int(pth.sum()), "n_benign_rows": int(ben.sum()),
            "n_augmented_rows": n_aug, "n_needed_rows": int(need)}
    if source != "plp":
        info["source"] = source
    return params, info


def _pool_fit_inputs(job):
    """(observations, sample indicators, kwargs, init info) the EM runs on
    for a component_pool / staged-init job."""
    cfg = job["pool_cfg"]
    K = job["num_components"]
    kw = dict(job["kwargs"])
    X = job["train_observations"]
    M = np.asarray(job["train_membership"], dtype=bool)
    if cfg.get("pool_fit") == "standard":
        # standard all-assayed: every train row, one-hot samples (pool column =
        # assayed rows in no labelled sample), each sample its own weights
        fit_obs, fit_sa = X, job["train_sample_assignments"]
    elif cfg["pool_idx"] is not None:
        pm = M[:, cfg["pool_idx"]]
        fit_obs, fit_sa = X[pm], np.ones((int(pm.sum()), 1), dtype=bool)
    else:
        fit_obs, fit_sa = X, job["train_sample_assignments"]
    info = None
    # opt-in (Ross 2026-12-10): staged_source "tail" (see staged_initial_params);
    # staged_estep: start the EM from the weights one E-step gives on the uniform
    # 1/K, as the k-means start does, instead of the uniform weights themselves
    source = kw.pop("staged_source", "plp") or "plp"
    estep = bool(kw.pop("staged_estep", False))
    if cfg["staged"]:
        rng = np.random.RandomState(None if kw.get("fit_seed") is None else int(kw["fit_seed"]) % (2 ** 32))
        cand = M[:, cfg["pool_idx"]] if cfg["pool_idx"] is not None else np.ones(len(X), bool)
        params, info = staged_initial_params(X, M, K, kw.get("latent_q", 2), rng, cfg["pathogenic_idx"],
                                             cfg["benign_idx"], candidate_mask=cand,
                                             lambda_index=kw.get("lambdaIndex", 0), source=source)
        if kw.get("force_gaussian"):
            params = [(mu, np.zeros_like(np.asarray(De, float)), G) for mu, De, G in params]
        kw["initial_params"] = params
        W0 = np.ones((fit_sa.shape[1], K)) / K
        if estep:
            from .cfusn.update_steps import get_sample_weights
            W0 = get_sample_weights(fit_obs, np.asarray(fit_sa, bool), params, W0, multivariate=True)
            info["estep_weights"] = True
        kw["initial_weights"] = W0
    return fit_obs, fit_sa, kw, info


def _pool_finish(job, result, info):
    """After the EM of a component_pool / staged job: refit the labelled
    samples' weights with the components frozen (all-assayed pool; full
    weight matrix in the scoreset's sample order, the pool row being the EM's
    own weights) and record the staged start's benign drift."""
    cfg = job["pool_cfg"]
    params = result["component_params"]
    if cfg.get("pool_fit") == "standard":
        # the EM's own per-sample weights; nothing frozen or refit
        result["pool_weights"] = np.asarray(result["weights"], float)[cfg["pool_idx"]].tolist()
        result["pool_fit"] = "standard"
    elif cfg["pool_idx"] is not None:
        M = np.asarray(job["train_membership"], dtype=bool)
        S, K = M.shape[1], job["num_components"]
        roles = [s for s in range(S) if s != cfg["pool_idx"]]
        W = np.ones((S, K)) / K
        W[cfg["pool_idx"]] = np.asarray(result["weights"], float)[0]
        Wr, n_it = converge_sample_weights(job["train_observations"], M[:, roles], params,
                                           np.ones((len(roles), K)) / K)
        W[roles] = Wr
        result["pool_weights"] = np.asarray(result["weights"], float)[0].tolist()
        result["weights"] = W
        result["n_weight_refit_iters"] = int(n_it)
    if info is not None:
        mu0 = np.asarray(info["benign_mu_init"], float)
        mu1 = np.asarray(params[0][0], float)
        info["benign_mu_final"] = mu1.tolist()
        info["benign_drift"] = float(np.linalg.norm(mu1 - mu0))  # standardized units
        result["staged_init"] = info
    result["component_pool"] = cfg["component_pool"]
    return result


def _restart_mode_sequence(n, weights_ordered=_RESTART_MODE_WEIGHTS):
    """Deterministic sequence of `n` restart modes approximating the given
    integer ratio at ANY prefix length -- same behavior whether n is 3, 8,
    or 100, with no need to know the total budget in advance (smooth
    weighted round-robin, the same algorithm used for weighted load-
    balancing e.g. nginx's smooth-weighted round robin).

    A pure weighted round-robin starves the smallest-weight category at
    tiny n (e.g. n=3 with weights (1,2,4) would never emit the weight-1
    category at all, since it's the "least due" by construction). Fixed by
    seeding the first len(weights_ordered) picks as one of each category,
    rarest-weight first (so a 1-restart budget still gets the cheap
    Gaussian safety net, not just whichever mode has the largest weight),
    then handing off to the round-robin -- crediting it for the seed picks
    already made so the long-run ratio still converges correctly.
    """
    labels = [k for k, _ in weights_ordered]
    total = sum(w for _, w in weights_ordered)
    out = []
    seed_order = sorted(labels, key=lambda k: dict(weights_ordered)[k])
    n_seed = min(n, len(labels))
    out.extend(seed_order[:n_seed])
    if n <= len(labels):
        return out
    current = {k: -w for k, w in weights_ordered}
    for k in out:
        current[k] += total
    for _ in range(n - n_seed):
        for k, w in weights_ordered:
            current[k] += w
        best = max(current, key=lambda k: current[k])
        current[best] -= total
        out.append(best)
    return out


def next_greedy_lambda(cur_lambda, slot, n_patterns):
    """One coordinate-ascent step of the sign-pattern search: flip bit `slot`
    of `cur_lambda`, or return None if that pattern index is out of range.

    Used by hpc/run_array_task.py to generate each greedy-restart mode's next
    candidate from its own current-best pattern; mirrors the validated
    reference implementation's inner loop (run_greedy in
    tests/cfusn_simulations/sim_init_enumeration_vs_datadriven.py:153-188:
    `cand = cur ^ (1 << slot); if cand >= n_patterns: continue`). `n_patterns`
    is the same `min((2**q)**K, 100)` cap generate_fit_jobs already applies
    elsewhere, so this returns None whenever the flipped pattern is out of
    range -- e.g. K=4, q=2 (n_patterns 100 < 2**8): slot 7 always, slot 6
    once cur_lambda >= 36. hpc/run_array_task.py deducts such skipped slots
    from its pending-fit count.

    Pure and side-effect-free by design so it can be unit-tested against
    run_greedy's own candidate sequence without touching any fit machinery.
    """
    cand = cur_lambda ^ (1 << slot)
    return cand if cand < n_patterns else None


def tryToFit(observations, sample_indicators, num_components, constrained,
             init_method, init_constraint_adjustment, multivariate=False, **kwargs):
    try:
        fit_results = single_fit(
            observations, sample_indicators, num_components, constrained,
            init_method, init_constraint_adjustment, multivariate=multivariate, **kwargs
        )
        return fit_results
    except Exception as e:
        if kwargs.get("raise_on_error", False):
            raise
        import traceback
        import warnings
        warnings.warn(f"tryToFit failed: {e}\n{traceback.format_exc()}")
        return dict(
            component_params=[[] for _ in range(num_components)],
            weights=None,
            likelihoods=[-np.inf],
            xlims=None,
            times_submerged=[],
            n_em_iters=None,
            stop_reason="failed",
        )


def _fit_run_stats(result, t0):
    """Per-fit run statistics lifted to the top level of an execute_fit_job
    result: EM iterations, why EM stopped, and wall time of the whole job.
    Diagnostics only; readers must tolerate their absence (older results)."""
    import time
    stop = result.get("stop_reason")
    return {
        "n_em_iters": result.get("n_em_iters"),
        "stop_reason": stop,
        "fit_seconds": time.perf_counter() - t0,
        "hit_cap": stop == "cap",
    }


def get_bootstrap_indices(dataset_size):
    indices = np.arange(dataset_size)
    train_indices = np.random.choice(indices, size=dataset_size, replace=True)
    test_indices = np.setdiff1d(indices, train_indices)
    return train_indices, test_indices


def sample_specific_bootstrap(sample_assignments, bootstrap_seed=None):
    train_indices = []
    eval_indices = []
    rng = np.random.RandomState(bootstrap_seed)
    for sample_num in range(sample_assignments.shape[1]):
        sample_indices = np.where(sample_assignments[:, sample_num])[0]
        if not len(sample_indices):
            continue
        sample_eval = []
        fails = 0
        if len(sample_indices) == 1:
            sample_train = sample_indices
            sample_eval = []
        else:
            sample_train = []
            while not len(sample_eval) and fails < 100:
                sample_train = rng.choice(sample_indices, size=len(sample_indices), replace=True)
                sample_eval = np.setdiff1d(sample_indices, sample_train)
                fails += 1
            if fails >= 100:
                raise ValueError("Failed to generate bootstrap split")
        train_indices.append(sample_train)
        if len(sample_eval):
            eval_indices.append(sample_eval)
    train_indices = np.concatenate(train_indices)
    eval_indices = np.concatenate(eval_indices)
    return train_indices, eval_indices


def pattern_stratified_bootstrap(observations, sample_assignments, bootstrap_seed=None):
    """Bootstrap stratified by (sample class × missingness pattern).

    For multivariate data with missing values, plain sample-specific
    bootstrapping lets the proportion of complete vs partial observations
    vary randomly across bootstraps.  That variation directly changes how
    much joint vs marginal information the EM sees, inflating variance in
    the fitted parameters and in downstream LR estimates.

    This function adds a second stratification level: within each sample
    class the variants are grouped by their missingness pattern (which
    dimensions are observed), and bootstrap resampling is done
    independently within each (sample, pattern) stratum.  Every bootstrap
    therefore has the same composition of complete/partial cases per
    sample class (up to ±1 due to integer rounding), isolating LR
    variance to genuine parameter uncertainty rather than data-composition
    fluctuations.

    Parameters
    ----------
    observations : (N, D) ndarray — may contain NaN
    sample_assignments : (N, S) bool array — one-hot per row
    bootstrap_seed : int or None

    Returns
    -------
    train_indices, eval_indices : 1-D int arrays
    """
    rng = np.random.RandomState(bootstrap_seed)
    N = observations.shape[0]

    # Missingness pattern for each variant: tuple of which dims are observed
    obs_mask = ~np.isnan(observations)
    patterns = [tuple(obs_mask[i].tolist()) for i in range(N)]

    train_indices = []
    eval_indices = []

    for sample_num in range(sample_assignments.shape[1]):
        sample_idx = np.where(sample_assignments[:, sample_num])[0]
        if not len(sample_idx):
            continue

        # Group within this sample by missingness pattern
        strata: dict = {}
        for idx in sample_idx:
            strata.setdefault(patterns[idx], []).append(idx)

        for group in strata.values():
            group = np.array(group)
            if len(group) == 1:
                train_indices.append(group)
                continue

            # Resample within stratum, require at least one OOB sample
            fails = 0
            while fails < 100:
                g_train = rng.choice(group, size=len(group), replace=True)
                g_eval = np.setdiff1d(group, g_train)
                if len(g_eval):
                    break
                fails += 1
            else:
                g_train = group  # last resort: use all, no eval from this stratum
                g_eval = np.array([], dtype=int)

            train_indices.append(g_train)
            if len(g_eval):
                eval_indices.append(g_eval)

    train_out = np.concatenate(train_indices)
    eval_out = np.concatenate(eval_indices) if eval_indices else np.array([], dtype=int)
    return train_out, eval_out


def collapse_pattern_cells(obs_mask, n_min=5):
    """Resampling cells for one stratum: its rows grouped by exact readout
    pattern, then thin cells (fewer than ``n_min`` rows) merged
    agglomeratively -- smallest first -- into their nearest cell, where the
    distance between two cells is the smallest scarcity-weighted Hamming
    distance between any of their patterns: a readout observed in a fraction
    c of the stratum's rows weighs 1/c, so cells that differ only in a
    well-covered readout merge before cells that differ in a scarce one.
    ``obs_mask``: (n, D) bool for the stratum's rows. Returns a list of index
    arrays (positions within ``obs_mask``) covering every row once."""
    obs_mask = np.asarray(obs_mask, dtype=bool)
    n = obs_mask.shape[0]
    if n == 0:
        return []
    cov = obs_mask.mean(axis=0)
    w = 1.0 / np.maximum(cov, 1.0 / n)
    cells = {}
    for i, row in enumerate(obs_mask):
        cells.setdefault(tuple(row.tolist()), []).append(i)
    groups = [dict(patterns={p}, rows=list(r)) for p, r in cells.items()]

    def dist(a, b):
        return min(float(np.sum(w * (np.array(pa) != np.array(pb)))) for pa in a["patterns"] for pb in b["patterns"])

    while len(groups) > 1:
        small = [g for g in groups if len(g["rows"]) < n_min]
        if not small:
            break
        g = min(small, key=lambda x: (len(x["rows"]), sorted(x["patterns"])))
        others = [h for h in groups if h is not g]
        h = min(others, key=lambda x: (dist(g, x), -len(x["rows"]), sorted(x["patterns"])))
        h["patterns"] |= g["patterns"]
        h["rows"].extend(g["rows"])
        groups.remove(g)
    return [np.array(sorted(g["rows"]), dtype=int) for g in groups]


def stratum_pattern_bootstrap(observations, sample_assignments, bootstrap_seed=None, n_min=5,
                              n_minus_one=False, return_cells=False):
    """Bootstrap within stratum x readout-pattern cells (strata = the one-hot
    columns of ``sample_assignments``), thin cells collapsed into their
    nearest cell within the same stratum (collapse_pattern_cells). Each cell
    is resampled with replacement to its own size (``n_minus_one``: size - 1,
    McCarthy-Snowden), requiring at least one out-of-bag row per cell when
    possible, as pattern_stratified_bootstrap. ``return_cells`` also returns
    the cell label of every row (for logging)."""
    rng = np.random.RandomState(bootstrap_seed)
    obs = ~np.isnan(np.asarray(observations, dtype=float))
    sa = np.asarray(sample_assignments, dtype=bool)
    train, evals = [], []
    cell_of = np.full(len(obs), -1, dtype=int)
    c_id = 0
    for s in range(sa.shape[1]):
        rows = np.flatnonzero(sa[:, s])
        for cell in collapse_pattern_cells(obs[rows], n_min=n_min):
            group = rows[cell]
            cell_of[group] = c_id
            c_id += 1
            size = len(group) - 1 if (n_minus_one and len(group) > 1) else len(group)
            if len(group) == 1:
                train.append(group)
                continue
            for _ in range(100):
                g_train = rng.choice(group, size=size, replace=True)
                g_eval = np.setdiff1d(group, g_train)
                if len(g_eval):
                    break
            else:
                g_train, g_eval = group, np.array([], dtype=int)
            train.append(g_train)
            if len(g_eval):
                evals.append(g_eval)
    train_out = np.concatenate(train) if train else np.array([], dtype=int)
    eval_out = np.concatenate(evals) if evals else np.array([], dtype=int)
    if return_cells:
        return train_out, eval_out, cell_of
    return train_out, eval_out


def _weighted_val_ll(val_observations, val_sample_assignments, params, weights, mv, fit_kwargs,
                     cat_fit=None):
    """Validation log-likelihood with optional per-sample weighting.

    When sample_balance_beta=0 and sample_proportions=None (defaults), returns the
    standard per-observation average LL (existing behaviour, n-based).

    When sample_balance_beta > 0, sample_weight_transform is set, or sample_proportions
    is given, computes the per-sample mean LL and combines them with the same weights
    used in the M-step, so that the val score reflects the same objective the EM
    optimised -- otherwise the M-step would optimize a reweighted objective while
    restart-selection (this function) still scores the plain count-weighted one.

    NOTE: "log2" and "ln" give an identical score here too -- the per-class
    weight vector `w` is normalised by its own sum below, and log2(N)/ln(N)
    differ only by the same global constant factor across every class, which
    cancels under that normalisation. See compute_sample_weights's docstring
    (cfusn/fit.py) for the full argument; only one of the two needs running.

    Parameters
    ----------
    fit_kwargs : dict
        Expects sample_balance_beta (float) and/or sample_proportions (array-like)
        and/or sample_weight_transform ({None, "log2", "ln"}).
    cat_fit : dict, optional
        A single_fit result carrying ``cat_spec``/``cat_probs`` (EXPERIMENTAL
        categorical dims, cfusn/categorical.py): the categorical columns are
        split off and scored with the fitted per-component log-pmf.
    """
    extra = None
    if cat_fit is not None and cat_fit.get("cat_spec") is not None:
        from .cfusn import categorical as _cat
        spec = _cat.CatSpec.from_dict(cat_fit["cat_spec"])
        val_observations, labels, _ = _cat.split_observations(val_observations, spec)
        extra = _cat.cat_log_pdfs(labels, cat_fit["cat_probs"])

    if not fit_kwargs.get("weighted_val_ll", False):
        return get_likelihood(
            val_observations, val_sample_assignments, params, weights, multivariate=mv,
            extra_log_pdfs=extra,
        ) / len(val_sample_assignments)

    beta = float(fit_kwargs.get("sample_balance_beta", 0.0))
    proportions = fit_kwargs.get("sample_proportions", None)
    transform = fit_kwargs.get("sample_weight_transform", None)

    if proportions is None and beta == 0.0 and transform not in ("log2", "ln"):
        return get_likelihood(
            val_observations, val_sample_assignments, params, weights, multivariate=mv,
            extra_log_pdfs=extra,
        ) / len(val_sample_assignments)

    N_samples = val_sample_assignments.shape[1]
    n_per_sample = val_sample_assignments.sum(axis=0).astype(float)

    sample_lls = get_sample_likelihood(
        val_observations, val_sample_assignments, params, weights, multivariate=mv,
        extra_log_pdfs=extra,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        per_sample_mean_ll = np.where(n_per_sample > 0, sample_lls / n_per_sample, 0.0)

    if proportions is not None:
        w = np.asarray(proportions, dtype=float)
        if len(w) != N_samples:
            raise ValueError(
                f"sample_proportions length {len(w)} != N_samples {N_samples}"
            )
    elif transform in ("log2", "ln"):
        log_fn = np.log2 if transform == "log2" else np.log
        w = np.where(n_per_sample > 0, log_fn(np.maximum(n_per_sample, 1.0)), 0.0)
    else:
        n_ref = n_per_sample[n_per_sample > 0].min() if (n_per_sample > 0).any() else 1.0
        w = np.where(n_per_sample > 0, (n_ref / np.maximum(n_per_sample, 1.0)) ** beta, 0.0)

    w = np.where(n_per_sample > 0, w, 0.0)
    w_sum = w.sum()
    if w_sum == 0:
        return -np.inf
    w = w / w_sum
    return float((w * per_sample_mean_ll).sum())


def derive_fit_seed(master_seed, bootstrap_idx, num_components, fit_idx):
    """Derive an independent, collision-free seed for one (bootstrap, component-count,
    restart) triple from a single top-level master_seed.

    Uses SeedSequence rather than e.g. simple addition/multiplication of the inputs so
    that streams for different (bootstrap_idx, num_components, fit_idx) combinations
    don't collide or correlate. Returns None (→ unseeded) when master_seed is None,
    preserving historical behaviour for callers that don't opt into reproducibility.
    """
    if master_seed is None:
        return None
    ss = np.random.SeedSequence([master_seed, bootstrap_idx, num_components, fit_idx])
    return int(ss.generate_state(1)[0])


DEFAULT_MASTER_SEED = 0


def derive_bootstrap_seed(master_seed, bootstrap_idx):
    """Seed for bootstrap composition (resampling, one-hot resolution of
    ambiguous multi-labeled rows, init-method choice) -- as opposed to
    derive_fit_seed above, which only seeds a single fit's own EM
    initialization/E-step Monte Carlo draws.

    master_seed == DEFAULT_MASTER_SEED (0, the default): returns
    bootstrap_idx unchanged -- bit-identical to historical composition
    (bootstrap composition has always been keyed purely by the loop index,
    never by master_seed).

    master_seed is None (explicit opt-out, e.g. CLI --seed none): returns
    None, so callers fall back to RandomState(None) -- true OS entropy,
    genuinely different composition on every invocation. For users who want
    independent random draws across repeated runs, not reproducibility.

    Any other master_seed: derives a real, collision-free per-bootstrap seed
    via SeedSequence, so distinct explicit seeds also genuinely vary
    composition (not just the EM fitting on top of it).
    """
    if master_seed == DEFAULT_MASTER_SEED:
        return bootstrap_idx
    if master_seed is None:
        return None
    ss = np.random.SeedSequence([master_seed, bootstrap_idx])
    return int(ss.generate_state(1)[0])


class Fit:
    def __init__(self, scoreset):
        """Accept Scoreset, BasicScoreset, or MultiScoreset."""
        self.scoreset = scoreset
        self.fit_result = {}
        self.multivariate = (
            isinstance(scoreset, MultiScoreset)
            or getattr(scoreset, 'is_multivariate', False)
            or (hasattr(scoreset, 'scores') and scoreset.scores.ndim == 2 and scoreset.scores.shape[1] > 1)
        )

    @classmethod
    def from_dict(cls, scoreset, fit_dict):
        model = MulticomponentCalibrationModel.from_params(
            fit_dict["skewness"], fit_dict["locs"],
            fit_dict["scales"], fit_dict["sample_weights"],
        )
        obj = cls(scoreset)
        obj.model = model
        obj._eval_metrics = fit_dict["eval_metrics"]
        return obj

    def run(self, component_range, **kwargs):
        """
        Run fits. For MultiScoreset, automatically routes to multivariate EM.

        For CFUSN, pass latent_q=2 (or higher) in kwargs.

        Thin wrapper around generate_fit_jobs(): job construction (one-hot
        sample assignment, bootstrap split, init-method selection, per-restart
        fit_seed derivation) is shared with the BootstrapRunner pipeline path
        instead of being duplicated here with its own (previously unseeded)
        copy of the same logic. Each job is executed via tryToFit (not
        execute_fit_job) so the full result dict — including "likelihoods",
        used by some callers for iteration counts — is preserved, matching
        this method's historical return contract.

        Returns
        -------
        models : list of fit result dicts
        best_idx : int or None
        best_val_ll : float or None
        """
        core_limit = kwargs.pop("core_limit", -1)
        verbose = kwargs.get("verbose", False)

        jobs = self.generate_fit_jobs(component_range, **kwargs)
        if not jobs:
            return [], None, None

        def _run_job(job):
            return tryToFit(
                job["train_observations"], job["train_sample_assignments"],
                job["num_components"], job["constrained"],
                job["init_method"], job["init_constraint_adjustment"],
                multivariate=job["multivariate"], **job["kwargs"],
            )

        if core_limit == 1:
            models = [_run_job(job) for job in jobs]
        else:
            verbosity = kwargs.get("verbose_level", 20) if verbose else 0
            if verbose:
                print(f"Running {len(jobs)} fits, cores={core_limit}")
            models = Parallel(n_jobs=core_limit, batch_size=1, verbose=verbosity)(
                delayed(_run_job)(job) for job in jobs
            )

        mv = jobs[0]["multivariate"]

        def _safe_ll(obs, sa, m):
            params = m.get("component_params")
            weights = m.get("weights")
            if params is None or weights is None:
                return -np.inf
            if isinstance(params, list) and (
                len(params) == 0
                or any(isinstance(p, (list, tuple)) and len(p) == 0 for p in params)
            ):
                return -np.inf
            try:
                return _weighted_val_ll(obs, sa, params, weights, mv, kwargs, cat_fit=m)
            except Exception:
                return -np.inf

        val_observations = jobs[0]["val_observations"]
        val_sample_assignments = jobs[0]["val_sample_assignments"]

        if kwargs.get("bootstrap", True) and val_observations is not None:
            val_lls = [_safe_ll(val_observations, val_sample_assignments, m) for m in models]
            best_idx = int(np.nanargmax(val_lls))
            return models, best_idx, val_lls[best_idx]

        train_observations = jobs[0]["train_observations"]
        train_sample_assignments = jobs[0]["train_sample_assignments"]
        train_lls = [_safe_ll(train_observations, train_sample_assignments, m) for m in models]
        best_idx = int(np.nanargmax(train_lls))
        return models, best_idx, train_lls[best_idx]

    # ──────────────────────────────────────
    # Density evaluation
    # ──────────────────────────────────────

    def joint_densities(self, x, sampleNum):
        """Weighted pdfs of each mixture component.

        Parameters
        ----------
        x : np.ndarray
            (n,) for univariate, (n, D) for multivariate.
        sampleNum : int

        Returns
        -------
        np.ndarray (K, n)
        """
        weights = self.fit_result["weights"][sampleNum]
        params = self.fit_result["component_params"]

        if self.multivariate:
            results = []
            for k, (p, w) in enumerate(zip(params, weights)):
                mu, Delta, Gamma = p
                Delta_arr = np.asarray(Delta)

                if Delta_arr.ndim == 2 and Delta_arr.shape[1] > 1:
                    # CFUSN path
                    from .cfusn.density_utils import cfusn_logpdf_alternate_missing
                    x_2d = np.atleast_2d(x)
                    if np.isnan(x_2d).any():
                        log_pdf = cfusn_logpdf_alternate_missing(x_2d, mu, Delta, Gamma)
                    else:
                        from .cfusn.density_utils import cfusn_logpdf_alternate
                        log_pdf = cfusn_logpdf_alternate(x_2d, mu, Delta, Gamma)
                    results.append(w * np.exp(log_pdf))
                else:
                    # Restricted MSN (q=1)
                    if not (isinstance(p, (list, tuple)) and len(p) == 3):
                        raise ValueError(
                            f"Component {k} params malformed: expected (mu, Delta, Gamma), "
                            f"got {type(p)} of length {len(p) if hasattr(p, '__len__') else '?'}"
                        )
                    from .cfusn.density_utils import msn_logpdf_alternate_missing
                    Delta_vec = np.asarray(Delta).ravel()
                    log_pdf = msn_logpdf_alternate_missing(np.atleast_2d(x), mu, Delta_vec, Gamma)
                    results.append(w * np.exp(log_pdf))
            return np.array(results)
        else:
            return np.array([
                w * skewnorm.pdf(x, a, loc, scale)
                for (a, loc, scale), w in zip(params, weights)
            ])

    def _fit_eval(self):
        self._eval_metrics = {}
        for sampleNum, (sample_scores, sample_name) in enumerate(self.scoreset.samples):
            if self.multivariate:
                self._eval_metrics[sample_name] = {"note": "multivariate — per-dim eval TBD"}
            else:
                u = np.unique(sample_scores)
                u.sort()
                self._eval_metrics[sample_name] = {
                    "empirical_cdf": empirical_cdf(u),
                    "model_cdf": get_sample_cdf(
                        self.fit_result["component_params"],
                        self.fit_result["weights"], u, sampleNum
                    ),
                }
                self._eval_metrics[sample_name]["cdf_dist"] = yang_dist(
                    self._eval_metrics[sample_name]["empirical_cdf"],
                    self._eval_metrics[sample_name]["model_cdf"],
                )

    def get_prior_estimate(self, population_sample, **kwargs):
        pathogenic_idx = kwargs.get("pathogenic_idx", 0)
        benign_idx = kwargs.get("benign_idx", 1)
        pathogenic_density = self.joint_densities(population_sample, pathogenic_idx).sum(0)
        benign_density = self.joint_densities(population_sample, benign_idx).sum(0)
        prior_estimate = 0.5
        tolerance = kwargs.get("tolerance", 1e-6)
        max_em_steps = kwargs.get("max_em_steps", 10000)
        for step in range(max_em_steps):
            posteriors = 1 / (
                1 + (1 - prior_estimate) / prior_estimate
                * benign_density / pathogenic_density
            )
            new_prior = np.nanmean(posteriors)
            if abs(new_prior - prior_estimate) < tolerance:
                prior_estimate = new_prior
                break
            prior_estimate = new_prior
            if prior_estimate <= 0 or prior_estimate >= 1:
                raise ValueError(f"Invalid prior estimate: {prior_estimate}")
        return prior_estimate

    def get_log_lrPlus(self, x, pathogenic_idx=0, controls_idx=1):
        fP = self.joint_densities(x, pathogenic_idx)
        fB = self.joint_densities(x, controls_idx)
        return np.log(fP) - np.log(fB)

    def get_score_thresholds(self, prior, point_values,
                              acmg_mapping_method="tavtigian", **kwargs):
        if prior <= 0 or prior >= 1:
            raise ValueError(f"Prior must be in (0,1), got {prior:.4f}")
        point_values = np.array(point_values)
        if (point_values <= 0).any():
            raise ValueError(f"point_values must be positive, got {point_values}")

        scores = self.scoreset.scores
        if self.multivariate:
            log_LR = self.get_log_lrPlus(scores)
            log_lr_sum = log_LR.sum(axis=0)
            order = np.argsort(log_lr_sum)
            uscores_1d = np.arange(len(order))
            score_ranges_p, score_ranges_b, C = calculate_score_ranges(
                log_lr_sum[order], log_lr_sum[order],
                prior, uscores_1d,
                point_values, acmg_mapping_method=acmg_mapping_method,
            )
            return score_ranges_p, score_ranges_b
        else:
            uscores = np.linspace(scores.min(), scores.max(), 1000)
            log_LR = self.get_log_lrPlus(uscores)
            score_ranges_p, score_ranges_b, C = calculate_score_ranges(
                log_LR, log_LR, prior, uscores, point_values,
                acmg_mapping_method=acmg_mapping_method,
            )
            return score_ranges_p, score_ranges_b

    def get_continuous_classification(self, scores, prior, targets=None):
        """Method B (continuous LR+): per-score posterior + ACMG label.

        Bypasses integer points entirely.  Returns a dict with arrays
        'lr_plus', 'posterior', 'label' aligned to *scores*.
        """
        from .bayesian_thresholds import (
            bayes_posterior_from_lr, continuous_classify,
        )
        if prior <= 0 or prior >= 1:
            raise ValueError(f"Prior must be in (0,1), got {prior:.4f}")
        log_lr = self.get_log_lrPlus(np.asarray(scores))
        if log_lr.ndim > 1:
            log_lr = log_lr.sum(axis=0)
        lr = np.exp(log_lr)
        post = bayes_posterior_from_lr(lr, prior)
        labels = continuous_classify(lr, prior, targets=targets)
        return {"lr_plus": lr, "posterior": post, "label": labels}

    def to_dict(self, **kwargs):
        model_params = serialize_dict(self.fit_result)
        return {
            **model_params,
            "multivariate": self.multivariate,
            "latent_q": self._get_latent_q(),
            "eval_metrics": {
                k: v for k, v in getattr(self, "_eval_metrics", {}).items()
            },
        }

    def _get_latent_q(self):
        """Determine latent dimension q from fitted params."""
        params = self.fit_result.get("component_params", [])
        if params and self.multivariate:
            return get_q(params)
        return 1

    @staticmethod
    def _overlap_matrix(observations):
        """(D, D) int matrix: overlap[i, j] = number of rows with non-NaN
        values in both dims i and j (0 on the diagonal). Shared by
        `_select_all_calibration_clusters`/`_select_calibration_dims` and
        by ad hoc overlap inspection (e.g. diagnosing why a gene's
        dimensions split into disjoint clusters)."""
        D = observations.shape[1]
        overlap = np.zeros((D, D), dtype=int)
        for i in range(D):
            for j in range(i + 1, D):
                both = ~np.isnan(observations[:, i]) & ~np.isnan(observations[:, j])
                overlap[i, j] = overlap[j, i] = both.sum()
        return overlap

    @staticmethod
    def _connected_components(observations, min_overlap_rows=30):
        """All connected components of assay dimensions under
        pairwise-overlap adjacency (two dims are adjacent iff their overlap
        clears `min_overlap_rows`) -- see `_select_all_calibration_clusters`'s
        docstring for the "no clique required" rationale. Returns a list of
        sets of column indices (every dimension appears in exactly one set,
        including size-1 isolated dimensions)."""
        D = observations.shape[1]
        if D == 1:
            return [{0}]

        adj = Fit._overlap_matrix(observations) >= min_overlap_rows
        np.fill_diagonal(adj, True)

        seen: set = set()
        components = []
        for start in range(D):
            if start in seen:
                continue
            comp = {start}
            stack = [start]
            while stack:
                node = stack.pop()
                for nb in np.flatnonzero(adj[node]):
                    nb = int(nb)
                    if nb not in comp:
                        comp.add(nb)
                        stack.append(nb)
            seen |= comp
            components.append(comp)
        return components

    @staticmethod
    def _select_all_calibration_clusters(observations, min_overlap_rows=30, min_cluster_size=2):
        """Every qualifying disjoint connected component of assay dimensions
        under pairwise-overlap adjacency, ranked by INFORMATIVENESS (total
        pairwise overlap mass within the cluster), most informative first --
        NOT by dimension count. That distinction matters: for BRCA2 under
        --gene-set integrated, the 4-dim Sahu_2023_exon13 cluster (all pairs
        overlap = 110, one batch) outranks-by-count the 3-dim Hu_2024/
        Huang_2025_SGE/Sahu_2025_SGE cluster (overlaps 269/252/2543) despite
        the latter having far more actual data -- ranking by count alone
        would keep the worse cluster as "primary."

        Two dimensions are adjacent if at least ``min_overlap_rows`` variants
        have non-NaN scores in both assays simultaneously. A dimension only
        needs to overlap with AT LEAST ONE other dimension in the selected
        group to be included — full pairwise (clique) overlap across every
        dimension is NOT required. The marginal-likelihood EM this fitter
        uses (cfusn/msn "_alternate_missing" density functions) already
        estimates cross-dimension structure through per-variant missingness,
        so a dimension can be jointly informative via a third, shared
        dimension even with zero rows directly shared with some other
        member of the group (e.g. TP53's KawOligo shares no rows with
        Funk_RFS/Kotler_RFS directly, but shares rows with every other
        assay, and those in turn overlap Funk_RFS/Kotler_RFS — one
        connected 16D component, not an isolated dimension).

        ``min_cluster_size``: components smaller than this are dropped --
        a size-1 "cluster" isn't a multivariate fit (that dimension is
        covered by per-assay UV calibration elsewhere).

        Returns
        -------
        list of list of int
            One sorted list of column indices per qualifying cluster,
            most-informative-first. Empty list means no cluster reaches
            `min_cluster_size` (e.g. every dimension is fully isolated).
        """
        overlap = Fit._overlap_matrix(observations)
        components = Fit._connected_components(observations, min_overlap_rows)
        qualifying = [c for c in components if len(c) >= min_cluster_size]
        if not qualifying:
            return []

        def _informativeness(comp):
            idx = sorted(comp)
            return overlap[np.ix_(idx, idx)].sum()

        ranked = sorted(qualifying, key=_informativeness, reverse=True)
        return [sorted(c) for c in ranked]

    @staticmethod
    def _select_calibration_dims(observations, min_overlap_rows=30):
        """Single most-informative connected component (see
        `_select_all_calibration_clusters`) -- kept as a thin wrapper for
        existing single-component call sites (`Fit.generate_fit_jobs`,
        `mv_analysis/gene_3d_evidence.py`'s `run_evidence_3d`). Note this is
        a genuine (small, positive) behavior change from the old
        largest-by-DIMENSION-COUNT selection: for a gene whose most
        dimension-populous cluster isn't its most data-rich one (confirmed
        for BRCA2), this now correctly picks the more informative cluster
        instead. For the vast majority of genes with only one qualifying
        cluster, behavior is identical to before.

        Returns
        -------
        list of int
            Column indices to use (sorted). Empty list means every
            dimension is fully isolated (no pair anywhere meets
            ``min_overlap_rows``) — caller should fall back to per-assay
            1-D calibration.
        """
        clusters = Fit._select_all_calibration_clusters(
            observations, min_overlap_rows=min_overlap_rows, min_cluster_size=2)
        return clusters[0] if clusters else []

    # ──────────────────────────────────────
    # Job generation for distributed fitting
    # ──────────────────────────────────────

    def generate_fit_jobs(self, component_range, **kwargs):
        observations = self.scoreset.scores
        mv = self.multivariate
        if not mv and observations.ndim == 2 and observations.shape[1] > 1:
            mv = True

        if mv:
            _latent_q = kwargs.get("latent_q", 2)
            _max_K = max(component_range)
            _default_fits = min((2 ** _latent_q) ** _max_K, 100)
            NUM_FITS = kwargs.get("num_fits", _default_fits)
        else:
            NUM_FITS = kwargs.get("num_fits", 100)

        if not mv:
            kwargs["score_min"] = min(
                kwargs.get("score_min", observations.min()), observations.min()
            )
            kwargs["score_max"] = max(
                kwargs.get("score_max", observations.max()), observations.max()
            )

        bootstrap_seed = kwargs.get("bootstrap_seed", None)
        master_seed = kwargs.get("master_seed", None)
        composition_seed = derive_bootstrap_seed(master_seed, bootstrap_seed)
        onehot_rng = np.random.RandomState(composition_seed)
        sample_assignments = self.scoreset.sample_assignments
        # component_pool / staged init (opt-in): keep the multi-hot membership
        # for the pool and the staged roles; one-hot over the labelled samples
        # only, the pool column marking rows that are in no labelled sample.
        pool_cfg = membership_all = None
        _pool = kwargs.pop("component_pool", "standard") or "standard"
        _pool_fit = kwargs.pop("pool_fit", "staged") or "staged"
        # bootstrap_strata="membership" (opt-in, any MV fit; "pool_strata" is the
        # earlier name): resample within labelled-membership combination x pattern.
        _bstrata = (kwargs.pop("bootstrap_strata", None) or kwargs.pop("pool_strata", None) or "sample")
        strata_membership = (np.asarray(sample_assignments, dtype=bool)
                             if (mv and _bstrata == "membership") else None)
        _strata_view = getattr(self.scoreset, "strata", None) is not None and hasattr(self.scoreset, "_ms")
        if mv and (_pool != "standard" or kwargs.get("init_strategy") == "staged"):
            if _strata_view:
                # strata fit (StrataView): the fit's samples are strata; the staged
                # start's roles (P/LP, B/LB, synonymous) come from the underlying
                # standard samples. Every row is in one stratum, so no pool column.
                if _pool != "standard":
                    raise ValueError("component_pool with a strata fit: add the all_assayed "
                                     "sample (--extra-sample all_assayed) without --component-pool")
                base = self.scoreset._ms
                membership_all = np.asarray(base._sample_assignments, dtype=bool)
                names = list(getattr(base, "sample_names", []) or [])
                counts = np.asarray(base._sample_assignments, dtype=bool).sum(axis=0)
            else:
                membership_all = np.asarray(sample_assignments, dtype=bool)
                names = list(getattr(self.scoreset, "sample_names", []) or [])
                counts = getattr(self.scoreset, "sample_counts", None)
            if counts is not None and len(names) == len(counts) and len(names) != membership_all.shape[1]:
                names = [n for n, c in zip(names, counts) if c > 0]
            pool_cfg = resolve_pool_config(names, membership_all.shape[1], _pool,
                                           kwargs.get("init_strategy") == "staged", _pool_fit)
            if pool_cfg["pool_idx"] is not None:
                sample_assignments = membership_all.copy()
                labelled = np.delete(sample_assignments, pool_cfg["pool_idx"], axis=1).any(axis=1)
                sample_assignments[labelled, pool_cfg["pool_idx"]] = False
        elif _pool_fit != "staged":
            raise ValueError("pool_fit='standard' needs component_pool='all_assayed'")
        sample_assignments = makeOneHot(sample_assignments, rng=onehot_rng)

        if mv:
            include = sample_assignments.any(axis=1) & ~np.all(np.isnan(observations), axis=1)
        else:
            include = sample_assignments.any(axis=1) & ~np.isnan(observations)

        # Tracks each row's index in the ORIGINAL self.scoreset.scores array
        # (what _build_oob_mapping/_process_variant_oob index into) through
        # every subsequent row-dropping filter below, so val_variant_indices
        # -- computed against the filtered `observations` -- can be mapped
        # back to scoreset-space indices rather than exported as raw
        # filtered-space positions (which silently misalign whenever this
        # filtering, or the mv overlap-check filtering below, actually drops
        # rows -- e.g. a sample-assigned row with a NaN score).
        original_indices = np.flatnonzero(include)

        observations = observations[include]
        sample_assignments = sample_assignments[include]

        # ── Overlap check: reduce dimensions if assays don't co-occur enough ──
        verbose_overlap = kwargs.get("verbose_overlap", True)
        log_prefix = kwargs.get("log_prefix", "")
        calibrated_dims = list(range(observations.shape[1])) if mv else None
        if mv:
            min_overlap = kwargs.get("min_overlap_rows", 30)
            calibrated_dims = Fit._select_calibration_dims(observations, min_overlap)
            if len(calibrated_dims) == 0:
                if verbose_overlap:
                    print(
                        f"{log_prefix}[OVERLAP] No assay pair has ≥{min_overlap} shared "
                        f"observations. Cannot run multivariate calibration — fall back "
                        f"to per-assay 1D calibrations."
                    )
                return []
            elif len(calibrated_dims) < observations.shape[1]:
                excluded = sorted(set(range(observations.shape[1])) - set(calibrated_dims))
                if verbose_overlap:
                    print(
                        f"{log_prefix}[OVERLAP] Assay dim(s) {excluded} aren't connected "
                        f"(≥{min_overlap} shared rows, directly or transitively) to the "
                        f"largest jointly-calibratable group. Running {len(calibrated_dims)}D "
                        f"calibration on dims {calibrated_dims}; use existing 1D "
                        f"calibrations for dim(s) {excluded}."
                    )
                observations = observations[:, calibrated_dims]
                valid = (
                    ~np.all(np.isnan(observations), axis=1)
                    & sample_assignments.any(axis=1)
                )
                observations = observations[valid]
                sample_assignments = sample_assignments[valid]
                original_indices = original_indices[valid]
            kwargs["calibrated_dims"] = calibrated_dims

            # ── Categorical dims (EXPERIMENTAL, opt-in) ──────────────────
            # Name-keyed spec ({dim_name: [level names]}) from kwargs or the
            # scoreset's own categorical_dims metadata, resolved AFTER the
            # overlap gating above so positions refer to the calibrated
            # columns (a gated-out categorical dim just drops out of the
            # spec). Integer keys refer to original scoreset columns.
            cat_spec = None
            cat_dims_in = kwargs.get("categorical_dims")
            if cat_dims_in is None:
                cat_dims_in = getattr(self.scoreset, "categorical_dims", None)
            if cat_dims_in:
                from .cfusn import categorical as _cat
                all_names = list(getattr(self.scoreset, "dataset_names", None)
                                 or [str(i) for i in range(self.scoreset.scores.shape[1])])
                by_name = {
                    (all_names[k] if isinstance(k, (int, np.integer)) else k): v
                    for k, v in cat_dims_in.items()
                }
                cal_names = [all_names[i] for i in calibrated_dims]
                cat_spec = _cat.resolve_cat_spec(by_name, observations.shape[1], cal_names)
                if cat_spec is not None:
                    kwargs["cat_spec"] = cat_spec.to_dict()
                else:
                    kwargs.pop("cat_spec", None)

            # ── Weight-divergence penalty (EXPERIMENTAL, opt-in) ─────────
            # Name-keyed {"lambda", "groups": [[sample name, ...], ...]} ->
            # {"lambda", "pairs"} over this job's sample columns; absent or
            # lambda <= 0 leaves kwargs untouched (plain path).
            if kwargs.get("weight_divergence"):
                from .cfusn import weight_divergence as _wdiv
                _wd = _wdiv.resolve_weight_divergence(
                    kwargs["weight_divergence"], getattr(self.scoreset, "sample_names", None),
                    sample_assignments.shape[1])
                if _wd is not None:
                    kwargs["weight_divergence"] = _wd
                else:
                    kwargs.pop("weight_divergence", None)

            # ── Per-dimension standardization ────────────────────────────
            # k-means init (kmeans_init_mv) clusters on raw Euclidean
            # distance, and the constrained-mode separation features
            # (gamma_ridge/params_sane/repulsion step-size, cfusn/
            # separation.py) all summarize "scale" as a single number
            # pooled across every dimension. Assay dimensions in this
            # pipeline can differ in raw scale by 100x or more (e.g. a raw
            # reporter-assay score in the hundreds vs. a z-scored ratio
            # score around -5..5) -- left unstandardized, those pooled/
            # Euclidean computations are dominated entirely by the
            # largest-scale dimensions, and small-scale dimensions
            # contribute essentially nothing to clustering or separation
            # regardless of how much real structure they carry. Standardize
            # here (once, on the full non-bootstrap observations, so it's
            # stable across bootstrap replicates of the same config) and
            # un-standardize the fitted component params back to raw units
            # in Fit.execute_fit_job, so every downstream consumer (val_ll
            # scoring here, and all analysis/plotting code) keeps operating
            # in raw units transparently.
            scale_mean = np.nanmean(observations, axis=0)
            scale_std = np.nanstd(observations, axis=0)
            scale_std = np.where(scale_std < 1e-8, 1.0, scale_std)
            if cat_spec is not None:
                # Categorical columns hold integer level codes: never standardize.
                scale_mean[cat_spec.positions] = 0.0
                scale_std[cat_spec.positions] = 1.0
            observations = (observations - scale_mean) / scale_std
            kwargs["_scale_mean"] = scale_mean
            kwargs["_scale_std"] = scale_std
            # The measurement-noise floor arrives in raw units for every
            # readout of the scoreset: keep the calibrated readouts and move it
            # into the standardized space the EM runs in.
            if kwargs.get("gamma_noise_floor") is not None:
                # A vector of variances or a full (p, p) noise covariance.
                nf = np.asarray(kwargs["gamma_noise_floor"], dtype=float)
                sub = lambda a, idx: a[idx] if a.ndim == 1 else a[np.ix_(idx, idx)]
                if calibrated_dims is not None and len(nf) != observations.shape[1]:
                    nf = sub(nf, calibrated_dims)
                if len(nf) != observations.shape[1]:
                    raise ValueError(f"gamma_noise_floor has {len(nf)} entries for "
                                     f"{observations.shape[1]} calibrated dims")
                nf = nf / (scale_std ** 2 if nf.ndim == 1 else np.outer(scale_std, scale_std))
                if cat_spec is not None:  # Gamma covers the continuous columns only
                    nf = sub(nf, list(cat_spec.cont_positions))
                kwargs["gamma_noise_floor"] = nf.tolist()

        train_indices = np.arange(len(observations))
        val_indices = np.array([], dtype=int)
        if kwargs.get("bootstrap", True):
            # bootstrap_scheme (multivariate): "pattern" (default) = sample x
            # exact pattern; "stratum" = within each sample only;
            # "stratum_pattern" = sample x pattern with thin cells collapsed
            # (stratum_pattern_bootstrap, bootstrap_min_cell, bootstrap_n_minus_one).
            # bootstrap_assignments: an (N_scoreset, S') membership used ONLY
            # for resampling (e.g. composite samples while the fit's samples
            # are strata); rows follow the same filtering as the observations.
            scheme = kwargs.get("bootstrap_scheme", "pattern")
            strat = sample_assignments
            if kwargs.get("bootstrap_assignments") is not None:
                ba = np.asarray(kwargs["bootstrap_assignments"], dtype=bool)[original_indices]
                strat = makeOneHot(ba[:, ba.any(axis=0)], rng=np.random.RandomState(composition_seed))
            kwargs.pop("bootstrap_assignments", None)  # resampling only; never shipped in jobs
            # bootstrap_strata="membership" (opt-in; default "sample" = production's
            # one-hot sample x pattern): resample within each labelled-membership
            # combination (e.g. "B/LB + population" is its own stratum, unlabelled
            # variants another), x missingness pattern below -- every labelled
            # sample keeps its exact count in every replicate, no variant is drawn
            # twice, and the pool (all rows) is the union of these strata.
            if strata_membership is not None and strat is sample_assignments:
                lab_m = strata_membership[original_indices]
                if pool_cfg is not None and pool_cfg["pool_idx"] is not None:
                    lab_m = np.delete(lab_m, pool_cfg["pool_idx"], axis=1)
                _, combo = np.unique(lab_m, axis=0, return_inverse=True)
                combo = np.asarray(combo).ravel()
                strat = np.zeros((len(combo), combo.max() + 1), dtype=bool)
                strat[np.arange(len(combo)), combo] = True
            # uni_bootstrap_scheme (univariate only, opt-in; unset = the historical
            # sample-specific bootstrap on the fit's own samples, unchanged):
            #   "composite": resample within the (re-one-hot) bootstrap_assignments
            #                samples, e.g. the standard composites while the fit's
            #                samples are consequence strata (ExCALIBR-equivalent);
            #   "groups":    resample within caller-supplied row groups
            #                (bootstrap_groups: (N_scoreset,) int labels, e.g. thin
            #                strata merged into a same-role sibling); rows with a
            #                negative label fall back to their own fit sample.
            uni_scheme = kwargs.pop("uni_bootstrap_scheme", None)
            groups = kwargs.pop("bootstrap_groups", None)
            if not mv and uni_scheme is not None:
                if uni_scheme == "composite":
                    if strat is sample_assignments:          # no bootstrap_assignments given
                        raise ValueError("uni_bootstrap_scheme='composite' needs bootstrap_assignments")
                    uni_strat = strat
                elif uni_scheme == "groups":
                    if groups is None:
                        raise ValueError("uni_bootstrap_scheme='groups' needs bootstrap_groups")
                    g = np.asarray(groups, dtype=int)[original_indices]
                    own = np.argmax(np.asarray(sample_assignments, bool), axis=1)
                    g = np.where(g >= 0, g, -1 - own)          # unlabeled rows: own-sample groups
                    _, inv = np.unique(g, return_inverse=True)
                    uni_strat = np.zeros((len(g), inv.max() + 1), dtype=bool)
                    uni_strat[np.arange(len(g)), inv] = True
                else:
                    raise ValueError(f"unknown uni_bootstrap_scheme {uni_scheme!r}")
                train_indices, val_indices = sample_specific_bootstrap(uni_strat, composition_seed)
                # resampling coarser than the fit's samples can leave a fit sample (e.g. a thin stratum)
                # with no training row, whose mixing weights are then undefined: move one of its rows,
                # chosen with a seeded draw, from out-of-bag into the training set
                fsa = np.asarray(sample_assignments, dtype=bool)
                fix_rng = np.random.RandomState(None if composition_seed is None else int(composition_seed) + 104729)
                covered = fsa[train_indices].any(axis=0)
                for s_col in np.flatnonzero(fsa.any(axis=0) & ~covered):
                    pick = int(fix_rng.choice(np.flatnonzero(fsa[:, s_col])))
                    train_indices = np.append(train_indices, pick)
                    val_indices = val_indices[val_indices != pick]
            elif mv and scheme == "pattern":
                train_indices, val_indices = pattern_stratified_bootstrap(
                    observations, strat, composition_seed
                )
            elif mv and scheme == "stratum_pattern":
                train_indices, val_indices = stratum_pattern_bootstrap(
                    observations, strat, composition_seed,
                    n_min=int(kwargs.get("bootstrap_min_cell", 5)),
                    n_minus_one=bool(kwargs.get("bootstrap_n_minus_one", False)),
                )
            elif mv and scheme == "stratum":
                train_indices, val_indices = sample_specific_bootstrap(strat, composition_seed)
            elif mv:
                raise ValueError(f"unknown bootstrap_scheme {scheme!r}")
            else:
                train_indices, val_indices = sample_specific_bootstrap(
                    sample_assignments, composition_seed
                )

        constrained = kwargs.get("check_monotonic", True)

        init_method = kwargs.get("init_strategy", "random")
        if init_method != "random":
            init_methods = np.full(NUM_FITS, init_method)
        else:
            if mv:
                init_methods = np.full(NUM_FITS, "kmeans")
            else:
                init_method_rng = np.random.RandomState(composition_seed)
                init_methods = init_method_rng.choice(["kmeans", "method_of_moments"], size=NUM_FITS)

        init_constraint_adjustment = "scale"
        init_constraint_adjustments = np.full(NUM_FITS, init_constraint_adjustment)

        _nominal_latent_q = kwargs.get("latent_q", 2)
        # Mixed q=1/q=2/Gaussian restarts, whenever the caller asked for
        # latent_q>=2: a q=1 restart is mathematically an exact special
        # case of q=2 (its second Delta column is zero), and a Gaussian
        # (zero-skew) restart is q=2 with BOTH Delta columns forced to zero
        # throughout EM (_em_update_cfusn's/_em_update_multivariate's
        # force_gaussian handling in update_steps.py) -- see
        # _pad_component_params_to_q's docstring for the q=1 case's
        # algebraic proof; the Gaussian case is the same argument applied
        # twice. Mixing in these cheaper, always-stable restarts alongside
        # full q=2 ones gives best-of-pool selection a safety net against
        # q=2's real EM-runaway risk on weakly-identified/over-
        # parameterized data (see _mv_fit_is_degenerate) and, per
        # tests/cfusn_simulations/sim_gaussian_restart_strategy.py, a large
        # (>2x held-out log-likelihood) win specifically when a gene set
        # has more parameters than data points -- at negligible cost when
        # the data supports full skew (val_ll-based selection just never
        # picks the simpler candidates there; confirmed on real TP53 K=3/
        # K=6 data AND on synthetic data with genuine 2-direction skew).
        # _restart_mode_sequence allocates restarts ~1:2:4
        # (gaussian:q1:q2, see _RESTART_MODE_WEIGHTS) at any budget size,
        # not just a fixed num_fits -- matching each mode's actual
        # sign-pattern search space. execute_fit_job pads a winning q=1
        # restart back up to nominal_latent_q shape before it's ever
        # returned (a Gaussian restart is already natively
        # nominal_latent_q-shaped, all-zero Delta -- no padding needed),
        # so every downstream consumer keeps seeing uniform q=2-shaped
        # output regardless of which restart type actually won.
        #
        # greedy_restarts replaces the single fixed pattern each mode gets
        # above with an adaptive search: emit one SEED job per mode here
        # (lambdaIndex=0, the all-(+1) "trust the data-driven sign" pattern),
        # tagged with enough metadata (greedy_meta) for the array-task runner
        # to generate each mode's remaining candidates one at a time --
        # flipping one (component, skewness-direction) sign relative to the
        # best pattern found so far and keeping the flip only if it improves
        # held-out log-likelihood (mirrors the validated reference
        # implementation, run_greedy in
        # tests/cfusn_simulations/sim_init_enumeration_vs_datadriven.py).
        # That sequential dependency (candidate N+1 needs candidate N's
        # result) is incompatible with this function's job-shape contract
        # (every job independent, pre-computable) -- so unlike every other
        # job below, generate_fit_jobs only emits the seed; the array-task
        # runner (hpc/run_array_task.py) drives the rest via
        # next_greedy_lambda. Gated behind an explicit flag rather than
        # replacing the fixed-pattern behavior outright: this changes total
        # restart count per unit from 3 to 3*(K+1) (1 + (1+K) + (1+2K)), a
        # deliberate, separately-decided compute-cost tradeoff, not a
        # drop-in replacement.
        greedy_restarts = (
            bool(kwargs.get("greedy_restarts", False))
            and mv and _nominal_latent_q >= 2
        )
        if greedy_restarts:
            jobs = []
            init_method_0 = init_methods[0]
            init_adj_0 = init_constraint_adjustments[0]
            _SEED_FIT_IDX = {"gaussian": 0, "q1": 1, "q2": 2}
            for num_components in component_range:
                for mode, job_q, force_gaussian in (
                    ("gaussian", _nominal_latent_q, True),
                    ("q1", 1, False),
                    ("q2", _nominal_latent_q, False),
                ):
                    n_patterns = min((2 ** job_q) ** num_components, 100)
                    # No sign to search for the Gaussian restart (Delta is
                    # pinned at zero throughout EM), so it has no slots.
                    n_slots = (0 if mode == "gaussian"
                              else min(job_q * num_components, n_patterns - 1))
                    fit_idx = _SEED_FIT_IDX[mode]
                    job_kwargs = kwargs.copy()
                    job_kwargs["latent_q"] = job_q
                    job_kwargs["force_gaussian"] = force_gaussian
                    job_kwargs["lambdaIndex"] = 0
                    job_kwargs["fit_seed"] = derive_fit_seed(
                        master_seed, bootstrap_seed, num_components, fit_idx
                    )
                    job = {
                        "job_id": f"b{bootstrap_seed}_{mode}seed_c{num_components}",
                        "bootstrap_seed": bootstrap_seed,
                        "fit_idx": fit_idx,
                        "num_components": num_components,
                        "train_observations": observations[train_indices],
                        "train_sample_assignments": sample_assignments[train_indices],
                        "val_observations": observations[val_indices] if len(val_indices) else None,
                        "val_sample_assignments": sample_assignments[val_indices] if len(val_indices) else None,
                        "val_variant_indices": original_indices[val_indices] if len(val_indices) else None,
                        "constrained": constrained,
                        "init_method": init_method_0,
                        "init_constraint_adjustment": init_adj_0,
                        "multivariate": mv,
                        "calibrated_dims": calibrated_dims,
                        "nominal_latent_q": _nominal_latent_q,
                        "kwargs": job_kwargs,
                        "greedy_meta": {
                            "mode": mode,
                            "n_patterns": n_patterns,
                            "n_slots": n_slots,
                        },
                    }
                    jobs.append(job)
            return Fit._attach_pool_info(jobs, pool_cfg, membership_all, original_indices,
                                         train_indices, val_indices)

        _restart_modes = _restart_mode_sequence(NUM_FITS) if (mv and _nominal_latent_q >= 2) else None
        # EXPERIMENTAL, opt-in (K screen 12/01/26): every restart Gaussian
        # (Delta pinned at 0), each from its own k-means seed. Absent = unchanged.
        if mv and kwargs.get("gaussian_only"):
            _restart_modes = ["gaussian"] * NUM_FITS

        # Sign patterns are enumerated per restart MODE, not off the global
        # fit_idx. With the global index, the sole q=2 restart of a num_fits=3
        # budget is fit_idx=2 and so gets lambdaIndex=2 -- two flips away from
        # the data-driven sign -- while lambdaIndex 0 and 1 are spent on the
        # Gaussian restart (which pins Delta at zero and ignores the sign
        # entirely) and the q=1 restart (a different, smaller pattern space).
        # Counting within each mode gives every mode its own enumeration
        # starting at 0, which is now the all-(+1) no-flip pattern.
        _mode_counts = {}

        jobs = []
        for i in range(NUM_FITS):
            for num_components in component_range:
                if mv:
                    force_gaussian = False
                    if _restart_modes is not None:
                        restart_mode = _restart_modes[i]
                        if restart_mode == "q1":
                            job_q = 1
                        elif restart_mode == "gaussian":
                            job_q = _nominal_latent_q
                            force_gaussian = True
                        else:
                            job_q = _nominal_latent_q
                    else:
                        job_q = _nominal_latent_q
                    n_patterns = min((2 ** job_q) ** num_components, 100)
                    kwargs["latent_q"] = job_q
                    kwargs["force_gaussian"] = force_gaussian
                    _mode_key = (restart_mode if _restart_modes is not None
                                 else "mv", num_components)
                    _within = _mode_counts.get(_mode_key, 0)
                    _mode_counts[_mode_key] = _within + 1
                    pattern_idx = _within
                else:
                    n_patterns = 2 ** num_components
                    pattern_idx = i
                kwargs["lambdaIndex"] = pattern_idx % n_patterns
                kwargs["fit_seed"] = derive_fit_seed(master_seed, bootstrap_seed, num_components, i)
                job = {
                    "job_id": f"b{bootstrap_seed}_f{i}_c{num_components}",
                    "bootstrap_seed": bootstrap_seed,
                    "fit_idx": i,
                    "num_components": num_components,
                    "train_observations": observations[train_indices],
                    "train_sample_assignments": sample_assignments[train_indices],
                    "val_observations": observations[val_indices] if len(val_indices) else None,
                    "val_sample_assignments": sample_assignments[val_indices] if len(val_indices) else None,
                    # Mapped through original_indices (see above) so this
                    # indexes into self.scoreset.scores, not the filtered
                    # `observations` array train_indices/val_indices are
                    # relative to.
                    "val_variant_indices": original_indices[val_indices] if len(val_indices) else None,
                    "constrained": constrained,
                    "init_method": init_methods[i],
                    "init_constraint_adjustment": init_constraint_adjustments[i],
                    "multivariate": mv,
                    "calibrated_dims": calibrated_dims,
                    "nominal_latent_q": _nominal_latent_q if mv else None,
                    "kwargs": kwargs.copy(),
                }
                jobs.append(job)
        return Fit._attach_pool_info(jobs, pool_cfg, membership_all, original_indices,
                                     train_indices, val_indices)

    @staticmethod
    def _attach_pool_info(jobs, pool_cfg, membership_all, original_indices, train_indices, val_indices):
        """component_pool / staged init (opt-in): the multi-hot sample
        membership of each job's train and held-out rows. No-op otherwise."""
        if pool_cfg is None:
            return jobs
        memb = membership_all[original_indices]
        tr = memb[train_indices]
        va = memb[val_indices] if len(val_indices) else None
        tr_idx = original_indices[train_indices]   # scoreset rows of the replicate (with repeats)
        for job in jobs:
            job["pool_cfg"] = pool_cfg
            job["train_membership"] = tr
            job["val_membership"] = va
            job["train_variant_indices"] = tr_idx
        return jobs

    @staticmethod
    def execute_fit_job(job):
        import time
        _t0 = time.perf_counter()
        try:
            mv = job.get("multivariate", False)
            fit_obs, fit_sa, fit_kw = job["train_observations"], job["train_sample_assignments"], job["kwargs"]
            pool_cfg, pool_info = job.get("pool_cfg"), None
            if pool_cfg is not None:
                fit_obs, fit_sa, fit_kw, pool_info = _pool_fit_inputs(job)
            result = tryToFit(
                fit_obs,
                fit_sa,
                job["num_components"],
                job["constrained"],
                job["init_method"],
                job["init_constraint_adjustment"],
                multivariate=mv,
                verbose=False,
                **fit_kw,
            )
            result.pop("history", None)
            result.pop("likelihoods", None)

            # Guard: if init failed, component_params contains empty lists
            params = result.get("component_params", [])
            weights = result.get("weights")
            init_failed = (
                weights is None
                or not params
                or any(
                    isinstance(p, (list, tuple)) and len(p) == 0
                    for p in params
                )
            )
            if init_failed:
                return {
                    "dataset_name": job.get("dataset_name"),
                    "bootstrap_seed": job["bootstrap_seed"],
                    "num_components": job["num_components"],
                    "fit_idx": job["fit_idx"],
                    "fit": result,
                    "val_ll": -np.inf,
                    "calibrated_dims": job.get("calibrated_dims"),
                    **_fit_run_stats(result, _t0),
                }

            # Guard: EM can occasionally run away to a self-consistent but
            # nonsensical parameter regime (confirmed via a direct
            # reproducer: mu drifting to ~200-280, Delta row norms ~150-270,
            # Gamma collapsing to near-singular in one direction) that isn't
            # caught by the likelihood-decrease check (the runaway iterates
            # can still be locally likelihood-improving) or by the
            # responsibility-weighted Delta magnitude cap in
            # get_Delta_update_cfusn (that cap tracks the same exploding
            # local variance, so it chases the divergence rather than
            # containing it). Such a fit returns "successfully" with
            # finite, PSD-valid, but wildly implausible parameters -- since
            # best-of-num_fits selection picks by val_ll alone, an unlucky
            # restart set (e.g. small num_fits, or every restart landing in
            # a similar runaway) can let this get selected as "the" fit.
            # Treat it the same as init_failed: -inf val_ll excludes it from
            # selection without otherwise disrupting the job's control flow.
            # Guard: repeated indefinite-Gamma rejections mean the affected
            # components never moved from their initialisation. The fit still
            # returns finite, plausible-looking parameters and a finite val_ll,
            # so without this it competes normally in best-of-num_fits despite
            # not having fitted those components at all. Measured on
            # kras_labelseq_mv: two components holding ~92% of the 346 rows were
            # rejected on every one of 1166 iterations. Only a rejection that
            # touched a materially-sized component counts -- rejections on
            # near-empty components are routine and harmless.
            gstats = result.get("guard_stats") or {}
            rejected_mass = float(gstats.get("gamma_rejected_max_mass", 0.0))
            n_train = len(fit_obs) if fit_obs is not None else 0
            frozen_dominant = (
                gstats.get("gamma_rejected", 0) > 0
                and n_train > 0
                and rejected_mass >= 0.05 * n_train
            )
            if frozen_dominant:
                import warnings
                warnings.warn(
                    f"fit excluded: Gamma rejected as indefinite on a component "
                    f"with up to {rejected_mass:.1f} of {n_train} effective "
                    f"observations ({gstats.get('gamma_rejected')} events); "
                    f"those components never left their initialisation."
                )

            if frozen_dominant or (mv and _mv_fit_is_degenerate(params)):
                return {
                    "dataset_name": job.get("dataset_name"),
                    "bootstrap_seed": job["bootstrap_seed"],
                    "num_components": job["num_components"],
                    "fit_idx": job["fit_idx"],
                    "fit": result,
                    "val_ll": -np.inf,
                    "calibrated_dims": job.get("calibrated_dims"),
                    **_fit_run_stats(result, _t0),
                }

            # Mixed q=1/q=2 restarts (see generate_fit_jobs): if this
            # restart's own latent_q came back lower than the job's
            # nominal latent_q, pad it up to nominal shape now -- an exact
            # (not approximate) representation, see
            # _pad_component_params_to_q's docstring -- so every
            # downstream consumer of this result only ever sees the
            # uniform q=2-shaped output it already expects. A genuine
            # pure-q=1 job (nominal_latent_q==1, no mixing requested) is
            # untouched.
            nominal_q = job.get("nominal_latent_q")
            if mv and nominal_q is not None and get_q(params) < nominal_q:
                params = _pad_component_params_to_q(params, nominal_q)
                result["component_params"] = params

            if pool_cfg is not None:
                result = _pool_finish(job, result, pool_info)

            val_ll = None
            if (pool_cfg is not None and pool_cfg["pool_idx"] is not None
                    and pool_cfg.get("pool_fit", "staged") == "staged"):
                # label-free: held-out rows of the pool under the pool's weights
                vm = (np.asarray(job["val_membership"], bool)[:, pool_cfg["pool_idx"]]
                      if job.get("val_membership") is not None else None)
                if vm is not None and vm.any():
                    val_ll = _weighted_val_ll(
                        job["val_observations"][vm],
                        np.ones((int(vm.sum()), 1), dtype=bool),
                        result["component_params"],
                        np.asarray(result["weights"])[[pool_cfg["pool_idx"]]],
                        mv,
                        fit_kw,
                        cat_fit=result,
                    )
            elif job["val_observations"] is not None:
                val_ll = _weighted_val_ll(
                    job["val_observations"],
                    job["val_sample_assignments"],
                    result["component_params"],
                    result["weights"],
                    mv,
                    job.get("kwargs", {}),
                    cat_fit=result,
                )

            # Undo generate_fit_jobs's per-dimension standardization (if any)
            # now that fitting/scoring -- both of which needed component
            # params and observations in the same, standardized space -- are
            # done. Everything from here on (aggregate_results.py, analysis,
            # plotting) sees raw-unit parameters, unchanged from before
            # standardization was introduced.
            scale_mean = job.get("kwargs", {}).get("_scale_mean")
            scale_std = job.get("kwargs", {}).get("_scale_std")
            if scale_mean is not None and scale_std is not None:
                if result.get("cat_spec") is not None:
                    # Continuous block covers only the continuous columns.
                    cont = result["cat_spec"]["cont_positions"]
                    scale_mean = np.asarray(scale_mean)[cont]
                    scale_std = np.asarray(scale_std)[cont]
                result["component_params"] = _unstandardize_component_params(
                    result["component_params"], scale_mean, scale_std,
                )

            return {
                "dataset_name": job.get("dataset_name"),
                "bootstrap_seed": job["bootstrap_seed"],
                "num_components": job["num_components"],
                "fit_idx": job["fit_idx"],
                "fit": result,
                "val_ll": val_ll,
                "calibrated_dims": job.get("calibrated_dims"),
                **_fit_run_stats(result, _t0),
            }
        except Exception as e:
            print(f"Failed: b{job['bootstrap_seed']} c{job['num_components']} f{job['fit_idx']}: {e}")


# ══════════════════════════════════════════════
# Utility functions
# ══════════════════════════════════════════════

def prior_from_weights(weights, population_idx=2, controls_idx=1, pathogenic_idx=0, inverted=False):
    print("This method does not produce very good estimates for 2 component mixture")
    w_idx = 1 if inverted else 0
    prior = (
        (weights[population_idx, w_idx] - weights[controls_idx, w_idx])
        / (weights[pathogenic_idx, w_idx] - weights[controls_idx, w_idx])
    ).item()
    return prior if 0 < prior < 1 else np.nan


def thresholds_from_prior(prior, point_values,
                           acmg_mapping_method="tavtigian", **kwargs):
    """LR+ tier thresholds at *prior* for the given integer point codes.

    acmg_mapping_method : str
        "tavtigian" (default): legacy C*-based thresholds via
            get_tavtigian_constant.  lrP = C^(pv/len(pv)).
        "lp_anchored": sensitivity-analysis option; C chosen so 6 points give a
            0.90 posterior at the prior (capped at prior 0.5), lrP = C^(pv/8);
            benign thresholds fixed at Tavtigian's C = 350, lrB = 350^(-pv/8).
        "piecewise": prior-adaptive Bayesian thresholds with exact posteriors
            at the four ACMG boundary points (T = 10, 6, -1, -7).  See
            assay_calibration.fit_utils.bayesian_thresholds.

    Returns
    -------
    lrP, lrB, C
        lrP[i], lrB[i] are LR+ thresholds for pathogenic/benign evidence at
        point_values[i].  C is the Tavtigian constant for
        acmg_mapping_method='tavtigian' and None for 'piecewise'.
    """
    if acmg_mapping_method == "tavtigian":
        C = get_tavtigian_constant(prior, **kwargs)
        pv = np.array(point_values)
        lrP = C ** (pv / len(pv))
        lrB = 1 / lrP
        return lrP, lrB, C
    elif acmg_mapping_method in ("lp_anchored", "lp_anchored_b044", "lp_anchored_lb50"):
        # sensitivity analyses only: LP posterior held at 0.90 up to prior 0.5,
        # capped above; benign symmetric (see evidence_thresholds.lp_anchored_constant)
        from .evidence_thresholds import lp_anchored_constant, lp_anchored_benign_constant
        C = lp_anchored_constant(prior)
        pv = np.array(point_values)
        lrP = C ** (pv / 8)
        # benign thresholds do not depend on the prior: C = 350 (prior 0.1) for
        # lp_anchored, C anchored at prior 0.044 for lp_anchored_b044, C = 9^8 for lp_anchored_lb50
        lrB = 1 / (lp_anchored_benign_constant(acmg_mapping_method) ** (pv / 8))
        return lrP, lrB, C
    elif acmg_mapping_method == "piecewise":
        from .bayesian_thresholds import piecewise_tier_thresholds
        return piecewise_tier_thresholds(prior, point_values)
    elif acmg_mapping_method == "strict_additive":
        try:
            from tavtigian_sims.additivity import recanonical_tier_thresholds
        except ImportError:
            import sys, os as _os
            _root = _os.path.normpath(
                _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                              "..", "..", "..", ".."))
            if _root not in sys.path:
                sys.path.insert(0, _root)
            from tavtigian_sims.additivity import recanonical_tier_thresholds
        return recanonical_tier_thresholds(prior, point_values)
    else:
        raise ValueError(
            f"Unknown acmg_mapping_method {acmg_mapping_method!r}; "
            f"expected 'tavtigian', 'lp_anchored', 'piecewise', or 'strict_additive'"
        )


def assign_p(lr, tau, points):
    for i, t in enumerate(tau):
        if lr >= t and (i == len(tau) - 1 or lr < tau[i + 1]):
            return points[i]
    return 0


def assign_b(lr, tau, points):
    for i, t in enumerate(tau):
        if lr <= t and (i == len(tau) - 1 or lr > tau[i + 1]):
            return points[i]
    return 0


def get_point_ranges(scores, lrPlus, tau, point_values, pathogenicOrBenign):
    point_values = np.array(point_values, int)
    assign = assign_p
    if pathogenicOrBenign == "benign":
        point_values = -1 * point_values
        assign = assign_b
    point_ranges = {int(p): [] for p in point_values}
    range_open = np.nan
    range_point = np.nan
    for si, li in zip(scores, lrPlus):
        pt = assign(li, tau, point_values)
        if pt != range_point:
            if range_point not in {np.nan, 0}:
                point_ranges[int(range_point)].append(sorted(list(map(float, (range_open, si)))))
            range_open = si
            range_point = pt
    if range_point not in {np.nan, 0}:
        point_ranges[int(range_point)].append(sorted(list(map(float, (range_open, scores[-1])))))
    return point_ranges


def calculate_score_ranges(log_lrPlusLow, log_lrPlusHigh, prior, scores, point_values,
                            acmg_mapping_method="tavtigian", **kwargs):
    lrP, lrB, C = thresholds_from_prior(
        prior, point_values, acmg_mapping_method=acmg_mapping_method, **kwargs
    )
    tauP = np.log(lrP)
    tauB = np.log(lrB)
    pathogenic_ranges = get_point_ranges(scores, log_lrPlusLow, tauP, point_values, "pathogenic")
    benign_ranges = get_point_ranges(scores, log_lrPlusHigh, tauB, point_values, "benign")
    return pathogenic_ranges, benign_ranges, C


def calculate_score_ranges_dual(log_lr_pathogenic, log_lr_benign, prior_pathogenic, prior_benign,
                                 scores, point_values, acmg_mapping_method="tavtigian", **kwargs):
    """Dual-prior sibling of calculate_score_ranges for the pathomechanism
    two-LR/two-prior PS3/BS3 scheme: pathogenic-direction tier thresholds are
    derived from prior_pathogenic (P(Y=1,M=1)) alone, benign-direction
    thresholds from prior_benign (P(Y=1)) alone -- two independent calls to
    thresholds_from_prior, each contributing only its own direction's half.

    This is a deliberate deviation from strict Tavtigian-2018, where a single
    constant C is jointly calibrated to satisfy ALL FOUR rule-combination
    categories (pathogenic/likely-pathogenic/benign/likely-benign)
    simultaneously under ONE prior (see get_tavtigian_constant). Here, C_p is
    independently searched using only prior_pathogenic (and only its
    pathogenic/likely-pathogenic halves are used, via lrP/tauP) and C_b is
    independently searched using only prior_benign (only its
    benign/likely-benign halves are used, via lrB/tauB). This is accepted as
    the necessary cost of having two independently-meaningful priors for the
    two evidence directions (see module-level pathomechanism plan/docs for
    the P(Y=1,M=1) vs P(Y=1) derivation) -- PS3 and BS3 are separate ACMG evidence codes
    with separately awarded points in this pipeline already, not combined
    into one continuous score, so calibrating them under two different
    constants does not break anything downstream that assumed a single C.

    Returns (pathogenic_ranges, benign_ranges, C_pathogenic, C_benign).
    """
    lrP, _, C_p = thresholds_from_prior(
        prior_pathogenic, point_values, acmg_mapping_method=acmg_mapping_method, **kwargs
    )
    _, lrB, C_b = thresholds_from_prior(
        prior_benign, point_values, acmg_mapping_method=acmg_mapping_method, **kwargs
    )
    tauP = np.log(lrP)
    tauB = np.log(lrB)
    pathogenic_ranges = get_point_ranges(scores, log_lr_pathogenic, tauP, point_values, "pathogenic")
    benign_ranges = get_point_ranges(scores, log_lr_benign, tauB, point_values, "benign")
    return pathogenic_ranges, benign_ranges, C_p, C_b


def calculate_classification_ranges(log_lrPlusLow, log_lrPlusHigh, prior, scores,
                                     targets=None, floor_at_neutral=False):
    """Continuous-method (Method B) analogue of calculate_score_ranges.

    Returns score intervals keyed by classification label rather than by
    integer points.  Boundaries are exact: a score falls in label "P" iff
    the posterior from its LR+ is >= 0.99 at the given prior, etc.

    Parameters
    ----------
    targets : dict, optional
        Override target posteriors, e.g. ``{"LB": 0.01, "B": 0.001}``.
        Any key not given falls back to
        ``bayesian_thresholds.DEFAULT_TARGETS`` (P=0.99, LP=0.90, LB=0.10,
        B=0.01). LP/P are rarely changed; LB/B are the common override for
        stricter benign-direction targets.
    floor_at_neutral : bool, optional
        If True, clamp targets so LB/B never trigger on evidence that
        actually favours pathogenicity (and LP/P never trigger on evidence
        favouring benignity) -- see
        ``bayesian_thresholds._floor_targets_at_prior``. Otherwise a target
        below (resp. above) the prior can be satisfied by wrong-direction
        evidence, since reaching that posterior doesn't require overcoming
        the prior in that direction.

    Returns
    -------
    pathogenic_ranges : {"P": [[lo,hi], ...], "LP": [...]}
    benign_ranges     : {"B": [[lo,hi], ...], "LB": [...]}
    thresholds        : dict label -> LR+ threshold (continuous)
    """
    from .bayesian_thresholds import continuous_lr_thresholds, DEFAULT_TARGETS
    merged_targets = {**DEFAULT_TARGETS, **(targets or {})}
    thresholds = continuous_lr_thresholds(prior, merged_targets,
                                          floor_at_neutral=floor_at_neutral)

    def _ranges(log_lr_arr, labels_in_order, lr_thresholds, scores):
        # labels_in_order: ascending in LR+ stringency, e.g. ["LP", "P"] for path
        # lr_thresholds[label] gives the LR+ at which posterior reaches that label.
        tau = np.log(np.array([lr_thresholds[l] for l in labels_in_order]))
        out = {l: [] for l in labels_in_order}

        def _assign(lr):
            for i in range(len(tau) - 1, -1, -1):
                if lr >= tau[i]:
                    return labels_in_order[i]
            return None

        range_open = np.nan
        range_label = None
        for si, li in zip(scores, log_lr_arr):
            lab = _assign(li)
            if lab != range_label:
                if range_label is not None:
                    out[range_label].append(sorted([float(range_open), float(si)]))
                range_open = si
                range_label = lab
        if range_label is not None:
            out[range_label].append(sorted([float(range_open), float(scores[-1])]))
        return out

    def _ranges_benign(log_lr_arr, labels_in_order, lr_thresholds, scores):
        # labels_in_order: ascending in LR+ stringency *for benign* (B more
        # stringent than LB), so we compare against -log(lr) flipped.
        tau = np.log(np.array([lr_thresholds[l] for l in labels_in_order]))
        # For benign, lr below threshold means evidence is "at least this benign".
        out = {l: [] for l in labels_in_order}

        def _assign(lr):
            for i in range(len(tau) - 1, -1, -1):
                if lr <= tau[i]:
                    return labels_in_order[i]
            return None

        range_open = np.nan
        range_label = None
        for si, li in zip(scores, log_lr_arr):
            lab = _assign(li)
            if lab != range_label:
                if range_label is not None:
                    out[range_label].append(sorted([float(range_open), float(si)]))
                range_open = si
                range_label = lab
        if range_label is not None:
            out[range_label].append(sorted([float(range_open), float(scores[-1])]))
        return out

    # Pathogenic side: P is more stringent than LP (higher LR+)
    pathogenic_ranges = _ranges(log_lrPlusLow, ["LP", "P"], thresholds, scores)
    # Benign side: B is more stringent than LB (lower LR+)
    benign_ranges = _ranges_benign(log_lrPlusHigh, ["LB", "B"], thresholds, scores)
    return pathogenic_ranges, benign_ranges, thresholds


def makeOneHot(sample_assignments, rng=None):
    if rng is None:
        rng = np.random.RandomState()
    assert np.all(sample_assignments.any(axis=0))
    sample_assignments = np.array(sample_assignments)
    onehot = np.zeros_like(sample_assignments)
    max_attempts = 10_000
    for _ in range(max_attempts):
        for i in range(sample_assignments.shape[0]):
            true_indices = np.where(sample_assignments[i])[0]
            if len(true_indices) > 0:
                selected = rng.choice(true_indices)
                onehot[i] = False
                onehot[i, selected] = True
        if np.all(np.any(onehot, axis=0)):
            break
    else:
        uncovered = np.where(~np.any(onehot, axis=0))[0].tolist()
        raise ValueError(
            f"makeOneHot: could not cover sample(s) {uncovered} after {max_attempts} attempts. "
            f"These samples have only shared variants and there are not enough shared variants "
            f"to guarantee coverage. Each sample should have at least one exclusive variant."
        )
    assert np.all(np.any(onehot, axis=0))
    assert np.all(onehot.sum(axis=1) <= 1)
    return onehot


def assign_points(scores, point_score_ranges):
    points = np.zeros_like(scores, dtype=int) if scores.ndim == 1 else np.zeros(len(scores), dtype=int)
    for points_key, score_ranges in point_score_ranges.items():
        for score_range in score_ranges:
            if scores.ndim == 1:
                mask = (scores >= score_range[0]) & (scores <= score_range[1])
            else:
                mask = (np.arange(len(scores)) >= score_range[0]) & (np.arange(len(scores)) <= score_range[1])
            points[mask] = points_key
    return points
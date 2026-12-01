from .update_steps import (
    em_iteration, get_sample_weights, gamma_log_prior_total,
    sample_specific_responsibilities, FitLayout,
)
from .density_utils import get_likelihood, get_q, _ensure_matrix_delta
from .initializations import (
    kmeans_init, methodOfMomentsInit, kmeans_init_mv, kmeans_init_mv_anchored,
    kmeans_init_anchored,
)
from . import constraints
from . import separation
from . import categorical as _cat
from . import weight_divergence as _wdiv
from . import tied_population as _tied
from . import squarem as _sq
from .update_steps import log_pdf_cache_and_ll

import numpy as np
import logging
import time as _time
from tqdm.auto import tqdm
import warnings


def compute_sample_weights(sample_indicators, **kwargs):
    """Per-observation M-step weights from sample_proportions, sample_weight_transform,
    or sample_balance_beta.

    sample_proportions : array-like of length S
        Explicit relative weight for each sample (e.g. [2,1,1,1] upweights
        sample 0 twice as much as the others). Takes precedence over
        sample_weight_transform and sample_balance_beta when supplied.
        Values are normalised internally so only their ratios matter.

    sample_weight_transform : {None, "log2", "ln"} (default None)
        Each sample's TOTAL M-step contribution is made proportional to
        log2(N_s) or ln(N_s) instead of the standard N_s (i.e. per-observation
        weight = log(N_s) / N_s) -- a gentler correction than full balancing
        (sample_balance_beta=1 makes every sample's total contribution
        EQUAL regardless of N_s; this only compresses the disparity
        logarithmically). Takes precedence over sample_balance_beta when
        both are supplied.

        NOTE: "log2" and "ln" produce IDENTICAL fitted parameters, not just
        similar ones -- log2(N) = ln(N)/ln(2), a single global constant
        factor applied identically across every sample class, and every
        M-step update consuming this weight is a NORMALIZED weighted average
        ((x*r).sum()/r.sum()) or an argmax that factors the per-class-constant
        weight out entirely (see update_steps.py's get_sample_weights_and_ll,
        whose own comment confirms "sw_n is constant within sample s, so it
        factors out of the W argmax"). A uniform rescale of all weights by
        the same constant cannot change any normalized-average or argmax
        result. Both options are kept for API clarity/future generality
        (e.g. if a non-uniform transform were ever added), but running both
        as separate experiments is redundant -- pick either one.

    sample_balance_beta : float (default 0)
        Continuous balance parameter (power law).  beta=0 → standard EM (no
        reweighting); beta=1 → each sample contributes equally regardless of
        size. NOT the same functional form as sample_weight_transform (power
        law vs. logarithmic) -- no value of beta reproduces a log-weighted fit.

    anchor_weight_scale : bool (default False)
        Rescale the per-observation weights so the least-weighted sample keeps
        weight 1 per observation. The Gamma ridge and the low-mass guards use
        the weighted count as an effective sample size, so weights that sum to
        ~1 (the normalised sample_proportions branch) shrink every covariance
        to the ridge prior; with this set, a pure upweighting (e.g. the MV
        pathogenic-share weighting, hpc/prepare.py --pathogenic-share) never
        shrinks any sample's effective size. Only ratios still matter for the
        weighted means, so the default (False) path is unchanged.

    Precedence: sample_proportions > sample_weight_transform > sample_balance_beta > none.
    Returns None when nothing requests any reweighting (byte-for-byte the
    original no-op behavior).
    """
    # Explicit per-row weights (EXPERIMENTAL, default absent): used as given for
    # the component (theta) M-step. The mixing-weight (W) step is an unweighted
    # mean within each sample regardless (update_steps.get_sample_weights_and_ll),
    # so rows duplicated once per sample with weight 1/m implement "full membership
    # for W, each variant counted once for theta". Rows must align with the fit's
    # observations (bootstrap=False, rows already resampled by the caller).
    obs_w = kwargs.get("observation_weights", None)
    if obs_w is not None:
        obs_w = np.asarray(obs_w, dtype=float)
        if obs_w.shape[0] != sample_indicators.shape[0]:
            raise ValueError(f"observation_weights length {obs_w.shape[0]} != rows {sample_indicators.shape[0]}")
        return obs_w
    proportions = kwargs.get("sample_proportions", None)
    transform = kwargs.get("sample_weight_transform", None)
    beta = float(kwargs.get("sample_balance_beta", 0.0))
    N_samples = sample_indicators.shape[1]
    N_per_sample = sample_indicators.sum(axis=0).astype(float)

    if proportions is not None:
        proportions = np.asarray(proportions, dtype=float)
        if len(proportions) != N_samples:
            raise ValueError(
                f"sample_proportions length {len(proportions)} != N_samples {N_samples}"
            )
        proportions = proportions / proportions.sum()
        # per-obs weight p_s / N_s so the total M-step contribution of sample s ∝ p_s
        per_sample_w = np.where(
            N_per_sample > 0, proportions / np.maximum(N_per_sample, 1.0), 0.0
        )
    elif transform in ("log2", "ln") and N_samples > 1:
        log_fn = np.log2 if transform == "log2" else np.log
        # per-obs weight log(N_s) / N_s so the total M-step contribution of
        # sample s ∝ log(N_s), mirroring the sample_proportions branch's
        # "target total contribution / N_s" shape above.
        target = np.where(N_per_sample > 0, log_fn(np.maximum(N_per_sample, 1.0)), 0.0)
        per_sample_w = np.where(N_per_sample > 0, target / np.maximum(N_per_sample, 1.0), 0.0)
    elif beta > 0 and N_samples > 1:
        N_ref = N_per_sample[N_per_sample > 0].min() if (N_per_sample > 0).any() else 1.0
        per_sample_w = np.where(
            N_per_sample > 0, (N_ref / np.maximum(N_per_sample, 1.0)) ** beta, 0.0
        )
    else:
        return None

    if kwargs.get("anchor_weight_scale", False):
        nz = per_sample_w[N_per_sample > 0]
        if nz.size and nz.min() > 0:
            per_sample_w = per_sample_w / nz.min()

    return (sample_indicators.astype(float) * per_sample_w).sum(axis=1)


def compute_row_balance(observations, **kwargs):
    """Per-row factor that upweights rows observed in a minority set of
    dimensions (EXPERIMENTAL, opt-in; None unless row_balance_beta > 0 and
    row_balance_dims is given).

    row_balance_dims : dimension indices in the ORIGINAL (pre-overlap-check)
        column order; mapped onto the fit's columns through calibrated_dims.
        Combined fits: the functional assays (vs predictor-only rows).
        Functional fits: the sparsely measured assays.
    row_balance_beta : rows observed in any focus dimension (n_f of them)
        get weight (n_o / n_f) ** beta, the other n_o rows weight 1, so
        beta = 1 gives both groups equal total M-step pull and beta = 0.5 a
        partial balance. Only ever upweights (a no-op when n_f >= n_o).

    The factor multiplies the per-observation sample weights, which enter the
    component (theta) M-step only: the mixing weights stay unweighted means
    within each sample (update_steps.get_sample_weights_and_ll), so composite
    weights still reflect the real counts.
    """
    beta = float(kwargs.get("row_balance_beta", 0.0) or 0.0)
    dims = kwargs.get("row_balance_dims")
    if beta <= 0 or not dims:
        return None
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2:
        return None
    cal = kwargs.get("calibrated_dims") or list(range(observations.shape[1]))
    focus = [i for i, d in enumerate(cal) if d in set(int(x) for x in dims)]
    if not focus:
        return None
    in_focus = (~np.isnan(observations[:, focus])).any(axis=1)
    n_f, n_o = int(in_focus.sum()), int((~in_focus).sum())
    if n_f == 0 or n_o <= n_f:
        return None
    return np.where(in_focus, (n_o / n_f) ** beta, 1.0)


def compute_dim_weights(observations, **kwargs):
    """Per-dimension M-step weights from dim_proportions, dim_weight_transform,
    or dim_balance_beta -- the per-DIMENSION analog of compute_sample_weights
    above, motivated by sparse dimensions (e.g. TP53's KawOligo at ~1.5% row
    coverage) getting too little pull on the shared EM fit relative to dense
    dimensions. EXPERIMENTAL / opt-in only: returns None (byte-identical
    no-op) unless a caller explicitly requests reweighting, and only Delta's
    M-step actually consumes the result -- for q>1 restarts,
    update_steps.py's _delta_update_completed / get_Delta_update_cfusn; for
    q=1 restricted-MSN restarts, get_Delta_update_mv (same treatment, scalar
    instead of (q,q) shared normalizer). mu and Gamma are not currently weighted
    by this (mu is algebraically inert to this kind of per-dimension
    reweighting, and Gamma's M-step is a ratio of weighted sums over the
    same per-cell weight, so a naive per-dimension-pair outer-product
    weighting would cancel exactly; see the design discussion this was
    implemented from).

    IMPORTANT asymmetry vs. compute_sample_weights: sample reweighting there
    is anchored at the SMALLEST sample (weights <= 1, damping large samples'
    pull toward the rarest one), because every sample's weighted rows feed
    the SAME shared per-component parameters and directly compete for them.
    Here, each dimension's Delta row is fit independently of every other
    dimension's (see get_Delta_update_cfusn/_delta_update_completed), so
    down-weighting dense dimensions would do nothing at all for a sparse
    one -- the only way this mechanism can affect a sparse dimension's own
    fit is to weight IT specifically. So dim_weights here is anchored at the
    DENSEST dimension (weight == 1 there, i.e. unweighted/no-op for the best-
    covered dimension) and weights are >= 1 for sparser ones, boosting how
    much a dimension's genuinely-observed rows count relative to its
    EM-imputed (missing-data-completed) rows in its own Delta estimate.

    dim_proportions : array-like of length p
        Explicit per-dimension weight (directly, not derived from
        coverage) -- 1.0 means unweighted. Takes precedence over
        dim_weight_transform and dim_balance_beta when supplied.

    dim_weight_transform : {None, "log2", "ln"} (default None)
        A dimension's real-observed-row weight is anchored so its
        log2/ln-scaled effective mass (log_fn(coverage_d)) matches the
        densest dimension's effective mass at coverage_d==cov_max -- the
        gentle option, mirroring sample_weight_transform's log-compression
        rationale but anchored at the max per the asymmetry above. Takes
        precedence over dim_balance_beta when both are supplied.

    dim_balance_beta : float (default 0)
        Continuous balance parameter (power law): weight_d =
        (cov_max / coverage_d) ** beta. beta=0 -> no reweighting; beta=1 ->
        every dimension's real-observed rows are boosted so their total
        effective mass equals the densest dimension's raw coverage (full
        equalisation). NOT the same functional form as dim_weight_transform.

    Precedence: dim_proportions > dim_weight_transform > dim_balance_beta > none.
    Returns None when nothing requests any reweighting.
    """
    proportions = kwargs.get("dim_proportions", None)
    transform = kwargs.get("dim_weight_transform", None)
    beta = float(kwargs.get("dim_balance_beta", 0.0))
    observations = np.asarray(observations, dtype=float)
    p = observations.shape[1]
    coverage = (~np.isnan(observations)).sum(axis=0).astype(float)  # (p,)
    valid = coverage > 0

    if proportions is not None:
        proportions = np.asarray(proportions, dtype=float)
        if len(proportions) != p:
            raise ValueError(
                f"dim_proportions length {len(proportions)} != N_dims {p}"
            )
        dim_w = proportions
    elif transform in ("log2", "ln") and p > 1 and valid.any():
        log_fn = np.log2 if transform == "log2" else np.log
        cov_max = coverage[valid].max()
        log_cov_max = max(float(log_fn(max(cov_max, 1.0))), 1e-12)
        dim_w = np.where(
            valid,
            (cov_max / log_cov_max) * log_fn(np.maximum(coverage, 1.0)) / np.maximum(coverage, 1.0),
            0.0,
        )
    elif beta > 0 and p > 1 and valid.any():
        cov_max = coverage[valid].max()
        dim_w = np.where(valid, (cov_max / np.maximum(coverage, 1.0)) ** beta, 0.0)
    else:
        return None

    return dim_w


def _cat_pool_rows(sample_indicators, kwargs):
    """Rows the categorical prior pools over: the population sample
    (cat_pool_sample, default gnomAD), or every row when it is None or the
    sample has no rows."""
    idx = kwargs.get("cat_pool_sample", _cat.DEFAULT_POOL_SAMPLE)
    S = np.asarray(sample_indicators)
    if idx is None or S.ndim != 2 or idx >= S.shape[1] or not S[:, idx].any():
        return None
    return S[:, idx].astype(bool)


# Iteration numbers at which single_fit records the objective
# (``objective_checkpoints`` in the result). Diagnostics only: used offline to
# ask whether a restart's early objective predicts whether it ends up selected
# (docs/fit_speed_report.md, early abandoning).
OBJECTIVE_CHECKPOINTS = (10, 50, 200, 1000, 5000, 20000)


def single_fit(
    observations, sample_indicators, N_components, constrained,
    init_method, init_constraint_adjustment, multivariate=False, **kwargs
):
    # Iteration cap. Multivariate fits get a much larger budget than
    # univariate: with the exact q=2 E-step's tail accuracy fixed, MV fits that
    # used to thrash in a numerically-degenerate regime now genuinely converge,
    # and some need far more than 10000 iterations to get there (measured on
    # kras_labelseq_mv 4c: 1166 iterations before the fix, still climbing
    # monotonically at 10001 after it, i.e. the old cap was binding). Hitting
    # the cap is no longer destructive -- the fit returns the best iterate it
    # reached -- so a larger budget buys convergence rather than risking a
    # worse answer. Univariate fits converge in far fewer iterations and are
    # left on the historical cap so their behaviour is unchanged.
    _default_max_iters = 50000 if multivariate else 10000
    MAX_EM_ITERS = kwargs.get("max_em_iters", _default_max_iters)
    verbose = kwargs.get("verbose", True)
    check_submerged_duration = kwargs.get("check_submerged_duration", False)
    MIN_SCALE = 1e-100
    # Relative-to-|LL| thresholds splitting a likelihood decrease into
    # plateau noise / converged-with-a-tiny-backstep / real M-step overshoot.
    # See the decrease check in the EM loop below for the measured values
    # these are set from.
    PLATEAU_REL_TOL = 1e-8
    OVERSHOOT_REL_TOL = 1e-5
    # Above this relative decrease the iterate itself is presumed corrupt (not
    # merely overshot) and the fit is failed outright rather than rolled back.
    CATASTROPHIC_REL_TOL = 1e-1
    mv = multivariate
    latent_q = kwargs.get("latent_q", 2)
    # EXPERIMENTAL row balance (opt-in; None by default). Computed on the full
    # columns, before any categorical split, so row_balance_dims can name a
    # categorical dimension too.
    row_balance = compute_row_balance(observations, **kwargs) if mv else None
    constraint_mode = kwargs.get("constraint_mode", separation.DEFAULT_CONSTRAINT_MODE)

    # Single RNG for this fit (init draws + every EM iteration's MC/repulsion
    # steps), seeded from fit_seed for reproducibility. Stored back into kwargs
    # so it's picked up by every init routine via kwargs.get("rng") without
    # having to edit each call site. None fit_seed (unseeded pipeline runs)
    # falls back to RandomState(None) — the historical unseeded behaviour.
    rng = kwargs.get("rng") or np.random.RandomState(kwargs.get("fit_seed"))
    kwargs["rng"] = rng

    # Fail fast on deprecated 'line'/'marginal' modes (multivariate only); the
    # univariate density-ratio constraint is retained and ignores the mode.
    separation.validate_constraint_mode(constraint_mode, mv)
    # Multivariate constrained fits induce non-overlap via the separation
    # features (Bhattacharyya repulsion by default; optionally responsibility
    # tempering) rather than a feasibility projection; this deliberately trades
    # likelihood for separation, so the EM-monotonicity machinery (backtracking,
    # final density check) is relaxed below.
    separation_active = bool(constrained and mv)
    sep_min_iters = separation.separation_min_iters(**kwargs)

    if kwargs.get("submerge_steps") is not None:
        raise NotImplementedError("submerge_steps is deprecated")

    # ---- Categorical dims (EXPERIMENTAL, opt-in; see cfusn/categorical.py) ----
    # With a cat_spec, the full observation matrix is split here: everything
    # below (xlims, init, the continuous M-step, ridge/cap variances) sees the
    # CONTINUOUS columns only, and the categorical columns enter as an
    # additive per-row log-pmf term plus their own closed-form M-step. No
    # cat_spec (the default) leaves this function bit-identical.
    cat_spec = kwargs.get("cat_spec")
    if cat_spec is not None and not isinstance(cat_spec, _cat.CatSpec):
        cat_spec = _cat.CatSpec.from_dict(cat_spec)
    cat = None
    if cat_spec is not None and cat_spec.n_cat > 0:
        if not mv:
            raise ValueError("categorical dims require a multivariate fit")
        if (kwargs.get("dim_proportions") is not None
                or kwargs.get("dim_weight_transform") is not None
                or float(kwargs.get("dim_balance_beta", 0.0)) > 0):
            raise ValueError("categorical dims cannot be combined with experimental dim_weights")
        observations, cat_labels, cat_has_cont = _cat.split_observations(observations, cat_spec)
        cat_alpha = kwargs.get("cat_alpha")
        if cat_alpha is None:
            cat_alpha = _cat.cat_alpha(
                cat_labels, cat_spec,
                tau=kwargs.get("cat_tau", _cat.DEFAULT_TAU),
                lam=kwargs.get("cat_lambda", _cat.DEFAULT_LAMBDA),
                rows=_cat_pool_rows(sample_indicators, kwargs),
            )
        cat = dict(labels=cat_labels, has_cont=cat_has_cont,
                   alpha=[np.asarray(a, dtype=float) for a in cat_alpha], probs=None)

    if mv:
        xlims = tuple(
            (float(np.nanmin(observations[:, d])), float(np.nanmax(observations[:, d])))
            for d in range(observations.shape[1])
        )
    else:
        xlims = (observations.min(), observations.max())

    N_samples = sample_indicators.shape[1]

    # ---- Per-observation sample-balance weights (M-step reweighting) ----
    # compute_sample_weights handles both sample_proportions (explicit per-sample
    # target proportions) and sample_balance_beta (continuous balance exponent).
    # Returns None → standard EM with no reweighting.
    sample_weights_per_obs = compute_sample_weights(sample_indicators, **kwargs)
    if row_balance is not None:
        base = (np.ones(observations.shape[0]) if sample_weights_per_obs is None
                else np.asarray(sample_weights_per_obs, dtype=float))
        sample_weights_per_obs = base * row_balance

    # ---- Per-dimension Delta-reweighting (EXPERIMENTAL, opt-in only) ----
    # See compute_dim_weights' docstring. mv-only (a univariate fit has one
    # dimension, nothing to reweight); returns None unless the caller passed
    # dim_proportions/dim_weight_transform/dim_balance_beta explicitly.
    dim_weights_per_dim = compute_dim_weights(observations, **kwargs) if mv else None

    # ---- Monitoring-objective weights for dim_weights (EXPERIMENTAL) ----
    # Never active by default (None unless dim_weights_per_dim is set, which
    # itself defaults to None). A dim-weighted M-step has no obligation to
    # increase the PLAIN likelihood every iteration (dimension-level
    # reweighting isn't a simple per-row reweighting of the joint density
    # the way sample_weights is, so there's no exact closed-form "weighted
    # Q" to track the way sample_balance_beta's get_likelihood(...,
    # sample_weights=...) call already does) -- without this, the EM loop's
    # overshoot/plateau/best-iterate bookkeeping below watches a quantity
    # the M-step was never trying to increase, and spuriously reverts
    # early, promising, in-progress fits (confirmed on real TP53 data: a
    # dim-weighted q2 CFUSN restart reverted after 8 iterations on a
    # false-alarm "overshoot" that a matched baseline fit ran >1000
    # iterations past without issue). _dim_monitor_row_weights gives each
    # row a weight equal to the MEAN dim_weights value over that row's own
    # observed dimensions (1.0 for every row when dim_weights_per_dim is
    # None/all-ones, so production behavior is bit-identical) -- a
    # well-defined, directionally-consistent proxy objective (rows with
    # more of the upweighted/sparse dimensions observed count for more),
    # not a formal re-derivation of Q under dimension reweighting (which
    # Gamma's non-diagonal coupling makes intractable in closed form; see
    # _delta_update_completed's docstring on diagonal-Gamma being the only
    # case available-case masking is exact). Combined multiplicatively with
    # any sample_weights_per_obs so both reweighting mechanisms, if both are
    # ever used together, are reflected in the single monitored series.
    monitor_weights = sample_weights_per_obs
    if dim_weights_per_dim is not None:
        obs_mask = ~np.isnan(observations)
        n_obs_per_row = obs_mask.sum(axis=1)
        row_dim_w = np.where(
            n_obs_per_row > 0,
            (obs_mask * dim_weights_per_dim[None, :]).sum(axis=1) / np.maximum(n_obs_per_row, 1),
            1.0,
        )
        monitor_weights = row_dim_w if monitor_weights is None else monitor_weights * row_dim_w

    # force_gaussian pins Delta=0 for the whole fit (see _em_update_cfusn/
    # _em_update_multivariate's force_gaussian handling) -- dim_weights only
    # ever affects Delta's M-step, so it has ZERO effect on this restart
    # mode. Tracking the dim-weighted monitor_weights objective (and
    # skipping the decrease-check below) for a force_gaussian fit is pure
    # waste: an extra get_likelihood pass every iteration for no behavioral
    # difference, AND it disables a monotonicity check this restart's
    # mu/Gamma-only EM would otherwise still legitimately benefit from
    # (confirmed on real TP53 data: a force_gaussian restart under
    # dim_weights ran 3x longer and landed at a WORSE final likelihood than
    # the matched unweighted restart, solely because skip-revert let it run
    # past a point the plain-likelihood check would have correctly stopped
    # at). Gate on force_gaussian so this restart mode is bit-identical to
    # the unweighted path regardless of dim_weights.
    dim_weighted_active = dim_weights_per_dim is not None and not kwargs.get("force_gaussian", False)

    # Init routines (kmeans etc.) only see rows with >= 1 continuous value: a
    # row observed only on categorical dims has nothing for a partial-distance
    # kmeans to use (zero observed columns).
    init_obs, init_si = observations, sample_indicators
    if cat is not None and not cat["has_cont"].all():
        init_obs = observations[cat["has_cont"]]
        init_si = sample_indicators[cat["has_cont"]]

    # ---- Initialization ----
    if (
        kwargs.get("initial_weights") is not None
        and kwargs.get("initial_params") is not None
    ):
        kmeans = None
        initial_params = kwargs["initial_params"]
        W = np.array(kwargs["initial_weights"])
        if W.shape != (N_samples, N_components):
            raise ValueError(f"Initial weights shape {W.shape} mismatch")
        if len(initial_params) != N_components:
            raise ValueError(f"Initial params length {len(initial_params)} mismatch")
        if mv and latent_q > 1:
            initial_params = _ensure_cfusn_params(initial_params, latent_q)
    else:
        W = np.ones((N_samples, N_components)) / N_components

        initial_params = None
        if init_method == "method_of_moments" and not mv:
            kmeans = "method_of_moments"
            initial_params = methodOfMomentsInit(
                observations, N_components, constrained,
                init_constraint_adjustment=init_constraint_adjustment, **kwargs
            )

        if initial_params is None:
            if init_method == "method_of_moments" and verbose and not mv:
                print("failed method of moments, falling back to kmeans")
            if verbose:
                q_str = f", latent_q={latent_q}" if mv and latent_q > 1 else ""
                print(f"[INIT] mv={mv}, method={'kmeans_mv' if mv else 'kmeans'}, "
                      f"obs shape={observations.shape}, "
                      f"NaN count={np.isnan(observations).sum()}, "
                      f"xlims={xlims}{q_str}")
            try:
                if mv and init_method == "anchored":
                    initial_params, kmeans = kmeans_init_mv_anchored(
                        init_obs, init_si,
                        n_clusters=N_components,
                        constrained=constrained,
                        init_constraint_adjustment=init_constraint_adjustment,
                        **kwargs
                    )
                elif mv:
                    initial_params, kmeans = kmeans_init_mv(
                        init_obs, n_clusters=N_components,
                        constrained=constrained,
                        init_constraint_adjustment=init_constraint_adjustment,
                        **kwargs
                    )
                elif init_method == "anchored":
                    initial_params, kmeans = kmeans_init_anchored(
                        observations, sample_indicators,
                        n_clusters=N_components,
                        constrained=constrained,
                        init_constraint_adjustment=init_constraint_adjustment,
                        **kwargs
                    )
                else:
                    initial_params, kmeans = kmeans_init(
                        observations, n_clusters=N_components,
                        constrained=constrained,
                        init_constraint_adjustment=init_constraint_adjustment,
                        **kwargs
                    )
            except ValueError as e:
                if kwargs.get("raise_on_error", True):
                    raise
                if kwargs.get("verbose_init", True):
                    print(f"[INIT FAILED] {e}")
                return dict(
                    component_params=[[] for _ in range(N_components)],
                    weights=W,
                    likelihoods=[-np.inf],
                    xlims=xlims,
                    times_submerged=[],
                    n_em_iters=0,
                    stop_reason="init_failed",
                )

        if mv and latent_q > 1:
            initial_params = _ensure_cfusn_params(initial_params, latent_q)

        if mv and kwargs.get("force_gaussian"):
            # Force the very first E-step to already see Delta=0, not
            # whatever nonzero value kmeans/method-of-moments init produced
            # -- the M-step will zero it out from iteration 1 onward
            # regardless (see _em_update_cfusn/_em_update_multivariate's
            # force_gaussian handling), but starting there directly avoids
            # a spurious first-iteration likelihood swing between a
            # nonzero-Delta E-step and the immediately-following zeroed one.
            initial_params = [
                (mu_, np.zeros_like(Delta_), Gamma_)
                for mu_, Delta_, Gamma_ in initial_params
            ]

        if mv and kwargs.get("gaussian_components"):
            # Same first-E-step reasoning as force_gaussian above, per component.
            _gc = set(kwargs["gaussian_components"])
            initial_params = [
                (mu_, np.zeros_like(Delta_) if j in _gc else Delta_, Gamma_)
                for j, (mu_, Delta_, Gamma_) in enumerate(initial_params)
            ]

        W_start = W
        W = get_sample_weights(
            observations, sample_indicators, initial_params, W, multivariate=mv
        )

    # Categorical init: one closed-form categorical M-step on the
    # responsibilities of the continuous-only initial fit (or the caller's
    # initial_cat_probs, e.g. from add_component_to_fit), then -- on the
    # kmeans path -- redo the initial W estimate from the SAME uniform start
    # with the categorical term included (a replacement, not an extra
    # fixed-point step, so a component-independent categorical term leaves W
    # exactly as the all-continuous path would have it).
    if cat is not None:
        init_probs = kwargs.get("initial_cat_probs")
        if init_probs is None:
            resp0 = sample_specific_responsibilities(
                observations, sample_indicators, initial_params, W, multivariate=mv,
            )
            init_probs = _cat.cat_mstep(cat["labels"], resp0, cat["alpha"],
                                        sample_weights=sample_weights_per_obs)
        init_probs = [np.asarray(P, dtype=float) for P in init_probs]
        for P, L in zip(init_probs, cat_spec.n_levels):
            if P.shape != (N_components, L):
                raise ValueError(f"initial_cat_probs shape {P.shape} != {(N_components, L)}")
        cat["probs"] = init_probs
        if kwargs.get("initial_weights") is None or kwargs.get("initial_params") is None:
            W = get_sample_weights(
                observations, sample_indicators, initial_params, W_start, multivariate=mv,
                extra_log_pdfs=_cat.cat_log_pdfs(cat["labels"], cat["probs"]),
            )

    def _cat_kw(probs):
        if cat is None:
            return {}
        return {"cat_state": {"labels": cat["labels"], "probs": probs,
                              "alpha": cat["alpha"], "has_cont": cat["has_cont"]}}

    def _cat_extra(probs):
        return None if cat is None else _cat.cat_log_pdfs(cat["labels"], probs)

    em_kwargs = {}

    # Collector for M-step guard events (currently: Gamma candidates rejected
    # as indefinite). Reported in the result so a fit whose components were
    # frozen by repeated rejections is visible to best-fit selection rather
    # than silently competing on val_ll alone.
    guard_stats = {}
    em_kwargs["_guard_stats"] = guard_stats
    em_kwargs["constraint_mode"] = constraint_mode
    em_kwargs["rng"] = rng
    em_kwargs["force_gaussian"] = kwargs.get("force_gaussian", False)
    if mv and latent_q > 1:
        em_kwargs["n_mc_truncated"] = kwargs.get("n_mc_truncated", 500)
    if sample_weights_per_obs is not None:
        em_kwargs["sample_weights"] = sample_weights_per_obs
    if row_balance is not None:
        # weighted W step too, so EM (and SQUAREM) ascend one weighted
        # likelihood; W is re-estimated on the real counts after the loop
        em_kwargs["weighted_w"] = True
    if dim_weights_per_dim is not None:
        em_kwargs["dim_weights"] = dim_weights_per_dim
    # Weight-divergence penalty on W (EXPERIMENTAL, opt-in; see
    # cfusn/weight_divergence.py). Resolved spec {"lambda", "pairs"}; absent
    # (default) leaves this function bit-identical. The decrease-revert check
    # stays ON for it -- the penalised W step is a proper GEM step on the
    # tracked objective below -- so it can't be combined with the modes that
    # disable that check.
    wdiv = _wdiv.resolve_weight_divergence(kwargs.get("weight_divergence"), None, sample_indicators.shape[1])
    if wdiv is not None:
        if separation_active:
            raise ValueError("weight_divergence cannot be combined with MV separation (constrained fits)")
        if dim_weights_per_dim is not None:
            raise ValueError("weight_divergence cannot be combined with experimental dim_weights")
        em_kwargs["weight_divergence"] = wdiv
    # Tied population weights (EXPERIMENTAL, opt-in; see
    # cfusn/tied_population.py): W[pop] = pi W[P/LP] + (1 - pi) W[benign],
    # applied to the initial W too so the tracked objective is on the tied
    # model from the first iteration. Absent (default): bit-identical.
    tied = _tied.resolve_tied_population(kwargs.get("tied_population"), sample_indicators.shape[1])
    if tied is not None:
        if separation_active or wdiv is not None:
            raise ValueError("tied_population cannot be combined with MV separation or weight_divergence")
        em_kwargs["tied_population"] = tied
        W = _tied.tie(W, tied, counts=sample_indicators.sum(axis=0))
    if kwargs.get("gamma_noise_floor") is not None:
        # Per-readout measurement-noise variances; no component's Gamma may
        # fall below diag(these) (update_steps._floor_gamma_at_noise).
        em_kwargs["gamma_noise_floor"] = np.asarray(kwargs["gamma_noise_floor"], dtype=float)
    if kwargs.get("weight_neff", "weighted") != "weighted":
        # Covariance-ridge observation count under sample weights
        # (update_steps._component_n_eff).
        em_kwargs["weight_neff"] = kwargs["weight_neff"]
    if kwargs.get("gaussian_components"):
        # EXPERIMENTAL, opt-in: per-component family. Listed components keep
        # Delta pinned at zero (plain Gaussians, exactly as force_gaussian does
        # for a whole fit); the others stay skewed. Indices refer to the
        # component order of initial_params (pass them explicitly).
        em_kwargs["gaussian_components"] = set(kwargs["gaussian_components"])
    if kwargs.get("frozen_components"):
        # Explicit, caller-chosen set of component indices that never update
        # in the M-step for the whole fit -- e.g. growing a fit by adding one
        # new component while holding every pre-existing component fixed
        # (see add_component_to_fit below). Threaded through the same way
        # sample_weights is: single_fit doesn't forward **kwargs wholesale
        # to em_kwargs, so anything the M-step needs must be listed here
        # explicitly.
        em_kwargs["frozen_components"] = set(kwargs["frozen_components"])

    # Data-only structure (missingness patterns, per-pattern row indices and
    # observed blocks, per-sample slices) computed once for the whole fit
    # instead of on every E/M-step; bitwise identical (update_steps.FitLayout).
    if mv and kwargs.get("precompute_layout", True):
        em_kwargs["_fit_layout"] = FitLayout(
            observations, sample_indicators,
            has_cont=None if cat is None else cat["has_cont"],
            sample_weights=em_kwargs.get("sample_weights"),
        )

    # EXPERIMENTAL, opt-in: evaluate the completed-data B Psi B' term as a
    # batched matmul instead of einsum's order (update_steps.
    # _completed_data_moments). Not bitwise identical; default "exact".
    _cme = kwargs.get("completed_moments_einsum", "exact")
    if _cme not in ("exact", "two_stage"):
        raise ValueError(f"completed_moments_einsum must be 'exact' or 'two_stage', got {_cme!r}")
    if _cme != "exact":
        em_kwargs["completed_moments_einsum"] = _cme

    # EXPERIMENTAL, opt-in EM acceleration (cfusn/squarem.py). None (default)
    # runs the plain EM loop below, unchanged.
    accel = _sq.resolve(kwargs)
    squarem_stats = None
    if accel == "squarem":
        _sq.check_supported(mv, latent_q if mv else None, separation_active,
                            dim_weighted_active, wdiv, tied)

    # Set when the EM loop stopped on a real (non-plateau) overshoot and rolled
    # back to the previous iterate; surfaced in the result dict so a rolled-back
    # fit is visibly different from one that converged normally.
    overshoot_stopped = None

    # Run statistics (diagnostics only; nothing below reads them back):
    # number of em_iteration calls, why the loop stopped, wall time of the EM
    # phase, and the objective at OBJECTIVE_CHECKPOINTS iterations.
    n_em_iters = 0
    stop_reason = "cap"
    objective_checkpoints = {}
    _em_t0 = _time.perf_counter()

    def _run_stats():
        return dict(
            n_em_iters=n_em_iters,
            stop_reason=stop_reason,
            em_seconds=_time.perf_counter() - _em_t0,
            objective_checkpoints=dict(objective_checkpoints),
        )

    cat_probs = None if cat is None else cat["probs"]

    def _hist(params, weights, probs):
        entry = dict(component_params=params, weights=weights)
        if cat is not None:
            entry["cat_probs"] = probs
        return entry

    history = [_hist(initial_params, W, cat_probs)]
    # Initial likelihood: no em_iteration has run yet so we must evaluate explicitly.
    # Pass sample_weights so the initial LL is on the same (weighted) objective
    # the M-step will optimise — preserves monotonicity under β>0.
    likelihoods = np.array([
        get_likelihood(
            observations, sample_indicators, initial_params, W,
            multivariate=mv, sample_weights=monitor_weights,
            extra_log_pdfs=_cat_extra(cat_probs),
        ) / len(sample_indicators)
    ])

    # Penalised objective: when the Gamma ridge is active the M-step maximises
    # (log L + log p(Gamma)), not log L alone, so BOTH the decrease check and the
    # convergence test below must run against this series or they will see
    # spurious decreases in a fit that is improving correctly. With the ridge
    # disabled gamma_log_prior_total returns 0.0, so `objectives` is elementwise
    # equal to `likelihoods` and behaviour is bit-identical. With categorical
    # dims the categorical M-step is MAP under a Dirichlet prior, so its
    # log-prior joins the penalty for the same reason.
    def _penalty(params, probs=None, weights=None):
        pen = gamma_log_prior_total(params, observations, multivariate=mv) / len(sample_indicators)
        if cat is not None:
            pen = pen + _cat.cat_log_prior(probs, cat["alpha"]) / len(sample_indicators)
        if wdiv is not None:
            pen = pen + wdiv["lambda"] * _wdiv.divergence(weights, wdiv["pairs"])
        return pen

    objectives = np.array([likelihoods[0] + _penalty(initial_params, cat_probs, W)])

    # ---- First EM iteration ----
    # em_iteration now also returns the per-sample log_pdf cache computed on
    # the *updated* params; we feed it back as cached_log_pdfs to the next
    # iteration's E-step (whose current_params == this iteration's
    # updated_params), eliminating one full density pass per iteration.
    try:
        _res = em_iteration(
            observations, sample_indicators, initial_params, W,
            constrained, xlims, multivariate=mv, iterNum=0,
            return_log_pdfs=True, **em_kwargs, **_cat_kw(cat_probs),
        )
        if cat is not None:
            updated_component_params, updated_weights, ll, cached_log_pdfs, cat_probs = _res
        else:
            updated_component_params, updated_weights, ll, cached_log_pdfs = _res
        n_em_iters = 1
    except ZeroDivisionError as e:
        if kwargs.get("raise_on_error", True):
            raise
        print(f"[FIRST EM ITER FAILED] ZeroDivisionError: {e}")
        stop_reason = "failed"
        out = dict(
            component_params=initial_params, weights=W,
            likelihoods=[*likelihoods, -np.inf],
            kmeans=kmeans, xlims=xlims, times_submerged=[],
            **_run_stats(),
        )
        if cat is not None:
            out.update(cat_probs=cat_probs, cat_spec=cat_spec.to_dict(), cat_alpha=cat["alpha"])
        return out

    if dim_weighted_active:
        # em_iteration's own `ll` was computed against em_kwargs["sample_weights"]
        # (the TRUE M-step weight) -- recompute against monitor_weights instead,
        # so the EM loop's bookkeeping below tracks the dim-weighted proxy
        # objective, not a quantity the M-step has no obligation to increase.
        ll = get_likelihood(
            observations, sample_indicators, updated_component_params, updated_weights,
            multivariate=mv, sample_weights=monitor_weights,
        ) / len(sample_indicators)
    likelihoods = np.append(likelihoods, ll)
    objectives = np.append(objectives, ll + _penalty(updated_component_params, cat_probs, updated_weights))
    if n_em_iters in OBJECTIVE_CHECKPOINTS:
        objective_checkpoints[n_em_iters] = float(objectives[-1])

    # Best-iterate tracking. EM is monotone in `objectives`, so for a healthy
    # fit the best iterate IS the last one and this is a no-op. It matters on
    # the exit paths where that does not hold: a sub-PLATEAU_REL_TOL decrease
    # falls through the decrease check without reverting, and the fit then
    # stops on the early-stopping test right below it (same 1e-8 threshold, on
    # |delta|), so without this we would return an iterate known to be worse
    # than one we already had. Cheap insurance that the returned parameters are
    # the best ones the fit ever reached, whichever exit it takes.
    best_obj = objectives[-1]
    best_state = (updated_component_params, updated_weights, len(objectives), cat_probs)

    if verbose:
        q_label = f" (CFUSN q={latent_q})" if mv and latent_q > 1 else ""
        pbar = tqdm(total=MAX_EM_ITERS, leave=False, desc=f"EM Iteration{q_label}")

    try:
        underwater_time = 0
        times_submerged = []
        if not constrained and check_submerged_duration:
            is_underwater = constraints.multicomponent_density_constraint_violated(
                updated_component_params, xlims, multivariate=mv, mode="line",
            )
            if is_underwater:
                underwater_time += 1

        _plain_iters = MAX_EM_ITERS
        if accel == "squarem":
            # SQUAREM replaces the plain loop below (which then runs zero
            # iterations); same budget of em_iteration calls, same stop rules
            # on consecutive EM steps, same best-iterate return afterwards.
            _plain_iters = 0
            _sq_iter = [n_em_iters]
            _fl = em_kwargs.get("_fit_layout")

            def _sq_F(theta, cache):
                _sq_iter[0] += 1
                _r = em_iteration(
                    observations, sample_indicators, theta[0], theta[1],
                    constrained, xlims, multivariate=mv, iterNum=_sq_iter[0],
                    cached_log_pdfs=cache, return_log_pdfs=True,
                    **em_kwargs, **_cat_kw(theta[2]),
                )
                if cat is not None:
                    _p, _w, _ll, _c, _pr = _r
                else:
                    (_p, _w, _ll, _c), _pr = _r, None
                if not mv:
                    # as the plain univariate loop: scale clamp, then no cache
                    _p = [(a, loc, max(scale, MIN_SCALE)) if scale < MIN_SCALE else (a, loc, scale)
                          for a, loc, scale in _p]
                    _c = None
                return (_p, _w, _pr), _ll, _c

            def _sq_objective(theta, ll):
                return ll + _penalty(theta[0], theta[2], theta[1])

            def _sq_density(theta):
                if not mv:
                    return None, get_likelihood(
                        observations, sample_indicators, theta[0], theta[1],
                        multivariate=False, sample_weights=monitor_weights,
                    ) / len(sample_indicators)
                return log_pdf_cache_and_ll(
                    observations, sample_indicators, theta[0], theta[1],
                    sample_weights=em_kwargs.get("sample_weights"),
                    extra_log_pdfs=_cat_extra(theta[2]),
                    sample_layouts=None if _fl is None else _fl.samples,
                )

            def _sq_record(theta, ll, obj):
                nonlocal likelihoods, objectives, best_obj, best_state, n_em_iters
                history.append(_hist(*theta))
                n_em_iters += 1
                likelihoods = np.append(likelihoods, ll)
                objectives = np.append(objectives, obj)
                if n_em_iters in OBJECTIVE_CHECKPOINTS:
                    objective_checkpoints[n_em_iters] = float(obj)
                if obj > best_obj:
                    best_obj = obj
                    best_state = (theta[0], theta[1], len(objectives), theta[2])

            def _sq_count_only():
                nonlocal n_em_iters
                n_em_iters += 1

            # Same history alignment as the plain loop (history[k] holds the
            # iterate whose likelihood is likelihoods[k]).
            history.append(_hist(updated_component_params, updated_weights, cat_probs))
            _theta_fin, stop_reason, squarem_stats = _sq.run(
                (updated_component_params, updated_weights, cat_probs), cached_log_pdfs,
                objectives[-1], _sq_F, _sq_objective, _sq_density, _sq_record, _sq_count_only,
                budget_left=lambda: MAX_EM_ITERS + 1 - n_em_iters,
                guard_stats=guard_stats, plateau_rel_tol=PLATEAU_REL_TOL,
                overshoot_rel_tol=OVERSHOOT_REL_TOL, catastrophic_rel_tol=CATASTROPHIC_REL_TOL,
                early_stopping=kwargs.get("early_stopping", True),
                warmup_rel_tol=float(kwargs.get("squarem_warmup_rel_tol", _sq.DEFAULT_WARMUP_REL_TOL)),
                step_max_cap=float(kwargs.get("squarem_step_max", np.inf)),
                packer=_sq.Packer if mv else _sq.UnivariatePacker,
                guard_check=mv,
                valid=(None if mv or not constrained else
                       lambda th: not constraints.multicomponent_density_constraint_violated(
                           th[0], xlims, multivariate=False)),
            )
            updated_component_params, updated_weights, cat_probs = _theta_fin
            if stop_reason == "overshoot":
                overshoot_stopped = (n_em_iters, float("nan"), float("nan"))

        for it in range(_plain_iters):
            history.append(_hist(updated_component_params, updated_weights, cat_probs))
            if np.isnan(likelihoods).any():
                raise ValueError("NaN in likelihoods")
            if np.isnan(updated_weights).any():
                raise ValueError(f"NaN in weights at iteration {it}")

            # em_iteration returns (params, weights, ll, log_pdfs_cache) — no
            # separate get_likelihood needed. The cache is the log_pdfs on the
            # *just-updated* params, which is exactly what next iter's E-step
            # needs (its current_params == this iter's updated_params).
            _res = em_iteration(
                observations, sample_indicators,
                updated_component_params, updated_weights,
                constrained, xlims, multivariate=mv, iterNum=it + 1,
                cached_log_pdfs=cached_log_pdfs,
                return_log_pdfs=True, **em_kwargs, **_cat_kw(cat_probs),
            )
            if cat is not None:
                updated_component_params, updated_weights, ll, cached_log_pdfs, cat_probs = _res
            else:
                updated_component_params, updated_weights, ll, cached_log_pdfs = _res
            n_em_iters += 1

            if dim_weighted_active:
                # See the first-iteration block above for why this
                # recomputation is needed under dim_weights.
                ll = get_likelihood(
                    observations, sample_indicators, updated_component_params, updated_weights,
                    multivariate=mv, sample_weights=monitor_weights,
                ) / len(sample_indicators)

            if not mv:
                for i, (a, loc, scale) in enumerate(updated_component_params):
                    if scale < MIN_SCALE:
                        updated_component_params[i] = (a, loc, max(scale, MIN_SCALE))
                # Univariate: scale clamp invalidates log-pdf cache for that comp
                cached_log_pdfs = None

            if not constrained and check_submerged_duration:
                violated = constraints.multicomponent_density_constraint_violated(
                    updated_component_params, xlims, multivariate=mv
                )
                if is_underwater and violated:
                    underwater_time += 1
                elif is_underwater and not violated:
                    is_underwater = False
                    times_submerged.append(underwater_time)
                    underwater_time = 0
                elif not is_underwater and violated:
                    is_underwater = True
                    underwater_time += 1

            likelihoods = np.append(likelihoods, ll)
            objectives = np.append(objectives, ll + _penalty(updated_component_params, cat_probs, updated_weights))
            if n_em_iters in OBJECTIVE_CHECKPOINTS:
                objective_checkpoints[n_em_iters] = float(objectives[-1])

            if objectives[-1] > best_obj:
                best_obj = objectives[-1]
                best_state = (updated_component_params, updated_weights,
                              len(objectives), cat_probs)

            # Separation (tempering + repulsion) deliberately trades likelihood
            # for non-overlap, so the penalised objective is not EM-monotone in
            # the raw LL. Skip the decrease check for separation fits and accept
            # the decrease; convergence is governed by the LL plateau after the
            # annealing schedule completes (see sep_min_iters guard below).
            #
            # dim_weights gets the same treatment, for a different reason:
            # under dim_weights, Delta's M-step maximises a per-dimension-
            # reweighted pseudo-Q while mu/Gamma still maximise the TRUE Q --
            # confirmed directly (not just a monitoring-mismatch artifact:
            # even the matched monitor_weights-weighted objective genuinely
            # rises then falls iteration-to-iteration on real data) -- so the
            # three M-step pieces no longer jointly ascend one consistent
            # objective and EM's monotonicity guarantee does not hold. Without
            # this, a dim-weighted fit reverted-and-stopped after as few as
            # 2-8 iterations on its very first non-monotone step (observed on
            # both synthetic and real TP53 data), discarding the entire
            # restart budget. best_state/best_obj tracking above (already
            # keyed off the matched weighted `objectives` series) is the
            # safety net here, exactly as it already is for separation fits.
            # (dim_weighted_active, defined earlier, is already False for a
            # force_gaussian restart -- see its definition for why.)
            if it > 0 and objectives[-1] < objectives[-2] and not separation_active \
                    and not dim_weighted_active:
                decrease = objectives[-2] - objectives[-1]
                # A decrease here is one of two very different things, and the
                # magnitude relative to the LL separates them cleanly:
                #
                #   < PLATEAU_REL_TOL   floating-point noise on a converged
                #                       plateau -- ignore and keep iterating
                #                       (the original 1e-13 absolute threshold
                #                       fired on every such iteration).
                #   < OVERSHOOT_REL_TOL a real but tiny backward step, seen on
                #                       weakly-identified multivariate fits
                #                       that have already converged (measured:
                #                       5e-7 @ iter 113, 6e-7 @ iter 275, on
                #                       LL ~ -7). Failing the whole fit here
                #                       discarded perfectly good converged
                #                       parameters, which is the common case on
                #                       low-separation real data. Treat it as
                #                       convergence: revert to the last good
                #                       iterate and stop.
                #   >= OVERSHOOT_REL_TOL genuine M-step overshoot (measured:
                #                       3.4e-3 @ iter 4, 2.0e-4 @ iter 20).
                #                       Also revert-and-stop, but flagged --
                #                       see the branch below for why.
                #   >= CATASTROPHIC_REL_TOL parameter divergence; the iterate is
                #                       presumed corrupt, so fail the fit and
                #                       let the caller retry with another seed.
                rel_decrease = decrease / max(abs(objectives[-2]), 1e-300)
                if rel_decrease >= OVERSHOOT_REL_TOL:
                    # A decrease this large is a real M-step overshoot, but that
                    # does NOT make the fit worthless: history[-1] was reached by
                    # a monotone sequence and holds the best objective seen, so
                    # raising here threw away every iteration of it. Measured on
                    # a real production run: of 40 discarded restarts, 16 (40%)
                    # died after 1000+ iterations and 6 past iteration 5000 --
                    # essentially converged fits rejected for one bad final step,
                    # then handed -inf so best-of-num_fits could never select
                    # them. With num_fits=3 that silently drops a third of the
                    # restart budget.
                    #
                    # So keep the last good iterate unless the blow-up is severe
                    # enough that it is likely corrupt too (same run: early
                    # failures reached decreases of 2.04e+06, which is parameter
                    # divergence rather than a step-size problem). Only those
                    # still fail the fit.
                    if rel_decrease >= CATASTROPHIC_REL_TOL:
                        raise ValueError(
                            f"Iteration {it}: Likelihood decreased by {decrease:.2e}"
                        )
                    overshoot_stopped = (it, float(decrease), float(rel_decrease))
                if rel_decrease > PLATEAU_REL_TOL:
                    stop_reason = "overshoot" if overshoot_stopped is not None else "revert"
                    # history[-1] was appended at the top of this iteration and
                    # holds the params whose LL is likelihoods[-2] -- i.e. the
                    # better of the two iterates.
                    updated_component_params = history[-1]["component_params"]
                    updated_weights = history[-1]["weights"]
                    if cat is not None:
                        cat_probs = history[-1]["cat_probs"]
                    likelihoods = likelihoods[:-1]
                    objectives = objectives[:-1]
                    break

            if verbose:
                pbar.set_postfix({"likelihood": f"{likelihoods[-1]:.6f}"})
                pbar.update(1)

            # Don't converge before the tempering schedule has finished annealing
            # — early LL plateaus during warmup would stop the fit before
            # separation pressure is applied.
            allow_early_stop = not (separation_active and it < sep_min_iters)
            if kwargs.get("early_stopping", True) and it >= 1 and allow_early_stop:
                # Suppress invalid-subtract warning when both LLs are -inf
                # (NaN propagates harmlessly: NaN < 1e-8 → False, no break;
                # the np.isnan(likelihoods).any() guard above will trip on
                # the next iter and surface the real failure).
                with np.errstate(invalid='ignore'):
                    rel_change = (
                        np.abs(objectives[-1] - objectives[-2])
                        / abs(objectives[-2])
                    )
                if rel_change < 1e-8:
                    stop_reason = "converged"
                    break

        # Return the best iterate rather than the last. These agree for a
        # monotone fit; they differ when the loop exited on a small decrease
        # (see best_state's definition above), and there the last iterate is
        # strictly worse than one we already computed. Truncate the LL/objective
        # series to match so the reported likelihood describes the parameters
        # actually returned.
        if best_state is not None and objectives[-1] < best_obj:
            updated_component_params, updated_weights, best_len, cat_probs = best_state
            likelihoods = likelihoods[:best_len]
            objectives = objectives[:best_len]

        if row_balance is not None:
            # Row balance shapes the components only: with them fixed,
            # re-estimate the mixing weights by unweighted EM on the real rows
            # (a concave problem in W), so the composites reflect true counts.
            W_bal = updated_weights
            for row_balance_w_iters in range(1, 20001):
                W_new = get_sample_weights(
                    observations, sample_indicators, updated_component_params, updated_weights,
                    multivariate=mv, extra_log_pdfs=_cat_extra(cat_probs),
                )
                done = np.max(np.abs(W_new - updated_weights)) < 1e-10
                updated_weights = W_new
                if done:
                    break
            row_balance_w_shift = float(np.max(np.abs(updated_weights - W_bal)))

        if not constrained and check_submerged_duration:
            violated = constraints.multicomponent_density_constraint_violated(
                updated_component_params, xlims, multivariate=mv, mode="line",
            )
            if is_underwater and not violated:
                times_submerged.append(underwater_time)

        history.append(_hist(updated_component_params, updated_weights, cat_probs))
        if verbose:
            pbar.close()
        # The final density-ratio check applies only to the retained univariate
        # constraint; multivariate separation does not use a density constraint.
        if constrained and not separation_active and \
                constraints.multicomponent_density_constraint_violated(
                    updated_component_params, xlims, multivariate=mv,
                ):
            raise ValueError("Final parameters violate density constraint")

    except (ValueError, ZeroDivisionError) as e:
        if kwargs.get("raise_on_error", True):
            raise
        import traceback
        warnings.warn(f"Failed fit: {e}\n{traceback.format_exc()}")
        stop_reason = "failed"
        out = dict(
            component_params=updated_component_params,
            weights=updated_weights,
            likelihoods=[*likelihoods, -np.inf],
            kmeans=kmeans, xlims=xlims, times_submerged=[],
            **_run_stats(),
        )
        if cat is not None:
            out.update(cat_probs=cat_probs, cat_spec=cat_spec.to_dict(), cat_alpha=cat["alpha"])
        return out

    if overshoot_stopped is not None:
        _it, _dec, _rel = overshoot_stopped
        warnings.warn(
            f"EM stopped on a likelihood overshoot at iteration {_it} "
            f"(decrease {_dec:.2e}, relative {_rel:.2e}); reverted to the "
            f"previous iterate. The fit is usable but did not converge "
            f"normally."
        )

    out = dict(
        component_params=updated_component_params,
        weights=updated_weights,
        likelihoods=likelihoods,
        overshoot_stopped=overshoot_stopped,
        guard_stats=dict(guard_stats),
        history=history,
        kmeans=kmeans,
        xlims=xlims,
        times_submerged=times_submerged,
        initial_params=initial_params,
        latent_q=latent_q,
        final_objective=float(objectives[-1]),
        **_run_stats(),
    )
    if accel is not None:
        out.update(em_accelerator=accel, squarem_stats=squarem_stats)
    if cat is not None:
        out.update(cat_probs=cat_probs, cat_spec=cat_spec.to_dict(), cat_alpha=cat["alpha"])
    if row_balance is not None:
        # recorded so scoring can confirm the balance was applied
        out.update(row_balance=dict(n_focus=int((row_balance > 1).sum()),
                                    factor=float(row_balance.max()),
                                    w_refit_iters=int(row_balance_w_iters),
                                    w_refit_max_shift=row_balance_w_shift))
    if wdiv is not None:
        # The penalised series the EM is monotone in (likelihoods alone need
        # not be), and the resolved spec, for diagnostics.
        out.update(objectives=objectives, weight_divergence=dict(wdiv),
                   weight_divergence_R=_wdiv.divergence(updated_weights, wdiv["pairs"]))
    return out


def _init_component_from_class(observations, sample_indicators, target_sample_idx,
                                latent_q, rng, old_params=None, old_weights=None,
                                residual_frac=0.4, multivariate=True):
    """Method-of-moments init for ONE new multivariate/CFUSN component,
    seeded from `target_sample_idx`'s (e.g. P/LP) own RESIDUAL data -- the
    subset of its observations the existing (frozen) fit explains worst --
    not from its raw class mean.

    Why residual, not raw mean: tried seeding from the plain class mean
    first and smoke-tested it on synthetic data with a known minority
    subpopulation (90 points from one cluster + 30 from a separate,
    displaced one, both labeled the same class). The raw mean is dominated
    by whatever majority subcluster the existing components ALREADY fit
    well, so the new component just rediscovers that majority and never
    reaches the actual gap -- confirmed directly (new component's fitted
    mean landed on the majority cluster, not the held-out minority one).
    Seeding from the worst-explained residual_frac (lowest total mixture
    log-density under the existing fit, via density_utils.log_joint_
    densities/logsumexp) fixes this: the new component starts where the
    existing fit is actually failing, which is the entire point of adding
    one.

    If `old_params`/`old_weights` are not given (e.g. direct unit-testing
    of this helper in isolation), falls back to the raw-class-mean
    behaviour over the whole class.

    Returns (mu, Delta, Gamma) in alternate form -- component_params for
    multivariate/CFUSN fits are stored natively in this form (see
    _em_update_multivariate/_em_update_cfusn's own `updated[c] = (mu_cand,
    Delta_cand, Gamma_cand)`), no canonical-form conversion needed.

    Thin wrapper around _init_component_from_mask (the sample-class mask is
    the only thing specific to this caller); kept as its own name since
    add_component_to_fit's target_sample_idx callers already use it.
    """
    mask = sample_indicators[:, target_sample_idx].astype(bool)
    return _init_component_from_mask(
        observations, sample_indicators, mask, latent_q, rng,
        old_params=old_params, old_weights=old_weights,
        residual_frac=residual_frac, multivariate=multivariate,
    )


def _init_component_from_mask(observations, sample_indicators, mask, latent_q, rng,
                              old_params=None, old_weights=None,
                              residual_frac=0.4, multivariate=True, min_rows=None):
    """Method-of-moments init for ONE new component, seeded from an
    arbitrary row mask's worst-explained residual (see
    _init_component_from_class's docstring for the residual-vs-raw-mean
    rationale -- identical here, just generalized off a boolean row mask
    instead of one sample-class column). Used both by
    _init_component_from_class (mask = one sample class) and directly by
    add_component_to_fit's target_mask path (e.g. "rows where a sparse
    dimension is observed", which can span multiple sample classes).

    When the mask spans multiple sample classes, residual-scoring uses
    EACH row's OWN originating class's mixing weights (not a single shared
    weight vector) -- log_joint_densities takes one weight vector per call,
    so this scores each class's masked rows separately against its own
    `old_weights` row and reassembles the per-row log-mixture-density in
    the mask's original order before ranking by residual.

    ``min_rows`` (EXPERIMENTAL, opt-in) overrides the default
    ``max(10, p + 2)`` minimum for very small targets (e.g. a 4-variant
    sample). Below p + 2 rows the masked covariance is rank-deficient, so it
    is shrunk toward the pooled covariance of all rows,
    (n * cov_mask + (p + 2) * cov_pool) / (n + p + 2). With ``min_rows=None``
    (default) behaviour is unchanged.
    """
    mask = np.asarray(mask, dtype=bool)
    observations = np.asarray(observations)
    Xc = observations[mask]
    keep = ~np.all(np.isnan(Xc), axis=1)
    Xc = Xc[keep]
    p = Xc.shape[1]
    need = max(10, p + 2) if min_rows is None else max(int(min_rows), 2)
    if len(Xc) < need:
        raise ValueError(
            f"add_component_to_fit: target mask has only {len(Xc)} usable "
            f"observations (need at least {need})"
        )
    # Two-level fallback per-dimension mean, used below only for a dimension
    # that ends up entirely missing within the narrower worst-explained
    # residual subset (confirmed to happen in practice: a 59-row KawOligo
    # mask narrowed to a ~24-row residual subset with zero Kotler_RFS/
    # Funk_RFS coverage) -- first the FULL (pre-residual-narrowing) masked
    # population's mean; if a dimension has zero coverage even there (also
    # confirmed: KawOligo's full 59-row mask itself never co-occurs with
    # Funk_RFS/Kotler_RFS at all in this data), the GLOBAL (all-rows) mean.
    # Previously this left mu=NaN for such dims with no warning beyond a
    # "Mean of empty slice" RuntimeWarning, silently producing a NaN
    # component (confirmed: propagated all the way into a returned fit's
    # component_params). np.errstate suppresses the same expected warning
    # at each fallback level; if a dimension is NaN even at the global
    # level (would mean it has literally zero data anywhere, which
    # shouldn't happen for any dimension actually included in the fit),
    # that's caught by the isfinite check below rather than silently
    # propagating.
    with np.errstate(invalid="ignore"):
        full_mask_mean = np.nanmean(Xc, axis=0)
        global_mean = np.nanmean(observations, axis=0)
    full_mask_mean = np.where(np.isfinite(full_mask_mean), full_mask_mean, global_mean)

    if old_params is not None and old_weights is not None:
        from .density_utils import log_joint_densities
        from scipy.special import logsumexp
        old_weights = np.asarray(old_weights)
        # Row -> originating sample class, restricted to the kept (non-all-NaN) rows.
        row_sample = np.argmax(sample_indicators[mask][keep].astype(int), axis=1)
        log_mix = np.empty(len(Xc))
        for s in np.unique(row_sample):
            sel = row_sample == s
            lw = log_joint_densities(Xc[sel], old_params, old_weights[s], multivariate=multivariate)
            log_mix[sel] = logsumexp(lw, axis=0)
        n_residual = max(need, int(np.ceil(residual_frac * len(Xc))))
        n_residual = min(n_residual, len(Xc))
        worst_idx = np.argsort(log_mix)[:n_residual]
        Xc = Xc[worst_idx]

    with np.errstate(invalid="ignore"):
        mu = np.nanmean(Xc, axis=0)
    missing_dim = ~np.isfinite(mu)
    if missing_dim.any():
        mu = np.where(missing_dim, full_mask_mean, mu)
        if not np.isfinite(mu).all():
            raise ValueError(
                "add_component_to_fit: dimension(s) "
                f"{np.where(~np.isfinite(mu))[0].tolist()} have zero coverage "
                "across the ENTIRE target mask (not just its residual subset) "
                "-- cannot seed a new component's mean for them."
            )
    cov = np.zeros((p, p))
    for d1 in range(p):
        for d2 in range(d1, p):
            both = ~np.isnan(Xc[:, d1]) & ~np.isnan(Xc[:, d2])
            if both.sum() >= 2:
                cov[d1, d2] = np.cov(Xc[both, d1], Xc[both, d2])[0, 1]
            cov[d2, d1] = cov[d1, d2]
    if min_rows is not None and len(Xc) < p + 2:
        pool = observations[~np.all(np.isnan(observations), axis=1)]
        cov_pool = np.zeros((p, p))
        for d1 in range(p):
            for d2 in range(d1, p):
                both = ~np.isnan(pool[:, d1]) & ~np.isnan(pool[:, d2])
                if both.sum() >= 2:
                    cov_pool[d1, d2] = np.cov(pool[both, d1], pool[both, d2])[0, 1]
                cov_pool[d2, d1] = cov_pool[d1, d2]
        kappa = p + 2
        cov = (len(Xc) * cov + kappa * cov_pool) / (len(Xc) + kappa)
    cov += 1e-6 * np.eye(p)
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() < 1e-8:
        cov += (1e-8 - eigvals.min()) * np.eye(p)

    if latent_q == 1:
        Delta = rng.uniform(-0.1, 0.1, size=p) * np.sqrt(np.diag(cov))
        Gamma = cov - np.outer(Delta, Delta)
    else:
        Delta = rng.uniform(-0.1, 0.1, size=(p, latent_q)) * np.sqrt(np.diag(cov))[:, None]
        Gamma = cov - Delta @ Delta.T
    eigvals_G = np.linalg.eigvalsh(Gamma)
    if eigvals_G.min() < 1e-8:
        Gamma += (1e-8 - eigvals_G.min()) * np.eye(p)

    return mu, Delta, Gamma


def add_component_to_fit(
    observations, sample_indicators, fit_result, target_sample_idx=None,
    target_mask=None, constrained=False, multivariate=True, latent_q=2, **kwargs
):
    """Grow an already-converged fit by ONE new component, initialized from
    and primarily driven by a target subset of the data (a sample class,
    or an arbitrary row mask -- see ``target_sample_idx``/``target_mask``
    below), while every pre-existing component is FROZEN (held byte-
    identical) throughout -- see update_steps.py's `frozen_components`
    kwarg, added specifically for this use case.

    Rationale: a uniform reweighting scheme (sample_balance_beta/
    sample_weight_transform, or -- a newer instance of the same lesson --
    the experimental per-dimension dim_weights in compute_dim_weights)
    reweights the WHOLE EM objective and can degrade the fit's quality on
    the bulk/majority classes (or dimensions) to help a small one
    (confirmed on real data: log/ln-weighted predictor-mv fits showed flat
    marginal LR+ and density curves that didn't track the real per-class
    histograms; and, separately, dim_weights measurably WORSENED the
    overall fit on real TP53 data rather than helping its target sparse
    dimensions -- see the dim_weights experiments this function's
    target_mask generalization was added to compare against). Growing the
    fit instead -- keep the normal, unweighted fit's K components exactly
    as they converged, then add one new (K+1-th) component -- cannot
    degrade the existing classes'/dimensions' fit at all, since their
    parameters never change; it can only add explanatory power for
    whichever class/row-subset the new component ends up being responsible
    for.

    Mechanics: the new component is seeded via method-of-moments directly
    on the target subset's own observations (see _init_component_from_mask)
    and given a modest initial mixing weight on every sample class that
    contributes rows to the target subset (manually set below, not
    re-estimated from data, since there's no existing weight for a
    component that didn't exist before). The subsequent EM iterations use
    the STANDARD (unmodified) E-step -- responsibilities and per-class
    mixing weights are computed across all K+1 components for every class,
    not just the target one(s) -- so if other classes also end up
    assigning the new component real responsibility, the mixing-weight
    re-estimation naturally reflects that; only the new component's own
    M-step is live (via frozen_components), everything else is standard,
    already-validated EM machinery.

    Parameters
    ----------
    fit_result : dict
        A converged single_fit(...) return value (K components) -- reused
        as the K+1 fit's starting point. Not re-validated for convergence
        here; pass in whatever fit_result you trust.
    target_sample_idx : int, optional
        Sample-indicator column (e.g. the P/LP class) whose data seeds the
        new component's initialization and starting mixing weight. Mutually
        exclusive with ``target_mask``; exactly one must be given.
    target_mask : array-like of bool, optional
        Arbitrary row mask (e.g. "rows where a sparse dimension is
        observed") to seed the new component from instead of a single
        sample class -- can span multiple sample classes. Every sample
        class with at least one row in the mask gets an initial share on
        the new component (see below); classes with none get none, but
        this IS a hard constraint in practice: a zero mixing weight gives
        a -inf log-weight, so its posteriors and therefore its
        re-estimated weight stay exactly 0 (which is what makes a
        single-class target an exclusive component).
    min_rows : int, optional (EXPERIMENTAL)
        Overrides the default target-row minimum (see
        _init_component_from_mask) for very small targets.
    **kwargs : forwarded to single_fit (e.g. fit_seed, max_em_iters,
        num_fits-level concerns are the caller's responsibility -- this
        runs exactly one fit, not a multi-restart search).

    Returns the same dict shape as single_fit, now with K+1 components.
    """
    if (target_sample_idx is None) == (target_mask is None):
        raise ValueError("add_component_to_fit: pass exactly one of target_sample_idx, target_mask")

    old_params = list(fit_result["component_params"])
    old_weights = np.asarray(fit_result["weights"], dtype=float)
    K = len(old_params)
    S, K_check = old_weights.shape
    if K_check != K:
        raise ValueError(f"fit_result weights shape {old_weights.shape} inconsistent with {K} components")

    rng = kwargs.get("rng") or np.random.RandomState(kwargs.get("fit_seed"))
    min_rows = kwargs.pop("min_rows", None)

    if target_mask is None:
        mask = sample_indicators[:, target_sample_idx].astype(bool)
    else:
        mask = np.asarray(target_mask, dtype=bool)

    # Categorical dims (EXPERIMENTAL): the new component's continuous block is
    # seeded from the continuous columns only; its categorical probs from the
    # target mask's smoothed category frequencies, appended below the frozen
    # components' existing probs (which single_fit then keeps unchanged).
    seed_obs = observations
    cat_spec = kwargs.get("cat_spec")
    if cat_spec is not None:
        if not isinstance(cat_spec, _cat.CatSpec):
            cat_spec = _cat.CatSpec.from_dict(cat_spec)
        seed_obs, labels, _ = _cat.split_observations(observations, cat_spec)
        alpha = kwargs.get("cat_alpha") or fit_result.get("cat_alpha")
        if alpha is None:
            alpha = _cat.cat_alpha(labels, cat_spec,
                                   tau=kwargs.get("cat_tau", _cat.DEFAULT_TAU),
                                   lam=kwargs.get("cat_lambda", _cat.DEFAULT_LAMBDA),
                                   rows=_cat_pool_rows(sample_indicators, kwargs))
        alpha = [np.asarray(a, dtype=float) for a in alpha]
        new_pi = _cat.cat_probs_from_mask(labels, mask, alpha)
        kwargs["initial_cat_probs"] = [
            np.vstack([np.asarray(P, dtype=float), new_pi[c][None, :]])
            for c, P in enumerate(fit_result["cat_probs"])
        ]
        kwargs["cat_alpha"] = alpha

    new_component = _init_component_from_mask(
        seed_obs, sample_indicators, mask, latent_q, rng,
        old_params=old_params, old_weights=old_weights, multivariate=multivariate,
        min_rows=min_rows,
    )
    new_params = old_params + [new_component]

    # Expand weights from (S, K) to (S, K+1): every sample class with at
    # least one row in the target mask starts with a modest share on the
    # new component (taken proportionally from its existing K-column
    # weights, which are rescaled down so the row still sums to 1); every
    # other class starts at exactly 0 on the new component, and stays there:
    # a zero weight's -inf log-weight keeps its posteriors, and so its
    # re-estimated weight, at exactly 0. Single-class case (target_sample_idx)
    # reduces to exactly the original one-row behaviour.
    INITIAL_TARGET_SHARE = 0.3
    mask_rows_per_class = (sample_indicators.astype(bool) & mask[:, None]).sum(axis=0)
    qualifies = mask_rows_per_class > 0
    if not qualifies.any():
        raise ValueError("add_component_to_fit: target mask has no rows in any sample class")
    new_col = np.zeros((S, 1))
    new_col[qualifies, 0] = INITIAL_TARGET_SHARE
    expanded_weights = np.concatenate([old_weights, new_col], axis=1)
    expanded_weights[qualifies, :K] *= (1.0 - INITIAL_TARGET_SHARE)

    return single_fit(
        observations, sample_indicators, K + 1,
        constrained=constrained,
        init_method=None, init_constraint_adjustment=None,
        multivariate=multivariate,
        initial_params=new_params,
        initial_weights=expanded_weights,
        frozen_components=set(range(K)),
        latent_q=latent_q,
        rng=rng,
        **kwargs,
    )


def _ensure_cfusn_params(params, latent_q):
    """Ensure all Delta in params are (p, q) matrices.

    If Delta is a (p,) vector and latent_q > 1, expand to (p, q) by
    placing the vector in column 0 and filling the rest with zeros.
    """
    result = []
    for mu, Delta, Gamma in params:
        Delta = np.asarray(Delta, dtype=float)
        if Delta.ndim == 1 and latent_q > 1:
            p = len(Delta)
            Delta_mat = np.zeros((p, latent_q))
            Delta_mat[:, 0] = Delta
            Delta = Delta_mat
        elif Delta.ndim == 2 and Delta.shape[1] != latent_q:
            p = Delta.shape[0]
            Delta_new = np.zeros((p, latent_q))
            q_copy = min(Delta.shape[1], latent_q)
            Delta_new[:, :q_copy] = Delta[:, :q_copy]
            Delta = Delta_new
        result.append((np.asarray(mu), Delta, np.asarray(Gamma)))
    return result
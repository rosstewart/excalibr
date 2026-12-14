"""Zero multi-readout evidence in regions with no control support (adopted for
LABEL-seq 2026-12-14; meant to be shared with the ExCALIBR-MV paper pipeline).

A post-fit correction, applied to points that are already assigned. It does not
change any fit, likelihood ratio or threshold. Nothing calls it by default.

Support = expected controls. For a variant at x (observed readouts only, missing
ones marginalised), under one bootstrap fit with components k, P/LP weights w_P,
B/LB weights w_B, and posteriors r_k(x) under the mean of the first four sample
weights (P/LP, B/LB, population, synonymous):
    effP(x) = n_P * sum_k r_k(x) w_P,k        effB(x) = n_B * sum_k r_k(x) w_B,k
i.e. how many of the n_P P/LP (n_B B/LB) controls the fit expects at x's
components. The support is the median over the first ``n_fits`` fits.

"Beyond": per readout, the low side is abnormal if at least one P/LP lies below
the lowest B/LB, and the high side if at least one P/LP lies above the highest
B/LB. A variant is beyond if, on some observed readout, it lies past the B/LB
range on an abnormal side.

Rule:
  benign evidence (points < 0) with effB < 1                       -> 0
  pathogenic evidence (points > 0) with effP < 1 and not beyond    -> 0

Out-of-bag version (controls): effP/effB from the fits that held the control out
(their weights never saw its label), and the abnormal sides / B/LB range from
the other controls (leave one out). On the 11 LABEL-seq tier-1 models it gives
the same evidence as the in-sample rule (no control zeroed by either)."""
import numpy as np
from scipy.special import logsumexp

SAMPLE_ROWS = 4  # P/LP, B/LB, population, synonymous


def _component_log_pdfs(X, params):
    # categorical-aware (fit_utils/cfusn/categorical.py): for a plain params list
    # this is exactly the CFUSN log-pdf of each component
    from src.assay_calibration.fit_utils.cfusn import categorical as _cat
    from src.assay_calibration.fit_utils.cfusn.density_utils import _single_component_logpdf

    def sn(x, mu, Delta, Gamma):
        return np.atleast_1d(np.asarray(_single_component_logpdf(x, (mu, Delta, Gamma), multivariate=True), float))
    return np.vstack([np.atleast_1d(np.asarray(_cat.component_logpdf_full(X, params, c, sn), float))
                      for c in range(len(params))])


def expected_controls_per_fit(X, fits, n_plp, n_blb, p_row=0, b_row=1, mean_rows=None, ben=None):
    """(effP, effB), each (n_fits, N): expected P/LP and B/LB controls at each row
    of X under each fit. fits: iterable of (component_params, weights), weights
    (samples x K) with P/LP in row p_row and B/LB in row b_row. The posteriors use
    the mean weights of rows ``mean_rows`` (default the first SAMPLE_ROWS rows;
    ExCALIBR-MV passes its P/LP, B/LB, population and synonymous rows, so a
    fit without a synonymous sample never averages in its all-assayed row).
    ben: the benign reference as [(weight row, n controls)], overriding
    (b_row, n_blb): effB = sum_i n_i sum_k r_k(x) W[row_i, k], i.e. the expected
    controls of the samples the benign density is built from (Ross 2026-12-14:
    "use the benign reference, whether B/LB, synonymous or the average of the
    two"; ExCALIBR-MV passes its benign_method's samples)."""
    eP, eB = [], []
    for params, W in fits:
        W = np.asarray(W, float)
        lp = _component_log_pdfs(np.asarray(X, float), params)
        w0 = np.clip((W[:SAMPLE_ROWS] if mean_rows is None else W[list(mean_rows)]).mean(0), 1e-12, None)
        lr = np.log(w0)[:, None] + lp
        post = np.exp(lr - logsumexp(lr, axis=0, keepdims=True))
        eP.append(n_plp * (W[p_row][:, None] * post).sum(0))
        eB.append(sum(n * (W[r][:, None] * post).sum(0) for r, n in (ben or [(b_row, n_blb)])))
    return np.asarray(eP), np.asarray(eB)


def beyond_benign_range(X, label, keep=None, ben_mask=None):
    """Per row: past the benign range on an abnormal side of some observed readout.
    label: 1 P/LP, 0 B/LB, other values ignored; keep: rows to use (default all).
    ben_mask: the benign reference's rows (default the B/LB, label == 0; Ross
    2026-12-14: the range should be the benign reference's, i.e. B/LB,
    synonymous or both, whichever the likelihood ratio uses)."""
    X = np.asarray(X, float)
    label = np.asarray(label)
    keep = np.ones(len(X), bool) if keep is None else np.asarray(keep, bool)
    ben = (label == 0) if ben_mask is None else np.asarray(ben_mask, bool)
    B, P = X[ben & keep], X[(label == 1) & keep]
    if not len(B) or not len(P):  # no B/LB range or no P/LP: no abnormal side (e.g. a lone B/LB held out)
        return np.zeros(len(X), bool)
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        bmin, bmax = np.nanmin(B, 0), np.nanmax(B, 0)
        low, high = np.nansum(P < bmin, 0) > 0, np.nansum(P > bmax, 0) > 0
        return (((X < bmin) & low) | ((X > bmax) & high)).any(1)


def zero_unsupported(points, eff_plp, eff_blb, beyond):
    """The rule: points with benign evidence where effB < 1, and pathogenic
    evidence where effP < 1 and not beyond, set to 0 (NaN stays NaN)."""
    s = np.asarray(points, float).copy()
    with np.errstate(invalid="ignore"):
        s[(s < 0) & (np.asarray(eff_blb) < 1)] = 0
        s[(s > 0) & (np.asarray(eff_plp) < 1) & ~np.asarray(beyond, bool)] = 0
    return s


def support(X, label, fits, n_fits=50, beyond_cols=None, ben_mask=None, **rows):
    """In-sample support for every row: dict(eff_plp, eff_blb, beyond), effs the
    median over the first n_fits fits. rows: p_row / b_row / mean_rows, as
    expected_controls_per_fit. beyond_cols: the readout columns the beyond test
    uses (default all; ExCALIBR-MV leaves out categorical columns). ben_mask:
    the benign reference's rows for the beyond test (default the B/LB)."""
    label = np.asarray(label)
    fits = list(fits)[:n_fits]
    eP, eB = expected_controls_per_fit(X, fits, int((label == 1).sum()), int((label == 0).sum()), **rows)
    Xb = np.asarray(X, float) if beyond_cols is None else np.asarray(X, float)[:, beyond_cols]
    return dict(eff_plp=np.median(eP, 0), eff_blb=np.median(eB, 0), beyond=beyond_benign_range(Xb, label,
                                                                                               ben_mask=ben_mask),
                n_fits=len(fits))


def support_oob(X, label, fits, oob, beyond_cols=None, rows=None, ben_mask=None, **wrows):
    """Out-of-bag support: dict(rows, eff_plp, eff_blb, beyond, n_oob) for `rows`
    (default the controls; pass every fitted row for the all-variant version, as
    LABEL-seq does: any fitted row shapes the components). oob: (n_fits, N) bool,
    True where the row was held out of that fit (all fits are used, not only the
    first n). Rows with no out-of-bag fit get NaN effs (and are left unchanged by
    zero_unsupported). "Beyond" is leave-one-out for controls; other rows don't
    enter the B/LB range, so theirs is the in-sample one."""
    X = np.asarray(X, float)
    label = np.asarray(label)
    oob = np.asarray(oob, bool)
    rows = np.flatnonzero((label == 0) | (label == 1)) if rows is None else np.asarray(rows, int)
    eP, eB = expected_controls_per_fit(X[rows], list(fits), int((label == 1).sum()), int((label == 0).sum()),
                                       **wrows)
    o = oob[:, rows]
    n = o.sum(0)
    with np.errstate(invalid="ignore"):
        effP = np.where(n > 0, np.nanmedian(np.where(o, eP, np.nan), 0), np.nan) if n.any() else np.full(len(rows), np.nan)
        effB = np.where(n > 0, np.nanmedian(np.where(o, eB, np.nan), 0), np.nan) if n.any() else np.full(len(rows), np.nan)
    Xb = X if beyond_cols is None else X[:, beyond_cols]
    bey = beyond_benign_range(Xb, label, ben_mask=ben_mask)[rows]
    # leave one out for rows that set the range: P/LP and the benign reference's rows
    ref = (label == 1) | ((label == 0) if ben_mask is None else np.asarray(ben_mask, bool))
    for i in np.flatnonzero(ref[rows]):
        j = rows[i]
        bey[i] = beyond_benign_range(Xb, label, np.arange(len(X)) != j, ben_mask=ben_mask)[j]
    return dict(rows=rows, eff_plp=effP, eff_blb=effB, beyond=bey, n_oob=n)

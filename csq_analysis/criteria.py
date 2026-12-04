"""Pooling criteria per dataset from strata fits: per-consequence gamma_hat, delta-gamma, TV_D and benign-side TV.

For every bootstrap fit of one (fit label, dataset), with the dataset's production benign reference f_N (B/LB and/or
synonymous composites of the pooled arm, blended per the production benign_method):

    gamma_c   P(M=1 | Y=1) of the P/LP of consequence c (missense, PTV, ..., "all" = pooled P/LP), the production
              subtraction_grid estimator: subtraction when the benign reference has >= REF_MIN_N variants, else the
              min-ratio over a grid spanning the reference sample's scores (point_ranges.resolve_subtraction_grid).
              One reference and one estimator choice for every consequence, so delta-gamma compares like with like.
    d_gamma   gamma_missense - gamma_PTV (< 0: missense detected less often -> pooled benign evidence for P/LP
              missense; > 0: PTVs detected less often, e.g. dominant-negative readouts)
    tv_D      1/2 int |f_D,PTV - f_D,missense|, f_D,c unmixed from f_P,c with the same gamma_c (_unmix_density)
    tv_P      1/2 int |f_P,PTV - f_P,missense| (raw P/LP densities, no unmixing)
    tv_B      1/2 int |f_B/LB missense - f_N| (benign-side difference; CanVIG Rec 6 / Box 2D)

Empirical gamma-adjusted KS (raw scores, no shared components; the proposed pathogenic-side gate; report only):
    F_D,c = [ECDF(P/LP of c) - (1 - gamma_c) F_N] / gamma_c, clipped to [0, 1] and made monotone, F_N the ECDF of
              the production benign reference (mean of the B/LB and synonymous ECDFs for "avg"; gnomAD in PU mode
              or when B/LB and synonymous each have < KS_MIN_REF; column ks_ref),
              scores oriented so abnormal is low
    ks_mis_sev  max(F_D,missense - F_D,PTV): missense detected scores more abnormal than PTV (DN-like readouts)
    ks_ptv_sev  max(F_D,PTV - F_D,missense); ks_two = the larger
    ks_tail_*   the same on the P/LP below the benign reference's TAIL_Q quantile, plain ECDFs (no gamma: the normal
              class is ~absent there), a check on gamma-hat leakage into the detected CDFs
Point values use the bootstrap-median gammas on the full data; q05/q95 come from score bootstraps paired with each
fit's own gammas (gamma uncertainty propagated). Zero difference reads above 0 at small n (sampling noise floor).

Reported as bootstrap medians with 5/95% quantiles (descriptive only: the bootstrap interval undercovers, so flag
rules use the medians; thresholds are provisional until set in simulation).

    python -m csq_analysis.criteria run <fit_dir> --labels S1_m5_R20 [--workers 16] [--datasets ...] [--suffix _x]
writes <fit_dir>/criteria/<label><suffix>.csv (one row per dataset).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz  # np.trapz was removed in NumPy 2.4; trapezoid is identical
import pandas as pd

from csq_analysis import strata_uni as U

REF_MIN_N = 10
MIN_N = 5                    # P/LP of a consequence needed for its gamma_c
GRID_N = 2001
CONSEQUENCES = ("missense", "PTV", "synonymous", "splice", "intronic")
DG_FLAG, TV_FLAG = 0.1, 0.2  # provisional (set in simulation S-E)
KS_MIN_REF = 3               # benign-reference variants per ECDF (B/LB, synonymous)
KS_GRID_N = 2000
TAIL_Q = 0.05                # tail KS: P/LP below this quantile of the benign reference (abnormal side)


def _mix(x, params, w):
    from src.assay_calibration.fit_utils.cfusn.density_utils import joint_densities
    return joint_densities(np.asarray(x, float), params, np.asarray(w, float)).sum(axis=0)


def _comp(us, role):
    """(S,) stratum counts of the strata whose rows satisfy role(f) (all-or-nothing by construction)."""
    fit = us.fitted
    rep = us.rows[fit].groupby(us.stratum[fit]).head(1)
    st = us.stratum[fit][us.rows[fit].index.get_indexer(rep.index)]
    m = np.zeros(len(us.names))
    for f, c in zip(rep.to_dict("records"), st):
        if role(f):
            m[int(c)] = us.counts[int(c)]
    return m


def _is_plp(c):
    return lambda f: bool(f["plp"]) and not f["blb"] and (c == "all" or f["csq"] == c)


def _blb_mis(f):
    return bool(f["blb"]) and not f["plp"] and f["csq"] == "missense"


# ── empirical gamma-adjusted KS ──────────────────────────────────────────────────────────────────────────────────

def _ecdf(x, g):
    x = np.sort(np.asarray(x, float))
    return np.searchsorted(x, g, side="right") / len(x)


def _detected_cdf(xp, gam, fn, g):
    f = (_ecdf(xp, g) - (1 - gam) * fn) / gam
    return np.maximum.accumulate(np.clip(f, 0, 1))


def ks_grid(scores, n=KS_GRID_N):
    return np.linspace(np.percentile(scores, 0.5), np.percentile(scores, 99.5), n)


def detected_ks(xm, xp, refs, g_mis, g_ptv, grid):
    """(ks_mis_sev, ks_ptv_sev) of the gamma-adjusted detected CDFs (abnormal = low); NaN if not computable."""
    if not refs or len(xm) == 0 or len(xp) == 0 or not (np.isfinite(g_mis) and np.isfinite(g_ptv)):
        return np.nan, np.nan
    fn = np.mean([_ecdf(r, grid) for r in refs], axis=0)
    a = _detected_cdf(xm, float(np.clip(g_mis, 0.05, 1)), fn, grid)
    b = _detected_cdf(xp, float(np.clip(g_ptv, 0.05, 1)), fn, grid)
    return float(np.max(a - b)), float(np.max(b - a))


def tail_ks(xm, xp, refs, q=TAIL_Q, min_n=MIN_N):
    """(ks_mis_sev, ks_ptv_sev, n_mis, n_ptv) of plain ECDFs of the P/LP below the q quantile of the pooled benign
    reference (abnormal = low); NaN where a consequence has < min_n there."""
    if not refs:
        return np.nan, np.nan, 0, 0
    cut = np.quantile(np.concatenate(refs), q)
    tm, tp = xm[xm <= cut], xp[xp <= cut]
    if len(tm) < min_n or len(tp) < min_n:
        return np.nan, np.nan, len(tm), len(tp)
    g = np.unique(np.concatenate([tm, tp]))
    a, b = _ecdf(tm, g), _ecdf(tp, g)
    return float(np.max(a - b)), float(np.max(b - a)), len(tm), len(tp)


def ks_inputs(score, csq, plp, blb, syn, pop, bm, pu=False):
    """Oriented (abnormal = low) P/LP missense / PTV scores and benign-reference samples for the KS statistics."""
    xm, xp = score[plp & ~blb & (csq == "missense")], score[plp & ~blb & (csq == "PTV")]
    b, sy = score[blb & ~plp], score[syn & ~plp & ~blb]
    if pu:
        refs = [score[pop]]
    else:
        refs = {"benign": [b], "synonymous": [sy]}.get(bm, [b, sy])
    refs = [r for r in refs if len(r) >= KS_MIN_REF]
    ref = "gnomAD" if pu else bm
    if not refs and pop.sum() >= KS_MIN_REF:          # too few B/LB and synonymous: gnomAD, as the gamma anchor in PU
        refs, ref = [score[pop]], "gnomAD (fallback)"
    sign = 1.0
    allp = np.concatenate([xm, xp])
    if refs and len(allp) and np.median(allp) > np.median(np.concatenate(refs)):
        sign = -1.0
    return dict(xm=sign * xm, xp=sign * xp, refs=[sign * r for r in refs], sign=sign, ref=ref,
                grid=ks_grid(sign * score) if len(score) else None)


def ks_point(K, g_mis, g_ptv):
    a, b = detected_ks(K["xm"], K["xp"], K["refs"], g_mis, g_ptv, K["grid"])
    ta, tb, nm, npt = tail_ks(K["xm"], K["xp"], K["refs"])
    two = lambda u, v: float(np.nanmax([u, v])) if np.isfinite([u, v]).any() else np.nan  # noqa: E731
    return dict(ks_mis_sev=a, ks_ptv_sev=b, ks_two=two(a, b), ks_tail_mis_sev=ta, ks_tail_ptv_sev=tb,
                ks_tail_two=two(ta, tb), ks_tail_n_mis=nm, ks_tail_n_ptv=npt)


def ks_criteria(K, per, g_mis, g_ptv, seed=0):
    """Point KS at the median gammas plus 5/95% over score bootstraps, bootstrap b using fit b's own gammas."""
    r = dict(ks_point(K, g_mis, g_ptv), ks_ref=K["ref"])
    if not np.isfinite(r["ks_two"]) and not np.isfinite(r["ks_tail_two"]):
        return r
    rng = np.random.default_rng(seed)
    bs = []
    for f in per:
        Kb = dict(K, xm=rng.choice(K["xm"], len(K["xm"])), xp=rng.choice(K["xp"], len(K["xp"])),
                  refs=[rng.choice(x, len(x)) for x in K["refs"]])
        bs.append(ks_point(Kb, f.get("gamma_missense", np.nan), f.get("gamma_PTV", np.nan)))
    bs = pd.DataFrame(bs)
    for k in ("ks_mis_sev", "ks_ptv_sev", "ks_two", "ks_tail_two"):
        a = bs[k].to_numpy(float)
        a = a[np.isfinite(a)]
        r[f"{k}_q05"] = float(np.quantile(a, 0.05)) if len(a) else np.nan
        r[f"{k}_q95"] = float(np.quantile(a, 0.95)) if len(a) else np.nan
    return r


def setup(us, benign_method):
    """Everything per dataset that does not depend on the bootstrap fit."""
    from src.assay_calibration.fit_utils.point_ranges import resolve_subtraction_grid
    ss, _, roles = U.arm_scoreset(us, "pool")
    M = us.composition("pool")
    bi = roles.index(1) if 1 in roles else None
    si = roles.index(3) if 3 in roles else None
    gi = roles.index(2) if 2 in roles else None
    bm = benign_method
    if bm == "avg" and si is None:
        bm = "benign"
    if bm in ("avg", "benign") and bi is None and si is not None:
        bm = "synonymous"
    if bm == "synonymous" and si is None and bi is not None:
        bm = "benign"
    method, pts, n_ref = resolve_subtraction_grid(ss.scores, ss.sample_assignments, bm, bi, si, ref_min_n=REF_MIN_N)
    r = us.rows
    sc = r.score.to_numpy(float)
    fitted = us.fitted
    pop = sc[fitted & r["pop"].to_numpy()]
    cs = {}
    for c in ("all",) + CONSEQUENCES:
        sel = fitted & r.plp.to_numpy() & ~r.blb.to_numpy() & ((r.csq == c).to_numpy() if c != "all" else True)
        if sel.sum() >= MIN_N:
            cs[c] = dict(m=_comp(us, _is_plp(c)), scores=sc[sel], n=int(sel.sum()))
    mb = _comp(us, _blb_mis)
    pu = bi is None and si is None
    f = fitted & np.isfinite(sc)
    K = ks_inputs(sc[f], r.csq.to_numpy()[f], r.plp.to_numpy(bool)[f], r.blb.to_numpy(bool)[f],
                  r.syn.to_numpy(bool)[f], r["pop"].to_numpy(bool)[f], bm, pu)
    return dict(M=M, bi=1 if bi is not None else None, si=3 if si is not None else None, bm=bm, method=method,
                pu=pu, pts=pts, n_ref=n_ref, pop=pop, cs=cs, m_blb_mis=mb, n_blb_mis=int(mb.sum()), ks=K)


def inbag_scores(us, kw, K, seed, S):
    """{consequence: in-bag P/LP scores of bootstrap `seed`} (the training draws Fit.run used for that bootstrap,
    regenerated deterministically), so each bootstrap's gamma estimate sees its own resampled P/LP sample. Without
    it (one_fit's default) every bootstrap's mixture-proportion EM runs on the full-data P/LP scores and only the
    components vary, which makes the bootstrap interval of gamma / d_gamma far too narrow (2026-12-03)."""
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit
    ss = BasicScoreset(us.rows.score.to_numpy(float)[us.fitted], us.onehot, sample_names=list(us.names))
    fit_kw = {k: v for k, v in (kw or {}).items() if k != "force_gaussian"}
    job = Fit(ss).generate_fit_jobs([K], bootstrap=True, bootstrap_seed=int(seed), num_fits=1, master_seed=0,
                                    check_monotonic=True, **fit_kw)[0]
    x, a = np.asarray(job["train_observations"], float).ravel(), np.asarray(job["train_sample_assignments"], float)
    return {c: x[(a @ d["m"]) > 0] for c, d in S["cs"].items()}


def one_fit(fit, S, boot_scores=None):
    from src.assay_calibration.fit_utils.point_ranges import (_PATHOMECHANISM_MATCH_FRAC_FLOOR, _unmix_density,
                                                              apply_pathomechanism_correction,
                                                              resolve_pathomechanism_anchor)
    from src.assay_calibration.fit_utils.strata import compose_weights
    params = fit["component_params"]
    W = np.asarray(fit["weights"], float)
    lo, hi = fit["xlims"]
    grid = np.linspace(lo, hi, GRID_N)
    wc = compose_weights(W, S["M"])                     # rows P, B, g, s of the pooled arm
    # benign reference blend, or gnomAD in PU mode (no B/LB, no synonymous), as production anchors gamma
    w_N = np.asarray(resolve_pathomechanism_anchor([wc[0], wc[1], wc[2], wc[3]], S["bm"], S["bi"], S["si"], 2)[0], float)
    fN = _mix(grid, params, w_N)
    out, fD, fP = {}, {}, {}
    for c, d in S["cs"].items():
        wP = compose_weights(W, d["m"][None, :])[0]
        lab = S["pts"] if S["method"] == "boundary" else (boot_scores[c] if boot_scores and c in boot_scores
                                                           and len(boot_scores[c]) else d["scores"])
        try:
            _, g = apply_pathomechanism_correction(S["method"], np.asarray(lab, float), S["pop"], params, wP, w_N)
        except Exception:
            g = np.nan
        g = float(g) if g is not None and np.isfinite(g) else np.nan
        out[f"gamma_{c}"] = g
        p = _mix(grid, params, wP)
        fP[c] = p / _trapz(p, grid)
        if np.isfinite(g) and _PATHOMECHANISM_MATCH_FRAC_FLOOR <= g <= 1:
            f = np.clip(_unmix_density(p, 1 - g, fN) if g < 1 else p, 0, None)
            z = _trapz(f, grid)
            fD[c] = f / z if z > 0 else None
    tv = lambda a, b: 0.5 * float(_trapz(np.abs(a - b), grid)) if (a is not None and b is not None) else np.nan  # noqa: E731
    out["tv_D"] = tv(fD.get("PTV"), fD.get("missense"))
    out["tv_P"] = tv(fP.get("PTV"), fP.get("missense"))
    if S["n_blb_mis"] >= MIN_N:
        b = _mix(grid, params, compose_weights(W, S["m_blb_mis"][None, :])[0])
        out["tv_B"] = tv(b / _trapz(b, grid), fN / _trapz(fN, grid))
    else:
        out["tv_B"] = np.nan
    out["d_gamma"] = out.get("gamma_missense", np.nan) - out.get("gamma_PTV", np.nan)
    return out


def summarise(rows):
    df = pd.DataFrame(rows)
    r = {"n_boot": len(df)}
    for k in df.columns:
        a = df[k].to_numpy(float)
        a = a[np.isfinite(a)]
        r[f"{k}_med"] = float(np.median(a)) if len(a) else np.nan
        r[f"{k}_q05"] = float(np.quantile(a, 0.05)) if len(a) else np.nan
        r[f"{k}_q95"] = float(np.quantile(a, 0.95)) if len(a) else np.nan
    return r


def jeffreys(per, n, q=(0.05, 0.95), boot=None, draws=20000, seed=0):
    """OPT-IN (not used by any default path; Ross 2026-12-03: not a default without his approval). Jeffreys
    (Beta(1/2, 1/2)) treatment of gamma as a proportion of an effective count, for the boundary problem at gamma
    near 1 (a small P/LP sample with no undetected variants gives gamma-hat = 1 in every bootstrap, so the bootstrap
    interval collapses to [1, 1]).
        per   per-bootstrap one_fit dicts (in-bag, criteria.inbag_scores); n: {consequence: P/LP count}
        point gamma_c = (n gamma-hat + 1/2) / (n + 1), gamma-hat the bootstrap median; d_gamma from the shrunk gammas
        interval union of the bootstrap q-interval and the Jeffreys interval Beta(n g + 1/2, n (1 - g) + 1/2)
              (d_gamma: Monte Carlo difference of the two consequences' Jeffreys Betas, union with its bootstrap
              interval). n g is an effective count (overlap variants count fractionally): an approximation.
    Returns {<key>_jf_med, <key>_jf_q05, <key>_jf_q95} for gamma_missense, gamma_PTV, d_gamma."""
    df = pd.DataFrame(per)
    summ = {}
    for k in ("gamma_missense", "gamma_PTV", "d_gamma"):
        a = df[k].to_numpy(float) if k in df else np.array([])
        a = a[np.isfinite(a)]
        if len(a):
            summ[k] = (float(np.median(a)), *(float(v) for v in np.quantile(a, q)))
    return jeffreys_summary(summ, n, q, draws, seed)


def jeffreys_summary(summ, n, q=(0.05, 0.95), draws=20000, seed=0):
    """jeffreys() from bootstrap summaries only: summ = {gamma_missense / gamma_PTV / d_gamma: (median, lo, hi)} with
    lo / hi the bootstrap q-quantiles (e.g. the est_ib_* columns of a sim results row). OPT-IN, as jeffreys()."""
    from scipy.stats import beta
    rng = np.random.default_rng(seed)
    out, sims = {}, {}
    for c in ("missense", "PTV"):
        k, nn = f"gamma_{c}", n.get(c)
        s = summ.get(k)
        if s is None or not np.all(np.isfinite(s)) or not nn:
            continue
        g, lo_b, hi_b = s
        A, B = nn * g + 0.5, nn * (1 - g) + 0.5
        lo_j, hi_j = beta.ppf(q, A, B)
        out[f"{k}_jf_med"] = (nn * g + 0.5) / (nn + 1)
        out[f"{k}_jf_q05"], out[f"{k}_jf_q95"] = float(min(lo_b, lo_j)), float(max(hi_b, hi_j))
        sims[c] = beta.rvs(A, B, size=draws, random_state=rng)
    if len(sims) == 2:
        dj = np.quantile(sims["missense"] - sims["PTV"], q)
        s = summ.get("d_gamma")
        db = s[1:] if s is not None and np.all(np.isfinite(s)) else dj
        out["d_gamma_jf_med"] = out["gamma_missense_jf_med"] - out["gamma_PTV_jf_med"]
        out["d_gamma_jf_q05"], out["d_gamma_jf_q95"] = float(min(db[0], dj[0])), float(max(db[1], dj[1]))
    return out


def flags(r, dg=DG_FLAG, tv=TV_FLAG):
    """Provisional pooling flags on bootstrap medians (thresholds to be set in simulation)."""
    d, t = r.get("d_gamma_med", np.nan), r.get("tv_D_med", np.nan)
    return dict(flag_dgamma=bool(np.isfinite(d) and abs(d) > dg), flag_tvD=bool(np.isfinite(t) and t > tv),
                flag=bool((np.isfinite(d) and abs(d) > dg) or (np.isfinite(t) and t > tv)),
                testable=bool(np.isfinite(d) or np.isfinite(t)))


def dataset_criteria(fit_dir, lab, ds):
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    records, meta = load_fits(fit_dir, lab, ds)
    if not records:
        return dict(dataset=ds, label=lab, status="no fits")
    us, _ = layout(fit_dir, ds, FIT_CONFIGS[config_of(lab)], sub_of(lab))
    assert us.names == meta["names"], f"{ds}/{lab}: strata changed since the fits were made"
    st = production_settings(ds)
    S = setup(us, st["benign_method"])
    K = st["K"]
    per = [one_fit(rec[f"{K}c"]["fit"], S) for _, rec in sorted(records.items(), key=lambda kv: int(kv[0]))
           if rec and f"{K}c" in rec and "fit" in rec[f"{K}c"]]
    if not per:
        return dict(dataset=ds, label=lab, status="no fits")
    r = dict(dataset=ds, label=lab, status="ok", K=K, benign_method="PU (gnomAD anchor)" if S["pu"] else S["bm"],
             estimator=S["method"],
             ref_n=S["n_ref"] if np.isfinite(S["n_ref"]) else None, n_blb_mis=S["n_blb_mis"],
             **{f"n_plp_{c}": d["n"] for c, d in S["cs"].items()}, **summarise(per))
    import zlib
    r |= ks_criteria(S["ks"], per, r.get("gamma_missense_med", np.nan), r.get("gamma_PTV_med", np.nan),
                     seed=zlib.crc32(ds.encode()))
    return r | flags(r)


def run(fit_dir, labels, workers=16, datasets=None, suffix=""):
    from joblib import Parallel, delayed
    bundle = json.loads((Path(fit_dir) / "bundle.json").read_text())
    dss = datasets or bundle["datasets"]
    out = Path(fit_dir) / "criteria"
    out.mkdir(exist_ok=True)
    for lab in labels:
        mine = [d for d in dss if any((Path(fit_dir) / "fits" / lab).glob(f"{d}__*.json.gz"))]
        rows = Parallel(n_jobs=workers, verbose=2)(delayed(_safe)(fit_dir, lab, d) for d in mine)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{lab}{suffix}.csv", index=False)
        print(f"{lab}: {int((df.status == 'ok').sum())}/{len(df)} datasets -> {out / f'{lab}{suffix}.csv'}")


def _safe(fit_dir, lab, ds):
    try:
        return dataset_criteria(fit_dir, lab, ds)
    except Exception as e:
        return dict(dataset=ds, label=lab, status=f"error: {repr(e)[:300]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("fit_dir")
    r.add_argument("--labels", required=True)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--datasets", default=None)
    r.add_argument("--suffix", default="", help="output name suffix (keeps an existing criteria csv)")
    a = ap.parse_args()
    run(a.fit_dir, a.labels.split(","), a.workers, a.datasets.split(",") if a.datasets else None, a.suffix)


if __name__ == "__main__":
    main()

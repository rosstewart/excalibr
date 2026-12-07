"""Score-direction rules per calibration arm (Ross 2026-12-07): which end of the score range is pathogenic?

Production sets one direction per dataset from mean scores (visualize.py: flipped = mean P/LP score > mean benign-
reference score). Thresholds are then taken as the furthest score toward the pathogenic end reaching each point level
and extended to that end, so an arm whose LR+ curve runs the other way gets one evidence level across the whole range
(CBS Sun low PTV -8 on [0, inf]; TP53 Giacomelli WT Nutlin PTV +3 on [-1.69, inf]). Rules compared, per arm:

    mean   production rule on the arm's own samples (P/LP mean vs benign-reference mean, benign_method as production)
    comp   per bootstrap, the component with the highest P/LP : benign-reference weight ratio; pathogenic end = side of
           its skew-normal mean relative to the benign-reference mixture mean; majority over bootstraps (vote = share
           of bootstraps saying "high")
    lr     end (outer 2% of the score grid) where the median log LR+ is higher
    gate   on each side of the benign-reference mean score, is the maximum 5th-percentile LR+ >= 2, i.e. does the
           arm reliably say "pathogenic" anywhere on that side (the outer 2% alone is unreliable: density tails
           blow up there, e.g. DDX3X log LR +296)

    wgate  weight gate (no LR+; Ross 2026-12-07): per bootstrap, the P/LP weight in excess of the benign reference,
           max(0, w_P - w_B) per component (the subtraction estimator), summed over the components on each side of the
           component centre; a side passes if n_P x excess >= 1 (at least one P/LP variant's worth) in >= 95% of
           bootstraps. call_w = the call below with wgate in place of gate.

    call   comp side, if its vote >= 0.9 and the gate passes there; "two-sided" if the gate passes at both ends;
           "no signal" if at neither; "unstable" if the vote is < 0.9; "conflict" if the gate passes only at the
           side comp does not choose.

Sources: production ExCALIBR (standard model, pooled samples; PRECOMPUTED_FITS + the production lr_values curves) and
the strata review arms (pool_mp / mis_mp / ptv_mp, composed from final strata fits; curves from the fits themselves).

    python -m csq_analysis.direction production [--out <csv>]
    python -m csq_analysis.direction strata [--out <csv>] [--workers 12]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/data/ross/assay_calibration/consequence_paper/final/strata/metrics/direction")
F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
ARMS = ("pool_mp", "mis_mp", "ptv_mp")
FRAC = 0.02
VOTE = 0.9
GATE = float(np.log(2.0))       # conservative LR+ >= 2 (about the first pathogenic level), natural log


def _ends(x, y, frac=FRAC):
    """Mean of y over the outer `frac` of the (sorted) score grid x at the low and the high end."""
    o = np.argsort(x)
    y = np.asarray(y, float)[o]
    k = max(1, int(frac * len(y)))
    return float(np.nanmean(y[:k])), float(np.nanmean(y[-k:]))


def _benign_mean(means, bm):
    """Benign-reference mean score as production's flip detection (visualize.py ~L888)."""
    b, s = means.get("B"), means.get("s")
    if bm == "avg" and b is not None and s is not None:
        return (b + s) / 2
    if bm == "synonymous" and s is not None:
        return s
    if b is not None:
        return b
    if s is not None:
        return s
    return means.get("g")


def _benign_weights(w, bm):
    """Effective benign-reference weights (point_ranges.get_effective_benign_weights), w: {role: vector}."""
    b, s = w.get("B"), w.get("s")
    if bm == "avg" and b is not None and s is not None:
        return (b + s) / 2
    if bm == "synonymous" and s is not None:
        return s
    if b is not None:
        return b
    return s if s is not None else w.get("g")       # PU mode (no B/LB, no synonymous): population, as production


def comp_side(params, w, bm):
    """'high' / 'low': side of the top P/LP : benign weight-ratio component relative to the benign mixture mean."""
    from src.assay_calibration.fit_utils.point_ranges import _skewnorm_mean
    wp = np.asarray(w["P"], float)
    wb = _benign_weights(w, bm)
    if wb is None:
        return None, np.nan, np.nan, np.nan
    wb = np.asarray(wb, float)
    mu = np.array([_skewnorm_mean(p) for p in params])
    ratio = wp / np.maximum(wb, 1e-12)
    k = int(np.argmax(ratio))
    centre = float(np.sum(wb * mu) / np.sum(wb))
    ex = np.maximum(wp - wb, 0.0)      # P/LP weight in excess of the benign reference (subtraction estimator, per side)
    return ("high" if mu[k] > centre else "low"), float(ratio[k]), float(ex[mu < centre].sum()), float(ex[mu > centre].sum())


def rules(scores, fits, bm, x, p5, p50):
    """scores: {role: score array} of the arm's samples; fits: list of (component_params, {role: weights});
    x, p5, p50: score grid and 5th / 50th percentile log LR+ across bootstraps."""
    means = {r: float(np.mean(v)) for r, v in scores.items() if len(v)}
    bmean = _benign_mean(means, bm)
    mean_dir = None if bmean is None or "P" not in means else ("high" if means["P"] > bmean else "low")
    sides, ratios, ex_lo, ex_hi = [], [], [], []
    for params, w in fits:
        s, r, el, eh = comp_side(params, w, bm)
        if s is not None:
            sides.append(s)
            ratios.append(r)
            ex_lo.append(el)
            ex_hi.append(eh)
    vote = float(np.mean([s == "high" for s in sides])) if sides else np.nan
    comp = None if not sides else ("high" if vote >= 0.5 else "low")
    m_lo, m_hi = _ends(x, p50)
    g_lo, g_hi = _ends(x, p5)
    lr = None if not (np.isfinite(m_lo) and np.isfinite(m_hi)) or m_lo == m_hi else ("low" if m_lo > m_hi else "high")
    x = np.asarray(x, float)
    p5 = np.asarray(p5, float)
    c = bmean if bmean is not None and np.isfinite(bmean) else float(np.median(x))
    lo_m, hi_m = (x < c) & np.isfinite(p5), (x > c) & np.isfinite(p5)
    gx_lo = float(np.max(p5[lo_m])) if lo_m.any() else np.nan
    gx_hi = float(np.max(p5[hi_m])) if hi_m.any() else np.nan
    gate = {"low": bool(gx_lo > GATE), "high": bool(gx_hi > GATE)}
    if gate["low"] and gate["high"]:
        call = "two-sided"
    elif not (gate["low"] or gate["high"]):
        call = "no signal"
    elif comp is None or not np.isfinite(vote) or max(vote, 1 - vote) < VOTE:
        call = "unstable"
    elif gate[comp]:
        call = comp
    else:
        call = "conflict"
    # weight gate (Ross 2026-12-07: no LR+ in the gate): a side has signal if, in >= 95% of bootstraps, the P/LP weight
    # in excess of the benign reference on that side's components is worth at least one P/LP variant (n_P x excess >= 1)
    nP = len(scores.get("P", []))
    w_lo = float(np.percentile(np.asarray(ex_lo) * nP, 5)) if ex_lo else np.nan
    w_hi = float(np.percentile(np.asarray(ex_hi) * nP, 5)) if ex_hi else np.nan
    wg = {"low": bool(w_lo >= 1), "high": bool(w_hi >= 1)}
    if wg["low"] and wg["high"]:
        call_w = "two-sided"
    elif not (wg["low"] or wg["high"]):
        call_w = "no signal"
    elif comp is None or not np.isfinite(vote) or max(vote, 1 - vote) < VOTE:
        call_w = "unstable"
    elif wg[comp]:
        call_w = comp
    else:
        call_w = "conflict"
    return dict(n_P=len(scores.get("P", [])), mean_dir=mean_dir, comp_dir=comp, comp_vote_high=vote,
                comp_ratio_med=float(np.median(ratios)) if ratios else np.nan, n_boot=len(sides), lr_dir=lr,
                p50_low=m_lo, p50_high=m_hi, p5_low=g_lo, p5_high=g_hi, benign_centre=c,
                p5max_low=gx_lo, p5max_high=gx_hi, gate_low=gate["low"],
                gate_high=gate["high"], call=call,
                excess_low_med=float(np.median(ex_lo)) if ex_lo else np.nan,
                excess_high_med=float(np.median(ex_hi)) if ex_hi else np.nan,
                nexcess_low_p5=w_lo, nexcess_high_p5=w_hi, wgate_low=wg["low"], wgate_high=wg["high"], call_w=call_w,
                # alternatives (Ross 2026-12-07): any excess at all, in >= 95% / >= 50% of bootstraps
                frac_excess_low=float(np.mean(np.asarray(ex_lo) > 1e-6)) if ex_lo else np.nan,
                frac_excess_high=float(np.mean(np.asarray(ex_hi) > 1e-6)) if ex_hi else np.nan,
                excess_low_p5=float(np.percentile(ex_lo, 5)) if ex_lo else np.nan,
                excess_high_p5=float(np.percentile(ex_hi, 5)) if ex_hi else np.nan)


def _prod_one(ds, all_fits):
    from analysis.legacy_fits import load_scoreset_and_fits
    from analysis import config as acfg
    scoreset, summ, fits, sr, n_c, _, flipped = load_scoreset_and_fits(ds, precomputed_fits=acfg.PRECOMPUTED_FITS)
    cal = {}
    bm = summ.get("benign_method")
    if bm is None:
        import glob
        f = glob.glob(f"{acfg.OUTPUT_DIR}/{ds}/*_calibration.json")
        cal = json.load(open(f[0])) if f else {}
        bm = cal.get("benign_method", "avg")
    names = {"Pathogenic/Likely Pathogenic": "P", "Benign/Likely Benign": "B", "gnomAD": "g", "population": "g",
             "Synonymous": "s"}
    present = [(i, names[n]) for i, n in enumerate(scoreset.sample_names)
               if n in names and scoreset.sample_counts[i] > 0][:4]
    A = np.asarray(scoreset._sample_assignments, bool)
    sc = np.asarray(scoreset.scores, float)
    scores = {r: sc[A[:, i]] for i, r in present}
    if bm == "avg" and ("s" not in scores or "B" not in scores):
        bm = "benign" if "B" in scores else "synonymous"
    roles = [r for _, r in present]
    fl = []
    for f in fits:
        fit = f["fit"] if "fit" in f else f
        W = np.asarray(fit["weights"], float)
        if W.shape[0] != len(roles):
            continue
        fl.append((fit["component_params"], {r: W[j] for j, r in enumerate(roles)}))
    x = np.asarray(summ["score_range"], float)
    pct = np.asarray(summ["log_lr_pct"], float)          # production lr_values: 5 / 50 / 95% log LR+ per grid score
    out = rules(scores, fl, bm, x, pct[0], pct[1])
    prod = "high" if flipped else "low"
    return dict(dataset=ds, source="production", arm="pooled (standard)", n_c=n_c, benign_method=bm,
                production_dir=prod, **out)


def production(out=None):
    import logging
    logging.disable(logging.WARNING)
    from csq_analysis import config as C
    rows = []
    for ds in C.canonical_datasets():
        try:
            rows.append(_prod_one(ds, None))
        except Exception as e:
            rows.append(dict(dataset=ds, source="production", status=f"error: {repr(e)[:200]}"))
        print(ds, rows[-1].get("call", rows[-1].get("status")), flush=True)
    t = pd.DataFrame(rows)
    f = Path(out) if out else OUT / "production_direction.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, index=False)
    return t


def _strata_one(ds):
    import logging
    logging.disable(logging.WARNING)
    from csq_analysis import strata_uni as U
    from csq_analysis.calibrate import _calibrate_arm, _benign_method, load, production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    records, meta = load_fits(F, cfg, ds)
    us, kw = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    st = production_settings(ds)
    K = st["K"]
    prod = None if st.get("flipped") is None else ("high" if st["flipped"] else "low")
    # same fixed prior as the review page (the LR+ curve does not depend on it; it only keeps arms calibratable)
    prior = None
    for src in ("mis_Ball", "pool_gmis"):
        b = load(F, cfg, src, "lp_anchored", ds)
        if b and b.get("status") == "ok":
            prior = float(b["prior"])
            break
    rows = []
    for arm in ARMS:
        ss, idx, roles = U.arm_scoreset(us, arm)
        if 0 not in roles:
            rows.append(dict(dataset=ds, source="strata", arm=arm, status="no P/LP"))
            continue
        rn = [U.ROLES[i] for i in roles]
        A = np.asarray(ss.sample_assignments, bool)
        sc = np.asarray(ss.scores, float)
        scores = {r: sc[A[:, j]] for j, r in enumerate(rn)}
        bm = _benign_method(arm, roles, st["benign_method"])
        M = us.composition(arm)[roles]
        fl = []
        for s, rec in sorted(records.items(), key=lambda kv: int(kv[0])):
            r = rec.get(f"{K}c") if rec else None
            if not r or "fit" not in r:
                continue
            Wc = compose_weights(np.asarray(r["fit"]["weights"], float), M)
            fl.append((r["fit"]["component_params"], {x: np.asarray(Wc[j]) for j, x in enumerate(rn)}))
        info, res = _calibrate_arm(us, records, arm, "lp_anchored", st, manual_prior=prior, n_jobs=1, oob=False, kw=kw)
        if res is None:
            rows.append(dict(dataset=ds, source="strata", arm=arm, status=info.get("status")))
            continue
        x = np.asarray(res["score_range"], float)
        llr = np.asarray(res["log_fp"], float) - np.asarray(res["log_fb"], float)
        p5, p50 = np.nanpercentile(llr, [5, 50], axis=0)
        rows.append(dict(dataset=ds, source="strata", arm=arm, n_c=f"{K}c", benign_method=bm, production_dir=prod,
                         **rules(scores, fl, bm, x, p5, p50)))
    return rows


def strata(out=None, workers=12, datasets=None):
    from joblib import Parallel, delayed
    from csq_analysis import recommend
    dss = datasets or sorted(recommend.load_crit(F, "S1_m5_R20_full_20261204"))
    rows = []
    for r in Parallel(n_jobs=workers, verbose=5)(delayed(_strata_one)(d) for d in dss):
        rows += r
    t = pd.DataFrame(rows)
    f = Path(out) if out else OUT / "strata_direction.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, index=False)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("production")
    p.add_argument("--out", default=None)
    s = sp.add_parser("strata")
    s.add_argument("--out", default=None)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--datasets", default=None)
    a = ap.parse_args()
    if a.cmd == "production":
        production(a.out)
    else:
        strata(a.out, a.workers, a.datasets.split(",") if a.datasets else None)


if __name__ == "__main__":
    main()

"""Per-consequence routing on real data (plan 2026-12-09, Step 1f).

For every dataset and consequence c (missense, PTV, splice, in-frame, synonymous, intronic, UTR) the calibration is
routed side by side with the decided rules:

  P/LP side    c-specific P/LP when n P/LP of c >= 4 (Ross 2026-12-07: route on n only), else pooled P/LP. A
               c-specific arm takes its own score direction (Ross 2026-12-07): a side passes when the P/LP weight in
               excess of the benign reference is > 0 there in >= 50% of fits; one side -> that direction, both or
               neither -> the dataset's production direction.
  benign side  B/LB of c only when n B/LB of c >= 8 and the score-level tilt of B/LB c against the default reference
               (routed P/LP's log LR) is > 0 in >= half the fits (Ross 2026-12-09, accepted for missense; applied
               here to every consequence), else the production benign reference. "> 0" means a tilt above 1e-6 (nats of
               expected log LR): where B/LB c and the reference coincide the tilt is ~1e-12 or exactly 0 and its sign
               is arbitrary (DDX3X splice, BARD1 synonymous, KCNQ4 v12 missense routed on that without it). The
               relative tilt (tilt / (KL(P||ref) + KL(ref||P))) above 1e-3 is recorded for comparison.
  prior        the dataset's production ExCALIBR prior (held fixed so only routing changes; the scenario priors are
               in csq_analysis.csq_priors).

Every row of consequence c is scored by c's routed calibration (out of bag for the controls, point ranges otherwise),
both mappings, and compared with the same model pooled (strata `pool` at the production prior) and, under
Tavtigian, with production ExCALIBR.

Steps (--steps):
  decide     counts, tilt, direction per dataset x consequence     -> csq_routing_decisions_20261210.csv
  calibrate  the routed arms at the production prior, OOB          -> strata/calib/<cfg>/rt_<arm>/<mapping>/<ds>.json
  score      per-row points + summaries                            -> csq_routing_rows_20261210.pkl,
                                                                      csq_routing_summary_20261210.csv,
                                                                      csq_routing_by_dataset_20261210.csv

    python -m csq_analysis.csq_routing --steps decide calibrate score [--workers 10 --inner 4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
STD = Path("/data/ross/assay_calibration/consequence_paper/final/calib_std")
TAG = "20261210"
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
MAPPINGS = ("tavtigian", "lp_anchored")
CSQS = ("missense", "PTV", "splice", "inframe", "synonymous", "intronic", "UTR")
NP_MIN, NB_MIN, TILT_SHARE, DIR_SHARE = 4, 8, 0.5, 0.5
ABS_TOL = 1e-6          # absolute tilt (nats of expected log LR) counted as > 0 (comparison)
REL_TOL = 1e-3          # relative tilt (share of the P/LP-vs-reference divergence) counted as > 0
P_ARM = {"missense": "mis_Ball", "PTV": "ptv_gall", "splice": "splice", "inframe": "inframe"}
# (c, P/LP routed) -> arm with B/LB of c as the benign reference
B_ARM = {("missense", True): "mis", ("missense", False): "pool_gmis_Bmis",
         ("splice", True): "splice_Bsplice", ("splice", False): "pool_Bsplice",
         ("synonymous", False): "syn_Bsyn", ("intronic", False): "pool_Bintronic", ("UTR", False): "pool_Butr"}
EPS, TINY, NG = 1e-6, 1e-300, 3000


def cfg_of(ds):
    return "S1_m5_R100" if ds in R100 else "S1_m5_R20"


def prod_prior(ds, mapping):
    from csq_analysis import metrics as M
    c = M.std_loader(STD, mapping, oob=False)("pool", ds)
    return float(c["prior"]) if c and c.get("prior") is not None else None


def arm_for(c, p_routed, b_routed):
    if b_routed:
        return B_ARM[(c, p_routed)]
    return P_ARM[c] if p_routed else "pool"


def _ok(w):
    return w is not None and np.isfinite(w).all() and w.sum() > 0


def _ref(R, bm):
    """Default benign reference weights from a composition with B = all B/LB and s = the synonymous sample."""
    b, s = R[1], R[3]
    if bm == "avg" and _ok(b) and _ok(s):
        return (b + s) / 2
    if bm == "synonymous" and _ok(s):
        return s
    if _ok(b):
        return b
    return s if _ok(s) else None


# ── decide ───────────────────────────────────────────────────────────────────────────────────────────────────────

def decide_one(ds):
    from scipy.stats import skewnorm
    from csq_analysis import strata_uni as U
    from csq_analysis.calibrate import production_settings, _benign_method
    from csq_analysis.fits import ROWS_FILE, FIT_CONFIGS, config_of, layout, load_fits, sub_of
    from src.assay_calibration.fit_utils.point_ranges import _skewnorm_mean
    from src.assay_calibration.fit_utils.strata import compose_weights
    rows = pd.read_pickle(F / ROWS_FILE)
    r = rows[rows.dataset == ds]
    st = production_settings(ds)
    bm, K = st["benign_method"], st["K"]
    prod_dir = None if st.get("flipped") is None else ("high" if st["flipped"] else "low")
    cfg = cfg_of(ds)
    try:
        records, _ = load_fits(F, cfg, ds)
    except FileNotFoundError:
        return [dict(dataset=ds, csq=c, status="no fits") for c in CSQS]
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    fits = [rec.get(f"{K}c") for rec in records.values() if rec]
    fits = [f for f in fits if f and "fit" in f]
    W = [np.asarray(f["fit"]["weights"], float) for f in fits]
    P = [np.asarray(f["fit"]["component_params"], float) for f in fits]
    allp = np.array(P)
    x = np.linspace(np.percentile(allp[:, :, 1] - 5 * allp[:, :, 2], 1),
                    np.percentile(allp[:, :, 1] + 5 * allp[:, :, 2], 99), NG)
    dx = x[1] - x[0]
    phis = [np.array([skewnorm.pdf(x, a, loc, sc) for a, loc, sc in prm]) for prm in P]
    MR = np.asarray(us.composition("mis_Ball_syn"), float)
    MPOOL = np.asarray(us.composition("pool"), float)
    out = []
    for c in CSQS:
        sub = r[r.csq == c]
        nP, nB = int((sub.plp & ~sub.blb).sum()), int((sub.blb & ~sub.plp).sum())
        row = dict(dataset=ds, csq=c, status="ok", n_rows=len(sub), n_plp=nP, n_blb=nB, production_bm=bm,
                   production_dir=prod_dir)
        p_routed = nP >= NP_MIN and c in P_ARM
        row["p_routed"] = p_routed
        # own direction of the c-specific P/LP arm
        direction = prod_dir
        if p_routed:
            arm = P_ARM[c]
            ss, idx, roles = U.arm_scoreset(us, arm)
            M = np.asarray(us.composition(arm), float)[roles]
            abm = _benign_method(arm, roles, bm)
            lo_hit, hi_hit = [], []
            for w, prm in zip(W, P):
                Wc = compose_weights(w, M)
                d = {U.ROLES[i]: Wc[j] for j, i in enumerate(roles)}
                wp = d.get("P")
                wb = _ref({1: d.get("B"), 3: d.get("s")}, abm)
                if not (_ok(wp) and _ok(wb)):
                    continue
                wp, wb = wp / wp.sum(), wb / wb.sum()
                mu = np.array([_skewnorm_mean(p) for p in prm])
                centre = float(np.sum(wb * mu))
                ex = np.maximum(wp - wb, 0)
                lo_hit.append(ex[mu < centre].sum() > EPS)
                hi_hit.append(ex[mu > centre].sum() > EPS)
            flo = float(np.mean(lo_hit)) if lo_hit else np.nan
            fhi = float(np.mean(hi_hit)) if hi_hit else np.nan
            a, b = flo >= DIR_SHARE, fhi >= DIR_SHARE
            own = "two-sided" if a and b else "low" if a else "high" if b else "no signal"
            direction = own if own in ("low", "high") else prod_dir
            row.update(frac_excess_low=flo, frac_excess_high=fhi, own_dir=own)
        row["direction"] = direction
        # benign side: score-level tilt of B/LB c vs the default reference, routed P/LP's log LR
        b_routed = False
        if nB >= NB_MIN and (c, p_routed) in B_ARM:
            MB = np.asarray(us.composition(B_ARM[(c, p_routed)]), float)
            MP = np.asarray(us.composition(P_ARM[c]), float) if p_routed else MPOOL
            ts = []
            for w, phi in zip(W, phis):
                wc = compose_weights(w, MB)[1]
                wp = compose_weights(w, MP)[0]
                wr = _ref(compose_weights(w, MR), bm)
                if not (_ok(wc) and _ok(wp) and _ok(wr)):
                    continue
                wc, wp, wr = wc / wc.sum(), wp / wp.sum(), wr / wr.sum()
                fp, fc, fr = wp @ phi, wc @ phi, wr @ phi
                L = np.log(np.maximum(fp, TINY)) - np.log(np.maximum(fr, TINY))
                m = (fp > 1e-12 * fp.max()) | (fr > 1e-12 * fr.max()) | (fc > 1e-12 * fc.max())
                t1 = float(((fc - fr) * L)[m].sum() * dx)
                den = float(((fp - fr) * L)[m].sum() * dx)        # KL(P||ref) + KL(ref||P)
                ts.append((t1, t1 / den if den > 0 else np.nan, den))
            if ts:
                ts, tr, dn = np.array(ts).T
                row.update(tilt_pos=float((ts > 0).mean()), tilt_med=float(np.median(ts)), tilt_n_fits=len(ts),
                           tilt_rel_med=float(np.nanmedian(tr)), tilt_pos_tol=float(np.mean(np.nan_to_num(tr) > REL_TOL)),
                           tilt_pos_abs=float(np.mean(ts > ABS_TOL)),
                           tilt_log10_q=";".join(f"{v:.1f}" for v in np.log10(np.abs(ts) + 1e-30)[np.argsort(ts)][
                               [0, len(ts) // 4, len(ts) // 2, 3 * len(ts) // 4, -1]]),
                           den_med=float(np.median(dn)))
                # tolerance (Ross 2026-12-10: absolute, not relative): where B/LB c and the reference coincide the
                # tilt is ~1e-12 or exactly 0 and its sign is arbitrary; real tilts are >= 1e-5 (gap in the data)
                b_routed = row["tilt_pos_abs"] >= TILT_SHARE
        row["b_routed"] = b_routed
        row["arm"] = arm_for(c, p_routed, b_routed) if row["n_rows"] else None
        out.append(row)
    return out


def decide(workers):
    from joblib import Parallel, delayed
    dss = json.loads((F / "bundle.json").read_text())["datasets"]
    res = Parallel(n_jobs=workers, verbose=2)(delayed(decide_one)(d) for d in dss)
    t = pd.DataFrame([x for rr in res for x in rr])
    t.to_csv(REC / f"csq_routing_decisions_{TAG}.csv", index=False)
    return t


# ── calibrate ────────────────────────────────────────────────────────────────────────────────────────────────────

def calib_jobs(t):
    """(dataset, arm, flipped) to calibrate: every routed arm, plus the pooled baseline for every dataset."""
    jobs = set()
    for r in t[t.status.eq("ok") & t.arm.notna()].itertuples():
        own = r.p_routed and r.direction in ("low", "high") and r.direction != r.production_dir
        jobs.add((r.dataset, r.arm, (r.direction == "high") if own else None))
    for ds in t.dataset.unique():
        jobs.add((ds, "pool", None))
    return sorted(jobs, key=lambda j: (j[0], j[1], str(j[2])))


def rt_name(arm, flipped):
    return f"rt_{arm}" + ("" if flipped is None else ("_hi" if flipped else "_lo"))


def calibrate_one(ds, jobs, inner):
    from csq_analysis.calibrate import calibrate_arm, production_settings
    from csq_analysis.fits import FIT_CONFIGS, config_of, layout, load_fits, sub_of
    cfg = cfg_of(ds)
    out = F / "calib" / cfg
    todo = [(a, fl, m) for a, fl in jobs for m in MAPPINGS if not (out / rt_name(a, fl) / m / f"{ds}.json").exists()]
    if not todo:
        return ds, "done"
    records, _ = load_fits(F, cfg, ds)
    us, kw = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    st = production_settings(ds)
    for a, fl, m in todo:
        p = prod_prior(ds, m)
        s = dict(st)
        if fl is not None:
            s["flipped"] = fl
        try:
            res = (calibrate_arm(us, records, a, m, s, manual_prior=p, n_jobs=inner, oob=True, kw=kw)
                   if p is not None else dict(status="no production prior"))
        except Exception as e:
            res = dict(status=f"error: {repr(e)[:300]}")
        res.update(dataset=ds, arm=rt_name(a, fl), base_arm=a, mapping=m, prior_source="production",
                   production_prior=p, flipped_used=s.get("flipped"))
        f = out / rt_name(a, fl) / m / f"{ds}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res))
    return ds, "ok"


def calibrate(t, workers, inner, reverse=False):
    from joblib import Parallel, delayed
    by = {}
    for ds, a, fl in calib_jobs(t):
        by.setdefault(ds, []).append((a, fl))
    print(f"{sum(len(v) for v in by.values())} arm x dataset calibrations x {len(MAPPINGS)} mappings")
    order = sorted(by, key=lambda d: -len(by[d]))
    if reverse:                                     # a second runner from the other end (skips finished files)
        order = order[::-1]
    Parallel(n_jobs=workers, verbose=5)(delayed(calibrate_one)(d, by[d], inner) for d in order)


# ── score ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _points(c, x):
    from src.assay_calibration.fit_utils.fit import assign_points
    if not c or c.get("status") != "ok":
        return None
    rg = {int(k): [(float(a), float(b)) for a, b in v] for k, v in c["point_ranges"].items() if v}
    p = np.full(len(x), np.nan)
    fin = np.isfinite(x)
    p[fin] = np.asarray(assign_points(x[fin], rg), float)
    o = c.get("oob")
    if o is not None:
        p[np.asarray(o["rows"], int)] = np.asarray(o["points"], float)
    return p


def score_one(ds, dec):
    from csq_analysis.calibrate import load
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(F / ROWS_FILE)
    r = rows[rows.dataset == ds].reset_index(drop=True)
    x = r.score.to_numpy(float)
    cfg = cfg_of(ds)
    out = r[["dataset", "variant_id", "csq", "plp", "blb", "vus", "syn"]].copy()
    for m in MAPPINGS:
        pool = _points(load(F, cfg, "rt_pool", m, ds), x)
        out[f"pool|{m}"] = pool if pool is not None else np.nan
        routed = np.full(len(r), np.nan)
        arm_used = np.full(len(r), None, object)
        for d in dec.itertuples():
            msk = (r.csq == d.csq).to_numpy(bool)
            if not msk.any() or not isinstance(d.arm, str):
                continue
            own = d.p_routed and d.direction in ("low", "high") and d.direction != d.production_dir
            name = rt_name(d.arm, (d.direction == "high") if own else None)
            p = _points(load(F, cfg, name, m, ds), x)
            if p is None:                          # routed arm not calibratable: pooled fallback
                p, name = pool, "rt_pool (fallback)"
            if p is not None:
                routed[msk] = p[msk]
            arm_used[msk] = name
        # consequences outside CSQS (other): pooled
        rest = ~r.csq.isin(CSQS).to_numpy(bool)
        if pool is not None:
            routed[rest] = pool[rest]
        arm_used[rest] = "rt_pool"
        out[f"routed|{m}"] = routed
        out[f"arm|{m}"] = arm_used
    return out


def _summ(v, by):
    rows = []
    for key, g in v.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        for m in MAPPINGS:
            cols = {"ExCALIBR": "prod"} if m == "tavtigian" else {}
            cols.update({"strata pooled": f"pool|{m}", "routed": f"routed|{m}"})
            for lab, col in cols.items():
                if col not in g:
                    continue
                p = g[col].to_numpy(float)
                plp = (g.plp & ~g.blb).to_numpy(bool) & np.isfinite(p)
                blb = (g.blb & ~g.plp).to_numpy(bool) & np.isfinite(p)
                vus = (~g.plp & ~g.blb).to_numpy(bool) & np.isfinite(p)
                tp, fn = int((p[plp] >= 1).sum()), int((p[plp] <= -1).sum())
                tn, fp = int((p[blb] <= -1).sum()), int((p[blb] >= 1).sum())
                rec = dict(zip(by, key), mapping=m, method=lab, n_plp=int(plp.sum()), plp_path=tp, plp_benign=fn,
                           n_blb=int(blb.sum()), blb_benign=tn, blb_path=fp, n_other=int(vus.sum()),
                           other_path=int((p[vus] >= 1).sum()), other_benign=int((p[vus] <= -1).sum()))
                # MCC of the evidence call on controls (pathogenic call = >= +1; everything else = not pathogenic)
                y = np.r_[np.ones(plp.sum()), np.zeros(blb.sum())]
                yh = np.r_[p[plp] >= 1, p[blb] >= 1].astype(float)
                rec["mcc_path"] = _mcc(y, yh)
                yh2 = np.r_[p[plp] > -1, p[blb] > -1].astype(float)      # benign call = <= -1
                rec["mcc_benign"] = _mcc(y, yh2)
                rows.append(rec)
    return pd.DataFrame(rows)


def _mcc(y, yh):
    if len(y) == 0:
        return np.nan
    tp = float(((y == 1) & (yh == 1)).sum()); tn = float(((y == 0) & (yh == 0)).sum())
    fp = float(((y == 0) & (yh == 1)).sum()); fn = float(((y == 1) & (yh == 0)).sum())
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d > 0 else np.nan


def score(t, workers):
    from joblib import Parallel, delayed
    from csq_analysis.bref_framework import production_points_rows
    dss = sorted(t.dataset.unique())
    res = Parallel(n_jobs=workers, verbose=2)(delayed(score_one)(d, t[t.dataset == d]) for d in dss)
    v = pd.concat(res, ignore_index=True)
    pr = production_points_rows()[["dataset", "variant_id", "points"]].drop_duplicates(["dataset", "variant_id"])
    v = v.merge(pr.rename(columns={"points": "prod"}), on=["dataset", "variant_id"], how="left")
    v.to_pickle(REC / f"csq_routing_rows_{TAG}.pkl")
    s = pd.concat([_summ(v.assign(csq="all"), ["csq"]), _summ(v, ["csq"])], ignore_index=True)
    s.to_csv(REC / f"csq_routing_summary_{TAG}.csv", index=False)
    d = _summ(v, ["dataset", "csq"])
    d.to_csv(REC / f"csq_routing_by_dataset_{TAG}.csv", index=False)
    return v, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["decide", "calibrate", "score"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--inner", type=int, default=4)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--reverse", action="store_true", help="calibrate: datasets in reverse order (second runner)")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    f = REC / f"csq_routing_decisions_{TAG}.csv"
    if "decide" in a.steps:
        t = decide(a.workers)
        ok = t[t.status == "ok"]
        print(ok.groupby("csq")[["p_routed", "b_routed"]].sum())
        print(ok[ok.p_routed & ok.own_dir.ne(ok.production_dir)][["dataset", "csq", "own_dir", "production_dir"]])
    t = pd.read_csv(f)
    if a.datasets:
        t = t[t.dataset.isin(a.datasets)]
    if "calibrate" in a.steps:
        calibrate(t, a.workers, a.inner, a.reverse)
    if "score" in a.steps:
        v, s = score(t, a.workers)
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()

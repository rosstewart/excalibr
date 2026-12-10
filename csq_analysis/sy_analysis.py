"""Analysis of simulation SY (plan 2026-12-09, Step 2; bundle sim_sy_20261209): benign-reference weighting,
per-consequence routing (missense / synonymous / PTV), prior options and mechanism-matched P/LP.

Metrics come from csq_analysis.sim.evaluate (per arm x mapping x consequence: llr_mae = two-sided |log LR error| vs
the true LR; pts_over_path / pts_over_ben = overstatement by direction; path_benev = true pathogenic with benign
evidence; ben_pathev = true benign with pathogenic evidence; prior_err) and evaluate_mech (M0 all P/LP, M1 matched only,
M2 matched for pathogenic + all for benign, M3 statistical unmixing). Means over replicates with a normal 95% interval;
rules are compared within cell first, then averaged with equal weight per cell.

Hard routing (missense block) is emulated per replicate from the four arms the block runs:
  P/LP side    missense P/LP when n P/LP missense >= tP, else pooled
  benign side  B/LB missense when n B/LB missense >= tB and the tilt share >= s (score-level tilt > 1e-6 where recorded:
               est_stilt_C_pos_abs, else the relative version est_stilt_C_pos_tol; older tasks: est_stilt_C_pos, then the component tilt)
  (missense P/LP, default ref) = mis_Ball, (missense, B/LB missense) = mis, (pooled, default) = pool_gmis,
  (pooled, B/LB missense) = pool_gmis_Bmis
and compared with soft shrinkage (mis_lamP*, mis_lamB*).

    python -m csq_analysis.sy_analysis [results.csv.gz] [--out DIR]
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE = Path("/data/ross/assay_calibration/consequence_paper/sim_sy_20261209")
MAPPINGS = ("lp_anchored", "tavtigian", "lp_anchored_lb50")
METRICS = ("llr_mae", "pts_over_path", "pts_over_ben", "path_benev", "ben_pathev", "pts_mean_abs_err", "prior_err")
ROUTE_ARM = {(True, False): "mis_Ball", (True, True): "mis", (False, False): "pool_gmis", (False, True): "pool_gmis_Bmis"}
INF = 10 ** 9


def _col(arm, mapping, csq, metric):
    return f"{arm}__{mapping}__{csq}_{metric}"


def _mean_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, 0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan, len(v)


def arm_table(d, keys, arms, csq, mappings=MAPPINGS, metrics=METRICS):
    """Long table: keys x arm x mapping x metric -> mean, ci, n."""
    out = []
    for kv, g in d.groupby(keys, dropna=False):
        kv = kv if isinstance(kv, tuple) else (kv,)
        for arm, m, met in itertools.product(arms, mappings, metrics):
            c = _col(arm, m, csq, met)
            if c not in g:
                continue
            mu, ci, n = _mean_ci(g[c])
            if n:
                out.append(dict(zip(keys, kv), arm=arm, mapping=m, metric=met, mean=mu, ci=ci, n=n))
    return pd.DataFrame(out)


def ranks(t, keys, metric="llr_mae"):
    """Per cell (keys x mapping): each arm's regret vs the best arm on `metric`; averaged over cells."""
    x = t[t.metric == metric].copy()
    x["best"] = x.groupby(keys + ["mapping"])["mean"].transform("min")
    x["regret"] = x["mean"] - x["best"]
    x["is_best"] = x["mean"] == x["best"]
    return (x.groupby(["mapping", "arm"]).agg(mean_err=("mean", "mean"), mean_regret=("regret", "mean"),
                                              share_best=("is_best", "mean"), n_cells=("mean", "size"))
            .reset_index().sort_values(["mapping", "mean_regret"]))


def _tilt(d):
    for c in ("est_stilt_C_pos_abs", "est_stilt_C_pos_tol", "est_stilt_C_pos", "est_tilt_C_pos"):
        if c in d and d[c].notna().any():
            return d[c].fillna(0).to_numpy(float), c
    return np.zeros(len(d)), "none"


def route_rules(d, mapping, csq="missense"):
    """Hard routing rules emulated per replicate; error of the arm each rule picks."""
    tilt, src = _tilt(d)
    nP = d.sy_nplp.to_numpy(float)
    nB = d.sy_nblb.to_numpy(float)
    rules = []
    for tP in (0, 3, 4, 5, 8, 10, 20, INF):
        for tB, s in itertools.chain([(INF, 0.0)], itertools.product((3, 5, 8, 10, 20), (0.0, 0.5, 0.8))):
            p = nP >= tP
            b = (nB >= tB) & (tilt >= s)
            rules.append((tP, tB, s, p, b))
    out = []
    for tP, tB, s, p, b in rules:
        for met in ("llr_mae", "pts_over_path", "pts_over_ben", "path_benev", "ben_pathev"):
            v = np.full(len(d), np.nan)
            for (pp, bb), arm in ROUTE_ARM.items():
                c = _col(arm, mapping, csq, met)
                if c in d:
                    sel = (p == pp) & (b == bb)
                    v[sel] = d[c].to_numpy(float)[sel]
            out.append(pd.DataFrame(dict(cell_id=d.cell_id, sy_div=d.sy_div, sy_nplp=d.sy_nplp, sy_nblb=d.sy_nblb,
                                         rule=f"P>={tP if tP < INF else 'never'} | B>={tB if tB < INF else 'never'}"
                                              f"{'' if tB >= INF else f' & tilt>={s}'}",
                                         tP=tP, tB=tB, share=s, metric=met, value=v, tilt_source=src)))
    return pd.concat(out, ignore_index=True)


def summarise_rules(r):
    x = r.groupby(["rule", "tP", "tB", "share", "metric", "sy_div", "cell_id"]).value.mean().reset_index()
    by_div = x.groupby(["rule", "tP", "tB", "share", "metric", "sy_div"]).value.mean().unstack("sy_div")
    by_div["all (equal per divergence)"] = by_div.mean(axis=1)
    return by_div.reset_index()


def mech_table(d, keys, mapping):
    ms = ("M0", "M1", "M2", "M3")
    mets = ("llr_mae_path", "llr_mae_ben", "matched_pathev", "unmatched_benev", "benign_pathev", "path_pts_mae",
            "ben_pts_mae", "path_over", "ben_over")
    out = []
    for kv, g in d.groupby(keys, dropna=False):
        kv = kv if isinstance(kv, tuple) else (kv,)
        rec = dict(zip(keys, kv), mapping=mapping, n=len(g))
        for k, met in itertools.product(ms, mets):
            c = f"mech__{mapping}__{k}__{met}"
            if c in g:
                rec[f"{k}_{met}"] = _mean_ci(g[c])[0]
        for c in ("true_matched_share", "M3__gamma_hat", "true_pi_matched", "M3__prior_path", "M0__prior",
                  "M3vsM2__path_pts_same", "M3vsM2__pathev_agree", "M3vsM2__path_pts_above", "M3vsM2__path_pts_below",
                  "M3vsM2__llr_path_mad", "M3vsM2__llr_path_bias"):
            f = f"mech__{mapping}__{c}"
            if f in g:
                rec[c] = _mean_ci(g[f])[0]
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(BUNDLE / "results.csv.gz"))
    ap.add_argument("--out", default=str(BUNDLE / "analysis"))
    a = ap.parse_args()
    d = pd.read_csv(a.results, low_memory=False)
    d = d[d.status.astype(str).eq("ok")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    blk = d.groupby("sx_block").size()
    print("replicates per block:", blk.to_dict())

    w = d[d.sx_block == "sy_weight"]
    if len(w):
        # reference options for the missense calibration (same P/LP side); pooled ExCALIBR-like arm kept apart
        arms = sorted({k.split("__")[0] for k in w.columns if "@pool__" in k})
        t = arm_table(w, ["sy_truth", "sy_nblb", "sy_nsyn"], arms, "missense")
        t.to_csv(out / "weight_cells.csv", index=False)
        rk = pd.concat([ranks(t[t.sy_truth == tr], ["sy_truth", "sy_nblb", "sy_nsyn"]).assign(truth=tr)
                        for tr in t.sy_truth.unique()] +
                       [ranks(t, ["sy_truth", "sy_nblb", "sy_nsyn"]).assign(truth="all")], ignore_index=True)
        rk.to_csv(out / "weight_ranks.csv", index=False)
        print("\n== weighting (missense |log LR error|, regret vs best per cell)\n",
              rk[(rk.truth == "all")].to_string(index=False))

    rm = d[d.sx_block == "sy_route_mis"]
    if len(rm):
        allr = []
        for m in MAPPINGS:
            r = route_rules(rm, m)
            if r.value.notna().any():
                s = summarise_rules(r).assign(mapping=m)
                allr.append(s)
        if allr:
            s = pd.concat(allr, ignore_index=True)
            s.to_csv(out / "route_mis_rules.csv", index=False)
            top = s[(s.metric == "llr_mae") & (s.mapping == "lp_anchored")].sort_values("all (equal per divergence)")
            print("\n== missense routing rules (lp_anchored, |log LR error|; best 15)\n", top.head(15).to_string(index=False))
        arms = ["pool_gmis", "mis_Ball", "mis", "pool_gmis_Bmis"] + [f"mis_lam{s}{l}" for s in "PB" for l in (25, 50, 75)]
        t = arm_table(rm, ["sy_div", "sy_nplp", "sy_nblb"], arms, "missense")
        t.to_csv(out / "route_mis_arms.csv", index=False)

    for blkname, keys, arms, csq in (
            ("sy_route_syn", ["sy_nblb", "sy_dlo"], ["pool", "syn_Bsyn", "syn_S", "syn_C", "syn_lamB25", "syn_lamB50",
                                                      "syn_lamB75"], "synonymous"),
            ("sy_route_ptv", ["sy_div", "sy_nplp"], ["pool", "ptv_gall", "ptv_lamP25", "ptv_lamP50", "ptv_lamP75"], "PTV")):
        x = d[d.sx_block == blkname]
        if len(x):
            keys = [k for k in keys if k in x]
            t = arm_table(x, keys, arms, csq)
            t.to_csv(out / f"{blkname}_arms.csv", index=False)
            print(f"\n== {blkname} ({csq}, lp_anchored |log LR error|)\n",
                  t[(t.metric == "llr_mae") & (t.mapping == "lp_anchored")].pivot_table(
                      index=keys, columns="arm", values="mean").round(3).to_string())

    pr = d[d.sx_block == "sy_prior"]
    if len(pr):
        keys = [k for k in ("sy_keep", "sy_npop", "sy_pi") if k in pr]
        arms = ["pool", "pool_gmis", "mis_Ball", "mis_Ball_gassayed", "ptv_gall", "ptv_gptv", "ptv_gassayed", "ptv_fix10"]
        t = pd.concat([arm_table(pr, keys, arms, c, metrics=("prior", "prior_err", "llr_mae", "pts_mean_abs_err"))
                       .assign(csq=c) for c in ("missense", "PTV")], ignore_index=True)
        t.to_csv(out / "prior_arms.csv", index=False)
        print("\n== prior (lp_anchored, prior error)\n",
              t[(t.metric == "prior_err") & (t.mapping == "lp_anchored")].pivot_table(
                  index=keys + ["csq"], columns="arm", values="mean").round(3).to_string())

    for blkname, keys in (("sy_mech", ["sy_g", "sy_nplp", "sy_err", "sy_nblb"]),
                          ("sy_mech_sep", ["sy_kappa", "sy_truth", "sy_g", "sy_nplp"]),
                          ("sy_mech_ref", ["sy_nblb", "sy_g", "sy_nplp"])):
        x = d[d.sx_block == blkname]
        if len(x):
            keys = [k for k in keys if k in x]
            t = pd.concat([mech_table(x, keys, m) for m in MAPPINGS], ignore_index=True)
            t.to_csv(out / f"{blkname}.csv", index=False)
            cols = keys + [c for c in ("M0_llr_mae_path", "M2_llr_mae_path", "M3_llr_mae_path", "M1_llr_mae_ben",
                                       "M2_llr_mae_ben", "M3_llr_mae_ben", "true_matched_share", "M3__gamma_hat",
                                       "M3vsM2__pathev_agree") if c in t]
            print(f"\n== {blkname} (lp_anchored)\n", t[t.mapping == "lp_anchored"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

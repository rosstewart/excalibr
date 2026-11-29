"""Analysis of the paper simulation (csq_analysis.sim results.csv.gz): criteria accuracy, pooling cost, routing rule,
flag thresholds, minimum n, benign reference, PTV prior, fit configuration and standard refits.

Every metric is scored on held-out population draws of one consequence against exact truth (csq_analysis.sim.evaluate):
    over    share of variants whose points overstate the truth points (more pathogenic than truth when truth >= 0, or
            more benign than truth when truth <= 0): the harm measure (overconfidence, not |error|)
    det     share with any evidence (truth_det: the same under true LRs and prior)
    mcc     MCC of the determinate calls, population-weighted with the true prior: TP = pi * P(path ev | path), FN =
            pi * P(benign ev | path), FP = (1 - pi) * P(path ev | benign), TN = (1 - pi) * P(benign ev | benign);
            micro-averaged (confusion summed over runs) so cells without truth evidence do not produce NaN
    err     mean |points - truth points|
Routing rules choose, per run, the consequence arm (mis_Ball / mis; PTV: ptv_poolprior, the stand-in for ptv_fix10 since
the simulated pooled prior is ~0.1) or the pooled arm, from the run's own estimated criteria (bootstrap medians) and
P/LP count, exactly as they would be applied to a real dataset.

    python -m csq_analysis.sim_analysis <sim_dir>          writes <sim_dir>/analysis/*.csv and prints the summary
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAPPINGS = ("tavtigian", "lp_anchored")
MIS_ARMS = ("pool", "mis_Ball", "mis", "mis_Bmis_syn", "mis_gall", "std_pool", "std_misctl", "std_misctl_bref")
PTV_ARMS = ("pool", "ptv_poolprior", "ptv_gptv", "ptv_gmisptv", "ptv_gall", "std_pool")
DG_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, np.inf)
TV_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, np.inf)
NMIN_GRID = (3, 5, 10, 20)
CSQ_PI = {"missense": "true_pi__missense", "PTV": "true_pi__PTV"}


# ── loading ──────────────────────────────────────────────────────────────────────────────────────────────────────

def load(sim_dir):
    df = pd.read_csv(Path(sim_dir) / "results.csv.gz", low_memory=False)
    df = df[df.status.eq("ok")].copy()
    df["g"] = df.mis_mech.map(lambda s: round(1 - json.loads(s)["other"], 3))
    df["fit_config"] = df.fit_config.fillna("S1_m5")
    df["blb_mis_shift"] = df.blb_mis_shift.fillna(0.0)
    return df


def per_run(df, arm, mapping, csq):
    """(n_runs, metrics) frame of one arm / mapping / evaluated consequence; NaN where the arm was not run."""
    p = f"{arm}__{mapping}__{csq}"
    pi = df[CSQ_PI[csq]]
    if f"{p}_pts_over" not in df:
        return None
    out = pd.DataFrame(index=df.index)
    out["over"] = df[f"{p}_pts_over"]
    out["det"] = df[f"{p}_pts_det"]
    out["truth_det"] = df[f"{p}_truth_pts_det"]
    out["err"] = df[f"{p}_pts_mean_abs_err"]
    out["post_over"] = df[f"{p}_post_over"]
    out["prior_err"] = df[f"{p}_prior_err"]
    out["llr_mae"] = df[f"{p}_llr_mae"]
    out["path_benev"] = df[f"{p}_path_benev"]
    out["TP"] = pi * df[f"{p}_path_pathev"]
    out["FN"] = pi * df[f"{p}_path_benev"]
    out["FP"] = (1 - pi) * df[f"{p}_ben_pathev"]
    out["TN"] = (1 - pi) * df[f"{p}_ben_benev"]
    return out


def _mcc(tp, fn, fp, tn):
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / d) if d > 0 else np.nan


def summ(r):
    """Summary of a per-run frame (rows with NaN metrics dropped)."""
    r = r.dropna(subset=["over"])
    if r.empty:
        return dict(n=0)
    s = r[["TP", "FN", "FP", "TN"]].sum()
    return dict(n=len(r), over=r.over.mean(), det=r.det.mean(), truth_det=r.truth_det.mean(), err=r.err.mean(),
                post_over=r.post_over.mean(), path_benev=r.path_benev.mean(), mcc=_mcc(*s.values))


# ── 1. criteria accuracy ─────────────────────────────────────────────────────────────────────────────────────────

def criteria_accuracy(df):
    rows = []
    pairs = (("gamma_missense", "true_gamma_mis"), ("gamma_PTV", "true_gamma_ptv"), ("d_gamma", "true_d_gamma"),
             ("tv_D", "true_tv_D"), ("tv_B", "true_tv_B"))
    for (exp, size), g in df[df.fit_config.eq("S1_m5")].groupby(["experiment", "size"]):
        for est, tru in pairs:
            e = g[f"est_{est}_med"]
            ok = e.notna()
            d = (e - g[tru])[ok]
            rows.append(dict(experiment=exp, size=size, criterion=est, n=int(ok.sum()), testable=ok.mean(),
                             bias=d.mean(), mae=d.abs().mean(),
                             r=g.loc[ok, [f"est_{est}_med", tru]].corr().iloc[0, 1] if ok.sum() > 2 else np.nan,
                             cover90=((g[f"est_{est}_q05"] <= g[tru]) & (g[tru] <= g[f"est_{est}_q95"]))[ok].mean()))
    return pd.DataFrame(rows)


def tvd_by_truth(df):
    sa = df[df.experiment.eq("SA")]
    return sa.groupby(["size", "ptv_loc"]).agg(true_tv_D=("true_tv_D", "median"), est_tv_D=("est_tv_D_med", "median"),
                                               est_tv_D_q90=("est_tv_D_med", lambda x: x.quantile(0.9)),
                                               est_tv_P=("est_tv_P_med", "median")).reset_index()


def flag_rates(df, dgs=(0.05, 0.1, 0.15, 0.2), tvs=(0.1, 0.2)):
    """Share of runs flagged by the estimated |d_gamma| (and TV_D) by true |d_gamma| bin (SA, SF, SD S1_m5)."""
    s = df[df.experiment.isin(["SA", "SF", "SD"]) & df.fit_config.eq("S1_m5")].copy()
    s["true_bin"] = pd.cut(s.true_d_gamma.abs(), [-0.001, 0.025, 0.075, 0.125, 0.2, 0.35, 1],
                           labels=["<0.025", "0.025-0.075", "0.075-0.125", "0.125-0.2", "0.2-0.35", ">0.35"])
    rows = []
    for (b, size), g in s.groupby(["true_bin", "size"], observed=True):
        r = dict(true_abs_dgamma=b, size=size, n=len(g), testable=g.est_d_gamma_med.notna().mean())
        for t in dgs:
            r[f"dg>{t}"] = (g.est_d_gamma_med.abs() > t).mean()
        for t in tvs:
            r[f"tvD>{t}"] = (g.est_tv_D_med > t).mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ── 2. pooling cost (SA) ─────────────────────────────────────────────────────────────────────────────────────────

def pooling_cost(df, mapping):
    sa = df[df.experiment.eq("SA")]
    rows = []
    keys = ["size", "kappa", "g", "tau_ptv", "ptv_loc"]
    for k, g in sa.groupby(keys):
        base = dict(zip(keys, k), true_d_gamma=g.true_d_gamma.iloc[0], true_tv_D=g.true_tv_D.iloc[0],
                    est_d_gamma=g.est_d_gamma_med.median(), est_tv_D=g.est_tv_D_med.median())
        for csq, arms in (("missense", MIS_ARMS), ("PTV", PTV_ARMS)):
            for a in arms:
                r = per_run(g, a, mapping, csq)
                if r is None:
                    continue
                s = summ(r)
                if s["n"]:
                    rows.append(base | dict(csq=csq, arm=a, **s))
    return pd.DataFrame(rows)


# ── 3. routing rule x flag thresholds x minimum n ────────────────────────────────────────────────────────────────

def _choose(df, rule, dg, tv, nmin, csq):
    """Boolean per run: use the consequence arm (True) or pooled (False)."""
    n = df.n_plp_mis if csq == "missense" else df.n_plp_ptv
    enough = n >= nmin
    if rule == "never":
        return pd.Series(False, index=df.index)
    if rule == "always":
        return enough
    d, t = df.est_d_gamma_med, df.est_tv_D_med
    side = d.abs() > dg
    if rule == "flag_signed":                                    # only the direction that harms this consequence
        side = (d < -dg) if csq == "missense" else (d > dg)
    flag = side.fillna(False) | (t > tv).fillna(False)
    return enough & flag


def routing(df, mapping, csq="missense", arm="mis_Ball", exps=("SA", "SF")):
    s = df[df.experiment.isin(exps) & df.fit_config.eq("S1_m5")]
    rp = per_run(s, "pool", mapping, csq)
    ra = per_run(s, arm, mapping, csq)
    rows = []
    specs = [("never", np.nan, np.nan, 0)] + [("always", np.nan, np.nan, n) for n in NMIN_GRID] + \
            [(r, dg, tv, n) for r in ("flag", "flag_signed") for dg, tv, n in itertools.product(DG_GRID, TV_GRID,
                                                                                                 NMIN_GRID)
             if not (np.isinf(dg) and np.isinf(tv))]
    for rule, dg, tv, n in specs:
        use = _choose(s, rule, dg, tv, n, csq)
        r = ra.where(use, rp)
        rows.append(dict(mapping=mapping, csq=csq, arm=arm, rule=rule, dg=dg, tv=tv, nmin=n, routed=use.mean(),
                         **summ(r)))
    return pd.DataFrame(rows)


def routing_by_truth(df, mapping, arm="mis_Ball", rules=None):
    """The chosen rules' outcomes split by true |d_gamma| bin (SA + SF runs)."""
    s = df[df.experiment.isin(["SA", "SF"]) & df.fit_config.eq("S1_m5")].copy()
    s["true_bin"] = pd.cut(s.true_d_gamma, [-1, -0.2, -0.075, 0.075, 0.2, 1],
                           labels=["<-0.2", "-0.2..-0.075", "|.|<0.075", "0.075..0.2", ">0.2"])
    rp, ra = per_run(s, "pool", mapping, "missense"), per_run(s, arm, mapping, "missense")
    rules = rules or [("never", np.nan, np.nan, 0), ("always", np.nan, np.nan, 3), ("flag", 0.1, 0.2, 3),
                      ("flag", 0.1, np.inf, 3), ("flag", 0.1, np.inf, 10)]
    rows = []
    for rule, dg, tv, n in rules:
        use = _choose(s, rule, dg, tv, n, "missense")
        r = ra.where(use, rp)
        for b, idx in s.groupby("true_bin", observed=True).groups.items():
            rows.append(dict(mapping=mapping, arm=arm, rule=rule, dg=dg, tv=tv, nmin=n, true_d_gamma=b,
                             routed=use.loc[idx].mean(), **summ(r.loc[idx])))
    return pd.DataFrame(rows)


# ── 4. minimum n (SF) ────────────────────────────────────────────────────────────────────────────────────────────

def min_n(df, mapping):
    sf = df[df.experiment.eq("SF")]
    rows = []
    for (nm, nb, g), d in sf.groupby(["n_plp_mis", "n_blb_mis", "g"]):
        for a in ("pool", "mis_Ball", "mis", "std_misctl", "std_misctl_bref", "std_pool"):
            r = per_run(d, a, mapping, "missense")
            if r is None:
                continue
            s = summ(r)
            if s["n"]:
                rows.append(dict(n_plp_mis=nm, n_blb_mis=nb, g=g, true_d_gamma=d.true_d_gamma.iloc[0], arm=a,
                                 testable=d.est_d_gamma_med.notna().mean(),
                                 flagged=(d.est_d_gamma_med.abs() > 0.1).mean(), **s))
    return pd.DataFrame(rows)


# ── 5. benign reference (SB), 6. PTV prior (SC), 7. fit configuration (SD) ───────────────────────────────────────

def benign_ref(df, mapping):
    sb = df[df.experiment.eq("SB")]
    rows = []
    for (dl, nb, g), d in sb.groupby(["blb_mis_shift", "n_blb_mis", "g"]):
        for a in ("pool", "mis_Ball", "mis", "mis_Bmis_syn", "std_misctl", "std_misctl_bref"):
            r = per_run(d, a, mapping, "missense")
            if r is None:
                continue
            s = summ(r)
            if s["n"]:
                rows.append(dict(blb_mis_shift=dl, n_blb_mis=nb, g=g, arm=a, true_tv_B=d.true_tv_B.iloc[0],
                                 est_tv_B=d.est_tv_B_med.median(), **s))
    return pd.DataFrame(rows)


def ptv_prior(df, mapping):
    sc = df[df.experiment.eq("SC")]
    rows = []
    for (npt, pi), d in sc.groupby(["n_pop_ptv", "true_pi__PTV"]):
        for a in ("pool", "ptv_poolprior", "ptv_gptv", "ptv_gmisptv", "ptv_gall"):
            r = per_run(d, a, mapping, "PTV")
            if r is None:
                continue
            s = summ(r)
            if s["n"]:
                rows.append(dict(n_pop_ptv=npt, true_pi_ptv=pi, arm=a,
                                 prior_med=(r.prior_err.median() + pi), prior_mae=r.prior_err.abs().mean(), **s))
    return pd.DataFrame(rows)


def fit_config(df, mapping):
    sd = df[df.experiment.eq("SD")]
    rows = []
    for (size, cfg), d in sd.groupby(["size", "fit_config"]):
        for csq, arms in (("missense", ("pool", "mis_Ball", "mis", "std_pool", "std_misctl")),
                          ("PTV", ("pool", "ptv_poolprior"))):
            for a in arms:
                r = per_run(d, a, mapping, csq)
                if r is None:
                    continue
                s = summ(r)
                if s["n"]:
                    rows.append(dict(size=size, fit_config=cfg, csq=csq, arm=a, llr_mae=r.llr_mae.mean(),
                                     prior_mae=r.prior_err.abs().mean(), n_fits=d.strata_n_fits.mean(), **s))
    return pd.DataFrame(rows)


def strata_vs_std(df, mapping):
    """Strata arms vs standard refits on the runs that have both (first 10 reps; SA, SF, SB, SD S1_m5)."""
    s = df[df.std_misctl_n_fits.notna() & df.fit_config.eq("S1_m5")]
    rows = []
    for exp, d in list(s.groupby("experiment")) + [("all", s)]:
        for a in ("pool", "std_pool", "mis_Ball", "mis", "std_misctl", "std_misctl_bref"):
            r = per_run(d, a, mapping, "missense")
            if r is not None:
                rows.append(dict(experiment=exp, arm=a, llr_mae=r.llr_mae.mean(), **summ(r)))
    return pd.DataFrame(rows)


# ── driver ───────────────────────────────────────────────────────────────────────────────────────────────────────

def run(sim_dir):
    df = load(sim_dir)
    out = Path(sim_dir) / "analysis"
    out.mkdir(exist_ok=True)
    tabs = dict(criteria_accuracy=criteria_accuracy(df), tvd_by_truth=tvd_by_truth(df), flag_rates=flag_rates(df))
    per_map = dict(pooling_cost=pooling_cost, min_n=min_n, benign_ref=benign_ref, ptv_prior=ptv_prior,
                   fit_config=fit_config, strata_vs_std=strata_vs_std)
    for name, f in per_map.items():
        tabs[name] = pd.concat([f(df, m).assign(mapping=m) for m in MAPPINGS], ignore_index=True)
    tabs["routing"] = pd.concat([routing(df, m, "missense", a) for m in MAPPINGS for a in ("mis_Ball", "mis")] +
                                [routing(df, m, "PTV", "ptv_poolprior") for m in MAPPINGS], ignore_index=True)
    tabs["routing_by_truth"] = pd.concat([routing_by_truth(df, m, a) for m in MAPPINGS for a in ("mis_Ball", "mis")],
                                         ignore_index=True)
    for k, t in tabs.items():
        t.to_csv(out / f"{k}.csv", index=False)
    print(f"{len(df)} runs; {len(tabs)} tables -> {out}")
    return tabs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_dir")
    run(ap.parse_args().sim_dir)


if __name__ == "__main__":
    main()

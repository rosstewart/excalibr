"""Analysis of the combined simulation bundle sim_all_20261207 (csq_analysis.sim_all): minimum n (SN), benign
reference (SR) and the fit-based sim (csq_analysis.sim_real).

Sources per part (consequence_paper/sim_all_20261207/<part>/):
    results.csv.gz         per run x arm x mapping x consequence (csq_analysis.sim.evaluate; sim_real collect)
    analysis_lr/per_run    per run x arm, two-sided log-LR / posterior / points error on the held-out missense draws
                           against exact truth (csq_analysis.sim_lr_score; SN and SR only), Tavtigian point units
                           (log LR / (ln 350 / 8))

Every comparison is paired within replicate (same data, same fits): difference = option - reference, mean over
replicates with a normal 95% interval; negative = closer to the truth. MCC at each option's own operating point is
population-weighted with the true prior and micro-averaged over replicates (as csq_analysis.sim_analysis):
TP = pi P(path ev | path), FN = pi P(benign ev | path), FP = (1 - pi) P(path ev | benign), TN = (1 - pi) P(benign ev |
benign).

SN (minimum n): the swept consequence's own P/LP (missense: mis_Ball, also at the pooled prior mis_Ball@pool; PTV:
ptv_poolprior) vs pooled P/LP (pool), by n x detection condition (core) and in one-factor slices at n 2/4/6/10/20.
SR (benign reference): Ross's options at the pooled prior, A = B/LB missense (mis@pool), B = all B/LB
(mis_Ball_b@pool), C = average of all B/LB and synonymous (mis_Ball_syn@pool), D = synonymous (mis_syn@pool); "synall"
= synonymous of any label. By true benign-missense shift x n B/LB missense x assay, plus slices. Rules: A when
n B/LB missense >= t and the tilt share >= s (est_stilt_C_pos_abs / _tol / _pos, else the component tilt
est_tilt_C_pos; only tasks run after the tilt code reached the cluster record it), else C.
sim_real: routed (consequence's own P/LP) vs pooled by n and dataset; target = the routed estimand at real n.

    python -m csq_analysis.sim_all_analysis [minn|bref|real|all] [--dir DIR]     -> <DIR>/analysis/*.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/data/ross/assay_calibration/consequence_paper/sim_all_20261207")
MAPPINGS = ("tavtigian", "lp_anchored")
PT_METRICS = ("pts_over_path", "pts_over_ben", "path_benev", "ben_pathev", "path_pathev", "ben_benev",
              "pts_mean_abs_err", "llr_mae", "llr_mae_tail", "post_mae")
LR_METRICS = ("lr_med_err_all", "lr_err_all", "lr_err_path", "lr_err_ben", "lr_over_path_all", "lr_over_ben_all",
              "lr_under_path_all", "lr_under_ben_all", "post_err_all", "lr_med_err_path", "lr_med_err_ben")
BREF = {"A": "mis@pool", "B": "mis_Ball_b@pool", "C": "mis_Ball_syn@pool", "D": "mis_syn@pool",
        "Call": "mis_Ball_synall@pool", "Dall": "mis_synall@pool", "pooled": "pool"}


def _ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    m = v.mean()
    h = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return m, m - h, m + h, len(v)


def _mcc(d, arm, m, csq):
    pi = d[f"true_pi__{csq}"].to_numpy(float)
    g = lambda k: d[f"{arm}__{m}__{csq}_{k}"].to_numpy(float)
    tp, fn = (pi * g("path_pathev")).sum(), (pi * g("path_benev")).sum()
    fp, tn = ((1 - pi) * g("ben_pathev")).sum(), ((1 - pi) * g("ben_benev")).sum()
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else np.nan


def _task(df):
    return df.cell_id.astype(str) + "__rep" + df.rep.astype(int).astype(str)


def load(part, d=D):
    r = pd.read_csv(d / part / "results.csv.gz")
    r = r[r.status.eq("ok")].copy()
    if "cell_id" in r:
        r["task"] = _task(r)
    lr = d / part / "analysis_lr" / "per_run.pkl.gz"
    lr = pd.read_pickle(lr) if lr.exists() else None
    return r, lr


def paired(r, lr, keys, opts, ref, csq="missense", mappings=MAPPINGS):
    """Per group: each option's mean metric and its paired difference from `ref` (results + per-variant LR)."""
    out = []
    lrw = None
    if lr is not None:
        lrw = {a: lr[lr.option.eq(f"arm:{a}")].set_index("task") for a in set(opts) | {ref}}
    for key, g in r.groupby(list(keys), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(keys, key), n_runs=len(g))
        for o in opts:
            row = dict(base, option=o, ref=ref)
            for m in mappings:
                for k in PT_METRICS:
                    a, b = f"{o}__{m}__{csq}_{k}", f"{ref}__{m}__{csq}_{k}"
                    if a not in g or b not in g:
                        continue
                    if k in ("llr_mae", "llr_mae_tail", "post_mae") and m != mappings[0]:
                        continue                                    # LR-level: mapping-independent
                    tag = k if k in ("llr_mae", "llr_mae_tail", "post_mae") else f"{m}__{k}"
                    row[tag] = g[a].mean()
                    row[f"d_{tag}"], row[f"d_{tag}_lo"], row[f"d_{tag}_hi"], _ = _ci(g[a] - g[b])
                row[f"{m}__mcc"] = _mcc(g, o, m, csq)
                row[f"d_{m}__mcc"] = row[f"{m}__mcc"] - _mcc(g, ref, m, csq)
            if lrw is not None and o in lrw and "task" in g:
                t = g.task[g.task.isin(lrw[o].index) & g.task.isin(lrw[ref].index)]
                for k in LR_METRICS:
                    if k not in lrw[o]:
                        continue
                    va, vb = lrw[o].loc[t, k].to_numpy(float), lrw[ref].loc[t, k].to_numpy(float)
                    row[k] = np.nanmean(va) if len(va) else np.nan
                    row[f"d_{k}"], row[f"d_{k}_lo"], row[f"d_{k}_hi"], row["n_lr"] = _ci(va - vb)
            out.append(row)
    return pd.DataFrame(out)


def minn(d=D):
    r, lr = load("sim_minn", d)
    r["sn_slice"] = r.sn_slice.fillna("core")
    tabs = []
    for csq, opts in (("missense", ["mis_Ball", "mis_Ball@pool"]), ("PTV", ["ptv_poolprior"])):
        s = r[r.sn_csq.eq(csq)]
        t = paired(s, lr if csq == "missense" else None, ["sn_slice", "sn_det", "sn_n"], opts, "pool", csq=csq)
        tabs.append(t.assign(sn_csq=csq))
    t = pd.concat(tabs, ignore_index=True)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "minn_by_n.csv", index=False)
    return t


def tilt(df):
    v = pd.Series(np.nan, index=df.index)
    src = pd.Series("none", index=df.index)
    for c in ("est_stilt_C_pos_abs", "est_stilt_C_pos_tol", "est_stilt_C_pos", "est_tilt_C_pos"):
        if c in df:
            m = v.isna() & df[c].notna()
            v[m], src[m] = df.loc[m, c], c
    return v, src


def bref_rules(r, lr, keys, ts=(3, 5, 8, 10, 20), ss=(0.5,), fallback="C"):
    """Rule 'A when n B/LB missense >= t and tilt share >= s, else <fallback>' per replicate vs always-fallback and
    always-A, on the runs with a recorded tilt."""
    r = r.copy()
    r["tilt"], r["tilt_src"] = tilt(r)
    r = r[r.tilt.notna()]
    lrw = {k: lr[lr.option.eq(f"arm:{a}")].set_index("task") for k, a in BREF.items()} if lr is not None else None
    rows = []
    m0 = MAPPINGS[0]
    for key, g in r.groupby(list(keys), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        specs = [("always " + fallback, np.zeros(len(g), bool)), ("always A", np.ones(len(g), bool))]
        specs += [(f"n>={t}", g.n_blb_mis.to_numpy() >= t) for t in ts]
        specs += [(f"n>={t} & tilt>={s}", (g.n_blb_mis.to_numpy() >= t) & (g.tilt.to_numpy() >= s)) for t in ts for s in ss]
        specs += [(f"tilt>={s}", g.tilt.to_numpy() >= s) for s in ss]
        for name, use in specs:
            row = dict(zip(keys, key), rule=name, n_runs=len(g), share_A=use.mean())
            for k in ("llr_mae", "post_mae"):
                a, b = g[f"{BREF['A']}__{m0}__missense_{k}"].to_numpy(), g[f"{BREF[fallback]}__{m0}__missense_{k}"].to_numpy()
                row[k] = np.where(use, a, b).mean()
                row[f"d_{k}"], row[f"d_{k}_lo"], row[f"d_{k}_hi"], _ = _ci(np.where(use, a, b) - b)
            for m in MAPPINGS:
                for k in ("pts_over_path", "pts_over_ben", "path_benev", "ben_pathev", "pts_mean_abs_err"):
                    a, b = g[f"{BREF['A']}__{m}__missense_{k}"].to_numpy(), g[f"{BREF[fallback]}__{m}__missense_{k}"].to_numpy()
                    row[f"{m}__{k}"] = np.where(use, a, b).mean()
                    row[f"d_{m}__{k}"] = (np.where(use, a, b) - b).mean()
                gg = g.copy()
                for k in ("path_pathev", "path_benev", "ben_pathev", "ben_benev"):
                    gg[f"rule__{m}__missense_{k}"] = np.where(use, g[f"{BREF['A']}__{m}__missense_{k}"], g[f"{BREF[fallback]}__{m}__missense_{k}"])
                row[f"{m}__mcc"] = _mcc(gg, "rule", m, "missense")
                row[f"d_{m}__mcc"] = row[f"{m}__mcc"] - _mcc(g, BREF[fallback], m, "missense")
            if lrw is not None:
                ok = g.task.isin(lrw["A"].index) & g.task.isin(lrw[fallback].index)
                t, u = g.task[ok], use[ok.to_numpy()]
                for k in ("lr_err_all", "lr_err_path", "lr_err_ben", "lr_med_err_all", "post_err_all"):
                    if k not in lrw["A"]:
                        continue
                    a, b = lrw["A"].loc[t, k].to_numpy(float), lrw[fallback].loc[t, k].to_numpy(float)
                    row[k] = np.where(u, a, b).mean()
                    row[f"d_{k}"], row[f"d_{k}_lo"], row[f"d_{k}_hi"], _ = _ci(np.where(u, a, b) - b)
            rows.append(row)
    return pd.DataFrame(rows)


def bref(d=D):
    r, lr = load("sim_bref", d)
    r["sr_slice"] = r.get("sr_slice", pd.Series(index=r.index, dtype=object)).fillna("core")
    opts = [a for k, a in BREF.items() if k != "C"]
    t = paired(r, lr, ["sr_slice", "assay", "sr_shift", "sr_nblb"], opts, BREF["C"])
    t["option_code"] = t.option.map({a: k for k, a in BREF.items()})
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "bref_options.csv", index=False)
    core = r[r.sr_slice.eq("core")]
    rules = pd.concat([bref_rules(core, lr, ["assay", "sr_shift"]).assign(by="assay x shift"),
                       bref_rules(core, lr, ["sr_shift"]).assign(by="shift"),
                       bref_rules(core, lr, ["assay"]).assign(by="assay"),
                       bref_rules(core.assign(all="all"), lr, ["all"]).assign(by="all"),
                       bref_rules(core.assign(all="all"), lr, ["all"], fallback="B").assign(by="all, fallback B")],
                      ignore_index=True)
    rules.to_csv(out / "bref_rules.csv", index=False)
    tl, src = tilt(r)
    cov = r.assign(tilt=tl, tilt_src=src).groupby(["sr_slice", "assay", "sr_shift", "sr_nblb"]).agg(
        n_runs=("tilt", "size"), n_tilt=("tilt", lambda v: v.notna().sum()), tilt_mean=("tilt", "mean"),
        n_score_tilt=("tilt_src", lambda v: v.str.startswith("est_stilt").sum())).reset_index()
    cov.to_csv(out / "bref_tilt_coverage.csv", index=False)
    return t, rules, cov


def real(d=D):
    r = pd.read_csv(d / "sim_real" / "results.csv.gz")
    r = r[r.status.eq("ok")]
    ks = ("lr_med_err_path", "lr_med_err_ben", "lr_err_path", "lr_err_ben", "lr_over_path_path", "lr_over_ben_ben",
          "lr_over_path_ben", "lr_over_ben_path", "lr_under_path_path", "lr_under_ben_ben", "pts_err_path",
          "pts_err_ben", "pts_benev_path", "pts_pathev_ben", "pts_pathev_path", "pts_benev_ben")
    rows = []
    for by in (["csq", "n"], ["csq", "dataset", "n"]):
        for key, g in r.groupby(by):
            row = dict(zip(by, key), n_runs=len(g), real_n=g.real_n.median())
            for m in MAPPINGS:
                for k in ks:
                    a, b = f"routed__{m}__{k}", f"pool__{m}__{k}"
                    if a not in g:
                        continue
                    if k.startswith("lr") and m != MAPPINGS[0]:
                        continue
                    tag = k if k.startswith("lr") else f"{m}__{k}"
                    row[f"routed_{tag}"], row[f"pool_{tag}"] = g[a].mean(), g[b].mean()
                    row[f"d_{tag}"], row[f"d_{tag}_lo"], row[f"d_{tag}_hi"], _ = _ci(g[a] - g[b])
            rows.append(dict(row, by=" x ".join(by)))
    t = pd.DataFrame(rows)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "real_by_n.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="all", choices=("minn", "bref", "real", "all"))
    ap.add_argument("--dir", default=str(D))
    a = ap.parse_args()
    d = Path(a.dir)
    if a.what in ("real", "all"):
        real(d)
    if a.what in ("bref", "all"):
        bref(d)
    if a.what in ("minn", "all"):
        minn(d)


if __name__ == "__main__":
    main()

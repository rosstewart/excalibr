"""Real-data routing option grid scored in LR space (Cllr), on out-of-bag missense controls (csq_analysis.real_llr).

Every csq_analysis.sim_routing side option (side_specs, including the per-consequence n floors) is applied to each
real dataset exactly as in the simulation: per side, the log LR+ comes from the missense arm when that side's gate
passes, else from the pooled arm; opposite-sign sides give 0. Bounds: the conservative lo/hi log LR (lo > 0 -> lo,
hi < 0 -> hi, else 0) for 5/95, 10/90, 25/75, and the median (50/50).

Score: Cllr (Brummer; 0.5 [mean_P log2(1 + 1/LR) + mean_B log2(1 + LR)]) over the dataset's missense P/LP and B/LB
controls, with log LR clipped to +-8 Tavtigian point units (LR 350; no evidence beyond that is used) and unclipped
(_raw). Cllr depends on the LR only, not on the prior: arms that differ only in their prior sample (pool vs
pool_gmis) score the same. Its per-class halves (cllr_P on P/LP, cllr_B on B/LB) are shown but are not proper
scores on their own; rank on the sum. Lower is better; d_* = option - pooled at the same bounds.

Gate inputs come from csq_analysis.criteria (d_gamma, its 5-95% bootstrap interval, Jeffreys via
criteria.jeffreys_summary, KS, n per consequence) and, for the consistency gate, the pooled median vs the missense
arm's 5-95% interval on the dataset's OOB missense controls.

    python -m csq_analysis.real_lr_grid <fit_dir> [--criteria S1_m5_R20_full_20261204] [--mis mis_Ball] [--tag ..]
    python -m csq_analysis.real_lr_grid <fit_dir> --refs     # benign-reference options -> lr_refs_<tag>.csv.gz

Writes <fit_dir>/metrics/recommend/lr_grid_<mis>_<tag>.csv.gz (dataset x option x bounds) and
lr_grid_<mis>_<tag>_summary.csv (mean d_cllr over datasets, dataset-bootstrap 95% CI, datasets better / worse).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import real_llr as RL
from csq_analysis import sim_routing as S

BOUNDS = {"5/95": ("5", "95"), "10/90": ("10", "90"), "25/75": ("25", "75"), "50/50": ("50", "50")}
CAP = 8 * S.PT_UNIT
L2 = np.log(2)


def conservative(t, lo, hi):
    a, b = t[f"llr_p{lo}"].to_numpy(float), t[f"llr_p{hi}"].to_numpy(float)
    return np.where(a > 0, a, np.where(b < 0, b, 0.0))


def combine(b, p):
    ben, pat = np.minimum(b, 0), np.maximum(p, 0)
    return np.where((ben < 0) & (pat > 0), 0.0, ben + pat)


def cllr(l, isp, cap=CAP):
    if cap is not None:
        l = np.clip(l, -cap, cap)
    p = np.logaddexp(0, -l[isp]).mean() / L2 if isp.any() else np.nan
    b = np.logaddexp(0, l[~isp]).mean() / L2 if (~isp).any() else np.nan
    return 0.5 * (p + b), 0.5 * p, 0.5 * b


def real_gate_crit(c, pool, mis):
    """Gate inputs of one dataset (sim_routing crit form)."""
    from csq_analysis.criteria import jeffreys_summary
    from csq_analysis.recommend import real_crit
    r = real_crit(c)
    g = (lambda k: float(c.get(k, np.nan)) if c.get(k) is not None else np.nan)
    r.update(dg_q05=g("d_gamma_q05"), dg_q95=g("d_gamma_q95"))
    r.update(dg_ib=r["dg"], dg_ib_q05=r["dg_q05"], dg_ib_q95=r["dg_q95"], dg_jf=np.nan, dg_jf_q05=np.nan,
             dg_jf_q95=np.nan)
    summ = {k: tuple(g(f"{k}_{s}") for s in ("med", "q05", "q95")) for k in ("gamma_missense", "gamma_PTV", "d_gamma")}
    if np.isfinite(summ["d_gamma"][0]):
        j = jeffreys_summary(summ, {"missense": int(r["n_mis"]), "PTV": int(r["n_ptv"])}, draws=5000)
        if "d_gamma_jf_med" in j:
            r.update(dg_jf=j["d_gamma_jf_med"], dg_jf_q05=j["d_gamma_jf_q05"], dg_jf_q95=j["d_gamma_jf_q95"])
    med = pool.llr_p50.to_numpy(float)
    out = (med < mis.llr_p5.to_numpy(float)) | (med > mis.llr_p95.to_numpy(float))
    b, p = med < 0, med > 0
    r["cons_b"] = float(out[b].mean()) if b.any() else np.nan
    r["cons_p"] = float(out[p].mean()) if p.any() else np.nan
    return r


def option_name(s):
    b = s["bgate"] if s["bgate"] in ("none", "always") else f"{s['bgate']}>{s['bthr']:g}"
    p = s["pgate"] if s["pgate"] in ("none", "always") else f"{s['pgate']}>{s['pthr']:g}"
    return f"B:{b} | P:{p}{s.get('tag', '')}"


def grid(fit_dir, crit, mis_arm="mis_Ball", cfg="S1_m5_R20"):
    pool, mis = RL.load(fit_dir, cfg, "pool"), RL.load(fit_dir, cfg, mis_arm)
    pool, mis = [t[t.status.isna()] if "status" in t.columns else t for t in (pool, mis)]
    key = ["dataset", "row"]
    sel = (lambda t: t[t.csq.eq("missense") & (t.plp ^ t.blb) & t.llr_p50.notna()])
    j = sel(pool).merge(sel(mis), on=key, suffixes=("", "_m"), validate="one_to_one")
    specs = S.side_specs(nmin=5, nptv=5)
    rows, crits = [], {}
    for ds, g in j.groupby("dataset", sort=True):
        if ds not in crit:
            continue
        gp = g[[c for c in g.columns if not c.endswith("_m")]]
        gm = g[key + [c for c in g.columns if c.endswith("_m")]].rename(columns=lambda c: c[:-2] if c.endswith("_m") else c)
        c = real_gate_crit(crit[ds], gp, gm)
        crits[ds] = c
        isp = g.plp.to_numpy(bool)
        for bname, (lo, hi) in BOUNDS.items():
            lp, lm = conservative(gp, lo, hi), conservative(gm, lo, hi)
            base = cllr(lp, isp)
            for s in specs:
                ub, up = S.choose(s, c)
                l = combine(lm if ub else lp, lm if up else lp)
                v, vp, vb = cllr(l, isp)
                raw = cllr(l, isp, None)[0]
                rows.append(dict(dataset=ds, bounds=bname, option=option_name(s), bgate=s["bgate"], bthr=s["bthr"],
                                 pgate=s["pgate"], pthr=s["pthr"], nmin=s["nmin"], nptv=s["nptv"],
                                 nptv_b=s.get("nptv_b", 0), tag=s.get("tag", ""), use_b=ub, use_p=up,
                                 n_P=int(isp.sum()), n_B=int((~isp).sum()), ch=int((l != lp).sum()),
                                 cllr=v, cllr_P=vp, cllr_B=vb, cllr_raw=raw, d_cllr=v - base[0],
                                 d_cllr_P=vp - base[1], d_cllr_B=vb - base[2], det=float((l != 0).mean())))
    return pd.DataFrame(rows), pd.DataFrame.from_dict(crits, orient="index")


def summary(df, by=("bounds", "option"), nboot=2000, seed=0, tol=1e-3):
    """Per option: datasets equally weighted, mean d_cllr (and halves) with a dataset-bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    out = []
    for k, g in df.groupby(list(by), sort=False):
        d = g.dropna(subset=["d_cllr"])
        rec = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        rec.update(n_datasets=len(d), routed_b=int(d.use_b.sum()), routed_p=int(d.use_p.sum()))
        for col in ("d_cllr", "d_cllr_P", "d_cllr_B"):
            v = d[col].to_numpy(float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            bs = rng.choice(v, (nboot, len(v))).mean(1)
            rec.update({col: v.mean(), f"{col}_lo": np.percentile(bs, 2.5), f"{col}_hi": np.percentile(bs, 97.5)})
        rec.update(better=int((d.d_cllr < -tol).sum()), worse=int((d.d_cllr > tol).sum()), cllr=d.cllr.mean())
        out.append(rec)
    return pd.DataFrame(out)


REFS = {"pooled P/LP": ("pool", {"B/LB missense only": "pool_gmis_Bmis", "synonymous only": "pool_gmis_syn",
                                 "B/LB missense + synonymous": "pool_gmis_Bmis_syn", "all B/LB, no synonymous": "pool_gmis_Ball_b"}),
        "missense P/LP": ("mis_Ball", {"B/LB missense only": "mis", "synonymous only": "mis_syn",
                                       "B/LB missense + synonymous": "mis_Bmis_syn", "all B/LB, no synonymous": "mis_Ball_b"})}


def ref_compare(fit_dir, cfg="S1_m5_R20"):
    """Benign-reference options vs the production reference with the same P/LP (pool_gmis has pool's LR), on each
    dataset's OOB missense controls: Cllr at every bounds. One row per dataset x P/LP x reference x bounds; d_* vs
    the production reference. Caveat: B/LB-missense references are scored on B/LB missense controls that also
    define them (OOB, but the reference is fit to them in the other bootstraps)."""
    sel = (lambda t: t[t.csq.eq("missense") & (t.plp ^ t.blb) & t.llr_p50.notna()] if "csq" in t.columns else t.iloc[:0])
    rows = []
    for plp, (base_arm, refs) in REFS.items():
        base = sel(RL.load(fit_dir, cfg, base_arm))
        for ref, arm in refs.items():
            alt = sel(RL.load(fit_dir, cfg, arm))
            j = base.merge(alt, on=["dataset", "row"], suffixes=("", "_a"), validate="one_to_one")
            for ds, g in j.groupby("dataset", sort=True):
                isp = g.plp.to_numpy(bool)
                ga = g[[c for c in g.columns if c.endswith("_a")]].rename(columns=lambda c: c[:-2])
                for bname, (lo, hi) in BOUNDS.items():
                    b, a = cllr(conservative(g, lo, hi), isp), cllr(conservative(ga, lo, hi), isp)
                    rows.append(dict(dataset=ds, plp=plp, ref=ref, bounds=bname, n_P=int(isp.sum()), n_B=int((~isp).sum()),
                                     cllr=a[0], cllr_base=b[0], d_cllr=a[0] - b[0], d_cllr_P=a[1] - b[1], d_cllr_B=a[2] - b[2],
                                     prior=float(ga.prior.iloc[0]), prior_base=float(g.prior.iloc[0])))
    return pd.DataFrame(rows)


def main():
    from csq_analysis.recommend import load_crit
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--criteria", default="S1_m5_R20_full_20261204")
    ap.add_argument("--mis", default="mis_Ball")
    ap.add_argument("--tag", default="oob_full_20261204")
    ap.add_argument("--refs", action="store_true", help="benign-reference comparison instead of the gate grid")
    a = ap.parse_args()
    if a.refs:
        out = Path(a.fit_dir) / "metrics" / "recommend" / f"lr_refs_{a.tag}.csv.gz"
        r = ref_compare(a.fit_dir)
        r.to_csv(out, index=False)
        print(r.dataset.nunique(), "datasets ->", out)
        return
    crit = load_crit(a.fit_dir, a.criteria)
    df, cr = grid(a.fit_dir, crit, a.mis)
    out = Path(a.fit_dir) / "metrics" / "recommend"
    df.to_csv(out / f"lr_grid_{a.mis}_{a.tag}.csv.gz", index=False)
    cr.to_csv(out / f"lr_grid_crit_{a.tag}.csv")
    sm = summary(df)
    sm.to_csv(out / f"lr_grid_{a.mis}_{a.tag}_summary.csv", index=False)
    print(df.dataset.nunique(), "datasets,", len(sm), "option x bounds")


if __name__ == "__main__":
    main()

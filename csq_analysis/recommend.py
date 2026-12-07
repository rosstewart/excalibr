"""Real-data evidence for the recommendations: when to pool, which benign reference, strata vs standard refits.

Works on the out-of-bag control points of the final runs (metrics.py tables joined by compare.load), for both
methods with matched arms:
    method     pooled        missense P/LP, production benign ref    missense P/LP, B/LB-missense benign ref
    strata     strata:pool   strata:mis:mis_Ball                     strata:mis:mis
    standard   std:pool      std:mis:std_mis                         std:mis:std_misctl_bref
Routing rules (missense variants only; other consequences keep pooled points), as in csq_analysis.sim_routing:
    pool        pooled calibration for both directions
    always      missense calibration for both directions (when >= nmin missense P/LP)
    benign      benign points from the missense calibration, pathogenic points pooled
    path        pathogenic points from the missense calibration, benign points pooled
    proposed    benign points from the missense calibration (>= nmin missense P/LP); pathogenic points from it only
                when the one-sided KS (missense more severe) > ks with >= nptv PTV P/LP, else pooled
A variant whose two sources disagree in sign gets 0. Divergence statistics (|d_gamma|, one-sided KS) come from
csq_analysis.criteria on the strata fits; the KS is on raw scores, so it does not depend on the method.

    python -m csq_analysis.recommend <fit_dir> [--tag oob_complete_20261202]

Writes <fit_dir>/metrics/recommend/{per_dataset,agreement}_<mapping>_<tag>.csv, and, once the strata arm
pool_gmis (pooled P/LP, gnomAD missense prior) is calibrated, decompose_<mapping>_<tag>.csv: the pooled -> missense
change split into the prior's part and the P/LP composition's part per evidence direction (strata only).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import compare as Cm
from mv_analysis.strata_vs_standard import _metrics

ARMS = {"strata": {"pool": "strata:pool", "mis": "strata:mis:mis_Ball", "misB": "strata:mis:mis"},
        "standard": {"pool": "std:pool", "mis": "std:mis:std_mis", "misB": "std:mis:std_misctl_bref"}}
NMIN, NPTV, KS = 5, 5, 0.3


def combine(ben_src, path_src):
    ben, pat = np.minimum(ben_src, 0), np.maximum(path_src, 0)
    return np.where((ben < 0) & (pat > 0), 0, ben + pat)


def rules(g, arms, crit, nmin=NMIN, nptv=NPTV, ks=KS, mis_key="mis"):
    """{rule: points over the rows of g} for one dataset."""
    pool, mis = g[arms["pool"]].to_numpy(float), g[arms[mis_key]].to_numpy(float)
    ok = crit.get("n_plp_missense", 0) >= nmin
    k1 = crit.get("ks_mis_sev", np.nan)
    path_ok = ok and crit.get("n_plp_PTV", 0) >= nptv and np.isfinite(k1) and k1 > ks
    m = mis if ok else pool
    return {"pool": pool, "always": m, "benign": combine(m, pool), "path": combine(pool, m),
            "proposed": combine(m, mis if path_ok else pool)}, dict(routed_benign=ok, routed_path=path_ok)


def per_dataset(t, crit):
    sel = (t.plp | t.blb) & t.csq.eq("missense")
    rows = []
    for ds, g in t[sel].groupby("dataset", sort=True):
        c = crit.get(ds, {})
        lab = g.plp.to_numpy().astype(int)
        for method, arms in ARMS.items():
            for ref, key in (("production", "mis"), ("B/LB missense", "misB")):
                pts, info = rules(g, arms, c, mis_key=key)
                for r, p in pts.items():
                    if ref != "production" and r == "pool":
                        continue
                    m = _metrics(p, lab)
                    rows.append(dict(dataset=ds, method=method, benign_ref=ref, rule=r, **info,
                                     d_gamma=c.get("d_gamma_med", np.nan), ks_mis_sev=c.get("ks_mis_sev", np.nan),
                                     ks_ptv_sev=c.get("ks_ptv_sev", np.nan), n_plp_PTV=c.get("n_plp_PTV", np.nan),
                                     n_blb_mis=int((1 - lab).sum()), **m))
    return pd.DataFrame(rows)


def agreement(t):
    """Per dataset and arm: how often strata and standard give the same evidence to a missense control."""
    sel = (t.plp | t.blb) & t.csq.eq("missense")
    out = []
    for ds, g in t[sel].groupby("dataset", sort=True):
        for arm in ("pool", "mis", "misB"):
            a, b = g[ARMS["strata"][arm]].to_numpy(float), g[ARMS["standard"][arm]].to_numpy(float)
            out.append(dict(dataset=ds, arm=arm, n=len(g), same_points=float((a == b).mean()),
                            same_direction=float((np.sign(a) == np.sign(b)).mean()),
                            mean_abs_diff=float(np.abs(a - b).mean()),
                            opposite=int(((a > 0) & (b < 0) | (a < 0) & (b > 0)).sum())))
    return pd.DataFrame(out)


def with_pool_gmis(t, fit_dir, config, mapping, datasets_file=None, min_n=3):
    """t plus "strata:pool_gmis": missense variants scored by the pooled P/LP calibration with the gnomAD missense
    prior (out of bag), every other variant by strata:pool."""
    from csq_analysis import metrics as Mx
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(Path(fit_dir) / ROWS_FILE)
    rows = rows[rows.dataset.isin(t.dataset.unique())]
    p = Mx.points(fit_dir, config, mapping, rows, min_n, {"pool_gmis": {"missense": "pool_gmis"}}, oob=True)
    p = p[Cm.KEY + ["pool_gmis"]].rename(columns={"pool_gmis": "strata:pool_gmis"})
    return t.merge(p, on=Cm.KEY, how="left", validate="one_to_one")


def with_arms(t, fit_dir, config, mapping, arms, min_n=3):
    """t plus "strata:<arm>" columns: missense variants scored by each strata arm (out of bag), others by pool."""
    from csq_analysis import metrics as Mx
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(Path(fit_dir) / ROWS_FILE)
    rows = rows[rows.dataset.isin(t.dataset.unique())]
    p = Mx.points(fit_dir, config, mapping, rows, min_n, {a: {"missense": a} for a in arms}, oob=True)
    p = p[Cm.KEY + list(arms)].rename(columns={a: f"strata:{a}" for a in arms})
    return t.merge(p, on=Cm.KEY, how="left", validate="one_to_one")


def real_crit(c):
    """A real dataset's criteria in the form csq_analysis.sim_routing gates read (same estimators as the sim runs)."""
    from csq_analysis.sim_routing import implied_bias
    pb, bb = implied_bias(c.get("gamma_all_med", np.nan), c.get("gamma_missense_med", np.nan))
    return dict(dg=c.get("d_gamma_med", np.nan), n_mis=c.get("n_plp_missense", 0) or 0, n_ptv=c.get("n_plp_PTV", 0) or 0,
                ks_mis_sev=c.get("ks_mis_sev", np.nan), ks_ptv_sev=c.get("ks_ptv_sev", np.nan), ks_two=c.get("ks_two", np.nan),
                path_bias_pts=pb, ben_bias_pts=bb)


def real_conditions(crit, shift=None, ks_t=0.3, dg_t=0.1, nmin=NMIN, nptv=NPTV):
    """Per dataset condition labels from the estimates: detection (Δγ̂), severity (one-sided KS), benign shift
    (B/LB missense vs synonymous; benign_groups table) and assay context."""
    out = {}
    for ds, c in crit.items():
        r = real_crit(c)
        nm, npt = r["n_mis"] >= nmin, r["n_ptv"] >= nptv
        dg = r["dg"]
        cg = "not measurable" if not (nm and npt and np.isfinite(dg)) else (
            "missense detected less" if dg < -dg_t else "missense detected more" if dg > dg_t else "similar detection")
        a, b = r["ks_mis_sev"], r["ks_ptv_sev"]
        cs = "not measurable" if not (nm and npt and np.isfinite(a)) else (
            "missense more severe" if a > ks_t else "PTV more severe" if b > ks_t else "similar severity")
        out[ds] = dict(cond_gamma=cg, cond_sev=cs)
    o = pd.DataFrame.from_dict(out, orient="index")
    if shift is not None:
        s = shift.set_index("dataset")
        p, d = s.get("p_BLB_mis_vs_SYN"), s.get("sh_BLB_mis")
        cb = np.where(p.isna(), "not testable", np.where((p < 0.05) & (d > 0), "B/LB missense shifted abnormal",
                      np.where(p < 0.05, "B/LB missense shifted normal", "no benign shift")))
        o = o.join(pd.DataFrame({"cond_benign": cb, "context": s.context}, index=s.index), how="left")
    return o


def option_grid(t, crit, mapping, pool_col="strata:pool", mis_col="strata:mis:mis_Ball"):
    """Every sim_routing side option (side_specs) applied to each real dataset, as in the simulation: per side,
    points from the missense arm when its gate passes, else from the pooled arm; conflicts -> 0. Scored on
    out-of-bag missense controls (MV _metrics), with the paired SE of the change vs the pooled arm. Per-class MES
    (mes_plp on P/LP, mes_blb on B/LB; d_mes_* vs pooled) are kept beside MES 2:1: a side-specific change is judged
    on its own class."""
    from csq_analysis import sim_routing as S
    from mv_analysis.mes_selection import _paired_se
    rows = []
    specs = S.side_specs(nmin=NMIN, nptv=NPTV)
    for ds, g in t[(t.plp | t.blb) & t.csq.eq("missense")].groupby("dataset"):
        c = real_crit(crit.get(ds, {}))
        lab = g.plp.to_numpy().astype(int)
        pool, mis = g[pool_col].to_numpy(float), g[mis_col].to_numpy(float)
        base = _metrics(pool, lab)
        for s in specs:
            ub, up = S.choose(s, c)
            p = combine(mis if ub else pool, mis if up else pool)
            m = _metrics(p, lab)
            se = _paired_se(p, pool, lab)
            rows.append(dict(mapping=mapping, dataset=ds, bgate=s["bgate"], bthr=s["bthr"], pgate=s["pgate"],
                             pthr=s["pthr"], use_b=ub, use_p=up, d=m["mes21"] - base["mes21"],
                             z=(m["mes21"] - base["mes21"]) / se if se > 0 else 0.0, d_fn=m["fn"] - base["fn"],
                             d_fp=m["fp"] - base["fp"], d_det=m["determinate"] - base["determinate"],
                             d_mes_plp=m["mes_plp"] - base["mes_plp"], d_mes_blb=m["mes_blb"] - base["mes_blb"],
                             ch=int((p != pool).sum()),
                             **{k: m[k] for k in ("mes21", "mes_plp", "mes_blb", "fn", "fp", "determinate")}))
    return pd.DataFrame(rows)


def decompose(t, crit, mapping):
    """Per dataset (strata, missense controls): the pooled -> missense-only change split into the prior's part
    (pool -> pool_gmis) and the P/LP composition's part per direction (pool_gmis -> benign / pathogenic points from
    mis_Ball), plus the proposed rule relative to pool_gmis. Paired SE as compare.py."""
    from mv_analysis.mes_selection import _paired_se
    sel = (t.plp | t.blb) & t.csq.eq("missense")
    out = []
    for ds, g in t[sel].groupby("dataset", sort=True):
        c = crit.get(ds, {})
        lab = g.plp.to_numpy().astype(int)
        pool, pm, mis = (g[k].to_numpy(float) for k in ("strata:pool", "strata:pool_gmis", "strata:mis:mis_Ball"))
        ok = c.get("n_plp_missense", 0) >= NMIN
        m = mis if ok else pm
        k1 = c.get("ks_mis_sev", np.nan)
        path_ok = ok and c.get("n_plp_PTV", 0) >= NPTV and np.isfinite(k1) and k1 > KS
        steps = {"prior": (pool, pm), "benign_side": (pm, combine(m, pm)), "path_side": (pm, combine(pm, m)),
                 "proposed": (pm, combine(m, mis if path_ok else pm)), "proposed_vs_pool": (pool, combine(m, mis if path_ok else pm))}
        for step, (a, b) in steps.items():
            ma, mb = _metrics(a, lab), _metrics(b, lab)
            se = _paired_se(b, a, lab)
            out.append(dict(mapping=mapping, dataset=ds, step=step, d_mes21=mb["mes21"] - ma["mes21"],
                            z=(mb["mes21"] - ma["mes21"]) / se if se > 0 else 0.0, changed=int((a != b).sum()),
                            d_fn=mb["fn"] - ma["fn"], d_fp=mb["fp"] - ma["fp"], d_det=mb["determinate"] - ma["determinate"],
                            mes_from=ma["mes21"], mes_to=mb["mes21"], n_plp=int(lab.sum()), n_blb=int((1 - lab).sum()),
                            d_gamma=c.get("d_gamma_med", np.nan), ks_mis_sev=k1, ks_ptv_sev=c.get("ks_ptv_sev", np.nan),
                            n_plp_PTV=c.get("n_plp_PTV", np.nan), routed_path=path_ok))
    return pd.DataFrame(out)


def final_rule(t, crit, mapping, dg=0.1, nmin=NMIN, nptv=NPTV, ks=KS):
    """Recommended rules vs reference calibrations, per dataset (missense controls; t has strata:pool_gmis).
    Rules: 'gated' = benign points from missense P/LP when |d_gamma| > dg (>= nmin missense P/LP), pathogenic points
    from missense P/LP when one-sided KS > ks (>= nptv PTV P/LP), else pooled P/LP with the missense prior;
    'benign_gate' = the same without the pathogenic gate (pathogenic points always pooled)."""
    from mv_analysis.mes_selection import _paired_se
    res = []
    for ds, g in t[(t.plp | t.blb) & t.csq.eq("missense")].groupby("dataset"):
        c = crit.get(ds, {})
        lab = g.plp.to_numpy().astype(int)
        pool, pm, mis, std = (g[k].to_numpy(float) for k in ("strata:pool", "strata:pool_gmis", "strata:mis:mis_Ball", "std:pool"))
        d, k1 = c.get("d_gamma_med", np.nan), c.get("ks_mis_sev", np.nan)
        nm = c.get("n_plp_missense", 0) >= nmin
        bok = nm and np.isfinite(d) and abs(d) > dg
        pok = nm and c.get("n_plp_PTV", 0) >= nptv and np.isfinite(k1) and k1 > ks
        recs = {"gated": combine(mis if bok else pm, mis if pok else pm), "benign_gate": combine(mis if bok else pm, pm)}
        for rule, rec in recs.items():
            b = _metrics(rec, lab)
            for ref, x in (("strata pooled (all-gnomAD prior)", pool), ("production ExCALIBR", std), ("pooled, missense prior", pm)):
                a = _metrics(x, lab)
                se = _paired_se(rec, x, lab)
                res.append(dict(mapping=mapping, rule=rule, ref=ref, dataset=ds, routed_benign=bok, routed_path=pok,
                                d=b["mes21"] - a["mes21"], z=(b["mes21"] - a["mes21"]) / se if se > 0 else 0,
                                d_fn=b["fn"] - a["fn"], d_fp=b["fp"] - a["fp"], ch=int((x != rec).sum()),
                                fn_ref=a["fn"], fn_rec=b["fn"], fp_ref=a["fp"], fp_rec=b["fp"],
                                det_ref=a["determinate"], det_rec=b["determinate"]))
    return pd.DataFrame(res)


def assay_context(datasets):
    """{dataset: context} from the assay curation sheet (analysis.config.ASSAY_CURATION_CSV):
    endogenous   endogenous genome editing (SGE-like; splicing and NMD act)
    splicing     synthetic or genomic-fragment construct that the curation says detects splicing
    protein      synthetic target sequence that does not detect splicing (cDNA-like; synonymous = same protein)
    Provisional: the plan's validated assay-context table (config.ASSAY_CONTEXT) replaces this when it exists."""
    from analysis import config as acfg
    cur = pd.read_csv(acfg.ASSAY_CURATION_CSV, dtype=str)
    cur.columns = [c.strip() for c in cur.columns]
    by = {r["Dataset Name"].strip(): r for _, r in cur.iterrows()}
    out = {}
    for ds in datasets:
        r = by.get(ds, by.get(ds.replace("_clinvar_2018", "")))
        if r is None:
            out[ds] = "unknown"
            continue
        expr = str(r.get("Variant Expression Method") or "").lower()
        spl = str(r.get("Detects Splicing Variants?") or "").strip().lower() == "yes"
        out[ds] = "endogenous" if "endogenous" in expr else ("splicing" if spl or "exon" in expr else "protein")
    return out


def benign_groups(fit_dir, config="S1_m5_R20", mapping="tavtigian", min_n=3, datasets=None):
    """Per dataset: raw-score comparisons of the candidate benign anchors, and how often each group scores in the
    pooled calibration's pathogenic range (a symptom of mislabelled or splice-affected benign controls).
    Groups (never P/LP; conflicts dropped): BLB_mis, BLB_syn (non-splice-flagged), BLB_other (other non-missense
    B/LB), SYN (non-splice-flagged synonymous of any label, the strata synonymous reference), SYN_unl (same, not
    B/LB), SYN_splice (SpliceAI-flagged synonymous). KS two-sided with p-values for BLB_mis vs BLB_nonmis
    (BLB_syn + BLB_other), BLB_mis vs SYN, BLB_syn vs SYN_unl."""
    from scipy.stats import ks_2samp
    from src.assay_calibration.fit_utils.fit import assign_points
    from csq_analysis.calibrate import load
    from csq_analysis.fits import ROWS_FILE
    from csq_analysis import strata_uni as U
    rows = pd.read_pickle(Path(fit_dir) / ROWS_FILE)
    keep = datasets or [l.strip() for l in (Path(fit_dir) / "complete_20261202.txt").read_text().splitlines() if l.strip()]
    ctx = assay_context(keep)
    out = []
    for ds in keep:
        r = U.row_features(rows[rows.dataset == ds]).reset_index(drop=True)
        r = r[np.isfinite(r.score)]
        ok = ~(r.plp & r.blb)
        G = {"BLB_mis": r.blb & ok & r.csq.eq("missense"),
             "BLB_syn": r.blb & ok & r.syn & ~r.splice,
             "BLB_other": r.blb & ok & ~r.csq.eq("missense") & ~r.syn,
             "SYN": r.syn & ~r.splice & ~r.plp,
             "SYN_unl": r.syn & ~r.splice & ~r.plp & ~r.blb,
             "SYN_splice": r.syn & r.splice & ~r.plp}
        G["BLB_nonmis"] = G["BLB_syn"] | G["BLB_other"]
        cal = load(fit_dir, config, "pool", mapping, ds)
        rng = None
        if cal and cal.get("status") == "ok":
            rng = {int(k): [(float(a), float(b)) for a, b in v] for k, v in cal["point_ranges"].items() if v}
        pts = np.asarray(assign_points(r.score.to_numpy(float), rng), int) if rng else np.zeros(len(r), int)
        rec = dict(dataset=ds, context=ctx[ds])
        for g, m in G.items():
            m = m.to_numpy()
            rec[f"n_{g}"] = int(m.sum())
            rec[f"path_{g}"] = float((pts[m] > 0).mean()) if m.sum() else np.nan
        for a, b in (("BLB_mis", "BLB_nonmis"), ("BLB_mis", "SYN"), ("BLB_syn", "SYN_unl")):
            x, y = r.score[G[a]].to_numpy(), r.score[G[b]].to_numpy()
            if len(x) >= min_n and len(y) >= min_n:
                k = ks_2samp(x, y)
                rec[f"ks_{a}_vs_{b}"], rec[f"p_{a}_vs_{b}"] = k.statistic, k.pvalue
        out.append(rec)
    return pd.DataFrame(out)


def load_crit(fit_dir, label="S1_m5_R20"):
    c = pd.read_csv(Path(fit_dir) / "criteria" / f"{label}.csv")
    return {r["dataset"]: r for r in c.to_dict("records")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--config", default="S1_m5_R20")
    ap.add_argument("--tag", default="oob_complete_20261202")
    a = ap.parse_args()
    crit = load_crit(a.fit_dir, a.config)
    out = Path(a.fit_dir) / "metrics" / "recommend"
    out.mkdir(exist_ok=True)
    for mapping in ("tavtigian", "lp_anchored_lb50"):
        t, lost = Cm.load(a.fit_dir, a.config, mapping, a.tag)
        per = per_dataset(t, crit).assign(mapping=mapping)
        ag = agreement(t).assign(mapping=mapping)
        per.to_csv(out / f"per_dataset_{mapping}_{a.tag}.csv", index=False)
        ag.to_csv(out / f"agreement_{mapping}_{a.tag}.csv", index=False)
        if (Path(a.fit_dir) / "calib" / a.config / "pool_gmis").exists():
            dec = decompose(with_pool_gmis(t, a.fit_dir, a.config, mapping), crit, mapping)
            dec.to_csv(out / f"decompose_{mapping}_{a.tag}.csv", index=False)
        print(mapping, "datasets", per.dataset.nunique(), "dropped", lost)


if __name__ == "__main__":
    main()

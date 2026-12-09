"""Per-variant hypomorph probability from the fitted components (Ross 2026-12-09; replaces the subtraction / LP
construction of csq_analysis.hypomorph for this question).

Per bootstrap fit of the final strata model (shared skew-normal components phi_k):
    w_all   component weights of all assayed missense (EM over their scores, components fixed: the only estimate here)
    w_N     Ross's non-routed standard reference (B = all B/LB; C = mean of all B/LB and synonymous)
    w_P     routed P/LP (P/LP missense if >= 4, else pooled), d = max(0, w_P - w_N) its disease excess
    normal anchor  the component with the largest w_N weight (mean m_N)
    pathogenic ends  from the decided direction rule (P/LP excess at that end in >= half the fits; strata_direction_
                     wgate2 for the routed arm), so a dominant-negative end counts like a loss-of-function end
    per pathogenic end: main P/LP component s = the component on that side of m_N with the largest d;
                     hypomorph components = those on that side strictly between m_N and s; severe = s and beyond
    P(H | x) = sum_{k in hypomorph} w_all,k phi_k(x) / sum_k w_all,k phi_k(x); P(severe | x) likewise
Checks per fit: the reference's own weight on the hypomorph components (large -> the component is a shoulder of the
normal peak, not a hypomorph class) and the B/LB missense, P/LP and all-missense weights on them.
Lean: sign of the median over fits of the log LR the applicable calibration uses (routed: P/LP vs B/LB missense;
not routed: P/LP vs the standard reference). Evidence precision: its 5-95% interval over fits.
Labels for 0-point variants (points from that calibration at the production prior, OOB for controls):
    hypo_path / hypo_tol   P(H) >= 0.5, median log LR > 0 / <= 0
    underpowered           otherwise, if the 90% interval spans both 1/2.08 and 2.08 (Tavtigian supporting, prior 0.1)
    overlap                otherwise

    python -m csq_analysis.hypomorph_comp [datasets ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

from csq_analysis import config as C
from csq_analysis import hypomorph as H

REC = H.REC
TAG = "20261209"
FIGDIR = H.FIGDIR.parent / "hypomorph_comp_figs"
DIRECTION = H.F / "metrics/direction/strata_direction_wgate2_20261207.csv"
# routing per the candidate benign-side rule (n B/LB missense >= 8, score-level tilt > 0 in >= half the fits)
ROUTED = {"TSC2_IGVF", "GCK_Gersing_2024_abundance", "LDLR_Tabet_2025_uptake", "F9_Popp_2025_carboxy_F9_specific",
          "F9_Popp_2025_light_chain", "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018"}
ARM = {"A": "bref_misB_pp", "B": "bref_Ball_pp", "C": "bref_Ballsyn_pp"}


def sides(ds, n_pmis):
    d = pd.read_csv(DIRECTION)
    r = d[(d.dataset == ds) & (d.arm == ("mis_mp" if n_pmis >= 4 else "pool_mp"))].iloc[0]
    return [s for s, f in (("low", r.frac_excess_low), ("high", r.frac_excess_high)) if f >= 0.5]


def comp_sets(wN, d, mu, path_sides):
    """(hypomorph mask, severe mask) over components for one fit."""
    K = len(mu)
    n0 = int(np.argmax(wN))
    mN = mu[n0]
    hyp, sev = np.zeros(K, bool), np.zeros(K, bool)
    for s in path_sides:
        sg = -1.0 if s == "low" else 1.0
        on = (mu - mN) * sg > 0
        on[n0] = False
        if not on.any() or d[on].sum() <= 0:
            continue
        k = int(np.argmax(np.where(on, d, -np.inf)))
        dist, dk = np.abs(mu - mN), abs(mu[k] - mN)
        hyp |= on & (dist < dk)
        sev |= on & (dist >= dk)
    return hyp, sev


def one(ds, ref, rows_all, master):
    sys.path.insert(0, str(H.BREF))
    import bref_data as BD
    from csq_analysis import strata_uni as U
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    K, _ = C.dataset_k(ds)
    cfg = "S1_m5_R100" if ds in H.R100 else "S1_m5_R20"
    rec, _ = load_fits(H.F, cfg, ds)
    us, _ = layout(H.F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    M = dict(mis=np.asarray(us.composition("mis")), pool=np.asarray(us.composition("pool")),
             ref=np.asarray(us.composition("mis_Ball_b" if ref == "B" else "mis_Ball_syn")))
    n_pmis = int(M["mis"][0].sum())
    routed = ds in ROUTED
    path_sides = sides(ds, n_pmis)
    r = U.row_features(rows_all[rows_all.dataset == ds]).reset_index(drop=True)
    mis = r.csq.eq("missense").to_numpy(bool) & np.isfinite(r.score.to_numpy(float))
    xs = r.score.to_numpy(float)[mis]
    fits = [q.get(f"{K}c") for q in rec.values() if q]
    fits = [q for q in fits if q and "fit" in q]
    allp = np.array([np.asarray(q["fit"]["component_params"], float) for q in fits])
    grid = np.linspace(min(np.percentile(allp[:, :, 1] - 5 * allp[:, :, 2], 1), xs.min()),
                       max(np.percentile(allp[:, :, 1] + 5 * allp[:, :, 2], 99), xs.max()), 2000)
    pH, pS, llr, cH, cS, chk = [], [], [], [], [], []
    gd = {k: [] for k in ("P", "N", "B", "A", "cN", "cH", "cS", "L")}
    for q in fits:
        W = np.asarray(q["fit"]["weights"], float)
        prm = np.asarray(q["fit"]["component_params"], float)
        A, Rb = compose_weights(W, M["mis"]), compose_weights(W, M["ref"])
        okb, oks = H._ok(Rb[1]), H._ok(Rb[3])
        if not (okb or oks):
            continue
        wN = H._norm((Rb[1] + Rb[3]) / 2 if ref == "C" and okb and oks else (Rb[1] if okb else Rb[3]))
        wP = H._norm(A[0] if n_pmis >= 4 else compose_weights(W, M["pool"])[0])
        wB = H._norm(A[1])
        if wN is None or wP is None or (routed and wB is None):
            continue
        mu = skewnorm.mean(prm[:, 0], prm[:, 1], prm[:, 2])
        hyp, sev = comp_sets(wN, np.clip(wP - wN, 0, None), mu, path_sides)
        phx = np.array([skewnorm.pdf(xs, a, l, s) for a, l, s in prm])
        phg = np.array([skewnorm.pdf(grid, a, l, s) for a, l, s in prm])
        w_all = H.em(phx)
        fx, fg = np.maximum(w_all @ phx, H.TINY), np.maximum(w_all @ phg, H.TINY)
        pH.append((((w_all * hyp) @ phx) / fx).astype(np.float32))
        pS.append((((w_all * sev) @ phx) / fx).astype(np.float32))
        cH.append((((w_all * hyp) @ phg) / fg).astype(np.float32))
        cS.append((((w_all * sev) @ phg) / fg).astype(np.float32))
        wb = wB if routed else wN
        for k_, v_ in (("P", wP @ phg), ("N", wN @ phg), ("B", wB @ phg if wB is not None else np.full(len(grid), np.nan)),
                       ("A", w_all @ phg), ("cN", (w_all * ~(hyp | sev)) @ phg), ("cH", (w_all * hyp) @ phg),
                       ("cS", (w_all * sev) @ phg),
                       ("L", np.log(np.maximum(wP @ phg, H.TINY)) - np.log(np.maximum(wb @ phg, H.TINY)))):
            gd[k_].append(v_.astype(np.float32))
        llr.append((np.log(np.maximum(wP @ phx, H.TINY)) - np.log(np.maximum(wb @ phx, H.TINY))).astype(np.float32))
        chk.append((hyp.sum(), wN[hyp].sum(), (wB[hyp].sum() if wB is not None else np.nan), wP[hyp].sum(),
                    w_all[hyp].sum(), w_all[sev].sum()))
    pH, pS, llr, chk = np.array(pH), np.array(pS), np.array(llr), np.array(chk)
    out = r.loc[mis, ["variant_id", "score", "plp", "blb", "vus", "gnomad_maf"]].reset_index(drop=True)
    out.insert(0, "dataset", BD.display_name(ds).replace("_", " "))
    out["p_H"], out["p_S"] = np.median(pH, axis=0), np.median(pS, axis=0)
    out["p_N"] = 1 - out.p_H - out.p_S
    out["llr_med"], out["llr_p5"], out["llr_p95"] = (np.median(llr, axis=0), np.percentile(llr, 5, axis=0),
                                                     np.percentile(llr, 95, axis=0))
    arm = ARM["A" if routed else ref]
    for m, _ in BD.MAPS:
        p = BD.oob_points(BD.cal(arm, m, ds), r)
        out[f"points_{m}"] = p[mis] if p is not None else np.nan
        out[f"label_{m}"] = label(out, out[f"points_{m}"])
    hc = out.variant_id.str.extract(r"_(?:[^_]+)_(?:[^_]+)_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")[0]
    mm = master[master.Dataset == ds.replace("_clinvar_2018", "")].drop_duplicates("hgvs_c").set_index("hgvs_c")["hgvs_p"]
    out["protein"] = hc.map(mm).map(H.one_letter)
    med = np.median(chk, axis=0)
    summ = dict(dataset=out.dataset.iloc[0], K=K, routed=routed, ref=ref, pathogenic_ends="+".join(path_sides),
                n_fits=len(chk), share_fits_with_hypomorph_comp=float((chk[:, 0] > 0).mean()),
                ref_weight_on_H=float(med[1]), blbmis_weight_on_H=float(med[2]), plp_weight_on_H=float(med[3]),
                all_missense_weight_on_H=float(med[4]), all_missense_weight_severe=float(med[5]), n_missense=len(out))
    for m, _ in BD.MAPS:
        vc = out[f"label_{m}"].value_counts()
        for lab in ("hypo_path", "hypo_tol", "underpowered", "overlap"):
            summ[f"{m}_{lab}"] = int(vc.get(lab, 0))
        summ[f"{m}_scored_pH_ge_0.5"] = int(((out[f"points_{m}"] != 0) & (out.p_H >= 0.5)).sum())
    gd = {k: np.array(v) for k, v in gd.items()}
    cur = dict(grid=grid, xs=xs, pH=np.median(np.array(cH), axis=0), pS=np.median(np.array(cS), axis=0),
               L_med=np.median(gd["L"], axis=0), L_p5=np.percentile(gd["L"], 5, axis=0),
               L_p95=np.percentile(gd["L"], 95, axis=0))
    for k in ("P", "N", "B", "A"):
        cur[f"{k}_med"] = np.nanmedian(gd[k], axis=0)
        cur[f"{k}_lo"], cur[f"{k}_hi"] = np.nanpercentile(gd[k], 10, axis=0), np.nanpercentile(gd[k], 90, axis=0)
    for k in ("cN", "cH", "cS"):
        cur[k] = np.median(gd[k], axis=0)
    FIGDIR.mkdir(exist_ok=True)
    np.savez_compressed(FIGDIR / f"curves_{BD.key(ds)}.npz", **cur)
    figure(ds, out.dataset.iloc[0], r, ref, routed, n_pmis >= 4, cur, summ)
    return out, summ


def label(out, pts):
    lab = np.where(pts != 0, "scored", "")
    zero = (pts == 0).to_numpy()
    hyp = (out.p_H >= 0.5).to_numpy()
    hp = (out.llr_med > 0).to_numpy()
    lab = np.where(zero & hyp & hp, "hypo_path", lab)
    lab = np.where(zero & hyp & ~hp, "hypo_tol", lab)
    wide = ((out.llr_p5 <= -H.LR_SUP) & (out.llr_p95 >= H.LR_SUP)).to_numpy()
    lab = np.where(zero & ~hyp & wide, "underpowered", lab)
    lab = np.where(zero & ~hyp & ~wide, "overlap", lab)
    return np.where(~np.isfinite(pts), "no_points", lab)


def figure(ds, name, r, ref, routed, mis_plp, cur, summ):
    from csq_analysis import hypomorph_plot as HP
    BD = HP.bref()
    G = BD.groups(r)
    grid = cur["grid"]
    rl = "all B/LB" if ref == "B" else "avg(all B/LB, synonymous)"
    fits = [("P/LP", "#FF4500", cur["P_med"], cur["P_lo"], cur["P_hi"]),
            (rl, "#6b6b6b", cur["N_med"], cur["N_lo"], cur["N_hi"]),
            ("B/LB missense", "#1D5F9E", cur["B_med"], cur["B_lo"], cur["B_hi"])]
    decomp = [("wild-type-like components", "#3A9A4A", cur["cN"]), ("hypomorph components", "#C08A00", cur["cH"]),
              ("severe (main P/LP component and beyond)", "#B5122E", cur["cS"])]
    probs = [("P(wild-type-like)", "#3A9A4A", 1 - cur["pH"] - cur["pS"], "-"), ("P(hypomorph)", "#C08A00", cur["pH"], "-"),
             ("P(severe)", "#B5122E", cur["pS"], "-")]
    arm = ARM["A" if routed else ref]
    hyp = cur["pH"] >= 0.5
    lean = cur["L_med"] > 0
    wide = (cur["L_p5"] <= -H.LR_SUP) & (cur["L_p95"] >= H.LR_SUP)
    strips = []
    for m, ml in BD.MAPS:
        pts = HP.grid_points(arm, m, ds, grid)
        strips.append((f"points, {ml}", "points", pts))
        strips.append((f"label, {ml}", "labels", None if pts is None else HP.grid_labels(pts, hyp, lean, wide)))
    lr = "P/LP vs B/LB missense" if routed else f"P/LP vs {rl}"
    note = (f"{'routed (B/LB missense reference)' if routed else 'not routed (' + rl + ')'}; pathogenic end(s): "
            f"{summ['pathogenic_ends']}; lean = sign of median log LR ({lr}). Weight on hypomorph components: "
            f"reference {summ['ref_weight_on_H']:.2f}, B/LB missense {summ['blbmis_weight_on_H']:.2f}, "
            f"P/LP {summ['plp_weight_on_H']:.2f}, all missense {summ['all_missense_weight_on_H']:.2f} "
            f"(fits with one: {summ['share_fits_with_hypomorph_comp']:.0%})")
    HP.draw(FIGDIR / f"hypomorph_comp_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}.png",
            f"{name}: component-probability hypomorph label", grid, cur["xs"],
            HP.control_sets(r, G, ref, pooled=not mis_plp), fits, decomp, None, probs, strips, note)


def validate(mapping="lp_anchored"):
    """gnomAD presence per label and dataset; TP53: NCI germline r21 (% LFS families, age, somatic count) per label,
    Spearman of P(H) with each among missense P/LP + VUS with carriers, and the reduced-penetrance cohort labels."""
    from scipy.stats import spearmanr
    from mv_analysis import tp53_rpv_validation as V
    o = pd.read_csv(REC / f"hypomorph_comp_{TAG}.csv", low_memory=False)
    col = f"label_{mapping}"
    o["grp"] = np.where(o[f"points_{mapping}"] >= 1, "pathogenic points",
                        np.where(o[f"points_{mapping}"] <= -1, "benign points", o[col]))
    gen = (o.assign(in_gnomad=o.gnomad_maf.fillna(0) > 0).groupby(["dataset", "grp"])
           .agg(n=("score", "size"), pct_in_gnomad=("in_gnomad", lambda v: 100 * v.mean())).reset_index())
    gen.to_csv(REC / f"hypomorph_comp_{TAG}_validation_general.csv", index=False)
    _, _, per = V._germline()
    train, low = V._rpv_sets()
    rp = train | low
    trows, corr, rpv = [], [], []
    for ds, x in o[o.dataset.str.startswith("TP53")].groupby("dataset"):
        x = x.join(per, on="protein")
        for g, y in x.groupby("grp"):
            f = y[y.n_families.fillna(0) > 0]
            trows.append(dict(dataset=ds, group=g, n=len(y), n_in_germline_db=len(f),
                              families=int(f.n_families.sum()) if len(f) else 0,
                              pct_families_lfs=100 * np.average(f.share_lfs, weights=f.n_families) if len(f) else np.nan,
                              median_age=f.median_age.median() if len(f) else np.nan,
                              median_somatic=y.somatic_count.median(), n_rpv=int(y.protein.isin(rp).sum())))
        f = x[x.n_families.fillna(0) > 0]
        for met in ("share_lfs", "median_age"):
            z = f[["p_H", met]].dropna()
            rr = spearmanr(z.p_H, z[met]) if len(z) > 5 else (np.nan, np.nan)
            corr.append(dict(dataset=ds, metric=met, n=len(z), spearman=float(rr[0]), p=float(rr[1])))
        z = x[["p_H", "somatic_count"]].dropna()
        rr = spearmanr(z.p_H, z.somatic_count)
        corr.append(dict(dataset=ds, metric="somatic_count", n=len(z), spearman=float(rr[0]), p=float(rr[1])))
        for v in sorted(rp):
            y = x[x.protein == v]
            if len(y):
                rpv.append(dict(dataset=ds, variant=v, score=float(y.score.iloc[0]),
                                points=float(y[f"points_{mapping}"].iloc[0]), group=y.grp.iloc[0],
                                p_N=float(y.p_N.iloc[0]), p_H=float(y.p_H.iloc[0]), p_S=float(y.p_S.iloc[0])))
    for nm, d in (("tp53", trows), ("tp53_corr", corr), ("tp53_rpv", rpv)):
        pd.DataFrame(d).to_csv(REC / f"hypomorph_comp_{TAG}_validation_{nm}.csv", index=False)
    return gen, pd.DataFrame(trows), pd.DataFrame(corr), pd.DataFrame(rpv)


def main(only=None):
    rows = pd.read_pickle(C.ANNOT / "rows.pkl")
    t = pd.read_csv(REC / "bref_tilt_region_20261208.csv").set_index("dataset")
    master = pd.read_csv("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz",
                         sep="\t", usecols=["Dataset", "hgvs_c", "hgvs_p"], dtype=str)
    outs, summ = [], []
    for ds in (only or H.DATASETS):
        o, s = one(ds, t.loc[ds, "ref"], rows, master)
        outs.append(o)
        summ.append(s)
        print(json.dumps(s), flush=True)
    pd.concat(outs).to_csv(REC / f"hypomorph_comp_{TAG}.csv", index=False)
    pd.DataFrame(summ).to_csv(REC / f"hypomorph_comp_{TAG}_by_dataset.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--validate"]:
        validate()
    else:
        main(sys.argv[1:] or None)

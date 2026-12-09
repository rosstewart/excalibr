"""Per-variant hypomorph label (prototype; Ross 2026-12-09).

A 0-point variant can be indeterminate because its score sits in a hypomorphic range (between wild-type-like and
truncation-like) or because the evidence is poorly known. This splits the two, and splits the hypomorphic range into a
tolerated-leaning and a pathogenic-leaning part (Ross: the pathogenic-leaning ones matter more).

Per bootstrap fit of the final strata model (shared skew-normal components, per-group weights), with the same
subtraction construction as f_D for the gamma estimate:
    N       wild-type-like: Ross's non-routed standard reference (B = all B/LB; C = mean of all B/LB and synonymous)
    S       truncation-like: d_ptv = norm max(0, w_Pptv - w_N)   (< 4 P/LP PTVs: the d_mis component farthest from N)
    H_tol   tolerated hypomorph: norm max(0, w_Bmis - w_N)
    H_path  pathogenic-leaning hypomorph: norm max(0, d_mis - d_ptv), d_mis = norm max(0, w_Pmis - w_N)
Both hypomorph excesses are restricted to components whose mean lies strictly between N's and S's means (hypomorph =
reduced function toward truncation, not a different mechanism past N). Class proportions over {N, H_tol, H_path, S}: EM over all assayed missense scores with the class densities fixed.
Per variant: median over fits of each class posterior; P(H) = P(H_tol) + P(H_path). Evidence precision: 5-95% interval
over fits of log LR = log f_P - log f_Bmis (routed calibration's LR shape; pooled P/LP if < 4 P/LP missense).

Labels for 0-point variants of the routed calibration (bref_misB_pp, production prior, OOB for controls):
    hypo_path   P(H) >= 0.5 and P(H_path) >  P(H_tol)
    hypo_tol    P(H) >= 0.5 and P(H_tol)  >= P(H_path)
    underpowered  otherwise, if the LR 90% interval spans both 1/2.08 and 2.08 (Tavtigian supporting at prior 0.1)
    overlap     otherwise
Definition 2 (label-light; Ross 2026-12-09: if PTV and missense P/LP look alike, H_path ~ 0 although VUS may hold
pathogenic-leaning hypomorphs): w_all = EM component weights of all assayed missense; max alpha_N + alpha_S s.t.
alpha_N w_N + alpha_S w_S <= w_all; H_any = residual on components between N and S (residual elsewhere reported as
'other'); P(H_any | x) = (H_any weights @ phi(x)) / (w_all @ phi(x)); lean by the sign of the median routed log LR.
With K components and two fixed shapes, K = 2 (or both shapes covering every component) leaves no residual.
Identifiability: median Bhattacharyya coefficient between f_Htol and f_Hpath; >= 0.9 -> the class split is not
identifiable (both excesses on the same components, e.g. one intermediate component at K = 3), and the lean comes from
the sign of the median routed log LR instead (column lean_source).

    python -m csq_analysis.hypomorph [datasets ...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

from csq_analysis import config as C

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
BREF = Path("/tmp/claude-9996/-home-rcstewart-exCALIBR/32036f78-48fd-4171-a682-ba397e58233c/scratchpad/reco_page/bref")
FIGDIR = BREF.parent.parent / "hypomorph_figs"
TAG = "20261209"
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
DATASETS = ["TSC2_IGVF", "GCK_Gersing_2024_abundance", "LDLR_Tabet_2025_uptake", "F9_Popp_2025_carboxy_F9_specific",
            "F9_Popp_2025_light_chain", "TP53_Giacomelli_2018_p53null_Nutlin3_clinvar_2018",
            "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018"]
CLASSES = ("N", "H_tol", "H_path", "S")
LR_SUP = np.log(2.08)
TINY = 1e-300
BC_MAX = 0.9
AA = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G", His="H", Ile="I", Leu="L", Lys="K",
          Met="M", Phe="F", Pro="P", Ser="S", Thr="T", Trp="W", Tyr="Y", Val="V", Ter="*")


def _norm(v):
    v = np.clip(np.nan_to_num(v), 0, None)
    s = v.sum()
    return v / s if s > 0 else None


def _ok(w):
    return w is not None and np.isfinite(w).all() and w.sum() > 0


def em(f, n_iter=500, tol=1e-8):
    """Class proportions with fixed densities f (C, n); classes with no density keep proportion 0."""
    live = np.isfinite(f).all(axis=1) & (f.sum(axis=1) > 0)
    a = live / live.sum()
    for _ in range(n_iter):
        num = a[:, None] * f
        den = np.maximum(num.sum(axis=0), TINY)
        new = (num / den).mean(axis=1)
        if np.abs(new - a).max() < tol:
            a = new
            break
        a = new
    return a


def bhattacharyya(f1, f2, dx):
    return float(np.sqrt(np.maximum(f1, 0) * np.maximum(f2, 0)).sum() * dx)


def class_weights(W, M, ref, n_ptv, prm):
    from src.assay_calibration.fit_utils.strata import compose_weights
    A = compose_weights(W, M["mis"])
    Rb = compose_weights(W, M["ref"])
    okb, oks = _ok(Rb[1]), _ok(Rb[3])
    if not (okb or oks):
        return None
    wN = (Rb[1] + Rb[3]) / 2 if ref == "C" and okb and oks else (Rb[1] if okb else Rb[3])
    wN = _norm(wN)
    wPm, wBm = _norm(A[0]), _norm(A[1])
    if wPm is None or wBm is None:
        return None
    d_mis = _norm(wPm - wN)
    htol = _norm(wBm - wN)
    if n_ptv >= 4:
        wPt = _norm(compose_weights(W, M["ptv"])[0])
        d_ptv = _norm(wPt - wN) if wPt is not None else None
        s_src = "ptv"
    else:
        d_ptv = None
        s_src = "farthest"
    if d_ptv is None and d_mis is not None:
        # truncation-like proxy: the pathogenic-excess component farthest from N's mean
        mu = skewnorm.mean(prm[:, 0], prm[:, 1], prm[:, 2])
        k = int(np.argmax(np.where(d_mis > 0, np.abs(mu - wN @ mu), -np.inf)))
        d_ptv = np.eye(len(wN))[k]
        s_src = "farthest"
    hpath = _norm(d_mis - d_ptv) if d_mis is not None and d_ptv is not None else None
    # hypomorph = reduced function toward truncation: keep only components whose mean lies strictly between N's and
    # S's means (drops e.g. dominant-negative missense mass on the far side of N from truncations, TP53 WT Nutlin3)
    n_between = None
    if d_ptv is not None:
        mu = skewnorm.mean(prm[:, 0], prm[:, 1], prm[:, 2])
        mN, mS = float(wN @ mu), float(d_ptv @ mu)
        between = ((mu - mN) * (mS - mN) > 0) & (np.abs(mu - mN) < np.abs(mS - mN))
        n_between = int(between.sum())
        htol = _norm(htol * between) if htol is not None else None
        hpath = _norm(hpath * between) if hpath is not None else None
    return dict(n_between=n_between, N=wN, H_tol=htol, H_path=hpath, S=d_ptv, Pmis=wPm, Bmis=wBm, s_src=s_src)


def h_any(phx, wN, wS, prm):
    """Label-light hypomorph (definition 2): assayed-missense mass that neither N nor S explains.
    w_all = EM component weights of all assayed missense (components fixed); max alpha_N + alpha_S subject to
    alpha_N w_N + alpha_S w_S <= w_all (the subtraction idea with two shapes); residual on components strictly between
    N and S = H_any, elsewhere = O (another mechanism, e.g. past N). Returns (w_all, alpha_N, alpha_S, w_Hany, eta_b,
    eta_o) with w_Hany unnormalised (mass eta_b)."""
    from scipy.optimize import linprog
    w_all = em(phx)
    if wS is None:
        return None
    res = linprog(c=[-1.0, -1.0], A_ub=np.stack([wN, wS], axis=1), b_ub=w_all, bounds=[(0, None), (0, None)],
                  method="highs")
    if not res.success:
        return None
    aN, aS = res.x
    resid = np.clip(w_all - aN * wN - aS * wS, 0, None)
    mu = skewnorm.mean(prm[:, 0], prm[:, 1], prm[:, 2])
    mN, mS = float(wN @ mu), float(wS @ mu)
    between = ((mu - mN) * (mS - mN) > 0) & (np.abs(mu - mN) < np.abs(mS - mN))
    wb = resid * between
    return w_all, float(aN), float(aS), wb, float(wb.sum()), float((resid * ~between).sum())


def one(ds, ref, rows_all, master):
    sys.path.insert(0, str(BREF))
    import bref_data as BD
    from csq_analysis import strata_uni as U
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    K, _ = C.dataset_k(ds)
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    rec, _ = load_fits(F, cfg, ds)
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    M = dict(mis=np.asarray(us.composition("mis")), ptv=np.asarray(us.composition("ptv_Ball_b")),
             pool=np.asarray(us.composition("pool")),
             ref=np.asarray(us.composition("mis_Ball_b" if ref == "B" else "mis_Ball_syn")))
    n_pmis, n_ptv = int(M["mis"][0].sum()), int(M["ptv"][0].sum())
    r = U.row_features(rows_all[rows_all.dataset == ds]).reset_index(drop=True)
    G = BD.groups(r)
    mis = r.csq.eq("missense").to_numpy(bool) & np.isfinite(r.score.to_numpy(float))
    xs = r.score.to_numpy(float)[mis]
    fits = [q.get(f"{K}c") for q in rec.values() if q]
    fits = [q for q in fits if q and "fit" in q]
    allp = np.array([np.asarray(q["fit"]["component_params"], float) for q in fits])
    grid = np.linspace(min(np.percentile(allp[:, :, 1] - 5 * allp[:, :, 2], 1), xs.min()),
                       max(np.percentile(allp[:, :, 1] + 5 * allp[:, :, 2], 99), xs.max()), 2000)
    dx = grid[1] - grid[0]
    post, llr, props, bcs, curves, s_src, hyp_any = [], [], [], [], [], set(), []
    p2, c2, eta2 = [], [], []
    gd = {k: [] for k in ("P", "N", "B", "dN", "dHt", "dHp", "dS", "d2", "L")}
    for q in fits:
        W = np.asarray(q["fit"]["weights"], float)
        prm = np.asarray(q["fit"]["component_params"], float)
        cw = class_weights(W, M, ref, n_ptv, prm)
        if cw is None:
            continue
        s_src.add(cw["s_src"])
        hyp_any.append(cw["H_tol"] is not None or cw["H_path"] is not None)
        phx = np.array([skewnorm.pdf(xs, a, l, s) for a, l, s in prm])
        phg = np.array([skewnorm.pdf(grid, a, l, s) for a, l, s in prm])
        fx = np.array([cw[c] @ phx if cw[c] is not None else np.zeros(len(xs)) for c in CLASSES])
        fg = np.array([cw[c] @ phg if cw[c] is not None else np.zeros(len(grid)) for c in CLASSES])
        a = em(fx)
        num = a[:, None] * fx
        post.append((num / np.maximum(num.sum(axis=0), TINY)).astype(np.float32))
        ng = a[:, None] * fg
        curves.append((ng / np.maximum(ng.sum(axis=0), TINY)).astype(np.float32))
        props.append(a)
        if cw["H_tol"] is not None and cw["H_path"] is not None:
            bcs.append(bhattacharyya(fg[1], fg[2], dx))
        ha = h_any(phx, cw["N"], cw["S"], prm)
        if ha is not None:
            w_all, aN, aS, wb, eb, eo = ha
            fall_x, fall_g = np.maximum(w_all @ phx, TINY), np.maximum(w_all @ phg, TINY)
            p2.append(((wb @ phx) / fall_x).astype(np.float32))
            c2.append(((wb @ phg) / fall_g).astype(np.float32))
            eta2.append((aN, aS, eb, eo))
        wp = cw["Pmis"] if n_pmis >= 4 else _norm(compose_weights(W, M["pool"])[0])
        gP, gB = wp @ phg, cw["Bmis"] @ phg
        for k_, v_ in (("P", gP), ("N", cw["N"] @ phg), ("B", gB), ("dN", a[0] * fg[0]), ("dHt", a[1] * fg[1]),
                       ("dHp", a[2] * fg[2]), ("dS", a[3] * fg[3]),
                       ("d2", wb @ phg if ha is not None else np.full(len(grid), np.nan)),
                       ("L", np.log(np.maximum(gP, TINY)) - np.log(np.maximum(gB, TINY)))):
            gd[k_].append(np.asarray(v_, np.float32))
        llr.append((np.log(np.maximum(wp @ phx, TINY)) - np.log(np.maximum(cw["Bmis"] @ phx, TINY))).astype(np.float32))
    post, llr, props = np.array(post), np.array(llr), np.array(props)
    med = np.median(post, axis=0)                       # (C, n)
    lo, hi = np.percentile(llr, 5, axis=0), np.percentile(llr, 95, axis=0)
    bc = float(np.median(bcs)) if bcs else np.nan
    split_ok = bool(np.isfinite(bc) and bc < BC_MAX)
    out = r.loc[mis, ["variant_id", "score", "plp", "blb", "vus", "gnomad_maf"]].reset_index(drop=True)
    out.insert(0, "dataset", BD.display_name(ds).replace("_", " "))
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = med[i]
    out["p_H"] = out.p_H_tol + out.p_H_path
    out["llr_p5"], out["llr_p95"], out["llr_med"] = lo, hi, np.median(llr, axis=0)
    for m, _ in BD.MAPS:
        p = BD.oob_points(BD.cal("bref_misB_pp", m, ds), r)
        out[f"points_{m}"] = p[mis] if p is not None else np.nan
        out[f"label_{m}"] = label(out, out[f"points_{m}"], split_ok)
    out["lean_source"] = "class split" if split_ok else "log LR sign"
    eta2 = np.array(eta2) if eta2 else np.full((1, 4), np.nan)
    out["p_Hany"] = np.median(np.array(p2), axis=0) if p2 else np.nan
    for m, _ in BD.MAPS:
        out[f"label2_{m}"] = label2(out, out[f"points_{m}"])
    # protein change for the TP53 validation
    hc = out.variant_id.str.extract(r"_(?:[^_]+)_(?:[^_]+)_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")[0]
    mm = master[master.Dataset == ds.replace("_clinvar_2018", "")].drop_duplicates("hgvs_c").set_index("hgvs_c")["hgvs_p"]
    out["protein"] = hc.map(mm).map(one_letter)
    summ = dict(dataset=out.dataset.iloc[0], ref=ref, K=K, n_fits=len(props), n_missense=len(out), n_plp_mis=n_pmis,
                n_plp_ptv=n_ptv, s_from="/".join(sorted(s_src)), share_fits_with_hypomorph=float(np.mean(hyp_any)), bc_Htol_Hpath=bc, split_identifiable=split_ok,
                **{f"prop_{c}": float(np.median(props[:, i])) for i, c in enumerate(CLASSES)},
                def2_alpha_N=float(np.median(eta2[:, 0])), def2_alpha_S=float(np.median(eta2[:, 1])),
                def2_eta_Hany=float(np.median(eta2[:, 2])), def2_eta_other=float(np.median(eta2[:, 3])),
                def2_share_fits_Hany_gt_0p01=float(np.mean(eta2[:, 2] > 0.01)))
    for m, _ in BD.MAPS:
        vc = out[f"label_{m}"].value_counts()
        for lab in ("scored", "hypo_path", "hypo_tol", "underpowered", "overlap"):
            summ[f"{m}_{lab}"] = int(vc.get(lab, 0))
        v2 = out[f"label2_{m}"].value_counts()
        for lab in ("hypo_path", "hypo_tol", "underpowered", "overlap"):
            summ[f"{m}_def2_{lab}"] = int(v2.get(lab, 0))
        z = out[f"points_{m}"] == 0
        h1 = out[f"label_{m}"].isin(["hypo_path", "hypo_tol"]) & z
        h2 = out[f"label2_{m}"].isin(["hypo_path", "hypo_tol"]) & z
        summ[f"{m}_hypo_both"], summ[f"{m}_hypo_def1_only"], summ[f"{m}_hypo_def2_only"] = (
            int((h1 & h2).sum()), int((h1 & ~h2).sum()), int((~h1 & h2).sum()))
    gd = {k: np.array(v) for k, v in gd.items()}
    cur = dict(grid=grid, xs=xs, post=np.median(np.array(curves), axis=0),
               p2=np.median(np.array(c2), axis=0) if c2 else np.full(len(grid), np.nan),
               L_med=np.median(gd["L"], axis=0), L_p5=np.percentile(gd["L"], 5, axis=0),
               L_p95=np.percentile(gd["L"], 95, axis=0), split_ok=split_ok)
    for k in ("P", "N", "B"):
        cur[f"{k}_med"] = np.median(gd[k], axis=0)
        cur[f"{k}_lo"], cur[f"{k}_hi"] = np.percentile(gd[k], 10, axis=0), np.percentile(gd[k], 90, axis=0)
    for k in ("dN", "dHt", "dHp", "dS", "d2"):
        cur[k] = np.nanmedian(gd[k], axis=0)
    FIGDIR.mkdir(exist_ok=True)
    np.savez_compressed(FIGDIR / f"curves_{BD.key(ds)}.npz", **cur)
    figure(ds, BD.display_name(ds).replace("_", " "), r, ref, n_pmis >= 4, cur, summ)
    return out, summ


def label(out, pts, split_ok):
    lab = np.where(pts != 0, "scored", "")
    hyp = (out.p_H >= 0.5).to_numpy()
    zero = (pts == 0).to_numpy()
    # lean: the class split where identifiable, else the sign of the routed log LR (P/LP vs B/LB missense)
    hp = (out.p_H_path > out.p_H_tol).to_numpy() if split_ok else (out.llr_med > 0).to_numpy()
    lab = np.where(zero & hyp & hp, "hypo_path", lab)
    lab = np.where(zero & hyp & ~hp, "hypo_tol", lab)
    wide = ((out.llr_p5 <= -LR_SUP) & (out.llr_p95 >= LR_SUP)).to_numpy()
    lab = np.where(zero & ~hyp & wide, "underpowered", lab)
    lab = np.where(zero & ~hyp & ~wide, "overlap", lab)
    lab = np.where(~np.isfinite(pts), "no_points", lab)
    return lab


def label2(out, pts):
    """Definition 2 labels for 0-point variants: P(H_any) >= 0.5, lean by the sign of the median routed log LR."""
    lab = np.where(pts != 0, "scored", "")
    zero = (pts == 0).to_numpy()
    hyp = (out.p_Hany >= 0.5).to_numpy()
    hp = (out.llr_med > 0).to_numpy()
    lab = np.where(zero & hyp & hp, "hypo_path", lab)
    lab = np.where(zero & hyp & ~hp, "hypo_tol", lab)
    wide = ((out.llr_p5 <= -LR_SUP) & (out.llr_p95 >= LR_SUP)).to_numpy()
    lab = np.where(zero & ~hyp & wide, "underpowered", lab)
    lab = np.where(zero & ~hyp & ~wide, "overlap", lab)
    return np.where(~np.isfinite(pts), "no_points", lab)


def one_letter(p):
    if not isinstance(p, str):
        return None
    m = re.search(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?$", p)
    if not m or m.group(1) not in AA or m.group(3) not in AA:
        return None
    return f"{AA[m.group(1)]}{m.group(2)}{AA[m.group(3)]}"


def figure(ds, name, r, ref, mis_plp, cur, summ):
    from csq_analysis import hypomorph_plot as HP
    BD = HP.bref()
    G = BD.groups(r)
    grid, post, split_ok = cur["grid"], cur["post"], bool(cur["split_ok"])
    rl = "all B/LB" if ref == "B" else "avg(all B/LB, synonymous)"
    fits = [("P/LP", "#FF4500", cur["P_med"], cur["P_lo"], cur["P_hi"]),
            (rl, "#6b6b6b", cur["N_med"], cur["N_lo"], cur["N_hi"]),
            ("B/LB missense", "#1D5F9E", cur["B_med"], cur["B_lo"], cur["B_hi"])]
    decomp = [("N: wild-type-like (reference)", "#3A9A4A", cur["dN"]), ("H_tol: B/LB missense excess", "#E3C45A", cur["dHt"]),
              ("H_path: P/LP missense excess not at PTVs", "#B8860B", cur["dHp"]),
              ("S: truncation-like (PTV excess)", "#B5122E", cur["dS"])]
    col = dict(N="#3A9A4A", H_tol="#E3C45A", H_path="#B8860B", S="#B5122E")
    probs = [(f"P({c})", col[c], post[i], "-") for i, c in enumerate(CLASSES)]
    probs.append(("P(hypomorph), label-light (def. 2)", "#222222", cur["p2"], "--"))
    hyp1 = (post[1] + post[2]) >= 0.5
    lean1 = (post[2] > post[1]) if split_ok else (cur["L_med"] > 0)
    hyp2 = np.nan_to_num(cur["p2"]) >= 0.5
    lean2 = cur["L_med"] > 0
    wide = (cur["L_p5"] <= -LR_SUP) & (cur["L_p95"] >= LR_SUP)
    strips = []
    for m, ml in BD.MAPS:
        pts = HP.grid_points("bref_misB_pp", m, ds, grid)
        strips.append((f"points, {ml}", "points", pts))
        strips.append((f"label def. 1, {ml}", "labels", None if pts is None else HP.grid_labels(pts, hyp1, lean1, wide)))
        strips.append((f"label def. 2, {ml}", "labels", None if pts is None else HP.grid_labels(pts, hyp2, lean2, wide)))
    note = (f"points: routed calibration (B/LB missense reference); class shapes vs {rl}; S from "
            f"{summ['s_from']}; lean: {'class split' if split_ok else 'sign of median log LR (P/LP vs B/LB missense), class split not identifiable'}; "
            f"fits with a between component: {summ['share_fits_with_hypomorph']:.0%}")
    HP.draw(FIGDIR / f"hypomorph_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}.png",
            f"{name}: hypomorph label, subtraction (def. 1) and label-light (def. 2)", grid, cur["xs"],
            HP.control_sets(r, G, ref, pooled=not mis_plp), fits, decomp,
            ("def. 2 hypomorph mass (residual on between components)", "#222222", cur["d2"]), probs, strips, note)


def main(only=None):
    rows = pd.read_pickle(C.ANNOT / "rows.pkl")
    t = pd.read_csv(REC / "bref_tilt_region_20261208.csv").set_index("dataset")
    master = pd.read_csv("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz",
                         sep="\t", usecols=["Dataset", "hgvs_c", "hgvs_p"], dtype=str)
    outs, summ = [], []
    for ds in (only or DATASETS):
        o, s = one(ds, t.loc[ds, "ref"], rows, master)
        outs.append(o)
        summ.append(s)
        print(s, flush=True)
    pd.concat(outs).to_csv(REC / f"hypomorph_{TAG}.csv", index=False)
    pd.DataFrame(summ).to_csv(REC / f"hypomorph_{TAG}_by_dataset.csv", index=False)


GROUPS = [("pathogenic points", lambda o, m: o[f"points_{m}"] >= 1), ("hypo, pathogenic-leaning", None),
          ("hypo, tolerated-leaning", None), ("overlap", None), ("underpowered", None),
          ("benign points", lambda o, m: o[f"points_{m}"] <= -1)]
LAB = {"hypo, pathogenic-leaning": "hypo_path", "hypo, tolerated-leaning": "hypo_tol", "overlap": "overlap",
       "underpowered": "underpowered"}


def _group_masks(o, m, col):
    out = {}
    for g, f in GROUPS:
        out[g] = f(o, m) if f else (o[col] == LAB[g])
    return out


def validate(mapping="lp_anchored"):
    """Independent checks per label. TP53: NCI TP53 Database germline r21 (per-variant family-weighted % LFS, median
    age at diagnosis, somatic count; mv_analysis.tp53_rpv_validation loaders), curated reduced-penetrance cohorts,
    ClinVar low-penetrance records (the MV session's cache). All: gnomAD presence / AF, ClinVar 2025 VUS and
    conflicting share (master dataframe)."""
    import json
    from scipy.stats import spearmanr, mannwhitneyu
    from mv_analysis import tp53_rpv_validation as V
    o = pd.read_csv(REC / f"hypomorph_{TAG}.csv", low_memory=False)
    master = pd.read_csv("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz",
                         sep="\t", usecols=["Dataset", "hgvs_c", "clinvar_sig_2025"], dtype=str)
    o["hgvs_c"] = o.variant_id.str.extract(r"_(?:[^_]+)_(?:[^_]+)_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")[0]
    cv = master.drop_duplicates(["hgvs_c"]).set_index("hgvs_c")["clinvar_sig_2025"]
    o["clinvar"] = o.hgvs_c.map(cv).fillna("")
    rows = []
    for ds, x in o.groupby("dataset"):
        for defn, col in (("def1", f"label_{mapping}"), ("def2", f"label2_{mapping}")):
            for g, msk in _group_masks(x, mapping, col).items():
                y = x[msk]
                af = y.gnomad_maf.fillna(0)
                rows.append(dict(dataset=ds, definition=defn, group=g, n=len(y),
                                 pct_in_gnomad=100 * (af > 0).mean() if len(y) else np.nan,
                                 median_af_if_present=af[af > 0].median() if (af > 0).any() else np.nan,
                                 pct_clinvar_vus=100 * y.clinvar.str.contains("Uncertain").mean() if len(y) else np.nan,
                                 pct_clinvar_conflicting=100 * y.clinvar.str.contains("Conflicting").mean() if len(y) else np.nan))
    gen = pd.DataFrame(rows)
    gen.to_csv(REC / f"hypomorph_{TAG}_validation_general.csv", index=False)
    # TP53
    _, _, per = V._germline()
    train, low = V._rpv_sets()
    rp = train | low
    cl = json.loads(Path("/data/ross/assay_calibration/multivariate/paper_v2_models/final/figures_excl_labelseq_card11/"
                         "tp53_rpv/clinvar_tp53_low_penetrance.json").read_text())
    lowpen = {pc.strip() for c in cl if "low penetrance" in (c.get("classification") or "").lower()
              or "risk" in (c.get("classification") or "").lower() for pc in (c.get("protein_change") or "").split(",")}
    trows, corr, rpv_rows = [], [], []
    for ds, x in o[o.dataset.str.startswith("TP53")].groupby("dataset"):
        x = x.join(per, on="protein")
        for defn, col, pcol in (("def1", f"label_{mapping}", "p_H"), ("def2", f"label2_{mapping}", "p_Hany")):
            for g, msk in _group_masks(x, mapping, col).items():
                y = x[msk]
                f = y[y.n_families.fillna(0) > 0]
                trows.append(dict(dataset=ds, definition=defn, group=g, n=len(y), n_in_germline_db=len(f),
                                  families=int(f.n_families.sum()) if len(f) else 0,
                                  pct_families_lfs=100 * np.average(f.share_lfs, weights=f.n_families) if len(f) else np.nan,
                                  median_age=f.median_age.median() if len(f) else np.nan,
                                  median_somatic=y.somatic_count.median(),
                                  n_rpv=int(y.protein.isin(rp).sum()), n_clinvar_lowpen=int(y.protein.isin(lowpen).sum())))
            f = x[x.n_families.fillna(0) > 0]
            for met in ("share_lfs", "median_age", "somatic_count"):
                z = f[[pcol, met]].dropna() if met != "somatic_count" else x[[pcol, met]].dropna()
                rr = spearmanr(z[pcol], z[met]) if len(z) > 5 else (np.nan, np.nan)
                corr.append(dict(dataset=ds, definition=defn, score=pcol, metric=met, n=len(z),
                                 spearman=float(rr[0]), p=float(rr[1])))
            isr = x.protein.isin(rp)
            corr.append(dict(dataset=ds, definition=defn, score=pcol, metric="RPV vs other missense P/LP",
                             n=int(isr.sum()), spearman=np.nan,
                             p=float(mannwhitneyu(x.loc[isr, pcol], x.loc[~isr & x.plp.astype(bool), pcol]).pvalue)
                             if isr.any() else np.nan,
                             rpv_median=float(x.loc[isr, pcol].median()) if isr.any() else np.nan,
                             plp_median=float(x.loc[~isr & x.plp.astype(bool), pcol].median())))
        for v in sorted(rp | lowpen):
            y = x[x.protein == v]
            if len(y):
                rpv_rows.append(dict(dataset=ds, variant=v, in_rpv_cohort=v in rp, clinvar_lowpen=v in lowpen,
                                     score=float(y.score.iloc[0]), points=float(y[f"points_{mapping}"].iloc[0]),
                                     label_def1=y[f"label_{mapping}"].iloc[0], label_def2=y[f"label2_{mapping}"].iloc[0],
                                     p_N=float(y.p_N.iloc[0]), p_H=float(y.p_H.iloc[0]), p_Hany=float(y.p_Hany.iloc[0]),
                                     p_S=float(y.p_S.iloc[0])))
    pd.DataFrame(trows).to_csv(REC / f"hypomorph_{TAG}_validation_tp53.csv", index=False)
    pd.DataFrame(corr).to_csv(REC / f"hypomorph_{TAG}_validation_tp53_corr.csv", index=False)
    pd.DataFrame(rpv_rows).to_csv(REC / f"hypomorph_{TAG}_validation_tp53_rpv.csv", index=False)
    return gen, pd.DataFrame(trows), pd.DataFrame(corr), pd.DataFrame(rpv_rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--validate"]:
        validate()
    else:
        main(sys.argv[1:] or None)

"""Benign reference framework: real-data diagnostics (plan 2026-12-09, Step 1).

"Abnormal" throughout = positive points from standard production ExCALIBR (Ross 2026-12-09): out of bag for the
production controls (analysis.discovery.load_all_variants + plot_common.effective_points, cached by
csq_analysis.prelim.production_variants), and the production calibration's point ranges for every other row.
"Benign evidence" = negative points.

Parts (run with --parts):
  points   production points for every assayed row (cache)                                   -> cache/prod_points_rows.pkl
  stars    1b: ClinVar review status as a label-noise signal, release-matched (ClinVar 2025 for the 2025 datasets,
           2018 for BRCA1 / PTEN / MSH2 / TP53), 0-star B/LB included as a held-out group     -> bref_framework_stars_*.csv
  syn      1c: synonymous with positive points by splice_measure, SpliceAI bin and position; recall / precision of
           the SpliceAI 0.2 flag                                                               -> bref_framework_syn_*.csv
  contam   1a / 1d / 1e: component-space contamination of each benign sample, bootstrap precision of the reference
           options, and the weighting options (composition only, existing final strata fits)  -> bref_framework_*.csv

Usage: python -m csq_analysis.bref_framework --parts points stars syn
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import config as C

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
TAG = "20261210"
MASTER = Path("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz")
PROD_CAL = Path("/data/ross/assay_calibration/exc_pp_clinvar2025_calib")
BENIGN_SIG = {"Benign", "Likely benign", "Benign/Likely benign"}
PATH_SIG = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
STARS = {"no assertion criteria provided": 0, "no assertion provided": 0, "no classification provided": 0,
         "criteria provided, single submitter": 1, "criteria provided, conflicting classifications": 1,
         "criteria provided, conflicting interpretations": 1,
         "criteria provided, multiple submitters, no conflicts": 2, "reviewed by expert panel": 3,
         "practice guideline": 4}
HGVS = re.compile(r"_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")


def display(ds):
    return ds.replace("_clinvar_2018", "")


def release(ds):
    return "2018" if ds.endswith("_clinvar_2018") else "2025"


# ── production points for every row ──────────────────────────────────────────────────────────────────────────────

def _prod_ranges(ds):
    """Production point ranges of the selected model (analysis.discovery picks; same files as the manuscript)."""
    from analysis import config as acfg
    from analysis.discovery import discover_outputs
    global _DISC
    try:
        _DISC
    except NameError:
        _DISC = discover_outputs(Path(acfg.OUTPUT_DIR))
    tree, ms, cals = _DISC
    c = cals.get(ds, {}).get("default", {})
    if not c:
        return None
    k = ms.get(ds)
    keys = [x for x in c if k is not None and x.startswith(f"{k}c")] or sorted(c)
    j = json.load(open(c[keys[0]]))
    rg = {int(a): [(float(lo), float(hi)) for lo, hi in v] for a, v in j["point_ranges"].items() if v}
    return rg


def production_points_rows():
    """Every assayed row of the canonical datasets with production points: OOB (effective) points for the production
    controls, the production point ranges for the rest. Cached."""
    f = C.CACHE / "prod_points_rows.pkl"
    if f.exists():
        return pd.read_pickle(f)
    from csq_analysis.annotate import load_rows
    from csq_analysis.prelim import production_variants
    from src.assay_calibration.fit_utils.fit import assign_points
    rows = load_rows()
    rows = rows[rows.dataset.isin(C.canonical_datasets())].reset_index(drop=True)
    pv = production_variants()
    pv = pv.drop_duplicates(["dataset", "variant_id"]).set_index(["dataset", "variant_id"]).points
    out, agree = [], []
    for ds, r in rows.groupby("dataset", sort=False):
        r = r.copy()
        rg = _prod_ranges(ds)
        x = r.score.to_numpy(float)
        p = np.full(len(r), np.nan)
        if rg is not None:
            fin = np.isfinite(x)
            p[fin] = np.asarray(assign_points(x[fin], rg), float) if fin.any() else p[fin]
        r["points_inbag"] = p
        idx = pd.MultiIndex.from_arrays([r.dataset, r.variant_id])
        oob = pv.reindex(idx).to_numpy(float)
        r["points_oob"] = oob
        r["points"] = np.where(np.isfinite(oob), oob, p)
        r["points_source"] = np.where(np.isfinite(oob), "oob", np.where(np.isfinite(p), "ranges", "none"))
        both = np.isfinite(oob) & np.isfinite(p)
        agree.append((ds, int(both.sum()), float(np.mean(np.sign(oob[both]) == np.sign(p[both]))) if both.any()
                      else np.nan, rg is None))
        out.append(r)
    v = pd.concat(out, ignore_index=True)
    a = pd.DataFrame(agree, columns=["dataset", "n_controls", "sign_agree_oob_vs_inbag", "no_ranges"])
    a.to_csv(C.CACHE / "prod_points_rows_check.csv", index=False)
    fn = int((v.plp & ~v.blb & (v.points_oob < 0)).sum())
    fp = int((v.blb & ~v.plp & (v.points_oob > 0)).sum())
    print(f"production points: {len(v)} rows; check FN {fn} / FP {fp} (production 586 / 255); "
          f"median sign agreement OOB vs in-bag {a.sign_agree_oob_vs_inbag.median():.3f}; "
          f"datasets without ranges: {int(a.no_ranges.sum())}")
    v.to_pickle(f)
    return v


# ── ClinVar review status (release-matched) ───────────────────────────────────────────────────────────────────────

def master_clinvar():
    m = pd.read_csv(MASTER, sep="\t", low_memory=False,
                    usecols=["Dataset", "hgvs_c", "transcript_pos", "clinvar_sig_2025", "clinvar_star_2025",
                             "clinvar_sig_2018", "clinvar_star_2018", "splice_measure", "hgvs_p"])
    return m.drop_duplicates(["Dataset", "hgvs_c"])


def _protein_level(mm, rel):
    """Per protein change: the ClinVar record with a benign / pathogenic significance and the most stars (amino-acid
    level libraries carry one codon per protein change, and their labels come from any nucleotide change giving it)."""
    x = mm[["hgvs_p", f"clinvar_sig_{rel}", f"clinvar_star_{rel}"]].dropna(subset=["hgvs_p"]).copy()
    x.columns = ["hgvs_p", "sig", "status"]
    x["bp"] = x.sig.isin(BENIGN_SIG | PATH_SIG)
    x["st"] = x.status.map(STARS).fillna(-1)
    x = x.sort_values(["hgvs_p", "bp", "st"], ascending=[True, False, False]).drop_duplicates("hgvs_p")
    return x.set_index("hgvs_p")


def attach_clinvar(v, m):
    """Release-matched ClinVar significance and stars per row: by dataset + transcript:c. HGVS, else (rows whose own
    nucleotide change has no ClinVar record) by the protein change (cv_match = 'nt' / 'protein')."""
    parts = []
    for ds, r in v.groupby("dataset", sort=False):
        rel = release(ds)
        mm = m[m.Dataset == display(ds)]
        mc = mm.set_index("hgvs_c")
        h = r.variant_id.str.extract(HGVS)[0]
        sig = h.map(mc[f"clinvar_sig_{rel}"])
        status = h.map(mc[f"clinvar_star_{rel}"])
        pl = _protein_level(mm, rel)
        hp = h.map(mc["hgvs_p"])
        # protein-level fallback only for production controls (labelled through their protein change); other rows
        # keep their own nucleotide change, so distinct synonymous / missense codons are never conflated
        miss = sig.isna() & (r.blb | r.plp).to_numpy()
        sig = sig.where(~miss, hp.map(pl.sig))
        status = status.where(~miss, hp.map(pl.status))
        r = r.assign(hgvs_c=h.to_numpy(), hgvs_p=hp.to_numpy(), cv_sig=sig.to_numpy(), cv_status=status.to_numpy(),
                     cv_match=np.where(miss & sig.notna(), "protein", np.where(sig.notna(), "nt", "none")),
                     cpos=pd.to_numeric(h.map(mc["transcript_pos"]), errors="coerce").to_numpy(),
                     splice_measure=(mm.splice_measure.dropna().iloc[0] if mm.splice_measure.notna().any()
                                     else np.nan),
                     release=rel)
        parts.append(r)
    v = pd.concat(parts, ignore_index=True)
    v["stars"] = v.cv_status.map(STARS)
    v["cv_benign"] = v.cv_sig.isin(BENIGN_SIG)
    v["cv_path"] = v.cv_sig.isin(PATH_SIG)
    return v


def _cmh(sub, group_col, a, b):
    """Mantel-Haenszel common odds ratio (and test) of positive points, group a vs b, stratified by dataset."""
    from statsmodels.stats.contingency_tables import StratifiedTable
    tabs = []
    for _, d in sub[sub[group_col].isin([a, b])].groupby("dataset"):
        t = np.array([[((d[group_col] == g) & d.abn).sum(), ((d[group_col] == g) & ~d.abn).sum()] for g in (a, b)],
                     float)
        if (t.sum(axis=1) > 0).all() and t[:, 0].sum() > 0 and t[:, 1].sum() > 0:
            tabs.append(t)
    if not tabs:
        return np.nan, np.nan, 0
    st = StratifiedTable(tabs)
    return float(st.oddsratio_pooled), float(st.test_null_odds().pvalue), len(tabs)


def stars(v):
    """1b. Positive-points share of release-matched ClinVar benign variants by review status (0-star = held out of
    the production controls) and consequence; negative-points share of P/LP by status. Stratified odds ratios."""
    v = v[np.isfinite(v.points)].copy()
    v["abn"] = v.points > 0
    v["ben_ev"] = v.points < 0
    v["star_grp"] = v.stars.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    rows = []
    for side, sel, stat in (("benign", v.cv_benign & ~v.cv_path, "abn"), ("pathogenic", v.cv_path & ~v.cv_benign,
                                                                          "ben_ev")):
        s = v[sel]
        for csq in ["all", "missense", "synonymous", "splice", "intronic", "PTV", "other"]:
            if csq == "all":
                x = s
            elif csq == "other":
                x = s[~s.csq.isin(["missense", "synonymous", "splice", "intronic", "PTV"])]
            else:
                x = s[s.csq == csq]
            for g in ["0", "1", "2", "3+"]:
                y = x[x.star_grp == g]
                if not len(y):
                    continue
                rows.append(dict(side=side, csq=csq, stars=g, n=len(y), n_datasets=y.dataset.nunique(),
                                 share_protein_match=float((y.cv_match == "protein").mean()),
                                 share_wrong_side=float(y[stat].mean()), n_wrong_side=int(y[stat].sum()),
                                 in_controls=float((y.blb if side == "benign" else y.plp).mean()),
                                 points_source_oob=float((y.points_source == "oob").mean())))
    tab = pd.DataFrame(rows)
    tests = []
    for side, sel, stat in (("benign", v.cv_benign & ~v.cv_path, "abn"), ("pathogenic", v.cv_path & ~v.cv_benign,
                                                                           "ben_ev")):
        s = v[sel].assign(abn=v[sel][stat])
        for csq in ["all", "missense", "synonymous"]:
            x = s if csq == "all" else s[s.csq == csq]
            for a, b in (("0", "1"), ("1", "2"), ("1", "3+"), ("2", "3+")):
                orr, p, k = _cmh(x, "star_grp", a, b)
                tests.append(dict(side=side, csq=csq, a=a, b=b, mh_odds_ratio=orr, p=p, n_datasets=k))
    return tab, pd.DataFrame(tests)


def synonymous(v):
    """1c. Synonymous with positive points by splice_measure x SpliceAI bin x position; flag recall / precision."""
    s = v[(v.csq == "synonymous") & np.isfinite(v.points) & ~v.plp].copy()
    s["abn"] = s.points > 0
    s["sai_bin"] = pd.cut(s.spliceai_max.fillna(0), [-1, 0.05, 0.1, 0.2, 1.01],
                          labels=["0-0.05", "0.05-0.1", "0.1-0.2", ">0.2"])
    s["pos"] = np.where(s.cpos <= 150, "c.1-150", "c.>150")
    s["label"] = np.where(s.blb, "B/LB", "unlabelled")
    rows = []
    for keys, g in s.groupby(["splice_measure", "sai_bin", "label"], observed=True):
        rows.append(dict(zip(["splice_measure", "spliceai", "label"], keys), n=len(g), n_datasets=g.dataset.nunique(),
                         share_abnormal=float(g.abn.mean()), n_abnormal=int(g.abn.sum())))
    for keys, g in s.groupby(["splice_measure", "pos"], observed=True):
        rows.append(dict(splice_measure=keys[0], spliceai="any", label=f"position {keys[1]}", n=len(g),
                         n_datasets=g.dataset.nunique(), share_abnormal=float(g.abn.mean()), n_abnormal=int(g.abn.sum())))
    # B/LB missense reference rate, split by the SpliceAI flag (splice-altering missense in splice-measuring assays)
    bm = v[v.blb & ~v.plp & (v.csq == "missense") & np.isfinite(v.points)]
    for (sm, fl), g in bm.groupby([bm.splice_measure, bm.spliceai_max.fillna(0) > 0.2]):
        rows.append(dict(splice_measure=sm, spliceai=">0.2" if fl else "<=0.2", label="B/LB missense (reference)",
                         n=len(g), n_datasets=g.dataset.nunique(), share_abnormal=float((g.points > 0).mean()),
                         n_abnormal=int((g.points > 0).sum())))
    tab = pd.DataFrame(rows)
    flag = []
    for sm, g in s.groupby("splice_measure"):
        f = g.spliceai_max.fillna(0) > 0.2
        tp = int((f & g.abn).sum())
        flag.append(dict(splice_measure=sm, n=len(g), n_abnormal=int(g.abn.sum()), n_flagged=int(f.sum()),
                         recall=tp / max(int(g.abn.sum()), 1), precision=tp / max(int(f.sum()), 1),
                         abnormal_share_flagged=float(g.abn[f].mean()) if f.any() else np.nan,
                         abnormal_share_unflagged=float(g.abn[~f].mean())))
    per_ds = (s[s.splice_measure == "Yes"].assign(flag=lambda d: d.spliceai_max.fillna(0) > 0.2)
              .groupby("dataset").apply(lambda g: pd.Series(dict(
                  n=len(g), n_abnormal=int(g.abn.sum()), n_flagged=int(g.flag.sum()),
                  abnormal_flagged=int((g.abn & g.flag).sum()), abnormal_unflagged=int((g.abn & ~g.flag).sum()))))
              .reset_index())
    per_ds["dataset"] = per_ds.dataset.map(display)
    return tab, pd.DataFrame(flag), per_ds


# ── 1a / 1d / 1e: component space, existing final strata fits (composition only) ─────────────────────────────────

R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
XS = (0.0, 0.25, 0.5, 0.75, 1.0)          # weight on all B/LB in X * w_B + (1 - X) * w_S (0.5 = production "avg" = C)


def _norm(v):
    v = np.clip(np.nan_to_num(np.asarray(v, float)), 0, None)
    t = v.sum()
    return v / t if t > 0 else None


def sample_masks(r):
    """Row masks of the benign samples (row_features rows of one dataset)."""
    ok = ~(r.plp & r.blb)
    syn = r.syn & ~r.plp
    mis = r.csq.eq("missense")
    return {"P/LP (pooled)": r.plp & ok,
            "B/LB all": r.blb & ok,
            "B/LB missense": r.blb & ok & mis,
            "B/LB synonymous": r.blb & ok & r.csq.eq("synonymous"),
            "B/LB other": r.blb & ok & ~mis & ~r.csq.eq("synonymous"),
            "synonymous (reference)": syn & ~r.splice,
            "synonymous unlabelled": syn & ~r.splice & ~r.blb,
            "flagged synonymous": syn & r.splice,
            "common gnomAD missense": r.proxy & ~r.blb}


def _row_M(us, mask):
    st = us.stratum
    m = np.asarray(mask, bool) & (st >= 0)
    return np.bincount(st[m], minlength=len(us.names)).astype(float)[None, :]


def _contam(wS, d):
    """Max-canonical (AlphaMax-style) contamination bound of sample weights wS by the pathogenic-excess direction d:
    the largest eta with wS - eta * d >= 0 componentwise."""
    if wS is None or d is None:
        return np.nan
    k = d > 1e-9
    return float(min(1.0, np.min(wS[k] / d[k]))) if k.any() else np.nan


def one_component(ds):
    from scipy.stats import skewnorm
    from csq_analysis import strata_uni as U
    from csq_analysis.annotate import load_rows
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    st = production_settings(ds)
    K, bm = st["K"], st["benign_method"]
    rec, _ = load_fits(F, cfg, ds)
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    r = us.rows
    masks = sample_masks(r)
    Ms = {k: _row_M(us, m) for k, m in masks.items()}
    n = {k: int(np.asarray(m, bool)[us.stratum >= 0].sum()) for k, m in masks.items()}
    fits = [q.get(f"{K}c") for q in rec.values() if q]
    fits = [q for q in fits if q and "fit" in q]
    x = r.score.to_numpy(float)
    xm = x[np.isfinite(x) & r.csq.eq("missense").to_numpy(bool)]
    eta = {k: [] for k in masks if k != "P/LP (pooled)"}
    exc = {k: [] for k in eta}
    W_B, W_S, LL = [], [], {X: [] for X in XS}
    LL_pool = []
    for q in fits:
        W = np.asarray(q["fit"]["weights"], float)
        prm = np.asarray(q["fit"]["component_params"], float)
        w = {k: (_norm(compose_weights(W, M)[0]) if M.sum() > 0 else None) for k, M in Ms.items()}
        wB, wS = w["B/LB all"], w["synonymous (reference)"]
        if bm == "avg" and wB is not None and wS is not None:
            wref = _norm(wB + wS)
        elif bm == "synonymous" and wS is not None:
            wref = wS
        else:
            wref = wB if wB is not None else wS
        wP = w["P/LP (pooled)"]
        d = _norm(np.maximum(0, wP - wref)) if wP is not None and wref is not None else None
        for k in eta:
            eta[k].append(_contam(w[k], d))
            # shape-free excess: sample mass above the reference on the pathogenic-excess components
            exc[k].append(float(np.maximum(0, w[k] - wref)[d > 1e-9].sum()) if w[k] is not None and d is not None
                          else np.nan)
        if wB is None or wS is None or wP is None:
            continue
        W_B.append(wB)
        W_S.append(wS)
        ph = np.array([skewnorm.pdf(xm, a, l, sc) for a, l, sc in prm])
        lp = np.log(np.maximum(wP @ ph, 1e-300))
        for X in XS:
            LL[X].append(lp - np.log(np.maximum((X * wB + (1 - X) * wS) @ ph, 1e-300)))
        # W2 pooled: count-weighted union of B/LB and the synonymous reference (overlap counted once)
        Mu = _row_M(us, masks["B/LB all"] | masks["synonymous (reference)"])
        LL_pool.append(lp - np.log(np.maximum(_norm(compose_weights(W, Mu)[0]) @ ph, 1e-300)))
    out = dict(dataset=display(ds), K=K, production_benign_method=bm, n_fits=len(fits),
               **{f"n_{k}": v for k, v in n.items()})
    for k, v in eta.items():
        a = np.array(v, float)
        out[f"eta_{k}_med"] = float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
        out[f"eta_{k}_p5"] = float(np.nanpercentile(a, 5)) if np.isfinite(a).any() else np.nan
        out[f"eta_{k}_p95"] = float(np.nanpercentile(a, 95)) if np.isfinite(a).any() else np.nan
    for k, v in exc.items():
        a = np.array(v, float)
        out[f"excess_{k}_med"] = float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
    if W_B:
        WB, WS = np.array(W_B), np.array(W_S)
        vB, vS = float(WB.var(axis=0).sum()), float(WS.var(axis=0).sum())
        dlt = float(((WB.mean(0) - WS.mean(0)) ** 2).sum())
        d2 = max(0.0, dlt - vB - vS)
        xstar = (vS + d2) / (vB + vS + d2) if (vB + vS + d2) > 0 else 0.5
        out.update(var_B=vB, var_S=vS, sqdiff_BS=dlt, delta2=d2, X_star=xstar,
                   X_pooled=n["B/LB all"] / max(1, n["B/LB all"] + n["synonymous (reference)"]))
        L = {X: np.array(v) for X, v in LL.items()}
        Lp = np.array(LL_pool)
        for X in XS:
            out[f"llr_width_X{X}"] = float(np.median(np.percentile(L[X], 95, 0) - np.percentile(L[X], 5, 0)))
            out[f"llr_absdiff_vs_C_X{X}"] = float(np.median(np.abs(np.median(L[X], 0) - np.median(L[0.5], 0))))
        out["llr_width_pooled"] = float(np.median(np.percentile(Lp, 95, 0) - np.percentile(Lp, 5, 0)))
        out["llr_absdiff_vs_C_pooled"] = float(np.median(np.abs(np.median(Lp, 0) - np.median(L[0.5], 0))))
    return out


def component_part(n_jobs=16):
    from joblib import Parallel, delayed
    ds = C.canonical_datasets()
    res = Parallel(n_jobs=n_jobs)(delayed(_safe)(d) for d in ds)
    t = pd.DataFrame([x for x in res if x])
    t.to_csv(REC / f"bref_framework_component_{TAG}.csv", index=False)
    return t


def _safe(d):
    try:
        return one_component(d)
    except Exception as e:      # noqa: BLE001
        print(f"{d}: {type(e).__name__}: {e}", flush=True)
        return None


# ── 1g: mode of inheritance / onset as routing covariates ─────────────────────────────────────────────────────────

def moi_part():
    """Do the divergence statistics (|delta gamma|, missense-vs-PTV severity KS, benign-side score tilt) and the
    evidence effect of routing missense (per mapping) differ by the gene's mode of inheritance or onset? Gene-level
    medians first (genes have several datasets), Kruskal-Wallis across groups and Mann-Whitney AD vs AR."""
    from scipy.stats import kruskal, mannwhitneyu
    A = C.ANNOT
    moi = pd.read_csv(A / "gene_moi_onset_20261209.csv").drop_duplicates("gene").set_index("gene")
    per = pd.read_csv(REC / "per_dataset_tavtigian_oob_complete_20261202.csv")
    per = per[(per.method == "strata")].drop_duplicates("dataset").set_index("dataset")
    tilt = pd.read_csv(REC / "bref_tilt_score_20261208.csv").set_index("dataset")
    eff = pd.read_csv(REC / "routing_effect_oob_complete_20261202.csv")
    eff = eff[(eff.method == "strata") & (eff.ref == "mis") & (eff.rule == "always")]
    rows = pd.read_pickle(C.ANNOT / "rows.pkl")[["dataset"]].drop_duplicates()
    gene = pd.read_csv(MASTER, sep="\t", usecols=["Dataset", "Gene"], low_memory=False).drop_duplicates("Dataset")
    gene = gene.set_index("Dataset").Gene
    t = pd.DataFrame(dict(dataset=C.canonical_datasets()))
    t["gene"] = t.dataset.map(lambda d: gene.get(display(d)))
    t["moi"] = t.gene.map(moi.moi)
    t["onset"] = t.gene.map(moi.typical_onset)
    t["abs_dgamma"] = t.dataset.map(per.d_gamma).abs()
    t["ks_mis_sev"] = t.dataset.map(per.ks_mis_sev)
    t["tilt_rel"] = t.dataset.map(tilt.score_rel_med)
    t["tilt_pos"] = t.dataset.map(tilt.score_pos)
    for m, g in eff.groupby("mapping"):
        e = g.set_index("dataset")
        t[f"route_mes_change_{m}"] = t.dataset.map(e.d)
        t[f"route_fn_change_{m}"] = t.dataset.map(e.d_fn)
    t["moi_grp"] = t.moi.astype(str).str.replace(" ", "").map(
        lambda v: "AD" if v == "AD" else "AR" if v == "AR" else "XL" if v.startswith("X") else "AD+AR" if "AD" in v
        and "AR" in v else "other")
    stats = [c for c in t.columns if c.startswith(("abs_", "ks_", "tilt_", "route_"))]
    gl = t.groupby("gene").agg({**{c: "median" for c in stats}, "moi_grp": "first", "onset": "first"})
    out = []
    for cov in ("moi_grp", "onset"):
        for c in stats:
            grp = {k: v[c].dropna().to_numpy() for k, v in gl.groupby(cov) if v[c].notna().sum() >= 3}
            if len(grp) < 2:
                continue
            kw = kruskal(*grp.values()).pvalue
            r = dict(covariate=cov, statistic=c, kruskal_p=float(kw),
                     **{f"median_{k}": float(np.median(v)) for k, v in grp.items()},
                     **{f"n_genes_{k}": len(v) for k, v in grp.items()})
            if cov == "moi_grp" and "AD" in grp and "AR" in grp:
                r["mw_AD_vs_AR_p"] = float(mannwhitneyu(grp["AD"], grp["AR"]).pvalue)
            if cov == "onset" and "pediatric" in grp and "adult" in grp:
                r["mw_ped_vs_adult_p"] = float(mannwhitneyu(grp["pediatric"], grp["adult"]).pvalue)
            out.append(r)
    t["dataset"] = t.dataset.map(display)
    t.to_csv(REC / f"bref_framework_moi_by_dataset_{TAG}.csv", index=False)
    o = pd.DataFrame(out)
    o.to_csv(REC / f"bref_framework_moi_{TAG}.csv", index=False)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["points", "stars", "syn"])
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    REC.mkdir(parents=True, exist_ok=True)
    v = production_points_rows() if {"points", "stars", "syn"} & set(a.parts) else None
    if {"stars", "syn"} & set(a.parts):
        v = attach_clinvar(v, master_clinvar())
        print("match:", v[v.blb | v.plp].cv_match.value_counts().to_dict())
        print(f"ClinVar matched: {v.cv_sig.notna().mean():.3f} of rows; controls with a status: "
              f"B/LB {v[v.blb].stars.notna().mean():.3f}, P/LP {v[v.plp].stars.notna().mean():.3f}")
    if "stars" in a.parts:
        tab, tests = stars(v)
        tab.to_csv(REC / f"bref_framework_stars_{TAG}.csv", index=False)
        tests.to_csv(REC / f"bref_framework_stars_tests_{TAG}.csv", index=False)
        print(tab[tab.csq.isin(["all", "missense", "synonymous"])].to_string(index=False))
        print(tests.to_string(index=False))
    if "moi" in a.parts:
        o = moi_part()
        pd.set_option("display.width", 250)
        print(o.round(3).to_string(index=False))
    if "contam" in a.parts:
        t = component_part(a.n_jobs)
        cols = [c for c in t.columns if c.endswith("_med") or c in ("X_star", "X_pooled", "production_benign_method")]
        print(t[["dataset"] + cols].round(3).to_string(index=False))
    if "syn" in a.parts:
        tab, flag, per_ds = synonymous(v)
        tab.to_csv(REC / f"bref_framework_syn_{TAG}.csv", index=False)
        flag.to_csv(REC / f"bref_framework_syn_flag_{TAG}.csv", index=False)
        per_ds.to_csv(REC / f"bref_framework_syn_by_dataset_{TAG}.csv", index=False)
        print(tab.to_string(index=False))
        print(flag.to_string(index=False))


if __name__ == "__main__":
    main()

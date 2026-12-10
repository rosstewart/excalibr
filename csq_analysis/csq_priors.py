"""Priors per consequence and per scenario (plan 2026-12-09, Step 1h). Composition only, existing final strata fits.

For consequence c of a dataset, the calibration is f_P,c (c's P/LP composite when it has >= 4 P/LP, else pooled P/LP)
over f_B (the production benign reference: all B/LB, the synonymous reference, or their average). The prior is the
pathogenic share of the population the variant is drawn from, estimated by label-shift EM over that population's
scores (analysis.missense_sensitivity.af_prior.weighted_prior_em). Scenarios (Ross 2026-12-09):

  gnomad_c       carrier population: gnomAD rows of c (production-style)
  gnomad_pool    production-like pooled prior (pooled P/LP vs the reference over every gnomAD row), for reference
  measured       all possible variants of c: every measured row of c, weight 1 (for PTVs this is also the
                 mean-posterior fixed point over assayed PTVs, i.e. strata arm ptv_gassayed's prior)
  measured_snv   measured rows of c reachable by a single SNV only, weight 1
  denovo_rho<r>  de novo: measured rows weighted by mutation rate (gnomAD v2 trinucleotide SNV rates, CpG transitions
                 at methylation level 2; MNV-only changes at rho * mu_bar / 9 per adjacent double change, rho = MNV
                 event rate per adjacent pair relative to the per-site SNV rate; rho 0 drops MNV-only changes)
  denovo_fs      denovo_rho0 plus frameshift rows at FS_FACTOR x the dataset's nonsense rate, split equally (indels are
                 not in the SNV table; Samocha et al. 2014 approach, factor to be pinned from the paper)

Rates reuse E8 (analysis/missense_sensitivity/mutrate_prior.py): nucleotide-level datasets weight each row by its own
nucleotide change; amino-acid-level datasets by the rate of the protein change from the reference codon, split over
the dataset's rows for that change. Only saturation libraries sample "all possible variants"; the library scope is
reported so selected libraries can fall back to the carrier prior.

Usage: python -m csq_analysis.csq_priors [--n-jobs 16] [--fits 200]
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import config as C

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
REC = F / "metrics/recommend"
TAG = "20261210"
MASTER = Path("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz")
CURATION = Path("/data/ross/assay_calibration/dataframe/pillar_project_assay_curation.csv")
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
RHOS = (0.0, 0.01, 0.03, 0.1)      # rho to pin from Kaplanis 2019 / Besenbacher 2016 before use; a range until then
FS_FACTOR = 1.25                   # frameshift : nonsense gene-level rate (Samocha 2014 approach; to pin)
CSQS = ("missense", "PTV", "synonymous", "splice", "intronic", "UTR", "inframe")
HGVS = re.compile(r"_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")
MCOLS = ["Dataset", "hgvs_c", "Chrom", "hg38_start", "hg38_end", "ref_allele", "alt_allele", "transcript_pos",
         "transcript_ref", "aa_pos", "aa_ref", "aa_alt", "nucleotide_or_aa"]


def _norm(v):
    v = np.clip(np.nan_to_num(np.asarray(v, float)), 0, None)
    t = v.sum()
    return v / t if t > 0 else None


def row_rates(rows, mr, genome, mu, mu_bar, nt_level, cpg_level=2):
    """Per-row de novo rates {rho: array} and SNV reachability for one dataset's rows (master columns joined)."""
    n = len(rows)
    W = {rho: np.zeros(n) for rho in RHOS}
    reach = np.zeros(n, bool)
    recs = rows.to_dict("records")
    coding = [r for r in recs if isinstance(r.get("ref_allele"), str) and np.isfinite(_f(r.get("transcript_pos")))]
    strand = mr._strand(coding) if coding else 1
    chrom = str(next((r["Chrom"] for r in recs if isinstance(r.get("Chrom"), (str, int, float))
                      and str(r["Chrom"]) != "nan"), ""))
    chrom = chrom[3:] if chrom.startswith("chr") else chrom.split(".")[0]
    key = [(int(_f(r.get("aa_pos"))) if np.isfinite(_f(r.get("aa_pos"))) else -1, mr._aa1(r)) for r in recs]
    counts = pd.Series(key).value_counts().to_dict()
    cache = {}
    for i, r in enumerate(recs):
        ref, alt = str(r.get("ref_allele")), str(r.get("alt_allele"))
        if ref == "nan" or alt == "nan":
            continue
        diffs = [j for j in range(min(len(ref), len(alt))) if ref[j] != alt[j]]
        snv = len(ref) == len(alt) == 1 or (len(ref) == len(alt) and len(diffs) == 1)
        mnv2 = len(ref) == len(alt) and len(diffs) == 2 and diffs[1] - diffs[0] == 1
        if nt_level:
            reach[i] = snv
            try:
                g = int(_f(r["hg38_start"]))
            except (TypeError, ValueError):
                continue
            for rho in RHOS:
                if snv:
                    W[rho][i] = mr.snv_rate(mu, genome.ctx(chrom, g + diffs[0]), alt[diffs[0]], cpg_level)
                elif mnv2:
                    W[rho][i] = rho * mu_bar / 9
            continue
        if key[i][0] < 0 or not np.isfinite(_f(r.get("transcript_pos"))):
            continue
        try:
            gpos = mr._codon_positions(r, strand)
        except (TypeError, ValueError):
            continue
        ck = tuple(gpos)
        if ck not in cache:
            cache[ck] = mr.protein_change_rates(genome, mu, mu_bar, chrom, gpos, strand, list(RHOS), cpg_level)
        ref_codon, rates = cache[ck]
        if ref_codon is None:
            continue
        aa = key[i][1]
        reach[i] = rates[0.0].get(aa, 0.0) > 0
        for rho in RHOS:
            W[rho][i] = rates[rho].get(aa, 0.0) / counts[key[i]]
    for rho in RHOS:
        W[rho] = np.nan_to_num(W[rho])
    return W, reach


def prior_em(f_p, f_b, a, q0=0.5, tol=1e-9, max_iter=5000):
    """Weighted label-shift EM (as af_prior.weighted_prior_em) but keeping boundary priors, clipped to [0.001, 0.999]
    like production keep_extreme_prior_fits: per-consequence priors are legitimately ~1 (PTVs) or ~0 (intronic)."""
    a = np.asarray(a, float)
    if len(a) == 0 or a.sum() <= 0:
        return np.nan
    q = q0
    for _ in range(max_iter):
        r = q * f_p / np.maximum(q * f_p + (1 - q) * f_b, 1e-300)
        q_new = float((a * r).sum() / a.sum())
        if abs(q_new - q) < tol:
            q = q_new
            break
        q = q_new
    return float(np.clip(q, 0.001, 0.999))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def library_scope():
    c = pd.read_csv(CURATION)
    return c.set_index("Dataset Name")["Saturation or Variants of Interest (VOI)?"].to_dict()


def _load(ds, master, windows):
    """Final strata fits + layout of one dataset, its rows with the master columns joined, per-row de novo rates and
    SNV reachability."""
    from analysis.missense_sensitivity import mutrate_prior as mr
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    rec, _ = load_fits(F, cfg, ds)
    us, kw = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    r = us.rows.copy()
    base = ds.replace("_clinvar_2018", "")
    mm = master[master.Dataset == base].drop_duplicates("hgvs_c").set_index("hgvs_c")
    h = r.variant_id.str.extract(HGVS)[0]
    for c in MCOLS[2:]:
        r[c] = h.map(mm[c]).to_numpy()
    nt_level = (str(mm.nucleotide_or_aa.dropna().iloc[0]) == "nt" if mm.nucleotide_or_aa.notna().any() else False) \
        and float(np.mean([len(str(a)) == 1 for a in r.ref_allele.dropna()])) >= 0.5
    mu, mu_bar = mr.load_mu()
    W, reach = row_rates(r, mr, mr.Genome(windows), mu, mu_bar, nt_level)
    return dict(rec=rec, us=us, kw=kw, r=r, base=base, nt_level=nt_level, W=W, reach=reach)


def one(ds, master, windows, n_fits=200, seed=0):
    from scipy.stats import skewnorm
    from analysis.missense_sensitivity import mutrate_prior as mr
    from csq_analysis.bref_framework import sample_masks, _row_M
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.strata import compose_weights
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    st = production_settings(ds)
    K, bm = st["K"], st["benign_method"]
    rec, _ = load_fits(F, cfg, ds)
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    r = us.rows.copy()
    base = ds.replace("_clinvar_2018", "")
    mm = master[master.Dataset == base].drop_duplicates("hgvs_c").set_index("hgvs_c")
    h = r.variant_id.str.extract(HGVS)[0]
    for c in MCOLS[2:]:
        r[c] = h.map(mm[c]).to_numpy()
    nt_level = (str(mm.nucleotide_or_aa.dropna().iloc[0]) == "nt" if mm.nucleotide_or_aa.notna().any() else False) \
        and float(np.mean([len(str(a)) == 1 for a in r.ref_allele.dropna()])) >= 0.5
    mu, mu_bar = mr.load_mu()
    W, reach = row_rates(r, mr, mr.Genome(windows), mu, mu_bar, nt_level)
    x = r.score.to_numpy(float)
    fin = np.isfinite(x)
    fs = r.simplified_consequence.astype(str).str.contains("frameshift").to_numpy() if "simplified_consequence" in r \
        else np.zeros(len(r), bool)
    ns = r.simplified_consequence.astype(str).str.contains("stop_gained").to_numpy() if "simplified_consequence" in r \
        else np.zeros(len(r), bool)
    w_fs = W[0.0].copy()
    if fs.any() and (W[0.0][ns & fin] > 0).any():
        w_fs[fs] = FS_FACTOR * W[0.0][ns & fin].sum() / max(1, int((fs & fin).sum()))
    masks = sample_masks(r)
    M_P = _row_M(us, masks["P/LP (pooled)"])
    M_B = _row_M(us, masks["B/LB all"])
    M_S = _row_M(us, masks["synonymous (reference)"])
    fits = [q.get(f"{K}c") for q in rec.values() if q]
    fits = [q for q in fits if q and "fit" in q]
    rng = np.random.default_rng(seed)
    if len(fits) > n_fits:
        fits = [fits[i] for i in sorted(rng.choice(len(fits), n_fits, replace=False))]
    out = []
    csq = r.csq.to_numpy()
    pop = r["pop"].to_numpy(bool)
    for c in CSQS:
        rows_c = (csq == c) & fin
        if rows_c.sum() < 5:
            continue
        plp_c = masks["P/LP (pooled)"].to_numpy(bool) & (csq == c) & (us.stratum >= 0)
        routed = int(plp_c.sum()) >= 4
        M_Pc = _row_M(us, plp_c) if routed else M_P
        opts = {"gnomad_c": (pop & rows_c).astype(float), "measured": rows_c.astype(float),
                "measured_snv": (rows_c & reach).astype(float)}
        for rho in RHOS:
            opts[f"denovo_rho{rho:g}"] = np.where(rows_c, W[rho], 0.0)
        if c == "PTV":
            opts["denovo_fs"] = np.where(rows_c, w_fs, 0.0)
        est = {k: [] for k in opts}
        est["gnomad_pool"] = []
        for q in fits:
            Wf = np.asarray(q["fit"]["weights"], float)
            prm = np.asarray(q["fit"]["component_params"], float)
            wP = _norm(compose_weights(Wf, M_Pc)[0]) if M_Pc.sum() > 0 else None
            wPp = _norm(compose_weights(Wf, M_P)[0]) if M_P.sum() > 0 else None
            wB = _norm(compose_weights(Wf, M_B)[0]) if M_B.sum() > 0 else None
            wS = _norm(compose_weights(Wf, M_S)[0]) if M_S.sum() > 0 else None
            if bm == "avg" and wB is not None and wS is not None:
                wref = _norm(wB + wS)
            elif bm == "synonymous" and wS is not None:
                wref = wS
            else:
                wref = wB if wB is not None else wS
            if wP is None or wref is None:
                continue
            ph = np.array([skewnorm.pdf(np.where(fin, x, 0.0), a, l, s) for a, l, s in prm])
            fP, fB = wP @ ph, wref @ ph
            for k, a in opts.items():
                est[k].append(prior_em(fP[a > 0], fB[a > 0], a[a > 0]) if (a > 0).any() else np.nan)
            g = pop & fin
            est["gnomad_pool"].append(prior_em((wPp @ ph)[g], fB[g], np.ones(g.sum())) if g.any()
                                      and wPp is not None else np.nan)
        row = dict(dataset=base, csq=c, nt_level=nt_level, production_benign_method=bm, plp_routed=routed,
                   n_plp_c=int(plp_c.sum()), n_measured=int(rows_c.sum()), n_gnomad=int((pop & rows_c).sum()),
                   share_snv_reachable=float(reach[rows_c].mean()), n_fits=len(fits))
        for k, a in list(opts.items()) + [("gnomad_pool", (pop & fin).astype(float))]:
            v = np.asarray(est[k], float)
            ok = np.isfinite(v)
            row[f"prior_{k}"] = float(np.median(v[ok])) if ok.any() else np.nan
            row[f"prior_{k}_p5"] = float(np.percentile(v[ok], 5)) if ok.any() else np.nan
            row[f"prior_{k}_p95"] = float(np.percentile(v[ok], 95)) if ok.any() else np.nan
            row[f"ess_{k}"] = float(a.sum() ** 2 / (a ** 2).sum()) if (a ** 2).sum() > 0 else 0.0
        out.append(row)
    return out


# ── points per scenario prior (1h outputs) ────────────────────────────────────────────────────────────────────────
STD = Path("/data/ross/assay_calibration/consequence_paper/final/calib_std")
PT_CSQS = ("missense", "PTV")
PT_SCEN = ("gnomad_c", "gnomad_pool", "measured", "measured_snv", "denovo_rho0")
PT_MAPPINGS = ("tavtigian", "lp_anchored", "lp_anchored_lb50")
PT_ARM = {"missense": "mis_Ball", "PTV": "ptv_gall"}       # c-specific P/LP (routed); "pool" when not routed
PTV_FLIPPED = {"TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018": False, "CBS_Sun_2020_high_B6": True,
               "CBS_Sun_2020_low_B6": True, "SGCB_Li_2023": True}    # decided own-direction PTV arms (2026-12-07)
PT_DIR = REC / f"csq_points_{TAG}"


def scenario_points(ds, master, windows, pri, inner=4):
    """Points of every measured row of each consequence c in PT_CSQS under each scenario prior (csq_priors table,
    medians) and the production prior, per mapping. c's calibration: c-specific P/LP when routed (>= 4), else pooled;
    production benign reference. Points from the calibration's point ranges (in-bag; for VUS these are the points
    they would be given). Writes <PT_DIR>/<ds>.pkl (rows) and <ds>_cal.csv (priors, status)."""
    import json
    from csq_analysis import metrics as Mx
    from csq_analysis.calibrate import calibrate_arm, production_settings
    from src.assay_calibration.fit_utils.fit import assign_points
    f = PT_DIR / f"{ds}.pkl"
    if f.exists():
        return ds, "done"
    L = _load(ds, master, windows)
    r, reach, base = L["r"], L["reach"], L["base"]
    st = production_settings(ds)
    x = r.score.to_numpy(float)
    fin = np.isfinite(x)
    cal_rows, row_tabs = [], []
    for c in PT_CSQS:
        pr = pri[(pri.dataset == base) & (pri.csq == c)]
        sel = r.csq.eq(c).to_numpy() & fin
        if pr.empty or not sel.any():
            continue
        pr = pr.iloc[0]
        arm = PT_ARM[c] if bool(pr.plp_routed) else "pool"
        s = dict(st)
        if arm == "ptv_gall" and ds in PTV_FLIPPED:
            s["flipped"] = PTV_FLIPPED[ds]
        t = r.loc[sel, ["variant_id", "score", "plp", "blb", "pop", "csq"]].copy()
        t.insert(0, "dataset", base)
        t["snv_reachable"] = reach[sel]
        t["arm"] = arm
        for m in PT_MAPPINGS:
            prod = Mx.std_loader(STD, m, oob=False)("pool", ds)
            scen = {"production": float(prod["prior"]) if prod and prod.get("prior") is not None else np.nan}
            scen.update({k: float(pr[f"prior_{k}"]) for k in PT_SCEN})
            for k, p in scen.items():
                stat = "no prior"
                if np.isfinite(p):
                    try:
                        cal = calibrate_arm(L["us"], L["rec"], arm, m, s, manual_prior=float(np.clip(p, 1e-3, 1 - 1e-3)),
                                            n_jobs=inner)
                        stat = cal.get("status")
                        if stat == "ok":
                            rg = {int(a): [(float(lo), float(hi)) for lo, hi in v]
                                  for a, v in cal["point_ranges"].items() if v}
                            t[f"pts__{m}__{k}"] = np.asarray(assign_points(t.score.to_numpy(float), rg), float)
                    except Exception as e:      # noqa: BLE001
                        stat = f"error: {repr(e)[:200]}"
                cal_rows.append(dict(dataset=base, csq=c, arm=arm, mapping=m, scenario=k, prior=p, status=stat))
        row_tabs.append(t)
    PT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cal_rows).to_csv(PT_DIR / f"{ds}_cal.csv", index=False)
    (pd.concat(row_tabs, ignore_index=True) if row_tabs else pd.DataFrame()).to_pickle(f)
    return ds, "ok"


def summarize_points():
    """Per consequence x mapping x scenario: share of rows whose points differ from the production-prior points, with
    evidence gained / lost / flipped, split by row group (P/LP, B/LB, gnomAD, other measured = VUS / unobserved) and SNV
    reachability. Writes csq_points_summary_<TAG>.csv and the per-dataset table csq_points_by_dataset_<TAG>.csv."""
    t = pd.concat([pd.read_pickle(f) for f in sorted(PT_DIR.glob("*.pkl"))], ignore_index=True)
    t["group"] = np.select([t.plp & ~t.blb, t.blb & ~t.plp, t["pop"]], ["P/LP", "B/LB", "gnomAD"], "other measured")
    t["reach"] = np.where(t.snv_reachable, "SNV", "MNV-only")
    out, per = [], []
    for m in PT_MAPPINGS:
        ref = f"pts__{m}__production"
        for k in PT_SCEN:
            col = f"pts__{m}__{k}"
            if col not in t or ref not in t:
                continue
            ok = t[col].notna() & t[ref].notna()
            d = t[ok].assign(a=t.loc[ok, ref], b=t.loc[ok, col])
            d["changed"] = d.a != d.b
            d["gained"] = (d.b != 0) & (d.a == 0)
            d["lost"] = (d.b == 0) & (d.a != 0)
            d["flipped"] = np.sign(d.a) * np.sign(d.b) < 0
            d["path_up"] = d.b > np.maximum(d.a, 0)          # more pathogenic points
            d["ben_up"] = d.b < np.minimum(d.a, 0)           # more benign points
            for keys, g in d.groupby(["csq", "group", "reach"]):
                out.append(dict(mapping=m, scenario=k, csq=keys[0], group=keys[1], reach=keys[2], n=len(g),
                                **{c: float(g[c].mean()) for c in ("changed", "gained", "lost", "flipped",
                                                                   "path_up", "ben_up")},
                                mean_delta=float((g.b - g.a).mean())))
            for keys, g in d.groupby(["dataset", "csq"]):
                per.append(dict(mapping=m, scenario=k, dataset=keys[0], csq=keys[1], n=len(g),
                                changed=float(g.changed.mean()), mean_delta=float((g.b - g.a).mean())))
    s = pd.DataFrame(out)
    s.to_csv(REC / f"csq_points_summary_{TAG}.csv", index=False)
    pd.DataFrame(per).to_csv(REC / f"csq_points_by_dataset_{TAG}.csv", index=False)
    return s


GRID = tuple(round(0.1 * i, 1) for i in range(1, 10))
GRID_DATASETS = ("BRCA1_Findlay_2018_clinvar_2018", "LDLR_Tabet_2025_uptake", "KCNH2_O_Neill_2024_surface_expression",
                 "GCK_Gersing_2024_abundance", "PTEN_Mighell_2018_clinvar_2018")


def prior_grid(ds, inner=4, mappings=("tavtigian", "lp_anchored")):
    """Symptomatic-patient scenario (prior not estimable from functional data): missense points of every measured
    missense row under a fixed prior grid 0.1-0.9, c-specific P/LP arm when routed (else pooled), production benign
    reference. Per prior: shares with pathogenic / benign evidence and the points distribution, by row group."""
    from csq_analysis import metrics as Mx
    from csq_analysis.calibrate import calibrate_arm, production_settings
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from src.assay_calibration.fit_utils.fit import assign_points
    cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
    rec, _ = load_fits(F, cfg, ds)
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    r = us.rows
    st = production_settings(ds)
    plp_mis = (r.plp & ~r.blb & r.csq.eq("missense") & (us.stratum >= 0)).sum()
    arm = "mis_Ball" if plp_mis >= 4 else "pool"
    sel = r.csq.eq("missense").to_numpy() & np.isfinite(r.score.to_numpy(float))
    t = r.loc[sel, ["variant_id", "score", "plp", "blb", "pop"]]
    grp = np.select([t.plp & ~t.blb, t.blb & ~t.plp, t["pop"]], ["P/LP", "B/LB", "gnomAD"], "VUS / unobserved")
    out = []
    for m in mappings:
        prod = Mx.std_loader(STD, m, oob=False)("pool", ds)
        priors = [("grid", p) for p in GRID] + [("production", float(prod["prior"]) if prod else np.nan)]
        for kind, p in priors:
            if not np.isfinite(p):
                continue
            cal = calibrate_arm(us, rec, arm, m, st, manual_prior=float(p), n_jobs=inner)
            if cal.get("status") != "ok":
                out.append(dict(dataset=ds, arm=arm, mapping=m, kind=kind, prior=p, status=cal.get("status")))
                continue
            rg = {int(a): [(float(lo), float(hi)) for lo, hi in v] for a, v in cal["point_ranges"].items() if v}
            pts = np.asarray(assign_points(t.score.to_numpy(float), rg), float)
            for g in ("VUS / unobserved", "P/LP", "B/LB", "gnomAD"):
                e = pts[grp == g]
                if not len(e):
                    continue
                out.append(dict(dataset=ds, arm=arm, mapping=m, kind=kind, prior=p, status="ok", group=g, n=len(e),
                                any_path=float((e > 0).mean()), any_benign=float((e < 0).mean()),
                                ge4=float((e >= 4).mean()), ge8=float((e >= 8).mean()), le_m4=float((e <= -4).mean()),
                                mean_path=float(np.clip(e, 0, None).mean()), mean_benign=float(np.clip(e, None, 0).mean()),
                                max_path=float(e.max()), min_benign=float(e.min())))
    return out


def _safe_points(ds, master, windows, pri, inner):
    try:
        return scenario_points(ds, master, windows, pri, inner)
    except Exception as e:      # noqa: BLE001
        import traceback
        print(f"{ds}: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}", flush=True)
        return ds, "error"


def _safe(ds, master, windows, n_fits):
    try:
        return one(ds, master, windows, n_fits)
    except Exception as e:      # noqa: BLE001
        import traceback
        print(f"{ds}: {type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}", flush=True)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--fits", type=int, default=200)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--points", action="store_true", help="points per scenario prior (needs the priors table)")
    ap.add_argument("--inner", type=int, default=4)
    ap.add_argument("--grid", action="store_true", help="symptomatic-patient prior grid on GRID_DATASETS")
    a = ap.parse_args()
    from joblib import Parallel, delayed
    from analysis.missense_sensitivity.mutrate_prior import WINDOWS
    windows = pickle.load(open(WINDOWS, "rb"))
    master = pd.read_csv(MASTER, sep="\t", usecols=MCOLS, low_memory=False)
    ds = a.datasets or C.canonical_datasets()
    if a.grid:
        res = Parallel(n_jobs=min(a.n_jobs, len(GRID_DATASETS)))(delayed(prior_grid)(d, a.inner) for d in GRID_DATASETS)
        t = pd.DataFrame([x for xs in res for x in xs])
        t.to_csv(REC / f"csq_prior_grid_{TAG}.csv", index=False)
        print(t[t.group.eq("VUS / unobserved")].pivot_table(index=["dataset", "mapping"], columns="prior",
                                                             values="any_path").round(3).to_string())
        return
    if a.points:
        pri = pd.read_csv(REC / f"csq_priors_{TAG}.csv")
        res = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(_safe_points)(d, master[master.Dataset == d.replace("_clinvar_2018", "")], windows, pri, a.inner)
            for d in ds)
        print(pd.Series([s for _, s in res]).value_counts().to_dict())
        return
    res = Parallel(n_jobs=a.n_jobs)(delayed(_safe)(d, master[master.Dataset == d.replace("_clinvar_2018", "")],
                                                   windows, a.fits) for d in ds)
    t = pd.DataFrame([x for xs in res for x in xs])
    scope = library_scope()
    t.insert(2, "library_scope", t.dataset.map(scope))
    name = f"csq_priors_{TAG}.csv" if not a.datasets else f"csq_priors_{TAG}_subset.csv"
    t.to_csv(REC / name, index=False)
    pd.set_option("display.width", 250)
    cols = ["prior_gnomad_c", "prior_gnomad_pool", "prior_measured", "prior_measured_snv", "prior_denovo_rho0",
            "prior_denovo_rho0.1"]
    print(t.groupby("csq")[cols].median().round(3).to_string())
    print(t.groupby("csq")[["n_measured", "n_gnomad", "ess_denovo_rho0", "share_snv_reachable"]].median().round(2)
          .to_string())


if __name__ == "__main__":
    main()

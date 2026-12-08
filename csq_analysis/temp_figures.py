"""TEMPORARY paper-style figures (Ross 2026-12-07): production ExCALIBR as is vs the strata model with automatically
routed consequence arms, in the style of the ExCALIBR paper's combined_evidence_distribution, excalibr_vs_author and
comparison_boxplots figures, split by consequence. A preview of what the consequence paper's main comparison could look
like; the routing rule is PROVISIONAL (P/LP-side rules and benign-reference rules are still being decided).

Methods (out-of-bag points for controls, full-calibration points for VUS):
    excalibr               production ExCALIBR: production fits recalibrated with --oob (final/calib_std/std_pool_<mapping>;
                           Tavtigian reproduces production exactly)
    strata_pooled          strata pilot fits, every variant from the pooled arm (pool_mp): separates the strata-vs-production
                           difference (fits, prior) from the routing effect
    strata_routed          strata pilot fits (100 bootstraps x 20 restarts; 100 restarts for DDX3X Radford and F9 Popp light
                           chain, as on the review page). Missense variants take the missense-P/LP arm (mis_mp) if the
                           dataset has >= 5 missense P/LP, PTV variants the PTV-P/LP arm (ptv_mp) if >= 5 PTV P/LP,
                           everything else the pooled arm (pool_mp). All three arms: production benign reference, prior
                           fixed at the gnomAD-missense prior (mis_Ball median; pool_gmis for PALB2 Boonen SGE / XRCC2,
                           which have no missense P/LP), the dataset's production score direction.
    strata_routed_support  the same, but an arm is used only if its pathogenic side holds >= 1 P/LP variant of
                           component-weight excess in 95% of fits (metrics/direction/wgate_variants_20261207.csv)

    python -m csq_analysis.temp_figures [--mapping lp_anchored|tavtigian] [--prior review|production]
Writes <OUT>/<mapping>[_prodprior]/{variants.csv.gz, summary.csv, per_dataset.csv, fig_*.png}.
--prior production (Ross 2026-12-07, no prior decision yet): every strata arm at the dataset's production ExCALIBR prior
(arms pool_pp / mis_pp / ptv_pp from scratchpad calib_prodprior.py), so ExCALIBR vs strata differs only in the fits and
the routing. Default 'review': the gnomAD-missense prior of the review page.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
STD = Path("/data/ross/assay_calibration/consequence_paper/final/calib_std")
OUT = Path("/data/ross/assay_calibration/consequence_paper/final/temp_figures_20261207")
R100 = {"DDX3X_Radford_2023", "F9_Popp_2025_light_chain"}
NO_MIS_PRIOR = ("PALB2_Boonen_2026_SGE", "XRCC2_IGVF")
MIN_N = 4                 # Ross 2026-12-07: route at n >= 4 for missense and PTV (was 5)
PRIOR = "review"          # or "production" (--prior)
PP = {"pool": "pool_pp", "mis_mp": "mis_pp", "ptv_mp": "ptv_pp"}


def _tag():
    return ", strata at production prior" if PRIOR == "production" else ", strata at gnomAD-missense prior"
METHODS = ["excalibr", "strata_pooled", "strata_routed", "strata_routed_support"]
LABEL = {"excalibr": "ExCALIBR (as is)", "strata_pooled": "Strata, pooled P/LP", "strata_routed": "Strata, routed (provisional)",
         "strata_routed_support": "Strata, routed + support check"}
COLOR = {"excalibr": "#1f77b4", "strata_pooled": "#868E96", "strata_routed": "#D9480F", "strata_routed_support": "#7B3FA0"}
GROUPS = [("missense", "Missense"), ("PTV", "PTV"), ("other", "Other (synonymous, splice, intronic, in-frame, UTR)")]
BEN = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1", "#bdd7ee", "#d3e4f3"]
PAT = ["#fcd9c6", "#fcbba1", "#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15", "#67000d"]


def strata_loader(mapping):
    """loader(arm, ds) for metrics.points: arm 'pool' -> pool_mp; mis_mp / ptv_mp as is; R100 fits for the two
    review-page datasets; PALB2 Boonen SGE / XRCC2 at the pool_gmis prior (calibrated here if missing)."""
    from csq_analysis.calibrate import load

    def ld(arm, ds):
        cfg = "S1_m5_R100" if ds in R100 else "S1_m5_R20"
        if PRIOR == "production":
            return load(F, cfg, PP[arm], mapping, ds)
        a = "pool_mp" if arm == "pool" else arm
        c = load(F, cfg, a, mapping, ds)
        if (c is None or c.get("status") != "ok") and ds in NO_MIS_PRIOR and a != "mis_mp":
            c = _no_mis_prior(cfg, a, mapping, ds)
        return c
    return ld


def _no_mis_prior(cfg, arm, mapping, ds):
    """pool_mp / ptv_mp for the datasets without missense P/LP, at the pool_gmis prior (as review lr_curves.py)."""
    from csq_analysis.calibrate import _calibrate_arm, production_settings, load
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    f = F / "calib" / cfg / arm / mapping / f"{ds}.json"
    if f.exists():
        c = json.loads(f.read_text())
        if c.get("status") == "ok" and c.get("prior_source") == "pool_gmis":
            return c
    g = load(F, cfg, "pool_gmis", mapping, ds)
    if not g or g.get("status") != "ok":
        return None
    records, _ = load_fits(F, cfg, ds)
    us, kw = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    info, _ = _calibrate_arm(us, records, arm, mapping, production_settings(ds), manual_prior=g["prior"], n_jobs=4,
                             oob=True, kw=kw)
    info["prior_source"] = "pool_gmis"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info))
    return info


def support_gate():
    """{dataset: {'missense': ok, 'PTV': ok, 'any': False}}: the arm's pathogenic side (dataset direction) holds
    >= 1 P/LP variant of weight excess in 95% of fits."""
    t = pd.read_csv(F / "metrics/direction/wgate_variants_20261207.csv")
    t = t[t.source.eq("strata") & t.arm.isin(["mis_mp", "ptv_mp"])]
    sup = np.where(t.production_dir.eq("high"), t.nexcess_high_p5, t.nexcess_low_p5)
    g = {}
    for ds, arm, s in zip(t.dataset, t.arm, sup):
        g.setdefault(ds, {"any": False})["missense" if arm == "mis_mp" else "PTV"] = bool(s >= 1)
    return g


def variant_table(mapping):
    from csq_analysis import metrics as M
    rows = pd.read_pickle(F / "rows.pkl")
    std = M.points(F, "S1_m5_R20", mapping, rows, min_n=MIN_N, strats={"pool": {}}, oob=True,
                   loader=M.std_loader(STD, mapping, oob=True))
    route = {"missense": "mis_mp", "PTV": "ptv_mp"}
    st = M.points(F, "S1_m5_R20", mapping, rows, min_n=MIN_N, oob=True, loader=strata_loader(mapping),
                  strats={"pool": {}, "strata_routed": route, "strata_routed_support|flag": route}, gate=support_gate())
    st = st.rename(columns={"strata_routed_support|flag": "strata_routed_support", "pool": "strata_pooled"})
    k = ["dataset", "variant_id"]
    t = std.rename(columns={"pool": "excalibr"}).merge(st[k + ["strata_pooled", "strata_routed", "strata_routed_support"]], on=k,
                                                       how="inner")
    t["group"] = np.where(t.csq.isin(["missense", "PTV"]), t.csq, "other")
    t["class"] = np.where(t.plp, "P/LP", np.where(t.blb, "B/LB", "VUS"))
    return t, std, st


def _floor_std(p, mapping):
    """Tavtigian: floor intermediate strengths to the standard levels (+-1, 2, 4, 8), as the ExCALIBR paper figure."""
    if mapping != "tavtigian":
        return p
    a = np.abs(p)
    f = np.select([a >= 8, a >= 4, a >= 2, a >= 1], [8, 4, 2, 1], 0)
    return np.sign(p) * f


def _metrics(sub, m):
    from src.assay_calibration.plot_utils.utils import compute_classification_metrics
    p, b = sub[sub.plp][m], sub[sub.blb][m]
    mat = pd.DataFrame([[int((b < 0).sum()), int((b == 0).sum()), int((b > 0).sum())],
                        [int((p < 0).sum()), int((p == 0).sum()), int((p > 0).sum())]],
                       index=["BLB", "PLP"], columns=["Normal", "IR", "Abnormal"])
    out = dict(n_plp=len(p), n_blb=len(b), plp_benign=int((p < 0).sum()), plp_path=int((p > 0).sum()),
               blb_path=int((b > 0).sum()), blb_benign=int((b < 0).sum()),
               plp_benign_ge2=int((p <= -2).sum()), blb_path_ge2=int((b >= 2).sum()))
    if mat.values.sum():
        r = compute_classification_metrics(mat)
        out.update(mcc=r.get("mcc"), dor=r.get("dor_standard"), determinate=r.get("coverage"),
                   accuracy=r.get("accuracy"))
    return out, mat


def summary(t):
    rows = []
    for g, _ in [("all", "")] + GROUPS:
        sub = t if g == "all" else t[t.group.eq(g)]
        for m in METHODS:
            r, _ = _metrics(sub, m)
            v = sub[sub.vus][m]
            rows.append(dict(group=g, method=m, **r, n_vus=len(v), vus_benign=int((v < 0).sum()),
                             vus_path=int((v > 0).sum())))
    return pd.DataFrame(rows)


def _nm(ds):
    from analysis.plot_common import display_name
    return display_name(ds).replace("_", " ")


def fig_distribution(t, mapping, f):
    """Combined evidence distribution: rows consequence, columns P/LP / B/LB / VUS; per method a step histogram of
    points -8..+8 as a share of the variants."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    x = np.arange(-8, 9)
    for i, (g, gname) in enumerate(GROUPS):
        for j, cl in enumerate(["P/LP", "B/LB", "VUS"]):
            ax = axes[i, j]
            sub = t[t.group.eq(g) & t["class"].eq(cl)]
            n = len(sub)
            w = 0.2
            for k, m in enumerate(METHODS):
                p = _floor_std(sub[m].to_numpy(int), mapping)
                c = np.array([(p == v).sum() for v in x]) / max(n, 1) * 100
                ax.bar(x + (k - 1.5) * w, c, width=w, color=COLOR[m], label=LABEL[m], lw=0)
            ax.axvspan(-0.5, 0.5, color="#eee", zorder=0)
            ax.set_title(f"{gname.split(' (')[0]} · {cl}  (n = {n:,})", fontsize=11, loc="left")
            if j == 0:
                ax.set_ylabel("% of variants")
            if i == 2:
                ax.set_xlabel("evidence points" + (" (floored to ±1/2/4/8)" if mapping == "tavtigian" else ""))
            ax.set_xticks(x)
            ax.tick_params(labelsize=8)
            if n == 0:
                ax.text(0.5, 0.5, "no variants", transform=ax.transAxes, ha="center", color="#888")
    axes[0, 0].legend(fontsize=9, frameon=False, loc="upper left")
    fig.suptitle(f"TEMP · Out-of-bag evidence by consequence: ExCALIBR vs strata routed ({mapping}{_tag()}; routing provisional)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def fig_confusion(t, mapping, f):
    """Aggregate confusion heatmaps (rows B/LB, P/LP; columns benign / indeterminate / pathogenic), consequence x method,
    with MCC, DOR and determinate rate under each."""
    from analysis.confusion import draw_diverging_confusion_heatmap
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.5))
    for i, (g, gname) in enumerate(GROUPS):
        sub = t[t.group.eq(g)]
        for j, m in enumerate(METHODS):
            ax = axes[i, j]
            r, mat = _metrics(sub, m)
            draw_diverging_confusion_heatmap(ax, mat, fontsize=12)
            ax.set_xticks([0.5, 1.5, 2.5])
            ax.set_xticklabels(["Benign", "Indeterminate", "Pathogenic"], fontsize=9)
            ax.set_yticks([0.5, 1.5])
            ax.set_yticklabels(["B/LB", "P/LP"], fontsize=10)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(LABEL[m], fontsize=11, color=COLOR[m], fontweight="bold")
            if j == 0:
                ax.set_ylabel(gname.split(" (")[0], fontsize=12, fontweight="bold")
            mcc = r.get("mcc")
            dor = r.get("dor")
            det = r.get("determinate")
            txt = (f"MCC {mcc:.2f} · DOR {dor:.1f} · determinate {100 * det:.0f}%" if mcc is not None and
                   np.isfinite(mcc) and dor is not None and np.isfinite(dor) else
                   f"determinate {100 * det:.0f}%" if det is not None else "")
            ax.text(1.5, 2.35, txt, ha="center", va="top", fontsize=9)
    fig.suptitle(f"TEMP · ClinVar controls by consequence, ExCALIBR vs strata routed ({mapping}{_tag()}; out of bag; "
                 "routing provisional)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def per_dataset(t):
    rows = []
    for ds, d in t.groupby("dataset"):
        for g, _ in [("all", "")] + GROUPS:
            sub = d if g == "all" else d[d.group.eq(g)]
            for m in METHODS:
                r, mat = _metrics(sub, m)
                rows.append(dict(dataset=ds, group=g, method=m, **r))
    return pd.DataFrame(rows)


def fig_violins(t, f):
    """comparison_boxplots for controls of each consequence group (production helper, per-dataset violins)."""
    from analysis.comparison_diagnostics import plot_comparison_boxplots, _METHOD_DISPLAY, _GLOBAL_METHOD_COLOR
    from analysis.plot_common import display_name
    _METHOD_DISPLAY.update({m: LABEL[m] for m in METHODS})
    _GLOBAL_METHOD_COLOR.update({m: COLOR[m] for m in METHODS[1:]})
    dss = sorted(t.dataset.unique())
    groups = {}
    for g, gname in [("all", "All controls"), ("missense", "Missense controls"), ("other", "Other-consequence controls")]:
        mats = {m: [] for m in METHODS}
        for ds in dss:
            sub = t[t.dataset.eq(ds)]
            sub = sub if g == "all" else sub[sub.group.eq(g)]
            for m in METHODS:
                r, mat = _metrics(sub, m)
                mats[m].append(mat if (r["n_plp"] and r["n_blb"]) else None)
        groups[gname] = mats
    fig = plot_comparison_boxplots(groups, [_nm(d) for d in dss], len(dss))
    for k, gname in enumerate(groups):
        fig.text(0.19 + k * 0.287, 0.975, gname, ha="center", fontsize=12, fontweight="bold")
    fig.suptitle("TEMP · per-dataset accuracy / DOR / determinate rate (datasets with both P/LP and B/LB controls; routing "
                 "provisional)", fontsize=11, x=0.01, y=1.02, ha="left")
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_errors(s, pdx, mapping, f):
    """Two-sided error: wrong-direction controls by consequence and method (totals), and the per-dataset change
    routed - ExCALIBR for the datasets where it changes."""
    from analysis.plot_common import display_name
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.5])
    kinds = [("plp_benign", "P/LP with benign points"), ("blb_path", "B/LB with pathogenic points")]
    for i, (g, gname) in enumerate(GROUPS):
        ax = fig.add_subplot(gs[0, i])
        sub = s[s.group.eq(g)].set_index("method")
        xx = np.arange(len(kinds))
        for k, m in enumerate(METHODS):
            v = [sub.loc[m, c] for c, _ in kinds]
            ax.bar(xx + (k - 1.5) * 0.2, v, width=0.2, color=COLOR[m], label=LABEL[m])
            for xi, vi in zip(xx + (k - 1.5) * 0.2, v):
                ax.text(xi, vi, f"{int(vi)}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xx)
        ax.set_xticklabels([n for _, n in kinds], fontsize=9)
        n_p, n_b = int(sub.loc["excalibr", "n_plp"]), int(sub.loc["excalibr", "n_blb"])
        ax.set_title(f"{gname.split(' (')[0]}  (P/LP {n_p:,}, B/LB {n_b:,})", fontsize=11, loc="left", pad=22)
        short = {"excalibr": "ExC", "strata_pooled": "pooled", "strata_routed": "routed", "strata_routed_support": "+sup"}
        mcc = " · ".join(f"{short[m]} {sub.loc[m, 'mcc']:.2f}" for m in METHODS if pd.notna(sub.loc[m].get("mcc")))
        ax.text(0, 1.02, f"MCC: {mcc}", transform=ax.transAxes, va="bottom", fontsize=8.5)
        ax.margins(y=0.12)
        if i == 0:
            ax.set_ylabel("controls (summed over datasets)")
            pass
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.965))
    ax = fig.add_subplot(gs[1, :])
    d = pdx[pdx.group.isin(["missense", "PTV", "other"])].pivot_table(
        index=["dataset", "group"], columns="method", values=["plp_benign", "blb_path"])
    ch = []
    for (ds, g), r in d.iterrows():
        for c, cname in kinds:
            dv = r[(c, "strata_routed")] - r[(c, "excalibr")]
            if dv != 0 and np.isfinite(dv):
                ch.append((f"{_nm(ds)} · {g}", cname, dv))
    ch = pd.DataFrame(ch, columns=["row", "kind", "delta"])
    if len(ch):
        ch = ch.reindex(ch.delta.abs().sort_values(ascending=False).index).head(40)
        y = np.arange(len(ch))
        ax.barh(y, ch.delta, color=np.where(ch.kind.str.startswith("P/LP"), "#1D5F8A", "#A33A12"))
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r} — {k}" for r, k in zip(ch.row, ch.kind)], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("change in wrong-direction controls, strata routed − ExCALIBR (negative = fewer errors)")
        ax.set_title("Largest per-dataset changes (top 40); blue: P/LP with benign points, red: B/LB with pathogenic points",
                     fontsize=10, loc="left")
    fig.suptitle(f"TEMP · Two-sided error by consequence ({mapping}{_tag()}; out of bag; routing provisional)", fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", default="lp_anchored")
    ap.add_argument("--prior", default="review", choices=["review", "production"])
    a = ap.parse_args()
    global PRIOR
    PRIOR = a.prior
    o = OUT / (a.mapping + ("_prodprior" if PRIOR == "production" else ""))
    o.mkdir(parents=True, exist_ok=True)
    t, std, st = variant_table(a.mapping)
    print(f"{a.mapping}: excalibr rows {len(std)}, strata rows {len(st)}, matched {len(t)}; datasets "
          f"{std.dataset.nunique()} / {st.dataset.nunique()} / {t.dataset.nunique()}")
    t.to_csv(o / "variants.csv.gz", index=False)
    s = summary(t)
    s.to_csv(o / "summary.csv", index=False)
    pdx = per_dataset(t)
    pdx.to_csv(o / "per_dataset.csv", index=False)
    print(s.round(3).to_string(index=False))
    fig_distribution(t, a.mapping, o / "fig_evidence_distribution.png")
    fig_confusion(t, a.mapping, o / "fig_confusion.png")
    fig_violins(t, o / "fig_per_dataset_violins.png")
    fig_errors(s, pdx, a.mapping, o / "fig_two_sided_error.png")


if __name__ == "__main__":
    main()

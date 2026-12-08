"""Consequence-paper figure drafts (Ross 2026-12-07 evening): ExCALIBR as is vs the strata model with consequence-routed
P/LP (routing rule n >= 4 P/LP per consequence, decided), every strata calibration at the dataset's production ExCALIBR
prior (calibrations pool_pp / mis_pp / ptv_pp; PTV in its own decided direction), controls out of bag.

    fig3      ExCALIBR Fig 3B adaptation: evidence distribution of the P/LP, VUS, gnomAD and B/LB samples, ExCALIBR vs
              strata routed (supplement: split by consequence)
    fig4      ExCALIBR Fig 4 adaptation: ClinVar-control confusion matrices by consequence, ExCALIBR vs strata routed
              (supplement: + strata pooled)
    fig5a     ExCALIBR Fig 5A adaptation: per-gene accuracy, ExCALIBR (x) vs strata routed (y)
    sweep     n >= 4 combined with a shift criterion (|d_gamma| > t, TV_D > u, or either), aggregated confusion
              metrics (MCC, DOR, determinate rate, two-sided error) vs the n-only rule, with dataset-bootstrap 95%
              intervals of the paired difference; criteria from the final strata fits (csq_analysis.criteria)

    python -m csq_analysis.paper_figs [--mapping tavtigian|lp_anchored] [--parts fig3,fig4,fig5a,sweep]
Writes <OUT>/<mapping>/ (OUT = consequence_paper/final/paper_figs_20261207).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from csq_analysis import temp_figures as T  # noqa: E402

F = T.F
OUT = Path("/data/ross/assay_calibration/consequence_paper/final/paper_figs_20261207")
CRIT = [F / "criteria/S1_m5_R20_full_20261204.csv", F / "criteria/S1_m5_R100_full_20261204.csv"]
MIN_N = 4
METHODS = ["excalibr", "strata_pooled", "strata_routed"]
LABEL = {"excalibr": "ExCALIBR", "strata_pooled": "Strata model, pooled P/LP",
         "strata_routed": "Strata model, consequence-specific P/LP"}
SHORT = {"excalibr": "ExCALIBR", "strata_pooled": "Strata, pooled", "strata_routed": "Strata, consequence-specific"}
GROUPS = [("all", "All controls"), ("missense", "Missense"), ("PTV", "PTV"),
          ("other", "Other (synonymous, splice, intronic, in-frame, UTR)")]
STRENGTH_COLORS = {8: "#943744", 4: "#B85C6B", 2: "#D68F99", 1: "#E6B1B8", 0: "#E0E0E0",
                   -1: "#99C8DC", -2: "#7AB5D1", -4: "#4B91A6", -8: "#2E6B7E"}
LEVELS = [8, 4, 2, 1, 0, -1, -2, -4, -8]


# ---------------------------------------------------------------- variant table (controls, VUS and gnomAD)

def variant_table(mapping):
    """One row per scored variant of every dataset: controls (OOB), VUS and the gnomAD sample (full calibration), with
    points for each method. gnomAD rows that are also controls carry their out-of-bag control points."""
    from csq_analysis import metrics as M
    T.PRIOR = "production"
    rows = pd.read_pickle(F / "rows.pkl")
    assert not rows.duplicated(["dataset", "variant_id"]).any()
    flags = rows[["dataset", "variant_id", "pop", "vus"]].rename(columns={"vus": "vus_clinvar"})
    r2 = rows.copy()
    r2["vus"] = rows.vus | (rows["pop"] & ~(rows.plp ^ rows.blb))      # keep the gnomAD sample in M.points
    std = M.points(F, "S1_m5_R20", mapping, r2, min_n=MIN_N, strats={"pool": {}}, oob=True,
                   loader=M.std_loader(T.STD, mapping, oob=True))
    st = M.points(F, "S1_m5_R20", mapping, r2, min_n=MIN_N, oob=True, loader=T.strata_loader(mapping),
                  strats={"pool": {}, "strata_routed": {"missense": "mis_mp", "PTV": "ptv_mp"}})
    st = st.rename(columns={"pool": "strata_pooled"})
    k = ["dataset", "variant_id"]
    t = std.rename(columns={"pool": "excalibr"}).merge(st[k + ["strata_pooled", "strata_routed"]], on=k, how="inner")
    t = t.drop(columns="vus").merge(flags, on=k, how="left").rename(columns={"vus_clinvar": "vus"})
    t["group"] = np.where(t.csq.isin(["missense", "PTV"]), t.csq, "other")
    return t


def load_table(mapping):
    o = OUT / mapping
    f = o / "variants.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    o.mkdir(parents=True, exist_ok=True)
    t = variant_table(mapping)
    t.to_csv(f, index=False)
    return t


def floor_levels(p):
    a = np.abs(np.asarray(p, int))
    return np.sign(p) * np.select([a >= 8, a >= 4, a >= 2, a >= 1], [8, 4, 2, 1], 0)


def conf(sub, m):
    """2 x 3 confusion (rows B/LB, P/LP; columns benign / indeterminate / pathogenic)."""
    p, b = sub.loc[sub.plp, m].to_numpy(), sub.loc[sub.blb, m].to_numpy()
    return np.array([[(b < 0).sum(), (b == 0).sum(), (b > 0).sum()], [(p < 0).sum(), (p == 0).sum(), (p > 0).sum()]])


def metrics(c):
    """Same definitions as plot_utils.compute_classification_metrics (vectorised over a leading axis)."""
    c = np.asarray(c, float)
    TN, IB, FP = c[..., 0, 0], c[..., 0, 1], c[..., 0, 2]
    FN, IP, TP = c[..., 1, 0], c[..., 1, 1], c[..., 1, 2]
    det = TP + TN + FP + FN
    tot = det + IB + IP
    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        mcc = np.where(den > 0, (TP * TN - FP * FN) / den, 0.0)
        dor = np.where((FP > 0) & (FN > 0), TP * TN / (FP * FN), np.inf)
        acc = np.where(det > 0, (TP + TN) / det, np.nan)
        cov = np.where(tot > 0, det / tot, np.nan)
    return dict(mcc=mcc, dor=dor, log_dor=np.log(dor), accuracy=acc, determinate=cov, plp_benign=FN, blb_path=FP,
                errors=FN + FP)


# ---------------------------------------------------------------- Fig 3

def _bars(ax, rows, title=None):
    """rows: list of (label, points array); horizontal 100% stacked bars in the ExCALIBR Fig 3 style."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, p) in zip(y, rows):
        p = floor_levels(p)
        n = len(p)
        left = 0.0
        for lv in LEVELS:
            k = int((p == lv).sum())
            w = 100 * k / max(n, 1)
            if k:
                ax.barh(yi, w, left=left, color=STRENGTH_COLORS[lv], edgecolor="white", linewidth=0.6, height=0.8)
                if w >= 6:
                    ax.text(left + w / 2, yi, f"{k:,}", ha="center", va="center", fontsize=10,
                            color="white" if lv in (8, 4, -4, -8) else "black")
            left += w
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _ in rows], fontsize=11)
    ax.set_xlim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")


def _sample_rows(t, methods):
    out = []
    for cname, sel in [("P/LP", t.plp), ("VUS", t.vus), ("gnomAD", t["pop"]), ("B/LB", t.blb)]:
        sub = t[sel]
        for j, m in enumerate(methods):
            lab = f"{cname} (n={len(sub):,})\n{SHORT[m]}" if j == 0 else SHORT[m]
            out.append((lab, sub[m].to_numpy()))
    return out


def _legend(fig, y=0.0):
    from matplotlib.patches import Patch
    h = [Patch(color=STRENGTH_COLORS[v], label=(f"+{v}" if v > 0 else str(v))) for v in LEVELS]
    fig.legend(handles=h, loc="lower center", ncol=9, title="Evidence strength", frameon=True, fontsize=11,
               bbox_to_anchor=(0.5, y))


def fig3(t, mapping, o):
    methods = ["excalibr", "strata_routed"]
    fig, ax = plt.subplots(figsize=(14, 9.5))
    _bars(ax, _sample_rows(t, methods))
    for k in range(1, 4):
        ax.axhline(8 - 2 * k - 0.5, color="k", lw=0.6)
    ax.set_xlabel("Percentage of variants", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _legend(fig)
    fig.savefig(o / "fig3_evidence_by_sample.png", dpi=200)
    plt.close(fig)
    # supplement: by consequence of the variant
    fig, axes = plt.subplots(3, 1, figsize=(14, 25))
    for ax, (g, gname) in zip(axes, GROUPS[1:]):
        _bars(ax, _sample_rows(t[t.group.eq(g)], methods), title=gname)
        for k in range(1, 4):
            ax.axhline(8 - 2 * k - 0.5, color="k", lw=0.6)
    axes[-1].set_xlabel("Percentage of variants", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _legend(fig)
    fig.savefig(o / "supp_fig3_evidence_by_sample_by_consequence.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4

def fig4(t, mapping, o, methods, fname):
    from analysis.confusion import draw_diverging_confusion_heatmap
    nr, nc = len(GROUPS), len(methods)
    fig, axes = plt.subplots(nr, nc, figsize=(6.2 * nc, 4.3 * nr))
    for i, (g, gname) in enumerate(GROUPS):
        sub = t if g == "all" else t[t.group.eq(g)]
        for j, m in enumerate(methods):
            ax = axes[i, j]
            c = conf(sub, m)
            mat = pd.DataFrame(c, index=["BLB", "PLP"], columns=["Normal", "IR", "Abnormal"])
            draw_diverging_confusion_heatmap(ax, mat, fontsize=16)
            ax.set_xticks([0.5, 1.5, 2.5])
            ax.set_xticklabels(["Benign", "Indeterminate", "Pathogenic"], fontsize=11)
            ax.set_yticks([0.5, 1.5])
            ax.set_yticklabels(["B/LB", "P/LP"], fontsize=12)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(LABEL[m], fontsize=14, fontweight="bold")
            if j == 0:
                ax.set_ylabel(gname.split(" (")[0], fontsize=14, fontweight="bold")
            r = metrics(c)
            v = sub[sub.vus][m].to_numpy()
            dor = float(r["dor"])
            dtxt = f"DOR: {dor:.1f}" if np.isfinite(dor) and c[0].sum() >= 5 else "DOR: n/a (too few B/LB)"
            vdet = f", VUS {100 * (v != 0).mean():.1f}%" if len(v) else ""
            ax.text(1.5, 2.25, f"{dtxt} · MCC {float(r['mcc']):.2f}\nDeterminate: Controls {100 * float(r['determinate']):.1f}%"
                    f"{vdet}", ha="center", va="top", fontsize=11, color="#555")
    fig.tight_layout(h_pad=3)
    fig.savefig(o / fname, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5A

def fig5a(t, mapping, o):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib import patheffects as pe
    t = t.assign(gene=t.dataset.str.split("_").str[0])
    rows = []
    for gene, d in t.groupby("gene"):
        ce, cr = conf(d, "excalibr"), conf(d, "strata_routed")
        me, mr = metrics(ce), metrics(cr)
        rows.append(dict(gene=gene, acc_excalibr=float(me["accuracy"]), acc_routed=float(mr["accuracy"]),
                         det_excalibr=float(me["determinate"]), det_routed=float(mr["determinate"]),
                         n_controls=int(ce.sum()), n_vus=int(d.vus.sum()), n_datasets=d.dataset.nunique(),
                         errors_excalibr=int(me["errors"]), errors_routed=int(mr["errors"])))
    g = pd.DataFrame(rows)
    g.to_csv(o / "fig5a_gene_accuracy.csv", index=False)
    ok = g[np.isfinite(g.acc_excalibr) & np.isfinite(g.acc_routed)]
    cmap = LinearSegmentedColormap.from_list("excalibr_extreme", ["#9FBCE6", "#4C72B0", "#0B1F4B"])
    norm = plt.Normalize(0.9 * ok.n_controls.min(), 1.1 * ok.n_controls.max())
    sv = np.sqrt(ok.n_vus.clip(lower=1))
    size = 100 + (sv - sv.min()) / max(sv.max() - sv.min(), 1e-9) * 700
    fig, ax = plt.subplots(figsize=(9, 8))
    lo = max(0.5, min(ok.acc_excalibr.min(), ok.acc_routed.min()) - 0.03)
    ax.plot([lo, 1.01], [lo, 1.01], "k--", alpha=0.35, lw=1.5, zorder=1)
    sc = ax.scatter(ok.acc_excalibr, ok.acc_routed, s=size, c=ok.n_controls, cmap=cmap, norm=norm, edgecolors="white",
                    alpha=0.85, linewidth=1.5, zorder=3)
    texts = []
    for r in ok.itertuples():
        moved = abs(r.acc_routed - r.acc_excalibr) >= 0.005
        tx = ax.text(r.acc_excalibr, r.acc_routed, r.gene, fontsize=10 if moved else 8.5, ha="center", va="center",
                     fontweight="bold" if moved else "normal", fontstyle="italic", zorder=10,
                     color="k" if moved else "#555")
        tx.set_path_effects([pe.Stroke(linewidth=2.25, foreground="white"), pe.Normal()])
        texts.append(tx)
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
    except ImportError:
        pass
    ax.set_xlim(lo, 1.01)
    ax.set_ylim(lo, 1.01)
    ax.set_xlabel("ExCALIBR accuracy", fontsize=14, fontweight="bold")
    ax.set_ylabel("Strata model, consequence-specific P/LP: accuracy", fontsize=13, fontweight="bold")
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    cb.set_label("Control variants", fontsize=12, fontweight="bold")
    for v in (int(ok.n_vus.min()), int(ok.n_vus.max())):
        s = 100 + (np.sqrt(max(v, 1)) - sv.min()) / max(sv.max() - sv.min(), 1e-9) * 700
        ax.scatter([], [], s=s, c="#4C72B0", label=f"{v:,}")
    ax.legend(title="VUS count", loc="lower right", frameon=True, labelspacing=1.4, borderpad=1)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(o / "fig5a_gene_accuracy.png", dpi=200)
    plt.close(fig)
    return g


def _wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def fig5_counts(t, mapping, o, min_det=20):
    """Less noisy Fig 5A alternative. A: per-gene accuracy (ExCALIBR vs strata routed) with 95% Wilson intervals, only
    genes with >= min_det determinate controls under both. B: per-gene change in counts (routed - ExCALIBR) of wrong
    evidence by direction (P/LP with benign evidence, B/LB with pathogenic evidence) and of correct evidence, genes with
    any change, sorted by net change (correct gained - wrong added)."""
    from matplotlib import patheffects as pe
    c = t[t.plp ^ t.blb].assign(gene=lambda d: d.dataset.str.split("_").str[0])
    rows = []
    for gene, d in c.groupby("gene"):
        r = dict(gene=gene, n_controls=len(d))
        for m, k in (("excalibr", "e"), ("strata_routed", "r")):
            v = d[m]
            r[f"plp_ben_{k}"] = int((d.plp & (v < 0)).sum())
            r[f"blb_path_{k}"] = int((d.blb & (v > 0)).sum())
            r[f"correct_{k}"] = int((d.plp & (v > 0)).sum() + (d.blb & (v < 0)).sum())
            r[f"det_{k}"] = int((v != 0).sum())
        rows.append(r)
    g = pd.DataFrame(rows)
    for k in ("e", "r"):
        g[f"acc_{k}"] = g[f"correct_{k}"] / g[f"det_{k}"].where(g[f"det_{k}"] > 0)
    g["d_plp_ben"] = g.plp_ben_r - g.plp_ben_e
    g["d_blb_path"] = g.blb_path_r - g.blb_path_e
    g["d_correct"] = g.correct_r - g.correct_e
    g["net"] = g.d_correct - g.d_plp_ben - g.d_blb_path
    g.to_csv(o / "fig5_gene_counts.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ok = g[(g.det_e >= min_det) & (g.det_r >= min_det)]
    le, he = _wilson(ok.correct_e, ok.det_e)
    lr_, hr = _wilson(ok.correct_r, ok.det_r)
    lo = max(0.5, min(le.min(), lr_.min()) - 0.02)
    a1.plot([lo, 1.005], [lo, 1.005], "k--", alpha=0.35, lw=1.2, zorder=1)
    a1.errorbar(ok.acc_e, ok.acc_r, xerr=np.clip([ok.acc_e - le, he - ok.acc_e], 0, None),
                yerr=np.clip([ok.acc_r - lr_, hr - ok.acc_r], 0, None),
                fmt="none", ecolor="#9FBCE6", elinewidth=1, zorder=2)
    a1.scatter(ok.acc_e, ok.acc_r, s=30 + 3 * np.sqrt(ok.det_r), color="#4C72B0", edgecolors="white", zorder=3)
    texts = []
    for r in ok.itertuples():
        moved = abs(r.acc_r - r.acc_e) >= 0.01
        tx = a1.text(r.acc_e, r.acc_r, r.gene, fontsize=9.5 if moved else 7.5, fontstyle="italic", zorder=4,
                     fontweight="bold" if moved else "normal", color="k" if moved else "#777")
        tx.set_path_effects([pe.Stroke(linewidth=2, foreground="white"), pe.Normal()])
        texts.append(tx)
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=a1, arrowprops=dict(arrowstyle="-", color="#999", lw=0.5))
    except ImportError:
        pass
    a1.set_xlim(lo, 1.005)
    a1.set_ylim(lo, 1.005)
    a1.set_xlabel("ExCALIBR accuracy", fontsize=12, fontweight="bold")
    a1.set_ylabel("Strata model, consequence-specific P/LP: accuracy", fontsize=12, fontweight="bold")
    a1.set_title(f"A  Genes with ≥ {min_det} controls receiving evidence under both ({len(ok)} of {len(g)})\n"
                 "    bars = 95% Wilson interval; bold = moved ≥ 0.01", fontsize=10, loc="left")
    a1.grid(alpha=0.3)
    a1.spines[["top", "right"]].set_visible(False)

    ch = g[(g.d_plp_ben != 0) | (g.d_blb_path != 0) | (g.d_correct != 0)].sort_values("net")
    y = np.arange(len(ch))
    h = 0.27
    a2.barh(y + h, -ch.d_plp_ben, h, color="#C44E52", label="P/LP with benign evidence (fewer → right)")
    a2.barh(y, -ch.d_blb_path, h, color="#DD8452", label="B/LB with pathogenic evidence (fewer → right)")
    a2.barh(y - h, ch.d_correct, h, color="#4C72B0", label="Correct evidence (more → right)")
    a2.axvline(0, color="k", lw=0.8)
    a2.set_yticks(y)
    a2.set_yticklabels([f"{r.gene}  (n={r.n_controls})" for r in ch.itertuples()], fontsize=8.5, fontstyle="italic")
    a2.set_xscale("symlog", linthresh=10)
    a2.set_xlabel("Change vs ExCALIBR, control variants (right = better)", fontsize=12, fontweight="bold")
    a2.set_title("B  Genes with any change; sorted by net change", fontsize=10, loc="left")
    a2.legend(loc="lower right", fontsize=9, frameon=True)
    a2.grid(axis="x", alpha=0.3)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(o / "fig5_gene_counts.png", dpi=200)
    plt.close(fig)
    return g


# ---------------------------------------------------------------- sweep: n >= 4 plus a shift criterion

def criteria():
    c = pd.concat([pd.read_csv(f) for f in CRIT], ignore_index=True).drop_duplicates("dataset", keep="last")
    return c.set_index("dataset")[["d_gamma_med", "tv_D_med", "n_plp_missense", "n_plp_PTV", "testable"]]


def per_dataset_parts(t):
    """{dataset: {'other': conf, 'missense': (pooled conf, routed conf), 'PTV': (...)}} over controls."""
    out = {}
    for ds, d in t[t.plp ^ t.blb].groupby("dataset"):
        e = {"other": conf(d[d.group.eq("other")], "strata_pooled")}
        for g in ("missense", "PTV"):
            s = d[d.group.eq(g)]
            e[g] = (conf(s, "strata_pooled"), conf(s, "strata_routed"))
        e["excalibr"] = conf(d, "excalibr")
        out[ds] = e
    return out


def sweep(t, mapping, o, n_boot=1000, seed=0):
    parts = per_dataset_parts(t)
    dss = sorted(parts)
    cr = criteria().reindex(dss)
    nplp = t[t.plp].groupby(["dataset", "group"]).size().unstack(fill_value=0).reindex(dss).fillna(0)
    dg, tv = cr.d_gamma_med.abs().to_numpy(), cr.tv_D_med.to_numpy()
    n_ok = {g: (nplp.get(g, 0) >= MIN_N).to_numpy() for g in ("missense", "PTV")}
    base = {g: np.stack([parts[d][g][0] for d in dss]) for g in ("missense", "PTV")}
    rout = {g: np.stack([parts[d][g][1] for d in dss]) for g in ("missense", "PTV")}
    other = np.stack([parts[d]["other"] for d in dss])
    exc = np.stack([parts[d]["excalibr"] for d in dss])

    def mats(route):  # route: {g: bool per dataset} -> per-dataset total confusion, and per consequence
        m = {g: np.where(route[g][:, None, None], rout[g], base[g]) for g in ("missense", "PTV")}
        return other + m["missense"] + m["PTV"], m

    rules = [("n only", lambda: (np.ones(len(dss), bool), "n only", np.nan, np.nan))]
    grid_t = np.round(np.arange(0, 0.501, 0.025), 3)
    grid_u = np.round(np.arange(0, 0.601, 0.025), 3)
    specs = [("dg", x, np.nan) for x in grid_t] + [("tvd", np.nan, u) for u in grid_u]
    specs += [("dg_or_tvd", x, u) for x in (0.05, 0.1, 0.15, 0.2, 0.3) for u in (0.1, 0.2, 0.3, 0.4)]
    specs += [("dg_and_tvd", x, u) for x in (0.05, 0.1, 0.15, 0.2) for u in (0.1, 0.2, 0.3)]
    rng = np.random.default_rng(seed)
    B = rng.integers(0, len(dss), size=(n_boot, len(dss)))
    tot0, m0 = mats(n_ok)
    rows = []
    for kind, x, u in [("n only", np.nan, np.nan)] + specs:
        for untestable in (("route", "pool") if kind != "n only" else ("-",)):
            if kind == "n only":
                crit = np.ones(len(dss), bool)
            else:
                a = dg > x if kind in ("dg", "dg_or_tvd", "dg_and_tvd") else None
                b = tv > u if kind in ("tvd", "dg_or_tvd", "dg_and_tvd") else None
                crit = a if b is None else b if a is None else (a | b) if kind == "dg_or_tvd" else (a & b)
                nan = (np.isnan(dg) if kind == "dg" else np.isnan(tv) if kind == "tvd" else np.isnan(dg) | np.isnan(tv))
                crit = np.where(nan, untestable == "route", crit)
            route = {g: n_ok[g] & crit for g in ("missense", "PTV")}
            tot, m = mats(route)
            for scope, cur, ref in [("all", tot, tot0), ("missense", m["missense"], m0["missense"]),
                                    ("PTV", m["PTV"], m0["PTV"])]:
                if scope == "PTV":
                    continue                                   # 1 B/LB PTV: no PTV MCC / DOR
                pt, p0 = metrics(cur.sum(0)), metrics(ref.sum(0))
                bt, b0 = metrics(cur[B].sum(1)), metrics(ref[B].sum(1))
                r = dict(kind=kind, dg_t=x, tvd_u=u, untestable=untestable, scope=scope,
                         n_routed_mis=int(route["missense"].sum()), n_routed_ptv=int(route["PTV"].sum()))
                for k in ("mcc", "log_dor", "accuracy", "determinate", "plp_benign", "blb_path", "errors"):
                    r[k] = float(pt[k])
                    dlt = bt[k] - b0[k]
                    dlt = dlt[np.isfinite(dlt)]
                    r[f"d_{k}"] = float(pt[k] - p0[k])
                    r[f"d_{k}_lo"], r[f"d_{k}_hi"] = (np.percentile(dlt, [2.5, 97.5]) if len(dlt) else (np.nan, np.nan))
                r["dor"] = float(np.exp(pt["log_dor"]))
                rows.append(r)
    s = pd.DataFrame(rows)
    ex = metrics(exc.sum(0))
    s.attrs["excalibr"] = {k: float(v) for k, v in ex.items()}
    s.to_csv(o / "sweep_shift_criteria.csv", index=False)
    _fig_sweep(s, ex, mapping, o)
    return s


def _fig_sweep(s, ex, mapping, o):
    base = s[(s.kind == "n only") & (s.scope == "all")].iloc[0]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5), sharey="col")
    cols = [("mcc", "MCC"), ("log_dor", "log DOR"), ("plp_benign", "P/LP with benign evidence"),
            ("blb_path", "B/LB with pathogenic evidence")]
    for i, (kind, xcol, xl) in enumerate([("dg", "dg_t", "|Δγ| threshold t (route if n ≥ 4 and |Δγ| > t)"),
                                          ("tvd", "tvd_u", "TV_D threshold u (route if n ≥ 4 and TV_D > u)")]):
        for j, (k, kl) in enumerate(cols):
            ax = axes[i, j]
            for unt, colr in (("route", "#D9480F"), ("pool", "#495057")):
                d = s[(s.kind == kind) & (s.scope == "all") & (s.untestable == unt)].sort_values(xcol)
                ax.fill_between(d[xcol], base[k] + d[f"d_{k}_lo"], base[k] + d[f"d_{k}_hi"], color=colr, alpha=0.15,
                                lw=0)
                ax.plot(d[xcol], d[k], "-o", ms=3, color=colr,
                        label=f"untestable datasets {'routed by n' if unt == 'route' else 'pooled'}")
            ax.axhline(base[k], color="#D9480F", ls=":", lw=1.2, label="n ≥ 4 only (decided)")
            exv = ex[k] if k != "log_dor" else ex["log_dor"]
            ax.axhline(float(exv), color="#1f77b4", ls="--", lw=1.2, label="ExCALIBR")
            ax.set_xlabel(xl, fontsize=9.5)
            if i == 0:
                ax.set_title(kl + " (all controls)", fontsize=11)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Does a shift criterion on top of n ≥ 4 help? Aggregated controls, {mapping}, production prior, out of bag "
                 "(band: dataset-bootstrap 95% interval of the difference from n-only, drawn around n-only)",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(o / "sweep_shift_criteria.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2 (model fits by consequence + evidence)

# largest changes vs ExCALIBR (Tavtigian, production prior): LDLR abundance missense errors -129; GCK abundance missense
# +28 correct, errors unchanged; Giacomelli combined score PTV errors -9; DDX3X missense errors -7
SHOWCASE = ["LDLR_Tabet_2025_abundance", "GCK_Gersing_2024_abundance",
            "TP53_Giacomelli_2018_combined_score_clinvar_2018", "DDX3X_Radford_2023"]
# genes whose accuracy drops (Fig 5A), plus TP53 Boettcher (missense errors +12, the largest loss)
ACC_DROP = ["CBS_Sun_2020_low_B6", "NDUFAF6_Sung_2024", "OTC_Lo_2023", "SCN5A_Glazer_2020",
            "TP53_Boettcher_2019_clinvar_2018"]
PP = {"pool": ("pool_pp", "pool_mp"), "missense": ("mis_pp", "mis_mp"), "PTV": ("ptv_pp", "ptv_mp")}
SAMPLE_COLORS = {"P/LP missense": "#D68F99", "P/LP PTV": "#943744", "B/LB": "#4A9BC7", "gnomAD": "#B0B0B0",
                 "Synonymous": "#8FBC8F"}
POINT_CMAP = {p: c for p, c in zip(range(-8, 9), ["#2E6B7E"] * 4 + ["#4B91A6", "#5E9FB5", "#7AB5D1", "#99C8DC",
                                                                       "#E0E0E0", "#E6B1B8", "#D68F99", "#C77783",
                                                                       "#B85C6B", "#A84A59", "#9C404E", "#943744",
                                                                       "#943744"])}


def _densities(ds, x, n_boot=200):
    """Per-bootstrap composite densities of the strata model on grid x: {(arm, role): (n_boot, len(x))} for the
    pooled, missense-specific and PTV-specific compositions (roles P, B, g, s)."""
    from scipy.stats import skewnorm
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, sub_of
    from csq_analysis import strata_uni as U
    from src.assay_calibration.fit_utils.strata import compose_weights
    cfg = "S1_m5_R100" if ds in T.R100 else "S1_m5_R20"
    rec, _ = load_fits(F, cfg, ds)
    us, _ = layout(F, ds, FIT_CONFIGS[config_of(cfg)], sub_of(cfg))
    K = production_settings(ds)["K"]
    keys = sorted(rec, key=int)[:n_boot]
    out = {}
    for name, (_, base) in PP.items():
        M = us.composition(base)
        dens = {r: [] for r in range(4)}
        for s in keys:
            r = (rec[s] or {}).get(f"{K}c")
            if not r or "fit" not in r:
                continue
            W = compose_weights(np.asarray(r["fit"]["weights"], float), M)
            comp = np.array([skewnorm.pdf(x, a, loc, sc) for a, loc, sc in r["fit"]["component_params"]])
            for ri in range(4):
                if np.all(np.isfinite(W[ri])):
                    dens[ri].append(W[ri] @ comp)
        for ri in range(4):
            if dens[ri]:
                out[(name, U.ROLES[ri])] = np.array(dens[ri])
    return out


def _pts_grid(cal, x):
    from src.assay_calibration.fit_utils.fit import assign_points
    from csq_analysis.metrics import _ranges
    rg = _ranges(cal)
    if rg is None and cal and "point_ranges" in cal:     # calibrated, but no evidence anywhere
        rg = {int(k): [(float(a), float(b)) for a, b in v] for k, v in cal["point_ranges"].items() if v}
    if rg is None:
        return None
    return np.asarray(assign_points(x, rg), int) if rg else np.zeros(len(x), int)


def _cal(name, ds, mapping):
    from csq_analysis.calibrate import load
    from csq_analysis.metrics import std_loader
    if name == "excalibr":
        return std_loader(T.STD, mapping)("pool", ds)
    cfg = "S1_m5_R100" if ds in T.R100 else "S1_m5_R20"
    return load(F, cfg, PP[name][0], mapping, ds)


def _strip(ax, x, pts, label):
    if pts is None:
        ax.text(0.5, 0.5, "not used: fewer than 4 P/LP of this consequence (pooled P/LP applies)" if "< 4" in label
                else "not calibrated", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#555")
    else:
        edges = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
        for i in range(len(x)):
            ax.axvspan(edges[i], edges[i + 1], color=POINT_CMAP[int(np.clip(pts[i], -8, 8))], lw=0)
    ax.set_yticks([0.5])
    ax.set_yticklabels([label], fontsize=9.5)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig2(datasets, mapping, o, fname, with_pooled=False, n_boot=200):
    """ExCALIBR Fig 2 adaptation, one column per dataset: score histograms of P/LP missense, P/LP PTV, B/LB, gnomAD and
    synonymous with the strata model's composite densities (median, 5-95% band over bootstraps; P/LP panels: solid =
    consequence-specific composition, dashed = pooled P/LP), then evidence strips: ExCALIBR (production fits, pooled
    P/LP), [strata pooled], and the consequence-specific calibrations used for missense / PTV variants (n >= 4), each
    with that consequence's control errors (out of bag)."""
    rows = pd.read_pickle(F / "rows.pkl")
    vt = load_table(mapping)
    from analysis.plot_common import display_name
    panels = [("P/LP missense", lambda r: r.plp & r.csq.eq("missense"), [("missense", "P"), ("pool", "P")]),
              ("P/LP PTV", lambda r: r.plp & r.csq.eq("PTV"), [("PTV", "P"), ("pool", "P")]),
              ("B/LB", lambda r: r.blb, [("pool", "B")]),
              ("gnomAD", lambda r: r["pop"], [("pool", "g")]),
              ("Synonymous", lambda r: r.syn, [("pool", "s")])]
    strips = [("excalibr", "ExCALIBR (pooled P/LP)")] + ([("pool", "Strata, pooled P/LP")] if with_pooled else [])
    strips += [("missense", "Strata, missense P/LP"), ("PTV", "Strata, PTV P/LP")]
    nc = len(datasets)
    hr = [1] * len(panels) + [0.36] * len(strips)
    fig, axes = plt.subplots(len(hr), nc, figsize=(6.3 * nc, 1.55 * len(panels) + 0.7 * len(strips) + 1.6),
                             gridspec_kw=dict(height_ratios=hr, hspace=0.2), squeeze=False)
    for j, ds in enumerate(datasets):
        r = rows[rows.dataset.eq(ds)]
        x0, x1 = np.nanpercentile(r.score, [0.3, 99.7])
        pad = 0.05 * (x1 - x0)
        x = np.linspace(x0 - pad, x1 + pad, 600)
        dens = _densities(ds, x, n_boot)
        bins = np.linspace(x[0], x[-1], 45)
        bw = bins[1] - bins[0]
        nplp = r[r.plp].csq.value_counts()
        prior = (_cal("pool", ds, mapping) or {}).get("prior")
        for i, (lab, sel, dkeys) in enumerate(panels):
            ax = axes[i, j]
            s = r[sel(r)].score.dropna()
            ax.hist(s, bins=bins, color=SAMPLE_COLORS[lab], edgecolor="black", linewidth=0.5, alpha=0.9)
            for k, (arm, role) in enumerate(dkeys):
                d = dens.get((arm, role))
                if d is None or not len(s):
                    continue
                q = np.percentile(d, [5, 50, 95], axis=0) * len(s) * bw
                ax.fill_between(x, q[0], q[2], color="#555", alpha=0.18 if k == 0 else 0.0, lw=0)
                ax.plot(x, q[1], color="#333", lw=1.6 if k == 0 else 1.2, ls="-" if k == 0 else "--",
                        label=None)
            extra = f", prior={prior:.3f}" if lab == "gnomAD" and prior else ""
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SAMPLE_COLORS[lab])], labels=[f"{lab}\n(n={len(s):,}{extra})"],
                      loc="upper left", fontsize=9, frameon=True)
            ax.set_xlim(x[0], x[-1])
            ax.tick_params(labelbottom=False, labelsize=8)
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("Count", fontsize=10)
        d = vt[vt.dataset.eq(ds) & (vt.plp ^ vt.blb)]
        for k, (name, lab) in enumerate(strips):
            ax = axes[len(panels) + k, j]
            routed = name in ("missense", "PTV") and nplp.get(name, 0) >= MIN_N
            cal = _cal(name, ds, mapping) if (name in ("excalibr", "pool") or routed) else None
            _strip(ax, x, _pts_grid(cal, x) if cal else None,
                   lab if (name in ("excalibr", "pool") or routed) else f"{lab} (n {nplp.get(name, 0)} < 4)")
            col = {"excalibr": "excalibr", "pool": "strata_pooled"}.get(name, "strata_routed")
            sub = d if name in ("excalibr", "pool") else d[d.group.eq(name)]
            if name in ("missense", "PTV") and not routed:
                sub = sub.iloc[0:0]
            if len(sub):
                parts_ = []
                for g in (("missense", "PTV") if name in ("excalibr", "pool") else (name,)):
                    q = sub[sub.group.eq(g)]
                    if not len(q):
                        continue
                    pb, bp = int((q.plp & (q[col] < 0)).sum()), int((q.blb & (q[col] > 0)).sum())
                    parts_.append(f"{g}: P/LP benign {pb}/{int(q.plp.sum())}, B/LB pathogenic {bp}/{int(q.blb.sum())}")
                tag = " · ".join(parts_)
                ax.text(1.0, 1.04, tag, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#333",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
            ax.set_xlim(x[0], x[-1])
            ax.tick_params(labelbottom=(k == len(strips) - 1), labelsize=8)
            if j:
                ax.set_yticklabels([])
        axes[-1, j].set_xlabel("Assay score", fontsize=11)
        gene, rest = display_name(ds).replace("_", " ").split(" ", 1)
        axes[0, j].set_title(f"$\\it{{{gene}}}$ – {rest}", fontsize=12, fontweight="bold")
        axes[0, j].text(-0.02, 1.08, f"({chr(65 + j)})", transform=axes[0, j].transAxes, fontsize=13, fontweight="bold")
    from matplotlib.patches import Patch
    h = [Patch(color=POINT_CMAP[v], label=(f"+{v}" if v > 0 else str(v))) for v in range(8, -9, -1) if v in
         (8, 6, 4, 3, 2, 1, 0, -1, -2, -3, -4, -8)]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.01, 0.035, "Curves: strata model composite density (median, band 5–95% of bootstraps); P/LP panels: solid = "
             "consequence-specific, dashed = pooled P/LP. Strips: points across the score range (Tavtigian floored levels "
             "as computed); right-hand text: out-of-bag control errors." if mapping == "tavtigian" else
             "Curves: strata model composite density (median, 5–95% band); solid = consequence-specific, dashed = pooled.",
             fontsize=8, color="#555")
    fig.subplots_adjust(left=0.08 if nc > 1 else 0.2, right=0.98, top=0.95, bottom=0.09)
    fig.savefig(o / fname, dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", default="tavtigian")
    ap.add_argument("--parts", default="fig3,fig4,fig5a,sweep")
    a = ap.parse_args()
    o = OUT / a.mapping
    o.mkdir(parents=True, exist_ok=True)
    t = load_table(a.mapping)
    print(a.mapping, len(t), "rows;", t.dataset.nunique(), "datasets; P/LP", int(t.plp.sum()), "B/LB", int(t.blb.sum()),
          "VUS", int(t.vus.sum()), "gnomAD", int(t["pop"].sum()))
    parts = a.parts.split(",")
    if "fig3" in parts:
        fig3(t, a.mapping, o)
    if "fig4" in parts:
        fig4(t, a.mapping, o, ["excalibr", "strata_routed"], "fig4_confusion_by_consequence.png")
        fig4(t, a.mapping, o, METHODS, "supp_fig4_confusion_by_consequence_with_pooled.png")
    if "fig5a" in parts:
        g = fig5a(t, a.mapping, o)
        print(g.sort_values("acc_routed").to_string(index=False))
    if "fig5counts" in parts:
        g = fig5_counts(t, a.mapping, o)
        print(g.sort_values("net")[["gene", "n_controls", "det_e", "det_r", "acc_e", "acc_r", "d_plp_ben", "d_blb_path",
                                     "d_correct", "net"]].round(3).to_string(index=False))
    if "fig2" in parts:
        fig2(SHOWCASE, a.mapping, o, "fig2_model_fits_by_consequence.png")
        fig2(ACC_DROP, a.mapping, o, "diag_accuracy_drop_datasets.png", with_pooled=True)
    if "sweep" in parts:
        s = sweep(t, a.mapping, o)
        pd.set_option("display.width", 250)
        print(s[s.scope.eq("all")][["kind", "dg_t", "tvd_u", "untestable", "n_routed_mis", "n_routed_ptv", "mcc", "d_mcc",
                                    "d_mcc_lo", "d_mcc_hi", "dor", "plp_benign", "blb_path", "determinate"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()

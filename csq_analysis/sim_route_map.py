"""2-D map of when benign-side routing beats pooling in simulation: routed (benign side from the missense arm) minus
pooled |log LR error| against the TRUE LR, by missense P/LP n x d_gamma (estimated, as a gate sees it, and true, as
the oracle reference), at the median LR (50/50: bias only) and at the conservative 5/95 LR (bias + bound width).

Each bin: mean difference over runs, 95% CI from a cluster bootstrap over simulation cells (a cell's replicates
resampled together), Tavtigian point units (log LR / (log 350 / 8)); negative = routing closer to the truth. Bins with
fewer than MIN_RUNS runs or MIN_CELLS cells are left blank.

    python -m csq_analysis.sim_route_map <sim_dir> [--blocks crossed,lhs,n_x_detection] [--boot 2000]
writes <sim_dir>/analysis_lr/route_map_n_dgamma.{csv,png,pdf}
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_BINS, N_LABELS = [0, 10, 20, 40, 80, np.inf], ["≤10", "11–20", "21–40", "41–80", ">80"]
DG_BINS = [-1, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 1]
DG_LABELS = ["< −0.2", "−0.2 to −0.1", "−0.1 to −0.05", "|Δγ| < 0.05", "0.05 to 0.1", "0.1 to 0.2", "> 0.2"]
LEVELS = {"lr_med": "median LR (50/50): bias only", "lr": "5/95 conservative LR: bias + bound width"}
SHIFTS = {"est": "estimated Δγ (bootstrap median)", "true": "true Δγ (oracle reference)"}
MIN_RUNS, MIN_CELLS = 8, 3
POOLED, ROUTED = "arm:pool", "side:always|none"
METRICS = ("err", "over_ben", "under_ben", "over_path", "under_path")


def differences(sim_dir, blocks=None):
    """One row per run: routed - pooled for every LR-level metric, plus n, true / estimated d_gamma and the cell."""
    a = Path(sim_dir) / "analysis_lr"
    df = pd.read_pickle(a / "per_run.pkl.gz")
    cr = pd.read_pickle(a / "criteria.pkl.gz").set_index("task")
    d = df[df.option.isin([POOLED, ROUTED])]
    if blocks:
        d = d[d.sx_block.isin(blocks)]
    cols = [f"{lv}_{m}_all" for lv in LEVELS for m in METRICS]
    p = d.pivot_table(index=["task", "cell_id"], columns="option", values=cols)
    out = pd.DataFrame({c: p[(c, ROUTED)] - p[(c, POOLED)] for c in cols}).reset_index()
    out["n"] = out.task.map(cr.n_mis)
    out["dg_true"], out["dg_est"] = out.task.map(cr.true_d_gamma), out.task.map(cr.dg)
    out["nb"] = pd.cut(out.n, N_BINS, labels=N_LABELS)
    for s in SHIFTS:
        out[f"sb_{s}"] = pd.cut(out[f"dg_{s}"], DG_BINS, labels=DG_LABELS)
    return out[out.n >= 1]


def cluster_ci(v, cells, boot, rng):
    """Mean of v and its 95% CI, resampling cells (all of a cell's runs together)."""
    g = pd.Series(v).groupby(np.asarray(cells))
    s, k = g.sum().to_numpy(), g.size().to_numpy()
    idx = rng.integers(0, len(s), (boot, len(s)))
    bs = s[idx].sum(1) / k[idx].sum(1)
    return float(v.mean()), *np.quantile(bs, [0.025, 0.975])


def grid(d, boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in SHIFTS:
        for (nb, sb), g in d.groupby(["nb", f"sb_{s}"], observed=False):
            r = dict(shift=s, n_bin=nb, dg_bin=sb, runs=len(g), cells=g.cell_id.nunique())
            for lv in LEVELS:
                for m in METRICS:
                    c = f"{lv}_{m}_all"
                    if r["runs"] >= MIN_RUNS and r["cells"] >= MIN_CELLS:
                        r[f"{c}"], r[f"{c}_lo"], r[f"{c}_hi"] = cluster_ci(g[c].to_numpy(float), g.cell_id, boot, rng)
                    else:
                        r[f"{c}"] = r[f"{c}_lo"] = r[f"{c}_hi"] = np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def plot(t, path, vmax=0.6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    # diverging blue (routing better) - neutral gray - red (routing worse); reference palette poles
    cmap = LinearSegmentedColormap.from_list("route", ["#257de0", "#efefef", "#ec4647"])
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    ink, ink2 = "#191919", "#666666"
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), constrained_layout=True)
    for i, (s, slab) in enumerate(SHIFTS.items()):
        for j, (lv, llab) in enumerate(LEVELS.items()):
            ax = axes[i, j]
            g = t[t["shift"] == s]
            c = f"{lv}_err_all"
            M = g.pivot(index="n_bin", columns="dg_bin", values=c).reindex(index=N_LABELS, columns=DG_LABELS)
            L = g.pivot(index="n_bin", columns="dg_bin", values=f"{c}_lo").reindex(index=N_LABELS, columns=DG_LABELS)
            H = g.pivot(index="n_bin", columns="dg_bin", values=f"{c}_hi").reindex(index=N_LABELS, columns=DG_LABELS)
            R = g.pivot(index="n_bin", columns="dg_bin", values="runs").reindex(index=N_LABELS, columns=DG_LABELS)
            ax.imshow(np.ma.masked_invalid(M.to_numpy(float)), cmap=cmap, norm=norm, aspect="auto")
            ax.set_facecolor("#ffffff")
            for y in range(M.shape[0]):
                for x in range(M.shape[1]):
                    m, lo, hi, n = M.iat[y, x], L.iat[y, x], H.iat[y, x], R.iat[y, x]
                    if not np.isfinite(m):
                        ax.text(x, y, "—" if not np.isfinite(n) or n == 0 else f"({int(n)} runs)", ha="center",
                                va="center", fontsize=7.5, color=ink2)
                        continue
                    sig = lo > 0 or hi < 0
                    ax.text(x, y - 0.17, f"{m:+.2f}", ha="center", va="center", fontsize=10.5, color=ink,
                            fontweight="bold" if sig else "normal")
                    ax.text(x, y + 0.13, f"[{lo:+.2f}, {hi:+.2f}]", ha="center", va="center", fontsize=7.5, color=ink)
                    ax.text(x, y + 0.36, f"{int(n)} runs", ha="center", va="center", fontsize=6.5,
                            color=ink if abs(m) > 0.3 else ink2)         # readable on saturated fills
                    if sig:                                     # CI excludes 0: outlined, not colour alone
                        ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fill=False, lw=1.6, ec=ink))
            ax.set_xticks(range(len(DG_LABELS)), DG_LABELS, fontsize=8.5, color=ink)
            ax.set_yticks(range(len(N_LABELS)), N_LABELS, fontsize=9, color=ink)
            ax.set_xlabel(slab, fontsize=9.5, color=ink)
            ax.set_ylabel("missense P/LP n", fontsize=9.5, color=ink)
            ax.set_title(f"{llab}  ·  by {slab.split(' (')[0]}", fontsize=10.5, color=ink, loc="left")
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label(f"routed − pooled |log LR error| vs true LR (points; colour capped at ±{vmax:g})\n"
                 "blue: routing closer to truth · red: pooled closer",
                 fontsize=9, color=ink)
    cb.outline.set_visible(False)
    fig.suptitle("Benign-side routing vs pooling, by missense P/LP n and Δγ (simulation, SX crossed design). "
                 "Mean [95% cell-cluster bootstrap CI]; outlined = CI excludes 0; blank = < 8 runs or < 3 cells",
                 fontsize=10.5, color=ink, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170)
    plt.close(fig)


DET = {"missense detected more": "#257de0", "similar detection": "#f47230", "missense detected less": "#00b894"}


def story_data(sim_dir):
    """The n block (missense P/LP n 5-80 set by design x detection x prior 0.09 / 0.3, 20 PTV P/LP): routed - pooled
    |log LR error| vs the true LR per run, at the median and 5/95 LR."""
    import json
    from csq_analysis.sim import _task_id
    a = Path(sim_dir) / "analysis_lr"
    cells = {_task_id(t): t["cell"] for t in json.loads((Path(sim_dir) / "tasks.json").read_text())}
    df = pd.read_pickle(a / "per_run.pkl.gz")
    d = df[df.sx_block.eq("n_x_detection") & df.option.isin([POOLED, ROUTED])]
    p = d.pivot_table(index="task", columns="option", values=["lr_med_err_all", "lr_err_all"])
    x = pd.DataFrame({lv: p[(f"{lv}_err_all", ROUTED)] - p[(f"{lv}_err_all", POOLED)] for lv in LEVELS})
    c = [cells[t] for t in x.index]
    x["n"] = [round(k["n_plp"] * k["plp_mix"]["missense"]) for k in c]
    x["det"] = ["missense detected less" if k["mis_mech"]["other"] > 0.4 else
                "missense detected more" if k["tau_ptv"] < 0.9 else "similar detection" for k in c]
    return x.reset_index()


def story(sim_dir, boot=2000, seed=0):
    """Two panels, one line per detection condition against missense P/LP n: does routing the benign side to the
    missense arm get closer to the true LR than pooling? Left the median LR (bias), right the 5/95 LR (bias + width).
    Band: 95% bootstrap CI over runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = story_data(sim_dir)
    rng = np.random.default_rng(seed)
    ink, ink2, grid_c = "#191919", "#666666", "#e6e6e6"
    titles = {"lr_med": "A. Median LR: estimation bias only", "lr": "B. 5/95 bounded LR: bias + small-sample width"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, constrained_layout=True)
    rows = []
    for ax, lv in zip(axes, LEVELS):
        ax.axhline(0, color=ink2, lw=1, zorder=1)
        ends = {}
        for det, col in DET.items():
            g = x[x.det.eq(det)]
            ns = sorted(g.n.unique())
            m, lo, hi = [], [], []
            for n in ns:
                v = g.loc[g.n.eq(n), lv].to_numpy(float)
                bs = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
                m.append(v.mean()); lo.append(np.quantile(bs, 0.025)); hi.append(np.quantile(bs, 0.975))
                rows.append(dict(level=lv, detection=det, n=n, runs=len(v), diff=m[-1], lo=lo[-1], hi=hi[-1]))
            ax.fill_between(ns, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
            ax.plot(ns, m, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
            ends[det] = (ns[-1], m[-1])
        if lv == "lr":                                        # direct labels at the line ends, spread apart
            ys = sorted(ends.items(), key=lambda kv: kv[1][1])
            prev = -np.inf
            for det, (xe, ye) in ys:
                yl = max(ye, prev + 0.13)
                prev = yl
                ax.annotate(det, (xe, ye), xytext=(xe * 1.12, yl), textcoords="data", va="center", fontsize=9.5,
                            color=ink, arrowprops=dict(arrowstyle="-", color=ink2, lw=0.6) if abs(yl - ye) > 0.02
                            else None)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
        ax.minorticks_off()
        ax.set_xlim(4.3, 160 if lv == "lr" else 95)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel("missense P/LP variants in the truth set", fontsize=10, color=ink)
        ax.set_title(titles[lv], fontsize=11, color=ink, loc="left")
        ax.grid(axis="y", color=grid_c, lw=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=ink2)
        ax.text(4.6, 1.08, "↑ pooling closer to the truth", fontsize=8.5, color=ink2, va="top")
        ax.text(4.6, -1.08, "↓ routing closer to the truth", fontsize=8.5, color=ink2, va="bottom")
    axes[0].set_ylabel("routed − pooled error vs the true LR\n(|log LR| error, points)", fontsize=10, color=ink)
    hs = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=6, mec="white") for c in DET.values()]
    axes[0].legend(hs, list(DET), frameon=False, fontsize=9, loc="lower right")
    out = Path(sim_dir) / "analysis_lr" / "route_story_n"
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{out}.csv", index=False)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_dir")
    ap.add_argument("--blocks", default="crossed,lhs,n_x_detection",
                    help="sx_block values to include (the splice benign-reference block is a separate question)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--story", action="store_true", help="the n-block line figure (route_story_n) instead")
    a = ap.parse_args()
    if a.story:
        print(f"-> {story(a.sim_dir, a.boot)}.{{png,pdf,csv}}")
        return
    d = differences(a.sim_dir, a.blocks.split(",") if a.blocks else None)
    t = grid(d, a.boot)
    out = Path(a.sim_dir) / "analysis_lr" / "route_map_n_dgamma"
    t.to_csv(f"{out}.csv", index=False)
    plot(t, out)
    print(f"{d.task.nunique()} runs, {d.cell_id.nunique()} cells -> {out}.{{csv,png,pdf}}")


if __name__ == "__main__":
    main()

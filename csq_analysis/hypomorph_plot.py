"""Shared figure for the hypomorph label prototypes (csq_analysis.hypomorph, csq_analysis.hypomorph_comp; Ross
2026-12-09: show the data and the fits, not only the probabilities, with an evidence-style bar of the label regions).

Panels (shared score axis):
    1  controls: histograms of the routed P/LP sample, the standard reference, B/LB missense (and P/LP PTV), with the
       fitted composite densities (median over fits, 10-90% band)
    2  all assayed missense: histogram with the fitted mixture split into its classes (stacked, median over fits)
    3  class probability at each score (median over fits)
    4  bars per mapping: points of the applicable calibration (5/95, production prior) and the label region at each
       score (the per-variant label rule applied on the score grid)
Curves are saved per dataset as npz next to the figures so they can be redrawn without the fits.
"""
from __future__ import annotations

import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

LABELS = [("pathogenic points", "#f4a582"), ("hypomorph, pathogenic-leaning", "#B8860B"),
          ("hypomorph, tolerated-leaning", "#F0D78C"), ("underpowered", "#B39DDB"), ("overlap", "#DDDDDD"),
          ("benign points", "#92c5de")]
LAB_CODE = {"scored_p": 0, "hypo_path": 1, "hypo_tol": 2, "underpowered": 3, "overlap": 4, "scored_b": 5}
LAB_CMAP = ListedColormap([c for _, c in LABELS])
LAB_NORM = BoundaryNorm(np.arange(-0.5, len(LABELS) + 0.5, 1), LAB_CMAP.N)


def bref():
    from csq_analysis import hypomorph as H
    sys.path.insert(0, str(H.BREF))
    import bref_data as BD
    return BD


def grid_labels(pts, hyp, lean_path, wide):
    """Label code per grid score: the per-variant rule (scored / hypo_path / hypo_tol / underpowered / overlap)."""
    lab = np.where(wide, LAB_CODE["underpowered"], LAB_CODE["overlap"])
    lab = np.where(hyp & lean_path, LAB_CODE["hypo_path"], lab)
    lab = np.where(hyp & ~lean_path, LAB_CODE["hypo_tol"], lab)
    lab = np.where(pts >= 1, LAB_CODE["scored_p"], lab)
    lab = np.where(pts <= -1, LAB_CODE["scored_b"], lab)
    return lab.astype(float)


def grid_points(arm, mapping, ds, grid):
    BD = bref()
    from src.assay_calibration.fit_utils.fit import assign_points
    c = BD.cal(arm, mapping, ds)
    rg = BD.ranges(c)
    return None if rg is None else np.asarray(assign_points(grid, rg), float)


def _hist(a, x, bins, col, lw, label, w=None):
    ok = np.isfinite(x)
    x, w = x[ok], (w[ok] if w is not None else None)
    if len(x) >= 5:
        h, e = np.histogram(np.clip(x, bins[0], bins[-1]), bins=bins, density=True, weights=w)
        a.stairs(h, e, color=col, lw=lw, alpha=0.55)
    a.plot([], [], color=col, lw=2, label=label)


def draw(path, title, grid, xs_all, ctrl, fits, decomp, extra_line, probs, strips, note=""):
    """ctrl: [(label, scores, colour, weights or None)] histograms; fits: [(label, colour, med, lo, hi)];
    decomp: [(label, colour, med)] stacked over the all-missense histogram; extra_line: (label, colour, curve) or None;
    probs: [(label, colour, curve, linestyle)]; strips: [(row label, 'points' | 'labels', values on grid or None)]."""
    BD = bref()
    plo, phi = np.nanpercentile(np.concatenate([xs_all] + [c[1] for c in ctrl if len(c[1])]), [0.5, 99.5])
    pad = 0.05 * (phi - plo)
    xl = (plo - pad, phi + pad)
    keep = (grid >= xl[0]) & (grid <= xl[1])
    g = grid[keep]
    bins = np.linspace(xl[0], xl[1], 46)
    hr = [1.6, 1.25, 0.8, 0.27 * len(strips) + 0.1]
    fig = plt.figure(figsize=(9.5, 1.6 + 1.9 * sum(hr)))
    gs = fig.add_gridspec(4, 1, height_ratios=hr, hspace=0.16, top=0.93)
    a0, a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(4))
    # 1 controls + fitted composites
    ctrl = [c for c in ctrl if np.isfinite(c[1]).sum() > 0]
    for lab, x, col, w in ctrl:
        _hist(a0, x, bins, col, 1.2, f"{lab} ({int(np.isfinite(x).sum())})", w)
    top = 0
    for lab, col, med, lo, hi in fits:
        a0.fill_between(g, lo[keep], hi[keep], color=col, alpha=0.13, lw=0)
        a0.plot(g, med[keep], color=col, lw=2.2)
        top = max(top, float(np.nanmax(hi[keep])))
    yl = a0.get_ylim()[1]
    top = max(top, yl)
    for j, (lab, x, col, _) in enumerate(ctrl):
        x = x[np.isfinite(x)]
        a0.plot(x, np.full(len(x), -0.05 * top * (j + 1)), "|", color=col, ms=5, mew=1, alpha=0.8)
    a0.set_ylim(-0.05 * top * (len(ctrl) + 1), top * 1.05)
    a0.set_yticks([])
    a0.set_ylabel("density")
    a0.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              title="controls (histogram, rug)\nlines: fitted composite,\nmedian + 10-90% of fits", title_fontsize=7.5)
    # 2 all assayed missense + class decomposition of the fitted mixture
    h, e = np.histogram(np.clip(xs_all, bins[0], bins[-1]), bins=bins, density=True)
    a1.stairs(h, e, color="#9a9a9a", fill=True, alpha=0.35, label=f"all assayed missense ({len(xs_all)})")
    base = np.zeros(keep.sum())
    for lab, col, med in decomp:
        a1.fill_between(g, base, base + med[keep], color=col, alpha=0.6, lw=0, label=lab)
        base = base + med[keep]
    a1.plot(g, base, color="#222222", lw=1.4, label="fitted mixture")
    if extra_line is not None:
        a1.plot(g, extra_line[2][keep], color=extra_line[1], lw=1.6, ls="--", label=extra_line[0])
    a1.set_yticks([])
    a1.set_ylabel("density")
    a1.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    # 3 probabilities
    for lab, col, cur, ls in probs:
        a2.plot(g, cur[keep], color=col, lw=2, ls=ls, label=lab)
    a2.axhline(0.5, color="#bdbdbd", lw=0.8, ls=":")
    a2.set_ylim(-0.02, 1.02)
    a2.set_ylabel("probability")
    a2.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    # 4 bars
    for j, (lab, kind, v) in enumerate(strips):
        if v is None:
            a3.text(np.mean(xl), j + 0.5, "no calibration", ha="center", va="center", fontsize=8, color="#777777")
            continue
        cm, nm = (BD.CMAP, BD.NORM) if kind == "points" else (LAB_CMAP, LAB_NORM)
        a3.imshow(v[keep][None, :], aspect="auto", cmap=cm, norm=nm, extent=(g[0], g[-1], j + 0.88, j + 0.12),
                  interpolation="nearest")
    a3.set_ylim(len(strips), 0)
    a3.set_yticks([j + 0.5 for j in range(len(strips))], [s[0] for s in strips], fontsize=8.5)
    a3.tick_params(axis="y", length=0)
    a3.spines["left"].set_visible(False)
    a3.set_xlabel("assay score")
    a3.legend(handles=[Patch(color=c, label=l) for l, c in LABELS], fontsize=7.5, frameon=False, loc="upper left",
              bbox_to_anchor=(1.0, 1.25), title="label regions", title_fontsize=7.5)
    cax = fig.add_axes([0.915, 0.035, 0.2, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=BD.NORM, cmap=BD.CMAP), cax=cax, orientation="horizontal",
                      ticks=[-8, -4, -1, 0, 1, 4, 8])
    cb.ax.tick_params(labelsize=6)
    cb.set_label("points", fontsize=7)
    for a in (a0, a1, a2, a3):
        a.set_xlim(*xl)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for a in (a0, a1, a2):
        a.tick_params(labelbottom=False)
    fig.suptitle(title, fontsize=10, x=0.08, ha="left", y=0.995)
    if note:
        import textwrap
        fig.text(0.08, 0.975, "\n".join(textwrap.wrap(note, 140)), fontsize=8, color="#555555", ha="left", va="top")
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ref_hist(G, ref):
    """(scores, weights) whose weighted density histogram is the standard reference (C = equal-weight average)."""
    b = G["B/LB missense"] | G["B/LB other"]
    if ref == "B":
        return b, None
    return b, G["synonymous"]


def control_sets(r, G, ref, pooled):
    """Histogram inputs for panel 1: routed P/LP, P/LP PTV, the reference, B/LB missense."""
    s = r.score.to_numpy(float)
    plp = (G["P/LP missense"] | G["P/LP PTV"] | G["P/LP other"]) if pooled else G["P/LP missense"]
    b = (G["B/LB missense"] | G["B/LB other"]).to_numpy()
    syn = G["synonymous"].to_numpy()
    if ref == "B":
        xr, wr, rl = s[b], None, "all B/LB"
    else:
        nb, ns = b.sum(), syn.sum()
        xr = np.concatenate([s[b], s[syn]])
        wr = np.concatenate([np.full(nb, 0.5 / max(nb, 1)), np.full(ns, 0.5 / max(ns, 1))])
        rl = "avg(all B/LB, synonymous)"
    out = [("pooled P/LP" if pooled else "P/LP missense", s[plp.to_numpy()], "#FF4500", None),
           (rl, xr, "#6b6b6b", wr), ("B/LB missense", s[G["B/LB missense"].to_numpy()], "#1D5F9E", None)]
    if not pooled:
        out.insert(1, ("P/LP PTV", s[G["P/LP PTV"].to_numpy()], "#B5122E", None))
    return out

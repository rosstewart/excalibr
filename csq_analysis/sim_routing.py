"""Offline routing rules on the per-variant simulation rerun (csq_analysis.sim make --variants; consequence_paper/
sim_routing): every rule is applied to the same fits, per run, from the run's own estimated criteria, exactly as it
would be applied to a real dataset, and scored on the held-out missense draws against exact truth.

Arms: pooled (`pool`) and missense (`mis_Ball`). A rule chooses, per run, the source of each evidence direction:
    benign side       points < 0 taken from the missense arm (use_b) or the pooled arm
    pathogenic side   points > 0 taken from the missense arm (use_p) or the pooled arm
A variant whose two sources disagree in sign gets 0 (counted as `conflict`). Rules:
    never / always                    one source for both sides
    symmetric   |dg| > t              both sides routed (dg = estimated gamma_missense - gamma_PTV, bootstrap median)
    signed      dg < -t               both sides routed, only when missense are detected less often
    sym_ks      |dg| > t or KS > k    both sides routed
    direction   benign: |dg| > t;  pathogenic: KS > k (k = inf: pathogenic always pooled)
    direction1  as direction, with the one-sided KS (missense more severe) on the pathogenic side
    direction_bias  each side gated by the bias pooling implies from the gammas alone (same detected shape), in
                Tavtigian points (log LR / (ln 350 / 8)): pathogenic side routed when log(g_all / g_mis) > pb (pooled
                pathogenic LR inflated: missense detected less than the pooled P/LP) or KS > k; benign side routed
                when |log((1 - g_all) / (1 - g_mis))| > bb (either direction; g_all = pooled P/LP gamma)
each with a minimum missense P/LP n (nmin; below it the run stays pooled) and, where KS is used, a minimum PTV P/LP n
(nptv; below it KS is not computable and the pathogenic side stays pooled). `bounds="2.5/97.5"` rescores the routed
arm with the 2.5th/97.5th bootstrap percentiles of log lr+ (wider bounds for the small-n missense-only mixture;
offline approximation, see `widen`; exact would need a rerun with pathogenic_percentile 2.5 / benign_percentile 97.5).

Empirical gamma-adjusted KS (from the run's labeled training scores; the pathogenic-side gate):
    F_D,c = [ECDF(P/LP of c) - (1 - gamma_c) F_N] / gamma_c, clipped to [0, 1] and made monotone,
    F_N   = mean of the B/LB and synonymous ECDFs (production "avg" benign reference),
    D_mis_sev = max(F_D,mis - F_D,PTV) (missense detected scores more abnormal), D_ptv_sev = max(F_D,PTV - F_D,mis),
    KS = max of the two; with gamma_c the run's estimated medians (`ks`) or the true values (`ks_oracle`, isolates
    the gamma-hat error); `ks_tail` = plain ECDFs of the P/LP below the benign reference's 5% quantile (no gamma).
    Implementation shared with the real-data criteria (csq_analysis.criteria.ks_point). The true D's come from the
    generator's detected classes (true_ks).

Metrics (held-out missense draws, as csq_analysis.sim.evaluate): over (overstated either way), over_path (more
pathogenic than truth), over_ben (more benign than truth), under_ben (truth < 0 and estimate above it), err (mean
|points - truth|), det, conflict, MCC (micro, true-prior weighted as csq_analysis.sim_analysis).

    python -m csq_analysis.sim_routing <sim_dir> [--workers 16]   writes <sim_dir>/analysis_routing/*.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARM_P, ARM_M = "pool", "mis_Ball"
MAPPINGS = ("tavtigian", "lp_anchored_lb50", "lp_anchored", "tavtigian_llr")
# mappings not saved by the simulation: points re-derived from the saved log LR percentiles and estimated prior
# (points_from_llr, no production fragment clean-up); "tavtigian_llr" re-derives Tavtigian the same way, as the
# like-for-like reference for "lp_anchored" (the original lp_anchored: benign C = 350, pathogenic anchored)
DERIVED = {"lp_anchored": "lp_anchored", "tavtigian_llr": "tavtigian"}
DG_GRID = (0.0, 0.05, 0.1, 0.15, 0.2)    # 0: benign side routed whenever n >= nmin
KS_GRID = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
NMIN_GRID = (3, 5, 10, 20)
NPTV_GRID = (5, 10)
PB_GRID = (0.1, 0.25, 0.5)       # direction_bias: pathogenic-side bias threshold, points
BB_GRID = (0.25, 0.5, 1.0)       # direction_bias: benign-side bias threshold, points
PT_UNIT = np.log(350) / 8        # one Tavtigian point in log LR
BOUNDS = ("5/95", "2.5/97.5")
PCT_IDX = {"2.5": 0, "5": 1, "50": 2, "95": 3, "97.5": 4}     # csq_analysis.sim.SAVE_PCTS order
DG_BINS = [-1, -0.2, -0.075, 0.075, 0.2, 1]
DG_LABELS = ["<-0.2", "-0.2..-0.075", "|.|<0.075", "0.075..0.2", ">0.2"]
KS_BINS = [-0.01, 0.1, 0.2, 0.4, 1.01]
KS_LABELS = ["<0.1", "0.1..0.2", "0.2..0.4", ">0.4"]


# ── empirical and true gamma-adjusted KS ─────────────────────────────────────────────────────────────────────────

def empirical_ks(score, csq, plp, blb, syn, g_mis, g_ptv):
    """Empirical KS statistics (csq_analysis.criteria.ks_point: gamma-adjusted and tail-only) from labeled scores,
    with the production "avg" benign reference as in the simulated calibrations."""
    from csq_analysis import criteria as CR
    K = CR.ks_inputs(score, csq, plp, blb, syn, np.zeros(len(score), bool), "avg")
    return CR.ks_point(K, g_mis, g_ptv)


def true_ks(c, grid_n=4001):
    """True one-sided KS between the detected (non-normal) missense and PTV P/LP score distributions."""
    from scipy.stats import norm
    from analysis.consequence_cells_sim import generate as G
    k = c["kappa"]
    loc = {j: v for j, v in G.class_locs(c).items() if j != "nor"}
    g = np.linspace(-k * max(c.get("ptv_loc", 1.0), 1.0) - 6, 6, grid_n)
    F = {}
    for csq in ("missense", "PTV"):
        P = G.truth(c, csq)["P"]
        w = {j: P.get(j, 0.0) for j in loc}
        s = sum(w.values())
        F[csq] = sum(w[j] / s * norm.cdf(g, loc[j], 1) for j in loc) if s > 0 else np.full(grid_n, np.nan)
    return float(np.max(F["missense"] - F["PTV"])), float(np.max(F["PTV"] - F["missense"]))


# ── points from saved log lr+ percentiles ────────────────────────────────────────────────────────────────────────

def points_from_llr(llr, prior, mapping, lo="5", hi="95"):
    """Raw points from the lo / hi percentile log lr+ at each variant (the conservative lr: lo where lr > 1, else hi
    where lr < 1), thresholded at the estimated prior, without production's fragment clean-up / monotonicity."""
    from analysis.calibration_quality.run import truth_points
    l_lo, l_hi = llr[PCT_IDX[lo]].astype(float), llr[PCT_IDX[hi]].astype(float)
    lc = np.where(l_lo > 0, l_lo, np.where(l_hi < 0, l_hi, 0.0))
    return truth_points(lc, float(prior), mapping)


def widen(pts, llr, prior, mapping):
    """Production points with the 2.5/97.5 bounds' loss applied: each variant's points shrink toward 0 by the levels
    its raw 2.5/97.5 points lose relative to its raw 5/95 points (keeps production's post-processing; equals `pts`
    wherever widening changes nothing)."""
    a5, a25 = points_from_llr(llr, prior, mapping), points_from_llr(llr, prior, mapping, "2.5", "97.5")
    loss = np.where(np.sign(a25) == np.sign(a5), np.abs(a5) - np.abs(a25), np.abs(a5))
    return (np.sign(pts) * np.maximum(np.abs(pts) - np.maximum(loss, 0), 0)).astype(int)


# ── rules ────────────────────────────────────────────────────────────────────────────────────────────────────────

def rule_specs():
    sp = [dict(rule="never"), *[dict(rule="always", nmin=n) for n in NMIN_GRID]]
    for dg, n in itertools.product(DG_GRID, NMIN_GRID):
        sp += [dict(rule="symmetric", dg=dg, nmin=n), dict(rule="signed", dg=dg, nmin=n),
               dict(rule="direction", dg=dg, ks=np.inf, nmin=n)]
    # KS-gated rules at the provisional dg 0.1 (all nmin); the oracle-gamma KS only at nmin 5 (diagnostic)
    for n, ks, npt, r in itertools.product(NMIN_GRID, KS_GRID, NPTV_GRID, ("sym_ks", "direction", "direction1")):
        sp.append(dict(rule=r, dg=0.1, ks=ks, nmin=n, nptv=npt, ksrc="ks"))
        if n == 5:                                              # diagnostics: true gammas; tail-only KS
            sp.append(dict(rule=r, dg=0.1, ks=ks, nmin=n, nptv=npt, ksrc="ks_oracle"))
            sp.append(dict(rule=r, dg=0.1, ks=ks, nmin=n, nptv=npt, ksrc="ks_tail"))
    # one-sided KS pathogenic gate with other benign thresholds (MES comparison, 2026-12-02)
    for dg, ks in itertools.product((0.0, 0.05, 0.15), (0.2, 0.3, 0.4)):
        sp.append(dict(rule="direction1", dg=dg, ks=ks, nmin=5, nptv=5, ksrc="ks"))
    for pb, bb, ks, n in itertools.product(PB_GRID, BB_GRID, (0.3, 0.4, np.inf), (5, 10)):
        sp.append(dict(rule="direction_bias", pb=pb, bb=bb, ks=ks, nmin=n, nptv=5, ksrc="ks"))
    out = []
    for s in sp:
        for b in BOUNDS:
            if s["rule"] == "never" and b != BOUNDS[0]:
                continue
            out.append(dict(dict(dg=np.nan, ks=np.nan, nmin=0, nptv=0, ksrc="", pb=np.nan, bb=np.nan), **s,
                            bounds=b))
    return out


# side-by-side option menu (Ross 2026-12-02: compare every gate per side, real and simulated data alike).
# Each option gates one side and keeps the other pooled, or combines one benign and one pathogenic gate.
BGATES = (("none", np.nan), ("always", np.nan), ("absdg", 0.05), ("absdg", 0.1), ("absdg", 0.15), ("absdg", 0.2),
          ("negdg", 0.1), ("posdg", 0.1), ("bbias", 0.25), ("bbias", 0.5), ("bbias", 1.0),
          ("dgci", 0.0), ("dgci", 0.05), ("dgci", 0.1), ("posci", 0.0), ("posci", 0.1), ("negci", 0.0), ("negci", 0.1))
# the same d_gamma gates on other d_gamma sources (Ross 2026-12-04: does the Jeffreys correction give a better gate?):
# @ib = each bootstrap's gamma from its own in-bag P/LP (est_ib_*), @jf = Jeffreys on the in-bag summaries
# (criteria.jeffreys_summary, opt-in). Rows without est_ib_* (sim_routing) never route on these.
BGATES += tuple((f"{g}@{src}", t) for src in ("ib", "jf")
                for g, t in (("absdg", 0.05), ("absdg", 0.1), ("absdg", 0.2), ("negdg", 0.1), ("posdg", 0.1),
                             ("dgci", 0.0), ("dgci", 0.1), ("posci", 0.0), ("posci", 0.1), ("negci", 0.0),
                             ("negci", 0.1)))
PGATES = (("none", np.nan), ("always", np.nan), ("ks1", 0.2), ("ks1", 0.3), ("ks1", 0.4), ("ks2", 0.3),
          ("ksptv", 0.3), ("pbias", 0.1), ("pbias", 0.25), ("pbias2", 0.25))
# consistency gates (Ross 2026-12-04: n-aware gates): route a side when the pooled median LR lies outside the missense
# arm's own 5-95% LR interval for more than a share thr of that side's variants (benign side: pooled LR < 1,
# pathogenic side: pooled LR > 1). The missense interval widens at small n, so the gate pools there by itself; it
# weighs the routed arm's own precision cost, which the d_gamma gates do not. crit cons_b / cons_p (run_criteria).
BGATES += (("consist", 0.2), ("consist", 0.35), ("consist", 0.5), ("consist", 0.7))
PGATES += (("consist", 0.2), ("consist", 0.35), ("consist", 0.5), ("consist", 0.7))
COMBOS = ((("absdg", 0.1), ("ks1", 0.3)), (("absdg", 0.1), ("ks2", 0.3)), (("absdg", 0.1), ("pbias", 0.1)),
          (("always", np.nan), ("always", np.nan)))


# per-consequence n floors crossed with the main gates (Ross 2026-12-04: n terms in the gate, one per consequence,
# both sides). Benign side: missense P/LP n >= nmin and PTV P/LP n >= nptv_b; pathogenic side: missense P/LP n >= nmin
# and PTV P/LP n >= nptv (the KS gates already need it). Options carry the floors in their tag (" n<m>/<p>").
N_MIS_GRID, N_PTV_GRID = (5, 10, 20, 40), (0, 5, 10, 20)
N_BGATES = (("always", np.nan), ("absdg", 0.1), ("absdg", 0.2), ("posdg", 0.1), ("negdg", 0.1), ("dgci@jf", 0.0),
            ("consist", 0.35), ("consist", 0.5))
N_PGATES = (("always", np.nan), ("ks1", 0.3), ("pbias", 0.1), ("consist", 0.35), ("consist", 0.5))


def side_specs(nmin=5, nptv=5, n_grid=True):
    """The side-by-side option menu. Base options (floors nmin / nptv, no PTV floor on the benign side) keep their
    names; with n_grid, every (missense floor, PTV floor) pair of N_MIS_GRID x N_PTV_GRID is added for the main gates
    of each side, tagged ' n<missense>/<PTV>'."""
    sp = [dict(bgate=b, bthr=bt, pgate="none", pthr=np.nan) for b, bt in BGATES]
    sp += [dict(bgate="none", bthr=np.nan, pgate=p, pthr=pt) for p, pt in PGATES if p != "none"]
    sp += [dict(bgate=b[0], bthr=b[1], pgate=p[0], pthr=p[1]) for b, p in COMBOS]
    out = [dict(rule="side", nmin=nmin, nptv=nptv, nptv_b=0, tag="", bounds="5/95", **s) for s in sp]
    if n_grid:
        for m, q in itertools.product(N_MIS_GRID, N_PTV_GRID):
            tag = f" n{m}/{q}"
            out += [dict(rule="side", nmin=m, nptv=q, nptv_b=q, tag=tag, bounds="5/95", bgate=b, bthr=bt,
                         pgate="none", pthr=np.nan) for b, bt in N_BGATES]
            out += [dict(rule="side", nmin=m, nptv=q, nptv_b=q, tag=tag, bounds="5/95", bgate="none",
                         bthr=np.nan, pgate=p, pthr=pt) for p, pt in N_PGATES]
    return out


def gate_benign(gate, thr, crit):
    """Benign side from the missense arm? crit: dg, ben_bias_pts (estimated), dg_q05 / dg_q95 (bootstrap 5-95%
    interval of d_gamma: dgci routes when the interval lies beyond +-thr, posci / negci one direction only). n checks
    are the caller's. gate@src reads d_gamma from crit dg_<src>, dg_<src>_q05, dg_<src>_q95 instead."""
    sfx = ""
    if "@" in gate:
        gate, src = gate.split("@")
        sfx = f"_{src}"
    dg, bb = crit.get(f"dg{sfx}", np.nan), crit.get("ben_bias_pts", np.nan)
    lo, hi = crit.get(f"dg{sfx}_q05", np.nan), crit.get(f"dg{sfx}_q95", np.nan)
    if gate in ("dgci", "posci", "negci"):             # bootstrap 5-95% interval of d_gamma beyond +-thr
        pos, neg = bool(np.isfinite(lo) and lo > thr), bool(np.isfinite(hi) and hi < -thr)
        return {"dgci": pos or neg, "posci": pos, "negci": neg}[gate]
    if gate == "none":
        return False
    if gate == "always":
        return True
    if gate == "consist":
        v = crit.get("cons_b", np.nan)
        return bool(np.isfinite(v) and v > thr)
    if gate == "absdg":
        return bool(np.isfinite(dg) and abs(dg) > thr)
    if gate == "negdg":
        return bool(np.isfinite(dg) and dg < -thr)
    if gate == "posdg":
        return bool(np.isfinite(dg) and dg > thr)
    if gate == "bbias":
        return bool(np.isfinite(bb) and abs(bb) > thr)
    raise ValueError(gate)


def gate_path(gate, thr, crit, ks_ok):
    """Pathogenic side from the missense arm? ks1 = one-sided KS (missense more severe), ksptv = the other side,
    ks2 = two-sided; pbias = log(g_all / g_mis) > thr points (pooled pathogenic LR inflated), pbias2 = |.| > thr."""
    pb = crit.get("path_bias_pts", np.nan)
    if gate == "none":
        return False
    if gate == "always":
        return True
    if gate == "consist":
        v = crit.get("cons_p", np.nan)
        return bool(np.isfinite(v) and v > thr)
    if gate in ("ks1", "ks2", "ksptv"):
        k = crit.get({"ks1": "ks_mis_sev", "ks2": "ks_two", "ksptv": "ks_ptv_sev"}[gate], np.nan)
        return bool(ks_ok and np.isfinite(k) and k > thr)
    if gate == "pbias":
        return bool(np.isfinite(pb) and pb > thr)
    if gate == "pbias2":
        return bool(np.isfinite(pb) and abs(pb) > thr)
    raise ValueError(gate)


def choose(s, crit):
    """(use_b, use_p) for one run."""
    if s["rule"] == "side":
        enough = crit["n_mis"] >= s["nmin"]
        ks_ok = crit["n_ptv"] >= s["nptv"]
        ptv_b = crit["n_ptv"] >= s.get("nptv_b", 0)
        p_floor = ks_ok if s.get("tag") else True           # tagged options: PTV floor on every pathogenic gate
        return (enough and ptv_b and gate_benign(s["bgate"], s["bthr"], crit),
                enough and p_floor and gate_path(s["pgate"], s["pthr"], crit, ks_ok))
    dg, n, npt = crit["dg"], crit["n_mis"], crit["n_ptv"]
    enough = n >= s["nmin"]
    r = s["rule"]
    if r == "never":
        return False, False
    if r == "always":
        return enough, enough
    fd = bool(np.isfinite(dg) and abs(dg) > s["dg"])
    if r == "symmetric":
        return enough and fd, enough and fd
    if r == "signed":
        f = bool(np.isfinite(dg) and dg < -s["dg"])
        return enough and f, enough and f
    ks_ok = npt >= s["nptv"]
    k_two = crit[f"{s['ksrc']}_two"] if s["ksrc"] else np.nan
    k_one = crit[f"{s['ksrc']}_mis_sev"] if s["ksrc"] else np.nan
    fk = bool(ks_ok and np.isfinite(k_two) and k_two > s["ks"])
    if r == "sym_ks":
        return enough and (fd or fk), enough and (fd or fk)
    if r == "direction":
        return enough and fd, enough and fk
    if r == "direction1":
        return enough and fd, enough and bool(ks_ok and np.isfinite(k_one) and k_one > s["ks"])
    if r == "direction_bias":
        pbias, bbias = crit["path_bias_pts"], crit["ben_bias_pts"]
        fp = bool(np.isfinite(pbias) and pbias > s["pb"])
        fb = bool(np.isfinite(bbias) and abs(bbias) > s["bb"])
        return enough and fb, enough and (fp or fk)
    raise ValueError(r)


def implied_bias(g_all, g_mis):
    """(pathogenic, benign) bias of the pooled vs missense LR in Tavtigian points when the detected shapes are equal:
    log(g_all / g_mis) at abnormal scores, log((1 - g_all) / (1 - g_mis)) at normal scores."""
    if not (np.isfinite(g_all) and np.isfinite(g_mis)):
        return np.nan, np.nan
    a, m = np.clip(g_all, 0.02, 0.98), np.clip(g_mis, 0.02, 0.98)
    return float(np.log(a / m) / PT_UNIT), float(np.log((1 - a) / (1 - m)) / PT_UNIT)


def _metrics(est, tru, is_path, pi, conflict):
    m = dict(over=((est > np.maximum(tru, 0)) | (est < np.minimum(tru, 0))).mean(),
             over_path=(est > np.maximum(tru, 0)).mean(), over_ben=(est < np.minimum(tru, 0)).mean(),
             under_ben=((tru < 0) & (est > tru)).mean(), under_path=((tru > 0) & (est < tru)).mean(),
             err=np.abs(est - tru).mean(), det=(est != 0).mean(), conflict=conflict.mean())
    pa, be = is_path, ~is_path
    # MES (as mv_analysis.strata_vs_standard, on truly pathogenic / benign missense instead of controls): mean
    # points per class, wrong-direction calls negative; 2:1 weights pathogenic twice benign; x2 doubles errors
    e2 = est.astype(float).copy()
    e2[(pa & (e2 < 0)) | (be & (e2 > 0))] *= 2
    mp, mb = est[pa].mean() if pa.any() else np.nan, -est[be].mean() if be.any() else np.nan
    mp2, mb2 = e2[pa].mean() if pa.any() else np.nan, -e2[be].mean() if be.any() else np.nan
    m.update(mes_plp=mp, mes_blb=mb, mes21=(2 * mp + mb) / 3, mes21_x2=(2 * mp2 + mb2) / 3)
    m.update(TP=pi * (est[pa] > 0).mean(), FN=pi * (est[pa] < 0).mean(), FP=(1 - pi) * (est[be] > 0).mean(),
             TN=(1 - pi) * (est[be] < 0).mean())
    return {k: float(v) for k, v in m.items()}


def consistency(z, pool=ARM_P, mis=ARM_M):
    """Share of variants whose pooled median log LR lies outside the missense arm's 5-95% log LR interval, among
    the variants the pooled arm puts on the benign side (cons_b) and on the pathogenic side (cons_p). Computed on
    the run's evaluation draws of missense (in real data: the assayed missense variants); uses estimates only."""
    kp, km = f"missense__{pool}__tavtigian__llr", f"missense__{mis}__tavtigian__llr"
    if kp not in z or km not in z:
        return dict(cons_b=np.nan, cons_p=np.nan)
    lp, lm = z[kp].astype(float), z[km].astype(float)
    med = lp[PCT_IDX["50"]]
    out = (med < lm[PCT_IDX["5"]]) | (med > lm[PCT_IDX["95"]])
    b, p = med < 0, med > 0
    return dict(cons_b=float(out[b].mean()) if b.any() else np.nan, cons_p=float(out[p].mean()) if p.any() else np.nan)


def inbag_dgamma(row):
    """d_gamma sources for the @ib / @jf gates: in-bag bootstrap median and 5-95% interval (est_ib_d_gamma_*), and
    Jeffreys (criteria.jeffreys_summary, opt-in) on the in-bag gamma summaries with n = P/LP count per consequence.
    NaN when the row has no in-bag columns."""
    from csq_analysis.criteria import jeffreys_summary
    g = (lambda k: float(row.get(k, np.nan)))
    out = dict(dg_ib=g("est_ib_d_gamma_med"), dg_ib_q05=g("est_ib_d_gamma_q05"), dg_ib_q95=g("est_ib_d_gamma_q95"),
               dg_jf=np.nan, dg_jf_q05=np.nan, dg_jf_q95=np.nan)
    summ = {k: tuple(g(f"est_ib_{k}_{s}") for s in ("med", "q05", "q95")) for k in ("gamma_missense", "gamma_PTV",
                                                                                     "d_gamma")}
    j = jeffreys_summary(summ, {"missense": int(row["n_plp_mis"]), "PTV": int(row["n_plp_ptv"])}, draws=5000)
    if "d_gamma_jf_med" in j:
        out.update(dg_jf=j["d_gamma_jf_med"], dg_jf_q05=j["d_gamma_jf_q05"], dg_jf_q95=j["d_gamma_jf_q95"])
    return out


def run_criteria(z, row, cell):
    """The run's estimated (and true) routing criteria from its saved training scores and its results row."""
    tr = dict(score=z["train__score"].astype(float), csq=z["train__csq"], plp=z["train__plp"],
              blb=z["train__blb"], syn=z["train__syn"])
    crit = dict(dg=float(row.get("est_d_gamma_med", np.nan)), n_mis=int(row["n_plp_mis"]),
                n_ptv=int(row["n_plp_ptv"]), dg_q05=float(row.get("est_d_gamma_q05", np.nan)),
                dg_q95=float(row.get("est_d_gamma_q95", np.nan)))
    crit.update(inbag_dgamma(row))
    crit.update(consistency(z))
    crit["path_bias_pts"], crit["ben_bias_pts"] = implied_bias(float(row.get("est_gamma_all_med", np.nan)),
                                                               float(row.get("est_gamma_missense_med", np.nan)))
    e = empirical_ks(**tr, g_mis=row.get("est_gamma_missense_med", np.nan), g_ptv=row.get("est_gamma_PTV_med", np.nan))
    o = empirical_ks(**tr, g_mis=row["true_gamma_mis"], g_ptv=row["true_gamma_ptv"])
    crit["ks_mis_sev"], crit["ks_ptv_sev"] = e["ks_mis_sev"], e["ks_ptv_sev"]
    crit["ks_tail_mis_sev"], crit["ks_tail_ptv_sev"] = e["ks_tail_mis_sev"], e["ks_tail_ptv_sev"]
    crit["ks_tail_n_mis"], crit["ks_tail_n_ptv"] = e["ks_tail_n_mis"], e["ks_tail_n_ptv"]
    crit["ks_oracle_mis_sev"], crit["ks_oracle_ptv_sev"] = o["ks_mis_sev"], o["ks_ptv_sev"]
    crit["true_ks_mis_sev"], crit["true_ks_ptv_sev"] = true_ks(cell)
    for k in ("ks", "ks_oracle", "ks_tail", "true_ks"):
        a, b = crit[f"{k}_mis_sev"], crit[f"{k}_ptv_sev"]
        crit[f"{k}_two"] = np.nanmax([a, b]) if np.isfinite([a, b]).any() else np.nan
    return crit


def score_run(npz, row, cell, specs):
    """Per-rule metrics of one run (list of dicts) plus its criteria."""
    from analysis.calibration_quality.run import truth_points
    z = dict(np.load(npz, allow_pickle=False))
    crit = run_criteria(z, row, cell)
    is_path, pi = z["missense__is_path"], float(z["missense__true_pi"])
    out, check = [], {}
    for mapping in MAPPINGS:
        if mapping in DERIVED:
            tm = DERIVED[mapping]
            pp, pm = f"missense__{ARM_P}__tavtigian", f"missense__{ARM_M}__tavtigian"
            if f"{pp}__llr" not in z or f"{pm}__llr" not in z:
                continue
            tru = truth_points(z["missense__true_llr"].astype(float), pi, tm)
            src = {("pool", "5/95"): points_from_llr(z[f"{pp}__llr"], z[f"{pp}__prior"], tm),
                   ("mis", "5/95"): points_from_llr(z[f"{pm}__llr"], z[f"{pm}__prior"], tm),
                   ("mis", "2.5/97.5"): points_from_llr(z[f"{pm}__llr"], z[f"{pm}__prior"], tm, "2.5", "97.5")}
        else:
            pp, pm = f"missense__{ARM_P}__{mapping}", f"missense__{ARM_M}__{mapping}"
            if f"{pp}__pts" not in z or f"{pm}__pts" not in z:
                continue
            tru = z[f"missense__truth_pts__{mapping}"].astype(int)
            src = {("pool", "5/95"): z[f"{pp}__pts"].astype(int), ("mis", "5/95"): z[f"{pm}__pts"].astype(int)}
            src[("mis", "2.5/97.5")] = widen(src[("mis", "5/95")], z[f"{pm}__llr"], z[f"{pm}__prior"], mapping)
            approx = points_from_llr(z[f"{pm}__llr"], z[f"{pm}__prior"], mapping)
            check[mapping] = float((approx == src[("mis", "5/95")]).mean())  # how well the lr approximation matches
        for s in specs:
            ub, up = choose(s, crit)
            pool = src[("pool", "5/95")]
            mis = src[("mis", s["bounds"])]
            bsrc, psrc = (mis if ub else pool), (mis if up else pool)
            ben, pat = np.minimum(bsrc, 0), np.maximum(psrc, 0)
            conflict = (ben < 0) & (pat > 0)
            est = np.where(conflict, 0, ben + pat)
            out.append(dict(s, mapping=mapping, use_b=ub, use_p=up, **_metrics(est, tru, is_path, pi, conflict)))
    return out, crit, check


# ── driver ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _mcc(tp, fn, fp, tn):
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / d) if d > 0 else np.nan


KEYS = ["mapping", "rule", "dg", "ks", "pb", "bb", "nmin", "nptv", "ksrc", "bounds"]
SIDE_KEYS = ["mapping", "bgate", "bthr", "pgate", "pthr", "tag"]
MEANS = ["use_b", "use_p", "over", "over_path", "over_ben", "under_ben", "under_path", "err", "det", "conflict",
         "mes_plp", "mes_blb", "mes21", "mes21_x2"]


def summarise(df, by=(), keys=None):
    k = (keys or KEYS) + list(by)
    g = df.fillna({"dg": -1, "ks": -1, "pb": -1, "bb": -1, "bthr": -1, "pthr": -1}).groupby(k, dropna=False, observed=True)
    out = g[MEANS].mean()
    s = g[["TP", "FN", "FP", "TN"]].sum()
    out["mcc"] = [_mcc(*v) for v in s.to_numpy()]
    out["n_runs"] = g.size()
    out = out.reset_index()
    return out.replace({c: {-1: np.nan} for c in ("dg", "ks", "pb", "bb", "bthr", "pthr") if c in out})


def _one(args):
    npz, row, cell, specs = args
    try:
        res, crit, chk = score_run(npz, row, cell, specs)
    except Exception as e:  # recorded, not raised
        return [], dict(task=Path(npz).stem, error=repr(e)[:300]), {}
    meta = dict(task=Path(npz).stem, experiment=row["experiment"], size=row["size"],
                true_d_gamma=row["true_d_gamma"], true_tv_D=row["true_tv_D"], n_plp_mis=row["n_plp_mis"],
                n_plp_ptv=row["n_plp_ptv"], est_d_gamma=row.get("est_d_gamma_med", np.nan),
                est_tv_D=row.get("est_tv_D_med", np.nan))
    return [dict(r, **meta) for r in res], dict(meta, **crit), dict(task=meta["task"], **chk)


def run(sim_dir, workers=16):
    from joblib import Parallel, delayed
    from csq_analysis.sim import _task_id
    sim = Path(sim_dir)
    cells = {_task_id(t): t["cell"] for t in json.loads((sim / "tasks.json").read_text())}
    jobs = []
    for f in sorted((sim / "variants").glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        csv = sim / "runs" / f"{f.stem}.csv"
        if not csv.exists():
            continue
        row = pd.read_csv(csv).iloc[0].to_dict()
        if row.get("status") != "ok":
            continue
        jobs.append((str(f), row, cells[f.stem]))
    specs = rule_specs()
    print(f"{len(jobs)} runs x {len(specs)} rules x {len(MAPPINGS)} mappings")
    res = Parallel(n_jobs=workers, verbose=2)(delayed(_one)(j + (specs,)) for j in jobs)
    df = pd.DataFrame([r for rr, _, _ in res for r in rr])
    crit = pd.DataFrame([c for _, c, _ in res])
    chk = pd.DataFrame([c for _, _, c in res])
    out = sim / "analysis_routing"
    out.mkdir(exist_ok=True)
    crit.to_csv(out / "criteria_per_run.csv", index=False)
    chk.to_csv(out / "lr_points_check.csv", index=False)
    df.to_pickle(out / "per_run_rules.pkl.gz")
    df["true_dg_bin"] = pd.cut(df.true_d_gamma, DG_BINS, labels=DG_LABELS)
    tk = crit.set_index("task")["true_ks_two"] if "true_ks_two" in crit else None
    if tk is not None:
        df["true_ks_bin"] = pd.cut(df.task.map(tk), KS_BINS, labels=KS_LABELS)
    df["exp_group"] = np.where(df.experiment.eq("SG"), "SG", "SA+SF")
    tabs = dict(rules=summarise(df, ["exp_group"]), rules_by_size=summarise(df, ["exp_group", "size"]),
                rules_by_dg=summarise(df[df.exp_group.eq("SA+SF")], ["true_dg_bin"]),
                rules_by_ks=summarise(df, ["exp_group", "true_ks_bin"]) if tk is not None else None)
    for k, t in tabs.items():
        if t is not None:
            t.to_csv(out / f"{k}.csv", index=False)
    ks_accuracy(crit).to_csv(out / "ks_accuracy.csv", index=False)
    print(f"-> {out}")
    return tabs, crit, chk


def ks_accuracy(crit):
    rows = []
    c = crit.dropna(subset=["true_ks_two"])
    c = c.assign(exp_group=np.where(c.experiment.eq("SG"), "SG", "SA+SF"))
    for (eg, size), g in c.groupby(["exp_group", "size"]):
        for src in ("ks", "ks_oracle", "ks_tail"):
            for side in ("two", "mis_sev", "ptv_sev"):
                e, t = g[f"{src}_{side}"], g[f"true_ks_{side}"]
                ok = e.notna()
                d = (e - t)[ok]
                rows.append(dict(exp_group=eg, size=size, src=src, side=side, n=int(ok.sum()), bias=d.mean(),
                                 mae=d.abs().mean(), r=e[ok].corr(t[ok]) if ok.sum() > 2 else np.nan))
    return pd.DataFrame(rows)


SEV_T = 0.2   # true one-sided KS above which a run counts as "missense more severe" / "PTV more severe"


def true_conditions(df):
    """Condition labels from the simulation truth: Δγ direction and severity direction (one-sided true KS)."""
    dg = df.true_d_gamma
    df["cond_gamma"] = np.select([dg < -0.1, dg > 0.1], ["missense detected less", "missense detected more"], "similar detection")
    a, b = df.true_ks_mis_sev, df.true_ks_ptv_sev
    df["cond_sev"] = np.select([a > SEV_T, b > SEV_T], ["missense more severe", "PTV more severe"], "similar severity")
    return df


def run_side(sim_dir, workers=16):
    """Score the side-by-side option menu (side_specs) -> analysis_routing/side_{per_run.pkl.gz,by_condition.csv}."""
    from joblib import Parallel, delayed
    from csq_analysis.sim import _task_id
    sim = Path(sim_dir)
    cells = {_task_id(t): t["cell"] for t in json.loads((sim / "tasks.json").read_text())}
    jobs = []
    for f in sorted((sim / "variants").glob("*.npz")):
        csv = sim / "runs" / f"{f.stem}.csv"
        if f.name.endswith(".tmp.npz") or not csv.exists():
            continue
        row = pd.read_csv(csv).iloc[0].to_dict()
        if row.get("status") == "ok":
            jobs.append((str(f), row, cells[f.stem]))
    specs = side_specs()
    print(f"{len(jobs)} runs x {len(specs)} options x {len(MAPPINGS)} mappings")
    res = Parallel(n_jobs=workers, verbose=2)(delayed(_one)(j + (specs,)) for j in jobs)
    df = pd.DataFrame([r for rr, _, _ in res for r in rr])
    crit = pd.DataFrame([c for _, c, _ in res]).set_index("task")
    for c in ("true_ks_mis_sev", "true_ks_ptv_sev", "dg", "ks_mis_sev", "ks_ptv_sev", "ks_two", "path_bias_pts", "ben_bias_pts"):
        df[c] = df.task.map(crit[c])
    df = true_conditions(df)
    out = sim / "analysis_routing"
    df.to_pickle(out / "side_per_run.pkl.gz")
    tabs = [summarise(df, [by], keys=SIDE_KEYS).rename(columns={by: "condition"}).assign(by=by)
            for by in ("cond_gamma", "cond_sev", "size", "experiment")]
    t = pd.concat(tabs + [summarise(df, [], keys=SIDE_KEYS).assign(by="all", condition="all")], ignore_index=True)
    t.to_csv(out / "side_by_condition.csv", index=False)
    print(f"-> {out}/side_*")
    return df, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--side", action="store_true", help="score only the side-by-side option menu (side_specs)")
    a = ap.parse_args()
    run_side(a.sim_dir, a.workers) if a.side else run(a.sim_dir, a.workers)


if __name__ == "__main__":
    main()

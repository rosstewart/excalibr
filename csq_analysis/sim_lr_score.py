"""Two-sided rescoring of the per-variant simulation runs (csq_analysis.sim make --variants) against exact truth, at
three levels: likelihood ratio (no mapping), posterior (LR and the estimated prior), and points (per mapping).

At every level each held-out missense draw's error splits exactly into an overstatement part and an understatement
part, |estimate - truth| = over + under:
    same direction as truth   over = max(|est| - |true|, 0),  under = max(|true| - |est|, 0)
    opposite direction        over = |est| (all of the estimate is wrong-direction evidence),  under = |true|
Overstatement is split by the direction of the estimate (toward pathogenic / toward benign), understatement by the
direction of the truth (pathogenic evidence lost / benign evidence lost). Nothing is combined into one score.

Levels (all in Tavtigian point units, log LR / (ln 350 / 8), so one unit is one point at the LR level):
    lr_med    median log lr+ across bootstraps vs the true log LR (estimation error of the LR itself)
    lr        the conservative log lr+ the calibration uses (5th percentile where > 0, 95th where < 0, else 0)
    post      posterior log odds relative to the TRUE prior: lr + logit(estimated prior) - logit(true prior) vs the
              true log LR, so prior error counts; plus the posterior probability error split toward pathogenic /
              toward benign (post_p_*)
    pts       points vs truth points under each mapping (truth points = the mapping at the true LR and true prior)
LR and posterior values are clipped to +-8 point units before scoring (true LRs reach 20+ points at extreme scores,
beyond any mapping's range). Each metric is a mean over the 10k population draws ("all") and over draws whose true |log LR| is at least one point
("tail", where evidence should be given), and within truly pathogenic ("path") and truly benign ("ben") draws, the
truth-based analogues of MES on P/LP alone and on B/LB alone (a pathogenic-side change is judged on "path", a
benign-side change on "ben"; the other class shows what it costs there).

Also: points at the median log lr+ (pts50__<mapping>, 50/50 instead of 5/95, so no sample-size width), and an
exact decomposition of each arm's median-LR error into the true consequence shift (pooled vs missense P/LP target),
the benign-reference effect, estimation error, and the 5/95 bound's cost (option "decomposition"; decompose()).

Options: every saved arm alone (arm:<name>), and the side-by-side menu of csq_analysis.sim_routing.side_specs (benign
and pathogenic side each from the pooled or the missense arm, chosen per run from the run's estimated criteria). The
posterior of a routed variant uses the prior of the arm its evidence came from.

    python -m csq_analysis.sim_lr_score <sim_dir> [--workers 16] [--pool pool --mis mis_Ball]
writes <sim_dir>/analysis_lr/{per_run.pkl.gz, by_condition.csv}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis.sim_routing import (PCT_IDX, PT_UNIT, choose, points_from_llr, run_criteria, side_specs,
                                      true_conditions)

SAVED_MAPPINGS = ("tavtigian", "lp_anchored", "lp_anchored_lb50")
DERIVED = {"lp_anchored": "lp_anchored", "tavtigian_llr": "tavtigian"}   # from the saved Tavtigian log LR
MAP50 = ("tavtigian", "lp_anchored", "lp_anchored_lb50")
PRIOR_BINS = [0, 0.05, 0.15, 0.25, 0.4, 1.0]
PRIOR_LABELS = ["<0.05", "0.05-0.15", "0.15-0.25", "0.25-0.4", ">0.4"]
SHIFT_BINS = [-1, -0.15, 0.15, 1]
SHIFT_LABELS = ["benign missense more normal", "no benign shift", "benign missense toward abnormal"]


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return np.log(p / (1 - p))


CAP = 8.0     # LR- and posterior-level values clipped to +-8 point units (no mapping gives more than 8 points)


def split_error(est, tru, cap=CAP):
    """Exact over / under decomposition of |est - tru| per draw, with directions (see module docstring); est and
    tru clipped to +-cap first (cap=None: no clipping; points are already bounded)."""
    if cap is not None:
        est, tru = np.clip(est, -cap, cap), np.clip(tru, -cap, cap)
    same = np.sign(est) == np.sign(tru)
    ae, at = np.abs(est), np.abs(tru)
    over = np.where(same, np.maximum(ae - at, 0), ae)
    under = np.where(same, np.maximum(at - ae, 0), at)
    return dict(err=np.abs(est - tru), bias=est - tru, over=over, under=under,
                over_path=np.where(est > 0, over, 0.0), over_ben=np.where(est < 0, over, 0.0),
                under_path=np.where(tru > 0, under, 0.0), under_ben=np.where(tru < 0, under, 0.0))


def _summ(prefix, parts, masks):
    out = {}
    for mk, m in masks.items():
        if not m.any():
            continue
        for k, v in parts.items():
            out[f"{prefix}_{k}_{mk}"] = float(v[m].mean())
    return out


def conservative(llr, lo="5", hi="95"):
    l_lo, l_hi = llr[PCT_IDX[lo]].astype(float), llr[PCT_IDX[hi]].astype(float)
    return np.where(l_lo > 0, l_lo, np.where(l_hi < 0, l_hi, 0.0))


def combine(bsrc, psrc):
    """Benign side from bsrc, pathogenic side from psrc; opposite-sign sources give 0 (conflict)."""
    ben, pat = np.minimum(bsrc, 0), np.maximum(psrc, 0)
    conflict = (ben < 0) & (pat > 0)
    return np.where(conflict, 0, ben + pat), conflict


def cllr_metrics(med, cons, tl, isp, pi):
    """Weight-free proper scores of the estimated log LR against the draws' true labels (Ross 2026-12-04):
        cllr        log-likelihood-ratio cost (Brummer): 0.5 [mean_P log2(1 + 1/LR) + mean_B log2(1 + LR)], classes
                    weighted equally whatever the prior; _P / _B its two class halves (x 0.5 each)
        xent        the same cross-entropy with the classes weighted by the true prior (posterior log loss at the
                    true prior, so prior error is excluded), bits
    for the median LR (med) and the conservative 5/95 LR (cons); _x = minus the same score of the true LR (the true
    LR minimises both in expectation, so _x is the excess over the best achievable, >= 0 up to sampling noise)."""
    out = {}
    if not (isp.any() and (~isp).any()):
        return out
    L2 = np.log(2)
    for lab, l in (("med", med), ("cons", cons), ("true", tl)):
        p_term = np.logaddexp(0, -l[isp]).mean() / L2          # pathogenic draws: log2(1 + 1/LR)
        b_term = np.logaddexp(0, l[~isp]).mean() / L2          # benign draws: log2(1 + LR)
        lp = _logit(pi)
        xp = np.logaddexp(0, -(l[isp] + lp)).mean() / L2
        xb = np.logaddexp(0, l[~isp] + lp).mean() / L2
        out[f"cllr_{lab}"], out[f"cllr_{lab}_P"], out[f"cllr_{lab}_B"] = 0.5 * (p_term + b_term), 0.5 * p_term, 0.5 * b_term
        out[f"xent_{lab}"] = pi * xp + (1 - pi) * xb
    for lab in ("med", "cons"):
        for k in ("", "_P", "_B"):
            out[f"cllr_{lab}{k}_x"] = out[f"cllr_{lab}{k}"] - out[f"cllr_true{k}"]
        out[f"xent_{lab}_x"] = out[f"xent_{lab}"] - out["xent_true"]
    return out


def score_option(z, arms, pi, tl_pts, masks, mappings, truth50):
    """arms: (benign-side arm, pathogenic-side arm). Metrics dict for one option of one run."""
    ab, ap = arms
    out = {}
    lb, lp = z[f"missense__{ab}__tavtigian__llr"], z[f"missense__{ap}__tavtigian__llr"]
    prb, prp = float(z[f"missense__{ab}__tavtigian__prior"]), float(z[f"missense__{ap}__tavtigian__prior"])
    # LR level, median and conservative
    med, conf_m = combine(lb[PCT_IDX["50"]].astype(float), lp[PCT_IDX["50"]].astype(float))
    out |= _summ("lr_med", split_error(med / PT_UNIT, tl_pts), masks)
    cons, conflict = combine(conservative(lb), conservative(lp))
    out |= _summ("lr", split_error(cons / PT_UNIT, tl_pts), masks)
    out["conflict"] = float(conflict.mean())
    out |= cllr_metrics(med, cons, z["missense__true_llr"].astype(float), z["missense__is_path"].astype(bool), pi)
    # posterior level: log odds relative to the true prior (prior error included)
    prior_used = np.where(cons < 0, prb, prp)
    shift = np.where(cons < 0, _logit(prb), _logit(prp)) - _logit(pi)
    out |= _summ("post", split_error((cons + shift) / PT_UNIT, tl_pts), masks)
    tl = tl_pts * PT_UNIT
    pe = 1 / (1 + np.exp(-(cons + np.log(prior_used / (1 - prior_used)))))
    pt = 1 / (1 + np.exp(-(tl + _logit(pi))))
    d = pe - pt
    out |= _summ("post_p", dict(err=np.abs(d), toward_path=np.maximum(d, 0), toward_ben=np.maximum(-d, 0)), masks)
    out["prior_b"], out["prior_p"] = prb, prp
    # points at the median log lr+ (50/50 "bounds": no sample-size width), per mapping, vs truth points
    for m, tru in truth50.items():
        e50, _ = combine(points_from_llr(lb, prb, m, "50", "50"), points_from_llr(lp, prp, m, "50", "50"))
        out |= _summ(f"pts50__{m}", split_error(e50.astype(float), tru.astype(float), None), masks)
        out[f"pts50__{m}_det"] = float((e50 != 0).mean())
    # points level, per mapping
    for mapping, (tru, src) in mappings.items():
        e, _ = combine(src[ab], src[ap])
        out |= _summ(f"pts__{mapping}", split_error(e.astype(float), tru.astype(float), None), masks)
        out[f"pts__{mapping}_det"] = float((e != 0).mean())
        out[f"pts__{mapping}_truth_det"] = float((tru != 0).mean())
    return out


def score_run(npz, row, cell, pool="pool", mis="mis_Ball"):
    from analysis.calibration_quality.run import truth_points
    z = dict(np.load(npz, allow_pickle=False))
    pi = float(z["missense__true_pi"])
    tl = z["missense__true_llr"].astype(float)
    tl_pts = tl / PT_UNIT
    isp = z["missense__is_path"].astype(bool)
    masks = dict(all=np.ones(len(tl), bool), tail=np.abs(tl_pts) >= 1, path=isp, ben=~isp)
    arms = sorted({k.split("__")[1] for k in z if k.startswith("missense__") and k.endswith("__tavtigian__llr")})
    # points sources per mapping: saved points where the run has them, else derived from the saved Tavtigian log LR
    mappings = {}
    saved = {k.split("__")[2] for k in z if k.startswith("missense__") and k.endswith("__pts") and "truth_pts" not in k}
    for m in sorted(saved | set(DERIVED)):
        if m in saved and m in SAVED_MAPPINGS:
            tru = z[f"missense__truth_pts__{m}"].astype(int)
            src = {a: z[f"missense__{a}__{m}__pts"].astype(int) for a in arms if f"missense__{a}__{m}__pts" in z}
        elif m in DERIVED and (m not in saved):
            tm = DERIVED[m]
            tru = truth_points(tl, pi, tm)
            src = {a: points_from_llr(z[f"missense__{a}__tavtigian__llr"], z[f"missense__{a}__tavtigian__prior"], tm)
                   for a in arms}
        else:
            continue
        if len(src) == len(arms):
            mappings[m] = (tru, src)
    truth50 = {m: truth_points(tl, pi, m) for m in MAP50}
    crit = run_criteria(z, row, cell) if (pool in arms and mis in arms) else {}
    res = []
    for a in arms:
        res.append(dict(option=f"arm:{a}", use_b=np.nan, use_p=np.nan, **score_option(z, (a, a), pi, tl_pts, masks,
                                                                                      mappings, truth50)))
    if crit:
        for s in side_specs():
            ub, up = choose(s, crit)
            arm_pair = (mis if ub else pool, mis if up else pool)
            res.append(dict(option=f"side:{s['bgate']}{_t(s['bthr'])}|{s['pgate']}{_t(s['pthr'])}{s.get('tag', '')}", use_b=ub,
                            use_p=up, **score_option(z, arm_pair, pi, tl_pts, masks, mappings, truth50)))
    if pool in arms and mis in arms:
        res.append(dict(option="decomposition", **decompose(z, cell, pool, mis, masks)))
    return res, crit


def _logdens(x, c):
    """Exact log densities of the generator, per consequence: P (pathogenic), B (benign; missense benign at
    -blb_mis_shift) and A (the kept population, prior-weighted), with the true priors."""
    from analysis.consequence_cells_sim import generate as G
    dl = float(c.get("blb_mis_shift", 0.0))
    lc = G._comp_logpdf(x, c)
    lcB = dict(lc, nor=G._comp_logpdf(x + dl, c)["nor"]) if dl else lc

    def mix(shares, comp):
        terms = [np.log(v) + comp[k] for k, v in shares.items() if v > 0]
        return np.logaddexp.reduce(np.vstack(terms), axis=0) if terms else np.full(len(x), -np.inf)
    out = {}
    for csq in G.CONSEQUENCES:
        t = G.truth(c, csq)
        P, B = mix(t["P"], lc), mix(t["B"], lcB if csq == "missense" else lc)
        pi = t["pi"]
        A = np.logaddexp(np.log(pi) + P if pi > 0 else -np.inf, np.log1p(-pi) + B if pi < 1 else -np.inf)
        out[csq] = dict(P=P, B=B, A=A, pi=pi)
    return out


def _wmix(parts):
    """log sum_i w_i exp(l_i) over (w, l) pairs with w > 0, weights normalised."""
    parts = [(w, l) for w, l in parts if w > 0]
    tot = sum(w for w, _ in parts)
    return np.logaddexp.reduce(np.vstack([np.log(w / tot) + l for w, l in parts]), axis=0)


def target_llrs(x, c):
    """Population targets of the two arms (production 'avg' benign reference: mean of the B/LB and synonymous
    composites), next to the true missense log LR:
        true      log f_P,mis - log f_B,mis
        t_mis     log f_P,mis - log f_ref        (missense P/LP arm, mis_Ball)
        t_pool    log f_P,pool - log f_ref       (pooled P/LP arm)
    f_P,pool mixes the consequences' pathogenic densities in the P/LP sample's proportions; the B/LB composite
    mixes the consequences' benign densities in the B/LB proportions, with label noise eta_b (truly pathogenic
    B/LB) and splice-blind synonymous B/LB (rho_syn_blb); the synonymous sample is the synonymous population."""
    d = _logdens(x, c)
    eta, rho = float(c.get("eta_b", 0.0)), float(c.get("rho_syn_blb", 0.0))
    fp_pool = _wmix([(c["plp_mix"].get(k, 0), d[k]["P"]) for k in d])
    blb = []
    for k, w in c["blb_mix"].items():
        if w <= 0:
            continue
        pi = d[k]["pi"]
        if k == "synonymous" and rho > 0:
            base = _wmix([((1 - pi), d[k]["B"]), (rho * pi, d[k]["P"])])
        else:
            base = d[k]["B"]
        blb.append((w, _wmix([(1 - eta, base), (eta, d[k]["P"])]) if eta > 0 else base))
    f_ref = _wmix([(0.5, _wmix(blb)), (0.5, d["synonymous"]["A"])])
    return dict(true=d["missense"]["P"] - d["missense"]["B"], t_mis=d["missense"]["P"] - f_ref,
                t_pool=fp_pool - f_ref)


def decompose(z, cell, pool, mis, masks, cap=CAP):
    """Additive decomposition (point units, each LR clipped to +-cap first so the parts telescope) of each arm's
    error on the held-out missense draws:
        pooled  median - true = consequence shift (t_pool - t_mis) + benign reference (t_mis - true)
                                + estimation (median - t_pool)
        missense median - true = benign reference + estimation (median - t_mis)
        bound   conservative 5/95 - median, per arm (the sample-size width cost)
    Means of the signed parts and of their absolute values, per mask."""
    x = z["missense__x"].astype(float)
    T = {k: np.clip(v / PT_UNIT, -cap, cap) for k, v in target_llrs(x, cell).items()}
    tl = np.clip(z["missense__true_llr"].astype(float) / PT_UNIT, -cap, cap)
    parts = dict(shift_csq=T["t_pool"] - T["t_mis"], shift_bref=T["t_mis"] - T["true"], target_check=T["true"] - tl)
    for lab, a, tgt in (("pool", pool, "t_pool"), ("mis", mis, "t_mis")):
        llr = z[f"missense__{a}__tavtigian__llr"]
        med = np.clip(llr[PCT_IDX["50"]].astype(float) / PT_UNIT, -cap, cap)
        cons = np.clip(conservative(llr) / PT_UNIT, -cap, cap)
        parts[f"est_{lab}"] = med - T[tgt]
        parts[f"bound_{lab}"] = cons - med
    out = {}
    for mk, m in masks.items():
        for k, v in parts.items():
            out[f"dec_{k}_{mk}"] = float(v[m].mean())
            out[f"dec_abs_{k}_{mk}"] = float(np.abs(v[m]).mean())
    return out


def _t(v):
    return "" if not np.isfinite(v) else f">{v:g}"


def _one(args):
    npz, row, cell, pool, mis = args
    try:
        res, crit = score_run(npz, row, cell, pool, mis)
    except Exception as e:  # recorded, not raised
        return [], dict(task=Path(npz).stem, error=repr(e)[:300])
    meta = dict(task=Path(npz).stem, experiment=row["experiment"], size=row["size"], true_pi=row["true_pi__missense"],
                true_d_gamma=row["true_d_gamma"], true_tv_D=row["true_tv_D"],
                blb_mis_shift=float(cell.get("blb_mis_shift", 0.0)), kappa=cell["kappa"],
                shape=cell.get("shape", "gauss"), assay=cell["assay"], eta_b=float(cell.get("eta_b", 0.0)),
                n_plp_mis=row["n_plp_mis"], true_ks_mis_sev=crit.get("true_ks_mis_sev", np.nan),
                true_ks_ptv_sev=crit.get("true_ks_ptv_sev", np.nan), sx_block=cell.get("sx_block", ""),
                cell_id=cell.get("cell_id", ""))
    return [dict(r, **meta) for r in res], dict(meta, **crit)


def conditions(df):
    df = true_conditions(df)
    df["cond_prior"] = pd.cut(df.true_pi, PRIOR_BINS, labels=PRIOR_LABELS).astype(str)
    df["cond_benign"] = pd.cut(df.blb_mis_shift, SHIFT_BINS, labels=SHIFT_LABELS).astype(str)
    return df


def summarise(df, by):
    num = [c for c in df.columns if c.startswith(("lr", "post", "pts__", "pts50__", "dec_", "conflict", "use_", "cllr", "xent",
                                                   "prior_"))]
    g = df.groupby(["option"] + list(by), dropna=False, observed=True)
    t = g[num].mean()
    t["n_runs"] = g.size()
    return t.reset_index()


def run(sim_dir, workers=16, pool="pool", mis="mis_Ball", only=None):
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
            jobs.append((str(f), row, cells[f.stem], pool, mis))
    if only:
        jobs = jobs[:only]
    print(f"{len(jobs)} runs")
    res = Parallel(n_jobs=workers, verbose=2)(delayed(_one)(j) for j in jobs)
    df = conditions(pd.DataFrame([r for rr, _ in res for r in rr]))
    errs = [c for _, c in res if "error" in c]
    out = sim / "analysis_lr"
    out.mkdir(exist_ok=True)
    df.to_pickle(out / "per_run.pkl.gz")
    pd.DataFrame([c for _, c in res]).to_pickle(out / "criteria.pkl.gz")     # per-run routing criteria
    tabs = [summarise(df, [by]).rename(columns={by: "condition"}).assign(by=by)
            for by in ("cond_gamma", "cond_sev", "cond_benign", "cond_prior", "size", "experiment", "sx_block")]
    t = pd.concat(tabs + [summarise(df, []).assign(by="all", condition="all")], ignore_index=True)
    t.to_csv(out / "by_condition.csv", index=False)
    print(f"{len(df)} rows, {len(errs)} run errors -> {out}")
    return df, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--mis", default="mis_Ball")
    ap.add_argument("--only", type=int, default=None, help="first N runs (testing)")
    a = ap.parse_args()
    run(a.sim_dir, a.workers, a.pool, a.mis, a.only)


if __name__ == "__main__":
    main()

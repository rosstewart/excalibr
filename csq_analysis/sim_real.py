"""Fit-based ("realistic") simulation for the routing floor (Ross 2026-12-07: back the n >= 4 decision with data
simulated from the real-data fits, next to the fixed-design SN block of csq_analysis.sim).

Truth = one bootstrap fit of a real dataset's final strata model (final/strata, S1_m5, the production K and
skew-normal components): its components and per-stratum mixing weights. Every replicate
    1. regenerates every fitted row's score from its own stratum's mixture (the dataset's real samples, consequence
       classes, splice / AF-proxy flags and sizes; the rows the fit never saw are dropped),
    2. keeps n of the P/LP of the swept consequence (missense or PTV; a fixed random order per replicate, so the n are
       nested and paired) and drops the rest; every other sample stays at its real size,
    3. refits the strata model (S1_m5, B bootstraps x R restarts, skew-normal) and calibrates the pooled arm (`pool`)
       and the routed arm (`mis_mp` / `ptv_mp`: that consequence's P/LP, production benign reference), both at the
       dataset's production ExCALIBR prior under every mapping (prior held constant, as in the real-data review), in
       the production score direction (the PTV arm in the decided own direction where it differs).
Target: the routed arm's estimand at the real sample sizes, i.e. the true log LR of that consequence,
log f_P,c(x) - log f_ref(x), with f_P,c the consequence's P/LP composite and f_ref the production benign reference
composite of the generating fit (B/LB, synonymous or their average). The pooled arm's error at large n is the true
consequence shift; the routed arm's error at small n is estimation noise. Scored on 5,000 draws from f_P,c and 5,000
from f_ref: log LR (median and conservative 5/95), two-sided over / understatement split by direction
(csq_analysis.sim_lr_score.split_error, Tavtigian point units), and points vs truth points at the same prior per
mapping.

    python -m csq_analysis.sim_real make <out_dir> [--reps 8] [--B 50] [--R 8]     (local: needs final/strata + calib_std)
    python -m csq_analysis.sim_real run <out_dir> --index 0 --per-index 8 --workers 16   (MODULE=csq_analysis.sim_real
                                                                                           bash hpc/submit_csq.sh)
    python -m csq_analysis.sim_real collect <out_dir>
The bundle is self-contained (data/<dataset>.pkl: rows, strata, generating fits, settings, production priors), so
the cluster needs no final/ tree.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

F = Path("/data/ross/assay_calibration/consequence_paper/final/strata")
STD = Path("/data/ross/assay_calibration/consequence_paper/final/calib_std")
MAPPINGS = ("tavtigian", "lp_anchored", "lp_anchored_lb50")
N_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20)            # plus the full real n (n = 0 in the task: no subsampling)
N_EVAL = 5000
# Panels (2026-12-07): datasets with >= 20 P/LP of the swept consequence, spanning the estimated d_gamma (missense
# detected less ... more); DDX3X Radford (R100 fits) and KCNH2 O'Neill (~10 h per task) left out for cost.
PANEL = {
    "missense": ["G6PD_IGVF", "LDLR_Tabet_2025_abundance", "PTEN_Matreyek_2018_clinvar_2018",
                 "GCK_Gersing_2024_abundance", "FKRP_Ma_2024", "VHL_Buckley_2024", "BRCA1_Findlay_2018_clinvar_2018",
                 "BRCA2_Sahu_2025_SGE", "TP53_Funk_2025_clinvar_2018", "TP53_Boettcher_2019_clinvar_2018",
                 "RHO_Wan_2019", "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018"],
    "PTV": ["LDLR_Tabet_2025_abundance", "PTEN_Matreyek_2018_clinvar_2018", "GCK_Gersing_2024_abundance",
            "PTEN_Mighell_2018_clinvar_2018", "FKRP_Ma_2024", "VHL_Buckley_2024", "BRCA1_Findlay_2018_clinvar_2018",
            "BRCA2_Sahu_2025_SGE", "BAP1_Waters_2024", "RAD51C_Olvera-León_2024", "CHEK2_McCarthy-Leo_2024",
            "TP53_Boettcher_2019_clinvar_2018", "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018", "PALB2_IGVF"],
}
ROUTED = {"missense": "mis_mp", "PTV": "ptv_mp"}
# decided own-direction rule (2026-12-07): PTV arms whose direction differs from the dataset's (True = pathogenic high)
PTV_FLIPPED = {"TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018": False, "CBS_Sun_2020_high_B6": True,
               "CBS_Sun_2020_low_B6": True, "SGCB_Li_2023": True}


def _seed(*parts):
    return [zlib.crc32(str(p).encode()) for p in parts]


# ── truth ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _comp_logpdf(x, params):
    from scipy.stats import skewnorm
    return np.vstack([skewnorm.logpdf(x, a, loc, sc) for a, loc, sc in params])          # (K, n)


def _mix_logpdf(x, w, params):
    lc = _comp_logpdf(x, params)
    w = np.clip(np.asarray(w, float), 0, None)
    w = w / w.sum()
    with np.errstate(divide="ignore"):
        return np.logaddexp.reduce(np.log(w)[:, None] + lc, axis=0)


def _draw(rng, w, params, n):
    from scipy.stats import skewnorm
    w = np.clip(np.asarray(w, float), 0, None)
    w = w / w.sum()
    k = rng.choice(len(w), size=n, p=w)
    out = np.empty(n)
    for j, (a, loc, sc) in enumerate(params):
        m = k == j
        if m.any():
            out[m] = skewnorm.rvs(a, loc, sc, size=int(m.sum()), random_state=rng)
    return out


def truth_weights(W, M, bm):
    """Composite weights of the generating fit: P/LP of the routed arm and the benign reference (production
    benign_method: B/LB, synonymous or their average, as process_component_fits)."""
    from src.assay_calibration.fit_utils.strata import compose_weights
    C = compose_weights(np.asarray(W, float), M)       # rows: P, B, g, s (roles with no members are zero rows)
    wp, wb, ws = C[0], C[1], C[3]
    has_b, has_s = M[1].sum() > 0, M[3].sum() > 0
    if bm == "avg" and has_b and has_s:
        wr = (wb + ws) / 2
    elif (bm in ("synonymous", "avg") and has_s) or not has_b:
        wr = ws
    else:
        wr = wb
    return wp, wr


# ── bundle ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _dataset_data(ds, reps):
    from csq_analysis import metrics as Mx
    from csq_analysis.calibrate import production_settings
    from csq_analysis.fits import FIT_CONFIGS, layout, load_fits
    recs, meta = load_fits(F, "S1_m5_R20", ds)
    us, _ = layout(F, ds, FIT_CONFIGS["S1_m5"])
    assert list(us.names) == list(meta["names"]), ds
    st = production_settings(ds)
    K = int(st["K"])
    ok = sorted((s for s, r in recs.items() if r.get(f"{K}c") and "fit" in r[f"{K}c"]), key=int)
    pick = [ok[int(i)] for i in np.linspace(0, len(ok) - 1, reps).round()]
    gens = [dict(seed=int(s), weights=recs[s][f"{K}c"]["fit"]["weights"],
                 component_params=recs[s][f"{K}c"]["fit"]["component_params"]) for s in pick]
    priors = {}
    for m in MAPPINGS:
        c = Mx.std_loader(STD, m, oob=False)("pool", ds)
        priors[m] = float(c["prior"]) if c and c.get("prior") is not None else None
    if priors.get("lp_anchored_lb50") is None:      # the prior does not depend on the mapping's points
        priors["lp_anchored_lb50"] = priors.get("lp_anchored") or priors.get("tavtigian")
    fitted = us.fitted
    rows = us.rows[fitted].reset_index(drop=True)
    comp = {c: us.composition(a) for c, a in ROUTED.items()}
    return dict(dataset=ds, K=K, settings=st, priors=priors, rows=rows, stratum=us.stratum[fitted],
                names=list(us.names), composition=comp, gens=gens)


def make(out_dir, reps=8, B=50, R=8, panel=None):
    out = Path(out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    panel = panel or PANEL
    real_n = {}
    for ds in sorted({d for v in panel.values() for d in v}):
        d = _dataset_data(ds, reps)
        with open(out / "data" / f"{ds}.pkl", "wb") as fh:
            pickle.dump(d, fh)
        r = d["rows"]
        for csq in ("missense", "PTV"):
            real_n[(ds, csq)] = int((r.plp & ~r.blb & r.csq.eq(csq)).sum())
        print(ds, {c: real_n[(ds, c)] for c in ("missense", "PTV")}, d["priors"])
    tasks = []
    for rep in range(reps):
        for csq, dss in panel.items():
            for ds in dss:
                for n in N_GRID + (0,):
                    if n == 0 or n < real_n[(ds, csq)]:
                        tasks.append(dict(dataset=ds, csq=csq, n=n, rep=rep, B=B, R=R))
    (out / "tasks.json").write_text(json.dumps(tasks))
    (out / "bundle.json").write_text(json.dumps(dict(module="csq_analysis.sim_real", reps=reps, B=B, R=R,
                                                     n_grid=list(N_GRID), mappings=list(MAPPINGS), panel=panel,
                                                     real_n={f"{a}|{b}": v for (a, b), v in real_n.items()},
                                                     made=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"{len(tasks)} tasks -> {out / 'tasks.json'}")


# ── one replicate ────────────────────────────────────────────────────────────────────────────────────────────────

def _task_id(t):
    return f"{t['dataset']}__{t['csq']}__n{t['n']}__rep{t['rep']}"


def _metrics(row, p, res, x, isp, tl, prior, mapping):
    from analysis.calibration_quality.run import lr_bounds, points_of, truth_points
    from csq_analysis.sim_lr_score import split_error
    from csq_analysis.sim_routing import PT_UNIT
    l5, l50, l95 = lr_bounds(res, x)
    cons = np.where(l5 > 0, l5, np.where(l95 < 0, l95, 0.0))
    t = tl / PT_UNIT
    masks = {"path": isp, "ben": ~isp}
    for lev, est in (("lr_med", l50 / PT_UNIT), ("lr", cons / PT_UNIT)):
        parts = split_error(est, t)
        for mk, m in masks.items():
            for k in ("err", "over", "under", "over_path", "over_ben", "under_path", "under_ben"):
                row[f"{p}__{lev}_{k}_{mk}"] = float(parts[k][m].mean())
    est = points_of(res, x)
    tru = truth_points(tl, prior, mapping)
    parts = split_error(est.astype(float), tru.astype(float), cap=None)
    for mk, m in masks.items():
        for k in ("err", "over", "under", "over_path", "over_ben", "under_path", "under_ben"):
            row[f"{p}__pts_{k}_{mk}"] = float(parts[k][m].mean())
        row[f"{p}__pts_benev_{mk}"] = float((est[m] < 0).mean())
        row[f"{p}__pts_pathev_{mk}"] = float((est[m] > 0).mean())
        row[f"{p}__pts_wrongdir_{mk}"] = float((((est > 0) & (tru < 0)) | ((est < 0) & (tru > 0)))[m].mean())
        row[f"{p}__truth_pts_det_{mk}"] = float((tru[m] != 0).mean())
        row[f"{p}__pts_det_{mk}"] = float((est[m] != 0).mean())


def run_task(out_dir, t):
    from csq_analysis.calibrate import calibrate_arm
    from csq_analysis.fits import FIT_CONFIGS, fit_records, layout_rows
    t0 = time.time()
    ds, csq, n, rep = t["dataset"], t["csq"], int(t["n"]), int(t["rep"])
    row = dict(t)
    with open(Path(out_dir) / "data" / f"{ds}.pkl", "rb") as fh:
        d = pickle.load(fh)
    try:
        K, st = d["K"], dict(d["settings"])
        g = d["gens"][rep % len(d["gens"])]
        W, params = np.asarray(g["weights"], float), [tuple(p) for p in g["component_params"]]
        row.update(gen_seed=g["seed"], K=K, benign_method=st["benign_method"])
        # 1. regenerate every fitted row from its stratum's mixture (one draw per replicate, shared by every n / csq)
        rng = np.random.default_rng(_seed(ds, rep, "scores"))
        rows = d["rows"].copy()
        sc = np.empty(len(rows))
        for s in np.unique(d["stratum"]):
            m = d["stratum"] == s
            sc[m] = _draw(rng, W[s], params, int(m.sum()))
        rows["score"] = sc
        # 2. keep n P/LP of the swept consequence (nested: one fixed order per replicate and consequence)
        tgt = np.flatnonzero((rows.plp & ~rows.blb & rows.csq.eq(csq)).to_numpy())
        order = np.random.default_rng(_seed(ds, rep, csq, "order")).permutation(tgt)
        drop = order[n:] if n else order[:0]
        rows = rows.drop(index=drop).reset_index(drop=True)
        row.update(real_n=len(tgt), n_kept=len(tgt) - len(drop))
        # 3. refit and calibrate
        us, kw = layout_rows(ds, rows, FIT_CONFIGS["S1_m5"])
        recs = fit_records(us, kw, K, list(range(int(t["B"]))), int(t["R"]), ds, "S1_m5")
        row["n_fits"] = sum(1 for r in recs.values() if f"{K}c" in r)
        # truth: the generating fit's routed P/LP and benign reference composites at the REAL sample sizes
        wp, wr = truth_weights(W, d["composition"][csq], st["benign_method"])
        er = np.random.default_rng(_seed(ds, rep, csq, "eval"))
        x = np.concatenate([_draw(er, wp, params, N_EVAL), _draw(er, wr, params, N_EVAL)])
        isp = np.r_[np.ones(N_EVAL, bool), np.zeros(N_EVAL, bool)]
        tl = _mix_logpdf(x, wp, params) - _mix_logpdf(x, wr, params)
        row["true_llr_abs_mean"] = float(np.abs(tl).mean())
        for mapping in MAPPINGS:
            prior = d["priors"].get(mapping)
            if prior is None:
                row[f"{mapping}_status"] = "no production prior"
                continue
            row[f"prior__{mapping}"] = prior
            for lab, arm in (("pool", "pool"), ("routed", ROUTED[csq])):
                s = dict(st)
                if lab == "routed" and csq == "PTV" and ds in PTV_FLIPPED:
                    s["flipped"] = PTV_FLIPPED[ds]
                try:
                    cal, res = calibrate_arm(us, recs, arm, mapping, s, manual_prior=prior, n_jobs=1, return_res=True)
                except Exception as e:
                    cal, res = dict(status=f"error: {repr(e)[:200]}"), None
                row[f"{lab}__{mapping}_status"] = cal.get("status")
                if res is not None:
                    _metrics(row, f"{lab}__{mapping}", res, x, isp, tl, prior, mapping)
        row["status"] = "ok"
    except Exception as e:      # recorded, not raised
        import traceback
        row["status"] = f"error: {type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"[:700]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    f = Path(out_dir) / "runs" / f"{_task_id(t)}.csv"
    if f.exists():
        return
    row = run_task(out_dir, t)
    tmp = f.with_suffix(".tmp")
    pd.DataFrame([row]).to_csv(tmp, index=False)
    tmp.rename(f)


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    mine = tasks[index * per_index:(index + 1) * per_index]
    Parallel(n_jobs=workers or 1, verbose=5)(delayed(_run_one)(out_dir, t) for t in mine)


def collect(out_dir):
    out = Path(out_dir)
    fs = sorted((out / "runs").glob("*.csv"))
    n = len(json.loads((out / "tasks.json").read_text()))
    print(f"{len(fs)} of {n} tasks finished")
    if fs:
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        df.to_csv(out / "results.csv.gz", index=False)
        print(f"  {len(df)} rows ({int((df.status == 'ok').sum())} ok) -> {out / 'results.csv.gz'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out_dir")
    m.add_argument("--reps", type=int, default=8)
    m.add_argument("--B", type=int, default=50)
    m.add_argument("--R", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True)
    r.add_argument("--workers", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.out_dir, a.reps, a.B, a.R)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    else:
        collect(a.out_dir)


if __name__ == "__main__":
    main()

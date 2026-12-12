"""Real-data simulation with a fitted-model truth (LABEL-seq; Ross 2026-12-07).

Companion to percentile_sim.py (the synthetic Gaussian grid): the same
question (at which bootstrap percentile q* does multivariate (MV) evidence
overstate as rarely as univariate ExCALIBR at p5/p95, and when does the
staged all-assayed arm beat the standard arm at matched overstatement), with
each gene's own fitted model as the truth, so the classes keep that gene's
shapes, readouts, sample sizes and missingness.

Truth. A stored production fit (component parameters, canonical fundamental
skew-normal, and every sample's mixing weights), bootstrap seed TRUTH_SEED
of a LABEL-seq run. Per gene, two truths: its tier-1 pick and the best other-
arm model of the 2026-12-02 tiers (hpc/build_v2_bundles.LABELSEQ_TIERS_20261202),
so neither arm is favoured by having generated the data; conclusions that
hold under both truths are the robust ones.

Data (one replicate). Every real assayed row of the gene (the paper model
scoreset, labelseq_paper's models/<gene>.npz) keeps its sample code
(percentile_sim.real_sample_codes: P/LP, B/LB, population, synonymous,
unlabelled) and its own missingness pattern; its score vector is drawn from
its sample's mixture (component k ~ weights, x = mu + Delta |u| + Gamma^1/2 z).
Unlabelled rows: staged truth, the pool weights with the labelled rows'
share removed, (N W_pool - sum_s n_s W_s) / n_unlabelled; standard truth
(no fitted pool), prior x P/LP weights + (1 - prior) x benign weights (an
assumption: the pool then represents the P/LP by construction; the fitted
population weights can put ~0 weight on the P/LP components, e.g. SOS1,
which would leave the pool without pathogenic variants). Phenotype groups
are not simulated (their variants stay P/LP).

True evidence. log LR+ = log f_P/LP - log f_benign (benign = mean of the
B/LB and synonymous weights, as production), on each row's observed
readouts (the skew-normal marginal; exact), at the truth's prior (estimated
as production does, from a large population draw). Held-out eval draws per
class (P/LP, B/LB, population), each with the missingness pattern of a
random real row of that class.

Fits. Both arms on every draw (percentile_sim.build_ms / mv_bootstrap_lr:
standard = k-means start, four labelled samples, pathogenic share 0.1;
staged = staged start, all-assayed component pool), each at its own truth's
K, production restarts (Gaussian, 1- and 2-direction skew; the truths are
skewed). The univariate reference fits each readout alone (production
univariate pipeline, p5/p95, true prior) against that readout's own exact
marginal LR. Rows have percentile_sim.run_cell's columns, so
percentile_sim.analyze reads the results unchanged.

    python -m analysis.bootstrap_design_sim.fitted_truth_sim truths [--genes SOS1 RET KRAS]
    python -m analysis.bootstrap_design_sim.fitted_truth_sim pilot <out_dir> --genes SOS1 RET KRAS --B 2
    python -m analysis.bootstrap_design_sim.fitted_truth_sim make <out_dir> --genes ... --reps 5 --B 50
    MODULE=fitted_truth_sim bash hpc/submit_percentile_sim.sh <out_dir>      # cluster (or: run <out_dir> --index i --workers 16)
    python -m analysis.bootstrap_design_sim.fitted_truth_sim collect <out_dir>   # scores MV chunks, writes results.csv
    python -m analysis.bootstrap_design_sim.percentile_sim analyze <out_dir>     # q*, arm contrast (as the synthetic grid)
    python -m analysis.bootstrap_design_sim.fitted_truth_sim lr-score <out_dir> --workers 16 --mv-only   # MV LR-error rows (2026-12-09)
    python -m analysis.bootstrap_design_sim.fitted_truth_sim lr-uv-recompute <out_dir> <arrays_dir>  # univariate rows from stored arrays at the median prior (no refit)
    python -m analysis.bootstrap_design_sim.fitted_truth_sim lr-uv-band <out_dir>  # univariate continuous measures consistent with production points (no refit)
    python -m analysis.bootstrap_design_sim.fitted_truth_sim lr-analyze <out_dir> [--tol 0]  # q* per conservatism measure, matched to univariate
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import warnings
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.bootstrap_design_sim import percentile_sim as P

REPO = Path(__file__).resolve().parents[2]
PICKS = REPO / "mv_analysis" / "data" / "labelseq_picks.json"
MODELS = P.REAL_MODELS  # labelseq_paper models/<gene>.npz: real rows, samples, missingness
TRUTH_SEED = "0"
N_EVAL = 2000
ARM_OF = {"kmeans_standard": "standard", "staged_allassayed": "staged"}
TIER_RUN = {1: "tier1", 2: "tier2", 3: "tier3"}


# ── truths ───────────────────────────────────────────────────────────────

def truth_models(gene):
    """[(run, production arm, K)]: the tier-1 pick, then the first other-arm
    model of tiers 2-3."""
    import sys
    sys.path.insert(0, str(REPO / "hpc"))
    from build_v2_bundles import LABELSEQ_TIERS_20261202 as T
    g = gene.upper()
    a1, k1 = T[1][g]
    out = [(TIER_RUN[1], a1, k1)]
    for t in (2, 3):
        a, k = T[t][g]
        if a != a1:
            out.append((TIER_RUN[t], a, k))
            break
    return out


def truth_id(gene, run, arm, K):
    return f"{gene.lower()}__{run}_{ARM_OF[arm]}_K{K}"


@lru_cache(maxsize=None)
def load_truth(gene, run, arm, K, seed=TRUTH_SEED):
    """The stored fit (reconstituted to data scale), its weight rows by sample
    name, and the real rows (X, sample codes)."""
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    runs = json.loads(PICKS.read_text())["runs"]
    cond = Path(runs[run]) / arm / "labelseq" / "tau_0.1"
    marker = (cond.parent / "clinvar_release.txt").read_text().strip()
    d = json.load(gzip.open(cond / "bootstrap_results.json.gz"))[f"{gene.lower()}_labelseq_mv"]
    e = d[str(seed)][f"{K}c_unc"]
    fit = MVCalibrationAnalysis._reconstitute_params(None, e["fit"])
    W = np.asarray(fit["weights"], float)
    m = np.load(MODELS / f"{gene.lower()}.npz", allow_pickle=True)
    names = [str(x) for x in m["sample_names"]]
    if ARM_OF[arm] == "standard":
        names = [x for x in names if x != "all_assayed"]
    assert len(names) == len(W), f"{gene} {arm}: {len(W)} weight rows vs samples {names}"
    w = dict(zip(names, W))
    X = np.asarray(m["X"], float)
    code = P.real_sample_codes(m["sa"], m["sample_names"])
    n = {c: int((code == c).sum()) for c in range(5)}
    wP = w["Pathogenic/Likely Pathogenic"]
    wB = (w["Benign/Likely Benign"] + w["Synonymous"]) / 2
    t = dict(gene=gene.lower(), run=run, arm=arm, K=int(K), seed=str(seed), clinvar=marker,
             params=fit["component_params"], w=w, wP=wP, wB=wB, X=X, code=code,
             dims=[str(x) for x in m["dims"]], D=X.shape[1], id=truth_id(gene, run, arm, K))
    t["prior"] = truth_prior(t)
    if "all_assayed" in w:  # the fitted pool, labelled rows' share removed
        un = np.clip(len(X) * w["all_assayed"] - sum(n[c] * w[nm] for c, nm in enumerate(P_NAMES)), 0, None)
        t["w_unlabelled"], t["unlabelled_source"] = un / un.sum(), "pool"
    else:  # no fitted pool: pathogenic at the truth's prior
        t["w_unlabelled"], t["unlabelled_source"] = t["prior"] * wP + (1 - t["prior"]) * wB, "prior mix"
    return t


P_NAMES = ["Pathogenic/Likely Pathogenic", "Benign/Likely Benign", "population", "Synonymous"]


def sample_mixture(rng, params, w, n):
    """n complete draws from the mixture with weights w over the CFUSN
    components params[k] = (mu, Delta, Gamma): x = mu + Delta |u| + L z."""
    D = len(params[0][0])
    k = rng.choice(len(w), size=n, p=np.asarray(w) / np.sum(w))
    X = np.empty((n, D))
    for c in np.unique(k):
        i = np.flatnonzero(k == c)
        mu, De, Ga = (np.asarray(a, float) for a in params[c][:3])
        De = De.reshape(D, -1)
        u = np.abs(rng.standard_normal((len(i), De.shape[1])))
        z = rng.standard_normal((len(i), D)) @ np.linalg.cholesky(Ga + 1e-12 * np.eye(D)).T
        X[i] = mu + u @ De.T + z
    return X


def truth_log_lr(t, X):
    """The truth's log LR+ on each row's observed readouts (rows all NaN: NaN)."""
    out = np.full(len(X), np.nan)
    ok = ~np.isnan(X).all(axis=1)
    if ok.any():
        out[ok] = P._log_lr(t["params"], t["wP"], t["wB"], X[ok])
    return out


def truth_prior(t, n=20000):
    """The truth's prior, estimated as production does (class densities on
    population rows), on a large complete population draw (fixed generator)."""
    from src.assay_calibration.fit_utils.point_ranges import estimate_prior_from_class_densities
    Xg = sample_mixture(np.random.default_rng(7), t["params"], t["w"]["population"], n)
    f1, f2 = np.exp(P._log_mix(t["params"], t["wP"], Xg)), np.exp(P._log_mix(t["params"], t["wB"], Xg))
    ok = np.isfinite(f1) & np.isfinite(f2)
    return float(estimate_prior_from_class_densities(f1[ok], f2[ok], mode="standard"))


def rng_for(tid, rep):
    return np.random.default_rng([zlib.crc32(tid.encode()), int(rep)])


def make_data(t, rep):
    """percentile_sim.make_data's layout from the truth: every real row with
    its sample code and missingness, scores drawn from its sample's mixture;
    eval draws per class with real missingness patterns of that class."""
    rng = rng_for(t["id"], rep)
    code, Xr = t["code"], t["X"]
    wts = {0: t["w"][P_NAMES[0]], 1: t["w"][P_NAMES[1]], 2: t["w"]["population"], 3: t["w"]["Synonymous"],
           4: t["w_unlabelled"]}
    X = np.empty_like(Xr)
    for c in range(5):
        i = np.flatnonzero(code == c)
        if len(i):
            X[i] = sample_mixture(rng, t["params"], wts[c], len(i))
    X[np.isnan(Xr)] = np.nan
    ev = {}
    for cls, c in (("P/LP", 0), ("B/LB", 1), ("population", 2)):
        E = sample_mixture(rng, t["params"], wts[c], N_EVAL)
        rows = np.flatnonzero(code == c)
        E[np.isnan(Xr[rng.choice(rows, N_EVAL)])] = np.nan
        ev[cls] = E
    return dict(X=X, sample=code, eval=ev)


# ── one replicate ────────────────────────────────────────────────────────

def cell_of(t):
    """A percentile_sim-style cell for the truth (analyze reads these)."""
    n = {c: int((t["code"] == c).sum()) for c in range(5)}
    return dict(cell_id=t["id"], factor="fitted_truth", D=t["D"], n_p=n[0], n_b=n[1], n_g=n[2], n_s=n[3],
                n_a=n[4], kappa=np.nan, info="fitted", rho=np.nan, miss="real",
                missfrac=float(np.isnan(t["X"]).mean()), gamma=np.nan, pi=t.get("prior_eval", t["prior"]),
                plp_rep="none")


def _eval(t, rep):
    data = make_data(t, rep)
    Xe = np.vstack(list(data["eval"].values()))
    cls = np.concatenate([np.full(len(v), k) for k, v in data["eval"].items()])
    return data, Xe, cls


def monotone_ok(t, Xe, cls, q_support=0.1):
    """Draws kept under the monotone-density assumption (Ross 2026-12-10:
    true densities don't violate monotonicity; e.g. a P/LP component's tail
    reaching past the benign distribution on the benign side is not seen in
    practice and signals poor data). A draw is dropped when it lies outside
    both labelled classes' support (log density below the class's own
    q_support % quantile on its own eval draws) AND the truth's evidence (>=
    1 point) points against its side of the P/LP-vs-B/LB axis: pathogenic on
    the benign side or benign on the pathogenic side. Side = sign of the sum
    over the draw's observed readouts of (x - midpoint) (mean_P - mean_B) /
    sd_B^2 (eval-class means). Unsupported draws whose evidence agrees with
    their side (extrapolation in the monotone direction) are kept."""
    lp, lb = P._log_mix(t["params"], t["wP"], Xe), P._log_mix(t["params"], t["wB"], Xe)
    uns = (lp < np.nanpercentile(lp[cls == "P/LP"], q_support)) & (lb < np.nanpercentile(lb[cls == "B/LB"], q_support))
    mP, mB = np.nanmean(Xe[cls == "P/LP"], 0), np.nanmean(Xe[cls == "B/LB"], 0)
    side = np.nansum((Xe - (mP + mB) / 2) * (mP - mB) / np.nanstd(Xe[cls == "B/LB"], 0) ** 2, 1)
    ref = P.points(lp - lb, lp - lb, _lc(t))
    return ~(uns & (((side < 0) & (ref > 0)) | ((side > 0) & (ref < 0))))


def _lc(t):
    """log c of the evidence scale at the truth's evaluation prior
    (prior_eval: the truth model's production median prior, attached by
    get_truth when truth_prior_median.json exists; else the truth's own
    single-fit prior, the original behaviour)."""
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    return float(np.log(get_tavtigian_constant(round(t.get("prior_eval", t["prior"]), 4))))


def _tag(rows, t, rep, B, t0):
    c = cell_of(t)
    for r in rows:
        r.update(cell_id=c["cell_id"], rep=int(rep), B=B, truth_run=t["run"], truth_arm=ARM_OF[t["arm"]],
                 truth_K=t["K"], truth_seed=t["seed"], clinvar=t["clinvar"], gene=t["gene"].upper(),
                 **{k: c[k] for k in P.BASE if k in c}, seconds=round(time.time() - t0, 1))
    return rows


def _score_mv(t, rep, B, part, L, info, restarts, fit_seconds, t0):
    """percentile_sim.run_cell's MV rows from the kept bootstraps' log LR+ L."""
    data, Xe, cls = _eval(t, rep)
    arm, K = part.rsplit("_K", 1)
    lc = _lc(t)
    ref = P.points(*(2 * [truth_log_lr(t, Xe)]), lc)
    base = dict(method="mv", arm=arm, K=int(K), restarts=restarts, n_boot=len(L), **info, fit_seconds=fit_seconds)
    out = []
    if not len(L):
        out.append(dict(base, status="no fits"))
    else:
        spread = np.nanmedian(np.nanpercentile(L, 95, 0) - np.nanpercentile(L, 5, 0))
        for q in P.PCT_GRID:
            pts = P.points(np.nanpercentile(L, q, 0), np.nanpercentile(L, 100 - q, 0), lc)
            for k in data["eval"]:
                m = cls == k
                out.append(dict(base, eval=k, q=q, spread=float(spread), **P.evidence_metrics(pts[m], ref[m])))
    return _tag(out, t, rep, B, t0)


def run_univariate(t, rep, B, R, part):
    """One readout's univariate reference (production univariate pipeline,
    p5/p95, true prior) against its exact marginal LR."""
    warnings.filterwarnings("ignore")
    t0 = time.time()
    data, _, _ = _eval(t, rep)
    j = int(part.rsplit("_r", 1)[1])

    def marg(X1, dims):
        Xf = np.full((len(X1), t["D"]), np.nan)
        Xf[:, dims] = X1
        return truth_log_lr(t, Xf)

    return _tag(P.univariate_reference(data, cell_of(t), B, R, _lc(t), readouts=[j], truth=marg), t, rep, B, t0)


def run_mv_chunk(t, rep, part, b0, b1, restarts="production"):
    """Bootstraps b0..b1-1 of one MV part (an arm at its K): per kept
    bootstrap its log LR+ on the eval draws, prior and post-fit separation
    (percentile_sim.mv_boot_one, the same seeds as mv_bootstrap_lr)."""
    warnings.filterwarnings("ignore")
    data, Xe, _ = _eval(t, rep)
    arm, K = part.rsplit("_K", 1)
    ms = P.build_ms(data, arm)
    kw = P.mv_fit_kwargs(ms, arm, restarts)
    Xg = ms.scores[ms.sample_assignments[:, ms.sample_names.index(P.NAMES[2])]]
    kept, L, prior, tv, pb, col, sec = [], [], [], [], [], [], []
    for b in range(b0, b1):
        ts = time.time()
        r = P.mv_boot_one(ms, int(K), b, Xe, kw, Xg)
        sec.append(time.time() - ts)
        if r is None:
            continue
        kept.append(b)
        L.append(r["L"])
        prior.append(r["prior"])
        tv.append(r["tv"])
        pb.append(r["plp_ben"])
        col.append(r["collapsed"])
    return dict(boots=np.arange(b0, b1), kept=np.asarray(kept, int), L=np.asarray(L, float).reshape(len(kept), len(Xe)),
                prior=np.asarray(prior), tv=np.asarray(tv), plp_ben=np.asarray(pb), collapsed=np.asarray(col, bool),
                seconds=np.asarray(sec))


def mv_info(z):
    """mv_bootstrap_lr's info from combined chunks."""
    tv, n = z["tv"], len(z["boots"])
    return dict(dropped=int(n - len(z["kept"])), collapsed=int(z["collapsed"].sum()),
                median_fitted_prior=float(np.median(z["prior"])) if len(z["prior"]) else np.nan,
                tv_median=float(np.median(tv)) if len(tv) else np.nan,
                tv_p10=float(np.percentile(tv, 10)) if len(tv) else np.nan,
                tv_lt05=float(np.mean(tv < 0.05)) if len(tv) else np.nan,
                plp_benign_mass=float(np.median(z["plp_ben"])) if len(z["plp_ben"]) else np.nan)


# ── tasks (cluster bundle) ───────────────────────────────────────────────
# A bundle directory holds tasks.json and truths/<truth id>.pkl (every truth the
# tasks need, exported at make time), so cluster tasks read no fit run, model
# file or picks: the tarball is data only. MV parts are split into chunks of
# bootstraps (CHUNK_HOURS of estimated work) written to chunks/; `score`
# combines a part's chunks into runs/<id>.csv locally. Univariate parts write
# runs/<id>.csv directly. Tasks are assigned to array indices by estimated
# cost (longest first onto the least-loaded worker slot), so every index
# finishes at about the same time.

CHUNK_HOURS = 6.0
COST_SAFETY = 1.3  # stored production minutes per bootstrap x this (pilot: 0.8-1.25 x stored)
UV_MINUTES = 1.0   # a univariate part (pilot: seconds)


def parts_for(gene):
    """Per truth: both arms, each at the K of that arm's truth, and one
    univariate part per readout."""
    tm = truth_models(gene)
    ks = {ARM_OF[a]: k for _, a, k in tm}
    D = load_truth(gene, *tm[0])["D"]
    return tm, [f"{a}_K{k}" for a, k in sorted(ks.items())] + [f"univariate_r{j}" for j in range(D)]


@lru_cache(maxsize=None)
def _restart_stats(run, arm):
    runs = json.loads(PICKS.read_text())["runs"]
    f = Path(runs[run]) / arm / "labelseq" / "tau_0.1" / "restart_stats.json.gz"
    return json.load(gzip.open(f)) if f.exists() else {}


def boot_minutes(gene, part):
    """Median production minutes per bootstrap (3 restarts) of the stored tier
    fit with this arm and K, from its restart_stats."""
    arm, K = part.rsplit("_K", 1)
    prod = {v: k for k, v in ARM_OF.items()}[arm]
    for run in TIER_RUN.values():
        st = _restart_stats(run, prod).get(f"{gene.lower()}_labelseq_mv", {})
        tot = [sum(x["fit_seconds"] or 0 for x in v if x["label"] == f"{K}c_unc") for v in st.values()]
        tot = [x for x in tot if x > 0]
        if tot:
            return float(np.median(tot)) / 60
    raise RuntimeError(f"{gene} {part}: no stored restart_stats to estimate cost")


def tasks_for(genes, reps, B, R, restarts="production"):
    out = []
    for g in genes:
        tm, parts = parts_for(g)
        for p in parts:
            if p.startswith("univariate"):
                continue
            m = boot_minutes(g, p) * COST_SAFETY
            per = int(max(1, min(B, CHUNK_HOURS * 60 // m)))
            for tr in tm:
                for r in range(reps):
                    for b0 in range(0, B, per):
                        b1 = min(B, b0 + per)
                        out.append(dict(kind="mv", gene=g.upper(), truth=list(tr), rep=r, B=B, part=p, b0=b0, b1=b1,
                                        restarts=restarts, est_minutes=round(m * (b1 - b0), 1)))
        for tr in tm:
            for r in range(reps):
                for p in parts:
                    if p.startswith("univariate"):
                        out.append(dict(kind="uv", gene=g.upper(), truth=list(tr), rep=r, B=B, R=R, part=p,
                                        est_minutes=UV_MINUTES))
    return out


def assign_indices(tasks, n_index, workers):
    """Longest task first onto the least-loaded of n_index x workers slots;
    a task's index is its slot // workers."""
    import heapq
    slots = [(0.0, i) for i in range(n_index * workers)]
    heapq.heapify(slots)
    for t in sorted(tasks, key=lambda t: -t["est_minutes"]):
        load, i = heapq.heappop(slots)
        t["index"] = i // workers
        heapq.heappush(slots, (load + t["est_minutes"], i))
    return max(l for l, _ in slots) / 60


def _part_id(t):
    return f"{truth_id(t['gene'], *t['truth'])}__rep{t['rep']}__{t['part']}"


def _task_id(t):
    return _part_id(t) + (f"__b{t['b0']:03d}-{t['b1']:03d}" if t.get("kind") in ("mv", "sel") else "")


def export_truths(out_dir, genes):
    import pickle
    d = Path(out_dir) / "truths"
    d.mkdir(parents=True, exist_ok=True)
    for g in genes:
        for tr in truth_models(g):
            t = load_truth(g, *tr)
            with open(d / f"{t['id']}.pkl", "wb") as fh:
                pickle.dump(t, fh)


@lru_cache(maxsize=None)
def get_truth(out_dir, gene, run, arm, K):
    """The truth from the bundle (truths/<id>.pkl), else from the fit run.
    With <out_dir>/truth_prior_median.json (truth_median_priors), attaches
    prior_eval = the truth model's production median prior, used for the
    evidence scale and the univariate prior only (Ross 2026-12-10: the prior
    is always the median, and the percentile rule is about the LR); the data
    generation (w_unlabelled) keeps the truth's own prior, as on the cluster."""
    import pickle
    f = Path(out_dir) / "truths" / f"{truth_id(gene, run, arm, K)}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            t = pickle.load(fh)
    else:
        t = load_truth(gene, run, arm, K)
    pm = Path(out_dir) / "truth_prior_median.json"
    if pm.exists():
        med = json.loads(pm.read_text()).get(t["id"])
        if med is not None:
            t = dict(t, prior_eval=float(med["median_prior"]))
    return t


def truth_median_priors(out_dir):
    """Each truth model's production median prior: per stored bootstrap fit,
    the production estimator on the real gnomAD rows (all rows of the
    population sample, as MVCalibrationAnalysis; checked equal to production
    on RET staged K6, all 200 fits), fits outside (0.001, 0.999) dropped as production does, then
    the median -> <out_dir>/truth_prior_median.json."""
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    out = Path(out_dir)
    truths = sorted({(t["gene"], *t["truth"]) for t in json.loads((out / "tasks.json").read_text())})
    runs = json.loads(PICKS.read_text())["runs"]
    res, cache = {}, {}
    for gene, run, arm, K in truths:
        t0 = load_truth(gene, run, arm, K)
        cond = Path(runs[run]) / arm / "labelseq" / "tau_0.1"
        if cond not in cache:
            cache.clear()
            cache[cond] = json.load(gzip.open(cond / "bootstrap_results.json.gz"))
        # every row of the population sample, labelled or not (production's prior rows; sample codes
        # assign gnomAD rows that are also P/LP or B/LB to the labelled class, e.g. 217 of RET's 731)
        m = np.load(MODELS / f"{gene.lower()}.npz", allow_pickle=True)
        Xg = np.asarray(m["X"], float)[m["sa"][:, [str(x) for x in m["sample_names"]].index("population")].astype(bool)]
        pri = []
        for s, e in cache[cond][f"{gene.lower()}_labelseq_mv"].items():
            e = e.get(f"{K}c_unc")
            if not e or "fit" not in e:
                continue
            fit = MVCalibrationAnalysis._reconstitute_params(None, e["fit"])
            w = dict(zip(list(t0["w"]), np.asarray(fit["weights"], float)))
            try:
                pri.append(P.production_prior(fit["component_params"], w["Pathogenic/Likely Pathogenic"],
                                              (w["Benign/Likely Benign"] + w["Synonymous"]) / 2, Xg))
            except Exception:
                pass
        pri = np.asarray(pri, float)
        ok = np.isfinite(pri) & (pri > 0.001) & (pri < 0.999)
        res[t0["id"]] = dict(median_prior=float(np.median(pri[ok])), n_fits=int(ok.sum()), n_dropped=int((~ok).sum()),
                             seed0_prior=float(t0["prior"]))
        print(t0["id"], res[t0["id"]], flush=True)
    (out / "truth_prior_median.json").write_text(json.dumps(res, indent=1))
    return res


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    out = Path(out_dir)
    tid = _task_id(t)
    npz = t.get("kind") in ("mv", "sel")
    f = out / ("chunks" if npz else "runs") / (tid + (".npz" if npz else ".csv"))
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        tr = get_truth(str(out), t["gene"], *t["truth"])
        if t.get("kind") == "sel":  # selection design (opt-in): every restart kept
            z = run_sel_chunk(tr, t["rep"], t["part"], t["b0"], t["b1"])
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez_compressed(tmp, **z)
        elif t.get("kind") == "mv":
            z = run_mv_chunk(tr, t["rep"], t["part"], t["b0"], t["b1"], t.get("restarts", "production"))
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez_compressed(tmp, **z)
        else:
            tmp = f.with_suffix(".tmp")
            pd.DataFrame(run_univariate(tr, t["rep"], t["B"], t["R"], t["part"])).to_csv(tmp, index=False)
        os.replace(tmp, f)
    except Exception:
        import traceback
        (out / "errors").mkdir(exist_ok=True)
        (out / "errors" / f"{tid}.txt").write_text(traceback.format_exc())


def make(out_dir, genes, reps, B, R, restarts="production", n_index=50, workers=16):
    tasks = tasks_for(genes, reps, B, R, restarts)
    hours = assign_indices(tasks, n_index, workers)
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    export_truths(out, genes)
    (out / "tasks.json").write_text(json.dumps(tasks))
    tot = sum(t["est_minutes"] for t in tasks) / 60
    n_mv = sum(t["kind"] == "mv" for t in tasks)
    print(f"{len(tasks)} tasks ({n_mv} MV chunks, {len(tasks) - n_mv} univariate; {len(genes)} genes, {reps} reps, "
          f"B {B}) -> {out / 'tasks.json'}")
    print(f"estimated {tot:,.0f} CPU-h; {n_index} array indices x {workers} workers; longest slot {hours:.1f} h; "
          f"longest task {max(t['est_minutes'] for t in tasks) / 60:.1f} h")


def run(out_dir, index, workers, per_index=None):
    """Array index `index`: its assigned tasks (tasks.json "index"), or the
    index-th slice of per_index tasks for task files without assignments."""
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    if "index" in tasks[0]:
        mine = sorted([t for t in tasks if t["index"] == index], key=lambda t: -t["est_minutes"])
    else:
        mine = tasks[index * per_index:(index + 1) * per_index]
    from analysis.bootstrap_design_sim import fitted_truth_sim as F  # not __main__: workers must import it
    Parallel(n_jobs=workers or 1, verbose=5)(delayed(F._run_one)(str(out_dir), t) for t in mine)


def score(out_dir):
    """Combine each MV part's chunks (all present) into runs/<part id>.csv."""
    out = Path(out_dir)
    tasks = json.loads((out / "tasks.json").read_text())
    parts = {}
    for t in tasks:
        if t.get("kind") == "mv":
            parts.setdefault(_part_id(t), []).append(t)
    done = missing = 0
    for pid, ts in sorted(parts.items()):
        f = out / "runs" / f"{pid}.csv"
        files = [out / "chunks" / f"{_task_id(t)}.npz" for t in sorted(ts, key=lambda t: t["b0"])]
        if not all(x.exists() for x in files):
            missing += 1
            continue
        if f.exists():
            done += 1
            continue
        zs = [dict(np.load(x)) for x in files]
        z = {k: np.concatenate([q[k] for q in zs]) for k in zs[0]}
        t = ts[0]
        tr = get_truth(str(out), t["gene"], *t["truth"])
        rows = _score_mv(tr, t["rep"], t["B"], t["part"], z["L"], mv_info(z), t.get("restarts", "production"),
                         round(float(z["seconds"].sum()), 1), time.time())
        pd.DataFrame(rows).to_csv(f, index=False)
        done += 1
    print(f"MV parts scored: {done} of {len(parts)} ({missing} still missing chunks)")


def collect(out_dir):
    """Score finished MV parts, then concatenate runs/*.csv -> results.csv."""
    out = Path(out_dir)
    score(out)
    fs = sorted((out / "runs").glob("*.csv"))
    errs = sorted((out / "errors").glob("*.txt")) if (out / "errors").exists() else []
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    df.to_csv(out / "results.csv", index=False)
    print(f"{len(fs)} part results -> {out / 'results.csv'}; {len(errs)} task errors in {out / 'errors'}")
    return df


# ── LR-error rule (Ross 2026-12-09) ──────────────────────────────────────
# The overstatement-rate target (share of variants with more points than the
# truth) is too strict. Instead, match univariate ExCALIBR by the size of the
# LR error: per model, the most lenient q whose mean overstatement in
# continuous points (percentile_sim.lr_error_metrics) is about the
# univariate reference's on the same draws. MV parts are rescored from the
# stored per-bootstrap log LR+ (chunks/), at any q and with separate
# pathogenic / benign percentiles; univariate parts are refitted locally
# (seconds each) because their runs/ rows hold points only.

LR_GRID = tuple(2.5 * k for k in range(1, 21))  # 2.5, 5, ..., 50: fine enough that rounding down to the grid costs <= 2.5
# Univariate references refitted for the LR rule: the bundle's (gauss2: 2 Gaussian components, as the
# calibration-quality sims) and production's univariate default (skew3: 3 skew-normal components). The
# truths are skewed and can have 3 modes on one readout (SOS1 readout 2: gnomAD low tail, benign bulk,
# P/LP above), where gauss2 gives no evidence at all and so is no target.
LR_UV_MODELS = ("gauss2", "skew3")


def _lr_mv_rows(t, tr, z):
    data, Xe, cls = _eval(tr, t["rep"])
    lc = _lc(tr)
    true = truth_log_lr(tr, Xe)
    ref = P.points(true, true, lc)
    complete = ~np.isnan(Xe).any(axis=1)
    keep = monotone_ok(tr, Xe, cls)
    L = z["L"]
    arm, K = t["part"].rsplit("_K", 1)
    out = []
    for q in LR_GRID:
        lo, hi = np.nanpercentile(L, q, 0), np.nanpercentile(L, 100 - q, 0)
        e = P.reported_log_lr(lo, hi)
        est = P.points(lo, hi, lc)
        for k in data["eval"]:
            # all draws of the class, and split by missingness pattern (every readout measured vs some missing)
            # all draws of the class, split by missingness pattern (every readout measured vs some missing),
            # and without the draws where the truth violates monotonicity (monotone_ok)
            for tag, m in ((k, cls == k), (f"{k}|complete", (cls == k) & complete),
                           (f"{k}|partial", (cls == k) & ~complete), (f"{k}|monotone", (cls == k) & keep)):
                if m.any():
                    out.append(dict(method="mv", arm=arm, K=int(K), q=q, eval=tag, n_boot=len(L), n_eval=int(m.sum()),
                                    **P.evidence_metrics(est[m], ref[m]), **P.lr_error_metrics(e[m], true[m], lc)))
    return out


def _lr_uv_rows(out_dir, t, store=None):
    warnings.filterwarnings("ignore")
    tr = get_truth(str(out_dir), t["gene"], *t["truth"])
    data, _, _ = _eval(tr, t["rep"])
    j = int(t["part"].rsplit("_r", 1)[1])

    def marg(X1, dims):
        Xf = np.full((len(X1), tr["D"]), np.nan)
        Xf[:, dims] = X1
        return truth_log_lr(tr, Xf)

    return [r for m in LR_UV_MODELS for r in
            P.univariate_reference(data, cell_of(tr), t["B"], t["R"], _lc(tr), readouts=[j], truth=marg, lr=True,
                                   model=m, store=store)]


def _lr_tag(rows, t, tr):
    for r in rows:
        r.update(cell_id=tr["id"], gene=tr["gene"].upper(), rep=int(t["rep"]), truth_run=tr["run"],
                 truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"], D=tr["D"])
    return rows


def _lr_one(out_dir, t, files=None):
    out = Path(out_dir)
    tid = _part_id(t) if files else _task_id(t)
    f = out / "lr_runs" / f"{tid}.csv"
    if f.exists():
        return
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    tr = get_truth(str(out), t["gene"], *t["truth"])
    if files:
        zs = [dict(np.load(x)) for x in files]
        rows = _lr_mv_rows(t, tr, {k: np.concatenate([q[k] for q in zs]) for k in zs[0]})
    else:
        # per-variant reported / true log LR+ and points of every univariate readout fit, so later
        # metrics need no refit (lr_arrays/<task>.npz, keys "<uv_model>|<class>|<field>")
        store = []
        rows = _lr_uv_rows(out, t, store)
        (out / "lr_arrays").mkdir(exist_ok=True)
        arr = {f"{x['uv_model']}|{x['eval']}|{k}": v for x in store for k, v in x.items()
               if isinstance(v, np.ndarray)}
        ta = out / "lr_arrays" / f"{tid}.tmp.npz"
        np.savez_compressed(ta, **arr)
        os.replace(ta, out / "lr_arrays" / f"{tid}.npz")
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(_lr_tag(rows, t, tr)).to_csv(tmp, index=False)
    os.replace(tmp, f)


def lr_score(out_dir, workers=1, univariate=True):
    """LR-error rows for every complete MV part and (univariate=True) every
    univariate part, which refits each readout -> lr_results.csv (lr_runs/
    caches each part). With stored univariate arrays use univariate=False
    and lr_uv_recompute instead (no refit)."""
    from joblib import Parallel, delayed
    out = Path(out_dir)
    (out / "lr_runs").mkdir(exist_ok=True)
    tasks = json.loads((out / "tasks.json").read_text())
    parts, jobs = {}, []
    for t in tasks:
        if t.get("kind") == "mv":
            parts.setdefault(_part_id(t), []).append(t)
        elif univariate:
            jobs.append((t, None))
    missing = 0
    for pid, ts in sorted(parts.items()):
        files = [out / "chunks" / f"{_task_id(t)}.npz" for t in sorted(ts, key=lambda t: t["b0"])]
        if all(x.exists() for x in files):
            jobs.append((ts[0], files))
        else:
            missing += 1
    from analysis.bootstrap_design_sim import fitted_truth_sim as F
    Parallel(n_jobs=workers, verbose=5)(delayed(F._lr_one)(str(out), t, fl) for t, fl in jobs)
    df = pd.concat([pd.read_csv(f) for f in sorted((out / "lr_runs").glob("*.csv"))], ignore_index=True)
    df.to_csv(out / "lr_results.csv", index=False)
    print(f"{len(jobs)} parts scored ({missing} MV parts still missing chunks) -> {out / 'lr_results.csv'}")
    return df


# Conservatism measures for the q rule (Ross 2026-12-09: compare all three; no tolerance factor).
# Per side: (pathogenic column, benign column, both sides column) in lr_results.csv.
LR_MEASURES = {
    "share_pts": ("over_path", "over_ben", "over"),  # share overstated by >= 1 point
    "share_lr": ("lr_share_over_path", "lr_share_over_ben", "lr_share_over"),  # share overstated by any amount (coverage)
    "mean_lr": ("lr_over_path", "lr_over_ben", "lr_over"),  # mean overshoot, continuous points (= nats capped at log c)
}
# Uncapped nats (nats_* columns) are kept as a diagnostic only, not a selection measure (Ross 2026-12-10:
# they let tail differences such as log LR+ 1000 vs 1100 dominate, and beyond +-8 points the LR doesn't matter).
UNDER = {"path": "lr_under_path", "ben": "lr_under_ben", "both": "lr_under"}


def _crossing(qs, curve, target):
    """Monotone rule on the grid: the largest q whose curve value and every
    smaller q's are <= target (nan if q 2.5 already fails), and the linear
    crossing between it and the first failing q (the grid end if all pass)."""
    ok = curve <= target
    n_ok = int(np.argmin(ok)) if not ok.all() else len(ok)
    if n_ok == 0:
        return np.nan, np.nan
    qg = qs[n_ok - 1]
    if n_ok == len(ok):
        return qg, qg
    y0, y1 = curve[n_ok - 1], curve[n_ok]
    f = (target - y0) / (y1 - y0) if y1 > y0 else 0.0
    return qg, qs[n_ok - 1] + f * (qs[n_ok] - qs[n_ok - 1])


def _grid_floor(x):
    g = [q for q in LR_GRID if q <= x + 1e-9]
    return g[-1] if g else np.nan


def _band(est_llr, est_pts, lc):
    """The univariate continuous estimate made consistent with production's
    points: production assigns univariate points from its point ranges (the
    bootstrap curve thresholded on the score grid, then cleaned), which can
    differ from the raw curve (tails beyond the grid, removed ranges). Keep
    the points and take the continuous value only within that points band:
    [k, k+1) points for k > 0, (k-1, k] for k < 0, (-1, 1) for 0, and
    open-ended at +-8 (>= 8, <= -8; the capped metrics are unchanged, and a
    re-threshold at another log c keeps the LR beyond the cap). Returns log LR+."""
    e = 8 * np.asarray(est_llr, float) / lc
    k = np.asarray(est_pts, float)
    eps = 1e-6
    lo = np.where(k > 0, k, np.where(k < 0, k - 1 + eps, -1 + eps))
    hi = np.where(k > 0, k + 1 - eps, np.where(k < 0, k, 1 - eps))
    lo, hi = np.where(k == -8, -np.inf, np.where(k == 8, 8, lo)), np.where(k == 8, np.inf, np.where(k == -8, -8, hi))
    return np.clip(e, lo, hi) * lc / 8


def _band_one(out_dir, tid):
    """lr_uv_band's rows for one univariate task (module level, for joblib)."""
    out = Path(out_dir)
    t = {_task_id(x): x for x in json.loads((out / "tasks.json").read_text()) if x.get("kind") != "mv"}[tid]
    tr = get_truth(str(out), t["gene"], *t["truth"])
    lc = _lc(tr)
    z = np.load(out / "lr_arrays" / f"{tid}.npz")
    rows = []
    for key in z.files:
        m, cls, fld = key.split("|")
        if fld != "est_llr":
            continue
        e = _band(z[key], z[f"{m}|{cls}|est_pts"], lc)
        rows.append(dict(uv_model=m, eval=cls, gene=tr["gene"].upper(), rep=int(t["rep"]),
                         readout=int(t["part"].rsplit("_r", 1)[1]), truth_run=tr["run"],
                         truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"],
                         **P.lr_error_metrics(e, z[f"{m}|{cls}|true_llr"], lc)))
    return rows


def lr_uv_band(out_dir, workers=8):
    """Univariate LR rows recomputed from lr_arrays/ with the band estimate
    (_band) -> lr_uv_band.csv (same columns as the univariate rows of
    lr_results.csv; the points metrics are unchanged, the lr_* ones use the
    band). No refit."""
    from joblib import Parallel, delayed
    out = Path(out_dir)
    old = pd.read_csv(out / "lr_results.csv")
    old = old[old.method == "univariate"]

    ids = sorted(f.stem for f in (out / "lr_arrays").glob("*.npz") if not f.stem.endswith(".tmp"))
    from analysis.bootstrap_design_sim import fitted_truth_sim as F
    new = pd.DataFrame([r for rs in Parallel(n_jobs=workers)(delayed(F._band_one)(str(out), i) for i in ids)
                        for r in rs])
    k = ["uv_model", "eval", "gene", "rep", "readout", "truth_run", "truth_arm", "truth_K"]
    keep = old.drop(columns=[c for c in new.columns if c not in k and c in old.columns])
    df = keep.merge(new, on=k, how="inner", validate="one_to_one")
    df.to_csv(out / "lr_uv_band.csv", index=False)
    print(f"{len(df)} univariate rows ({len(old)} in lr_results) -> {out / 'lr_uv_band.csv'}")
    return df


def _recompute_one(out_dir, arrays_dir, tid, no_cal, how="raw"):
    """lr_uv_recompute's rows for one univariate task (module level, for joblib)."""
    out = Path(out_dir)
    t = {_task_id(x): x for x in json.loads((out / "tasks.json").read_text()) if x.get("kind") != "mv"}[tid]
    tr = get_truth(str(out), t["gene"], *t["truth"])
    lc = _lc(tr)
    lc0 = _lc({k: v for k, v in tr.items() if k != "prior_eval"})  # the prior the stored points were made at
    j = int(t["part"].rsplit("_r", 1)[1])
    z = np.load(Path(arrays_dir) / f"{tid}.npz")
    data, Xe, ecls = _eval(tr, t["rep"])
    # the univariate fit is scored against readout j's 1-D marginal truth, so monotonicity is judged there:
    # monotone_ok on the draws observed on j with every other readout marginalized out
    oj = ~np.isnan(Xe[:, j])
    Xj = np.full_like(Xe, np.nan)
    Xj[:, j] = Xe[:, j]
    keep_all = np.ones(len(Xe), bool)
    keep_all[oj] = monotone_ok(tr, Xj[oj], ecls[oj])
    rows = []
    for key in z.files:
        m, cls, fld = key.split("|")
        if fld != "est_llr":
            continue
        e, true = z[key].astype(float), z[f"{m}|{cls}|true_llr"].astype(float)
        keep = keep_all[ecls == cls][~np.isnan(data["eval"][cls][:, j])]  # the stored rows: class draws observed on j
        assert len(keep) == len(e)
        src = how
        if no_cal.get((m, tr["gene"].upper(), int(t["rep"]), j, tr["run"], ARM_OF[tr["arm"]], tr["K"]), False):
            e, src = np.zeros_like(e), "no_calibration"  # production gave this readout no calibration: no evidence
        elif how == "band" and lc0 > 0:
            e = _band(e, z[f"{m}|{cls}|est_pts"], lc0)
        elif how == "band":
            src = "raw"  # stored points made at a prior ~0 (log c 0) carry no information
        for tag, k in ((cls, np.ones(len(e), bool)), (f"{cls}|monotone", keep)):
            rows.append(dict(method="univariate", readout=j, eval=tag, uv_model=m, cell_id=tr["id"], uv_points=src,
                             gene=tr["gene"].upper(), rep=int(t["rep"]), truth_run=tr["run"],
                             truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"], D=tr["D"], log_c=lc,
                             prior_eval=tr.get("prior_eval", tr["prior"]), n_eval=int(k.sum()),
                             **P.evidence_metrics(P.points(e[k], e[k], lc), P.points(true[k], true[k], lc)),
                             **P.lr_error_metrics(e[k], true[k], lc)))
    return rows


def lr_uv_recompute(out_dir, arrays_dir, workers=8, how="raw", name=None):
    """Univariate LR rows recomputed from stored per-variant arrays at each
    truth's evaluation prior (prior_eval, truth_prior_median.json), with no
    refit (Ross 2026-12-10). The univariate log LR+ bounds are prior-free
    (density ratios); only the evidence scale log c depends on the prior.
    how="raw" (default, Ross 2026-12-10): the stored bound (per-variant
    5th / 95th percentile of the bootstrap log LR+, as the MV side) is
    thresholded directly, so univariate and MV are compared on the same raw
    percentile bounds; production's univariate point-range cleaning has no
    MV counterpart and is about smoothing, not bootstrap spread. how="band"
    (sensitivity): the bound is first clipped into the band of the
    production points stored with it (_band, at the prior the arrays were
    made at), carrying the cleaning over, then thresholded at the new log c
    (cleaning lengthens benign ranges: SOS1 standard benign overstatement
    13.0% with it vs 4.7% raw at the seed-0 prior).
    Readouts production left uncalibrated (no_calibration in
    <arrays_dir>/../lr_results.csv) stay at 0. Writes
    <out_dir>/lr_uv_recomputed[_band].csv with the columns lr_analyze reads."""
    from joblib import Parallel, delayed
    out, ad = Path(out_dir), Path(arrays_dir)
    old = pd.read_csv(ad.parent / "lr_results.csv")
    old = old[old.method == "univariate"]
    no_cal = {(m, g, int(r), int(j), tr_, a, int(k)): bool(v) for m, g, r, j, tr_, a, k, v in
              old.groupby(["uv_model", "gene", "rep", "readout", "truth_run", "truth_arm", "truth_K"])
              ["no_calibration"].all().reset_index().itertuples(index=False)}
    ids = sorted(f.stem for f in ad.glob("*.npz") if not f.stem.endswith(".tmp"))
    from analysis.bootstrap_design_sim import fitted_truth_sim as F
    df = pd.DataFrame([r for rs in Parallel(n_jobs=workers)(delayed(F._recompute_one)(str(out), str(ad), i, no_cal, how)
                                                              for i in ids) for r in rs])
    name = name or ("lr_uv_recomputed.csv" if how == "raw" else f"lr_uv_recomputed_{how}.csv")
    df.to_csv(out / name, index=False)
    print(f"{len(df)} univariate rows from {len(ids)} tasks (no calibration: {sum(no_cal.values())}) -> {out / name}")
    return df


def _lr_qrows(mvr, uvr, keys, met, qs, rng, n_boot, tol, how):
    """lr_analyze's q rows for one univariate combination (how)."""
    rows = []
    for g, d in mvr.groupby(keys + ["arm", "K", "eval"]):
        r0 = dict(zip(keys + ["arm", "K", "eval"], g))
        # complete / partial compare with the class's target; |monotone with the univariate |monotone target
        base = r0["eval"] if r0["eval"].endswith("|monotone") else r0["eval"].split("|")[0]
        u = uvr.merge(pd.DataFrame([dict(r0, eval=base)])[keys + ["eval"]], on=keys + ["eval"])
        reps = sorted(set(d.rep) & set(u.rep))
        if not reps:
            continue
        piv = {c: d.pivot_table(index="rep", columns="q", values=c).reindex(index=reps, columns=qs).to_numpy()
               for c in met}
        uvv = {c: u.set_index("rep").reindex(reps)[f"uv_{c}"].to_numpy() for c in met}
        boots = rng.integers(0, len(reps), size=(n_boot, len(reps)))
        for meas, cols in LR_MEASURES.items():
            for side, col in zip(("path", "ben", "both"), cols):
                if col not in piv:
                    continue
                curve, target = np.nanmean(piv[col], 0), np.nanmean(uvv[col]) * (1 + tol)
                qg, qc = _crossing(qs, curve, target)
                bc = np.array([_crossing(qs, np.nanmean(piv[col][b], 0), np.nanmean(uvv[col][b]) * (1 + tol))[1]
                               for b in boots])
                lo_ci, hi_ci = (np.nanpercentile(bc, [2.5, 97.5]) if np.isfinite(bc).any() else (np.nan, np.nan))
                r = dict(r0, uv_weight=how, measure=meas, side=side, n_rep=len(reps), uv_value=target,
                         mv_at_q5=curve[qs == 5][0], qstar=qg, qstar_cont=qc, ci_lo=lo_ci, ci_hi=hi_ci,
                         qstar_lo=_grid_floor(lo_ci), share_boot_none=float(np.isnan(bc).mean()))
                ucol = UNDER[side]
                under = np.nanmean(piv[ucol], 0)
                mabs = np.nanmean(piv["lr_mean_abs"], 0)
                i = np.flatnonzero(qs == qg)
                r.update(under_at_qstar=under[i[0]] if len(i) else np.nan, under_at_q5=under[qs == 5][0],
                         uv_under=np.nanmean(uvv[ucol]), mean_abs_at_qstar=mabs[i[0]] if len(i) else np.nan,
                         mean_abs_at_q5=mabs[qs == 5][0], truth_mean_abs=np.nanmean(piv["lr_truth_mean_abs"]))
                rows.append(r)
    return rows


def _truth_info(out_dir):
    """Per truth (keys gene, truth_run, truth_arm, truth_K as in the rows):
    observed P/LP per readout (what each univariate fit sees after
    missingness) and whether the truth is usable: its log constant is > 0
    (MET tier1 standard K4 and MRAS tier3 standard K3 have priors ~1e-8, so
    every threshold collapses to 0)."""
    out = Path(out_dir)
    info = {}
    for t in json.loads((out / "tasks.json").read_text()):
        tr = get_truth(str(out), t["gene"], *t["truth"])
        k = (tr["gene"].upper(), tr["run"], ARM_OF[tr["arm"]], tr["K"])
        if k not in info:
            obs = (~np.isnan(tr["X"][tr["code"] == 0])).sum(axis=0)
            info[k] = dict(n_plp_obs=[int(x) for x in obs], usable=bool(_lc(tr) > 0))
    return info


def lr_analyze(out_dir, tol=0.0, eval_cls=("population|monotone", "population"), uv_model="skew3", n_boot=1000, seed=0,
               uv_file="lr_uv_recomputed.csv", min_plp=4, uv_weights=("flat", "plp")):
    """q per truth x MV model, eval class, conservatism measure (LR_MEASURES)
    and side (path, ben, both): the most lenient q on LR_GRID whose MV
    measure is at most the univariate one ((1 + tol) x, tol 0 by default)
    in the same simulation (monotone rule), its linear crossing, and a CI of
    the crossing from resampling replicates (MV and univariate together);
    qstar_lo = the grid value at or below the CI's lower end. Also the
    understatement and mean |points| at q*, and at q 5.
    Univariate target: each readout fit alone, scored against its own 1-D
    truth; only readouts with >= min_plp observed P/LP (after missingness;
    4 = the UV strata routing floor, Ross 2026-12-07); combined over readouts
    per replicate by a flat mean and by a mean weighted by observed P/LP
    (uv_weights; both reported, column uv_weight). Truths whose prior
    rounds to 0 are skipped (_truth_info). MV evals include <class>|complete and <class>|partial (all
    readouts measured vs some missing), compared with the class's target.
    Writes lr_qstar_<uv_model>.csv (long) and lr_curves_<uv_model>.csv to
    <out_dir>/analysis/; prints eval_cls. uv_file: univariate rows from
    <out_dir>/<uv_file> (lr_uv_recompute's raw bounds at the median prior
    by default; lr_uv_recomputed_band.csv with production's cleaning), replacing any univariate
    rows of lr_results.csv; None keeps lr_results.csv's."""
    out = Path(out_dir)
    df = pd.read_csv(out / "lr_results.csv")
    if uv_file:
        df = pd.concat([df[df.method != "univariate"], pd.read_csv(out / uv_file)], ignore_index=True)
    keys = ["gene", "truth_run", "truth_arm", "truth_K"]
    info = _truth_info(out)
    tkey = list(zip(df.gene, df.truth_run, df.truth_arm, df.truth_K))
    df = df[[info.get(k, {}).get("usable", False) for k in tkey]].copy()
    met = sorted({c for v in LR_MEASURES.values() for c in v} | set(UNDER.values()) | {"lr_mean_abs", "lr_truth_mean_abs"})
    met = [c for c in met if c in df.columns]
    u = df[(df.method == "univariate") & (df.uv_model == uv_model)].copy()
    u["n_plp_obs"] = [info[(g, r, a, k)]["n_plp_obs"][int(j)]
                      for g, r, a, k, j in zip(u.gene, u.truth_run, u.truth_arm, u.truth_K, u.readout)]
    n_dropped = int((u.n_plp_obs < min_plp).sum())
    u = u[u.n_plp_obs >= min_plp]

    def combine(d, how):
        w = d.n_plp_obs.to_numpy(float) if how == "plp" else np.ones(len(d))
        return pd.Series({f"uv_{c}": np.nansum(w * d[c].to_numpy()) / w[np.isfinite(d[c].to_numpy())].sum()
                          for c in met})

    mvr = df[df.method == "mv"].groupby(keys + ["arm", "K", "eval", "q", "rep"])[met].mean().reset_index()
    mvr["eval_base"] = np.where(mvr["eval"].str.endswith("|monotone"), mvr["eval"], mvr["eval"].str.split("|").str[0])
    rng = np.random.default_rng(seed)
    qs = np.asarray(LR_GRID, float)
    rows, curves = [], []
    for how in uv_weights:
        uvr = u.groupby(keys + ["eval", "rep"]).apply(combine, how).reset_index()
        cur = (mvr.groupby(keys + ["arm", "K", "eval", "eval_base", "q"])[met].mean().reset_index()
               .merge(uvr.groupby(keys + ["eval"]).mean(numeric_only=True).drop(columns="rep").reset_index()
                      .rename(columns={"eval": "eval_base"}), on=keys + ["eval_base"], how="left"))
        cur["uv_weight"] = how
        curves.append(cur)
        rows += _lr_qrows(mvr, uvr, keys, met, qs, rng, n_boot, tol, how)
    q = pd.DataFrame(rows)
    (out / "analysis").mkdir(exist_ok=True)
    q.to_csv(out / "analysis" / f"lr_qstar_{uv_model}.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "analysis" / f"lr_curves_{uv_model}.csv", index=False)
    print(f"univariate readouts dropped (< {min_plp} observed P/LP): {n_dropped} rows")
    if len(q):
        # main: population draws without truth monotonicity violations; sensitivity: all population draws
        # (Ross 2026-12-10). All eval subsets are in the csv either way.
        for ec in ([eval_cls] if isinstance(eval_cls, str) else list(eval_cls or [None])):
            show = q[q["eval"] == ec] if ec else q
            w = show.pivot_table(index=keys + ["arm", "K"], columns=["uv_weight", "side", "measure"], values="qstar",
                                 aggfunc="first")
            with pd.option_context("display.width", 300, "display.max_columns", 60):
                print(f"q* by univariate weighting x side x measure ({ec}; univariate {uv_model}, tol {tol})")
                print(w.to_string())
    return q


def truth_features(out_dir, diagnostics=None):
    """Candidate predictors of q per truth (plan Step 4: q formula), from the
    real rows and the truth -> <out_dir>/analysis/truth_features.csv:
      D, n_plp / n_ben (B/LB + synonymous) with any readout observed;
      n_plp_obs_min / _median: observed P/LP per readout (what each
        univariate fit sees);
      miss_share (all rows), miss_share_labelled (controls);
      eff_dim: participation ratio (sum lambda)^2 / sum lambda^2 of the
        readout correlation on complete rows (1 = one direction, D = independent);
      uv_auc_max / _mean: per-readout AUC of P/LP vs benign controls,
        folded to >= 0.5 (information per readout);
      truth_info_pop: mean |true points| of the truth's population draws
        (rep 0; how much evidence the truth holds), and its P/LP / B/LB
        versions; mono_violation_pop: share of population draws dropped by
        monotone_ok;
      plus auc_controls (joint cross-validated AUC, complete cases) and
      rep_gap from the real-data diagnostics csv (percentile_sim real-diagnose;
      gene-level), and info_gain = auc_controls - uv_auc_max."""
    from sklearn.metrics import roc_auc_score
    out = Path(out_dir)
    diagnostics = diagnostics or ("/data/ross/assay_calibration/labelseq/model_dev/percentile_sim_v2_120726/"
                                  "analysis/real_diagnostics.csv")
    seen, rows = set(), []
    for t in json.loads((out / "tasks.json").read_text()):
        key = (t["gene"], *t["truth"])
        if key in seen:
            continue
        seen.add(key)
        tr = get_truth(str(out), t["gene"], *t["truth"])
        X, code = tr["X"], tr["code"]
        obs = ~np.isnan(X)
        plp, ben = code == 0, (code == 1) | (code == 3)
        nobs = obs[plp].sum(axis=0)
        cc = obs.all(axis=1)
        lam = np.clip(np.linalg.eigvalsh(np.corrcoef(X[cc].T)), 0, None) if tr["D"] > 1 else np.ones(1)
        aucs = []
        for j in range(tr["D"]):
            m = obs[:, j] & (plp | ben)
            a = roc_auc_score(plp[m], X[m, j]) if plp[m].any() and ben[m].any() else np.nan
            aucs.append(max(a, 1 - a))
        data, Xe, cls = _eval(tr, 0)
        lc = _lc(tr)
        tp = np.abs(P.points(*(2 * [truth_log_lr(tr, Xe)]), lc))
        keep = monotone_ok(tr, Xe, cls)
        rows.append(dict(gene=tr["gene"].upper(), truth_run=tr["run"], truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"],
                         D=tr["D"], n_plp=int((plp & obs.any(axis=1)).sum()), n_ben=int((ben & obs.any(axis=1)).sum()),
                         n_plp_obs_min=int(nobs.min()), n_plp_obs_median=float(np.median(nobs)),
                         miss_share=float(1 - obs.mean()), miss_share_labelled=float(1 - obs[plp | ben].mean()),
                         eff_dim=float(lam.sum() ** 2 / (lam ** 2).sum()), uv_auc_max=float(np.nanmax(aucs)),
                         uv_auc_mean=float(np.nanmean(aucs)),
                         truth_info_pop=float(tp[cls == "population"].mean()),
                         truth_info_plp=float(tp[cls == "P/LP"].mean()), truth_info_blb=float(tp[cls == "B/LB"].mean()),
                         mono_violation_pop=float(1 - keep[cls == "population"].mean()),
                         prior_eval=tr.get("prior_eval", tr["prior"])))
    df = pd.DataFrame(rows)
    if Path(diagnostics).exists():
        dg = pd.read_csv(diagnostics)[["gene", "auc_controls", "rep_gap", "complete_share"]]
        df = df.merge(dg, on="gene", how="left")
        df["info_gain"] = df["auc_controls"] - df["uv_auc_max"]
    (out / "analysis").mkdir(exist_ok=True)
    df.to_csv(out / "analysis" / "truth_features.csv", index=False)
    return df


# ── selection design (opt-in, Ross 2026-12-12) ───────────────────────────
# Which held-out rows should choose the start (k-means / staged / tail), and
# all-assayed vs none, judged against the truth. Every fit setting below runs
# on the same simulated labelled data; EVERY restart is kept (not only the
# best) with its log LR+ on the eval draws, its prior, and its held-out log
# density summed per sample, so any selection rule (fixed start, best-of-starts,
# all-assayed or not; by all held-out rows, labelled rows only, or samples
# weighted equally) can be applied afterwards without refitting.
# Pools: "model" draws the unlabelled rows from the truth (as `make`: no shift,
# the pool is a mixture of the truth's components by construction); "real"
# keeps the real unlabelled rows' real scores (the real data's shift, e.g. the
# nonsense / indel cluster). Labelled, population, synonymous and eval draws
# are identical across pools (same generator, pool rows replaced afterwards).
# Settings mirror hpc/build_v2_bundles LABELSEQ_ARMS (start x fit grid).
SEL_SETTINGS = {
    "none_km": dict(),
    "none_st": dict(init_strategy="staged", staged_estep=True),
    "aa_km": dict(component_pool="all_assayed", pool_fit="standard"),
    "aa_st": dict(component_pool="all_assayed", pool_fit="standard", init_strategy="staged", staged_estep=True),
    "aa_tl": dict(component_pool="all_assayed", pool_fit="standard", init_strategy="staged", staged_estep=True,
                  staged_source="tail"),
}
SEL_POOLS = ("model", "real")
SEL_GRID_ARM = {"none_km": "kmeans_standard", "none_st": "staged_standard_e", "aa_km": "kmeans_standard_allassayed",
                "aa_st": "standard_allassayed_e", "aa_tl": "standard_allassayed_tail"}
SEL_GRID = Path("/data/ross/assay_calibration/labelseq/model_dev/start_grid_121026")  # cost estimates only
SEL_NAMES = P.NAMES + ["all_assayed"]


def sel_part(setting, pool, K):
    return f"{setting}-{pool}_K{K}" if setting.startswith("aa") else f"{setting}_K{K}"


def sel_parse(part):
    s, K = part.rsplit("_K", 1)
    setting, pool = (s.split("-") + ["model"])[:2]
    return setting, pool, int(K)


def sel_data(t, rep, pool):
    """make_data, with the unlabelled rows' real scores when pool == "real"."""
    data = make_data(t, rep)
    if pool == "real":
        u = t["code"] == 4
        data["X"] = data["X"].copy()
        data["X"][u] = t["X"][u]
    return data


def _sample_ll(params, W, Xv, Sv):
    """Held-out log density per sample column (each row under its own
    sample's weights): sums, medians, row counts, and the median over the
    P/LP + B/LB rows pooled (columns 0 and 1)."""
    tot, med, n = np.zeros(Sv.shape[1]), np.full(Sv.shape[1], np.nan), Sv.sum(axis=0).astype(int)
    lab = []
    for s in range(Sv.shape[1]):
        m = Sv[:, s]
        if m.any():
            v = P._log_mix(params, W[s], Xv[m])
            tot[s], med[s] = float(v.sum()), float(np.median(v))
            if s < 2:
                lab.append(v)
    return tot, med, n, (float(np.median(np.concatenate(lab))) if lab else np.nan)


def run_sel_chunk(t, rep, part, b0, b1):
    """Bootstraps b0..b1-1 of one selection-design part: per bootstrap and
    restart, log LR+ on the eval draws (float32), the production prior, the
    stored all-rows val_ll, held-out log density summed per sample (columns
    SEL_NAMES; NaN where the fit has no such sample) with counts, and the
    mean truth-eval log density of the P/LP and B/LB eval draws under the
    fit's P/LP and benign mixtures (an oracle diagnostic, not a criterion)."""
    from src.assay_calibration.fit_utils.fit import Fit
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    warnings.filterwarnings("ignore")
    setting, pool, K = sel_parse(part)
    data = sel_data(t, rep, pool)
    Xe = np.vstack(list(data["eval"].values()))
    ecls = np.concatenate([np.full(len(v), k) for k, v in data["eval"].items()])
    ms = P.build_ms(data, "staged" if setting.startswith("aa") else "standard")
    kw = dict(SEL_SETTINGS[setting])
    sp = P.share_proportions(ms, P.TAU)
    if sp is not None:
        kw.update(sample_proportions=sp, anchor_weight_scale=True)
    kw.setdefault("init_strategy", "kmeans")
    names = ms.sample_names
    col = {nm: names.index(nm) for nm in SEL_NAMES if nm in names}
    Xg = ms.scores[ms.sample_assignments[:, col[P.NAMES[2]]]]
    nb, R, S = b1 - b0, P.N_FITS, len(SEL_NAMES)
    L = np.full((nb, R, len(Xe)), np.nan, np.float32)
    prior, val_all, sec = np.full((nb, R), np.nan), np.full((nb, R), np.nan), np.zeros((nb, R))
    ll_sum, ll_med, ll_n = np.full((nb, R, S), np.nan), np.full((nb, R, S), np.nan), np.zeros((nb, R, S), int)
    ll_labmed = np.full((nb, R), np.nan)
    oracle = np.full((nb, R, 2), np.nan)
    plp_ben = np.full((nb, R), np.nan)
    for i, b in enumerate(range(b0, b1)):
        jobs = Fit(ms).generate_fit_jobs([K], bootstrap_seed=b, master_seed=0, num_fits=R, latent_q=2,
                                         check_monotonic=False, min_overlap_rows=1, verbose_overlap=False,
                                         em_accelerator="squarem", **kw)
        for j, job in enumerate(jobs[:R]):
            ts = time.time()
            r = Fit.execute_fit_job(job)
            sec[i, j] = time.time() - ts
            if r is None or not np.isfinite(r.get("val_ll", -np.inf) if r.get("val_ll") is not None else -np.inf):
                continue
            val_all[i, j] = r["val_ll"]
            fit = MVCalibrationAnalysis._reconstitute_params(None, r["fit"])
            W = np.asarray(fit["weights"], float)
            wP, wB = P.class_weights(W)
            # held-out rows on the data scale (the job's observations are standardized per fit, so their
            # log densities differ by a Jacobian that depends on the fit's rows: not comparable between
            # all-assayed and none); equals the fitter's val_ll minus that Jacobian (checked, SOS1)
            vi, Sv = job.get("val_variant_indices"), job.get("val_sample_assignments")
            if vi is not None and Sv is not None and len(vi):
                tot, med, n, labmed = _sample_ll(fit["component_params"], W, ms.scores[np.asarray(vi, int)],
                                                 np.asarray(Sv, bool))
                for nm, c in col.items():
                    if c < len(tot):
                        k = SEL_NAMES.index(nm)
                        ll_sum[i, j, k], ll_med[i, j, k], ll_n[i, j, k] = tot[c], med[c], n[c]
                ll_labmed[i, j] = labmed
            L[i, j] = P._log_lr(fit["component_params"], wP, wB, Xe)
            oracle[i, j] = [P._log_mix(fit["component_params"], wP, Xe[ecls == "P/LP"]).mean(),
                            P._log_mix(fit["component_params"], wB, Xe[ecls == "B/LB"]).mean()]
            plp_ben[i, j] = wP[wB > wP].sum()
            try:
                prior[i, j] = P.production_prior(fit["component_params"], wP, wB, Xg)
            except Exception:
                pass
    return dict(boots=np.arange(b0, b1), L=L, prior=prior, val_all=val_all, ll_sum=ll_sum, ll_med=ll_med, ll_n=ll_n,
                ll_labmed=ll_labmed,
                oracle=oracle, plp_ben=plp_ben, seconds=sec, samples=np.array(SEL_NAMES))


@lru_cache(maxsize=None)
def _sel_grid_minutes():
    """{(gene, setting): median minutes per bootstrap (all restarts)} from the
    start x fit grid's restart stats (the real data's fits; the sim has the
    same rows)."""
    out = {}
    for s, arm in SEL_GRID_ARM.items():
        for f in (SEL_GRID / arm / "labelseq" / "tau_0.1").glob("*_labelseq_mv"):
            tot = [sum(x["fit_seconds"] or 0 for x in json.load(open(p)))
                   for p in f.glob("bootstrap_*_restart_stats.json")]
            if tot:
                out[(f.name.split("_")[0].upper(), s)] = float(np.median(tot)) / 60
    return out


SEL_K_RANGE = (3, 6)  # LABEL-seq K grid (hpc/build_v2_bundles.LABELSEQ_K)


def sel_ks(K, neighbour=False):
    """The truth's K, plus (neighbour) the next K up, or down at the top of SEL_K_RANGE
    (Ross 2026-12-12: test K choice by the same held-out criteria)."""
    if not neighbour:
        return [K]
    return [K, K + 1 if K < SEL_K_RANGE[1] else K - 1]


def sel_tasks_for(genes, reps, B, settings, pools, truths="tier1", neighbour_k=False):
    import sys
    sys.path.insert(0, str(REPO / "hpc"))
    from build_v2_bundles import LABELSEQ_TIERS_20261202 as T
    mins = _sel_grid_minutes()
    out = []
    for g in genes:
        tm = truth_models(g)[: (1 if truths == "tier1" else None)]
        k_grid = int(T[1][g.upper()][1])  # the start x fit grid ran each gene at its tier-1 K
        for tr in tm:
            for K in sel_ks(int(tr[2]), neighbour_k):
                for s in settings:
                    m = mins[(g.upper(), s)] * COST_SAFETY * K / k_grid  # EM cost ~ linear in K
                    per = int(max(1, min(B, CHUNK_HOURS * 60 // m)))
                    for pool in (pools if s.startswith("aa") else ["model"]):
                        part = sel_part(s, pool, K)
                        for r in range(reps):
                            for b0 in range(0, B, per):
                                b1 = min(B, b0 + per)
                                out.append(dict(kind="sel", gene=g.upper(), truth=list(tr), rep=r, B=B, part=part,
                                                b0=b0, b1=b1, est_minutes=round(m * (b1 - b0), 1)))
    return out


def make_sel(out_dir, genes, reps, B, settings=tuple(SEL_SETTINGS), pools=SEL_POOLS, truths="tier1",
             n_index=50, workers=16, neighbour_k=False):
    tasks = sel_tasks_for(genes, reps, B, settings, pools, truths, neighbour_k)
    hours = assign_indices(tasks, n_index, workers)
    out = Path(out_dir)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    export_truths(out, genes)
    (out / "tasks.json").write_text(json.dumps(tasks))
    tot = sum(t["est_minutes"] for t in tasks) / 60
    print(f"{len(tasks)} selection-design chunks ({len(genes)} genes, truths {truths}, {reps} reps, B {B}, "
          f"settings {list(settings)}, pools {list(pools)}, neighbour K {neighbour_k}) -> {out / 'tasks.json'}")
    print(f"estimated {tot:,.0f} CPU-h; {n_index} array indices x {workers} workers; longest slot {hours:.1f} h; "
          f"longest task {max(t['est_minutes'] for t in tasks) / 60:.1f} h")


SEL_CRITERIA = ("all", "lab", "labbal", "bal", "labmed")  # held-out rows that choose a restart / start / fit


def sel_criterion(z, crit):
    """(B, R) held-out score of every restart: "all" every held-out row (the
    fitter's val_ll, production's restart choice); "lab" P/LP + B/LB rows
    pooled; "labbal" the mean of the P/LP and B/LB means; "bal" the mean of
    the four standard samples' means (P/LP, B/LB, population, synonymous);
    "labmed" the median over the P/LP + B/LB rows."""
    if crit == "all":
        return z["val_all"]
    if crit == "labmed":  # robust to a few degenerate held-out rows (MV main 2026-12-12); not a proper score
        return z["ll_labmed"]
    S, n = z["ll_sum"], z["ll_n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S / n
        if crit == "lab":
            return (S[..., 0] + S[..., 1]) / (n[..., 0] + n[..., 1])
        if crit == "labbal":
            return np.nanmean(mean[..., :2], axis=-1)
        return np.nanmean(mean[..., :4], axis=-1)


def _sel_load(out, tasks):
    """{(truth id, rep): {part: combined z}} from complete parts' chunks."""
    groups = {}
    for t in tasks:
        groups.setdefault((truth_id(t["gene"], *t["truth"]), t["rep"]), {}).setdefault(t["part"], []).append(t)
    res = {}
    for key, parts in groups.items():
        zs = {}
        for part, ts in parts.items():
            fs = [out / "chunks" / f"{_task_id(t)}.npz" for t in sorted(ts, key=lambda t: t["b0"])]
            if not all(f.exists() for f in fs):
                continue
            cs = [dict(np.load(f)) for f in fs]
            zs[part] = {k: np.concatenate([c[k] for c in cs]) for k in cs[0] if k != "samples"}
        if zs:
            res[key] = (parts[next(iter(parts))][0], zs)
    return res


def sel_rules(zs):
    """{rule: (B, n_eval) log LR+} of every selection rule on one replicate.
    A rule picks, per bootstrap, one (part, restart) by a held-out criterion;
    bootstraps whose chosen fit has no prior in (0, 1) are dropped, as
    production. Rules:
      fixed|<part>|<crit>       one setting, restart by crit (crit "all" = production);
      starts|<family>_K<k>|<crit>  every restart of every start in the family (none, or aa-<pool>) at K k, by crit;
      starts|<family>_Kauto|<crit> the same over every fitted K too (automatic K choice; with neighbour K);
      aa?|<pool>_<K>|<crit>        per replicate: all-assayed (best of starts, <pool>) or none (best of
                                   starts), whichever has the higher mean held-out crit over bootstraps
                                   (labelled criteria only: "all" is not comparable across the two)."""
    def pick(parts, crit):
        B = min(len(zs[p]["boots"]) for p in parts)
        sc = np.concatenate([sel_criterion(zs[p], crit)[:B] for p in parts], axis=1)
        L = np.concatenate([zs[p]["L"][:B] for p in parts], axis=1)
        pr = np.concatenate([zs[p]["prior"][:B] for p in parts], axis=1)
        sc = np.where(np.isfinite(sc), sc, -np.inf)
        j = np.argmax(sc, axis=1)
        ok = np.isfinite(sc[np.arange(B), j]) & (pr[np.arange(B), j] > 0) & (pr[np.arange(B), j] < 1)
        return L[np.arange(B), j][ok].astype(float), sc[np.arange(B), j]
    out, fam = {}, {}
    for p in zs:
        setting, pool, K = sel_parse(p)
        f = "none" if setting.startswith("none") else f"aa-{pool}"
        fam.setdefault((f, f"K{K}"), []).append(p)
        fam.setdefault((f, "Kauto"), []).append(p)  # best over starts and K (automatic K choice)
        for c in SEL_CRITERIA:
            out[f"fixed|{p}|{c}"] = pick([p], c)[0]
    best = {}
    for (f, k), ps in fam.items():
        if k == "Kauto" and len({sel_parse(p)[2] for p in ps}) < 2:
            continue
        for c in SEL_CRITERIA:
            out[f"starts|{f}_{k}|{c}"], best[(f, k, c)] = pick(ps, c)
    for (f, k) in fam:
        if f == "none":
            continue
        for c in ("lab", "labbal", "bal", "labmed"):
            if ("none", k, c) in best and (f, k, c) in best:
                a, n = best[(f, k, c)], best[("none", k, c)]
                use = np.nanmean(np.where(np.isfinite(a), a, np.nan)) > np.nanmean(np.where(np.isfinite(n), n, np.nan))
                out[f"aa?|{f[3:]}_{k}|{c}"] = out[f"starts|{f}_{k}|{c}"] if use else out[f"starts|none_{k}|{c}"]
                out[f"aa?|{f[3:]}_{k}|{c}|chose"] = np.array([float(use)])
    return out


def _sel_score_one(out_dir, key, t, zs):
    warnings.filterwarnings("ignore")
    tr = get_truth(str(out_dir), t["gene"], *t["truth"])
    data, Xe, cls = _eval(tr, t["rep"])
    lc = _lc(tr)
    true = truth_log_lr(tr, Xe)
    ref = P.points(true, true, lc)
    keep = monotone_ok(tr, Xe, cls)
    rows = []
    for rule, L in sel_rules(zs).items():
        if rule.endswith("|chose"):
            rows.append(dict(rule=rule[:-6], chose_aa=float(L[0])))
            continue
        if not len(L):
            rows.append(dict(rule=rule, n_boot=0))
            continue
        for q in LR_GRID:
            lo, hi = np.nanpercentile(L, q, 0), np.nanpercentile(L, 100 - q, 0)
            e, est = P.reported_log_lr(lo, hi), P.points(lo, hi, lc)
            for k in data["eval"]:
                for tag, m in ((k, cls == k), (f"{k}|monotone", (cls == k) & keep)):
                    rows.append(dict(rule=rule, q=q, eval=tag, n_boot=len(L), n_eval=int(m.sum()),
                                     **P.evidence_metrics(est[m], ref[m]), **P.lr_error_metrics(e[m], true[m], lc)))
    for r in rows:
        r.update(cell_id=tr["id"], gene=tr["gene"].upper(), rep=int(t["rep"]), truth_run=tr["run"],
                 truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"], D=tr["D"])
    return rows


def sel_score(out_dir, workers=8):
    """Score every selection rule against the truth -> <out_dir>/sel_results.csv
    (rule, q, eval class, evidence_metrics + lr_error_metrics, per truth x
    rep; "chose_aa" rows record the all-assayed decision of the aa? rules),
    plus sel_restarts.csv: per part x bootstrap x restart, every criterion,
    the oracle eval log densities, prior and P/LP mass on benign components."""
    from joblib import Parallel, delayed
    out = Path(out_dir)
    tasks = json.loads((out / "tasks.json").read_text())
    loaded = _sel_load(out, tasks)
    rows = Parallel(n_jobs=workers, verbose=5)(delayed(_sel_score_one)(str(out), k, t, zs)
                                               for k, (t, zs) in loaded.items())
    pd.DataFrame([r for rs in rows for r in rs]).to_csv(out / "sel_results.csv", index=False)
    rr = []
    for (cid, rep), (t, zs) in loaded.items():
        for p, z in zs.items():
            crit = {c: sel_criterion(z, c) for c in SEL_CRITERIA}
            for i, b in enumerate(z["boots"]):
                for j in range(z["val_all"].shape[1]):
                    rr.append(dict(cell_id=cid, rep=rep, part=p, boot=int(b), restart=j,
                                   **{f"crit_{c}": float(crit[c][i, j]) for c in SEL_CRITERIA},
                                   oracle_plp=float(z["oracle"][i, j, 0]), oracle_blb=float(z["oracle"][i, j, 1]),
                                   prior=float(z["prior"][i, j]), plp_ben=float(z["plp_ben"][i, j]),
                                   seconds=float(z["seconds"][i, j])))
    pd.DataFrame(rr).to_csv(out / "sel_restarts.csv.gz", index=False)
    print(f"{len(loaded)} truth x rep groups -> {out / 'sel_results.csv'}, {out / 'sel_restarts.csv.gz'}")


def pilot(out_dir, genes, B=2, R=2, workers=1, restarts="production"):
    """Local code check and timing: one replicate, every part, B bootstraps."""
    make(out_dir, genes, 1, B, R, restarts, n_index=1, workers=workers)
    run(out_dir, 0, workers)
    return collect(out_dir)


def describe(genes):
    for g in genes:
        for tr in truth_models(g):
            t = load_truth(g, *tr)
            n = {c: int((t["code"] == c).sum()) for c in range(5)}
            print(f"{t['id']}: D {t['D']}, ClinVar {t['clinvar']}, prior {t['prior']:.3f}, rows "
                  f"P/LP {n[0]} B/LB {n[1]} pop {n[2]} syn {n[3]} unlabelled {n[4]}; unlabelled weights "
                  f"({t['unlabelled_source']}) {np.round(t['w_unlabelled'], 3).tolist()} vs P/LP {np.round(t['wP'], 3).tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("truths"); d.add_argument("--genes", nargs="+", default=["SOS1", "RET", "KRAS"])
    p = sp.add_parser("pilot"); p.add_argument("out_dir"); p.add_argument("--genes", nargs="+", required=True)
    p.add_argument("--B", type=int, default=2); p.add_argument("--R", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    m = sp.add_parser("make"); m.add_argument("out_dir"); m.add_argument("--genes", nargs="+", required=True)
    m.add_argument("--reps", type=int, default=5); m.add_argument("--B", type=int, default=50)
    m.add_argument("--R", type=int, default=4); m.add_argument("--n-index", type=int, default=50)
    m.add_argument("--workers", type=int, default=16)
    r = sp.add_parser("run"); r.add_argument("out_dir"); r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, default=None); r.add_argument("--workers", type=int, default=1)
    sc = sp.add_parser("score"); sc.add_argument("out_dir")
    c = sp.add_parser("collect"); c.add_argument("out_dir")
    ls = sp.add_parser("lr-score"); ls.add_argument("out_dir"); ls.add_argument("--workers", type=int, default=1)
    ls.add_argument("--mv-only", action="store_true")
    ur = sp.add_parser("lr-uv-recompute"); ur.add_argument("out_dir"); ur.add_argument("arrays_dir")
    ur.add_argument("--workers", type=int, default=8); ur.add_argument("--how", default="raw", choices=("raw", "band"))
    ms_ = sp.add_parser("make-sel"); ms_.add_argument("out_dir"); ms_.add_argument("--genes", nargs="+", required=True)
    ms_.add_argument("--reps", type=int, default=3); ms_.add_argument("--B", type=int, default=50)
    ms_.add_argument("--settings", nargs="+", default=list(SEL_SETTINGS)); ms_.add_argument("--pools", nargs="+", default=list(SEL_POOLS))
    ms_.add_argument("--truths", default="tier1", choices=("tier1", "both"))
    ms_.add_argument("--n-index", type=int, default=50); ms_.add_argument("--workers", type=int, default=16)
    ms_.add_argument("--neighbour-k", action="store_true")
    ss_ = sp.add_parser("score-sel"); ss_.add_argument("out_dir"); ss_.add_argument("--workers", type=int, default=8)
    tm = sp.add_parser("truth-priors"); tm.add_argument("out_dir")
    tf = sp.add_parser("truth-features"); tf.add_argument("out_dir")
    lb = sp.add_parser("lr-uv-band"); lb.add_argument("out_dir"); lb.add_argument("--workers", type=int, default=8)
    la = sp.add_parser("lr-analyze"); la.add_argument("out_dir"); la.add_argument("--tol", type=float, default=0.0)
    la.add_argument("--eval", nargs="+", default=["population|monotone", "population"]); la.add_argument("--uv-model", default="skew3")
    la.add_argument("--min-plp", type=int, default=4); la.add_argument("--uv-file", default="lr_uv_recomputed.csv")
    a = ap.parse_args()
    if a.cmd == "truths":
        describe(a.genes)
    elif a.cmd == "pilot":
        pilot(a.out_dir, a.genes, a.B, a.R, a.workers)
    elif a.cmd == "make":
        make(a.out_dir, a.genes, a.reps, a.B, a.R, n_index=a.n_index, workers=a.workers)
    elif a.cmd == "make-sel":
        make_sel(a.out_dir, a.genes, a.reps, a.B, a.settings, a.pools, a.truths, a.n_index, a.workers, a.neighbour_k)
    elif a.cmd == "score-sel":
        sel_score(a.out_dir, a.workers)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.workers, a.per_index)
    elif a.cmd == "score":
        score(a.out_dir)
    elif a.cmd == "lr-score":
        lr_score(a.out_dir, a.workers, univariate=not a.mv_only)
    elif a.cmd == "lr-uv-recompute":
        lr_uv_recompute(a.out_dir, a.arrays_dir, a.workers, a.how)
    elif a.cmd == "truth-priors":
        truth_median_priors(a.out_dir)
    elif a.cmd == "truth-features":
        print(truth_features(a.out_dir).round(3).to_string(index=False))
    elif a.cmd == "lr-uv-band":
        lr_uv_band(a.out_dir, a.workers)
    elif a.cmd == "lr-analyze":
        lr_analyze(a.out_dir, a.tol, a.eval, a.uv_model, min_plp=a.min_plp, uv_file=a.uv_file)
    else:
        collect(a.out_dir)

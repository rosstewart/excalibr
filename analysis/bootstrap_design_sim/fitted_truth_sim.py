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
    python -m analysis.bootstrap_design_sim.fitted_truth_sim run <out_dir> --index 0 --per-index 4 --workers 16
    python -m analysis.bootstrap_design_sim.fitted_truth_sim collect <out_dir>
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
                missfrac=float(np.isnan(t["X"]).mean()), gamma=np.nan, pi=t["prior"], plp_rep="none")


def run_truth(gene, truth, rep, B, R, part, restarts="production"):
    """One part of one replicate: an MV arm at its K ("<arm>_K<K>") or one
    readout's univariate reference ("univariate_r<j>")."""
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    warnings.filterwarnings("ignore")
    t0 = time.time()
    t = load_truth(gene, *truth)
    c = cell_of(t)
    data = make_data(t, rep)
    lc = float(np.log(get_tavtigian_constant(round(t["prior"], 4))))
    Xe = np.vstack(list(data["eval"].values()))
    cls = np.concatenate([np.full(len(v), k) for k, v in data["eval"].items()])
    out = []
    if part.startswith("univariate"):
        j = int(part.rsplit("_r", 1)[1])

        def marg(X1, dims):
            Xf = np.full((len(X1), t["D"]), np.nan)
            Xf[:, dims] = X1
            return truth_log_lr(t, Xf)

        out = P.univariate_reference(data, c, B, R, lc, readouts=[j], truth=marg)
    else:
        arm, K = part.rsplit("_K", 1)
        ref = P.points(*(2 * [truth_log_lr(t, Xe)]), lc)
        ts = time.time()
        L, info = P.mv_bootstrap_lr(P.build_ms(data, arm), arm, int(K), B, Xe, restarts)
        base = dict(method="mv", arm=arm, K=int(K), restarts=restarts, n_boot=len(L), **info,
                    fit_seconds=round(time.time() - ts, 1))
        if not len(L):
            out.append(dict(base, status="no fits"))
        else:
            spread = np.nanmedian(np.nanpercentile(L, 95, 0) - np.nanpercentile(L, 5, 0))
            for q in P.PCT_GRID:
                pts = P.points(np.nanpercentile(L, q, 0), np.nanpercentile(L, 100 - q, 0), lc)
                for k in data["eval"]:
                    m = cls == k
                    out.append(dict(base, eval=k, q=q, spread=float(spread), **P.evidence_metrics(pts[m], ref[m])))
    for r in out:
        r.update(cell_id=c["cell_id"], rep=int(rep), B=B, truth_run=t["run"], truth_arm=ARM_OF[t["arm"]],
                 truth_K=t["K"], truth_seed=t["seed"], clinvar=t["clinvar"], gene=gene.upper(),
                 **{k: c[k] for k in P.BASE if k in c}, seconds=round(time.time() - t0, 1))
    return out


# ── tasks ────────────────────────────────────────────────────────────────

def parts_for(gene):
    """Per truth: both arms, each at the K of that arm's truth, and one
    univariate part per readout."""
    tm = truth_models(gene)
    ks = {ARM_OF[a]: k for _, a, k in tm}
    D = load_truth(gene, *tm[0])["D"]
    return tm, [f"{a}_K{k}" for a, k in sorted(ks.items())] + [f"univariate_r{j}" for j in range(D)]


def tasks_for(genes, reps, B, R, restarts="production"):
    out = []
    for r in range(reps):
        for g in genes:
            tm, parts = parts_for(g)
            for tr in tm:
                for p in parts:
                    out.append(dict(gene=g.upper(), truth=list(tr), rep=r, B=B, R=R, part=p, restarts=restarts))
    return out


def _task_id(t):
    return f"{truth_id(t['gene'], *t['truth'])}__rep{t['rep']}__{t['part']}"


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    f = Path(out_dir) / "runs" / f"{_task_id(t)}.csv"
    if f.exists():
        return
    rows = run_truth(t["gene"], tuple(t["truth"]), t["rep"], t["B"], t["R"], t["part"], t.get("restarts", "production"))
    tmp = f.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, f)


def make(out_dir, genes, reps, B, R, restarts="production"):
    tasks = tasks_for(genes, reps, B, R, restarts)
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "tasks.json").write_text(json.dumps(tasks))
    print(f"{len(tasks)} tasks ({len(genes)} genes x 2 truths x {reps} reps) -> {out / 'tasks.json'}")


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    mine = tasks[index * per_index:(index + 1) * per_index]
    from analysis.bootstrap_design_sim import fitted_truth_sim as F  # not __main__: workers must import it
    Parallel(n_jobs=workers or 1, verbose=5)(delayed(F._run_one)(out_dir, t) for t in mine)


def collect(out_dir):
    return P.collect(out_dir)


def pilot(out_dir, genes, B=2, R=2, workers=1, restarts="production"):
    """Local code check and timing: one replicate, every part, B bootstraps."""
    make(out_dir, genes, 1, B, R, restarts)
    run(out_dir, 0, 10 ** 9, workers)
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
    m.add_argument("--R", type=int, default=4)
    r = sp.add_parser("run"); r.add_argument("out_dir"); r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True); r.add_argument("--workers", type=int, default=1)
    c = sp.add_parser("collect"); c.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "truths":
        describe(a.genes)
    elif a.cmd == "pilot":
        pilot(a.out_dir, a.genes, a.B, a.R, a.workers)
    elif a.cmd == "make":
        make(a.out_dir, a.genes, a.reps, a.B, a.R)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    else:
        collect(a.out_dir)

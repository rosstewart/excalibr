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
    python -m analysis.bootstrap_design_sim.fitted_truth_sim make <out_dir> --genes ... --truth-seeds all --B 50
        # one replicate per stored bootstrap fit of the truth model (Ross 2026-12-18): rep = truth seed,
        # so q* integrates the uncertainty of the truth instead of conditioning on seed 0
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
ARM_OF = {"kmeans_standard": "standard", "staged_allassayed": "staged",
          # MV all-assayed standard-pool fits (hpc/build_v2_bundles LABELSEQ_ARMS names; MV loader only)
          "kmeans_standard_allassayed": "aa_km", "standard_allassayed": "aa_st", "standard_allassayed_e": "aa_st_e",
          "standard_allassayed_tail": "aa_tl",
          # one-hot fit (no all-assayed sample) from a staged start (MV loader only)
          "staged_standard": "st", "staged_standard_e": "st_e"}
TIER_RUN = {1: "tier1", 2: "tier2", 3: "tier3"}


# ── truths ───────────────────────────────────────────────────────────────

def truth_models(gene):
    """[(run, production arm, K)]: the tier-1 pick, then the first other-arm
    model of tiers 2-3. ExCALIBR-MV data sets ("<name>_mv"): the paper pick."""
    if is_mv(gene):
        tm = mv_truth_models(gene)
        return [(f"{r}+{x}", a, k) for r, a, k in tm for x in MV_SIM_STRESS] if MV_SIM_STRESS else tm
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
    base, st = split_run(run)
    if base == MV_RUN:
        t = load_truth_mv(gene, arm, K, seed)
        return with_stress(t, st) if st else t
    if st:
        raise NotImplementedError("stressed truths are MV only")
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
MV_NAME_ALIAS = {"P/LP": P_NAMES[0], "B/LB": P_NAMES[1], "gnomAD": "population"}


# ── ExCALIBR-MV truths (opt-in; Ross / MV main 2026-12-13) ───────────────
# A data set named "<dataset key>_mv" (e.g. F9_mv, BRCA2_predictors_mv, JAG1_combined_mv) instead of a
# LABEL-seq gene: its truth is the MV paper pick (mv_analysis.paper_models, merged root MV_FITS_DIR, seed 0),
# its rows the paper scoreset (mv_analysis.config.build_ms_for_gene_cluster: amino-acid rows, real
# missingness, the all_assayed sample for staged picks). One truth per data set (run MV_RUN); the MV part is
# the pick's own arm at its K. LABEL-seq paths are unchanged. Not supported: Gaussian screen picks
# (TP53_combined Gauss K8) and categorical readouts (TP53_combined KawOligo).
# The fit family (arm) is read from the stored seed fit, so all-assayed standard-pool picks
# (pool_fit "standard", k-means / staged / tail start) work too. MV_SIM_PICKS (opt-in): a JSON file
# {data set: {"source": <condition dir holding bootstrap_results.json.gz>, "config": "3c_unc"}}
# that replaces a data set's pick, for fits not (yet) in the merged root.
MV_RUN = "mvpick"
MV_FITS_DIR = Path(os.environ.get("MV_SIM_FITS_DIR", "/data/ross/assay_calibration/multivariate/paper_v2_models/final"))
MV_PICKS_OVERRIDE = os.environ.get("MV_SIM_PICKS") or None

# Stressed truths (opt-in; Ross 2026-12-19, sensitivity design): the pick's truth plus one generator the
# fitted model family cannot represent, run as its own truth "mvpick+<stress>" (its own truth id, rows,
# median prior entry and q*); the fit is still the pick's arm at its K. MV_SIM_STRESS="t10,warp0.5,..."
# at make time replaces each MV data set's plain truth by these. The truth's LR stays exact:
#   t<nu>       every component's Gaussian noise is multivariate t (x = mu + Delta |u| + L z / sqrt(g),
#               g ~ Gamma(nu/2, rate nu/2)); density by quadrature over g on a log grid (T_NODES);
#   warp<r>     each continuous readout compressed with slope r beyond its population 10th / 90th
#               percentile (assay floor / ceiling); LR(x) = LR(g^-1(x)), the Jacobian cancels;
#   ascmod, ascstrong  labelled P/LP and B/LB are the clearer variants: a P/LP draw is kept with
#               probability Phi((l - l_c) / (s sd)), l its complete-data true log LR+, l_c the c-quantile
#               and sd the sd of l over P/LP draws; B/LB mirrored (Phi((l_c' - l) / (s sd')), l_c' the
#               (1 - c)-quantile over B/LB draws). percentile_sim's asc_mod (c 0.5, s 1) and asc_strong
#               (c 0.7, s 0.25), here on both labelled classes;
#   noise<eps>  a share eps of the labelled P/LP rows are drawn from the B/LB mixture and vice versa.
# t and warp apply to every draw; asc and noise only to the labelled P/LP and B/LB rows, so the
# population, synonymous and unlabelled rows and the held-out eval draws keep the true classes.
STRESS = {"t10": dict(kind="t", nu=10.0), "t4": dict(kind="t", nu=4.0),
          "warp0.5": dict(kind="warp", r=0.5), "warp0.2": dict(kind="warp", r=0.2),
          "ascmod": dict(kind="asc", c=0.5, s=1.0), "ascstrong": dict(kind="asc", c=0.7, s=0.25),
          "noise0.05": dict(kind="noise", eps=0.05), "noise0.1": dict(kind="noise", eps=0.1)}
MV_SIM_STRESS = [x for x in os.environ.get("MV_SIM_STRESS", "").split(",") if x]
T_NODES = 121  # log-grid nodes over the t scale variable


def split_run(run):
    """'mvpick+t4' -> ('mvpick', 't4'); a run without a stress -> (run, '')."""
    base, _, st = str(run).partition("+")
    if st and st not in STRESS:
        raise ValueError(f"unknown stress {st!r} (known: {', '.join(STRESS)})")
    return base, st


def with_stress(t, st):
    """The plain truth t as stressed truth st: run / id renamed, generator settings in t["stress"]
    (warp knots and ascertainment thresholds fixed here from large draws of the plain truth)."""
    if t.get("cat_spec") is not None:
        raise NotImplementedError(f"{t['id']}: stressed truths with a categorical readout")
    cfg = dict(STRESS[st], name=st)
    run = f"{t['run']}+{st}"
    t = dict(t, run=run, id=truth_id(t["gene"], run, t["arm"], t["K"]))
    rng = np.random.default_rng(7)
    if cfg["kind"] == "warp":
        Xg = sample_mixture(rng, t["params"], t["w"]["population"], 20000)
        cfg["knots"] = [[float(np.percentile(Xg[:, j], 10)), float(np.percentile(Xg[:, j], 90))] for j in range(t["D"])]
    if cfg["kind"] == "asc":
        lP = truth_log_lr(t, sample_mixture(rng, t["params"], t["w"][P_NAMES[0]], 20000))
        lB = truth_log_lr(t, sample_mixture(rng, t["params"], t["w"][P_NAMES[1]], 20000))
        cfg.update(l_c=float(np.quantile(lP, cfg["c"])), sd=float(np.std(lP)),
                   l_cb=float(np.quantile(lB, 1 - cfg["c"])), sd_b=float(np.std(lB)))
    t["stress"] = cfg
    return t


def is_mv(gene):
    return str(gene).lower().endswith("_mv")


@lru_cache(maxsize=None)
def _mv_models():
    from mv_analysis import paper_models as PM
    return {k.lower(): v for k, v in PM.load_merged_models(MV_FITS_DIR).items()}


@lru_cache(maxsize=None)
def _mv_overrides():
    if not MV_PICKS_OVERRIDE:
        return {}
    return {k.lower(): v for k, v in json.loads(Path(MV_PICKS_OVERRIDE).read_text()).items()}


def _mv_record(ds):
    m = _mv_models().get(str(ds).lower())
    if m is None:
        raise KeyError(f"{ds}: not an MV paper data set in {MV_FITS_DIR}/paper_models.json")
    m = dict(m, fit_json=str(MV_FITS_DIR / "bootstrap_results.json.gz"), override=False)
    o = _mv_overrides().get(str(ds).lower())
    if o:
        m.update(source=str(o["source"]), config=str(o["config"]), K=int(str(o["config"]).split("c_")[0]),
                 fit_json=str(Path(o["source"]) / "bootstrap_results.json.gz"), override=True, gauss=False,
                 screen_arm=None, family="override", pick=f"override {o['config']} ({o['source']})")
    return m


@lru_cache(maxsize=None)
def _mv_results(path=None):
    return json.load(gzip.open(path or MV_FITS_DIR / "bootstrap_results.json.gz"))


def _mv_seed_fit(ds, seed=TRUTH_SEED):
    m = _mv_record(ds)
    return _mv_results(m["fit_json"])[m["dataset_key"]][str(seed)][m["config"]]["fit"]


def mv_arm(fit):
    """The production arm of a stored MV fit, from its own record: component
    pool, pool fit and start (staged_init: staged start; its estep_weights /
    source: --staged-estep / --staged-source tail)."""
    if fit.get("strata") or fit.get("strata_by"):
        raise NotImplementedError("strata fits are not supported by the MV loader")
    pool, si = fit.get("component_pool"), fit.get("staged_init")
    if pool in (None, "standard"):
        if not si:
            return "kmeans_standard"
        if si.get("source", "plp") != "plp":
            raise NotImplementedError(f"staged_source {si.get('source')!r} with the standard pool is not supported")
        return "staged_standard_e" if si.get("estep_weights") else "staged_standard"
    if pool != "all_assayed":
        raise NotImplementedError(f"component_pool {pool!r} not supported by the MV loader")
    if fit.get("pool_fit") != "standard":
        return "staged_allassayed"
    if not si:
        return "kmeans_standard_allassayed"
    if si.get("source", "plp") == "tail":
        return "standard_allassayed_tail"
    return "standard_allassayed_e" if si.get("estep_weights") else "standard_allassayed"


def mv_truth_models(ds):
    m = _mv_record(ds)
    if m.get("gauss") or m.get("screen_arm"):
        raise NotImplementedError(f"{ds}: screen-arm pick ({m['pick']}) not supported by the MV loader yet")
    arm = mv_arm(_mv_seed_fit(ds))
    if not m["override"]:  # the merged root's family label must agree with the stored fit
        want = {"standard": "kmeans_standard", "staged": "staged_allassayed"}.get(m["family"])
        if want is not None and want != arm:
            raise RuntimeError(f"{ds}: pick family {m['family']} but the stored fit is {arm}")
    return [(MV_RUN, arm, int(m["K"]))]


def _mv_config():
    """mv_analysis.config bound to the merged paper root (it reads MV_PAPER_FITS_DIR at import)."""
    os.environ.setdefault("MV_PAPER_FITS_DIR", str(MV_FITS_DIR))
    from mv_analysis import config as C
    if Path(C.PAPER_FITS_DIR) != MV_FITS_DIR:
        raise RuntimeError(f"mv_analysis.config is bound to {C.PAPER_FITS_DIR}, not {MV_FITS_DIR}: "
                           "set MV_PAPER_FITS_DIR before importing it")
    return C


@lru_cache(maxsize=None)
def _mv_ms(ds):
    m = _mv_record(ds)
    C = _mv_config()
    if not m["override"]:
        return C.build_ms_for_gene_cluster(m["gene_set"], m["gene"], m["cluster_idx"])
    # an overriding pick: the all_assayed extra sample iff its fit used the pool, dims from its own results
    # (build_ms_for_gene_cluster with these two fixed)
    extra = "all_assayed" if _mv_seed_fit(ds).get("component_pool") == "all_assayed" else None
    gk = m["gene"].lower() if m["gene_set"] == "labelseq" else m["gene"].upper()

    def _build():
        mm = C.build_multiscoresets_for_gene_set(m["gene_set"], genes=[m["gene"]], regularization_type=extra)
        return mm.get(gk) or mm.get(m["gene"]) or next(iter(mm.values()))

    return C.restrict_ms_to_stored_fit(_build(), m["gene"], m["gene_set"], m["cluster_idx"],
                                       results_json=m["fit_json"], rebuild=_build)


@lru_cache(maxsize=None)
def load_truth_mv(ds, arm, K, seed=TRUTH_SEED):
    """load_truth for an MV paper data set: the pick's stored fit at seed `seed`
    and the paper scoreset's rows (sample codes as percentile_sim.real_sample_codes)."""
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    m = _mv_record(ds)
    (run, a, k), = mv_truth_models(ds)
    if (arm, int(K)) != (a, k):
        raise ValueError(f"{ds}: truth {arm} K{K} is not the pick ({a} K{k})")
    raw = _mv_seed_fit(ds, seed)
    fit = MVCalibrationAnalysis._reconstitute_params(None, raw)
    W = np.asarray(fit["weights"], float)
    ms = _mv_ms(ds)
    # gene-set sample names (TP53, TSC2 data sets) -> the standard names; standard names are unchanged.
    # Extra labelled samples (TP53's RPV) keep their name: their rows get code 4 (unlabelled) and
    # their weight row is kept in t["w"] but not used.
    names = [MV_NAME_ALIAS.get(str(x), str(x)) for x in ms.sample_names]
    if len(names) != len(W):
        raise ValueError(f"{ds}: {len(W)} weight rows vs samples {names}")
    if any(len(c) != 3 for c in fit["component_params"]):
        raise NotImplementedError(f"{ds}: components are not (mu, Delta, Gamma)")
    # a categorical readout (TP53's KawOligo): params are categorical.MixtureParams (continuous
    # components + per-component level probabilities); sample_mixture and the densities handle both
    cat_spec = getattr(fit["component_params"], "cat_spec", None)
    X = np.asarray(ms.scores, float)
    sa = np.asarray(ms.sample_assignments, bool)
    code = P.real_sample_codes(sa, names)
    n = {c: int((code == c).sum()) for c in range(5)}
    w = dict(zip(names, W))
    wP = w["Pathogenic/Likely Pathogenic"]
    wB = (w["Benign/Likely Benign"] + w["Synonymous"]) / 2 if "Synonymous" in w else w["Benign/Likely Benign"]
    marker = (MV_FITS_DIR / "clinvar_release.txt").read_text().strip()
    t = dict(gene=str(ds).lower(), run=MV_RUN, arm=arm, K=int(K), seed=str(seed), clinvar=marker,
             params=fit["component_params"], w=w, wP=wP, wB=wB, X=X, code=code,
             dims=[str(x) for x in ms.dataset_names], D=X.shape[1], id=truth_id(ds, MV_RUN, arm, K),
             pop_rows=sa[:, names.index("population")], dataset_key=m["dataset_key"], gene_set=m["gene_set"],
             source=m["source"], config=m["config"], fit_json=m["fit_json"])
    if cat_spec is not None:
        t["cat_spec"] = cat_spec.to_dict()
    t["prior"] = truth_prior(t)
    if "all_assayed" in w and raw.get("pool_fit") == "standard":
        # standard-pool fit: the all_assayed weight row is the unlabelled rows' own mixture
        t["w_unlabelled"], t["unlabelled_source"] = w["all_assayed"] / np.sum(w["all_assayed"]), "pool (own row)"
    elif "all_assayed" in w:  # the fitted pool, labelled rows' share removed
        un = np.clip(len(X) * w["all_assayed"] - sum(n[c] * w[nm] for c, nm in enumerate(P_NAMES) if nm in w),
                     0, None)
        t["w_unlabelled"], t["unlabelled_source"] = un / un.sum(), "pool"
    else:
        t["w_unlabelled"], t["unlabelled_source"] = t["prior"] * wP + (1 - t["prior"]) * wB, "prior mix"
    return t


def sample_mixture(rng, params, w, n, nu=None):
    """n complete draws from the mixture with weights w over the CFUSN
    components params[k] = (mu, Delta, Gamma): x = mu + Delta |u| + L z.
    With a categorical block (categorical.MixtureParams) the continuous draw
    fills the continuous columns and each categorical column gets a level
    code drawn from the component's level probabilities (conditionally
    independent of the continuous part given the component, as fitted)."""
    spec = getattr(params, "cat_spec", None)
    if spec is not None:
        return _sample_mixture_cat(rng, params, w, n, spec)
    D = len(params[0][0])
    k = rng.choice(len(w), size=n, p=np.asarray(w) / np.sum(w))
    X = np.empty((n, D))
    for c in np.unique(k):
        i = np.flatnonzero(k == c)
        mu, De, Ga = (np.asarray(a, float) for a in params[c][:3])
        De = De.reshape(D, -1)
        u = np.abs(rng.standard_normal((len(i), De.shape[1])))
        z = rng.standard_normal((len(i), D)) @ np.linalg.cholesky(Ga + 1e-12 * np.eye(D)).T
        if nu:  # stressed truth t<nu>: multivariate-t noise (extra draws only then)
            z = z / np.sqrt(rng.gamma(nu / 2, 2 / nu, size=len(i)))[:, None]
        X[i] = mu + u @ De.T + z
    return X


def _warp(t, X, inverse=False):
    """Stressed truth warp<r>: each readout compressed with slope r beyond its knots (inverse: undo)."""
    st = t.get("stress") or {}
    if st.get("kind") != "warp":
        return X
    X = np.array(X, float, copy=True)
    r = st["r"] if not inverse else 1 / st["r"]
    for j, (lo, hi) in enumerate(st["knots"]):
        x = X[:, j]
        X[:, j] = np.where(x > hi, hi + r * (x - hi), np.where(x < lo, lo + r * (x - lo), x))
    return X


def _draw(rng, t, w, n):
    """n draws from the truth's mixture w with the stress's t / warp generator (plain: sample_mixture)."""
    st = t.get("stress") or {}
    X = sample_mixture(rng, t["params"], w, n, nu=st.get("nu") if st.get("kind") == "t" else None)
    return _warp(t, X)


def _draw_labelled(rng, t, c, n, wts):
    """Stressed truth asc* / noise*: n labelled rows of class c (0 P/LP, 1 B/LB)."""
    from scipy.stats import norm
    st = t["stress"]
    if st["kind"] == "noise":
        m = int(rng.binomial(n, st["eps"]))
        X = np.vstack([_draw(rng, t, wts[c], n - m), _draw(rng, t, wts[1 - c], m)])
        return X[rng.permutation(n)]
    out, got = [], 0
    for _ in range(1000):
        Xc = _draw(rng, t, wts[c], 4 * n)
        l = truth_log_lr(t, Xc)
        z = (l - st["l_c"]) / (st["s"] * st["sd"]) if c == 0 else (st["l_cb"] - l) / (st["s"] * st["sd_b"])
        keep = rng.random(len(Xc)) < norm.cdf(z)
        out.append(Xc[keep])
        got += int(keep.sum())
        if got >= n:
            return np.vstack(out)[:n]
    raise RuntimeError(f"{t['id']}: ascertainment acceptance too low")


def _log_mix_t(params, w, X, nu):
    """Log mixture density with multivariate-t noise: the CFUSN mixture with Gamma / g, averaged over
    g ~ Gamma(nu/2, rate nu/2) on a log grid (trapezoid in log g, weights normalised)."""
    from scipy.special import logsumexp
    from scipy.stats import gamma
    a = nu / 2
    lo, hi = gamma.ppf([1e-12, 1 - 1e-12], a, scale=1 / a)
    lg = np.linspace(np.log(lo), np.log(hi), T_NODES)
    lw = gamma.logpdf(np.exp(lg), a, scale=1 / a) + lg
    lw[[0, -1]] += np.log(0.5)
    lw -= logsumexp(lw)
    vals = []
    for g in np.exp(lg):
        pg = [tuple([c[0], c[1], np.asarray(c[2], float) / g] + list(c[3:])) for c in params]
        vals.append(P._log_mix(pg, w, X))
    return logsumexp(np.stack(vals) + lw[:, None], axis=0)


def _truth_log_mix(t, w, X):
    """The truth's log density of mixture w (stress-aware; plain truths: percentile_sim._log_mix)."""
    st = t.get("stress") or {}
    X = _warp(t, X, inverse=True)
    if st.get("kind") == "t":
        return _log_mix_t(t["params"], w, X, st["nu"])
    return P._log_mix(t["params"], w, X)


def _sample_mixture_cat(rng, params, w, n, spec):
    k = rng.choice(len(w), size=n, p=np.asarray(w) / np.sum(w))
    X = np.empty((n, len(spec.cont_positions) + len(spec.positions)))
    D = len(params[0][0])
    for c in np.unique(k):
        i = np.flatnonzero(k == c)
        mu, De, Ga = (np.asarray(a, float) for a in params[c][:3])
        De = De.reshape(D, -1)
        u = np.abs(rng.standard_normal((len(i), De.shape[1])))
        z = rng.standard_normal((len(i), D)) @ np.linalg.cholesky(Ga + 1e-12 * np.eye(D)).T
        X[np.ix_(i, spec.cont_positions)] = mu + u @ De.T + z
        for j, pos in enumerate(spec.positions):
            pr = np.asarray(params.cat_probs[j], float)[c]
            X[i, pos] = rng.choice(len(pr), size=len(i), p=pr / pr.sum())
    return X


def cont_cols(t):
    """The truth's continuous columns (all of them without a categorical readout)."""
    cat = set((t.get("cat_spec") or {}).get("positions", []))
    return [j for j in range(t["D"]) if j not in cat]


def truth_log_lr(t, X):
    """The truth's log LR+ on each row's observed readouts (rows all NaN: NaN)."""
    out = np.full(len(X), np.nan)
    ok = ~np.isnan(X).all(axis=1)
    if ok.any():
        out[ok] = (P._log_lr(t["params"], t["wP"], t["wB"], X[ok]) if not t.get("stress")
                   else _truth_log_mix(t, t["wP"], X[ok]) - _truth_log_mix(t, t["wB"], X[ok]))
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
    wts = {0: t["w"][P_NAMES[0]], 1: t["w"][P_NAMES[1]], 2: t["w"]["population"], 3: t["w"].get("Synonymous"),
           4: t["w_unlabelled"]}  # no synonymous sample (MV predictor models): no code-3 rows either
    lab_stress = (t.get("stress") or {}).get("kind") in ("asc", "noise")
    X = np.empty_like(Xr)
    for c in range(5):
        i = np.flatnonzero(code == c)
        if len(i):
            X[i] = _draw_labelled(rng, t, c, len(i), wts) if (lab_stress and c in (0, 1)) else _draw(rng, t, wts[c], len(i))
    X[np.isnan(Xr)] = np.nan
    ev = {}
    for cls, c in (("P/LP", 0), ("B/LB", 1), ("population", 2)):
        E = _draw(rng, t, wts[c], N_EVAL)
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
    lp, lb = _truth_log_mix(t, t["wP"], Xe), _truth_log_mix(t, t["wB"], Xe)
    uns = (lp < np.nanpercentile(lp[cls == "P/LP"], q_support)) & (lb < np.nanpercentile(lb[cls == "B/LB"], q_support))
    Xc = Xe[:, cont_cols(t)]  # categorical codes are nominal: no side
    mP, mB = np.nanmean(Xc[cls == "P/LP"], 0), np.nanmean(Xc[cls == "B/LB"], 0)
    side = np.nansum((Xc - (mP + mB) / 2) * (mP - mB) / np.nanstd(Xc[cls == "B/LB"], 0) ** 2, 1)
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
    if t.get("cat_spec"):  # fitted as production: the categorical readout modelled as nominal
        sp = t["cat_spec"]
        ms.categorical_dims = {int(p): list(lv) for p, lv in zip(sp["positions"], sp["level_names"])}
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
UVLR_MINUTES = 45.0  # a "uvlr" task (LR_UV_MODELS refits of one readout, B 50: 25-46 min in the 2026-12-19 pilot)


def parts_for(gene):
    """Per truth: both arms, each at the K of that arm's truth, and one
    univariate part per readout."""
    tm = truth_models(gene)
    ks = {ARM_OF[a]: k for _, a, k in tm}
    t0 = load_truth(gene, *tm[0])
    return tm, [f"{a}_K{k}" for a, k in sorted(ks.items())] + [f"univariate_r{j}" for j in cont_cols(t0)]


@lru_cache(maxsize=None)
def _restart_stats(run, arm):
    runs = json.loads(PICKS.read_text())["runs"]
    f = Path(runs[run]) / arm / "labelseq" / "tau_0.1" / "restart_stats.json.gz"
    return json.load(gzip.open(f)) if f.exists() else {}


def boot_minutes(gene, part):
    """Median production minutes per bootstrap (3 restarts) of the stored tier
    fit with this arm and K, from its restart_stats."""
    arm, K = part.rsplit("_K", 1)
    if is_mv(gene):
        m = _mv_record(gene)
        f = Path(m["source"]) / "restart_stats.json.gz"
        if not f.exists():
            # an assembled root (hpc/build_v2_bundles.assemble) keeps no restart_stats: use the
            # pick's original source run, recorded in <assembled root>/assembled_models.json
            for anc in Path(m["source"]).parents:
                am = anc / "assembled_models.json"
                if am.exists():
                    rec = next((v for v in json.loads(am.read_text()).values()
                                if v.get("dataset_key") == m["dataset_key"]), None)
                    if rec:
                        f = Path(rec["source"]) / "restart_stats.json.gz"
                    break
        st = json.load(gzip.open(f)).get(m["dataset_key"], {}) if f.exists() else {}
        tot = [sum(x["fit_seconds"] or 0 for x in v if x["label"] == f"{K}c_unc") for v in st.values()]
        tot = [x for x in tot if x > 0]
        if tot:
            return float(np.median(tot)) / 60
        raise RuntimeError(f"{gene} {part}: no stored restart_stats to estimate cost ({f})")
    prod = {v: k for k, v in ARM_OF.items()}[arm]
    for run in TIER_RUN.values():
        st = _restart_stats(run, prod).get(f"{gene.lower()}_labelseq_mv", {})
        tot = [sum(x["fit_seconds"] or 0 for x in v if x["label"] == f"{K}c_unc") for v in st.values()]
        tot = [x for x in tot if x > 0]
        if tot:
            return float(np.median(tot)) / 60
    raise RuntimeError(f"{gene} {part}: no stored restart_stats to estimate cost")


def tasks_for(genes, reps, B, R, restarts="production", truth_seeds=None, truth_seeds_by_gene=None, uv_kind="uv",
              kept_seeds=False):
    """truth_seeds (spec for truth_seeds_for): one replicate per stored seed of
    each truth model, rep = seed, task key truth_seed; else reps 0..reps-1 at
    TRUTH_SEED. truth_seeds_by_gene: {gene: spec} overriding truth_seeds per
    gene (e.g. fewer seeds for the costliest data sets). uv_kind "uvlr"
    (opt-in, 2026-12-20): the univariate parts are the LR-error reference
    (_lr_one on the cluster: lr_runs/ + lr_arrays/, what lr-analyze compares
    with) instead of percentile_sim's univariate rows. kept_seeds (opt-in, MV
    truths): skip the stored seeds production drops before applying the spec."""
    out = []
    by = {str(k).upper(): v for k, v in (truth_seeds_by_gene or {}).items()}
    for g in genes:
        tm, parts = parts_for(g)
        spec = by.get(g.upper(), truth_seeds)
        rs = {tuple(tr): (truth_seeds_for(g, tuple(tr), spec, kept=kept_seeds) if spec else list(range(reps)))
              for tr in tm}
        ts = (lambda r: {"truth_seed": int(r)}) if truth_seeds else (lambda r: {})
        for p in parts:
            if p.startswith("univariate"):
                continue
            m = boot_minutes(g, p) * COST_SAFETY
            per = int(max(1, min(B, CHUNK_HOURS * 60 // m)))
            for tr in tm:
                for r in rs[tuple(tr)]:
                    for b0 in range(0, B, per):
                        b1 = min(B, b0 + per)
                        out.append(dict(kind="mv", gene=g.upper(), truth=list(tr), rep=r, B=B, part=p, b0=b0, b1=b1,
                                        restarts=restarts, est_minutes=round(m * (b1 - b0), 1), **ts(r)))
        for tr in tm:
            for r in rs[tuple(tr)]:
                for p in parts:
                    if p.startswith("univariate"):
                        out.append(dict(kind=uv_kind, gene=g.upper(), truth=list(tr), rep=r, B=B, R=R, part=p,
                                        est_minutes=UVLR_MINUTES if uv_kind == "uvlr" else UV_MINUTES, **ts(r)))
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


def export_truths(out_dir, genes, tasks=None, pool_prior=None):
    """truths/<id>.pkl per truth model at TRUTH_SEED, plus truths/<id>__s<seed>.pkl
    for every other truth seed the tasks use. pool_prior="real" (opt-in, LABEL-seq
    truths): a truth without a fitted pool ("prior mix") draws its unlabelled rows at
    the seed's production prior on the real population rows (_real_row_priors)
    instead of its model-implied truth_prior, which can be ~0 where production's is
    not (MET tier-1 standard seeds 5 / 16: 1e-179 / 1e-81 vs 0.0016), leaving the
    all-assayed refits a pool with no P/LP."""
    import pickle
    d = Path(out_dir) / "truths"
    d.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for t in tasks or []:
        if "truth_seed" in t:
            seeds.setdefault((t["gene"], tuple(t["truth"])), set()).add(str(t["truth_seed"]))
    for g in genes:
        for tr in truth_models(g):
            for sd in sorted({TRUTH_SEED} | seeds.get((g.upper(), tuple(tr)), set()), key=int):
                t = load_truth(g, *tr, seed=sd)
                if pool_prior == "real" and t["unlabelled_source"] == "prior mix" and not is_mv(g):
                    pr = _real_row_priors(g, tuple(tr)).get(int(sd), np.nan)
                    if np.isfinite(pr):
                        t["pool_prior"] = float(np.clip(pr, 0.0, 1.0))
                        t["w_unlabelled"] = t["pool_prior"] * t["wP"] + (1 - t["pool_prior"]) * t["wB"]
                        t["unlabelled_source"] = "prior mix (real-row prior)"
                with open(truth_file(out_dir, t["id"], sd), "wb") as fh:
                    pickle.dump(t, fh)


def truth_file(out_dir, tid, seed=TRUTH_SEED):
    """truths/<id>.pkl for seed TRUTH_SEED (the original layout), truths/<id>__s<seed>.pkl otherwise."""
    return Path(out_dir) / "truths" / (f"{tid}.pkl" if str(seed) == TRUTH_SEED else f"{tid}__s{seed}.pkl")


def task_truth(out_dir, t):
    """The truth of task t: its truth model at t["truth_seed"] (default TRUTH_SEED)."""
    return get_truth(str(out_dir), t["gene"], *t["truth"], seed=str(t.get("truth_seed", TRUTH_SEED)))


def truth_seeds_for(gene, tr, spec, kept=False):
    """Stored bootstrap seeds of truth model tr = (run, arm, K) with a fit at its
    config, sorted; spec "all", an int N (the first N) or "a-b" (inclusive).
    kept (MV truths): only seeds production keeps (_mv_seed_priors)."""
    run, arm, K = tr
    if split_run(run)[0] == MV_RUN:
        m = _mv_record(gene)
        boots = _mv_results(m["fit_json"])[m["dataset_key"]]
        cfg = m["config"]
    else:
        runs = json.loads(PICKS.read_text())["runs"]
        cond = Path(runs[run]) / arm / "labelseq" / "tau_0.1"
        boots = json.load(gzip.open(cond / "bootstrap_results.json.gz"))[f"{gene.lower()}_labelseq_mv"]
        cfg = f"{K}c_unc"
    seeds = sorted(int(b) for b, c in boots.items() if (c or {}).get(cfg) is not None
                   and (c[cfg].get("fit") or c[cfg]).get("weights") is not None)
    if kept:
        if split_run(run)[0] != MV_RUN:
            raise NotImplementedError("kept seeds: MV truths only (LABEL-seq: _kept_truth_seeds)")
        sds, pri = _mv_seed_priors(load_truth(gene, run, arm, K))
        ok = {x for x, p_ in zip(sds, pri) if np.isfinite(p_) and 0.001 < p_ < 0.999}
        seeds = [x for x in seeds if x in ok]
    spec = str(spec)
    if spec == "all":
        return seeds
    if "-" in spec:
        a, b = map(int, spec.split("-"))
        return [x for x in seeds if a <= x <= b]
    return seeds[:int(spec)]


@lru_cache(maxsize=None)
def get_truth(out_dir, gene, run, arm, K, seed=TRUTH_SEED):
    """The truth from the bundle (truths/<id>.pkl), else from the fit run.
    With <out_dir>/truth_prior_median.json (truth_median_priors), attaches
    prior_eval = the truth model's production median prior, used for the
    evidence scale and the univariate prior only (Ross 2026-12-10: the prior
    is always the median, and the percentile rule is about the LR); the data
    generation (w_unlabelled) keeps the truth's own prior, as on the cluster."""
    import pickle
    f = truth_file(out_dir, truth_id(gene, run, arm, K), seed)
    if f.exists():
        with open(f, "rb") as fh:
            t = pickle.load(fh)
    else:
        t = load_truth(gene, run, arm, K, seed=str(seed))
    pm = Path(out_dir) / "truth_prior_median.json"
    if pm.exists():
        med = json.loads(pm.read_text()).get(t["id"])
        if med is not None:
            t = dict(t, prior_eval=float(med["median_prior"]))
    return t


def _mv_seed_priors(t0):
    """(seeds, production priors) of every stored bootstrap fit of an MV truth model, on the paper
    scoreset's population rows (production's estimator; NaN when it fails)."""
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    key = (t0.get("fit_json"), t0["dataset_key"], t0["config"])
    if key in _SEED_PRIORS:
        return _SEED_PRIORS[key]
    Xg, pri, sds = t0["X"][t0["pop_rows"]], [], []
    for s, e in _mv_results(t0.get("fit_json"))[t0["dataset_key"]].items():
        e = e.get(t0["config"])
        if not e or "fit" not in e:
            continue
        fit = MVCalibrationAnalysis._reconstitute_params(None, e["fit"])
        wP, wB = P.class_weights(np.asarray(fit["weights"], float), list(t0["w"]))
        try:
            p_ = P.production_prior(fit["component_params"], wP, wB, Xg)
        except Exception:
            p_ = np.nan
        pri.append(p_)
        sds.append(int(s))
    _SEED_PRIORS[key] = (sds, np.asarray(pri, float))
    return _SEED_PRIORS[key]


_SEED_PRIORS = {}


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
    base_res = {}
    for gene, run, arm, K in truths:
        t0 = load_truth(gene, run, arm, K)
        bid = truth_id(gene, split_run(run)[0], arm, K)
        if bid in base_res:  # a stressed truth: the plain truth model's fits, priors and dropped seeds
            res[t0["id"]] = dict(base_res[bid])
            print(t0["id"], "as", bid, flush=True)
            continue
        if split_run(run)[0] == MV_RUN:  # every stored bootstrap fit of the pick, on the paper scoreset's population rows
            sds, pri = _mv_seed_priors(t0)
            ok = np.isfinite(pri) & (pri > 0.001) & (pri < 0.999)
            # dropped_seeds: stored fits production drops (prior outside (0.001, 0.999) or not estimable);
            # lr_analyze leaves those truth seeds out of truth-seed runs (2026-12-19)
            res[t0["id"]] = dict(median_prior=float(np.median(pri[ok])), n_fits=int(ok.sum()),
                                 n_dropped=int((~ok).sum()), seed0_prior=float(t0["prior"]),
                                 dropped_seeds=sorted(int(x) for x, k in zip(sds, ok) if not k))
            base_res[bid] = res[t0["id"]]
            print(t0["id"], res[t0["id"]], flush=True)
            continue
        cond = Path(runs[run]) / arm / "labelseq" / "tau_0.1"
        if cond not in cache:
            cache.clear()
            cache[cond] = json.load(gzip.open(cond / "bootstrap_results.json.gz"))
        # every row of the population sample, labelled or not (production's prior rows; sample codes
        # assign gnomAD rows that are also P/LP or B/LB to the labelled class, e.g. 217 of RET's 731)
        m = np.load(MODELS / f"{gene.lower()}.npz", allow_pickle=True)
        Xg = np.asarray(m["X"], float)[m["sa"][:, [str(x) for x in m["sample_names"]].index("population")].astype(bool)]
        pri, sds = [], []
        for s, e in cache[cond][f"{gene.lower()}_labelseq_mv"].items():
            e = e.get(f"{K}c_unc")
            if not e or "fit" not in e:
                continue
            fit = MVCalibrationAnalysis._reconstitute_params(None, e["fit"])
            w = dict(zip(list(t0["w"]), np.asarray(fit["weights"], float)))
            try:
                p_ = P.production_prior(fit["component_params"], w["Pathogenic/Likely Pathogenic"],
                                        (w["Benign/Likely Benign"] + w["Synonymous"]) / 2, Xg)
            except Exception:
                p_ = np.nan
            pri.append(p_)
            sds.append(int(s))
        pri = np.asarray(pri, float)
        ok = np.isfinite(pri) & (pri > 0.001) & (pri < 0.999)
        res[t0["id"]] = dict(median_prior=float(np.median(pri[ok])), n_fits=int(ok.sum()), n_dropped=int((~ok).sum()),
                             seed0_prior=float(t0["prior"]),
                             dropped_seeds=sorted(int(x) for x, k in zip(sds, ok) if not k))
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
        if t.get("kind") == "uvlr":  # univariate LR reference (opt-in, make-sel --univariate): lr_runs + lr_arrays
            (out / "lr_runs").mkdir(exist_ok=True)
            _lr_one(out, t)
            return
        tr = task_truth(out, t)
        if t.get("kind") == "sel":  # selection design (opt-in): every restart kept
            ckpt = None
            if sel_parse(t["part"])[0] in SEL_GREEDY:  # long chunks: resume after a wall-limit kill
                (out / "ckpt").mkdir(exist_ok=True)
                ckpt = out / "ckpt" / f"{tid}.npz"
            z = run_sel_chunk(tr, t["rep"], t["part"], t["b0"], t["b1"], ckpt=ckpt)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez_compressed(tmp, **z)
            if ckpt is not None:
                os.replace(tmp, f)
                ckpt.unlink(missing_ok=True)
                return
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


def make(out_dir, genes, reps, B, R, restarts="production", n_index=50, workers=16, truth_seeds=None,
         truth_seeds_by_gene=None, uv_kind="uv", kept_seeds=False):
    if truth_seeds_by_gene and not truth_seeds:
        raise SystemExit("--truth-seeds-gene needs --truth-seeds (the spec for the other genes)")
    tasks = tasks_for(genes, reps, B, R, restarts, truth_seeds, truth_seeds_by_gene, uv_kind, kept_seeds)
    hours = assign_indices(tasks, n_index, workers)
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    export_truths(out, genes, tasks)
    if truth_seeds:
        reps = f"truth seeds {truth_seeds} ({len({(t['gene'], t['rep']) for t in tasks})} truth x seed)"
    (out / "tasks.json").write_text(json.dumps(tasks))
    if uv_kind == "uvlr" and not (out / "truth_prior_median.json").exists():
        # uvlr tasks score at the evaluation (median) prior on the cluster: the bundle carries it
        truth_median_priors(out)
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


def _require_median_prior(out_dir):
    """Truth-seed runs: each seed's own prior varies, so scoring must use the
    truth model's median prior (truth_prior_median.json, from truth-priors);
    refuse to score without it rather than silently use each seed's prior."""
    out = Path(out_dir)
    if (out / "truth_prior_median.json").exists() or not (out / "tasks.json").exists():
        return
    if any("truth_seed" in t for t in json.loads((out / "tasks.json").read_text())):
        raise SystemExit(f"{out}: truth-seed run without truth_prior_median.json; run truth-priors first")


def score(out_dir):
    """Combine each MV part's chunks (all present) into runs/<part id>.csv."""
    _require_median_prior(out_dir)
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
        tr = task_truth(out, t)
        rows = _score_mv(tr, t["rep"], t["B"], t["part"], z["L"], mv_info(z), t.get("restarts", "production"),
                         round(float(z["seconds"].sum()), 1), time.time())
        pd.DataFrame(rows).to_csv(f, index=False)
        done += 1
    print(f"MV parts scored: {done} of {len(parts)} ({missing} still missing chunks)")


def collect(out_dir):
    """Score finished MV parts, then concatenate runs/*.csv -> results.csv."""
    _require_median_prior(out_dir)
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
    tr = task_truth(out_dir, t)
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
    tr = task_truth(out, t)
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
    _require_median_prior(out_dir)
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
    "share_pts": ("over_path", "over_ben", "over"),  # share with more whole points than the truth (both floored)
    "share_pts1": ("lr_share_over1_path", "lr_share_over1_ben", "lr_share_over1"),  # >= 1 continuous point beyond the truth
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
    tr = task_truth(out, t)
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
    _require_median_prior(out_dir)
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
    tr = task_truth(out, t)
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
    _require_median_prior(out_dir)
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
        # rows, P/LP missingness and the evaluation prior are the same for every truth seed
        tr = get_truth(str(out), t["gene"], *t["truth"])
        k = (tr["gene"].upper(), tr["run"], ARM_OF[tr["arm"]], tr["K"])
        if k not in info:
            obs = (~np.isnan(tr["X"][tr["code"] == 0])).sum(axis=0)
            info[k] = dict(n_plp_obs=[int(x) for x in obs], usable=bool(_lc(tr) > 0))
    return info


def lr_analyze(out_dir, tol=0.0, eval_cls=("population|monotone", "population"), uv_model="skew3", n_boot=1000, seed=0,
               uv_file="lr_uv_recomputed.csv", min_plp=4, uv_weights=("flat", "plp"), drop_prod_seeds=True):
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
    rows of lr_results.csv; None keeps lr_results.csv's. drop_prod_seeds: in
    truth-seed runs, leave out the truth seeds whose fit production drops
    (prior outside (0.001, 0.999); truth_prior_median.json dropped_seeds)."""
    _require_median_prior(out_dir)  # _truth_info's 'usable' reads prior_eval (the median prior)
    out = Path(out_dir)
    df = pd.read_csv(out / "lr_results.csv")
    if uv_file:
        df = pd.concat([df[df.method != "univariate"], pd.read_csv(out / uv_file)], ignore_index=True)
    keys = ["gene", "truth_run", "truth_arm", "truth_K"]
    info = _truth_info(out)
    tkey = list(zip(df.gene, df.truth_run, df.truth_arm, df.truth_K))
    df = df[[info.get(k, {}).get("usable", False) for k in tkey]].copy()
    if drop_prod_seeds and any("truth_seed" in t for t in json.loads((out / "tasks.json").read_text())):
        # truth-seed run: leave out the truth seeds production drops (truth_prior_median.json dropped_seeds)
        pm = json.loads((out / "truth_prior_median.json").read_text())
        if any("dropped_seeds" not in v for v in pm.values()):
            raise SystemExit(f"{out}: truth_prior_median.json predates dropped_seeds; rerun truth-priors")
        tid = [f"{g.lower()}__{r}_{a}_K{k}" for g, r, a, k in zip(df.gene, df.truth_run, df.truth_arm, df.truth_K)]
        drop = np.array([int(sd) in set(pm.get(i, {}).get("dropped_seeds", [])) for i, sd in zip(tid, df.rep)])
        print(f"truth seeds production drops: {int(drop.sum())} rows of "
              f"{len({(i, sd) for i, sd, d in zip(tid, df.rep, drop) if d})} truth x seed left out")
        df = df[~drop].copy()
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
        tr = task_truth(out, t)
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
# opt-in pool label (not in SEL_POOLS, so default builds are unchanged): "realinc" = the "real" pool
# with the all_assayed count in the pathogenic-share reference (Ross 2026-12-17 τ-reference test);
# its rules form their own family (aa-realinc) beside aa-real.
SEL_TAU_POOL_INCLUDE = ("realinc",)
SEL_GRID_ARM = {"none_km": "kmeans_standard", "none_st": "staged_standard_e", "aa_km": "kmeans_standard_allassayed",
                "aa_st": "standard_allassayed_e", "aa_tl": "standard_allassayed_tail"}
SEL_GRID = Path("/data/ross/assay_calibration/labelseq/model_dev/start_grid_121026")  # cost estimates only
SEL_NAMES = P.NAMES + ["all_assayed"]
# Opt-in greedy-restart settings (Ross 2026-12-23: the q* sim matches the restarts production uses; the Dec run
# fits tier-1 models with full greedy restarts). <setting>g = <setting> with generate_fit_jobs(greedy_restarts=True)
# and the runner's sign-pattern search replayed in run_sel_chunk. Not in SEL_SETTINGS, so default builds are unchanged.
SEL_GREEDY = {"none_kmg": "none_km", "aa_kmg": "aa_km", "aa_stg": "aa_st", "aa_tlg": "aa_tl"}
# cost per bootstrap vs the 3-restart setting, by K: the all-seeds bundle's recorded seconds per restart (55,000
# bootstraps, 2026-12-26) with the q1 fit run 1 + K times and the q2 fit 1 + 2K times
SEL_GREEDY_COST = {3: 6.9, 4: 8.8, 5: 10.8, 6: 12.8}
SEL_CKPT_SECONDS = 120  # greedy chunks: least time between checkpoint writes


def sel_base(setting):
    """The 3-restart setting a (greedy) setting fits with."""
    return SEL_GREEDY.get(setting, setting)


def _greedy_R(K, q=2):
    """Restarts per bootstrap under greedy restarts (fit.generate_fit_jobs): the Gaussian, q1 and q2 seeds plus
    each sign-searching mode's slots, min(q_mode * K, n_patterns - 1) with n_patterns = min((2 ** q_mode) ** K, 100)."""
    return 3 + sum(min(qq * K, min((2 ** qq) ** K, 100) - 1) for qq in (1, q))


def sel_part(setting, pool, K):
    return f"{setting}-{pool}_K{K}" if setting.startswith("aa") else f"{setting}_K{K}"


def sel_parse(part):
    s, K = part.rsplit("_K", 1)
    setting, pool = (s.split("-") + ["model"])[:2]
    return setting, pool, int(K)


def sel_data(t, rep, pool):
    """make_data, with the unlabelled rows' real scores when pool == "real"."""
    data = make_data(t, rep)
    if pool in ("real",) + SEL_TAU_POOL_INCLUDE:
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


def run_sel_chunk(t, rep, part, b0, b1, ckpt=None):
    """Bootstraps b0..b1-1 of one selection-design part: per bootstrap and
    restart, log LR+ on the eval draws (float32), the production prior, the
    stored all-rows val_ll, held-out log density summed per sample (columns
    SEL_NAMES; NaN where the fit has no such sample) with counts, and the
    mean truth-eval log density of the P/LP and B/LB eval draws under the
    fit's P/LP and benign mixtures (an oracle diagnostic, not a criterion).
    Also the log LR+ of every simulated control (P/LP and B/LB training rows,
    in data order; ctrl_cls 0 / 1) per restart and whether it was out of bag,
    for selection rules on the dataset's own evidence (sel_mes_rules).
    ckpt (opt-in, greedy settings): a file holding the finished restarts, so a
    chunk killed at the wall limit resumes (the sign search is replayed from the
    stored val_ll, so it takes the same path); removed by the caller."""
    from src.assay_calibration.fit_utils.fit import Fit, next_greedy_lambda
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    warnings.filterwarnings("ignore")
    setting, pool, K = sel_parse(part)
    data = sel_data(t, rep, pool)
    Xe = np.vstack(list(data["eval"].values()))
    ecls = np.concatenate([np.full(len(v), k) for k, v in data["eval"].items()])
    ms = P.build_ms(data, "staged" if setting.startswith("aa") else "standard")
    greedy = setting in SEL_GREEDY
    kw = dict(SEL_SETTINGS[sel_base(setting)])
    gkw = {"greedy_restarts": True} if greedy else {}
    sp = P.share_proportions(ms, P.TAU, include_pool=pool in SEL_TAU_POOL_INCLUDE)
    if sp is not None:
        kw.update(sample_proportions=sp, anchor_weight_scale=True)
    kw.setdefault("init_strategy", "kmeans")
    names = ms.sample_names
    col = {nm: names.index(nm) for nm in SEL_NAMES if nm in names}
    Xg = ms.scores[ms.sample_assignments[:, col[P.NAMES[2]]]]
    nb, R, S = b1 - b0, (_greedy_R(K) if greedy else P.N_FITS), len(SEL_NAMES)
    # the simulated controls (P/LP, B/LB training rows): log LR+ per restart and their out-of-bag mask, for
    # selection rules on the dataset's own evidence (2:1 MES in-sample / OOB; Ross 2026-12-13)
    ctrl = np.flatnonzero(data["sample"] < 2)
    ctrl_ms = ctrl if setting.startswith("aa") else (np.cumsum(data["sample"] < 4) - 1)[ctrl]
    Xc = data["X"][ctrl]
    assert np.array_equal(np.isnan(ms.scores[ctrl_ms]), np.isnan(Xc)) and np.allclose(
        np.nan_to_num(ms.scores[ctrl_ms]), np.nan_to_num(Xc))
    Lc = np.full((nb, R, len(ctrl)), np.nan, np.float32)
    ctrl_oob = np.zeros((nb, R, len(ctrl)), bool)
    L = np.full((nb, R, len(Xe)), np.nan, np.float32)
    prior, val_all, sec = np.full((nb, R), np.nan), np.full((nb, R), np.nan), np.zeros((nb, R))
    ll_sum, ll_med, ll_n = np.full((nb, R, S), np.nan), np.full((nb, R, S), np.nan), np.zeros((nb, R, S), int)
    ll_labmed = np.full((nb, R), np.nan)
    oracle = np.full((nb, R, 2), np.nan)
    plp_ben = np.full((nb, R), np.nan)
    done, saved = np.zeros((nb, R), bool), [time.time()]
    state = dict(L=L, Lc=Lc, ctrl_oob=ctrl_oob, prior=prior, val_all=val_all, sec=sec, ll_sum=ll_sum, ll_med=ll_med,
                 ll_n=ll_n, ll_labmed=ll_labmed, oracle=oracle, plp_ben=plp_ben, done=done)
    if ckpt is not None and Path(ckpt).exists():
        try:
            with np.load(ckpt) as z:
                old = {k: z[k] for k in state}
        except Exception:  # unreadable: start again
            old = None
        if old is not None and all(old[k].shape == v.shape for k, v in state.items()):
            for k, v in state.items():
                v[...] = old[k]

    def _one(i, j, job):
        """_fit_one, skipping restarts the checkpoint holds and checkpointing the new ones."""
        if done[i, j]:
            return float(val_all[i, j]) if np.isfinite(val_all[i, j]) else -np.inf
        v = _fit_one(i, j, job)
        done[i, j] = True
        if ckpt is not None and time.time() - saved[0] >= SEL_CKPT_SECONDS:
            tmp = Path(ckpt).with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, **state)
            os.replace(tmp, ckpt)
            saved[0] = time.time()
        return v

    def _fit_one(i, j, job):
        """Run one restart and store it at [i, j]; returns its held-out val_ll (-inf if it failed)."""
        ts = time.time()
        r = Fit.execute_fit_job(job)
        sec[i, j] = time.time() - ts
        if r is None or not np.isfinite(r.get("val_ll", -np.inf) if r.get("val_ll") is not None else -np.inf):
            return -np.inf
        val_all[i, j] = r["val_ll"]
        fit = MVCalibrationAnalysis._reconstitute_params(None, r["fit"])
        W = np.asarray(fit["weights"], float)
        wP, wB = P.class_weights(W, ms.sample_names)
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
            ctrl_oob[i, j] = np.isin(ctrl_ms, np.asarray(vi, int))
        L[i, j] = P._log_lr(fit["component_params"], wP, wB, Xe)
        Lc[i, j] = P._log_lr(fit["component_params"], wP, wB, Xc)
        oracle[i, j] = [P._log_mix(fit["component_params"], wP, Xe[ecls == "P/LP"]).mean(),
                        P._log_mix(fit["component_params"], wB, Xe[ecls == "B/LB"]).mean()]
        plp_ben[i, j] = wP[wB > wP].sum()
        try:
            prior[i, j] = P.production_prior(fit["component_params"], wP, wB, Xg)
        except Exception:
            pass
        return float(r["val_ll"])

    for i, b in enumerate(range(b0, b1)):
        jobs = Fit(ms).generate_fit_jobs([K], bootstrap_seed=b, master_seed=0, num_fits=P.N_FITS, latent_q=2,
                                         check_monotonic=False, min_overlap_rows=1, verbose_overlap=False,
                                         em_accelerator="squarem", **gkw, **kw)
        if not greedy:
            for j, job in enumerate(jobs[:R]):
                _one(i, j, job)
            continue
        # greedy restarts (opt-in): hpc/run_array_task.GreedyUnit replayed sequentially. Each q1/q2 seed starts a
        # sign-pattern search: flip one more (component, direction) sign relative to the best pattern so far and
        # keep it only if held-out val_ll improves. Candidates take fit_idx from a per-mode block starting at 3
        # (in job order) and the runner's per-candidate fit_seed, so each fit is the runner's.
        j, blk = 0, 3
        for job in jobs:
            best, j = _one(i, j, job), j + 1
            gm = job.get("greedy_meta") or {}
            if not gm.get("n_slots"):
                continue
            cur, fidx = 0, blk
            blk += gm["n_slots"]
            for slot in range(gm["n_slots"]):
                cand = next_greedy_lambda(cur, slot, gm["n_patterns"])
                if cand is None:
                    continue
                jb = dict(job, fit_idx=fidx, kwargs=dict(job["kwargs"], lambdaIndex=cand))
                jb["kwargs"]["fit_seed"] = ((job["kwargs"].get("fit_seed") or 0) + fidx * 2654435761) % (2 ** 31 - 1)
                fidx += 1
                v, j = _one(i, j, jb), j + 1
                if v > best:
                    best, cur = v, cand
    return dict(boots=np.arange(b0, b1), L=L, prior=prior, val_all=val_all, ll_sum=ll_sum, ll_med=ll_med, ll_n=ll_n,
                ll_labmed=ll_labmed,
                oracle=oracle, plp_ben=plp_ben, seconds=sec, samples=np.array(SEL_NAMES),
                Lc=Lc, ctrl_oob=ctrl_oob, ctrl_cls=data["sample"][ctrl])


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


@lru_cache(maxsize=None)
def _real_row_priors(gene, tr):
    """{seed: production prior of the stored fit on the real population rows} for a
    LABEL-seq truth model tr = (run, arm, K), as truth_median_priors (NaN if not estimable)."""
    from src.assay_calibration.multivariate_analysis.mv_calibration import MVCalibrationAnalysis
    run, arm, K = tr
    cond = Path(json.loads(PICKS.read_text())["runs"][run]) / arm / "labelseq" / "tau_0.1"
    res = json.load(gzip.open(cond / "bootstrap_results.json.gz"))[f"{gene.lower()}_labelseq_mv"]
    m = np.load(MODELS / f"{gene.lower()}.npz", allow_pickle=True)
    Xg = np.asarray(m["X"], float)[m["sa"][:, [str(x) for x in m["sample_names"]].index("population")].astype(bool)]
    names = list(load_truth(gene, run, arm, K)["w"])
    out = {}
    for sd in truth_seeds_for(gene, tr, "all"):
        fit = MVCalibrationAnalysis._reconstitute_params(None, res[str(sd)][f"{K}c_unc"]["fit"])
        w = dict(zip(names, np.asarray(fit["weights"], float)))
        try:
            out[sd] = float(P.production_prior(fit["component_params"], w["Pathogenic/Likely Pathogenic"],
                                               (w["Benign/Likely Benign"] + w["Synonymous"]) / 2, Xg))
        except Exception:
            out[sd] = np.nan
    return out


@lru_cache(maxsize=None)
def _kept_truth_seeds(gene, tr, spec):
    """truth_seeds_for, without the seeds production drops (its prior on the real
    population rows outside (0.001, 0.999), as truth_median_priors): an int spec N
    gives the first N kept seeds, so every truth is a fit production uses (e.g. MET
    tier-1 standard K4 seeds 0 and 21). LABEL-seq truths only."""
    seeds = truth_seeds_for(gene, tr, "all")
    pri = _real_row_priors(gene, tr)
    n = int(spec) if str(spec).isdigit() else None
    keep = []
    for sd in seeds:
        pr = pri.get(sd, np.nan)
        if np.isfinite(pr) and 0.001 < pr < 0.999:
            keep.append(sd)
        if n is not None and len(keep) == n:
            break
    if n is None:
        allowed = set(truth_seeds_for(gene, tr, spec))
        keep = [x for x in keep if x in allowed]
    return keep


def sel_tasks_for(genes, reps, B, settings, pools, truths="tier1", neighbour_k=False, truth_seeds=None,
                  univariate=False, R_uv=4, own_family=False):
    """Selection-design chunks per truth x rep x part. truth_seeds (opt-in, spec as
    truth_seeds_for): one replicate per stored truth seed, rep = seed, task key
    truth_seed (as tasks_for), skipping seeds production drops (_kept_truth_seeds). univariate (opt-in): plus one "uvlr" task per truth x
    rep x readout, the LR-error univariate reference refit on the same simulated
    data (lr_runs/ + lr_arrays/, LR_UV_MODELS, R_uv restarts), so q* targets come
    from the same truths and seeds. own_family (opt-in): per truth only the settings of its own family
    (all-assayed settings for all-assayed truths, the others for standard truths)."""
    import sys
    sys.path.insert(0, str(REPO / "hpc"))
    from build_v2_bundles import LABELSEQ_TIERS_20261202 as T
    mins = _sel_grid_minutes()
    out = []
    for g in genes:
        tm = truth_models(g)[: (1 if truths == "tier1" else None)]
        k_grid = int(T[1][g.upper()][1])  # the start x fit grid ran each gene at its tier-1 K
        for tr in tm:
            rs = _kept_truth_seeds(g, tuple(tr), truth_seeds) if truth_seeds else list(range(reps))
            ts = (lambda r: {"truth_seed": int(r)}) if truth_seeds else (lambda r: {})
            for K in sel_ks(int(tr[2]), neighbour_k):
                for s in settings:
                    if own_family and s.startswith("aa") != ("allassayed" in tr[1]):
                        continue
                    m = mins[(g.upper(), sel_base(s))] * COST_SAFETY * K / k_grid  # EM cost ~ linear in K
                    m *= SEL_GREEDY_COST[K] if s in SEL_GREEDY else 1.0
                    per = int(max(1, min(B, CHUNK_HOURS * 60 // m)))
                    for pool in (pools if s.startswith("aa") else ["model"]):
                        part = sel_part(s, pool, K)
                        for r in rs:
                            for b0 in range(0, B, per):
                                b1 = min(B, b0 + per)
                                out.append(dict(kind="sel", gene=g.upper(), truth=list(tr), rep=r, B=B, part=part,
                                                b0=b0, b1=b1, est_minutes=round(m * (b1 - b0), 1), **ts(r)))
            if univariate:
                for j in cont_cols(load_truth(g, *tr)):
                    for r in rs:
                        out.append(dict(kind="uvlr", gene=g.upper(), truth=list(tr), rep=r, B=B, R=R_uv,
                                        part=f"univariate_r{j}", est_minutes=UVLR_MINUTES, **ts(r)))
    return out


def make_sel(out_dir, genes, reps, B, settings=tuple(SEL_SETTINGS), pools=SEL_POOLS, truths="tier1",
             n_index=50, workers=16, neighbour_k=False, truth_seeds=None, univariate=False, R_uv=4, pool_prior=None,
             own_family=False):
    tasks = sel_tasks_for(genes, reps, B, settings, pools, truths, neighbour_k, truth_seeds, univariate, R_uv,
                          own_family)
    hours = assign_indices(tasks, n_index, workers)
    out = Path(out_dir)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    export_truths(out, genes, tasks, pool_prior)
    if truth_seeds:
        reps = f"truth seeds {truth_seeds} ({len({(t['gene'], tuple(t['truth']), t['rep']) for t in tasks})} truth x seed)"
    (out / "tasks.json").write_text(json.dumps(tasks))
    tot = sum(t["est_minutes"] for t in tasks) / 60
    if univariate and not (out / "truth_prior_median.json").exists():
        # the uvlr tasks score at the evaluation prior on the cluster: the bundle must carry it (reads tasks.json)
        truth_median_priors(out)
    n_uv = sum(t["kind"] == "uvlr" for t in tasks)
    print(f"{len(tasks) - n_uv} selection-design chunks + {n_uv} univariate tasks ({len(genes)} genes, truths {truths}, {reps} reps, B {B}, "
          f"settings {list(settings)}, pools {list(pools)}, neighbour K {neighbour_k}) -> {out / 'tasks.json'}")
    print(f"estimated {tot:,.0f} CPU-h; {n_index} array indices x {workers} workers; longest slot {hours:.1f} h; "
          f"longest task {max(t['est_minutes'] for t in tasks) / 60:.1f} h")


# held-out rows that choose a restart / start / fit; SEL_CRITERIA (comma list) restricts a run to some of them
SEL_CRITERIA = tuple(os.environ.get("SEL_CRITERIA", "all,lab,labbal,bal,labmed,labtau,tau").split(","))
SEL_LAB_CRITERIA = tuple(c for c in SEL_CRITERIA if c != "all")  # comparable across all-assayed and none
SEL_CONST = ("samples", "ctrl_cls")  # per-part constants in the chunks (not concatenated over bootstraps)
SEL_MES_Q = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)  # q at which the dataset's own evidence is read (symmetric)
# univariate targets for the per-class unfloored q* (the fitted-truth sim's flat targets for the same truths;
# rng_for(truth id, rep) makes the selection sim's reps 0-2 the same datasets)
SEL_UV_CURVES = Path("/data/ross/assay_calibration/labelseq/model_dev/fitted_truth_sim_120726/analysis/lr_curves_skew3.csv")


def sel_tau_factor(zs):
    """The fit's pathogenic-share factor f = max(1, TAU * reference / P/LP)
    (percentile_sim.share_proportions: reference = B/LB + population +
    synonymous) for one replicate, from its held-out row counts pooled over
    every part, bootstrap and restart (held-out rows are a random share of
    each sample, so the ratio matches the full-data one closely)."""
    for z in zs.values():  # exact, from the dataset's counts (_sel_load)
        if "tau_f" in z:
            return float(z["tau_f"])
    n = sum(np.asarray(z["ll_n"], float).reshape(-1, np.shape(z["ll_n"])[-1]).sum(0)[:4] for z in zs.values())
    return float(max(1.0, P.TAU * n[1:4].sum() / n[0])) if n[0] > 0 else 1.0


def _sel_tau_exact(out, t):
    """The fit's pathogenic-share factor from the simulated dataset's own sample
    counts (the labelled samples do not depend on the pool), or None."""
    try:
        d = make_data(task_truth(out, t), t["rep"])
        ms = P.build_ms(d, "standard")
        sp = P.share_proportions(ms, P.TAU)
        n0 = np.asarray(ms.sample_assignments, bool)[~np.isnan(ms.scores).all(axis=1), 0].sum()
        return 1.0 if sp is None else float(sp[0] / n0)
    except Exception:
        return None


def sel_criterion(z, crit, f=1.0):
    """(B, R) held-out score of every restart: "all" every held-out row (the
    fitter's val_ll, production's restart choice); "lab" P/LP + B/LB rows
    pooled; "labbal" the mean of the P/LP and B/LB means; "bal" the mean of
    the four standard samples' means (P/LP, B/LB, population, synonymous);
    "labmed" the median over the P/LP + B/LB rows; "labtau" P/LP + B/LB rows
    with each P/LP row weighted by the fit's pathogenic-share factor f (as in
    the fit's M-step; Ross 2026-12-17); "tau" the same over the four standard
    samples (the fit's own objective on the data scale, so comparable across
    all-assayed and none, unlike "all")."""
    if crit == "all":
        return z["val_all"]
    if crit == "labmed":  # robust to a few degenerate held-out rows (MV main 2026-12-12); not a proper score
        return z["ll_labmed"]
    S, n = z["ll_sum"], z["ll_n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S / n
        if crit == "lab":
            return (S[..., 0] + S[..., 1]) / (n[..., 0] + n[..., 1])
        if crit == "labtau":
            return (f * S[..., 0] + S[..., 1]) / (f * n[..., 0] + n[..., 1])
        if crit == "tau":
            return (f * S[..., 0] + S[..., 1:4].sum(-1)) / (f * n[..., 0] + n[..., 1:4].sum(-1))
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
            # keys every chunk has: chunks run before 2026-12-13 lack the control evidence (Lc, ctrl_*), so a
            # part with any such chunk gets no MES rules rather than failing
            common = set.intersection(*(set(c) for c in cs))
            zs[part] = {k: np.concatenate([c[k] for c in cs]) for k in cs[0] if k in common and k not in SEL_CONST}
            zs[part].update({k: cs[0][k] for k in SEL_CONST if k in common})
        if zs:
            t0 = parts[next(iter(parts))][0]
            ft = _sel_tau_exact(out, t0)
            if ft is not None:
                for z in zs.values():
                    z["tau_f"] = ft
            res[key] = (t0, zs)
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
    ftau = sel_tau_factor(zs)

    def pick(parts, crit):
        B = min(len(zs[p]["boots"]) for p in parts)
        sc = np.concatenate([sel_criterion(zs[p], crit, ftau)[:B] for p in parts], axis=1)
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
    for (fm, k) in fam:
        if fm == "none":
            continue
        for c in SEL_LAB_CRITERIA:
            if ("none", k, c) in best and (fm, k, c) in best:
                a, n = best[(fm, k, c)], best[("none", k, c)]
                use = np.nanmean(np.where(np.isfinite(a), a, np.nan)) > np.nanmean(np.where(np.isfinite(n), n, np.nan))
                out[f"aa?|{fm[3:]}_{k}|{c}"] = out[f"starts|{fm}_{k}|{c}"] if use else out[f"starts|none_{k}|{c}"]
                out[f"aa?|{fm[3:]}_{k}|{c}|chose"] = np.array([float(use)])
    return out


def _prod_pick(z):
    """Per bootstrap the production restart (highest all-rows val_ll); bootstraps whose
    chosen fit has no prior in (0, 1) are dropped, as in sel_rules: (bootstrap, restart) indices."""
    sc = np.where(np.isfinite(z["val_all"]), z["val_all"], -np.inf)
    j = np.argmax(sc, axis=1)
    b = np.arange(len(j))
    ok = np.isfinite(sc[b, j]) & (z["prior"][b, j] > 0) & (z["prior"][b, j] < 1)
    return b[ok], j[ok]


def _pct(L, q):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return np.nanpercentile(L, q, axis=0)


def _ctrl_metrics(Lc, oob, ccls, qP, qB, lc, use_oob):
    """The dataset's own evidence on its simulated controls, as Ross reads the review
    pages: points from the qP-th / (100 - qB)-th percentile over bootstraps (out-of-bag
    bootstraps only when use_oob; no bound -> 0 points), P/LP MES = mean points (errors
    negative), B/LB MES = mean benign points, 2:1 MES = (2 P/LP + B/LB) / 3, FN, FP."""
    X = np.where(oob, Lc, np.nan) if use_oob else Lc
    pts = P.points(_pct(X, qP), _pct(X, 100 - qB), lc)
    p, b = pts[ccls == 0], pts[ccls == 1]
    mP, mB = (float(p.mean()) if len(p) else np.nan), (float((-b).mean()) if len(b) else np.nan)
    return dict(mesP=mP, mesB=mB, mes21=(2 * mP + mB) / 3, FN=int((p < 0).sum()), FP=int((b > 0).sum()))


def sel_mes_rules(zs, lc, part_q=None):
    """Dataset-level selection by the dataset's own evidence (Ross 2026-12-13): each
    part (setting x pool x K) with production restarts is one candidate; per scenario
    (the none settings + the all-assayed parts of one pool) pick
      max   the highest 2:1 MES on the simulated controls
      fn    the highest 2:1 MES among the candidates with the fewest FN
    reading the evidence in-sample (ins) or out of bag (oob) at
      q<q>    symmetric q (SEL_MES_Q)
      bestq   each candidate at its own best-2:1-MES q of SEL_MES_Q
      qstar   each candidate at its per-class unfloored q* per side (part_q, from
              the truth; see sel_score)
    Rule "mes|<scenario>|<ins|oob>|<q>|<max|fn>" -> (the chosen part's (B, n_eval)
    log LR+, the chosen part). Empty without stored control evidence (chunks
    from before 2026-12-13)."""
    if not all("Lc" in z for z in zs.values()):
        return {}, {}
    cand = {}
    for p, z in zs.items():
        b, j = _prod_pick(z)
        cand[p] = dict(L=z["L"][b, j].astype(float), Lc=z["Lc"][b, j].astype(float), oob=z["ctrl_oob"][b, j])
    ccls = next(iter(zs.values()))["ctrl_cls"]
    feats = {}
    for p, c in cand.items():
        for samp in ("ins", "oob"):
            fq = {q: _ctrl_metrics(c["Lc"], c["oob"], ccls, q, q, lc, samp == "oob") for q in SEL_MES_Q}
            for q, f in fq.items():
                feats[(p, samp, f"q{q}")] = f
            feats[(p, samp, "bestq")] = max(fq.values(), key=lambda f: -np.inf if not np.isfinite(f["mes21"]) else f["mes21"])
            if part_q is not None and p in part_q:
                feats[(p, samp, "qstar")] = _ctrl_metrics(c["Lc"], c["oob"], ccls, *part_q[p], lc, samp == "oob")
    scen = {}
    for p in cand:
        setting, pool, _ = sel_parse(p)
        for sc in SEL_POOLS:
            if setting.startswith("none") or pool == sc:
                scen.setdefault(sc, []).append(p)
    qlabs = [f"q{q}" for q in SEL_MES_Q] + ["bestq", "qstar"]
    rules, chosen = {}, {}
    for sc, ps in scen.items():
        if not any(sel_parse(p)[0].startswith("aa") for p in ps):
            continue  # no all-assayed part of this pool
        for samp in ("ins", "oob"):
            for ql in qlabs:
                rows = [(p, feats[(p, samp, ql)]) for p in ps if (p, samp, ql) in feats]
                if not rows:
                    continue
                for sel in ("max", "fn"):
                    rs = rows
                    if sel == "fn":
                        mn = min(f["FN"] for _, f in rows)
                        rs = [r for r in rows if r[1]["FN"] == mn]
                    p = max(rs, key=lambda r: -np.inf if not np.isfinite(r[1]["mes21"]) else r[1]["mes21"])[0]
                    name = f"mes|{sc}|{samp}|{ql}|{sel}"
                    rules[name], chosen[name] = cand[p]["L"], p
    return rules, chosen


def _sel_ctx(out_dir, t):
    tr = task_truth(out_dir, t)
    data, Xe, cls = _eval(tr, t["rep"])
    half_a = np.concatenate([np.arange(len(v)) % 2 == 0 for v in data["eval"].values()])
    return tr, data, Xe, cls, _lc(tr), truth_log_lr(tr, Xe), monotone_ok(tr, Xe, cls), half_a


def _truth_key(t):
    return (t["gene"].upper(), t["truth"][0], ARM_OF[t["truth"][1]], int(t["truth"][2]))


def _over1_counts(L, true, lc, masks):
    """(len(LR_GRID), len(masks), 3): draws overstated by >= 1 continuous point on the
    pathogenic side, on the benign side, and the number of draws, per q and mask
    (P.lr_error_metrics' lr_share_over1_path / _ben, as counts so replicates pool)."""
    out = np.zeros((len(LR_GRID), len(masks), 3))
    r = np.clip(8 * true / lc, -P.LR_CAP, P.LR_CAP)
    for i, q in enumerate(LR_GRID):
        e = np.clip(8 * P.reported_log_lr(_pct(L, q), _pct(L, 100 - q)) / lc, -P.LR_CAP, P.LR_CAP)
        op = np.where(e > 0, np.clip(e - np.maximum(r, 0), 0, None), 0.0)
        ob = np.where(e < 0, np.clip(np.minimum(r, 0) - e, 0, None), 0.0)
        for k, m in enumerate(masks):
            out[i, k] = [(op[m] >= 1).sum(), (ob[m] >= 1).sum(), m.sum()]
    return out


def _qstar(cnt, tgt):
    """Per-class unfloored q* per side (the q rule, Ross 2026-12-13): for each class
    (P/LP, B/LB draws) the largest q on the grid, scanning up from 5, whose share
    overstated by >= 1 point on that side stays <= univariate's on the same class;
    a class over its target at 5 gives 5; the side takes the smaller. -> (qP, qB)."""
    out = []
    for col, side in ((0, "path"), (1, "ben")):
        cands = []
        for k, c in enumerate(("P/LP", "B/LB")):
            sh = cnt[:, k, col] / np.maximum(cnt[:, k, 2], 1)
            t, q = tgt.get((c, side), np.nan), None
            for i, qq in enumerate(LR_GRID):
                if qq < 5:
                    continue
                if not sh[i] <= t + 1e-12:
                    break
                q = qq
            cands.append(5.0 if q is None else float(q))
        out.append(min(cands))
    return tuple(out)


def _uv_targets(path):
    """{(gene, run, arm, K): {(class, side): univariate share overstated by >= 1 point}}
    from the fitted-truth sim's curves (class|monotone draws, flat readout weights)."""
    c = pd.read_csv(path, usecols=["gene", "truth_run", "truth_arm", "truth_K", "eval", "uv_weight",
                                   "uv_lr_share_over1_path", "uv_lr_share_over1_ben"])
    c = c[(c.uv_weight == "flat") & c["eval"].isin(["P/LP|monotone", "B/LB|monotone"])]
    out = {}
    for (g, run, arm, K, ev), d in c.groupby(["gene", "truth_run", "truth_arm", "truth_K", "eval"]):
        o = out.setdefault((g, run, arm, int(K)), {})
        o[(ev.split("|")[0], "path")] = float(d.uv_lr_share_over1_path.iloc[0])
        o[(ev.split("|")[0], "ben")] = float(d.uv_lr_share_over1_ben.iloc[0])
    return out


def _sel_counts(out_dir, t, zs, part_q=None):
    """Half-A overstatement counts (class|monotone draws) of every part's production
    restarts (part_q None) or of every rule (held-out and MES rules), for q*."""
    warnings.filterwarnings("ignore")
    tr, data, Xe, cls, lc, true, keep, ha = _sel_ctx(out_dir, t)
    masks = [(cls == "P/LP") & keep & ha, (cls == "B/LB") & keep & ha]
    if part_q is None:
        Ls = {}
        for p, z in zs.items():
            b, j = _prod_pick(z)
            Ls[p] = z["L"][b, j].astype(float)
    else:
        Ls = {k: v for k, v in sel_rules(zs).items() if not k.endswith("|chose")}
        Ls.update(sel_mes_rules(zs, lc, part_q)[0])
    return {k: _over1_counts(L, true, lc, masks) for k, L in Ls.items() if len(L)}


def _sel_score_one(out_dir, key, t, zs, part_q=None, rule_q=None):
    warnings.filterwarnings("ignore")
    tr, data, Xe, cls, lc, true, keep, ha = _sel_ctx(out_dir, t)
    ref = P.points(true, true, lc)
    rows = []
    rules = sel_rules(zs)
    mes, chosen = sel_mes_rules(zs, lc, part_q)
    rules.update(mes)
    for rule, p in chosen.items():
        rows.append(dict(rule=rule, chosen_part=p))
    for rule, L in rules.items():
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
                    rows.append(dict(rule=rule, q_mode="grid", q=q, eval=tag, n_boot=len(L), n_eval=int(m.sum()),
                                     **P.evidence_metrics(est[m], ref[m]), **P.lr_error_metrics(e[m], true[m], lc)))
        # the rule reported at its own q* (per side; from half A of the draws over all replicates), scored on half B
        if rule_q is not None and rule in rule_q:
            qP, qB = rule_q[rule]
            lo, hi = _pct(L, qP), _pct(L, 100 - qB)
            e, est = P.reported_log_lr(lo, hi), P.points(lo, hi, lc)
            for k in data["eval"]:
                m = (cls == k) & keep & ~ha
                rows.append(dict(rule=rule, q_mode="qstar", q=np.nan, qP=qP, qB=qB, eval=f"{k}|monotone|halfB",
                                 n_boot=len(L), n_eval=int(m.sum()),
                                 **P.evidence_metrics(est[m], ref[m]), **P.lr_error_metrics(e[m], true[m], lc)))
    for r in rows:
        r.update(cell_id=tr["id"], gene=tr["gene"].upper(), rep=int(t["rep"]), truth_run=tr["run"],
                 truth_arm=ARM_OF[tr["arm"]], truth_K=tr["K"], D=tr["D"])
    return rows


def sel_score(out_dir, workers=8, uv_curves=SEL_UV_CURVES):
    """Score every selection rule against the truth -> <out_dir>/sel_results.csv
    (rule, q, eval class, evidence_metrics + lr_error_metrics, per truth x
    rep; "chose_aa" rows record the all-assayed decision of the aa? rules,
    "chosen_part" rows the part each MES rule picked), plus sel_restarts.csv:
    per part x bootstrap x restart, every criterion, the oracle eval log
    densities, prior and P/LP mass on benign components.
    q* (Ross 2026-12-13, per class, unfloored; univariate targets from
    uv_curves): (1) per truth x part, its production-restart curves pooled over
    replicates on half A of the eval draws -> the part's q*, which the
    "mes|...|qstar|..." rules read the controls at; (2) the same per truth x
    rule -> the rule's q*; (3) every rule is also reported at its own q* and
    scored on half B (q_mode "qstar", eval "<class>|monotone|halfB"; q_mode
    "grid" rows are on all draws, as before). Parts and rules' q* ->
    sel_qstar.csv. Truths without univariate targets get no q* rows."""
    from joblib import Parallel, delayed
    from analysis.bootstrap_design_sim import fitted_truth_sim as F  # not __main__: workers must import it
    out = Path(out_dir)
    tasks = [t for t in json.loads((out / "tasks.json").read_text()) if t.get("kind", "sel") == "sel"]
    loaded = _sel_load(out, tasks)
    items = list(loaded.items())
    tg = _uv_targets(uv_curves) if Path(uv_curves).exists() else {}

    def pooled(res):
        agg = {}
        for (k, (t, _)), r in zip(items, res):
            for name, c in r.items():
                a = agg.setdefault((_truth_key(t), name), np.zeros_like(c))
                a += c
        return {k: _qstar(c, tg[k[0]]) for k, c in agg.items() if k[0] in tg}

    part_q = pooled(Parallel(n_jobs=workers, verbose=2)(delayed(F._sel_counts)(str(out), t, zs) for _, (t, zs) in items))
    pq = lambda t: {p: q for (tk, p), q in part_q.items() if tk == _truth_key(t)} or None
    rule_q = pooled(Parallel(n_jobs=workers, verbose=2)(delayed(F._sel_counts)(str(out), t, zs, pq(t))
                                                        for _, (t, zs) in items))
    rq = lambda t: {r: q for (tk, r), q in rule_q.items() if tk == _truth_key(t)} or None
    pd.DataFrame([dict(level=lv, gene=k[0][0], truth_run=k[0][1], truth_arm=k[0][2], truth_K=k[0][3], name=k[1],
                       qP=v[0], qB=v[1]) for lv, d in (("part", part_q), ("rule", rule_q)) for k, v in d.items()]
                 ).to_csv(out / "sel_qstar.csv", index=False)
    rows = Parallel(n_jobs=workers, verbose=5)(delayed(F._sel_score_one)(str(out), k, t, zs, pq(t), rq(t))
                                               for k, (t, zs) in items)
    pd.DataFrame([r for rs in rows for r in rs]).to_csv(out / "sel_results.csv", index=False)
    rr = []
    for (cid, rep), (t, zs) in loaded.items():
        ftau = sel_tau_factor(zs)
        for p, z in zs.items():
            crit = {c: sel_criterion(z, c, ftau) for c in SEL_CRITERIA}
            for i, b in enumerate(z["boots"]):
                for j in range(z["val_all"].shape[1]):
                    rr.append(dict(cell_id=cid, rep=rep, part=p, boot=int(b), restart=j,
                                   **{f"crit_{c}": float(crit[c][i, j]) for c in SEL_CRITERIA},
                                   oracle_plp=float(z["oracle"][i, j, 0]), oracle_blb=float(z["oracle"][i, j, 1]),
                                   prior=float(z["prior"][i, j]), plp_ben=float(z["plp_ben"][i, j]),
                                   seconds=float(z["seconds"][i, j])))
    pd.DataFrame(rr).to_csv(out / "sel_restarts.csv.gz", index=False)
    print(f"{len(loaded)} truth x rep groups -> {out / 'sel_results.csv'}, {out / 'sel_qstar.csv'}, "
          f"{out / 'sel_restarts.csv.gz'}")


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
    m.add_argument("--truth-seeds", default=None, help="all | N | a-b: one replicate per stored truth seed")
    m.add_argument("--truth-seeds-gene", nargs="*", default=[], help="GENE=SPEC overrides of --truth-seeds")
    m.add_argument("--uv-kind", default="uv", choices=("uv", "uvlr"),
                   help="uvlr: the univariate LR-error reference on the cluster (what lr-analyze uses)")
    m.add_argument("--kept-seeds", action="store_true", help="MV truths: skip seeds production drops")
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
    ms_.add_argument("--truth-seeds", default=None, help="all | N | a-b: one replicate per stored truth seed")
    ms_.add_argument("--univariate", action="store_true", help="add the LR-error univariate reference tasks (uvlr)")
    ms_.add_argument("--uv-R", type=int, default=4)
    ms_.add_argument("--pool-prior", default=None, choices=("real",),
                     help="prior-mix truths: unlabelled rows at the seed's real-row production prior")
    ms_.add_argument("--own-family", action="store_true",
                     help="per truth only its own family's settings (all-assayed or standard)")
    ss_ = sp.add_parser("score-sel"); ss_.add_argument("out_dir"); ss_.add_argument("--workers", type=int, default=8)
    ss_.add_argument("--uv-curves", default=str(SEL_UV_CURVES))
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
        make(a.out_dir, a.genes, a.reps, a.B, a.R, n_index=a.n_index, workers=a.workers, truth_seeds=a.truth_seeds,
             truth_seeds_by_gene=dict(x.split("=", 1) for x in a.truth_seeds_gene), uv_kind=a.uv_kind,
             kept_seeds=a.kept_seeds)
    elif a.cmd == "make-sel":
        make_sel(a.out_dir, a.genes, a.reps, a.B, a.settings, a.pools, a.truths, a.n_index, a.workers, a.neighbour_k,
                 a.truth_seeds, a.univariate, a.uv_R, a.pool_prior, a.own_family)
    elif a.cmd == "score-sel":
        sel_score(a.out_dir, a.workers, a.uv_curves)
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

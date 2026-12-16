"""Build the v2 cluster bundles (data only; the user submits).

    nice -n 19 python hpc/build_v2_bundles.py {bootscheme|standard|standard_n5|standard_sample|kdiag|kdiag_standard} <root>
    nice -n 19 python hpc/build_v2_bundles.py {production|production_standard} <root> {<components.json>|none} "<scheme args>"
    nice -n 19 python hpc/build_v2_bundles.py refit <root> [n_bootstraps=100]   # then: refit_check <root>

  bootscheme  Phase 2a: bootstrap-scheme comparison on real data.
              Conditions <root>/<scheme>/<subrun>/tau_0.1; schemes S0 (composite
              x pattern), S1 (stratum), S2n5 / S2n3 (stratum x pattern, nearest
              collapse, n_min 5 / 3); subruns tp53 (TP53), integrated (BRCA1),
              combined (BRCA2, TSC2). 4c, 100 bootstraps, 3 fits, tau 0.1, strata.
  standard    Standard (non-strata) model on the Phase 2a datasets and settings:
              4 composite samples, sample x pattern resampling (the default
              scheme), v2 rows, ClinVar 2025. Condition <root>/standard/<subrun>.
              Same seeds and rows as Phase 2a, so its resamples match S0's.
  standard_n5 Standard model, sample x pattern with patterns < 5 rows merged
              (S2n5's rule on the 4 samples). Condition <root>/standard_n5/<subrun>.
  standard_sample  Standard model, resampling within each sample only (no pattern).
              Condition <root>/standard_sample/<subrun>.
  kdiag_standard  K diagnostic for the standard model (4 samples, sample x pattern),
              plus a strata refit of PALB2 and GCK (<root>/integrated_strata_refit).
  production_standard  Phase 6 for the standard model (same arguments as production).
  sim         Bootstrap-design simulation (Arm B): every candidate scheme on every
              simulated replicate of the real datasets:
              python hpc/build_v2_bundles.py sim <root> <sim_dir> <strata K file|none> <standard K file|none> <reps> [settings]
              (settings default to the overlap levels main ovl_mid ovl_high;
              <reps> is per setting)
  combine     Merge built bundles into one job array:
              python hpc/build_v2_bundles.py combine <root> <prefix>=<bundle> ...
  production  Phase 6: python hpc/build_v2_bundles.py production <root> <components.json|none> "<scheme args>" [n_bootstraps]
  kscreen     K / row-balance screen on the datasets flagged in the 2026-12-01 K review
              (SCREEN_FLAGGED), both models, 50 bootstraps (stage-1 seeds):
              python hpc/build_v2_bundles.py kscreen <root> <strata K file> <standard K file>
  stage2      Both models at the picked K, 100 bootstraps, minus SCREEN_FLAGGED and
              minus fits stage 1 already has; run it in the stage-1 output root:
              python hpc/build_v2_bundles.py stage2 <root> <strata K file> <standard K file> <stage-1 root>
  staged      LABEL-seq's staged all-assayed arm on the integrated MV datasets
              (standard model), K 3..6, 50 bootstraps (stage-1 seeds), 3 fits:
              python hpc/build_v2_bundles.py staged <root> [n_boot=50] [Ks]
  labelseq    LABEL-seq stage 1: 11 genes with P/LP x {standard, staged all-assayed}
              (other arms: kmeans_allassayed, staged_standard) x K 3..6, SQUAREM, 3 fits:
              python hpc/build_v2_bundles.py labelseq <root> [n_boot=50] [Ks] [arms] [genes]
  labelseq_tier  LABEL-seq near-final run, one bundle per tier (tier 1 = Ross's pick per
              gene, then the next-best; LABELSEQ_TIERS_20261202), one model per gene:
              python hpc/build_v2_bundles.py labelseq_tier <root> <tier> [n_boot=200]
  kdiag       Phase 3: component diagnostic. Every MV gene set of the paper
              (integrated, tp53, fgfr, tsc2, predictor-mv, combined) at K = 2..6,
              10 bootstraps, 3 fits, tau 0.1, strata, stratum x pattern (n_min 5).

Each bundle's conditions are merged into one job array at <root>/jobs with
condition tags, so results land in <root>/<condition>/<dataset>/.
"""
import os
import pickle
import subprocess
import sys
from pathlib import Path

REPO = "/home/rcstewart/exCALIBR"
sys.path.insert(0, REPO)
sys.path.insert(0, f"{REPO}/hpc")
M = Path("/data/ross/assay_calibration/multivariate")
COMMON = ["--constraints", "unc", "--init-strategy", "kmeans", "--num-fits", "3", "--pathogenic-share", "0.1",
          "--n-jobs", "4"]
STRATA = ["--strata"]


def prep(out, pipelines, genes, components, n_boot, extra, strata=True, env=None):
    cmd = ["nice", "-n", "19", sys.executable, f"{REPO}/hpc/prepare.py", "mv_all", "--output-dir", str(out),
           "--pipelines", *pipelines, "--components", *map(str, components), "--n-bootstraps", str(n_boot),
           *COMMON, *(STRATA if strata else []), *extra]
    if genes:
        cmd += ["--genes", *genes]
    log = Path(str(out) + ".log")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
                           env=None if env is None else {**os.environ, **env})
    if r.returncode:
        raise SystemExit(f"prepare failed for {out}: see {log}")
    want = (env or {}).get("MV_CLINVAR_DEFAULT_RELEASE")
    got = (out / "clinvar_release.txt").read_text().strip() if (out / "clinvar_release.txt").exists() else None
    if want and got != want:
        raise SystemExit(f"{out}: prepared with ClinVar {got}, expected {want}")
    print(f"prepared {out}")


def merge(root, labels, n_boot, keep=None):
    """Collect each condition's merged jobs (<root>/<label>/jobs, tagged
    "tau_0.1") into one array at <root>/jobs, re-tagged "<label>/tau_0.1".
    keep: optional predicate on a job (e.g. by dataset name); others are dropped."""
    import prepare as P
    all_jobs = []
    for lab in labels:
        jd = root / lab / "jobs"
        for a in sorted(jd.glob("array_*.pkl")):
            with open(a, "rb") as f:
                cj = pickle.load(f)
            for j in cj:
                j["condition"] = f"{lab}/{j.get('condition', 'tau_0.1')}"
            all_jobs.extend(j for j in cj if keep is None or keep(j))
            a.unlink()
    P._save_manifest(str(root), all_jobs, 50, n_boot, {"condition_order": [f"{l}/tau_0.1" for l in labels]})
    print(f"{root}: {len(all_jobs)} jobs")


BOOTSCHEME_SUBRUNS = {"tp53": (["tp53"], ["TP53"]), "integrated": (["integrated"], ["BRCA1"]),
                      "combined": (["combined"], ["BRCA2", "TSC2"])}


def bootscheme(root):
    schemes = {"S0": ["--bootstrap-scheme", "composite_pattern"],
               "S1": ["--bootstrap-scheme", "stratum"],
               "S2n5": ["--bootstrap-scheme", "stratum_pattern", "--bootstrap-min-cell", "5"],
               "S2n3": ["--bootstrap-scheme", "stratum_pattern", "--bootstrap-min-cell", "3"]}
    labels = []
    for s, extra in schemes.items():
        for sub, (pipes, genes) in BOOTSCHEME_SUBRUNS.items():
            prep(root / s / sub, pipes, genes, [4], 100, extra)
            labels.append(f"{s}/{sub}")
    merge(root, labels, 100)


def standard(root, label="standard", extra=()):
    labels = []
    for sub, (pipes, genes) in BOOTSCHEME_SUBRUNS.items():
        prep(root / label / sub, pipes, genes, [4], 100, list(extra), strata=False)
        labels.append(f"{label}/{sub}")
    merge(root, labels, 100)


def standard_n5(root):
    """Standard model, sample x pattern resampling with patterns of fewer than
    5 rows merged into the most similar pattern of the same sample (the S2n5
    rule applied to the 4 samples). Condition <root>/standard_n5/<subrun>."""
    standard(root, "standard_n5", ["--bootstrap-scheme", "stratum_pattern", "--bootstrap-min-cell", "5"])


def standard_sample(root):
    """Standard model, resampling within each of the 4 samples only (no
    readout-pattern stratification; the analogue of the strata model's S1).
    Condition <root>/standard_sample/<subrun>."""
    standard(root, "standard_sample", ["--bootstrap-scheme", "stratum"])


ALL_SUBRUNS = {"integrated": ["integrated"], "tp53": ["tp53"], "fgfr": ["fgfr"], "tsc2": ["tsc2"],
               "predictor": ["predictor-mv"], "combined": ["combined"]}


def kdiag(root, strata=True, refit_strata=None):
    """K = 2..6, 10 bootstraps. Strata: stratum x pattern (n_min 5). Standard
    (strata=False): 4 samples, sample x pattern (the default scheme).
    refit_strata: {label: (pipelines, genes)} strata conditions added to the
    same bundle (e.g. genes whose earlier strata K-grid fits were wrong)."""
    s_extra = ["--bootstrap-scheme", "stratum_pattern", "--bootstrap-min-cell", "5"]
    labels = []
    for sub, pipes in ALL_SUBRUNS.items():
        prep(root / sub, pipes, None, [2, 3, 4, 5, 6], 10, s_extra if strata else [], strata=strata)
        labels.append(sub)
    for lab, (pipes, genes) in (refit_strata or {}).items():
        prep(root / lab, pipes, genes, [2, 3, 4, 5, 6], 10, s_extra, strata=True)
        labels.append(lab)
    merge(root, labels, 10)


# PALB2 and GCK: the 2026-11-19 strata K grid was prepared with chunked type
# inference (Chrom int/str mixed), leaving a variant's assays in separate rows.
KDIAG_STRATA_REFIT = {"integrated_strata_refit": (["integrated"], ["PALB2", "GCK"])}


PRODUCTION_K = [3, 4, 5]  # user's grid for every dataset: K = 2 dropped (2026-11-26), K = 6 dropped (2026-11-27)


def production(root, components_file, scheme_args, strata=True, n_boot=100):
    """Phase 6: every MV gene set of the paper at K = 3..5 (PRODUCTION_K) unless
    components_file ("none" for no file) names a dataset's own grid, with the
    bootstrap scheme chosen for the model (scheme_args, e.g. "--bootstrap-scheme
    stratum", or "" for sample x pattern). strata=False builds the standard
    4-sample model. n_boot bootstraps (seeds 0..n_boot-1, so a later bundle
    with more bootstraps at the chosen K repeats these seeds exactly and the
    worker skips fits already on disk), 3 fits, tau 0.1."""
    cf = [] if str(components_file) == "none" else ["--components-file", str(components_file)]
    labels = []
    for sub, pipes in ALL_SUBRUNS.items():
        prep(root / sub, pipes, None, PRODUCTION_K, n_boot, [*cf, *scheme_args.split()], strata=strata)
        labels.append(sub)
    merge(root, labels, n_boot)


# Datasets Ross flagged in the 2026-12-01 K review (misfits at every K <= 5, or
# predictor vs functional imbalance), by subrun; display names, cluster suffix included.
SCREEN_FLAGGED = {"combined": ["BRCA2_combined_cluster2_mv", "F9_combined_mv", "MSH2_combined_mv",
                               "SCN5A_combined_mv", "TP53_combined_mv", "TSC2_combined_mv"],
                  "tp53": ["TP53_tp53_mv"], "tsc2": ["TSC2_tsc2_mv"]}
MODELS = {"strata": (True, "--bootstrap-scheme stratum"), "standard": (False, "")}


def kscreen(root, components, arms, n_boot=50):
    """K / row-balance screen on SCREEN_FLAGGED datasets, both models, same seeds
    as stage 1 (paired). components: {model: JSON file of each dataset's K}.
    arms: {arm: (ks or None, row_balance_beta or None, datasets or None[, extra args])};
    ks None = the dataset's K from the components file; datasets None = all flagged.
    Conditions <root>/<arm>/<model>/<subrun>/tau_0.1, so each <root>/<arm> reads
    like a stage-1 root for k_choice / k_review."""
    import json
    flagged = {n for v in SCREEN_FLAGGED.values() for n in v}
    labels, keep = [], {}
    for arm, (ks, beta, only, *arm_extra) in arms.items():
        names = set(only or flagged)
        for model, (strata, scheme) in MODELS.items():
            cf = json.load(open(components[model]))
            for sub, ds in SCREEN_FLAGGED.items():
                ds = [d for d in ds if d in names]
                if not ds:
                    continue
                genes = sorted({d.split("_")[0] for d in ds})
                extra = (scheme.split() + (["--row-balance-beta", str(beta)] if beta else [])
                         + list(arm_extra[0] if arm_extra else []))
                if ks is None:
                    extra += ["--components-file", str(components[model])]
                    missing = [d for d in ds if d not in cf]
                    if missing:
                        raise SystemExit(f"{model}: no K for {missing} in {components[model]}")
                lab = f"{arm}/{model}/{sub}"
                prep(root / lab, ALL_SUBRUNS[sub], genes, ks or PRODUCTION_K, n_boot, extra, strata=strata)
                labels.append(lab)
                keep[lab] = set(ds)
    merge(root, labels, n_boot, keep=lambda j: j["dataset_name"] in keep[j["condition"].rsplit("/", 1)[0]])


def stage2(root, components, n_boot=100, exclude=(), have=None):
    """Stage 2: each model's picked K (components files; datasets not in a file
    are left out) at n_boot bootstraps, minus `exclude`. Condition tags match
    stage 1 (<model>/<subrun>/tau_0.1), so the jobs run in the stage-1 output
    root and the worker skips fits already on disk. have: {(condition,
    dataset, seed, K)} already fitted; those jobs are dropped here so sizing
    counts only new fits."""
    import json
    labels, keep = [], {}
    for model, (strata, scheme) in MODELS.items():
        names = set(json.load(open(components[model]))) - set(exclude)
        for sub, pipes in ALL_SUBRUNS.items():
            lab = f"{model}/{sub}"
            prep(root / lab, pipes, None, PRODUCTION_K, n_boot,
                 [*scheme.split(), "--components-file", str(components[model])], strata=strata)
            labels.append(lab)
            keep[lab] = names

    def _keep(j):
        lab = j["condition"].rsplit("/", 1)[0]
        if j["dataset_name"] not in keep[lab]:
            return False
        if have:
            ks = [k for k in j if k.startswith("jobs_") and j[k]]
            if all((j["condition"], j["dataset_name"], j["bootstrap_seed"], int(k.split("_")[1][:-1])) in have
                   for k in ks):
                return False
        return True
    merge(root, labels, n_boot, keep=_keep)


# LABEL-seq's staged all-assayed arm (LABELSEQ_ARMS["staged_allassayed"]) on MV data
# (Ross 2026-12-01). Only the integrated gene set keeps unlabelled assayed rows
# (mv_analysis.config.GENE_SETS_SUPPORTING_ALL_ASSAYED), and the pool needs the
# 4-sample standard model (strata have no all_assayed sample).
STAGED_K = [3, 4, 5, 6]


def staged(root, ks=None, n_boot=50, subruns=("integrated",)):
    """Staged start + components fit on every assayed variant, standard model,
    sample x pattern resampling, K 3..6, n_boot bootstraps on the stage-1 seeds,
    3 fits, SQUAREM, tau 0.1. Conditions <root>/staged_allassayed/standard/<subrun>/tau_0.1,
    so <root>/staged_allassayed reads like a stage-1 root for k_choice / k_review."""
    labels = []
    for sub in subruns:
        lab = f"staged_allassayed/standard/{sub}"
        prep(root / lab, ALL_SUBRUNS[sub], None, ks or STAGED_K, n_boot, LABELSEQ_ARMS["staged_allassayed"],
             strata=False)
        labels.append(lab)
    merge(root, labels, n_boot)


# Bootstrap-design simulation, Arm B (analysis/bootstrap_design_sim/real_scenarios.py):
# the candidates compared on every simulated real dataset.
SIM_CANDIDATES = {
    "strata_stratum": (True, ["--bootstrap-scheme", "stratum"]),
    "strata_stratum_pattern": (True, ["--bootstrap-scheme", "stratum_pattern", "--bootstrap-min-cell", "5"]),
    "standard_pattern": (False, []),
    "standard_sample": (False, ["--bootstrap-scheme", "stratum"]),
}


def sim(root, sim_dir, components, reps, settings=("main", "ovl_mid", "ovl_high"), n_boot=50, n_fits=3, candidates=None,
        subruns=None, genes=None, ks=None):
    """Arm B bundle: every candidate on every simulated replicate.
    sim_dir: real_scenarios.simulate output (<sim_dir>/<setting>/rep_<r>/).
    components: {"strata": file|"none", "standard": file|"none"} -- each
    model's production K per dataset (a file with one K each); "none" uses
    PRODUCTION_K. Conditions <root>/<candidate>/<setting>/rep_<r>/<subrun>;
    datasets that were not simulated get no jobs. Scoring sets
    MV_SIM_SCORES=<sim_dir>/<setting>/rep_<r> for the same condition.
    subruns / genes ({subrun: [genes]}) / ks narrow it (e.g. a local smoke test)."""
    labels = []
    subruns = subruns or ALL_SUBRUNS
    for cand in (candidates or SIM_CANDIDATES):
        strata, extra = SIM_CANDIDATES[cand]
        cf = components["strata" if strata else "standard"]
        cfa = [] if str(cf) == "none" else ["--components-file", str(cf)]
        for s in settings:
            for r in range(reps):
                os.environ["MV_SIM_SCORES"] = str(Path(sim_dir) / s / f"rep_{r}")
                for sub, pipes in subruns.items():
                    lab = f"{cand}/{s}/rep_{r}/{sub}"
                    prep(root / lab, pipes, (genes or {}).get(sub), ks or PRODUCTION_K, n_boot,
                         [*cfa, "--num-fits", str(n_fits), *extra], strata=strata)
                    labels.append(lab)
    os.environ.pop("MV_SIM_SCORES", None)
    merge(root, labels, n_boot)


def combine(root, sources):
    """Copy already-built bundles into one bundle with a single job array.
    sources: [(prefix, bundle root)]; each bundle's condition directories are
    copied to <root>/<prefix>/ and its jobs re-tagged "<prefix>/<condition>"
    (prefix "" keeps the tags, e.g. "standard/tp53/tau_0.1"). Results then
    land in <root>/<prefix>/<condition>/<dataset>/. The source bundles are
    left untouched. n_bootstraps in the index is the largest of the sources'."""
    import json
    import shutil
    import prepare as P
    all_jobs, order, n_boot = [], [], 0
    for prefix, src in sources:
        src = Path(src)
        with open(src / "jobs" / "job_index.json") as f:
            idx = json.load(f)
        n_boot = max(n_boot, idx["n_bootstraps"])
        tag = (lambda c: f"{prefix}/{c}") if prefix else (lambda c: c)
        order += [tag(c) for c in idx["condition_order"]]
        for a in sorted((src / "jobs").glob("array_*.pkl")):
            with open(a, "rb") as f:
                cj = pickle.load(f)
            for j in cj:
                j["condition"] = tag(j["condition"])
            all_jobs.extend(cj)
        for p in src.iterdir():
            if p.name in ("jobs", "datasets.txt") or p.suffix == ".log":
                continue
            dst = root / prefix / p.name
            if p.is_dir():
                shutil.copytree(p, dst)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
    if len({j["condition"] for j in all_jobs}) != len(set(order)):
        raise SystemExit("condition tags collide or are missing from condition_order")
    P._save_manifest(str(root), all_jobs, 50, n_boot, {"condition_order": order})
    print(f"{root}: {len(all_jobs)} jobs")


# LABEL-seq model development (2026-12; plan ~/.claude/plans/logical-launching-teapot.md):
# init {k-means, staged} x component pool {standard 4 samples, all assayed}.
LABELSEQ_ARMS = {
    "kmeans_standard": [],
    "staged_standard": ["--init-strategy", "staged"],
    "kmeans_allassayed": ["--extra-sample", "all_assayed", "--component-pool", "all_assayed"],
    "staged_allassayed": ["--init-strategy", "staged", "--extra-sample", "all_assayed",
                          "--component-pool", "all_assayed"],
    # standard all-assayed (Ross 2026-12-10): staged start, the all-assayed sample
    # (assayed minus labelled) beside the labelled samples in the usual EM, no frozen refit
    "standard_allassayed": ["--init-strategy", "staged", "--extra-sample", "all_assayed",
                            "--component-pool", "all_assayed", "--pool-fit", "standard"],
    "kmeans_standard_allassayed": ["--extra-sample", "all_assayed", "--component-pool", "all_assayed",
                                   "--pool-fit", "standard"],
}
# Start x fit grid (Ross 2026-12-10): starts k-means / staged (P/LP, padded) / tail
# (P/LP + bottom 10% benign density of all assayed); staged starts begin from one
# E-step's weights like the k-means start (--staged-estep). Fits: standard one-hot
# or membership-only strata (each sample rebuilt from all its rows), each with or
# without the all-assayed sample.
_ST = ["--init-strategy", "staged", "--staged-estep"]
_STR = ["--strata", "--strata-by", "membership"]
_AA = ["--extra-sample", "all_assayed"]
_AAS = [*_AA, "--component-pool", "all_assayed", "--pool-fit", "standard"]
LABELSEQ_ARMS.update({
    "staged_standard_e": _ST,
    "strata_kmeans": _STR,
    "strata_staged": [*_STR, *_ST],
    "standard_allassayed_e": [*_AAS, *_ST],
    "standard_allassayed_tail": [*_AAS, *_ST, "--staged-source", "tail"],
    "strata_kmeans_allassayed": [*_AA, *_STR],
    "strata_staged_allassayed": [*_AA, *_STR, *_ST],
    "strata_tail_allassayed": [*_AA, *_STR, *_ST, "--staged-source", "tail"],
})
LABELSEQ_START_GRID = ["kmeans_standard", "staged_standard_e", "strata_kmeans", "strata_staged",
                       "kmeans_standard_allassayed", "standard_allassayed_e", "standard_allassayed_tail",
                       "strata_kmeans_allassayed", "strata_staged_allassayed", "strata_tail_allassayed"]
LABELSEQ_DEFAULT_ARMS = ["kmeans_standard", "staged_allassayed"]  # Ross 2026-12-01: standard vs staged all-assayed only
LABELSEQ_GENES = ["BRAF", "CRAF", "EGFR", "KRAS", "MEK1", "MEK2", "MET", "MRAS", "RET", "SHP2", "SOS1"]
LABELSEQ_K = [3, 4, 5, 6]


# Ross's tentative per-gene picks (2026-12-01, old-fitter review): (arm, K). The
# bootstrap-strata test runs each at its K with membership-combination strata
# + stratum_pattern resampling, paired by seed with the main grid.
LABELSEQ_PICKS_20261201 = {
    "BRAF": ("staged_allassayed", 4), "CRAF": ("staged_allassayed", 3), "EGFR": ("staged_allassayed", 4),
    "KRAS": ("staged_allassayed", 5), "MEK1": ("kmeans_standard", 4), "MEK2": ("staged_allassayed", 4),
    "MET": ("kmeans_standard", 4), "MRAS": ("staged_allassayed", 4), "RET": ("staged_allassayed", 6),
    "SHP2": ("staged_allassayed", 4), "SOS1": ("kmeans_standard", 3)}
LABELSEQ_STRATA_TEST = ["--bootstrap-strata", "membership", "--bootstrap-scheme", "stratum_pattern",
                        "--bootstrap-min-cell", "5"]


def labelseq(root, ks=None, n_boot=50, arms=None, genes=None, strata_test=None):
    """LABEL-seq stage 1: the 11 genes with P/LP x arms (default LABELSEQ_DEFAULT_ARMS:
    standard and staged all-assayed; the other LABELSEQ_ARMS on request)
    x K, n_boot bootstraps (seeds 0..n_boot-1), 3 fits, SQUAREM, tau 0.1,
    standard sample x pattern resampling. Conditions <root>/<arm>/labelseq/tau_0.1,
    so each <root>/<arm> reads like a stage-1 root for k_choice / k_review.
    Controls: ClinVar $MV_LABELSEQ_CLINVAR_RELEASE (default 2026; LABEL-seq is the
    one exception to prepare.py's 2025 default -- Dec 2026 for the final refit)."""
    env = {"MV_CLINVAR_DEFAULT_RELEASE": os.environ.get("MV_LABELSEQ_CLINVAR_RELEASE", "2026")}
    labels = []
    for arm in arms or LABELSEQ_DEFAULT_ARMS:
        lab = f"{arm}/labelseq"
        prep(root / lab, ["labelseq"], genes or LABELSEQ_GENES, ks or LABELSEQ_K, n_boot,
             [*LABELSEQ_ARMS[arm], "--em-accelerator", "squarem"], strata=False, env=env)
        labels.append(lab)
    # bootstrap-strata test: each pick at its own K (components file keyed by gene)
    for arm in sorted({a for a, _ in (strata_test or {}).values()}):
        import json
        picks = {g: [k] for g, (a, k) in strata_test.items() if a == arm}
        lab = f"{arm}_membstrata/labelseq"
        (root / lab).parent.mkdir(parents=True, exist_ok=True)
        cf = root / f"{arm}_membstrata_components.json"
        cf.write_text(json.dumps(picks))
        prep(root / lab, ["labelseq"], sorted(picks), sorted({k for v in picks.values() for k in v}), n_boot,
             [*LABELSEQ_ARMS[arm], "--em-accelerator", "squarem", "--components-file", str(cf),
              *LABELSEQ_STRATA_TEST], strata=False, env=env)
        labels.append(lab)
    merge(root, labels, n_boot)


# Near-final LABEL-seq run (Ross 2026-12-02): tier 1 = Ross's pick per gene from the
# stage-1 review (ClinVar 2025 development fits); tiers 2-3 = the next-best per gene
# by out-of-bag MES, P/LP recall and errors (stage-1 page), the other family where
# close. Each tier is its own bundle so tier 1 runs first.
LABELSEQ_TIERS_20261202 = {
    1: {"BRAF": ("kmeans_standard", 6), "CRAF": ("staged_allassayed", 3), "EGFR": ("staged_allassayed", 4),
        "KRAS": ("staged_allassayed", 3), "MEK1": ("kmeans_standard", 4), "MEK2": ("kmeans_standard", 3),
        "MET": ("kmeans_standard", 4), "MRAS": ("staged_allassayed", 4), "RET": ("staged_allassayed", 6),
        "SHP2": ("kmeans_standard", 6), "SOS1": ("kmeans_standard", 3)},
    2: {"BRAF": ("kmeans_standard", 5), "CRAF": ("kmeans_standard", 5), "EGFR": ("kmeans_standard", 3),
        "KRAS": ("kmeans_standard", 6), "MEK1": ("kmeans_standard", 5), "MEK2": ("staged_allassayed", 3),
        "MET": ("kmeans_standard", 5), "MRAS": ("staged_allassayed", 6), "RET": ("staged_allassayed", 5),
        "SHP2": ("staged_allassayed", 3), "SOS1": ("kmeans_standard", 5)},
    3: {"BRAF": ("staged_allassayed", 6), "CRAF": ("kmeans_standard", 6), "EGFR": ("staged_allassayed", 5),
        "KRAS": ("staged_allassayed", 6), "MEK1": ("staged_allassayed", 3), "MEK2": ("staged_allassayed", 6),
        "MET": ("staged_allassayed", 6), "MRAS": ("kmeans_standard", 3), "RET": ("kmeans_standard", 3),
        "SHP2": ("kmeans_standard", 5), "SOS1": ("staged_allassayed", 6)},
}


def labelseq_tier(root, models, n_boot=200):
    """One tier of the near-final LABEL-seq run: models {GENE: (arm, K)}, one per gene,
    n_boot bootstraps (seeds 0..n_boot-1), 3 fits, SQUAREM, tau 0.1, standard sample x
    pattern resampling, ClinVar $MV_LABELSEQ_CLINVAR_RELEASE (default 2026). Conditions
    <root>/<arm>/labelseq/tau_0.1 as in stage 1; each arm's genes and K come from
    <root>/<arm>_components.json; <root>/tier_models.json records the tier."""
    import json
    env = {"MV_CLINVAR_DEFAULT_RELEASE": os.environ.get("MV_LABELSEQ_CLINVAR_RELEASE", "2026")}
    root.mkdir(parents=True, exist_ok=True)
    (root / "tier_models.json").write_text(json.dumps({g: list(v) for g, v in models.items()}, indent=1))
    labels = []
    for arm in sorted({a for a, _ in models.values()}):
        sel = {g: [k] for g, (a, k) in sorted(models.items()) if a == arm}
        cf = root / f"{arm}_components.json"
        cf.write_text(json.dumps(sel))
        lab = f"{arm}/labelseq"
        prep(root / lab, ["labelseq"], sorted(sel), sorted({k for v in sel.values() for k in v}), n_boot,
             [*LABELSEQ_ARMS[arm], "--em-accelerator", "squarem", "--components-file", str(cf)],
             strata=False, env=env)
        labels.append(lab)
    merge(root, labels, n_boot)


# 100-bootstrap refits of the provisional paper picks (Ross 2026-12-16; picks in
# mv_analysis.paper_models.PICKS). CARD11 is held back from the MV paper.
REFIT_SKIP = ("CARD11_mv",)


def _refit_groups(models):
    """{condition label in the final root: (pipelines, prepare args, {dataset: [K]})}.
    Labels match paper_models.candidates for a final root, so the assembled root
    is read directly: standard/<gene set> (stage-1 grid and screen K, both the
    standard 4-sample model with k-means starts), staged_allassayed/standard/<gene
    set>, startgrid/<arm>/<gene set>."""
    groups = {}
    for ds, r in sorted(models.items()):
        gs = r["gene_set"]
        if r["family"] == "grid":
            lab, extra = f"startgrid/{r['grid_arm']}/{gs}", list(LABELSEQ_ARMS[r["grid_arm"]])
        elif r["family"] == "staged":
            lab, extra = f"staged_allassayed/standard/{gs}", list(LABELSEQ_ARMS["staged_allassayed"])
        else:
            lab, extra = f"standard/{gs}", (["--gaussian-only"] if r["gauss"] else [])
        g = groups.setdefault(lab, (ALL_SUBRUNS[gs], [*extra, "--em-accelerator", "squarem"], {}))
        if g[1] != [*extra, "--em-accelerator", "squarem"]:
            raise SystemExit(f"{lab}: picks need different prepare args")
        g[2][r["dataset_key"]] = [r["K"]]
    return groups


def _fitted_seeds(cond, key, config):
    import gzip
    import json
    with gzip.open(Path(cond) / "bootstrap_results.json.gz", "rt") as f:
        boots = json.load(f).get(key, {})
    return {int(s) for s, cfgs in boots.items() if cfgs.get(config) is not None}


def refit(root, n_boot=100, skip=REFIT_SKIP):
    """Jobs for the seeds a provisional pick has not fitted yet (seeds
    0..n_boot-1, the picked K only), prepared with the source run's arguments.
    refit_check then proves the settings match: regenerated jobs for seeds the
    source already fitted must equal the source's job pickles."""
    import json
    from mv_analysis import paper_models as PM
    models = {ds: r for ds, r in PM.resolve().items() if r["provisional"] and ds not in skip}
    root.mkdir(parents=True, exist_ok=True)
    (root / "refit_models.json").write_text(json.dumps(models, indent=1, default=str))
    groups = _refit_groups(models)
    new = {}  # (label, dataset key) -> seeds still to fit
    labels = []
    for lab, (pipes, extra, comp) in groups.items():
        cf = root / f"components_{lab.replace('/', '__')}.json"
        cf.write_text(json.dumps(comp))
        genes = sorted({models[d]["gene"] for d in models if models[d]["dataset_key"] in comp})
        if pipes == ALL_SUBRUNS["fgfr"]:
            genes = None  # one data set; the FGFR builder rejects a gene filter (stage 1 passed none)
        ks = sorted({k for v in comp.values() for k in v})
        prep(root / lab, pipes, genes, ks, n_boot, [*extra, "--components-file", str(cf)], strata=False)
        labels.append(lab)
        for ds, r in models.items():
            if r["dataset_key"] in comp:
                have = _fitted_seeds(r["source"], r["dataset_key"], r["config"])
                new[(lab, r["dataset_key"])] = sorted(set(range(n_boot)) - have)

    # regenerated jobs on 3 seeds the source already fitted, for refit_check
    import pickle
    check = []
    for (lab, key), seeds in new.items():
        have = sorted(set(range(n_boot)) - set(seeds))
        want = {have[0], have[len(have) // 2], have[-1]} if have else set()
        for a in sorted((root / lab / "jobs").glob("array_*.pkl")):
            with open(a, "rb") as f:
                check += [j for j in pickle.load(f) if j["dataset_name"] == key and j["bootstrap_seed"] in want]
    with open(root / "refit_check_jobs.pkl", "wb") as f:
        pickle.dump(check, f)

    def _keep(j):
        lab = j["condition"].rsplit("/", 1)[0]
        seeds = new.get((lab, j["dataset_name"]))
        if seeds is None or j["bootstrap_seed"] not in seeds:
            return False
        want = f"jobs_{groups[lab][2][j['dataset_name']][0]}c_unc"
        for k in [k for k in j if k.startswith("jobs_")]:
            if k != want:
                j[k] = []
        j["num_fits_total"] = len(j.get(want) or [])
        return bool(j.get(want))
    merge(root, labels, n_boot, keep=_keep)


def _same(a, b):
    import numpy as np
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fc" or b.dtype.kind in "fc":
            return bool(np.allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True))
        return bool(np.array_equal(a, b))
    return a == b


_JOB_IGNORE = {"save_dir", "condition", "num_fits_total"}


def _job_view(j, config):
    """A job without its paths, tags and log-only flags (log_prefix; verbose_overlap,
    which prepare sets on seed 0 at a job's first K), keeping only the picked K's fits."""
    out = {k: v for k, v in j.items() if k not in _JOB_IGNORE and not k.startswith("jobs_")}
    out["fits"] = [{**f, "kwargs": {k: v for k, v in f["kwargs"].items()
                                    if k not in ("log_prefix", "verbose_overlap")}}
                   for f in j.get(f"jobs_{config}", [])]
    fo = dict(out.get("fit_options") or {})
    fo.pop("components_by_dataset", None)
    out["fit_options"] = fo
    return out


def refit_check(root):
    """Regenerated-vs-source equality for each refit pick on the 3 seeds the
    source already fitted that refit saved (first, middle, last): same data
    split, fit options, starts and fit seeds, so the new seeds extend the
    source run exactly."""
    import json
    import pickle
    models = json.loads((root / "refit_models.json").read_text())
    with open(root / "refit_check_jobs.pkl", "rb") as f:
        regen = pickle.load(f)
    bad = 0
    for ds, r in sorted(models.items()):
        cond_dir = Path(r["source"])
        # the merged root: the nearest parent whose jobs/ still holds the array pickles
        # (per-condition jobs/ dirs keep only their index once merge collects them)
        sroot = cond_dir.parent
        while not any((sroot / "jobs").glob("array_*.pkl")):
            sroot = sroot.parent
        src_cond = str(cond_dir.relative_to(sroot))
        new = {j["bootstrap_seed"]: j for j in regen if j["dataset_name"] == r["dataset_key"]}
        src = {}
        for a in sorted((sroot / "jobs").glob("array_*.pkl")):
            with open(a, "rb") as f:
                for j in pickle.load(f):
                    if (j["dataset_name"] == r["dataset_key"] and j["condition"] == src_cond
                            and j["bootstrap_seed"] in new):
                        src[j["bootstrap_seed"]] = j
        if not new:
            print(f"{ds}: no regenerated check jobs")
            bad += 1
        for s in sorted(new):
            if s not in src:
                print(f"{ds} seed {s}: not in the source job pickles ({sroot}, {src_cond})")
                bad += 1
                continue
            a, b = _job_view(src[s], r["config"]), _job_view(new[s], r["config"])
            if not _same(a, b):
                diff = sorted(k for k in set(a) | set(b) if not _same(a.get(k), b.get(k)))
                print(f"{ds} seed {s}: DIFFERS in {diff}")
                bad += 1
        print(f"{ds}: checked seeds {sorted(new)} against {src_cond}")
    print(f"refit_check: {bad} problems")
    return bad


if __name__ == "__main__":
    which = sys.argv[1]
    root = Path(sys.argv[2])
    if which == "refit":
        # refit <root> [n_bootstraps=100]: 100b refits of the provisional paper picks
        refit(root, n_boot=int(sys.argv[3]) if len(sys.argv) > 3 else 100)
        sys.exit(0)
    if which == "refit_check":
        sys.exit(1 if refit_check(root) else 0)
    if which == "sim":
        # sim <root> <sim_dir> <strata components|none> <standard components|none> <reps> [settings ...]
        sim(root, sys.argv[3], {"strata": sys.argv[4], "standard": sys.argv[5]}, int(sys.argv[6]),
            tuple(sys.argv[7:]) or ("main", "ovl_mid", "ovl_high"))
    elif which == "combine":
        # combine <root> <prefix>=<bundle root> ... (use "=<bundle root>" for no prefix)
        combine(root, [tuple(a.split("=", 1)) for a in sys.argv[3:]])
    elif which == "kscreen":
        # kscreen <root> <strata K file> <standard K file>: the 2026-12-01 screen arms
        # (K = 6 on every flagged dataset; K = 7 on F9 / MSH2 combined and TSC2;
        # Gaussian-only K = 8 and 16 on both TP53 sets (Ross; the Gaussian restart
        # already wins 82-96% of TP53 stage-1 bootstraps on held-out likelihood).
        # Row balance 0.5 / 1 at the picked K where it changes anything.)
        comp = {"strata": sys.argv[3], "standard": sys.argv[4]}
        k6 = [d for v in SCREEN_FLAGGED.values() for d in v]
        tp53 = ["TP53_combined_mv", "TP53_tp53_mv"]
        # row balance is a no-op on MSH2 / F9 combined (no readout under 25% coverage)
        bal = [d for v in SCREEN_FLAGGED.values() for d in v if d not in ("MSH2_combined_mv", "F9_combined_mv")]
        kscreen(root, comp, {"k6": ([6], None, k6),
                             "k7": ([7], None, ["F9_combined_mv", "MSH2_combined_mv", "TSC2_tsc2_mv"]),
                             "gauss8": ([8], None, tp53, ["--gaussian-only"]),
                             "gauss16": ([16], None, tp53, ["--gaussian-only"]),
                             "bal05": (None, 0.5, bal), "bal10": (None, 1.0, bal)})
    elif which == "stage2":
        # stage2 <root> <strata K file> <standard K file> <stage-1 root>: picked K at
        # 100 bootstraps minus the screen datasets and the fits stage 1 already has
        import gzip
        import json
        have = set()
        for f in Path(sys.argv[5]).glob("*/*/tau_0.1/bootstrap_results.json.gz"):
            cond = str(f.parent.relative_to(sys.argv[5]))
            with gzip.open(f, "rt") as fh:
                for ds, boots in json.load(fh).items():
                    for seed, cfgs in boots.items():
                        have.update((cond, ds, int(seed), int(c.split("c")[0])) for c in cfgs)
        flagged = [d for v in SCREEN_FLAGGED.values() for d in v]
        stage2(root, {"strata": sys.argv[3], "standard": sys.argv[4]}, exclude=flagged, have=have)
    elif which == "staged":
        # staged <root> [n_bootstraps=50] [K,K,...=3,4,5,6]: staged all-assayed on the integrated MV datasets
        a = sys.argv[3:]
        staged(root, n_boot=int(a[0]) if a else 50, ks=[int(k) for k in a[1].split(",")] if len(a) > 1 else None)
    elif which == "labelseq_tier":
        # labelseq_tier <root> <tier> [n_bootstraps=200]
        labelseq_tier(root, LABELSEQ_TIERS_20261202[int(sys.argv[3])],
                      n_boot=int(sys.argv[4]) if len(sys.argv) > 4 else 200)
    elif which == "labelseq":
        # labelseq <root> [n_bootstraps=50] [K,K,...=3,4,5,6] [arm,arm,...=all] [GENE,GENE,...=the 11]
        a = sys.argv[3:]
        genes = a[3].split(",") if len(a) > 3 else None
        labelseq(root, n_boot=int(a[0]) if a else 50,
                 ks=[int(k) for k in a[1].split(",")] if len(a) > 1 else None,
                 arms=a[2].split(",") if len(a) > 2 else None, genes=genes,
                 strata_test={g: v for g, v in LABELSEQ_PICKS_20261201.items() if not genes or g in genes})
    elif which in ("production", "production_standard"):
        # production <root> <components|none> "<scheme args>" [n_bootstraps=100]
        production(root, Path(sys.argv[3]), sys.argv[4], strata=which == "production",
                   n_boot=int(sys.argv[5]) if len(sys.argv) > 5 else 100)
    else:
        {"bootscheme": bootscheme, "kdiag": kdiag, "kdiag_standard": lambda r: kdiag(r, strata=False, refit_strata=KDIAG_STRATA_REFIT),
         "standard": standard, "standard_n5": standard_n5, "standard_sample": standard_sample}[which](root)

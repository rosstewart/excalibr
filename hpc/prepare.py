#!/usr/bin/env python3
"""
ExCALIBR job manifest generator — unified entry point.

Sub-commands
------------
  default       Univariate Scoreset from integrated TSV (ClinVar-versioned)
  mavedb        Univariate Scoreset.from_mavedb (MaveDB / label-seq CSV)
  basicscoreset Univariate BasicScoreset from CSV with sample_assignments column
  multivariate  MultiScoreset for multi-assay genes (--gene-set selects the
                ingestion source: integrated [default] / fgfr / tp53 /
                labelseq / card11 / tsc2 / combined)
  predictor-mv  BasicMultiScoreset for predictor-score data
  mv_all        Merge FGFR/TP53/LABEL-seq/CARD11/TSC2/predictor-mv/combined (--pipelines
                selects which, in priority order) into ONE job array/manifest

Usage
-----
  python hpc/prepare.py default       --output-dir DIR [options]
  python hpc/prepare.py mavedb        --output-dir DIR --score-cols COL ... [options]
  python hpc/prepare.py basicscoreset --output-dir DIR [--dataframe F | --data-dir D]
  python hpc/prepare.py multivariate  --output-dir DIR [options]
  python hpc/prepare.py predictor-mv  --output-dir DIR --data-dir D [options]
  python hpc/prepare.py mv_all        --output-dir DIR [--pipelines ... ] [options]

After running, submit with:
  bash hpc/submit_array.sh <output_dir>
"""

import copy
import sys
import os
import json
import glob
import pickle
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import matplotlib
matplotlib.set_loglevel("warning")

# ── Repo root on sys.path so src/ imports work regardless of cwd ──────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# ── Default hyperparameters ───────────────────────────────────────────────────
_DEFAULT_N_BOOTSTRAPS = 1000
_DEFAULT_NUM_FITS = 100

# (n_bootstraps, fits_per_bootstrap) shorthands for `default`/`pillar_project`
# mode's --preset. Duplicated from run_pipeline.py's BOOTSTRAP_PRESETS (not
# imported -- run_pipeline.py pulls in src.assay_calibration.pipeline at
# module level, ~800 MB, which this module deliberately avoids at argparse
# time; see _parse_seed's docstring above). Keep in sync with that dict.
_BOOTSTRAP_PRESETS = {
    "light": (20, 8),
    "medium": (100, 8),
    "large": (500, 8),
    "xl": (1000, 8),
    "finest": (1000, 100),
}


def _available_memory_mb() -> float:
    """Return available system memory in MB (Linux /proc/meminfo MemAvailable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024   # kB → MB
    except OSError:
        pass
    # macOS / other: rough estimate from sysconf
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / 1024 / 1024 * 0.5   # assume 50% free
    except Exception:
        return 8192   # 8 GB safe fallback


def _estimate_worker_mb(df_slice: "pd.DataFrame | None" = None) -> int:
    """Estimate peak RSS per worker in MB.

    Each worker imports src.assay_calibration (~800 MB) and holds one dataset
    slice (typically a few hundred rows — negligible).  The bulk is the import.
    """
    base_mb = 800
    if df_slice is not None:
        # Rough in-memory size of the slice (bytes → MB), with 3× pandas overhead
        try:
            slice_mb = df_slice.memory_usage(deep=True).sum() / 1024 / 1024 * 3
            return int(base_mb + slice_mb)
        except Exception:
            pass
    return base_mb + 50   # generous slice overhead default


def _resolve_n_jobs(n_jobs: int, sample_slice: "pd.DataFrame | None" = None) -> int:
    """Cap n_jobs by both available CPUs and available memory."""
    # CPU cap
    if n_jobs == -1:
        try:
            cpu_cap = len(os.sched_getaffinity(0))
        except AttributeError:
            cpu_cap = os.cpu_count() or 1
    else:
        cpu_cap = n_jobs

    # Memory cap
    try:
        avail_mb = _available_memory_mb()
        worker_mb = _estimate_worker_mb(sample_slice)
        mem_cap = max(1, int(avail_mb * 0.85 / worker_mb))
        resolved = min(cpu_cap, mem_cap)
        print(f"Workers: {resolved}  "
              f"(CPU cap: {cpu_cap}, "
              f"memory cap: {mem_cap} "
              f"[{avail_mb:,.0f} MB avail / ~{worker_mb} MB per worker])")
        return resolved
    except Exception:
        return cpu_cap


# =============================================================================
# Shared helpers
# =============================================================================

def _strip_minimal(job: dict) -> dict:
    out = {k: job[k] for k in (
        "job_id", "bootstrap_seed", "fit_idx", "num_components",
        "constrained", "init_method", "init_constraint_adjustment", "kwargs",
        "nominal_latent_q",
    )}
    # greedy_restarts (Fit.generate_fit_jobs) tags a seed job with metadata
    # hpc/run_array_task.py needs to drive that mode's further candidate
    # rounds -- absent for every other job, so this is a no-op elsewhere.
    if "greedy_meta" in job:
        out["greedy_meta"] = job["greedy_meta"]
    return out


def _count_eventual_fits(minimal_jobs: list) -> int:
    """Total fits one label's job list will eventually run.

    Equal to len(minimal_jobs) unless greedy_restarts tagged some of them:
    a q1/q2 job under that scheme is only a SEED (Fit.generate_fit_jobs emits
    exactly one per mode), and hpc/run_array_task.py generates its
    `n_slots` further candidates at execution time -- so the literal list
    length would undercount, and run_array_task.py's `remaining` bookkeeping
    (seeded from this total) would fire prematurely and drop every candidate
    past the seed. Counted analytically here instead. This is an upper
    bound: a slot whose flipped pattern is out of range (K=4, q=2) is skipped
    at run time (run_array_task.py deducts it then).
    """
    total = 0
    for j in minimal_jobs:
        gm = j.get("greedy_meta")
        if gm is not None and gm["mode"] != "gaussian":
            total += 1 + gm.get("n_slots", 0)
        else:
            total += 1
    return total


def _shared_data(jobs: list) -> dict | None:
    if not jobs:
        return None
    j = jobs[0]
    out = {
        "train_observations": j["train_observations"],
        "train_sample_assignments": j["train_sample_assignments"],
        "val_observations": j["val_observations"],
        "val_sample_assignments": j["val_sample_assignments"],
        "val_variant_indices": j["val_variant_indices"],
    }
    # component_pool / staged init (opt-in, Fit._attach_pool_info): shared per bootstrap
    for k in ("pool_cfg", "train_membership", "val_membership", "train_variant_indices"):
        if k in j:
            out[k] = j[k]
    return out


def _tp53_default_kawoligo_mode():
    from src.assay_calibration.multivariate_data.tp53 import DEFAULT_KAWOLIGO_MODE
    return DEFAULT_KAWOLIGO_MODE


# Set from --packing in main(); read by _save_manifest (module-level so the
# many existing _save_manifest call sites need no change).
_PACK_OPTS = {"packing": "balanced"}


def _save_manifest(output_dir: str, all_jobs: list, target_array_size, n_bootstraps: int,
                   extra_index_fields: dict | None = None) -> tuple[int, int]:
    """Write jobs/array_NNNN.pkl, jobs/job_index.json and jobs/costs.json.

    target_array_size N gives ceil(total / ceil(total / N)) array files as
    before. Which compact jobs share a file (--packing): "balanced"
    (default) evens out estimated work (hpc/packing.py), heaviest first;
    "contiguous" is the legacy consecutive slicing. This is only the default
    layout: submit_array.sh TASKS=<n|auto> builds a layout for the machine
    at submission (hpc/make_layout.py) from jobs/costs.json. Placement is
    scheduling only: CPU-path fit results are bitwise unchanged. global_idx
    is always a job's position in all_jobs (so condition job_index_range
    fields keep their meaning under any layout).
    """
    jobs_dir = os.path.join(output_dir, "jobs")
    os.makedirs(jobs_dir, exist_ok=True)

    total_jobs = len(all_jobs)
    from hpc import packing as _packing
    costs = [_packing.cjob_fit_costs(c) for c in all_jobs]
    jobs_per_array = max(1, -(-total_jobs // int(target_array_size)))
    n_tasks = (total_jobs + jobs_per_array - 1) // jobs_per_array
    mode = _PACK_OPTS["packing"]
    if mode == "contiguous":
        bins = _packing.contiguous(total_jobs, jobs_per_array)
    else:
        bins = _packing.assign(costs, n_tasks)
    print(f"\nDefault array layout ({mode}; submit_array.sh TASKS=... re-lays it out at submission):")
    print(f"  Jobs per array task : up to {max((len(b) for b in bins), default=1)}")
    num_arrays = len(bins)
    print(f"  Number of array tasks: {num_arrays}")

    job_index = []
    print("\nSaving job files...")
    for array_idx, members in enumerate(bins):
        array_jobs = [all_jobs[i] for i in members]
        with open(os.path.join(jobs_dir, f"array_{array_idx:04d}.pkl"), "wb") as f:
            pickle.dump(array_jobs, f)
        for local_idx, (gidx, job) in enumerate(zip(members, array_jobs)):
            entry = {
                "array_idx": array_idx,
                "local_idx": local_idx,
                "global_idx": gidx,
                "dataset_name": job["dataset_name"],
                "bootstrap_seed": job["bootstrap_seed"],
                "num_fits_total": job["num_fits_total"],
            }
            # propagate optional fields (gene, n_dimensions, etc.)
            for field in ("gene", "n_dimensions"):
                if field in job:
                    entry[field] = job[field]
            job_index.append(entry)

    index: dict = {
        "total_jobs": total_jobs,
        "num_arrays": num_arrays,
        "jobs_per_array": jobs_per_array,
        "n_bootstraps": n_bootstraps,
        "job_index": job_index,
    }
    index["packing"] = mode
    if extra_index_fields:
        index.update(extra_index_fields)

    index_file = os.path.join(jobs_dir, "job_index.json")
    with open(index_file, "w") as f:
        json.dump(index, f, indent=2)
    print(f"Job index saved to   : {index_file}")
    # Per-compact-job fit-cost estimates (hpc/packing.py), so hpc/make_layout.py
    # can lay the tasks out at submission time (task count, CPUs, concurrency
    # are machine choices) without loading any job pickle.
    loc = {e["global_idx"]: (e["array_idx"], e["local_idx"]) for e in job_index}
    with open(os.path.join(jobs_dir, "costs.json"), "w") as f:
        json.dump({"model": "hpc/packing.py v1",
                   "jobs": [{"global_idx": g, "array_idx": loc[g][0], "local_idx": loc[g][1],
                             "fit_costs": [round(c, 3) for c in costs[g]]} for g in range(total_jobs)]}, f)

    dataset_names = sorted({e["dataset_name"] for e in job_index})
    datasets_file = os.path.join(output_dir, "datasets.txt")
    with open(datasets_file, "w") as f:
        f.write("\n".join(dataset_names) + "\n")
    print(f"Dataset list saved to: {datasets_file}")

    return total_jobs, num_arrays


def _print_next_steps(output_dir: str, total_jobs: int, num_arrays: int,
                      calibration_flags: str | None = None) -> None:
    slurm_dir = str(_SCRIPT_DIR)
    print(f"\n{'='*80}")
    print("Setup complete!")
    print(f"{'='*80}")
    print(f"  Total consolidated jobs : {total_jobs:,}")
    print(f"  Array tasks             : {num_arrays:,}")
    print(f"\nNext steps:")
    print(f"  1. Submit:    bash {slurm_dir}/submit_array.sh {output_dir}")
    print(f"     Override SLURM params via env vars, e.g.:")
    print(f"     SLURM_MEM=8G SLURM_CPUS=24 bash {slurm_dir}/submit_array.sh {output_dir}")
    print(f"  2. Monitor:   python {slurm_dir}/count_bootstraps.py {output_dir}")
    print(f"  3. Aggregate: python {slurm_dir}/aggregate_results.py {output_dir}")
    print(f"  4. Logs:      {output_dir}/logs/")
    if calibration_flags:
        print(f"  5. Calibrate: python run_igvf_batch.py --precomputed-fits <aggregated results> "
              f"{calibration_flags} ...")
    print(f"\nSee hpc/README.md for full workflow and tunable parameters.")


# =============================================================================
# Mode: default / mavedb  (univariate Scoreset)
# =============================================================================

DEFAULT_MASTER_SEED = 0  # keep in sync with fit_utils.fit.DEFAULT_MASTER_SEED


def _parse_seed(s: str):
    """argparse type= for --seed. Deliberately duplicated (not imported) from
    src.assay_calibration.pipeline.config.parse_master_seed -- this module
    avoids top-level src.assay_calibration imports (~800 MB per worker, see
    the module docstring) so argparse setup in the parent process stays
    light; the 4 generate_fit_jobs call sites this feeds already do their own
    lazy `from ...fit_utils.fit import Fit` inside each worker function.
    """
    if s.lower() in ("none", "random"):
        return None
    return int(s)


def _requires_2018(df: pd.DataFrame, dataset: str) -> bool:
    from src.assay_calibration.data_utils.ingestion import uses_clinvar_2018
    return uses_clinvar_2018(df[df["Dataset"] == dataset]["Gene"].iloc[0])


def _resolve_dataset_filter(args, df: "pd.DataFrame | None" = None) -> "set[str] | None":
    """Union of --datasets, --datasets-file, and --genes, or None if none of
    them were given (meaning: no filter, process every dataset in
    --dataframe). --genes requires df (to look up its Gene column) since,
    unlike the other two, it names genes rather than exact Dataset values."""
    names: "set[str]" = set()
    if getattr(args, "datasets", None):
        names.update(args.datasets)
    datasets_file = getattr(args, "datasets_file", None)
    if datasets_file:
        with open(datasets_file) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    names.add(line)
    genes = getattr(args, "genes", None)
    if genes:
        upper = {g.upper() for g in genes}
        gene_col = df["Gene"].astype(str)
        matched = df.loc[gene_col.str.upper().isin(upper), "Dataset"].unique()
        found_upper = {g.upper() for g in gene_col.unique()}
        missing = sorted(g for g in genes if g.upper() not in found_upper)
        if missing:
            print(f"  WARNING: {len(missing)} requested gene(s) not found in "
                  f"--dataframe's Gene column: {missing}")
        names.update(matched)
    return names or None


def _components_from_config(config_file: str | None, new_to_old: dict, complement: bool = False) -> dict:
    """Return {dataset_name → [component_ints]} from a config JSON.

    If complement=True, return the component(s) NOT pinned by the config
    entry instead (e.g. config pins 2c → return [3]; config pins "all" →
    return []). Datasets with no config entry at all are unaffected by
    complement (still [2, 3]) since nothing is pinned for them either way.
    """
    if config_file is None:
        config_file = str(_REPO_ROOT / "src" / "igvf_configs" / "dataset_configs_jan_2026.json")
    with open(config_file) as f:
        cfg = json.load(f)

    def lookup(dataset_name):
        entry = cfg.get(dataset_name)
        if entry is None:
            base = dataset_name.removesuffix("_clinvar_2018")
            old = new_to_old.get(base)
            if old is not None:
                key = old + ("_clinvar_2018" if dataset_name.endswith("_clinvar_2018") else "")
                entry = cfg.get(key)
        if entry is None:
            return [2, 3]
        # Two config schemas in the wild: dict entries (current, e.g.
        # dataset_configs_jul_2026.json: {"n_c": "2c", "benign_method": "avg"})
        # and older list/tuple entries (e.g. ["3c", "avg", {...}]) where the
        # n_c token is the first element. Same "n_c" extraction as
        # analysis/discovery.py's _parse_dataset_config_entry.
        n_c = str(entry.get("n_c", "3c")) if isinstance(entry, dict) else str(entry[0])
        configured = [2, 3] if n_c == "all" else [int(n_c[0])]
        if complement:
            return sorted(set([2, 3]) - set(configured))
        return configured

    return lookup


def _parse_plp_subsample_n(v):
    if v is None or v == "missense":
        return v
    return int(v)


def _expected_onehot_counts(sample_assignments):
    """Expected per-sample row counts after makeOneHot (each multi-label row goes
    to one of its m samples uniformly at random): sum over members of 1/m."""
    sa = np.asarray(sample_assignments, dtype=float)
    m = sa.sum(axis=1, keepdims=True)
    return (sa / np.maximum(m, 1.0)).sum(axis=0)


def _composition_sample_weights(df_ds, kw, ds, plp_weight, extra_sample_pull, dataset_name):
    """sample_proportions (+ anchor_weight_scale) for the control-composition
    experiments, or {} (unweighted, production behaviour).

    plp_weight="all_plp": the P/LP sample's total M-step pull is set to that of the
    unrestricted all-variant-type P/LP sample (so a missense-only or subsampled
    P/LP sample keeps the same leverage on the shared components).
    extra_sample_pull="plp_all" / "plp": the extra (e.g. PTV) sample's total pull is
    set to that of the all-type P/LP sample / the P/LP sample as used.
    Totals are expected counts after the per-bootstrap one-hot assignment; every
    other sample keeps its own expected count, so its per-row weight stays ~1.
    """
    if plp_weight in (None, "none") and extra_sample_pull in (None, "full"):
        return {}
    from src.assay_calibration.data_utils.dataset import Scoreset
    names = [n for n, c in zip(ds.sample_names, ds.sample_counts) if c > 0]
    props = _expected_onehot_counts(ds.sample_assignments)
    plp = "Pathogenic/Likely Pathogenic"
    ref_kw = {k: v for k, v in kw.items()
              if k not in ("missense_plp_only", "plp_subsample_n", "plp_subsample_seed",
                           "missense_controls_only")}
    ref = Scoreset(df_ds, **ref_kw)
    ref_names = [n for n, c in zip(ref.sample_names, ref.sample_counts) if c > 0]
    n_all = _expected_onehot_counts(ref.sample_assignments)[ref_names.index(plp)] if plp in ref_names else None
    if plp_weight == "all_plp" and plp in names and n_all is not None:
        props[names.index(plp)] = n_all
    extra = [i for i, n in enumerate(names) if n not in
             (plp, "Benign/Likely Benign", "gnomAD", "population", "Synonymous")]
    if extra and extra_sample_pull == "plp_ptv" and plp in ref_names:
        # pull of the PTV P/LP rows in the unrestricted P/LP sample (P/LP rows that are
        # also members of the extra PTV sample), so PTVs carry the leverage the
        # nonsense/frameshift P/LP had in the all-type fit, in their own sample
        rn = ref_names
        ext = [i for i, n in enumerate(rn) if n not in
               (plp, "Benign/Likely Benign", "gnomAD", "population", "Synonymous")]
        rsa = np.asarray(ref.sample_assignments, bool)
        target = float((rsa[:, rn.index(plp)] & rsa[:, ext].any(axis=1)).sum()) if ext else None
        if target:
            for i in extra:
                props[i] = target
    if extra and extra_sample_pull in ("plp_all", "plp"):
        target = n_all if extra_sample_pull == "plp_all" else (props[names.index(plp)] if plp in names else None)
        if target is not None:
            for i in extra:
                props[i] = target
    print(f"  {dataset_name}: sample_proportions "
          + ", ".join(f"{n}={p:.1f}" for n, p in zip(names, props)))
    return {"sample_proportions": props.tolist(), "anchor_weight_scale": True}


def _process_default_dataset(df_ds, dataset, output_dir, N_BOOTSTRAPS, NUM_FITS,
                              clinvar_release, selected_components, population_type,
                              force_gaussian=False, default_release="2025",
                              master_seed=DEFAULT_MASTER_SEED,
                              spliceai_threshold=0.2, vep_splice_filter=True,
                              missense_controls_only=False, extra_sample=None,
                              missense_plp_only=False, plp_subsample_n=None, plp_subsample_seed=0,
                              plp_weight="none", extra_sample_pull="full",
                              em_accelerator="none", squarem_warmup_rel_tol=None,
                              ingestion=None):
    from src.assay_calibration.data_utils.dataset import Scoreset
    from src.assay_calibration.data_utils.ingestion import fit_input_record, get_profile
    from src.assay_calibration.fit_utils.fit import Fit

    dataset_name = dataset if clinvar_release == default_release else f"{dataset}_clinvar_{clinvar_release}"
    save_dir = os.path.join(output_dir, dataset_name)

    if selected_components is None:
        selected_components = [2, 3]
    elif not selected_components:
        print(f"  {dataset_name} skipping: no components to run "
              f"(already fully covered by --config-file; --complement-components)")
        return None
    print(f"  {dataset_name}: components={selected_components}")

    try:
        kw = dict(clinvar_release=clinvar_release, min_clinvar_star=1,
                   spliceai_threshold=spliceai_threshold, vep_splice_filter=vep_splice_filter)
        if population_type:
            kw["population_type"] = population_type
        if missense_controls_only:
            kw["missense_controls_only"] = True
        if extra_sample:
            kw["extra_sample"] = extra_sample
        if missense_plp_only:
            kw["missense_plp_only"] = True
        if plp_subsample_n is not None:
            kw["plp_subsample_n"] = plp_subsample_n
            kw["plp_subsample_seed"] = plp_subsample_seed
        if ingestion:
            kw.update(get_profile(ingestion["profile_name"]).scoreset_kwargs())
        ds = Scoreset(df_ds, **kw)
    except (ValueError, KeyError) as e:
        print(f"  {dataset_name} skipping: {e}")
        return None

    if sum(1 for _ in ds.samples) < 2:
        print(f"  {dataset_name} skipping: insufficient samples")
        return None

    weight_kw = _composition_sample_weights(df_ds, kw, ds, plp_weight, extra_sample_pull, dataset_name)
    # EXPERIMENTAL univariate SQUAREM (opt-in): the keys are added only when
    # requested, so default jobs are unchanged.
    if em_accelerator not in (None, "none"):
        weight_kw = {**(weight_kw or {}), "em_accelerator": em_accelerator}
        if squarem_warmup_rel_tol is not None:
            weight_kw["squarem_warmup_rel_tol"] = float(squarem_warmup_rel_tol)

    # Popped by run_default into the manifest; proves later that calibration
    # sees the input these fits were made from.
    fit_input = fit_input_record(ds, **ingestion) if ingestion else None
    fitter = Fit(ds)
    all_jobs = []
    for bs in range(N_BOOTSTRAPS):
        jobs_by_key = {}
        ref_jobs = None
        for nc in selected_components:
            jobs = fitter.generate_fit_jobs(
                component_range=[nc], bootstrap_seed=bs, master_seed=master_seed,
                check_monotonic=True, num_fits=NUM_FITS,
                force_gaussian=force_gaussian, **weight_kw)
            jobs_by_key[f"jobs_{nc}c"] = [_strip_minimal(j) for j in jobs]
            if ref_jobs is None:
                ref_jobs = jobs

        cjob = {
            "dataset_name": dataset_name,
            "dataset_file": "",
            "save_dir": save_dir,
            "bootstrap_seed": bs,
            "shared_data": _shared_data(ref_jobs or []),
            "num_fits_total": sum(len(v) for v in jobs_by_key.values()),
        }
        cjob.update(jobs_by_key)
        cjob["fit_input"] = fit_input
        all_jobs.append(cjob)

    return all_jobs


def _process_mavedb_dataset(df_gene, gene, score_col, dataset_col, output_dir,
                             N_BOOTSTRAPS, NUM_FITS, selected_components,
                             population_type, regularization_type, splice_measure,
                             master_seed=DEFAULT_MASTER_SEED):
    from src.assay_calibration.data_utils.dataset import Scoreset
    from src.assay_calibration.fit_utils.fit import Fit

    dataset_name = f"{gene}_{score_col.replace(' ', '_')}"
    save_dir = os.path.join(output_dir, dataset_name)

    if selected_components is None:
        selected_components = [2, 3]
    print(f"  {dataset_name}: components={selected_components}")

    try:
        kw = {}
        if population_type:
            kw["population_type"] = population_type
        if regularization_type:
            kw["regularization_type"] = regularization_type
        ds = Scoreset.from_mavedb(
            df_gene,
            dataset_col=dataset_col,
            score_col=score_col,
            splice_measure=splice_measure,
            **kw,
        )
    except (ValueError, KeyError) as e:
        print(f"  {dataset_name} skipping: {e}")
        return None

    if sum(1 for _ in ds.samples) < 2:
        print(f"  {dataset_name} skipping: insufficient samples")
        return None

    fitter = Fit(ds)
    all_jobs = []
    for bs in range(N_BOOTSTRAPS):
        jobs_by_key = {}
        ref_jobs = None
        for nc in selected_components:
            jobs = fitter.generate_fit_jobs(
                component_range=[nc], bootstrap_seed=bs, master_seed=master_seed,
                check_monotonic=True, num_fits=NUM_FITS)
            jobs_by_key[f"jobs_{nc}c"] = [_strip_minimal(j) for j in jobs]
            if ref_jobs is None:
                ref_jobs = jobs

        cjob = {
            "dataset_name": dataset_name,
            "dataset_file": "",
            "save_dir": save_dir,
            "bootstrap_seed": bs,
            "shared_data": _shared_data(ref_jobs or []),
            "num_fits_total": sum(len(v) for v in jobs_by_key.values()),
        }
        cjob.update(jobs_by_key)
        all_jobs.append(cjob)

    return all_jobs


def run_default(args):
    from src.assay_calibration.data_utils.dataset import Scoreset
    from src.assay_calibration.fit_utils.fit import Fit

    preset_n_bootstraps, preset_num_fits = _BOOTSTRAP_PRESETS[args.preset]
    N_BOOTSTRAPS = args.n_bootstraps if args.n_bootstraps is not None else preset_n_bootstraps
    NUM_FITS = args.fits_per_bootstrap if args.fits_per_bootstrap is not None else preset_num_fits
    print(f"Bootstrap budget: preset={args.preset!r} -> n_bootstraps={N_BOOTSTRAPS}, "
          f"fits_per_bootstrap={NUM_FITS}")

    spliceai_threshold_str = str(args.spliceai_threshold).strip().lower()
    spliceai_threshold = None if spliceai_threshold_str == "none" else float(args.spliceai_threshold)
    vep_splice_filter = not args.disable_vep_splice_filter
    print(f"Splice filters: vep_splice_filter={vep_splice_filter}, spliceai_threshold={spliceai_threshold}")

    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    # "default" mode. "pillar_project" mode. (see main()) reuses this same
    # function with clinvar_default_release="2025" instead -- every dataset
    # that isn't forced to 2018 uses this release (2025 in both modes).
    default_release = getattr(args, "clinvar_default_release", "2025")

    from src.assay_calibration.data_utils.ingestion import file_sha256, resolve_profile
    try:
        profile, df_path = resolve_profile(getattr(args, "ingestion_profile", None), args.dataframe)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"Ingestion profile: {profile.name} (strip_plp_synonymous={profile.strip_plp_synonymous})  {df_path}")
    ingestion = {"profile_name": profile.name, "dataframe": df_path, "dataframe_sha256": file_sha256(df_path)}
    sep = "\t" if df_path.endswith((".tsv.gz", ".tsv")) else ","
    df = pd.read_csv(df_path, sep=sep, low_memory=False)

    if args.complement_components and args.components is not None:
        raise SystemExit("--complement-components cannot be combined with --components")
    if args.complement_components and args.config_file is None:
        raise SystemExit("--complement-components requires --config-file")

    # Component selection: explicit flag > config file > default [2, 3]
    if args.components is not None:
        _comp_for = lambda name: args.components  # noqa: E731
        print(f"Components: {args.components} (explicit --components)")
    elif args.config_file is not None:
        name_map_df = pd.read_csv("/data/ross/assay_calibration/dataframe/new_dataset_names.csv")
        new_to_old = dict(zip(name_map_df["New_names"], name_map_df["Old_names"]))
        _comp_for = _components_from_config(args.config_file, new_to_old,
                                             complement=args.complement_components)
        mode_desc = "complement of per-dataset config (only un-run n_c)" if args.complement_components \
            else "per-dataset from config"
        print(f"Components: {mode_desc} ({args.config_file})")
    else:
        _comp_for = lambda name: [2, 3]  # noqa: E731
        print("Components: [2, 3] for all datasets (no --config-file or --components given)")
    if getattr(args, "components_plus_one", False):
        _base_comp_for = _comp_for
        _comp_for = lambda name: sorted({c + 1 for c in (_base_comp_for(name) or [])})  # noqa: E731
        print("Components: +1 on every dataset's selection (--components-plus-one)")

    datasets = df.Dataset.unique()
    dataset_filter = _resolve_dataset_filter(args, df)
    if dataset_filter is not None:
        # --datasets/--datasets-file entries may carry the "_clinvar_2018"
        # suffix used for pipeline *output* naming (see _requires_2018
        # below) -- the raw Dataset column itself never does, so strip it
        # before matching.
        normalized_filter = {name.removesuffix("_clinvar_2018") for name in dataset_filter}
        missing = sorted(normalized_filter - set(datasets))
        if missing:
            print(f"  WARNING: {len(missing)} requested dataset(s) not found in "
                  f"--dataframe's Dataset column: {missing}")
        datasets = [ds for ds in datasets if ds in normalized_filter]
        print(f"Datasets: {len(datasets)} (filtered via --datasets/--datasets-file/"
              f"--genes to {len(datasets)} of {len(dataset_filter)} requested)")
    else:
        print(f"Datasets: {len(datasets)}")
    for ds in sorted(datasets):
        rel = "2018" if _requires_2018(df, ds) else default_release
        name = ds if rel == default_release else f"{ds}_clinvar_{rel}"
        print(f"  {name}: {_comp_for(name)}c")

    partitions = {ds: df[df["Dataset"] == ds] for ds in datasets}

    print("\nGenerating jobs...")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_process_default_dataset)(
            partitions[ds], ds, output_dir, N_BOOTSTRAPS, NUM_FITS,
            clinvar_release="2018" if _requires_2018(df, ds) else default_release,
            default_release=default_release,
            selected_components=_comp_for(
                ds if not _requires_2018(df, ds) else f"{ds}_clinvar_2018"
            ),
            population_type=args.population_type,
            force_gaussian=args.force_gaussian,
            master_seed=args.seed,
            spliceai_threshold=spliceai_threshold,
            vep_splice_filter=vep_splice_filter,
            missense_controls_only=getattr(args, "missense_controls_only", False),
            extra_sample=getattr(args, "extra_sample", None),
            missense_plp_only=getattr(args, "missense_plp_only", False),
            plp_subsample_n=_parse_plp_subsample_n(getattr(args, "plp_subsample_n", None)),
            plp_subsample_seed=getattr(args, "plp_subsample_seed", 0),
            plp_weight=getattr(args, "plp_weight", "none"),
            extra_sample_pull=getattr(args, "extra_sample_pull", "full"),
            em_accelerator=getattr(args, "em_accelerator", "none"),
            squarem_warmup_rel_tol=getattr(args, "squarem_warmup_rel_tol", None),
            ingestion=ingestion,
        )
        for ds in datasets
    )

    all_jobs = [j for r in results if r for j in r]
    fit_inputs = {}
    for job in all_jobs:
        fit_inputs[job["dataset_name"]] = job.pop("fit_input")
    sample_settings = {
        "population_type": args.population_type,
        "missense_controls_only": bool(getattr(args, "missense_controls_only", False)),
        "extra_sample": getattr(args, "extra_sample", None),
        "missense_plp_only": bool(getattr(args, "missense_plp_only", False)),
        "plp_subsample_n": getattr(args, "plp_subsample_n", None),
        "plp_subsample_seed": getattr(args, "plp_subsample_seed", 0),
        "plp_weight": getattr(args, "plp_weight", "none"),
        "extra_sample_pull": getattr(args, "extra_sample_pull", "full"),
        "n_bootstraps": N_BOOTSTRAPS,
        "clinvar_default_release": default_release,
        "ingestion_profile": profile.name,
        "dataframe": df_path,
        "dataframe_sha256": ingestion["dataframe_sha256"],
        "strip_plp_synonymous": profile.strip_plp_synonymous,
        # Rounding of rule posteriors in the Tavtigian c search to use when
        # these fits are calibrated (run_igvf_batch.py
        # --tavtigian-posterior-decimals): pillar_project reproduces the
        # ExCALIBR manuscript ("3"); other modes use exact c ("none").
        "tavtigian_posterior_decimals": getattr(args, "tavtigian_posterior_decimals", "none"),
    }
    for job in all_jobs:
        job["tavtigian_posterior_decimals"] = sample_settings["tavtigian_posterior_decimals"]
    total_jobs, num_arrays = _save_manifest(output_dir, all_jobs, args.target_array_size, N_BOOTSTRAPS,
                                            extra_index_fields={"sample_settings": sample_settings,
                                                                "fit_inputs": fit_inputs})
    _print_next_steps(output_dir, total_jobs, num_arrays,
                      calibration_flags=(f"--ingestion-profile {profile.name} --clinvar-release {default_release} "
                                         f"--tavtigian-posterior-decimals {sample_settings['tavtigian_posterior_decimals']}"))


def run_mavedb(args):
    N_BOOTSTRAPS = _DEFAULT_N_BOOTSTRAPS
    NUM_FITS = _DEFAULT_NUM_FITS
    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    sep = "\t" if args.dataframe.endswith((".tsv.gz", ".tsv")) else ","
    df = pd.read_csv(args.dataframe, sep=sep, low_memory=False)

    genes = df[args.dataset_col].unique()
    combinations = [(gene, sc) for gene in sorted(genes) for sc in args.score_cols]
    print(f"MaveDB mode: {len(genes)} genes × {len(args.score_cols)} score cols = {len(combinations)} combinations")

    gene_partitions = {gene: df[df[args.dataset_col] == gene] for gene in genes}

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_process_mavedb_dataset)(
            gene_partitions[gene], gene, score_col, args.dataset_col, output_dir, N_BOOTSTRAPS, NUM_FITS,
            selected_components=args.components,
            population_type=args.population_type,
            regularization_type=args.regularization_type,
            splice_measure=args.splice_measure,
            master_seed=args.seed,
        )
        for gene, score_col in combinations
    )

    all_jobs = [j for r in results if r for j in r]
    total_jobs, num_arrays = _save_manifest(output_dir, all_jobs, args.target_array_size, N_BOOTSTRAPS)
    _print_next_steps(output_dir, total_jobs, num_arrays)


# =============================================================================
# Mode: basicscoreset  (univariate BasicScoreset)
# =============================================================================

def _load_basicscoreset_config(config_file: str) -> dict:
    """Load dataset_configs JSON → {dataset_name: {"n_c": int, ...}}."""
    with open(config_file) as f:
        raw = json.load(f)
    # **v must come first so the explicit int override wins
    return {k: {**v, "n_c": int(v["n_c"][0])} for k, v in raw.items()}


def _lookup_nc(dataset_name: str, cfg: dict, name_strip_re, fallback_components: list) -> list:
    """Return [nc] from config, stripping robustness suffix when needed.

    Tries in order:
      1. Exact match
      2. After stripping the robustness suffix (e.g. _ds4_s2, _disc0.10_s3)
      3. Stripped name + "_clinvar_2018" (for historic ClinVar-versioned keys)
      4. fallback_components
    """
    if cfg is None:
        return fallback_components

    for candidate in [
        dataset_name,
        name_strip_re.sub("", dataset_name) if name_strip_re else None,
        (name_strip_re.sub("", dataset_name) + "_clinvar_2018") if name_strip_re else None,
    ]:
        if candidate and candidate in cfg:
            return [cfg[candidate]["n_c"]]

    return fallback_components


def _process_basicscoreset_dataset(dataset_name, dataset_df, output_dir,
                                   N_BOOTSTRAPS, num_fits_by_nc, selected_components,
                                   master_seed=DEFAULT_MASTER_SEED, em_accelerator="none",
                                   squarem_warmup_rel_tol=None):
    from src.assay_calibration.data_utils.dataset import BasicScoreset
    from src.assay_calibration.fit_utils.fit import Fit

    save_dir = os.path.join(output_dir, dataset_name)

    max_idx = (
        dataset_df["sample_assignments"].dropna()
        .str.split(",").explode().astype(int).max()
    )
    all_cols = [str(i) for i in range(max_idx + 1)]
    onehot = (
        dataset_df["sample_assignments"]
        .str.get_dummies(sep=",")
        .reindex(columns=all_cols, fill_value=0)
        .astype(bool)
        .to_numpy()
    )

    try:
        ds = BasicScoreset(scores=dataset_df["score"], sample_assignments=onehot)
    except ValueError as e:
        print(f"  {dataset_name} skipping: {e}")
        return None

    n_samples = sum(1 for _ in ds.samples)
    if n_samples < 2:
        print(f"  {dataset_name} skipping: only {n_samples} sample(s)")
        return None
    fits_desc = ", ".join(f"{nc}c×{num_fits_by_nc.get(nc, num_fits_by_nc.get('default', 8))}"
                          for nc in selected_components)
    print(f"  {dataset_name}: {n_samples} samples, components=[{fits_desc}]")

    fitter = Fit(ds)
    all_jobs = []
    for bs in range(N_BOOTSTRAPS):
        jobs_by_key = {}
        ref_jobs = None
        for nc in selected_components:
            num_fits = num_fits_by_nc.get(nc, num_fits_by_nc.get("default", 8))
            # EXPERIMENTAL univariate SQUAREM (11/26/26): the key is added only
            # when requested, so default jobs are unchanged.
            _acc = {} if em_accelerator in (None, "none") else {"em_accelerator": em_accelerator}
            if _acc and squarem_warmup_rel_tol is not None:
                _acc["squarem_warmup_rel_tol"] = float(squarem_warmup_rel_tol)
            jobs = fitter.generate_fit_jobs(
                component_range=[nc], bootstrap_seed=bs, master_seed=master_seed,
                check_monotonic=True, num_fits=num_fits, **_acc)
            jobs_by_key[f"jobs_{nc}c"] = [_strip_minimal(j) for j in jobs]
            if ref_jobs is None:
                ref_jobs = jobs

        cjob = {
            "dataset_name": dataset_name,
            "dataset_file": "",
            "save_dir": save_dir,
            "bootstrap_seed": bs,
            "shared_data": _shared_data(ref_jobs or []),
            "num_fits_total": sum(len(v) for v in jobs_by_key.values()),
        }
        cjob.update(jobs_by_key)
        all_jobs.append(cjob)

    return all_jobs


def run_basicscoreset(args):
    import re
    N_BOOTSTRAPS = getattr(args, "n_bootstraps", _DEFAULT_N_BOOTSTRAPS)
    # Per-nc num_fits: 2^nc covers all lambda sign patterns exactly once.
    fits_3c = getattr(args, "fits_3c", 8)
    fits_2c = getattr(args, "fits_2c", 4)
    num_fits_by_nc = {2: fits_2c, 3: fits_3c, "default": fits_3c}

    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    # Config-file based per-dataset n_c lookup
    cfg = None
    name_strip_re = None
    if getattr(args, "config_file", None):
        cfg = _load_basicscoreset_config(args.config_file)
        print(f"Loaded per-dataset config from {args.config_file} ({len(cfg)} entries)")
    if getattr(args, "name_strip", None):
        name_strip_re = re.compile(args.name_strip)

    fallback_components = args.components or [2, 3]

    if args.data_dir is not None:
        paths = sorted(glob.glob(os.path.join(args.data_dir, "*.csv*")))
        partitions = {os.path.basename(p).split(".")[0]: pd.read_csv(p) for p in paths}
        print(f"Found {len(partitions)} CSV files in {args.data_dir}")
    else:
        sep = "\t" if args.dataframe.endswith((".tsv.gz", ".tsv")) else ","
        df = pd.read_csv(args.dataframe, sep=sep, low_memory=False)
        if "Dataset" not in df.columns:
            raise ValueError("--dataframe must have a 'Dataset' column or use --data-dir")
        partitions = {ds: df[df["Dataset"] == ds] for ds in df["Dataset"].unique()}
        print(f"Found {len(partitions)} datasets in {args.dataframe}")

    print(f"\nGenerating jobs for {len(partitions)} datasets "
          f"({N_BOOTSTRAPS} boots, fits/boot: 2c={fits_2c} 3c={fits_3c})...")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_process_basicscoreset_dataset)(
            name, df_ds, output_dir, N_BOOTSTRAPS, num_fits_by_nc,
            _lookup_nc(name, cfg, name_strip_re, fallback_components),
            master_seed=args.seed, em_accelerator=getattr(args, "em_accelerator", "none"),
            squarem_warmup_rel_tol=getattr(args, "squarem_warmup_rel_tol", None),
        )
        for name, df_ds in partitions.items()
    )

    all_jobs = [j for r in results if r for j in r]
    total_jobs, num_arrays = _save_manifest(output_dir, all_jobs, args.target_array_size, N_BOOTSTRAPS)
    _print_next_steps(output_dir, total_jobs, num_arrays)


# =============================================================================
# Mode: multivariate  (MultiScoreset for multi-assay genes)
# =============================================================================

def _discover_gene_groups(df, max_dimensions=None, manual_groups=None):
    if manual_groups is not None:
        all_datasets = set(df["Dataset"].unique())
        validated = {}
        for name, datasets in manual_groups.items():
            present = [d for d in datasets if d in all_datasets]
            missing = [d for d in datasets if d not in all_datasets]
            if missing:
                print(f"  Warning: {name} — missing: {missing}")
            if len(present) > 1:
                validated[name] = present
            else:
                print(f"  Warning: {name} — fewer than 2 valid datasets, skipping")
        return validated

    from src.assay_calibration.multivariate_data.common import is_derived_dataset
    gene_to_datasets = defaultdict(list)
    for _, row in df.groupby("Dataset")["Gene"].first().reset_index().iterrows():
        if is_derived_dataset(row["Dataset"]):
            continue
        gene_to_datasets[row["Gene"]].append(row["Dataset"])

    result = {}
    for gene, datasets in gene_to_datasets.items():
        if len(datasets) <= 1:
            continue
        if max_dimensions is not None and len(datasets) > max_dimensions:
            print(f"  {gene}: {len(datasets)} datasets > max_dimensions={max_dimensions}, skipping")
            continue
        result[gene] = sorted(datasets)
    return result


def _cluster_suffixed_label(dataset_label: str, cluster_idx: int) -> str:
    """Insert "_clusterN" (N = cluster_idx+1, 1-based; cluster_idx==0 keeps
    the label unsuffixed -- the most-informative cluster IS "the gene" for
    backward compatibility) right before the dataset label's "_mv" marker,
    so "BRCA2_mv" -> "BRCA2_cluster2_mv" and "BRCA2_mv_clinvar_2018" ->
    "BRCA2_cluster2_mv_clinvar_2018" (suffix inserted at the FIRST "_mv",
    not appended at the end, since some labels have trailing content after
    "_mv" already)."""
    if cluster_idx == 0:
        return dataset_label
    marker = "_mv"
    pos = dataset_label.find(marker)
    if pos == -1:
        return f"{dataset_label}_cluster{cluster_idx + 1}"
    return f"{dataset_label[:pos]}_cluster{cluster_idx + 1}{dataset_label[pos:]}"


_INTEGRATED_DF_CACHE = {}


def _integrated_df_cached(path=None):
    """The integrated dataframe, read once per process (strata annotation of
    functional MultiScoreset rows)."""
    from src.assay_calibration.multivariate_data.combined import DEFAULT_INTEGRATED_DATAFRAME
    path = path or DEFAULT_INTEGRATED_DATAFRAME
    if path not in _INTEGRATED_DF_CACHE:
        _INTEGRATED_DF_CACHE[path] = pd.read_csv(path, sep="\t", low_memory=False)
    return _INTEGRATED_DF_CACHE[path]


def sample_roles(ms):
    """Role of each column of ``ms.sample_assignments`` (empty samples are
    dropped there, so positions shift: a gene with no P/LP starts at B/LB, and
    TP53's empty synonymous placeholder moves RPV to column 3), from
    ``ms.sample_names``, which is aligned with it. Roles: "primary" (P/LP, or a
    phenotype sub-model's phenotype group), "pathogenic" (auxiliary pathogenic
    samples: phenotype groups, TP53 RPV), "benign", "population", "synonymous",
    "pool" (an unlabelled extra sample such as all_assayed / all_snv: neither
    pathogenic nor reference, so the pathogenic share leaves it at its count;
    before 2026-12-17 it fell through to "pathogenic", which made the share
    factor 1 in every all-assayed fit).
    """
    if getattr(ms, "strata_roles", None) is not None:  # fit_utils/strata.StrataView
        return list(ms.strata_roles)
    roles = []
    for name in ms.sample_names:
        n = str(name).lower()
        if "population" in n or "gnomad" in n:
            roles.append("population")
        elif "synonymous" in n:
            roles.append("synonymous")
        elif n == "b/lb" or "benign" in n:
            roles.append("benign")
        elif n in ("p/lp", "phenotype") or n.startswith("pathogenic"):
            roles.append("primary")
        elif n.startswith("all_"):  # unlabelled extra sample (--extra-sample all_assayed / all_snv / ...)
            roles.append("pool")
        else:
            roles.append("pathogenic")
    return roles


PREDICTOR_READOUTS = ("REVEL", "MutPred2", "AlphaMissense")  # computational scores: no assay noise


def noise_floor_variances(ms, min_n=20):
    """Per-readout measurement-noise variances for the covariance floor
    (cfusn update_steps._floor_gamma_at_noise): the robust variance
    (1.4826 * MAD)^2 of synonymous variants -- functionally wild-type, so
    their spread is the assay's noise -- or of B/LB when fewer than ``min_n``
    synonymous variants are observed on a readout. None if neither has
    ``min_n`` on any readout; readouts without an estimate are NaN (no floor
    on them). Computational predictor readouts (PREDICTOR_READOUTS) are never
    floored: they carry no measurement noise, and their benign spread is
    biological."""
    sa = np.asarray(ms.sample_assignments).astype(bool)
    X = np.asarray(ms.scores, dtype=float)
    roles = sample_roles(ms)
    out = []
    for j in range(X.shape[1]):
        var = None
        if str(ms.dataset_names[j]) in PREDICTOR_READOUTS:
            out.append(float("nan"))
            continue
        for role in ("synonymous", "benign"):
            cols = [i for i, r in enumerate(roles) if r == role]
            if not cols:
                continue
            x = X[sa[:, cols].any(axis=1), j]
            x = x[~np.isnan(x)]
            if len(x) >= min_n:
                var = float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)
                break
        out.append(var if var else float("nan"))
    return out if np.isfinite(out).any() else None


def noise_floor_covariance(ms, min_n=20):
    """Full measurement-noise covariance for the floor: the per-readout robust
    variances of noise_floor_variances, with robust correlations between
    floored readouts -- a 2-D minimum covariance determinant estimate on the
    variants observed on both readouts in the same reference sample
    (synonymous, else B/LB) when at least ``min_n`` such variants exist,
    otherwise 0 (independent noise). The correlation matrix is projected to
    the nearest valid one (eigenvalues clipped at 1e-6, unit diagonal).
    (p, p) list with NaN rows/columns for readouts without a floor, or None."""
    var = noise_floor_variances(ms, min_n=min_n)
    if var is None:
        return None
    from sklearn.covariance import MinCovDet
    var = np.asarray(var, dtype=float)
    F = np.flatnonzero(np.isfinite(var))
    sa = np.asarray(ms.sample_assignments).astype(bool)
    X = np.asarray(ms.scores, dtype=float)
    roles = sample_roles(ms)
    R = np.eye(len(F))
    for a in range(len(F)):
        for b in range(a + 1, len(F)):
            i, j = F[a], F[b]
            for role in ("synonymous", "benign"):
                cols = [c for c, r in enumerate(roles) if r == role]
                if not cols:
                    continue
                Z = X[sa[:, cols].any(axis=1)][:, [i, j]]
                Z = Z[~np.isnan(Z).any(axis=1)]
                if len(Z) >= min_n:
                    C = MinCovDet(random_state=0).fit(Z).covariance_
                    if C[0, 0] > 0 and C[1, 1] > 0:
                        R[a, b] = R[b, a] = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
                    break
    eig, vec = np.linalg.eigh(R)
    R = vec @ np.diag(np.maximum(eig, 1e-6)) @ vec.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    S = np.full((len(var), len(var)), np.nan)
    sd = np.sqrt(var[F])
    S[np.ix_(F, F)] = R * np.outer(sd, sd)
    return S.tolist()


def pathogenic_share_proportions(ms, tau):
    """sample_proportions for the pathogenic-share weighting, or None (unweighted).

    Pathogenic samples are P/LP plus the gene set's auxiliary pathogenic samples
    (CARD11 BENTA/CADINS, TP53 RPV, RET phenotype groups), identified by name
    (sample_roles). They are all scaled by one factor
    f = max(1, tau * reference / pathogenic), where reference is the total of
    whichever of B/LB, population and synonymous exist; nothing is ever
    down-weighted. Counts are over variants with at least one observed
    dimension. Returns None when tau is 0/None, there are no pathogenic or no
    reference samples, or f == 1 (the dataset already meets the share), so
    those jobs are byte-identical to unweighted ones.
    """
    if not tau:
        return None, 1.0
    sa = np.asarray(ms.sample_assignments).astype(bool)
    X = np.asarray(ms.scores, dtype=float)
    observed = ~np.isnan(X).all(axis=1) if X.ndim == 2 else ~np.isnan(X)
    n = sa[observed].sum(axis=0).astype(float)
    roles = sample_roles(ms)
    path_cols = [i for i, r in enumerate(roles) if r in ("primary", "pathogenic")]
    ref_cols = [i for i, r in enumerate(roles) if r in ("benign", "population", "synonymous")]
    n_path = n[path_cols].sum()
    n_ref = n[ref_cols].sum()
    if n_path == 0 or n_ref == 0:
        return None, 1.0
    f = max(1.0, tau * n_ref / n_path)
    if f == 1.0:
        return None, 1.0
    p = n.copy()
    p[path_cols] *= f
    return p.tolist(), f


def _generate_bootstrap_fit_jobs(ms, dataset_label, gene, save_dir, N_BOOTSTRAPS, NUM_FITS,
                                  component_range, constraint_modes, latent_q, init_strategy,
                                  min_overlap_rows=30, sample_balance_beta=None,
                                  sample_weight_transform=None,
                                  extra_cjob_fields=None, master_seed=DEFAULT_MASTER_SEED,
                                  greedy_restarts=False, pathogenic_share=None,
                                  fit_options=None):
    """Shared bootstrap x component x constraint job-generation loop, backed
    by Fit.generate_fit_jobs. Used by every multivariate pipeline in this
    file: the integrated-dataframe multi-assay genes (BRCA1/PTEN/MSH2/
    pillar-project), predictor-mv, and the FGFR/TP53/LABEL-seq/CARD11/
    combined gene-sets -- the only per-pipeline difference is how ``ms`` was
    built (see multivariate_data/*.py), not how jobs are generated from it.

    ``min_overlap_rows`` defaults to Fit.generate_fit_jobs's own default (30,
    i.e. unchanged behavior for the pre-existing integrated-dataframe
    pipeline). Callers standardizing on pattern_stratified_bootstrap's
    guarantee against sparse-dimension signal loss (FGFR/TP53/LABEL-seq/
    CARD11/predictor-mv/combined, per the consolidation plan) should pass
    ``min_overlap_rows=1`` explicitly.

    If ``ms``'s assay dimensions split into more than one disjoint,
    qualifying (>=2 dims) connected component under
    Fit._select_all_calibration_clusters, this fits EVERY qualifying
    cluster separately (not just the largest/most informative one, which is
    all that used to happen implicitly inside Fit.generate_fit_jobs) --
    confirmed necessary for e.g. BRCA2 under --gene-set integrated, whose
    8 dims split into a 3-dim and a 4-dim cluster, previously silently
    losing whichever one Fit.generate_fit_jobs's internal
    _select_calibration_dims call didn't pick. The most informative cluster
    keeps `dataset_label`/`save_dir` unsuffixed (so single-cluster genes --
    the common case -- are completely unaffected); additional clusters get
    "_cluster2"/"_cluster3"/... inserted (see `_cluster_suffixed_label`).

    ``pathogenic_share`` (tau): upweight the pathogenic samples to a share tau
    of the reference samples (see pathogenic_share_proportions); the jobs carry
    the resulting sample_proportions with anchor_weight_scale=True.
    """
    from src.assay_calibration.fit_utils.fit import Fit

    if os.environ.get("MV_SIM_DUMP") or os.environ.get("MV_SIM_SCORES"):
        # Bootstrap-design simulation (analysis/bootstrap_design_sim/real_scenarios.py):
        # dump this dataset's real rows, or swap in simulated scores, before any
        # job is built. Applied once per ms; cluster splits inherit it.
        from analysis.bootstrap_design_sim.real_scenarios import apply_hook
        from src.assay_calibration.fit_utils.strata import row_annotations as _row_ann
        ms = apply_hook(ms, dataset_label, annotations=lambda: _row_ann(
            ms, _integrated_df_cached() if getattr(ms, "_row_atoms", None) is not None
            and getattr(ms, "row_meta", None) is None else None, gene=gene))
        if ms is None:
            return []

    observations = np.asarray(ms.scores, dtype=float)
    clusters = []
    if observations.ndim == 2 and observations.shape[1] > 1:
        if (extra_cjob_fields or {}).get("gene_set") == "combined":
            from src.assay_calibration.multivariate_data.combined import combined_calibration_clusters
            clusters = combined_calibration_clusters(observations, list(ms.dataset_names),
                                                     min_overlap_rows=min_overlap_rows)
        else:
            clusters = Fit._select_all_calibration_clusters(observations, min_overlap_rows=min_overlap_rows)
    if len(clusters) > 1 or (len(clusters) == 1 and len(clusters[0]) < observations.shape[1]
                             and (extra_cjob_fields or {}).get("gene_set") == "combined"):
        all_jobs = []
        for cluster_idx, dims in enumerate(clusters):
            cluster_ms = copy.deepcopy(ms)
            from src.assay_calibration.multivariate_data.redundancy_collapse import select_dims
            select_dims(cluster_ms, dims)
            if getattr(cluster_ms, "combined_population", None) == "intersection":
                from src.assay_calibration.multivariate_data.combined import restrict_to_both_modalities
                restrict_to_both_modalities(cluster_ms)
            cluster_label = _cluster_suffixed_label(dataset_label, cluster_idx)
            cluster_save_dir = save_dir if cluster_idx == 0 else f"{save_dir}_cluster{cluster_idx + 1}"
            cluster_extra_fields = dict(extra_cjob_fields or {})
            cluster_extra_fields["assay_datasets"] = list(cluster_ms.dataset_names)
            print(f"  {dataset_label}: cluster {cluster_idx + 1}/{len(clusters)} "
                  f"({len(dims)} dims: {list(cluster_ms.dataset_names)}) -> {cluster_label}")
            all_jobs.extend(_generate_bootstrap_fit_jobs(
                cluster_ms, cluster_label, gene, cluster_save_dir, N_BOOTSTRAPS, NUM_FITS,
                component_range, constraint_modes, latent_q, init_strategy,
                min_overlap_rows=min_overlap_rows, sample_balance_beta=sample_balance_beta,
                sample_weight_transform=sample_weight_transform,
                extra_cjob_fields=cluster_extra_fields, master_seed=master_seed,
                greedy_restarts=greedy_restarts, pathogenic_share=pathogenic_share,
                fit_options=fit_options,
            ))
        return all_jobs

    fit_options = fit_options or {}
    by_ds = fit_options.get("components_by_dataset") or {}
    for key in (dataset_label, gene, str(gene).upper()):
        if key in by_ds:
            component_range = [int(k) for k in by_ds[key]]
            print(f"  {dataset_label}: components {component_range} (from --components-file, key {key!r})")
            break
    # Consequence-stratified mixture (fit_options["strata"]): the fitter's
    # samples are the strata (fit_utils/strata.py); composites are rebuilt at
    # scoring time. The stratum layout is written next to the jobs so scoring
    # can check it rebuilt the same strata.
    ms_fit, strata = ms, None
    if fit_options.get("strata"):
        from src.assay_calibration.fit_utils.strata import (row_annotations, build_strata, StrataView,
                                                            membership_annotations)
        if fit_options.get("tied_population"):
            raise NotImplementedError("tied_population is not defined for a stratified fit")
        if fit_options.get("strata_by", "consequence") == "membership":
            ann = membership_annotations(ms)
        else:
            ann = row_annotations(ms, _integrated_df_cached() if getattr(ms, "_row_atoms", None) is not None
                                  and getattr(ms, "row_meta", None) is None else None, gene=gene)
        # Rows the fit will use: observed in its calibrated dimensions (a
        # single calibration cluster may drop a poorly connected assay; the
        # fitter then drops rows measured only there). Scoring rebuilds the
        # strata on the ms restricted to those dimensions, so both agree.
        _row_mask = None
        if len(clusters) == 1 and len(clusters[0]) < observations.shape[1]:
            _row_mask = ~np.isnan(observations[:, list(clusters[0])]).all(axis=1)
        strata = build_strata(ms, ann, min_stratum=int(fit_options.get("strata_min", 5)), row_mask=_row_mask)
        ms_fit = StrataView(ms, strata)
        print(f"  {dataset_label}: {len(strata.names)} strata: "
              + ", ".join(f"{n}={c}" for n, c in zip(strata.names, strata.counts)))
        for m in strata.merges:
            print(f"  {dataset_label}:   {m}")
        sdir = os.path.join(os.path.dirname(save_dir.rstrip("/")), "strata")
        os.makedirs(sdir, exist_ok=True)
        with open(os.path.join(sdir, f"{dataset_label}.json"), "w") as f:
            json.dump(dict(strata.to_dict(),
                           **({"strata_by": "membership"} if fit_options.get("strata_by") == "membership" else {}),
                           bootstrap_scheme=fit_options.get("bootstrap_scheme", "stratum_pattern"),
                           bootstrap_min_cell=int(fit_options.get("bootstrap_min_cell", 5)),
                           bootstrap_n_minus_one=bool(fit_options.get("bootstrap_n_minus_one", False))), f, indent=1)
    proportions, path_factor = pathogenic_share_proportions(ms_fit, pathogenic_share)
    if pathogenic_share:
        print(f"  {dataset_label}: pathogenic share {pathogenic_share:g} -> factor {path_factor:.2f}")
    tied_spec = None
    if fit_options.get("tied_population"):
        from src.assay_calibration.fit_utils.cfusn.tied_population import spec_from_roles
        tied_spec = spec_from_roles(sample_roles(ms))
        print(f"  {dataset_label}: tied population {tied_spec if tied_spec else 'not applicable (fit free)'}")
    noise_floor = None
    if fit_options.get("noise_floor"):
        if fit_options.get("noise_floor_shape", "full") == "full":
            noise_floor = noise_floor_covariance(ms)
            sd = np.sqrt(np.diag(np.asarray(noise_floor, float))) if noise_floor else None
        else:
            noise_floor = noise_floor_variances(ms)
            sd = np.sqrt(np.asarray(noise_floor, float)) if noise_floor else None
        print(f"  {dataset_label}: noise floor (SD; nan = no floor on that readout) "
              f"{np.round(sd, 3).tolist() if noise_floor else 'not available (no floor)'}")

    row_balance_dims = _row_balance_dims(ms, dataset_label) if fit_options.get("row_balance_beta") else None

    constrained_flags = []
    if "con" in constraint_modes:
        constrained_flags.append(True)
    if "unc" in constraint_modes:
        constrained_flags.append(False)

    fitter = Fit(ms_fit)
    boot_kwargs = {}
    if fit_options.get("bootstrap_scheme") or strata is not None:
        scheme = fit_options.get("bootstrap_scheme") or "stratum_pattern"
        if scheme == "composite_pattern":  # resample composite samples x pattern while fitting strata
            boot_kwargs = dict(bootstrap_scheme="pattern",
                               bootstrap_assignments=np.asarray(ms._sample_assignments, dtype=bool))
        else:
            boot_kwargs = dict(bootstrap_scheme=scheme,
                               bootstrap_min_cell=int(fit_options.get("bootstrap_min_cell", 5)),
                               bootstrap_n_minus_one=bool(fit_options.get("bootstrap_n_minus_one", False)))
    all_jobs = []
    for bs in range(N_BOOTSTRAPS):
        jobs_by_key = {}
        ref_jobs = None
        for nc in component_range:
            for constrained in constrained_flags:
                mode_key = f"jobs_{nc}c_{'con' if constrained else 'unc'}"
                fit_kwargs = {
                    "latent_q": latent_q, "init_strategy": init_strategy,
                    "min_overlap_rows": min_overlap_rows,
                    "log_prefix": f"  {dataset_label}: ",
                    "verbose_overlap": bs == 0 and nc == component_range[0]
                                       and constrained == constrained_flags[0],
                }
                if sample_balance_beta is not None:
                    fit_kwargs["sample_balance_beta"] = sample_balance_beta
                if sample_weight_transform is not None and sample_weight_transform != "none":
                    fit_kwargs["sample_weight_transform"] = sample_weight_transform
                if proportions is not None:
                    fit_kwargs["sample_proportions"] = proportions
                    fit_kwargs["anchor_weight_scale"] = True
                if fit_options.get("weight_neff", "weighted") != "weighted" and proportions is not None:
                    fit_kwargs["weight_neff"] = fit_options["weight_neff"]
                if tied_spec is not None:
                    fit_kwargs["tied_population"] = tied_spec
                if noise_floor is not None:
                    fit_kwargs["gamma_noise_floor"] = noise_floor
                # EM accelerator (default squarem for multivariate fits since
                # 11/24/26; --em-accelerator none gives plain EM and job kwargs
                # byte-identical to earlier bundles) and the optional iteration
                # cap (--max-em-iters; absent = the single_fit default).
                if fit_options.get("em_accelerator", "none") != "none":
                    fit_kwargs["em_accelerator"] = fit_options["em_accelerator"]
                if fit_options.get("max_em_iters") is not None:
                    fit_kwargs["max_em_iters"] = int(fit_options["max_em_iters"])
                # Opt-in, approximate: only added when set.
                if fit_options.get("component_pool", "standard") != "standard":
                    fit_kwargs["component_pool"] = fit_options["component_pool"]
                if fit_options.get("pool_fit", "staged") != "staged":
                    fit_kwargs["pool_fit"] = fit_options["pool_fit"]
                if fit_options.get("staged_source", "plp") != "plp":
                    fit_kwargs["staged_source"] = fit_options["staged_source"]
                if fit_options.get("staged_estep"):
                    fit_kwargs["staged_estep"] = True
                if fit_options.get("bootstrap_strata", "sample") != "sample":
                    fit_kwargs["bootstrap_strata"] = fit_options["bootstrap_strata"]
                if fit_options.get("completed_moments_einsum", "exact") != "exact":
                    fit_kwargs["completed_moments_einsum"] = fit_options["completed_moments_einsum"]
                if row_balance_dims:
                    fit_kwargs["row_balance_beta"] = float(fit_options["row_balance_beta"])
                    fit_kwargs["row_balance_dims"] = row_balance_dims
                if fit_options.get("gaussian_only"):
                    fit_kwargs["gaussian_only"] = True
                fit_kwargs.update(boot_kwargs)
                if greedy_restarts:
                    fit_kwargs["greedy_restarts"] = True
                elif NUM_FITS is not None:
                    # num_fits and greedy_restarts are alternative restart
                    # policies -- greedy_restarts ignores num_fits entirely
                    # (Fit.generate_fit_jobs derives its own restart count
                    # from num_components/latent_q), so only pass num_fits
                    # when greedy_restarts isn't active.
                    fit_kwargs["num_fits"] = NUM_FITS
                try:
                    jobs = fitter.generate_fit_jobs(
                        component_range=[nc], bootstrap_seed=bs, master_seed=master_seed,
                        check_monotonic=constrained, **fit_kwargs)
                except Exception as e:
                    print(f"  {dataset_label} bs={bs} {mode_key}: {e}")
                    jobs = []
                minimal = [{**_strip_minimal(j), "multivariate": True} for j in jobs]
                jobs_by_key[mode_key] = minimal
                if ref_jobs is None and jobs:
                    ref_jobs = jobs

        shared = _shared_data(ref_jobs or [])
        if shared is None:
            continue

        cjob = {
            "dataset_name": dataset_label,
            "gene": gene,
            "n_dimensions": ms.n_assays,
            "save_dir": save_dir,
            "bootstrap_seed": bs,
            "shared_data": shared,
            "multivariate": True,
            "num_fits_total": sum(_count_eventual_fits(v) for v in jobs_by_key.values()),
        }
        if strata is not None:
            cjob["strata"] = dict(names=list(strata.names), counts=strata.counts.tolist(),
                                  bootstrap=dict((k, v) for k, v in boot_kwargs.items() if k != "bootstrap_assignments"))
        if (fit_options.get("tied_population") or fit_options.get("noise_floor")
                or fit_options.get("weight_neff", "weighted") != "weighted"
                or fit_options.get("em_accelerator", "none") != "none"
                or fit_options.get("max_em_iters") is not None
                or fit_options.get("completed_moments_einsum", "exact") != "exact"):
            cjob["fit_options"] = dict(fit_options, tied_population_spec=tied_spec, noise_floor_var=noise_floor)
        if pathogenic_share:
            cjob["pathogenic_share"] = pathogenic_share
            cjob["pathogenic_factor"] = path_factor
        if extra_cjob_fields:
            cjob.update(extra_cjob_fields)
        cjob.update(jobs_by_key)
        all_jobs.append(cjob)

    return all_jobs


def _process_multivariate_gene(df_gene, gene, datasets, output_dir, N_BOOTSTRAPS, NUM_FITS,
                                clinvar_release, component_range, constraint_modes,
                                latent_q, init_strategy, population_type,
                                master_seed=DEFAULT_MASTER_SEED, regularization_type=None,
                                greedy_restarts=False, pathogenic_share=None, fit_options=None):
    from src.assay_calibration.multivariate_data.common import build_multiscoreset_from_long_dataframe

    gene_label = f"{gene}_mv{'_clinvar_' + clinvar_release if clinvar_release not in ('2025', '2026') else ''}"
    save_dir = os.path.join(output_dir, gene_label)

    scoreset_kwargs = dict(clinvar_release=clinvar_release, min_clinvar_star=1)
    if population_type:
        scoreset_kwargs["population_type"] = population_type
    if regularization_type:
        scoreset_kwargs["regularization_type"] = regularization_type

    ms = build_multiscoreset_from_long_dataframe(
        df_gene, gene, datasets, scoreset_kwargs=scoreset_kwargs,
    )
    if ms is None:
        print(f"  {gene}: fewer than 2 valid datasets, skipping")
        return None

    print(f"  {gene_label}: {ms.n_variants} variants, {ms.n_assays}D, "
          f"missing={ms.missing.mean()*100:.1f}%")

    return _generate_bootstrap_fit_jobs(
        ms, gene_label, gene, save_dir, N_BOOTSTRAPS, NUM_FITS,
        component_range, constraint_modes, latent_q, init_strategy,
        extra_cjob_fields={"assay_datasets": list(ms.dataset_names)},
        master_seed=master_seed, greedy_restarts=greedy_restarts,
        pathogenic_share=pathogenic_share, fit_options=fit_options,
    )


def _build_gene_set_ms_map(gene_set, args):
    """Dispatch to the gene-set-specific ingestion module for
    ``--gene-set`` values other than "integrated" (the pre-existing,
    untouched BRCA1/PTEN/MSH2/pillar-project path in run_multivariate).
    Returns {gene: MultiScoreset/BasicMultiScoreset}.

    Genes with phenotype-specific groups (mv_analysis.phenotype_samples.
    PHENOTYPE_SAMPLE_GROUPS, e.g. RET's MEN2 / Hirschsprung) get each group as
    its own sample after the four standard ones, as CARD11's BENTA / CADINS.
    The variants also stay in P/LP, so each bootstrap's one-hot resolution
    puts a variant in one of its samples; P/LP evaluation is unchanged and
    mv_analysis.phenotype_evidence reads the fitted rows. args.posthoc_phenotypes
    skips this (groups then estimated post hoc on the frozen components).
    """
    ms_map = _build_gene_set_ms_map_base(gene_set, args)
    if not getattr(args, "posthoc_phenotypes", False):
        from mv_analysis.phenotype_samples import phenotype_roles, with_phenotype_samples
        for gene in list(ms_map):
            if phenotype_roles(gene_set, gene):
                ms_map[gene] = with_phenotype_samples(ms_map[gene], gene_set, gene)
    return ms_map


def _build_gene_set_ms_map_base(gene_set, args):
    """_build_gene_set_ms_map before the phenotype-specific samples."""
    if gene_set == "fgfr":
        from src.assay_calibration.multivariate_data.fgfr import build_fgfr_multiscoresets
        return build_fgfr_multiscoresets(
            genes=args.genes, exclude_genes=args.exclude_genes,
            combine_genes=not getattr(args, "fgfr_separate", False),
            log_transform=getattr(args, "log_transform", True),
        )

    if gene_set == "tp53":
        from src.assay_calibration.multivariate_data.tp53 import build_tp53_multiscoreset
        return {"TP53": build_tp53_multiscoreset(
            RPVS_ALL=args.rpvs_all, kawoligo_seed=args.kawoligo_seed,
            kawoligo_jitter_sigma=args.kawoligo_jitter_sigma,
            kawoligo_mode=getattr(args, "kawoligo_mode", _tp53_default_kawoligo_mode()),
        )}

    if gene_set == "labelseq":
        from src.assay_calibration.multivariate_data.labelseq import build_labelseq_multiscoresets
        return build_labelseq_multiscoresets(
            regularization_type=getattr(args, "regularization_type", None))

    if gene_set == "card11":
        from src.assay_calibration.multivariate_data.card11 import build_card11_multiscoreset
        return {"CARD11": build_card11_multiscoreset()}

    if gene_set == "tsc2":
        from src.assay_calibration.multivariate_data.tsc2 import build_tsc2_multiscoreset
        return {"TSC2": build_tsc2_multiscoreset()}

    if gene_set == "phenotype_sub":
        from mv_analysis.phenotype_submodels import build_phenotype_submodel_ms_map
        return build_phenotype_submodel_ms_map()

    if gene_set == "combined":
        from src.assay_calibration.multivariate_data.combined import (
            build_functional_scoresets, build_combined_multiscoreset,
            get_functionally_assayed_protein_variants, DEFAULT_INTEGRATED_DATAFRAME,
        )
        from src.assay_calibration.multivariate_data.predictors import DEFAULT_GENES
        from src.assay_calibration.multivariate_data.common import (
            resolve_clinvar_release, functional_datasets_for_gene,
        )

        df_path = args.dataframe or DEFAULT_INTEGRATED_DATAFRAME
        sep = "\t" if df_path.endswith((".tsv.gz", ".tsv")) else ","
        df = pd.read_csv(df_path, sep=sep, low_memory=False)
        genes = args.genes if args.genes else list(DEFAULT_GENES)

        result = {}
        for gene in genes:
            datasets = functional_datasets_for_gene(df, gene)
            if not datasets:
                print(f"  {gene}: no functional datasets in {df_path}, skipping")
                continue
            # Same ClinVar-release convention as the 'integrated' gene-set
            # (BRCA1/MSH2/PTEN/TP53 use 2018, matching their published
            # calibration) -- this used to default to "2026" unconditionally
            # here, silently diverging from 'integrated' for the 3 of these
            # 4 genes that are also predictor-mv DEFAULT_GENES.
            functional_scoresets = build_functional_scoresets(
                df, gene, datasets, clinvar_release=resolve_clinvar_release(gene),
                tp53_build_kwargs={"kawoligo_mode": getattr(args, "kawoligo_mode", _tp53_default_kawoligo_mode())},
            )
            # Variants with functional data must use the functional side's
            # ClinVar label (fixed at that release); predictor CSVs carry
            # their own, unversioned ClinVar label that would otherwise
            # leak a different vintage into the P/LP/B/LB control set for
            # any variant the functional assay also measured. Predictor-
            # only variants are unaffected and keep their own label.
            functionally_assayed = get_functionally_assayed_protein_variants(df, gene, datasets)
            ms = build_combined_multiscoreset(
                gene, functional_scoresets, datasets, args.predictor_data_dir,
                functionally_assayed_variants=functionally_assayed,
                # Explicit, not inherited: fitting uses the UNION population
                # (model sees full variant diversity) -- evaluation/scoring
                # always restricts to the intersection subset regardless
                # (see mv_analysis/report.py's _eval_labels), independent of
                # this default. Locking this explicitly means job generation
                # doesn't silently change behavior if build_combined_
                # multiscoreset's own default ever flips again.
                # --combined-population intersection fits on the evaluated
                # population only (>=1 functional AND >=1 predictor score),
                # which also drops the __predictor_dup label copies.
                require_both_modalities=getattr(args, "combined_population", "union") == "intersection",
                predictor_transform=getattr(args, "predictor_transform_value", None),
                predictor_label_copies=getattr(args, "predictor_label_copies", True),
                row_builder=getattr(args, "row_builder", "v2"), df_integrated=df,
            )
            if ms is None:
                print(f"  {gene}: no predictor CSVs under {args.predictor_data_dir}, skipping")
                continue
            result[gene] = ms
        return result

    raise ValueError(f"Unknown --gene-set {gene_set!r}")


# Default redundancy-collapse preset for --gene-set tp53. See
# _apply_redundancy_collapse for why this is on by default for TP53 only.
TP53_DEFAULT_COLLAPSE_PRESET = "tp53_kato_pca2"


def _apply_redundancy_collapse(gene_ms_map, args, gene_set=None):
    """Apply --redundancy-collapse-block (manual, production-safe) and/or
    --redundancy-collapse-auto (diagnostic-only, prints a warning) to every
    gene's ms in-place. No-op if neither is set. See
    src/assay_calibration/multivariate_data/redundancy_collapse.py's module
    docstring for why manual is the only mechanism validated safe enough
    for direct production use.
    """
    from src.assay_calibration.multivariate_data import redundancy_collapse as rc

    block_names = getattr(args, "redundancy_collapse_block", None)
    k_override = getattr(args, "redundancy_collapse_k", None)
    preset = getattr(args, "redundancy_collapse_preset", None)

    # TP53 production default: the 8 Kato_2003 readouts are close to
    # collinear, so fitting all 16 dimensions spends p(p+1)/2 = 136 covariance
    # parameters per component on a panel that carries far less independent
    # information than that. Collapsing them to 2 PCs (16 -> 10 dims, 136 -> 55
    # covariance parameters) measurably reduces the degeneracy this causes:
    # at K=6 every component's Gamma came to rest on the regularisation bound
    # with the full 16 dims, versus 3 of 6 after the collapse.
    #
    # Applied only when the caller specified no collapse of their own, so an
    # explicit --redundancy-collapse-preset/-block still wins, and for
    # --gene-set tp53 AND --gene-set combined (the 'integrated' TP53 path
    # names the same dims differently; apply_preset resolves suffixes
    # per-gene, but leaving that path alone keeps this change scoped to the
    # dedicated TP53 ingestion and the combined predictor+functional
    # ingestion -- the two gene-sets confirmed to use the raw, un-suffixed
    # Kato_2003 dataset names). "combined" was originally left out of this
    # default (an oversight, not a deliberate choice -- confirmed: its own
    # TP53 functional dims come from the exact same ingestion as "tp53"'s,
    # so there is no reason for them to be collapsed one way and not the
    # other), meaning TP53_combined_mv's 16 raw Kato-included functional dims
    # suffer the same component-degeneracy problem documented above for
    # "tp53", uncorrected. apply_preset safely no-ops for every other gene
    # in a "combined" gene_set run (its suffix-matching only fires for genes
    # that actually carry the Kato_2003 block).
    # gene_set is passed explicitly by the caller because it is NOT always on
    # args: the `multivariate` subcommand has args.gene_set, but `mv-all`
    # iterates args.pipelines and passes the current one down. Reading it off
    # args would silently skip this default for every mv-all run, so TP53 would
    # collapse one way and not the other.
    _gs = gene_set if gene_set is not None else getattr(args, "gene_set", None)
    if (preset is None and not block_names and _gs in ("tp53", "combined")
            and not getattr(args, "no_default_redundancy_collapse", False)):
        preset = TP53_DEFAULT_COLLAPSE_PRESET
        print(f"  [redundancy-collapse] --gene-set {_gs}: applying default preset "
              f"{preset!r} (pass --no-default-redundancy-collapse to fit all "
              f"16 dimensions instead)")
    if preset is not None and block_names:
        print(f"  [redundancy-collapse] --redundancy-collapse-preset={preset} ignored "
              f"since --redundancy-collapse-block was also given explicitly")
        preset = None
    auto_method = getattr(args, "redundancy_collapse_auto", None)
    if not block_names and not preset and not auto_method:
        return

    if preset:
        # Shared with mv_analysis.config's cockpit equivalent, so both tools
        # apply the exact same preset definition (see redundancy_collapse.py's
        # PRESETS/apply_preset -- resolves suffixes per-gene since the two
        # TP53 MultiScoreset builders name the same 8 Kato_2003 dims
        # differently: "TP53_Kato_2003_AIP1nWT" for --gene-set integrated vs.
        # bare "AIP1nWT" for the dedicated --gene-set tp53).
        rc.apply_preset(gene_ms_map, preset, k_override=k_override)
    elif block_names:
        if k_override is None:
            raise ValueError("--redundancy-collapse-block requires --redundancy-collapse-k")
        k = k_override
        for gene, ms in gene_ms_map.items():
            if not all(n in ms.dataset_names for n in block_names):
                print(f"  [redundancy-collapse] {gene}: missing one or more of "
                      f"{block_names} in dataset_names, skipping")
                continue
            before = list(ms.dataset_names)
            rc.collapse_block(ms, block_names, k)
            print(f"  [redundancy-collapse] {gene}: collapsed {block_names} "
                  f"({len(block_names)} dims) -> {k} PC(s); "
                  f"{len(before)} -> {len(ms.dataset_names)} total dims")

    if auto_method:
        print(f"  [redundancy-collapse] WARNING: --redundancy-collapse-auto={auto_method} "
              f"is diagnostic-only, NOT validated as a safe automatic trigger (see "
              f"redundancy_collapse.py's module docstring) -- review the blocks below "
              f"before trusting this run's results.")
        threshold = args.redundancy_collapse_threshold
        variance_threshold = args.redundancy_collapse_variance_threshold
        detect_fn = (rc.detect_redundant_blocks_clique if auto_method == "clique"
                     else rc.detect_redundant_blocks_connected)
        for gene, ms in gene_ms_map.items():
            names = list(ms.dataset_names)
            blocks = detect_fn(ms.scores, corr_threshold=threshold)
            if not blocks:
                continue
            claimed = set()
            for block in blocks:  # clique blocks are pre-sorted largest-first
                if claimed & set(block):
                    continue  # greedy: skip blocks overlapping an already-applied one
                block_names_auto = [names[i] for i in block]
                k = rc.choose_block_k(ms.scores, block, variance_threshold=variance_threshold)
                if k == len(block):
                    print(f"  [redundancy-collapse] {gene}: candidate block "
                          f"{block_names_auto} found but k==block_size (no reduction "
                          f"achievable at variance_threshold={variance_threshold}), skipping")
                    continue
                before = list(ms.dataset_names)
                rc.collapse_block(ms, block_names_auto, k)
                print(f"  [redundancy-collapse] {gene}: AUTO-collapsed {block_names_auto} "
                      f"-> {k} PC(s); {len(before)} -> {len(ms.dataset_names)} total dims")
                claimed |= set(block)
                names = list(ms.dataset_names)  # indices shifted, refresh for next block


def _load_and_filter_gene_ms_map(gene_set, args):
    """Build + filter + print {gene: ms} for one --gene-set value. Split out
    of run_multivariate_gene_set so `all` (below) can build several
    gene-sets' ms maps without duplicating the filtering/printing logic.
    """
    gene_ms_map = _build_gene_set_ms_map(gene_set, args)

    # 'combined' and 'fgfr' already filter by --genes at the ingestion source
    # above (fgfr's combine_genes=True default returns one "FGFR_combined"
    # key, not gene-named, so this dict-key filter wouldn't even apply
    # correctly to it).
    if args.genes and gene_set not in ("combined", "fgfr"):
        upper = {g.upper(): g for g in args.genes}
        gene_ms_map = {g: ms for g, ms in gene_ms_map.items() if g.upper() in upper}
    if args.exclude_genes and gene_set != "fgfr":  # fgfr applies exclude_genes at the source too
        excluded = {g.upper() for g in args.exclude_genes}
        gene_ms_map = {g: ms for g, ms in gene_ms_map.items() if g.upper() not in excluded}

    # TP53 has its own dedicated --gene-set tp53 ingestion (9,911 variants, 16D
    # -> 10D collapsed), which is the canonical TP53 calibration. The
    # 'integrated' pipeline also carries a TP53 entry
    # (TP53_mv_clinvar_2018: 1,774 variants, 15D, ClinVar-2018 labels) built
    # from the shared multi-assay dataframe. Running both fits TP53 twice from
    # two different ingestions, and the integrated one is among the most
    # expensive genes in the set at 15 dimensions.
    #
    # NOTE these are NOT the same dataset -- different variant set, label
    # vintage and dimensionality -- so this skips a distinct calibration, it
    # does not merely deduplicate. Pass --include-integrated-tp53 to keep it,
    # and note an explicit --genes TP53 also wins (the filter above has
    # already restricted the map by then).
    if (gene_set == "integrated" and not args.genes
            and not getattr(args, "include_integrated_tp53", False)):
        dropped = [g for g in gene_ms_map if g.upper().startswith("TP53")]
        for g in dropped:
            gene_ms_map.pop(g)
        if dropped:
            print(f"  [integrated] skipping {', '.join(dropped)} -- TP53 is calibrated "
                  f"via its own --gene-set tp53 (pass --include-integrated-tp53 to keep)")

    _apply_redundancy_collapse(gene_ms_map, args, gene_set=gene_set)

    print(f"\n[{gene_set}] {len(gene_ms_map)} genes:")
    for gene, ms in sorted(gene_ms_map.items()):
        print(f"  {gene}: {ms.n_variants} variants, {ms.n_assays}D, "
              f"sample_names={ms.sample_names}")
    return gene_ms_map


def _generate_jobs_for_gene_ms_map(gene_set, gene_ms_map, args):
    """Job-generation loop only (ms map already built/filtered/printed by
    _load_and_filter_gene_ms_map) -- shared between run_multivariate_gene_set
    (one gene-set, own output_dir/manifest) and run_mv_all (many gene-sets,
    one shared output_dir/manifest). Reuses the exact same
    _generate_bootstrap_fit_jobs loop as the integrated-dataframe path and
    predictor-mv, with min_overlap_rows=1 and pattern_stratified_bootstrap
    (via Fit.generate_fit_jobs's own mv=True default) standardized across
    all of them, per the consolidation plan.

    Returns (all_jobs, extra_index_fields).
    """
    from src.assay_calibration.multivariate_data.common import gene_set_dataset_label

    output_dir = args.output_dir
    N_BOOTSTRAPS = args.n_bootstraps
    NUM_FITS = args.num_fits
    component_range = args.components
    constraint_modes = _resolve_constraints(args.constraints)
    latent_q = 2

    def process_one(gene, ms):
        label = gene_set_dataset_label(gene, gene_set)
        save_dir = os.path.join(output_dir, label)
        print(f"  {label}: {ms.n_variants} variants, {ms.n_assays}D, "
              f"missing={ms.missing.mean()*100:.1f}%")
        return _generate_bootstrap_fit_jobs(
            ms, label, gene, save_dir, N_BOOTSTRAPS, NUM_FITS,
            component_range, constraint_modes, latent_q, args.init_strategy,
            min_overlap_rows=1,  # pattern_stratified_bootstrap already guards sparse dims
            extra_cjob_fields={"gene_set": gene_set, "assay_datasets": list(ms.dataset_names)},
            master_seed=args.seed,
            greedy_restarts=getattr(args, "greedy_restarts", False),
            pathogenic_share=getattr(args, "pathogenic_share_value", None),
            fit_options=_fit_options(args),
        )

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process_one)(gene, ms) for gene, ms in gene_ms_map.items()
    )

    all_jobs = [j for r in results if r for j in r]
    extra = {"gene_set": gene_set, "genes": sorted(gene_ms_map.keys())}
    return all_jobs, extra


def run_multivariate_gene_set(args):
    gene_set = args.gene_set
    gene_ms_map = _load_and_filter_gene_ms_map(gene_set, args)

    if args.list_only:
        return

    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    all_jobs, extra = _generate_jobs_for_gene_ms_map(gene_set, gene_ms_map, args)
    extra.update({
        "component_range": args.components,
        "constraint_modes": _resolve_constraints(args.constraints),
    })
    total_jobs, num_arrays = _save_manifest(
        output_dir, all_jobs, args.target_array_size, args.n_bootstraps, extra)
    _print_next_steps(output_dir, total_jobs, num_arrays)


def _load_and_filter_gene_groups(args):
    """Load the integrated dataframe + discover/filter multi-assay gene
    groups. Split out of run_multivariate so `all` (below) can build the
    integrated pipeline's jobs alongside other pipelines' in one manifest.
    """
    df_path = args.dataframe or "/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz"
    sep = "\t" if df_path.endswith((".tsv.gz", ".tsv")) else ","
    # low_memory=False: chunked type inference gave Chrom / hg38_start mixed
    # int and str within a gene (PALB2, GCK), so the same variant measured by
    # two assays was not recognised as one row; scoring
    # (mv_analysis/integrated_gene_data.py) reads it this way too.
    df = pd.read_csv(df_path, sep=sep, low_memory=False)

    max_dim = args.max_dimensions  # may be None
    gene_groups = _discover_gene_groups(df, max_dimensions=max_dim)

    if args.genes:
        upper = {g.upper(): g for g in args.genes}
        filtered = {g: v for g, v in gene_groups.items() if g.upper() in upper}
        for req in upper:
            if not any(g.upper() == req for g in filtered):
                print(f"  Warning: gene '{req}' not found in multi-assay groups")
        gene_groups = filtered

    if args.exclude_genes:
        excluded = {g.upper() for g in args.exclude_genes}
        gene_groups = {g: v for g, v in gene_groups.items() if g.upper() not in excluded}

    # Skip the integrated pipeline's own TP53 group by default -- TP53 is
    # calibrated through its dedicated --gene-set/--pipelines tp53 ingestion.
    # This is the integrated path's counterpart to the same default in
    # _load_and_filter_gene_ms_map; integrated does NOT go through that
    # function (mv_all routes it to _generate_integrated_jobs instead, and
    # _MV_ALL_GENE_SET_PIPELINES deliberately omits it), so the rule has to
    # exist in both places or it silently applies to only half the entry
    # points. See that function for why this skips a distinct calibration
    # rather than deduplicating.
    if not args.genes and not getattr(args, "include_integrated_tp53", False):
        dropped = [g for g in gene_groups if g.upper().startswith("TP53")]
        for g in dropped:
            gene_groups.pop(g)
        if dropped:
            print(f"  [integrated] skipping {', '.join(dropped)} -- TP53 is calibrated "
                  f"via its own tp53 pipeline (pass --include-integrated-tp53 to keep)")

    print(f"\nFound {len(gene_groups)} gene groups:")
    for g, ds in sorted(gene_groups.items()):
        print(f"  {g} ({len(ds)} assays): {ds}")
    return df, gene_groups


def _generate_integrated_jobs(df, gene_groups, args):
    """Job-generation loop only (gene groups already built/filtered/printed
    by _load_and_filter_gene_groups) -- shared between run_multivariate
    (own output_dir/manifest) and run_mv_all (one shared output_dir/manifest).
    Returns (all_jobs, extra_index_fields).
    """
    from src.assay_calibration.multivariate_data.common import resolve_clinvar_release

    output_dir = args.output_dir
    N_BOOTSTRAPS = args.n_bootstraps
    NUM_FITS = args.num_fits
    component_range = args.components
    constraint_modes = _resolve_constraints(args.constraints)
    latent_q = 2

    # Pass only the rows relevant to each gene group
    gene_partitions = {
        gene: df[df["Dataset"].isin(datasets)]
        for gene, datasets in gene_groups.items()
    }

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_process_multivariate_gene)(
            gene_partitions[gene], gene, datasets, output_dir, N_BOOTSTRAPS, NUM_FITS,
            clinvar_release=resolve_clinvar_release(gene),
            component_range=component_range,
            constraint_modes=constraint_modes,
            latent_q=latent_q,
            init_strategy=args.init_strategy,
            population_type=args.population_type,
            master_seed=args.seed,
            regularization_type=getattr(args, "regularization_type", None),
            greedy_restarts=getattr(args, "greedy_restarts", False),
            pathogenic_share=getattr(args, "pathogenic_share_value", None),
            fit_options=_fit_options(args),
        )
        for gene, datasets in gene_groups.items()
    )

    all_jobs = [j for r in results if r for j in r]
    extra = {"gene_groups": {g: ds for g, ds in gene_groups.items()}}
    return all_jobs, extra


def run_multivariate(args):
    if getattr(args, "gene_set", "integrated") != "integrated":
        return run_multivariate_gene_set(args)

    df, gene_groups = _load_and_filter_gene_groups(args)

    if args.list_only:
        return

    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    all_jobs, extra = _generate_integrated_jobs(df, gene_groups, args)
    extra.update({
        "component_range": args.components,
        "constraint_modes": _resolve_constraints(args.constraints),
    })
    total_jobs, num_arrays = _save_manifest(
        output_dir, all_jobs, args.target_array_size, args.n_bootstraps, extra)
    _print_next_steps(output_dir, total_jobs, num_arrays)


# =============================================================================
# Mode: predictor-mv  (BasicMultiScoreset from predictor CSVs)
# =============================================================================

def _resolve_predictor_data_dir(args):
    """predictor-mv's own subcommand uses --data-dir (required there);
    `all` uses --predictor-data-dir (shared with 'combined'). Prefer
    whichever is actually set so both call sites work unmodified.
    """
    return getattr(args, "data_dir", None) or getattr(args, "predictor_data_dir", None)


def _load_predictor_mv_by_gene(args):
    from src.assay_calibration.multivariate_data.predictors import load_predictor_data

    data_dir = _resolve_predictor_data_dir(args)
    print(f"Loading predictor CSVs from {data_dir}...")
    by_gene = load_predictor_data(data_dir, genes=args.genes)
    if args.exclude_genes:
        excluded = {g.upper() for g in args.exclude_genes}
        by_gene = {g: v for g, v in by_gene.items() if g.upper() not in excluded}
    return by_gene


def _generate_predictor_mv_jobs(by_gene, args):
    """Job-generation loop only (by_gene already loaded/filtered by
    _load_predictor_mv_by_gene) -- shared between run_predictor_mv (own
    output_dir/manifest) and run_mv_all (one shared output_dir/manifest).
    Returns (all_jobs, extra_index_fields).
    """
    from src.assay_calibration.multivariate_data.predictors import (
        PREDICTORS, build_basic_multi_scoreset, predictor_dataset_label,
    )

    N_BOOTSTRAPS = args.n_bootstraps
    NUM_FITS = args.num_fits
    output_dir = args.output_dir
    component_range = args.components
    constraint_modes = _resolve_constraints(args.constraints)
    latent_q = 2

    standardize_predictors = getattr(args, "standardize_predictors", False)

    def process_one(gene, predictor_dfs):
        label = predictor_dataset_label(gene)
        save_dir = os.path.join(output_dir, label)
        ms, info = build_basic_multi_scoreset(gene, predictor_dfs, standardize=standardize_predictors,
                                              transform=getattr(args, "predictor_transform_value", None))
        if ms is None:
            print(f"  {gene}: skipping — {info}")
            return None
        print(f"  {label}: {ms.n_variants} variants, {ms.n_assays}D")

        return _generate_bootstrap_fit_jobs(
            ms, label, gene, save_dir, N_BOOTSTRAPS, NUM_FITS,
            component_range, constraint_modes, latent_q, args.init_strategy,
            min_overlap_rows=1,  # pattern_stratified_bootstrap already guards sparse dims
            sample_balance_beta=args.sample_balance_beta,
            sample_weight_transform=getattr(args, "sample_weight_transform", None),
            master_seed=args.seed,
            greedy_restarts=getattr(args, "greedy_restarts", False),
            pathogenic_share=getattr(args, "pathogenic_share_value", None),
            fit_options=_fit_options(args),
        )

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process_one)(gene, predictor_dfs)
        for gene, predictor_dfs in by_gene.items()
    )

    all_jobs = [j for r in results if r for j in r]
    extra = {"predictors": list(PREDICTORS)}
    return all_jobs, extra


def run_predictor_mv(args):
    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    by_gene = _load_predictor_mv_by_gene(args)
    if not by_gene:
        print("No predictor data found. Exiting.")
        return

    all_jobs, extra = _generate_predictor_mv_jobs(by_gene, args)
    extra.update({
        "component_range": args.components,
        "constraint_modes": _resolve_constraints(args.constraints),
    })
    total_jobs, num_arrays = _save_manifest(
        output_dir, all_jobs, args.target_array_size, args.n_bootstraps, extra)
    _print_next_steps(output_dir, total_jobs, num_arrays)


# =============================================================================
# Mode: all  (merge every new multivariate pipeline into ONE job array,
# in priority order)
# =============================================================================

_MV_ALL_PIPELINE_CHOICES = ["integrated", "fgfr", "tp53", "labelseq", "card11", "tsc2", "predictor-mv",
                            "combined", "phenotype_sub"]
_MV_ALL_GENE_SET_PIPELINES = {"fgfr", "tp53", "labelseq", "card11", "tsc2", "combined", "phenotype_sub"}


def run_mv_all(args):
    """Build jobs for every pipeline in --pipelines (default order:
    labelseq tp53 card11 fgfr predictor-mv combined) and merge them into
    ONE _save_manifest call for a single output_dir.

    Ordering: _save_manifest chunks `all_jobs` into array files preserving
    list order, so whichever pipeline's jobs are concatenated first occupy
    the lowest array indices. Combined with MAX_CONCURRENT (SLURM) or
    a bounded xargs -P concurrency (run_local_array.sh), earlier-listed
    pipelines' jobs tend to be scheduled and finish first -- a soft
    priority bias, not a hard dependency (nothing blocks a later
    pipeline's jobs from starting before an earlier one finishes; for a
    hard sequential guarantee, run separate `multivariate --gene-set X`
    manifests and chain them with SLURM --dependency, or invoke
    run_local_array.sh once per gene-set's own output_dir in sequence).
    """
    output_dir = args.output_dir
    os.makedirs(os.path.join(output_dir, "jobs"), exist_ok=True)

    all_jobs = []
    per_pipeline = {}

    for pipeline in args.pipelines:
        print(f"\n{'=' * 80}\nPipeline: {pipeline}  (array indices will start at job #{len(all_jobs)})\n{'=' * 80}")

        if pipeline == "integrated":
            df, gene_groups = _load_and_filter_gene_groups(args)
            jobs, pextra = _generate_integrated_jobs(df, gene_groups, args)
        elif pipeline == "predictor-mv":
            by_gene = _load_predictor_mv_by_gene(args)
            if not by_gene:
                print("  No predictor data found, skipping.")
                jobs, pextra = [], {}
            else:
                jobs, pextra = _generate_predictor_mv_jobs(by_gene, args)
        elif pipeline in _MV_ALL_GENE_SET_PIPELINES:
            gene_ms_map = _load_and_filter_gene_ms_map(pipeline, args)
            jobs, pextra = _generate_jobs_for_gene_ms_map(pipeline, gene_ms_map, args)
        else:
            raise ValueError(f"Unknown pipeline {pipeline!r}")

        print(f"  {pipeline}: {len(jobs)} jobs")
        per_pipeline[pipeline] = {**pextra, "n_jobs": len(jobs),
                                   "job_index_range": [len(all_jobs), len(all_jobs) + len(jobs)]}
        all_jobs.extend(jobs)

    extra = {
        "component_range": args.components,
        "constraint_modes": _resolve_constraints(args.constraints),
        "pipeline_order": list(args.pipelines),
        "per_pipeline": per_pipeline,
    }
    total_jobs, num_arrays = _save_manifest(
        output_dir, all_jobs, args.target_array_size, args.n_bootstraps, extra)
    _print_next_steps(output_dir, total_jobs, num_arrays)
    print(f"\nPriority order: {args.pipelines} -- earlier pipelines occupy lower array "
          f"indices, so they're scheduled/tend to finish first under bounded concurrency "
          f"(MAX_CONCURRENT for SLURM, or the concurrency arg to run_local_array.sh).")


# =============================================================================
# CLI
# =============================================================================

def _resolve_constraints(constraint_list: list[str]) -> list[str]:
    modes = set()
    for c in constraint_list:
        if c == "both":
            modes.update(["con", "unc"])
        else:
            modes.add(c)
    return sorted(modes)


def _add_pathogenic_share_arg(p):
    p.add_argument("--pathogenic-share", type=float, nargs="+", default=None, metavar="TAU",
                   help="Upweight P/LP and auxiliary pathogenic samples to a share TAU of the "
                        "reference samples (B/LB + population + synonymous; see "
                        "pathogenic_share_proportions). Each TAU becomes its own condition "
                        "<output-dir>/tau_<TAU>/, and all conditions are merged into one job "
                        "array in the order given (e.g. 0.1 0 0.2 puts every tau=0.1 job "
                        "first). TAU=0 is the unweighted fit.")
    p.add_argument("--tied-population", action="store_true",
                   help="Tie the population (gnomAD) sample's mixing weights to "
                        "pi * W[P/LP] + (1 - pi) * W[B/LB + synonymous] during the fit "
                        "(cfusn/tied_population.py: population containment). Datasets "
                        "without P/LP, a benign reference or a population sample fit free.")
    p.add_argument("--components-file", default=None,
                   help="JSON mapping a dataset label (e.g. BRCA2_combined_mv, "
                        "BRCA2_combined_cluster2_mv) or a gene to its component counts, "
                        "e.g. {\"BRCA2_combined_mv\": [3, 4], \"TP53\": [4]}. Datasets it "
                        "doesn't name use --components. The user writes it after "
                        "inspecting the component diagnostic (mv_analysis/k_advisor.py); "
                        "nothing fills it automatically.")
    p.add_argument("--strata", action="store_true",
                   help="Consequence-stratified mixture: fit with every variant in one stratum "
                        "(membership x consequence x splice flag; fit_utils/strata.py) as the "
                        "samples, composites rebuilt at scoring. Writes strata/<dataset>.json "
                        "and a strata.txt marker that mv_analysis/config.py reads.")
    p.add_argument("--strata-by", default="consequence", choices=["consequence", "membership"],
                   help="--strata: consequence (default) = membership x consequence x splice flag; "
                        "membership = membership combinations only (no consequence split; every "
                        "sample rebuilt from all its rows, no one-hot split).")
    p.add_argument("--strata-min", type=int, default=5,
                   help="--strata: strata with fewer rows merge into a same-role sibling (default 5).")
    p.add_argument("--bootstrap-scheme", default=None,
                   choices=["pattern", "stratum", "stratum_pattern", "composite_pattern"],
                   help="MV bootstrap stratification: 'pattern' (fit samples x exact readout "
                        "pattern; the default without --strata), 'stratum' (fit samples only), "
                        "'stratum_pattern' (fit samples x pattern, thin cells collapsed into the "
                        "nearest cell; the default with --strata), 'composite_pattern' (--strata "
                        "only: resample the standard samples x pattern while fitting strata).")
    p.add_argument("--bootstrap-min-cell", type=int, default=5,
                   help="'stratum_pattern': minimum resampling cell size (default 5).")
    p.add_argument("--bootstrap-n-minus-one", action="store_true",
                   help="'stratum_pattern': draw n-1 rows per cell (McCarthy-Snowden).")
    p.add_argument("--noise-floor", action="store_true",
                   help="Floor every component's covariance at the per-readout measurement "
                        "noise, estimated from synonymous (else B/LB) variants "
                        "(noise_floor_variances), so small samples cannot form spikes.")
    p.add_argument("--noise-floor-shape", choices=["full", "diagonal"], default="full",
                   help="--noise-floor noise covariance: 'full' = robust per-readout variances with "
                        "robust (MCD) correlations between readouts (noise_floor_covariance); "
                        "'diagonal' = independent noise per readout (noise_floor_variances).")
    p.add_argument("--weight-neff", choices=["weighted", "kish"], default="weighted",
                   help="Observation count behind each component's covariance ridge under "
                        "--pathogenic-share: 'weighted' = weighted mass (upweighted samples "
                        "count as extra observations); 'kish' = Kish effective sample size "
                        "(upweighting moves components but adds no information). No effect "
                        "on unweighted (TAU=0) jobs.")
    p.add_argument("--em-accelerator", choices=["none", "squarem"], default="squarem",
                   help="Multivariate EM accelerator. Default squarem (cfusn/squarem.py; "
                        "Varadhan & Roland 2008): converges to a plain-EM fixed point several "
                        "times faster, with out-of-bag evidence equivalent to plain EM at "
                        "production scale (docs/fit_speed_report.md); not bitwise identical "
                        "to plain EM. 'none' = plain EM, job kwargs byte-identical to bundles "
                        "built before 11/24/26. CPU only; recorded in each job's fit_options.")
    p.add_argument("--max-em-iters", type=int, default=None,
                   help="EM iteration cap for every multivariate fit (counts EM-map "
                        "evaluations, also under SQUAREM). Default: 100000 with squarem "
                        "(every SQUAREM fit capped at 50k in the production bootscheme run "
                        "converged by 99k; test/fit_speed/cap_study.py); with none, the "
                        "single_fit default (50000), so plain-EM jobs stay unchanged. "
                        "Recorded in each job's fit_options.")
    p.add_argument("--completed-moments-einsum", choices=["exact", "two_stage"], default="exact",
                   help="EXPERIMENTAL, opt-in: 'two_stage' evaluates the completed-data "
                        "B Psi B' term as a batched matmul (faster, not bitwise identical; "
                        "see docs/fit_speed_report.md). CPU only. Default exact: job kwargs "
                        "unchanged.")
    p.add_argument("--gaussian-only", action="store_true",
                   help="EXPERIMENTAL, opt-in (K screen, 12/01/26): every multivariate restart "
                        "is Gaussian (skew pinned at 0), each from its own k-means seed, instead "
                        "of the Gaussian / q1 / q2 modes. Default: off, job kwargs unchanged.")
    p.add_argument("--row-balance-beta", type=float, default=None,
                   help="EXPERIMENTAL, opt-in (K screen, 12/01/26): upweight rows observed in a "
                        "minority set of readouts by (n_other / n_focus) ** beta in the component "
                        "M-step (mixing weights unweighted). Focus readouts: those measured in "
                        "fewer than 25%% of the rows of the best-covered readout. 1 = equal total "
                        "pull, 0.5 = partial. Default: off, job kwargs unchanged.")


# Default MV iteration cap under SQUAREM (11/26/26): the 28 bootscheme SQUAREM fits
# that hit 50k all converged by 98,925 iterations (test/fit_speed/cap_study.py).
SQUAREM_DEFAULT_MAX_EM_ITERS = 100000


ROW_BALANCE_SPARSE_FRACTION = 0.25


def _row_balance_dims(ms, dataset_label):
    """Readouts whose rows --row-balance-beta upweights (original column
    indices): those measured in fewer than ROW_BALANCE_SPARSE_FRACTION x the
    best-covered readout's rows. In a combined fit this picks the assays when
    they cover few rows (e.g. SCN5A, BRCA2 exon 13) and leaves the fit alone
    when most rows carry assay data (MSH2, F9); in a functional fit it picks
    the sparse assays (TP53 KawOligo, TSC2 cliPE / immune SGE)."""
    names = list(ms.dataset_names)
    X = np.asarray(ms.scores, dtype=float)
    sa = getattr(ms, "_sample_assignments", None)
    if sa is not None:  # coverage on the rows the fit uses (in at least one sample)
        X = X[np.asarray(sa, dtype=bool).reshape(len(X), -1).any(axis=1)]
    cov = (~np.isnan(X)).sum(axis=0)
    dims = [i for i, c in enumerate(cov) if 0 < c < ROW_BALANCE_SPARSE_FRACTION * cov.max()]
    print(f"  {dataset_label}: row balance on sparse readouts: {[names[i] for i in dims] or 'none (no-op)'}")
    return dims or None


def _fit_options(args):
    """--weight-neff / --tied-population as the fit_options dict job generation takes."""
    if (getattr(args, "component_pool", "standard") != "standard"
            and getattr(args, "regularization_type", None) != args.component_pool):
        raise SystemExit(f"--component-pool {args.component_pool} needs --extra-sample {args.component_pool}")
    if (getattr(args, "pool_fit", "staged") != "staged"
            and getattr(args, "component_pool", "standard") == "standard"):
        raise SystemExit("--pool-fit standard needs --component-pool all_assayed")
    return {"weight_neff": getattr(args, "weight_neff", "weighted"),
            "tied_population": bool(getattr(args, "tied_population", False)),
            "noise_floor": bool(getattr(args, "noise_floor", False)),
            "noise_floor_shape": getattr(args, "noise_floor_shape", "full"),
            "components_by_dataset": (json.load(open(args.components_file))
                                      if getattr(args, "components_file", None) else None),
            "strata": bool(getattr(args, "strata", False)),
            "strata_min": getattr(args, "strata_min", 5),
            **({"strata_by": args.strata_by}
               if getattr(args, "strata_by", "consequence") != "consequence" else {}),
            "bootstrap_scheme": getattr(args, "bootstrap_scheme", None),
            "bootstrap_min_cell": getattr(args, "bootstrap_min_cell", 5),
            "bootstrap_n_minus_one": bool(getattr(args, "bootstrap_n_minus_one", False)),
            "em_accelerator": getattr(args, "em_accelerator", "none"),
            "max_em_iters": (getattr(args, "max_em_iters", None)
                             if getattr(args, "max_em_iters", None) is not None
                             else SQUAREM_DEFAULT_MAX_EM_ITERS
                             if getattr(args, "em_accelerator", "none") == "squarem" else None),
            "completed_moments_einsum": getattr(args, "completed_moments_einsum", "exact"),
            # opt-in: the key exists only when set, so default fit_options are unchanged
            **({"component_pool": args.component_pool}
               if getattr(args, "component_pool", "standard") != "standard" else {}),
            **({"bootstrap_strata": args.bootstrap_strata}
               if getattr(args, "bootstrap_strata", "sample") != "sample" else {}),
            **({"pool_fit": args.pool_fit}
               if getattr(args, "pool_fit", "staged") != "staged" else {}),
            **({"staged_source": args.staged_source}
               if getattr(args, "staged_source", "plp") != "plp" else {}),
            **({"staged_estep": True} if getattr(args, "staged_estep", False) else {}),
            **({"row_balance_beta": float(args.row_balance_beta)}
               if getattr(args, "row_balance_beta", None) is not None else {}),
            **({"gaussian_only": True} if getattr(args, "gaussian_only", False) else {})}


def _merge_condition_manifests(output_root: str, condition_labels: list, target_array_size: int) -> None:
    """Repack every condition's jobs (built under <output_root>/<label>/jobs/)
    into one shared <output_root>/jobs/ array, in condition order. Each job is
    tagged with its condition so hpc/run_array_task.py writes results to
    <output_root>/<label>/<dataset_name>/, the per-condition tree
    hpc/aggregate_results.py --per-condition aggregates.
    """
    all_jobs, conditions, n_bootstraps = [], {}, None
    for label in condition_labels:
        jobs_dir = Path(output_root) / label / "jobs"
        with open(jobs_dir / "job_index.json") as f:
            index = json.load(f)
        n_bootstraps = index["n_bootstraps"]
        start = len(all_jobs)
        for array_file in sorted(jobs_dir.glob("array_*.pkl")):
            with open(array_file, "rb") as f:
                cjobs = pickle.load(f)
            for cjob in cjobs:
                cjob["condition"] = label
            all_jobs.extend(cjobs)
            array_file.unlink()  # superseded by the merged copy below
        conditions[label] = {"job_index_range": [start, len(all_jobs)],
                             **{k: v for k, v in index.items() if k not in
                                ("total_jobs", "num_arrays", "jobs_per_array", "job_index", "packing")}}
    print(f"\nMerging {len(all_jobs)} jobs from {len(condition_labels)} condition(s) "
          f"{condition_labels} into one job array under {output_root}/jobs/")
    total_jobs, num_arrays = _save_manifest(output_root, all_jobs, target_array_size, n_bootstraps,
                                            {"condition_order": list(condition_labels),
                                             "conditions": conditions})
    _print_next_steps(output_root, total_jobs, num_arrays)
    print("\nAggregate each condition separately once its jobs finish:")
    print(f"  python {_SCRIPT_DIR}/aggregate_results.py {output_root} --per-condition")


def run_pathogenic_share_conditions(args):
    """Build one condition per --pathogenic-share value (each through the
    subcommand's normal builder, into <output-dir>/tau_<TAU>/) and merge them
    into one job array in the order given."""
    root = args.output_dir
    labels = []
    for tau in args.pathogenic_share:
        label = f"tau_{tau:g}"
        print(f"\n{'#' * 80}\nCondition {label} (pathogenic share {tau:g})\n{'#' * 80}")
        sub = copy.copy(args)
        sub.output_dir = os.path.join(root, label)
        sub.pathogenic_share_value = tau if tau > 0 else None
        args.func(sub)
        labels.append(label)
    if getattr(args, "list_only", False):
        return
    _merge_condition_manifests(root, labels, args.target_array_size)


def run_predictor_transform_conditions(args):
    """Build one condition per --predictor-transform value (each through the
    subcommand's normal builder, into <output-dir>/ptx_<TRANSFORM>/, at the one
    --pathogenic-share value if given) and merge them into one job array. Each
    condition dir gets a predictor_transform.txt marker, which mv_analysis/
    config.py reads so scoring rebuilds the scores on the same scale."""
    from src.assay_calibration.multivariate_data.predictors import PREDICTOR_TRANSFORMS
    taus = getattr(args, "pathogenic_share", None) or [0]
    if len(taus) != 1:
        raise SystemExit("--predictor-transform takes a single --pathogenic-share value")
    root = args.output_dir
    labels = []
    for transform in args.predictor_transform:
        if transform not in PREDICTOR_TRANSFORMS:
            raise SystemExit(f"unknown --predictor-transform {transform!r}")
        label = f"ptx_{transform}"
        print(f"\n{'#' * 80}\nCondition {label} (predictor transform {transform}, "
              f"pathogenic share {taus[0]:g})\n{'#' * 80}")
        sub = copy.copy(args)
        sub.output_dir = os.path.join(root, label)
        sub.predictor_transform_value = transform
        sub.pathogenic_share_value = taus[0] if taus[0] > 0 else None
        args.func(sub)
        with open(os.path.join(sub.output_dir, "predictor_transform.txt"), "w") as f:
            f.write(transform + "\n")
        labels.append(label)
    if getattr(args, "list_only", False):
        return
    _merge_condition_manifests(root, labels, args.target_array_size)


def _add_common_args(p):
    p.add_argument("--output-dir", required=True, help="Directory for jobs and results")
    p.add_argument("--target-array-size", type=int, default=1000,
                   help="Target SLURM array size of the default layout (default: 1000). "
                        "submit_array.sh TASKS=<n|auto> can re-lay the tasks out for the "
                        "machine at submission without re-running prepare.py.")
    p.add_argument("--packing", choices=["balanced", "contiguous"], default="balanced",
                   help="Which compact jobs share an array file: 'balanced' (default) evens "
                        "out estimated work (hpc/packing.py); 'contiguous' is the legacy "
                        "consecutive slicing. Scheduling only: CPU-path fit results are "
                        "bitwise unchanged.")
    p.add_argument("--n-jobs", type=int, default=30,
                   help="Parallel workers for job generation (default: 30)")
    p.add_argument("--seed", type=_parse_seed, default=DEFAULT_MASTER_SEED,
                   help="Master reproducibility seed (default: 0, matches historical "
                        "bootstrap composition). Pass a non-zero int to also perturb "
                        "bootstrap composition, or 'none' to opt out entirely (true "
                        "entropy, non-reproducible).")


def main():
    parser = argparse.ArgumentParser(
        description="ExCALIBR batch job manifest generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # ── default / pillar_project ─────────────────────────────────────────────
    def _add_default_mode_args(p):
        _add_common_args(p)
        p.add_argument("--dataframe", default=None,
                       help="Input TSV/CSV (default: integrated_variant_effect_dataset_pp_final.tsv.gz)")
        p.add_argument("--ingestion-profile", default=None,
                       help="Named dataframe + label rules (src/assay_calibration/data_utils/ingestion.py): "
                            "v2_pp (default), v3_pp (ExCALIBR paper: cDNA stop/start/frameshift variants "
                            "flagged, P/LP label removed from synonymous variants in non-splicing assays), "
                            "v2_pp_ldlr. Sets --dataframe; giving another profile's file is an error.")
        p.add_argument("--config-file", default=None,
                       help="Dataset config JSON (default: dataset_configs_jan_2026.json)")
        p.add_argument("--em-accelerator", choices=["none", "squarem"], default="none",
                       help="EXPERIMENTAL, opt-in univariate EM accelerator (cfusn/squarem.py; "
                            "under evaluation, test/fit_speed/uv_squarem.py). Default none = plain "
                            "EM, job kwargs unchanged.")
        p.add_argument("--squarem-warmup-rel-tol", type=float, default=None,
                       help="With --em-accelerator squarem: plain EM steps until one gains less "
                            "than this relative amount (|dobj|/|obj|) before extrapolating "
                            "(default: cfusn/squarem.py DEFAULT_WARMUP_REL_TOL).")
        p.add_argument("--population-type", default=None)
        p.add_argument("--missense-controls-only", action="store_true",
                       help="Restrict the P/LP and B/LB samples to missense variants "
                            "(population/synonymous/extra samples unaffected; combine with "
                            "--population-type gnomAD_missense_nsSNV for a missense-only "
                            "population sample). Must match at calibration.")
        p.add_argument("--missense-plp-only", action="store_true",
                       help="Restrict only the P/LP sample to missense (B/LB, population, synonymous "
                            "unchanged). Must match at calibration.")
        p.add_argument("--plp-subsample-n", default=None,
                       help="Keep the P/LP label on a random subset of this many P/LP rows ('missense' = "
                            "the dataset's missense P/LP count): matched-count control. Must match at calibration.")
        p.add_argument("--plp-subsample-seed", type=int, default=0)
        p.add_argument("--plp-weight", choices=["none", "all_plp"], default="none",
                       help="'all_plp': upweight the (restricted) P/LP sample so its total M-step pull "
                            "equals the unrestricted all-type P/LP sample's (sample_proportions). Fit-only.")
        p.add_argument("--extra-sample-pull", choices=["full", "plp_all", "plp", "plp_ptv"], default="full",
                       help="Total M-step pull of the extra sample: its own size (full), the all-type "
                            "P/LP sample's, the P/LP sample's as used, or the number of P/LP variants that "
                            "are PTVs (plp_ptv). Fit-only.")
        p.add_argument("--components-plus-one", action="store_true",
                       help="Fit one more component than each dataset's selected n_c (e.g. 3c -> 4c).")
        p.add_argument("--extra-sample", dest="extra_sample", default=None,
                       choices=["all_assayed", "all_snv", "all_nsSNV", "all_missense_snv", "ptv"],
                       help="Add a 5th sample fit with its own weights over the shared "
                            "components but never used in lr+ or prior estimation -- e.g. "
                            "'ptv' (stop-gained of any length + frameshift). Must match at "
                            "calibration.")
        p.add_argument("--regularization-type", dest="extra_sample", default=None,
                       help=argparse.SUPPRESS)  # deprecated name of --extra-sample
        p.add_argument("--components", nargs="+", type=int, default=None,
                       help="Override component counts (default: per-config)")
        p.add_argument("--force-gaussian", action="store_true",
                       help="Ablation: lock skew=0 throughout init and every EM "
                            "M-step, collapsing skew-normal components to plain "
                            "Gaussians while keeping the rest of the pipeline "
                            "(bootstraps, fit counts, constraints) identical")
        p.add_argument("--datasets", nargs="+", default=None,
                       help="Only generate jobs for these Dataset name(s) (as they "
                            "appear in --dataframe's Dataset column), instead of "
                            "every unique dataset found there. Combinable with "
                            "--datasets-file/--genes (union of all given).")
        p.add_argument("--datasets-file", default=None,
                       help="Path to a text file with one Dataset name per line "
                            "(blank lines and '#'-prefixed comments ignored) to "
                            "restrict job generation to, instead of every unique "
                            "dataset in --dataframe. Combinable with --datasets "
                            "/--genes (union of all given).")
        p.add_argument("--genes", nargs="+", default=None,
                       help="Only generate jobs for datasets whose Gene column "
                            "matches one of these gene(s) (case-insensitive), i.e. "
                            "every dataset for that gene in --dataframe, regardless "
                            "of whether it appears in --config-file. Combinable with "
                            "--datasets/--datasets-file (union of all given).")
        p.add_argument("--complement-components", action="store_true",
                       help="For each dataset, run only the component count(s) NOT "
                            "already pinned in --config-file (e.g. run 3c if the "
                            "config pins 2c; run nothing if it pins \"all\"). "
                            "Datasets absent from --config-file are unaffected and "
                            "still get every component ([2, 3]). Requires "
                            "--config-file; incompatible with --components.")
        p.add_argument("--preset", choices=list(_BOOTSTRAP_PRESETS), default="finest",
                       help="Bootstrap/fit-count shorthand (n_bootstraps, fits_per_bootstrap): "
                            f"{_BOOTSTRAP_PRESETS} -- see run_pipeline.py's identical "
                            "BOOTSTRAP_PRESETS / docs/configuration.md#quality-vs-speed-presets. "
                            "Default 'finest' == today's previously-hardcoded "
                            f"(1000 bootstraps, {_DEFAULT_NUM_FITS} fits) behavior. "
                            "--n-bootstraps/--fits-per-bootstrap each override just that "
                            "one setting.")
        p.add_argument("--n-bootstraps", type=int, default=None,
                       help="(Advanced) overrides --preset's n_bootstraps.")
        p.add_argument("--fits-per-bootstrap", type=int, default=None,
                       help="(Advanced) overrides --preset's fits_per_bootstrap "
                            "(applied to every component count).")
        p.add_argument("--spliceai-threshold", default="0.2",
                       help="Ablation: SpliceAI DS_{AG,AL,DG,DL} threshold used by "
                            "Scoreset.splicing_filter for assays that don't detect "
                            "splice effects (default: 0.2, matching the prior "
                            "hardcoded behavior). Pass 'none' to disable SpliceAI-"
                            "score-based filtering entirely (keep all rows regardless "
                            "of SpliceAI score).")
        p.add_argument("--disable-vep-splice-filter", action="store_true",
                       help="Ablation: skip the VEP splice-consequence-based row drop "
                            "in Scoreset.splicing_filter (default: filter is applied, "
                            "matching prior hardcoded behavior).")
        return p

    p_def = sub.add_parser("default", help="Univariate Scoreset from integrated TSV")
    _add_default_mode_args(p_def)
    p_def.set_defaults(func=run_default, clinvar_default_release="2025",
                       tavtigian_posterior_decimals="none")

    p_pillar = sub.add_parser(
        "pillar_project",
        help="Same as 'default' (ClinVar 2025; datasets forced to 2018 are "
             "unaffected), with Tavtigian c "
             "computed with rule posteriors rounded to 3 decimals at calibration, "
             "as in the ExCALIBR manuscript",
    )
    _add_default_mode_args(p_pillar)
    # pillar_project reproduces the ExCALIBR manuscript: rule posteriors
    # rounded to 3 decimals when solving for c at calibration.
    p_pillar.set_defaults(func=run_default, clinvar_default_release="2025",
                          tavtigian_posterior_decimals="3")

    # ── mavedb ───────────────────────────────────────────────────────────────
    p_mv = sub.add_parser("mavedb", help="Univariate Scoreset.from_mavedb")
    _add_common_args(p_mv)
    p_mv.add_argument("--dataframe", required=True)
    p_mv.add_argument("--score-cols", nargs="+", required=True,
                      help="Score columns to iterate over")
    p_mv.add_argument("--dataset-col", default="gene_symbol")
    p_mv.add_argument("--population-type", default=None)
    p_mv.add_argument("--extra-sample", "--regularization-type", dest="regularization_type", default=None)
    p_mv.add_argument("--components", nargs="+", type=int, default=None)
    p_mv.add_argument("--splice-measure",
                      type=lambda x: x.lower() in ("yes", "true", "1"),
                      required=True, metavar="yes|no")
    p_mv.set_defaults(func=run_mavedb)

    # ── basicscoreset ────────────────────────────────────────────────────────
    p_bs = sub.add_parser("basicscoreset", help="Univariate BasicScoreset")
    _add_common_args(p_bs)
    grp = p_bs.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dataframe", default=None,
                     help="CSV/TSV with Dataset + score + sample_assignments columns")
    grp.add_argument("--data-dir", default=None,
                     help="Directory of per-dataset CSV files")
    p_bs.add_argument("--components", nargs="+", type=int, default=None,
                      help="Fallback component counts when no config-file match (default: 2 3)")
    p_bs.add_argument("--n-bootstraps", type=int, default=_DEFAULT_N_BOOTSTRAPS,
                      help=f"Bootstrap iterations (default: {_DEFAULT_N_BOOTSTRAPS})")
    p_bs.add_argument("--fits-3c", type=int, default=_DEFAULT_NUM_FITS,
                      help=f"Fits per bootstrap for 3c (default: {_DEFAULT_NUM_FITS}; "
                           "set to 8 to cover exactly the 2^3 lambda sign patterns)")
    p_bs.add_argument("--fits-2c", type=int, default=_DEFAULT_NUM_FITS,
                      help=f"Fits per bootstrap for 2c (default: {_DEFAULT_NUM_FITS}; "
                           "set to 4 to cover exactly the 2^2 lambda sign patterns)")
    p_bs.add_argument("--config-file", default=None,
                      help="dataset_configs JSON for per-dataset n_c lookup")
    p_bs.add_argument("--name-strip", default=None,
                      help="Regex to strip robustness suffix before config lookup "
                           r"(e.g. '_ds[0-9]+_s[0-9]+$|_disc[0-9.]+_s[0-9]+$')")
    p_bs.add_argument("--em-accelerator", choices=["none", "squarem"], default="none",
                      help="EXPERIMENTAL, opt-in univariate EM accelerator (cfusn/squarem.py; "
                           "under evaluation, test/fit_speed/uv_squarem.py). Default none = plain "
                           "EM, job kwargs unchanged.")
    p_bs.add_argument("--squarem-warmup-rel-tol", type=float, default=None,
                      help="With --em-accelerator squarem: plain EM steps until one gains less "
                           "than this (relative) before extrapolating (default: cfusn/squarem.py "
                           "DEFAULT_WARMUP_REL_TOL).")
    p_bs.set_defaults(func=run_basicscoreset)

    # ── multivariate ─────────────────────────────────────────────────────────
    p_multi = sub.add_parser("multivariate", help="MultiScoreset for multi-assay genes")
    _add_common_args(p_multi)
    p_multi.add_argument("--dataframe", default=None)
    p_multi.add_argument("--genes", nargs="+", default=None,
                         help="Specific genes to process (default: all multi-assay)")
    p_multi.add_argument("--exclude-genes", nargs="+", default=None,
                         help="Genes to drop from the run")
    p_multi.add_argument("--components", nargs="+", type=int, default=[4],
                         help="Component counts (default: 4)")
    p_multi.add_argument("--constraints", nargs="+",
                         choices=["con", "unc", "both"], default=["unc"],
                         help="Constraint modes (default: unc)")
    p_multi.add_argument("--init-strategy", default="kmeans",
                         choices=["kmeans", "anchored", "staged"],
                         help="staged (EXPERIMENTAL): EM starts from 1 k-means component on "
                              "the B/LB + synonymous rows and K-1 on the P/LP rows (P/LP "
                              "padded with unlabelled low-benign-density rows when too few).")
    p_multi.add_argument("--bootstrap-strata", "--pool-strata", dest="bootstrap_strata", default="sample",
                         choices=["sample", "membership"], help="See `mv_all --help`.")
    p_multi.add_argument("--component-pool", default="standard", choices=["standard", "all_assayed"],
                         help="EXPERIMENTAL. all_assayed: fit the components label-free on every "
                              "assayed variant (needs --extra-sample all_assayed), then refit each "
                              "labelled sample's weights with the components frozen. Default "
                              "standard leaves jobs unchanged.")
    p_multi.add_argument("--pool-fit", default="staged", choices=["staged", "standard"],
                         help="EXPERIMENTAL, with --component-pool all_assayed. staged (default): EM on "
                              "the pool alone, then frozen-component weight refit (staged all-assayed). "
                              "standard: the all-assayed sample (assayed minus labelled) beside the "
                              "labelled samples in the usual EM (standard all-assayed).")
    p_multi.add_argument("--max-dimensions", type=int, default=None,
                         help="Skip genes with more datasets than this")
    p_multi.add_argument("--population-type", default=None)
    p_multi.add_argument("--extra-sample", "--regularization-type", dest="regularization_type", default=None,
                         choices=["all_assayed", "all_snv", "all_nsSNV", "all_missense_snv", "ptv"],
                         help="Adds a 5th sample role retaining variants regardless of "
                              "clinical label -- 'all_assayed' (every assayed variant; "
                              "used by this session's staged-init experiments) or one of "
                              "the SNV-subset variants. Supported for --gene-set "
                              "labelseq and integrated (the default); not yet wired for "
                              "fgfr/tp53/card11/tsc2/combined.")
    p_multi.add_argument("--n-bootstraps", type=int, default=1000)
    p_multi.add_argument("--num-fits", type=int, default=100,
                         help="Override dynamic NUM_FITS (default: 100). "
                              "Ignored when --greedy-restarts is set.")
    p_multi.add_argument("--greedy-restarts", action="store_true",
                         help="Replace the fixed single-pattern-per-mode "
                              "restart with an adaptive sign-pattern search "
                              "(1 Gaussian restart + 1+K one-direction "
                              "restarts + 1+2K two-direction restarts, "
                              "coordinate ascent by held-out log-likelihood; "
                              "CPU only, ignored on --device gpu). Off by "
                              "default -- opt in per run.")
    p_multi.add_argument("--list-only", action="store_true",
                         help="Print gene groups and exit")
    p_multi.add_argument("--gene-set", default="integrated",
                         choices=["integrated", "fgfr", "tp53", "labelseq", "card11", "tsc2", "combined",
                                  "phenotype_sub"],
                         help="Ingestion source (default: integrated, the pre-existing "
                              "BRCA1/PTEN/MSH2/pillar-project path via --dataframe/--datasets). "
                              "Other values use the pluggable multivariate_data/*.py ingestion "
                              "modules and standardize on min_overlap_rows=1.")
    p_multi.add_argument("--rpvs-all", action="store_true",
                         help="[--gene-set tp53] Use the full RPV list instead of the "
                              "high-confidence subset (default: high-confidence only)")
    p_multi.add_argument("--kawoligo-mode", choices=["jitter", "categorical"], default=_tp53_default_kawoligo_mode(),
                         help="[tp53] 'categorical' fits KawOligo as a nominal categorical dim "
                              "(location model); 'jitter' is the earlier jittered {0,0.5,1} encoding "
                              "(default: tp53.DEFAULT_KAWOLIGO_MODE, categorical)")
    p_multi.add_argument("--kawoligo-seed", type=int, default=0,
                         help="[--gene-set tp53] Seed for KawOligo's jitter (default: 0)")
    p_multi.add_argument("--kawoligo-jitter-sigma", type=float, default=0.1,
                         help="[--gene-set tp53] Gaussian jitter sigma for KawOligo's "
                              "{Tetramer,Dimer,Monomer} -> {0,0.5,1} encoding (default: 0.1)")
    p_multi.add_argument("--fgfr-separate", action="store_true",
                         help="[--gene-set fgfr] Fit FGFR1/2/3/4 as separate MultiScoresets "
                              "(one per gene) instead of the default: pooling all target "
                              "genes' P/LP/B/LB/gnomAD/Synonymous variants into one combined "
                              "MultiScoreset")
    p_multi.add_argument("--no-log-transform", action="store_false",
                         dest="log_transform", default=True,
                         help="[--gene-set fgfr] Disable the default per-dimension natural-log "
                              "transform of scores before fitting (default: log-transform on)")
    p_multi.add_argument("--predictor-data-dir",
                         default="/data/ross/assay_calibration/predictor_calibrations/"
                                 "single_gene_calibration_data",
                         help="[--gene-set combined] Directory containing "
                              "{gene}/{gene}_{predictor}.csv.gz")
    from src.assay_calibration.multivariate_data.redundancy_collapse import PRESETS as _RC_PRESETS
    p_multi.add_argument("--redundancy-collapse-preset",
                         choices=sorted(_RC_PRESETS.keys()),
                         default=None,
                         help="Shortcut for --redundancy-collapse-block/-k using a named, "
                              "pre-validated block instead of typing out the dimension names "
                              "each time -- e.g. 'tp53_kato_pca2' expands to TP53's 8-dim "
                              "Kato_2003 panel -> 2 PCA components (redundancy_collapse.py's "
                              "PRESETS dict). Ignored (with a warning) if --redundancy-collapse-"
                              "block is also given explicitly.")
    p_multi.add_argument("--include-integrated-tp53", action="store_true",
                         help="Keep the integrated pipeline's own TP53 entry "
                              "(TP53_mv_clinvar_2018, 15D, ClinVar-2018 labels). Skipped "
                              "by default because TP53 is calibrated via --gene-set tp53; "
                              "the two are different ingestions, not duplicates.")
    p_multi.add_argument("--no-default-redundancy-collapse", action="store_true",
                         help="Disable the automatic TP53 collapse. --gene-set tp53 "
                              "applies " + repr(TP53_DEFAULT_COLLAPSE_PRESET) + " by "
                              "default (8 Kato_2003 dims -> 2 PCs, 16 -> 10 total); "
                              "pass this to fit all 16 dimensions instead. No effect "
                              "for other gene sets, or when an explicit "
                              "--redundancy-collapse-preset/-block is given.")
    p_multi.add_argument("--redundancy-collapse-block", nargs="+", default=None,
                         help="Manually collapse this named block of highly-correlated "
                              "dimensions (names must match the gene's own dataset_names, "
                              "e.g. TP53's 8-dim Kato_2003 panel) to --redundancy-collapse-k "
                              "principal components before fitting. Validated on real TP53/"
                              "LABEL-seq data as the ONLY safe mechanism for this -- see "
                              "src/assay_calibration/multivariate_data/redundancy_collapse.py's "
                              "module docstring for why the automatic modes below are "
                              "diagnostic-only, not safe unsupervised triggers. Applied to "
                              "every gene in this run whose dataset_names contain all of the "
                              "given names; silently skipped (with a printed note) for genes "
                              "that don't have them, so multi-gene sets like labelseq can pass "
                              "this once for the one gene it applies to.")
    p_multi.add_argument("--redundancy-collapse-k", type=int, default=None,
                         help="Target dimensionality for --redundancy-collapse-block "
                              "(required if that's set). Use "
                              "redundancy_collapse.choose_block_k for a data-driven "
                              "starting suggestion, not as an automatic decision.")
    p_multi.add_argument("--redundancy-collapse-auto", choices=["connected", "clique"], default=None,
                         help="DIAGNOSTIC/EXPERIMENTAL, not validated as safe: auto-detect and "
                              "collapse candidate redundant blocks via a correlation-threshold "
                              "graph (per gene). 'connected' allows transitive chaining and "
                              "was confirmed on real TP53 data to over-merge (13-14 of 16 dims "
                              "into one block at threshold 0.7-0.75) -- 'clique' (every pair "
                              "within a block must individually clear the threshold) fixes "
                              "that specific failure mode, but neither is safe from a second "
                              "confirmed issue: no single threshold is both safe and effective "
                              "across gene sets (real LABEL-seq Abundance/Abundance_HSP90i "
                              "pairs span r=0.30-0.72 and can land inside TP53's own r=0.6-0.88 "
                              "redundant range). Only use this to print candidates for review; "
                              "prefer --redundancy-collapse-block for anything actually run.")
    p_multi.add_argument("--redundancy-collapse-threshold", type=float, default=0.85,
                         help="[--redundancy-collapse-auto] Correlation threshold (default 0.85)")
    p_multi.add_argument("--redundancy-collapse-variance-threshold", type=float, default=0.87,
                         help="[--redundancy-collapse-auto] Variance-explained bar for "
                              "choosing each auto-detected block's k (default 0.87)")
    p_multi.set_defaults(func=run_multivariate)

    # ── predictor-mv ─────────────────────────────────────────────────────────
    p_pred = sub.add_parser("predictor-mv", help="BasicMultiScoreset from predictor CSVs")
    _add_common_args(p_pred)
    p_pred.add_argument("--data-dir", required=True,
                        help="Directory containing {gene}/{gene}_{predictor}.csv.gz")
    p_pred.add_argument("--genes", nargs="+", default=None)
    p_pred.add_argument("--exclude-genes", nargs="+", default=None,
                        help="Genes to drop from the run")
    p_pred.add_argument("--components", nargs="+", type=int, default=[4])
    p_pred.add_argument("--constraints", nargs="+",
                        choices=["con", "unc", "both"], default=["unc"])
    p_pred.add_argument("--init-strategy", default="kmeans",
                        choices=["anchored", "kmeans"])
    p_pred.add_argument("--n-bootstraps", type=int, default=1000)
    p_pred.add_argument("--num-fits", type=int, default=100,
                        help="Ignored when --greedy-restarts is set.")
    p_pred.add_argument("--greedy-restarts", action="store_true",
                        help="See `multivariate --help` for the same flag; "
                             "identical behavior here.")
    p_pred.add_argument("--sample-balance-beta", type=float, default=0,
                        help="Sample-balanced M-step β ∈ [0,1] (default: 0)")
    p_pred.add_argument("--sample-weight-transform", choices=["none", "log2", "ln"], default="none",
                        help="Make each sample class's total M-step contribution proportional "
                             "to log2(N)/ln(N) instead of raw N (default: none, i.e. standard "
                             "count-proportional EM). A gentler correction than --sample-balance-"
                             "beta=1 (full balancing); different functional form (log vs power "
                             "law), not reachable via any --sample-balance-beta value. Takes "
                             "precedence over --sample-balance-beta when both are set. NOTE: "
                             "'log2' and 'ln' give mathematically IDENTICAL fits (log2(N) = "
                             "ln(N)/ln(2), a global constant factor that cancels in every "
                             "M-step's normalized weighted average) -- running both is redundant, "
                             "pick either one.")
    p_pred.add_argument("--standardize-predictors", action="store_true",
                        help="Fit each predictor dimension (REVEL/MutPred2/AlphaMissense) on "
                             "z-scored (0 mean, unit std) scores instead of raw ~[0,1]-bounded "
                             "scores. Default off (byte-for-byte unchanged behavior). Plot axes/"
                             "display stay on the original raw scale regardless (BasicScoreset "
                             "keeps scores_raw) -- only what the EM fit itself consumes changes.")
    p_pred.set_defaults(func=run_predictor_mv)

    # ── mv_all ───────────────────────────────────────────────────────────────
    p_mv_all = sub.add_parser(
        "mv_all",
        help="Merge FGFR/TP53/LABEL-seq/CARD11/predictor-mv/combined (and, "
             "opt-in, the integrated pillar-project path) into ONE job array, "
             "in priority order",
    )
    _add_common_args(p_mv_all)
    p_mv_all.add_argument("--pipelines", nargs="+", choices=_MV_ALL_PIPELINE_CHOICES,
                       default=["labelseq", "tp53", "card11", "fgfr", "predictor-mv", "combined"],
                       help="Priority order -- earlier pipelines get lower array indices "
                            "(default: labelseq tp53 card11 fgfr predictor-mv combined). "
                            "'integrated' (BRCA1/PTEN/MSH2/pillar-project) is opt-in.")
    p_mv_all.add_argument("--dataframe", default=None,
                       help="Integrated variant-effect TSV/CSV, used by the 'integrated' "
                            "and 'combined' pipelines")
    p_mv_all.add_argument("--predictor-data-dir",
                       default="/data/ross/assay_calibration/predictor_calibrations/"
                               "single_gene_calibration_data",
                       help="Directory containing {gene}/{gene}_{predictor}.csv.gz, used "
                            "by 'predictor-mv' and 'combined'")
    p_mv_all.add_argument("--genes", nargs="+", default=None,
                       help="Restrict every pipeline to these genes (default: each "
                            "pipeline's own full gene set)")
    p_mv_all.add_argument("--exclude-genes", nargs="+", default=None)
    p_mv_all.add_argument("--include-integrated-tp53", action="store_true",
                       help="Keep the integrated pipeline's TP53 entry; skipped by "
                            "default since --pipelines tp53 covers it (see the "
                            "multivariate subcommand's flag of the same name).")
    p_mv_all.add_argument("--components", nargs="+", type=int, default=[4])
    p_mv_all.add_argument("--constraints", nargs="+",
                       choices=["con", "unc", "both"], default=["unc"])
    p_mv_all.add_argument("--init-strategy", default="kmeans",
                       choices=["kmeans", "anchored", "staged"])
    p_mv_all.add_argument("--extra-sample", dest="regularization_type", default=None,
                          choices=["all_assayed"],
                          help="EXPERIMENTAL, gene-set pipelines that support it (labelseq): add the "
                               "all_assayed sample (needed by --component-pool all_assayed).")
    p_mv_all.add_argument("--component-pool", default="standard", choices=["standard", "all_assayed"],
                          help="See `multivariate --help`.")
    p_mv_all.add_argument("--pool-fit", default="staged", choices=["staged", "standard"],
                          help="See `multivariate --help`.")
    p_mv_all.add_argument("--staged-source", default="plp", choices=["plp", "tail"],
                          help="EXPERIMENTAL, --init-strategy staged: where the K-1 non-benign start "
                               "components come from. plp (default): P/LP rows, padded with the nearest "
                               "low-benign-density rows when too few. tail: P/LP rows plus every row in "
                               "the bottom 10%% of benign density.")
    p_mv_all.add_argument("--staged-estep", action="store_true",
                          help="EXPERIMENTAL, --init-strategy staged: start the EM from one E-step's "
                               "weights on the uniform 1/K (as the k-means start does), not 1/K itself.")
    p_mv_all.add_argument("--bootstrap-strata", "--pool-strata", dest="bootstrap_strata", default="sample",
                          choices=["sample", "membership"],
                          help="EXPERIMENTAL, any MV fit: bootstrap strata. sample "
                               "(default) = production's one-hot sample x pattern; membership = each "
                               "labelled-membership combination (e.g. B/LB+population) x pattern, exact "
                               "per-sample counts.")
    p_mv_all.add_argument("--n-bootstraps", type=int, default=1000)
    p_mv_all.add_argument("--num-fits", type=int, default=100,
                          help="Ignored when --greedy-restarts is set.")
    p_mv_all.add_argument("--greedy-restarts", action="store_true",
                          help="See `multivariate --help` for the same flag; "
                               "identical behavior here, applied to every "
                               "pipeline in --pipelines.")
    p_mv_all.add_argument("--sample-balance-beta", type=float, default=0,
                       help="[predictor-mv] Sample-balanced M-step β ∈ [0,1] (default: 0)")
    p_mv_all.add_argument("--sample-weight-transform", choices=["none", "log2", "ln"], default="none",
                       help="[predictor-mv] See `predictor-mv --help` for the same flag; "
                            "identical behavior here.")
    p_mv_all.add_argument("--standardize-predictors", action="store_true",
                       help="[predictor-mv] See `predictor-mv --help` for the same flag; "
                            "identical behavior here.")
    p_mv_all.add_argument("--max-dimensions", type=int, default=None,
                       help="['integrated' pipeline only] skip genes with more datasets than this")
    p_mv_all.add_argument("--population-type", default=None,
                       help="['integrated' pipeline only]")
    p_mv_all.add_argument("--rpvs-all", action="store_true",
                       help="[tp53] use the full RPV list instead of the high-confidence subset")
    p_mv_all.add_argument("--kawoligo-mode", choices=["jitter", "categorical"], default=_tp53_default_kawoligo_mode(),
                       help="[tp53] 'categorical' fits KawOligo as a nominal categorical dim "
                            "(location model); 'jitter' is the earlier jittered {0,0.5,1} encoding "
                            "(default: tp53.DEFAULT_KAWOLIGO_MODE, categorical)")
    p_mv_all.add_argument("--kawoligo-seed", type=int, default=0,
                       help="[tp53] seed for KawOligo's jitter (default: 0)")
    p_mv_all.add_argument("--kawoligo-jitter-sigma", type=float, default=0.1,
                       help="[tp53] Gaussian jitter sigma for KawOligo's "
                            "{Tetramer,Dimer,Monomer} -> {0,0.5,1} encoding (default: 0.1)")
    p_mv_all.add_argument("--fgfr-separate", action="store_true",
                       help="[fgfr] fit FGFR1/2/3/4 as separate MultiScoresets instead of "
                            "the default: one pooled MultiScoreset across all target genes")
    p_mv_all.set_defaults(func=run_mv_all)
    for p in (p_multi, p_pred, p_mv_all):
        _add_pathogenic_share_arg(p)
        p.add_argument("--predictor-transform", nargs="+", default=None,
                       metavar="TRANSFORM",
                       help="Fit the computational predictor readouts (REVEL/MutPred2/"
                            "AlphaMissense) on a monotone transform of their scores: none, "
                            "logit, rank_int (multivariate_data/predictors.py). Each value "
                            "becomes its own condition <output-dir>/ptx_<TRANSFORM>/, merged "
                            "into one job array. Functional readouts are untouched.")
        p.add_argument("--combined-population", choices=["union", "intersection"], default="union",
                       help="[combined] Fit population: 'union' (default; every variant with "
                            "any score, plus the predictor-label copies of assayed variants) or "
                            "'intersection' (only variants with >=1 functional AND >=1 "
                            "predictor score, the population that is evaluated). Writes a "
                            "combined_population.txt marker that mv_analysis/config.py reads "
                            "so scoring rebuilds the same rows.")
        p.add_argument("--no-predictor-label-copies", dest="predictor_label_copies",
                       action="store_false", default=True,
                       help="[combined] One row per variant: a variant with >=1 functional "
                            "score keeps only its functional-release label (predictor-CSV label "
                            "cleared, no __predictor_dup copy); every other variant keeps its "
                            "predictor-CSV label. Writes a predictor_label_copies.txt marker "
                            "(\"false\") that mv_analysis/config.py reads.")
        p.add_argument("--row-builder", choices=["v2", "legacy"], default="v2",
                       help="[MV] Row construction. 'v2' (default): combined rows from "
                            "multivariate_data/rows.py (one row per protein change, SpliceAI "
                            "<= 0.2, one label source per row, predictors from the integrated "
                            "dataframe, training variants blanked) and averaged merged rows in "
                            "functional MultiScoresets. 'legacy': the pre-2026-11-19 rows. "
                            "Writes row_builder.txt and clinvar_release.txt markers that "
                            "mv_analysis/config.py reads.")

    args = parser.parse_args()
    if hasattr(args, "packing"):
        _PACK_OPTS["packing"] = args.packing
    # Pin the ClinVar default release for job generation before anything can
    # import mv_analysis.config, whose legacy-run fallback would otherwise set
    # it to 2026 for the whole process. An explicit environment value wins.
    os.environ.setdefault("MV_CLINVAR_DEFAULT_RELEASE", "2025")
    if getattr(args, "strata", False) and getattr(args, "output_dir", None):
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "strata.txt"), "w") as f:
            f.write("true\n")
    if hasattr(args, "row_builder"):
        os.environ["MV_ROW_BUILDER"] = args.row_builder
        if getattr(args, "output_dir", None):
            from src.assay_calibration.multivariate_data.common import resolve_clinvar_release
            os.makedirs(args.output_dir, exist_ok=True)
            with open(os.path.join(args.output_dir, "row_builder.txt"), "w") as f:
                f.write(args.row_builder + "\n")
            with open(os.path.join(args.output_dir, "clinvar_release.txt"), "w") as f:
                f.write(resolve_clinvar_release("__default__") + "\n")
    if getattr(args, "combined_population", "union") != "union":
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "combined_population.txt"), "w") as f:
            f.write(args.combined_population + "\n")
    if not getattr(args, "predictor_label_copies", True):
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "predictor_label_copies.txt"), "w") as f:
            f.write("false\n")

    # Sample one dataset slice to estimate per-worker memory more accurately
    _sample_slice = None
    df_path = getattr(args, "dataframe", None)
    if df_path and os.path.exists(df_path):
        try:
            sep = "\t" if df_path.endswith((".tsv.gz", ".tsv")) else ","
            _df_peek = pd.read_csv(df_path, sep=sep, low_memory=False)
            if "Dataset" in _df_peek.columns:
                first_ds = _df_peek["Dataset"].iloc[0]
                _sample_slice = _df_peek[_df_peek["Dataset"] == first_ds]
            else:
                _sample_slice = _df_peek.iloc[:500]
        except Exception:
            pass

    args.n_jobs = _resolve_n_jobs(args.n_jobs, sample_slice=_sample_slice)
    print("=" * 80)
    print(f"ExCALIBR job manifest — mode: {args.mode}  (workers: {args.n_jobs})")
    print("=" * 80)
    if getattr(args, "predictor_transform", None):
        run_predictor_transform_conditions(args)
    elif getattr(args, "pathogenic_share", None):
        run_pathogenic_share_conditions(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()

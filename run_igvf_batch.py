#!/usr/bin/env python
"""
IGVF Batch Processing - Run calibration pipeline across multiple datasets
from precomputed bootstrap fits (see the batch HPC workflow in the README).

Input:
  - A CSV/TSV containing all datasets, distinguished by a "Dataset" column
  - Precomputed bootstrap fits (gzipped JSON) keyed by dataset name
  - Optionally, a JSON config file mapping dataset names to
    [n_c, benign_method, {overrides}] for finer per-dataset control (most
    users won't need this -- see --dataset-configs below for the default
    behavior when it's omitted)

Example (typical usage, no --dataset-configs needed):
  python run_igvf_batch.py \\
      --dataset data/integrated_variant_effect_dataset.tsv.gz \\
      --precomputed-fits /path/to/bootstrap_results.json.gz \\
      --output-dir ./igvf_output

Example (advanced: per-dataset overrides via a config file):
  python run_igvf_batch.py \\
      --dataset data/integrated_variant_effect_dataset.tsv.gz \\
      --dataset-configs my_dataset_configs.json \\
      --precomputed-fits /path/to/bootstrap_results.json.gz \\
      --output-dir ./igvf_output \\
      --oob --splits-file /path/to/splits.pkl
"""
import os
import sys
import json
import argparse
import pickle
import gzip
import signal
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

from src.assay_calibration.pipeline.config import PipelineConfig, resolve_prior_mode, parse_master_seed
from src.assay_calibration.fit_utils.fit import DEFAULT_MASTER_SEED

from src.assay_calibration.data_utils.ingestion import (
    GENES_2018, check_fit_inputs, file_sha256, load_fit_inputs, resolve_profile)


def fitted_component_keys(bootstrap_results: Dict) -> list:
    """Component counts with fits ("2c", "3c", ... "4c" where it was run), smallest first."""
    keys = {k for seed in bootstrap_results.values() if isinstance(seed, dict)
            for k, v in seed.items() if v is not None and k[:-1].isdigit() and k.endswith("c")}
    return sorted(keys, key=lambda k: int(k[:-1]))


from src.assay_calibration.pipeline.visualize import (
    generate_visualizations,
    load_precomputed_fits,
    process_component_fits,
    plot_all_configs_comparison,
)
from src.assay_calibration.pipeline.model_selection import bootstrap_paired_test
from src.assay_calibration.pipeline.variant_evidence import compute_variant_table
from src.assay_calibration.pipeline.utils import (
    setup_logging,
    save_results,
    load_dataset_from_df,
)


def _parse_spliceai_threshold(raw) -> Optional[float]:
    """--spliceai-threshold CLI value -> float | None -- 'none' (any case)
    disables SpliceAI-score-based filtering entirely, matching
    hpc/prepare.py's own inline parsing of the same flag."""
    text = str(raw).strip().lower()
    return None if text == "none" else float(raw)


def parse_dataset_config(
    config_entry,
) -> Tuple[str, str, Dict]:
    """
    Parse a dataset config entry.

    Supports two formats:
      - ["3c", "avg"]                          -> n_c="3c", benign="avg", overrides={}
      - ["3c", "avg", {"liberal_monotonicity": false}] -> with overrides

    Recognized override keys include "liberal_monotonicity", "postprocess_point_ranges",
    and "scoreset_flipped_override" -- e.g.:
      {"n_c": "3c", "benign_method": "avg", "liberal_monotonicity": false}
    or list form:
      ["3c", "avg", {"liberal_monotonicity": false}]

    "pathogenic_percentile" and "benign_percentile" are NOT per-dataset overrides --
    they are global, batch-wide settings controlled only by the
    --pathogenic-percentile/--benign-percentile CLI flags, applied uniformly to
    every dataset in the run. Same for "filter_pathogenic_sample_by_lr"
    (controlled only by --filter-pathogenic-sample-by-lr) and
    "pathomechanism_method" (controlled only by --pathomechanism-method).
    """
    if isinstance(config_entry, dict):
        n_c = config_entry["n_c"]
        benign = config_entry.get("benign_method", "avg")
        overrides = {k: v for k, v in config_entry.items()
                     if k not in ("n_c", "benign_method")}
        return n_c, benign, overrides

    # List/tuple format
    n_c = config_entry[0]
    benign = config_entry[1] if len(config_entry) > 1 else "avg"
    overrides = config_entry[2] if len(config_entry) > 2 and isinstance(config_entry[2], dict) else {}
    return n_c, benign, overrides


def run_single_dataset(
    dataset_name: str,
    dataset_df: pd.DataFrame,
    bootstrap_results: Dict,
    n_c: str,
    benign_method: str,
    overrides: Dict,
    args,
    dataset_splits: Optional[Dict] = None,
    acmg_mapping_method: str = "tavtigian",
    output_name_suffix: str = "",
    clinvar_mode: str = "default",
) -> Optional[Dict]:
    """Run calibration for a single dataset within the batch.

    Parameters
    ----------
    dataset_df : pd.DataFrame
        Already filtered to just this dataset's rows by the caller (so that
        parallel/multi-process dispatch -- e.g. joblib's process-based
        backend -- only ever copies the small per-dataset slice into each
        worker, not the entire multi-dataset input CSV/TSV).
    n_c : str
        Component key, e.g. ``"2c"`` or ``"3c"``.  The special value
        ``"all"`` processes both 2c and 3c (with model selection saved
        but all components output).
    clinvar_mode : str
        ``"2018"``     – forced ClinVar 2018 (genes_2018 auto-detected or explicit)
        ``"default"``  – use dataset name / ``--clinvar-release`` arg as before
    """

    dataset_df = dataset_df.copy()
    if len(dataset_df) == 0:
        print(f"  SKIP {dataset_name}: no rows in dataset CSV")
        return None

    # Effective dataset name carries the method suffix; must be set on the
    # DataFrame before load_dataset_from_df, which filters by config.dataset_name.
    effective_name = dataset_name + output_name_suffix
    dataset_df["Dataset"] = effective_name

    # Determine ClinVar release
    if clinvar_mode == "2018":
        clinvar_release = "2018"
    elif "clinvar_2018" in dataset_name and "not_clinvar_2018" not in dataset_name:
        clinvar_release = "2018"
    else:
        clinvar_release = getattr(args, "clinvar_release", None) or "2025"

    # Build component list
    if n_c == "all":
        component_list = [2, 3]
    else:
        component_list = [int(n_c.replace("c", ""))]

    # Build per-dataset config
    config = PipelineConfig(
        dataset_csv=args.dataset,
        dataset_name=effective_name,
        output_dir=os.path.join(args.output_dir, dataset_name),
        components=component_list,
        use_median_prior=True,
        use_2c_equation=False,
        manual_prior=getattr(args, "manual_prior", None),
        liberal_monotonicity=overrides.get("liberal_monotonicity", True),
        postprocess_point_ranges=overrides.get(
            "postprocess_point_ranges", not getattr(args, "no_postprocess", False)
        ),
        auto_bidirectional=getattr(args, "auto_bidirectional", True),
        **({} if getattr(args, "benign_island_prune", True) else {"benign_island_min_frac": 0.0}),
        benign_method=benign_method,
        scoreset_flipped_override=overrides.get("scoreset_flipped_override", None),
        drop_wrong_side_pathogenic=overrides.get("drop_wrong_side_pathogenic", True),
        pathogenic_percentile=getattr(args, "pathogenic_percentile", 5.0),
        benign_percentile=getattr(args, "benign_percentile", None),
        filter_pathogenic_sample_by_lr=getattr(args, "filter_pathogenic_sample_by_lr", False),
        exclude_degenerate_prior_fits=getattr(args, "exclude_degenerate_prior_fits", False),
        keep_extreme_prior_fits=getattr(args, "keep_extreme_prior_fits", False),
        pathomechanism_method=getattr(args, "pathomechanism_method", None),
        pathomechanism_boundary_joint_prior=getattr(
            args, "pathomechanism_boundary_joint_prior", "product"
        ),
        compute_oob=args.oob,
        oob_min_samples=args.oob_min_samples,
        n_jobs=args.n_jobs_inner,
        auto_select_model=False,
        clinvar_release=clinvar_release,
        min_clinvar_star=args.min_clinvar_star,
        population_type=args.population_type,
        point_values=[1, 2, 3, 4, 5, 6, 7, 8],
        sample_names=args.sample_names if hasattr(args, "sample_names") else None,
        debug=args.debug if hasattr(args, "debug") else False,
        acmg_mapping_method=acmg_mapping_method,
        acmg_bayes_targets=overrides.get(
            "acmg_bayes_targets", getattr(args, "acmg_bayes_targets", None)
        ),
        acmg_bayes_floor_at_neutral=overrides.get(
            "acmg_bayes_floor_at_neutral", getattr(args, "acmg_bayes_floor_at_neutral", False)
        ),
        synonymous_exclusive=getattr(args, "synonymous_exclusive", False),
        missense_controls_only=getattr(args, "missense_controls_only", False),
        missense_plp_only=getattr(args, "missense_plp_only", False),
        plp_subsample_n=_parse_plp_subsample_n(getattr(args, "plp_subsample_n", None)),
        plp_subsample_seed=getattr(args, "plp_subsample_seed", 0),
        extra_sample=getattr(args, "extra_sample", None),
        force_benign_reference=getattr(args, "force_benign_reference", False),
        seed=getattr(args, "seed", None),
        spliceai_threshold=_parse_spliceai_threshold(getattr(args, "spliceai_threshold", "0.2")),
        vep_splice_filter=not getattr(args, "disable_vep_splice_filter", False),
        **_ingestion_config(args, dataset_name),
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(output_dir), dataset_name)

    print(f"  clinvar={clinvar_release}  mode={clinvar_mode}  acmg={acmg_mapping_method}")

    try:
        # Load scoreset
        scoreset = load_dataset_from_df(dataset_df, config)

        n_samples = len([s for s in scoreset.samples])
        logger.info(f"Dataset {dataset_name}: {len(scoreset.scores)} variants, "
                     f"{n_samples} samples, components={component_list} {benign_method}")

        # --viz-only fast path: when the calibration/LR-values for this exact
        # (n_c, benign_method) are already on disk, just reload them (via the
        # same _load_calibration_from_disk used by --all-configs' comparison
        # viz -- see its docstring for why log_lr_plus must stay the full
        # matrix there) and replot, instead of rerunning the full prior/
        # threshold computation in generate_visualizations below. Only
        # applies to a single concrete n_c (not "all", which needs the
        # model-selection step to even know which component to plot).
        if getattr(args, "viz_only", False) and n_c != "all":
            comp_key = f"{n_c}_{benign_method}"
            calib_path = output_dir / f"{dataset_name}_{comp_key}_calibration.json"
            lr_path = output_dir / f"{dataset_name}_{comp_key}_lr_values.json.gz"
            if calib_path.exists() and lr_path.exists():
                logger.info(f"  --viz-only: reloading existing {comp_key} calibration/LR values "
                            f"instead of recomputing")
                indv_summary = _load_calibration_from_disk(calib_path, lr_path)
                fits = [
                    seed_results[n_c] for seed_results in bootstrap_results.values()
                    if isinstance(seed_results, dict) and seed_results.get(n_c) is not None
                ]
                if not fits:
                    logger.warning(f"  --viz-only: no '{n_c}' fits found in precomputed_fits for "
                                    f"{dataset_name}, falling back to full recompute")
                else:
                    figure_path = output_dir / f"{dataset_name}_{comp_key}_visualization.png"
                    # Fork + waitpid with a timeout, matching the other
                    # plot_scoreset_best_config call sites in this file --
                    # signal.SIGALRM can't interrupt a hung C renderer (e.g.
                    # matplotlib's Agg backend), so this is the only reliable
                    # way to keep one bad dataset from blocking the batch.
                    child_pid = os.fork()
                    if child_pid == 0:
                        try:
                            from src.assay_calibration.plot_utils.utils import plot_scoreset_best_config, reference_config_label
                            fig = plot_scoreset_best_config(
                                dataset=dataset_name, scoreset=scoreset, indv_summary=indv_summary,
                                fits=fits, score_range=np.asarray(indv_summary["score_range"]),
                                config=reference_config_label(
                                    benign_method, scoreset,
                                    getattr(config, "force_benign_reference", False)),
                                n_c=n_c, n_samples=n_samples,
                                relax=False, flipped=indv_summary.get("scoreset_flipped", False),
                                pathogenic_percentile=config.pathogenic_percentile,
                                benign_percentile=config.benign_percentile,
                            )
                            fig.savefig(figure_path, dpi=150)
                            os._exit(0)
                        except Exception:
                            os._exit(1)
                    else:
                        ok = _wait_child(child_pid, 600, str(figure_path), logger)
                        if ok:
                            logger.info(f"  Saved visualization: {figure_path}")
                    return {comp_key: indv_summary}
            else:
                logger.info(f"  --viz-only: no existing {comp_key} calibration/LR values found "
                            f"under {output_dir}, falling back to full recompute")

        # Build selected_components dict
        selected_components = {f"{c}c": c for c in component_list}

        # Model selection (when processing multiple components)
        selected_k = None
        if len(component_list) > 1:
            try:
                test_result = bootstrap_paired_test(
                    bootstrap_results, verbose=False
                )
                selected_k = test_result["conservative_k"]
                logger.info(f"  Model selection: {selected_k}c")

                # Save model selection result
                test_file = output_dir / f"{dataset_name}_model_selection.json"
                with open(test_file, "w") as f:
                    json.dump(test_result, f, indent=2)
            except Exception as e:
                logger.warning(f"  Model selection failed: {e}")

        # Generate calibration for ALL components
        results = generate_visualizations(
            bootstrap_results=bootstrap_results,
            config=config,
            selected_components=selected_components,
            logger=logger,
            scoreset=scoreset,
        )

        if not results:
            logger.warning(f"  No results for {dataset_name}")
            return None

        if getattr(args, "viz_only", False):
            logger.info("  --viz-only: skipping variant table and calibration save")
            return results

        # generate_visualizations() looks up precomputed bootstrap fits by bare
        # component_key ("2c"/"3c") -- benign_method doesn't affect the fit
        # itself, only the downstream threshold/prior, so `results` comes back
        # keyed bare. Every *output filename* must disambiguate by
        # benign_method too, though (this is the single-config counterpart of
        # run_all_configs_for_dataset's comp_key = f"{n_c_str}_{benign_method}"),
        # otherwise two datasets run with different benign_method choices for
        # the same n_c collide on disk. Rename to compound keys here, once,
        # right before anything gets written -- this must not touch
        # `selected_components`/the generate_visualizations call above, which
        # need the bare form for the precomputed-fits lookup.
        bare_to_compound = {k: f"{k}_{benign_method}" for k in results}
        for bare_key, compound_key in bare_to_compound.items():
            old_png = output_dir / f"{config.dataset_name}_{bare_key}_visualization.png"
            if old_png.exists():
                new_png = output_dir / f"{config.dataset_name}_{compound_key}_visualization.png"
                old_png.rename(new_png)
                logger.info(f"  Renamed visualization: {new_png}")
        results = {bare_to_compound[k]: v for k, v in results.items()}

        # Per-variant evidence table
        for comp_key, calibration in results.items():
            variant_df = compute_variant_table(
                scoreset=scoreset,
                calibration=calibration,
                config=config,
                dataset_splits=dataset_splits,
                logger=logger,
            )
            table_path = output_dir / f"{config.dataset_name}_{comp_key}_variants.csv"
            variant_df.to_csv(table_path, index=False)
            logger.info(f"  Saved: {table_path} ({len(variant_df)} variants)")

        # Save calibration
        save_results(
            results=results,
            bootstrap_results=None,
            config=config,
            logger=logger,
            selected_k=selected_k,
        )

        return results

    except Exception as e:
        logger.error(f"  FAILED {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


def _wait_child(child_pid: int, timeout: int, label: str, logger) -> bool:
    """Wait for a forked child with timeout. Returns True if it exited cleanly."""
    import time
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        pid, st = os.waitpid(child_pid, os.WNOHANG)
        if pid != 0:
            if os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0:
                return True
            logger.error(f"  Process failed: {label}")
            return False
        time.sleep(1)
    os.kill(child_pid, signal.SIGKILL)
    os.waitpid(child_pid, 0)
    logger.warning(f"  Timed out ({timeout}s): {label}")
    return False


def _load_calibration_from_disk(calib_path: Path, lr_path: Path):
    """Load a calibration dict suitable for comparison viz from saved files.

    Supports both the compact (percentile-only) lr_values format and the
    legacy format that stored all 1000 bootstrap rows.

    `log_lr_plus` in the returned dict must stay the FULL per-bootstrap
    matrix whenever the file on disk has one -- plot_scoreset_best_config
    computes np.nanpercentile(log_lr_plus, [5,50,95]) itself. Setting
    log_lr_plus to the already-percentiled 3-row [p5,p50,p95] array (as this
    function used to, for BOTH formats) is NOT a no-op under a second
    np.nanpercentile pass: for the 5th percentile of 3 sorted values, linear
    interpolation gives ~90% weight to element 0 (p5) and ~10% to element 1
    (p50) -- i.e. 0.9*p5 + 0.1*p50 -- which measurably inflates the "5th
    percentile" curve wherever the true median is far above the true p5
    (exactly the bootstrap-instability signature of a dataset with very few
    controls). Confirmed on ASPA_Grønbæk-Thygesen_2024_abundance: this bug
    moved the reconstructed 5th-percentile peak from the correct 1.51 to
    4.23, enough to spuriously cross the +1 evidence threshold in a
    regenerated comparison plot even though the dataset's real point_ranges
    (computed once, correctly, during the original calibration run) are
    genuinely empty everywhere.
    """
    import gzip as _gzip
    with open(calib_path) as f:
        c = json.load(f)
    with _gzip.open(lr_path, "rt") as f:
        lr = json.load(f)

    # New compact format: precomputed percentile arrays (no raw per-bootstrap
    # matrix on disk to fall back to -- re-percentiling downstream is
    # unavoidable here and will carry the same small bias described above).
    if "log_lr_plus_p5" in lr:
        log_lr_pct = np.array([lr["log_lr_plus_p5"], lr["log_lr_plus_p50"], lr["log_lr_plus_p95"]])
        priors_pct = lr.get("priors_pct", [lr["prior"]] * 3)
        log_lr_plus_full = log_lr_pct
    else:
        # Legacy format: full 1000-row matrix — compute percentiles on load,
        # but keep the full matrix itself as log_lr_plus.
        llr = np.asarray(lr["log_lr_plus"])
        log_lr_pct = np.nanpercentile(llr, [5, 50, 95], axis=0)
        # This is the only point in this path where the full per-bootstrap
        # matrix is in hand, so it is where the EXPERIMENTAL
        # "tavtigian_evidence_point" percentile can be resolved. Note the
        # compact format above cannot support it at all: it stores only
        # p5/p50/p95, so the spread needed to solve for a percentile has
        # already been discarded on disk.
        if _EVIDENCE_POINT_RESOLVED.get("requested"):
            x, y, reached = resolve_evidence_point_percentile(llr)
            _EVIDENCE_POINT_RESOLVED.update(path=x, ben=y, reached=reached)
            if not reached:
                import warnings as _w
                _w.warn(
                    f"tavtigian_evidence_point: bootstrap band stays wider than one "
                    f"evidence point ({evidence_point_log_width():.3f} log-LR) even at "
                    f"the {x}th percentile -- this calibration does not resolve to one "
                    f"evidence point; treat its strength cap as unsupported rather than "
                    f"narrowing further.",
                    stacklevel=2,
                )
        priors_pct = [lr.get("prior")] * 3
        log_lr_plus_full = llr

    # Pathomechanism (--pathomechanism-prior) dual-curve fields, mirroring
    # the log_lr_plus/log_lr_pct loading above -- see
    # pipeline/utils.py::save_results for where these get written
    # ('log_lr_pathogenic_p5/p50/p95', 'prior_pathogenic_pct' in the compact
    # lr_values.json.gz; 'pathomechanism_prior' in the calibration JSON).
    # None for every non-pathomechanism run, matching
    # plot_dual_lr_plus_panel's own None-check no-op.
    log_lr_pathogenic_pct = None
    if "log_lr_pathogenic_p5" in lr:
        log_lr_pathogenic_pct = np.array(
            [lr["log_lr_pathogenic_p5"], lr["log_lr_pathogenic_p50"], lr["log_lr_pathogenic_p95"]]
        )
    elif "log_lr_pathogenic" in lr:
        log_lr_pathogenic_pct = np.nanpercentile(np.asarray(lr["log_lr_pathogenic"]), [5, 50, 95], axis=0)

    return {
        "prior": c["prior"],
        "priors_pct": priors_pct,
        "priors": priors_pct,
        "log_lr_plus": log_lr_plus_full,
        "point_ranges": {int(k): v for k, v in c["point_ranges"].items()},
        "score_range": lr["score_range"],
        "log_lr_pct": log_lr_pct,   # shape (3, n_score_points): p5, p50, p95
        "pathomechanism_prior": c.get("pathomechanism_prior"),
        "log_lr_pathogenic_pct": log_lr_pathogenic_pct,
        "C": None,
        "scoreset_flipped": c.get("scoreset_flipped", False),
    }


def _parse_plp_subsample_n(v):
    """None, 'missense', or an int (CLI gives strings)."""
    if v is None or v == "missense":
        return v
    return int(v)


def _run_one_combo(
    n_c_str: str,
    benign_method: str,
    fits: list,
    seeds: np.ndarray,
    dataset_df: pd.DataFrame,
    dataset_name: str,
    clinvar_release: str,
    output_dir_str: str,
    args,
    n_bootstrap_jobs: int,
    precomputed_log_fp_all=None,
    return_log_fp_all: bool = False,
    liberal_monotonicity: bool = True,
    postprocess_point_ranges: bool = True,
    filter_pathogenic_sample_by_lr: bool = False,
    pathomechanism_method: Optional[str] = None,
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Run one (n_c, benign_method) calibration combo and save to disk.

    Top-level function so joblib/loky can pickle it.
    Returns (comp_key, log_fp_all_fits) where log_fp_all_fits is the pre-filter
    log_fp array (shape: n_fits × score_range_points) when return_log_fp_all=True,
    otherwise None.  comp_key is None on skip/failure.
    """
    from argparse import Namespace as _NS
    comp_key = f"{n_c_str}_{benign_method}"
    output_dir = Path(output_dir_str)
    logger = setup_logging(output_dir_str, f"{dataset_name}_{comp_key}")

    n_c_int = int(n_c_str[0])
    config = PipelineConfig(
        dataset_csv=args.dataset,
        dataset_name=dataset_name,
        output_dir=output_dir_str,
        components=[n_c_int],
        use_median_prior=True,
        use_2c_equation=False,
        manual_prior=getattr(args, "manual_prior", None),
        liberal_monotonicity=liberal_monotonicity,
        postprocess_point_ranges=postprocess_point_ranges,
        benign_method=benign_method,
        clinvar_release=clinvar_release,
        min_clinvar_star=args.min_clinvar_star,
        population_type=args.population_type,
        point_values=[1, 2, 3, 4, 5, 6, 7, 8],
        n_jobs=n_bootstrap_jobs,
        synonymous_exclusive=getattr(args, "synonymous_exclusive", False),
        missense_controls_only=getattr(args, "missense_controls_only", False),
        missense_plp_only=getattr(args, "missense_plp_only", False),
        plp_subsample_n=_parse_plp_subsample_n(getattr(args, "plp_subsample_n", None)),
        plp_subsample_seed=getattr(args, "plp_subsample_seed", 0),
        extra_sample=getattr(args, "extra_sample", None),
        force_benign_reference=getattr(args, "force_benign_reference", False),
        acmg_mapping_method=getattr(args, "acmg_mapping_method", "tavtigian"),
        acmg_bayes_targets=getattr(args, "acmg_bayes_targets", None),
        acmg_bayes_floor_at_neutral=getattr(args, "acmg_bayes_floor_at_neutral", False),
        seed=getattr(args, "seed", None),
        pathogenic_percentile=getattr(args, "pathogenic_percentile", 5.0),
        benign_percentile=getattr(args, "benign_percentile", None),
        filter_pathogenic_sample_by_lr=filter_pathogenic_sample_by_lr,
        exclude_degenerate_prior_fits=getattr(args, "exclude_degenerate_prior_fits", False),
        keep_extreme_prior_fits=getattr(args, "keep_extreme_prior_fits", False),
        pathomechanism_method=pathomechanism_method,
        pathomechanism_boundary_joint_prior=getattr(
            args, "pathomechanism_boundary_joint_prior", "product"
        ),
        auto_bidirectional=getattr(args, "auto_bidirectional", True),
        **({} if getattr(args, "benign_island_prune", True) else {"benign_island_min_frac": 0.0}),
        spliceai_threshold=_parse_spliceai_threshold(getattr(args, "spliceai_threshold", "0.2")),
        vep_splice_filter=not getattr(args, "disable_vep_splice_filter", False),
        **_ingestion_config(args, dataset_name),
    )

    # Reload scoreset inside the worker (avoids large object serialization)
    scoreset = load_dataset_from_df(dataset_df, config)

    print(f"  [{dataset_name}] Running {comp_key} (bootstrap_jobs={n_bootstrap_jobs})...")
    calibration = process_component_fits(
        fits=fits,
        scoreset=scoreset,
        config=config,
        n_c=n_c_int,
        logger=logger,
        bootstrap_seeds=seeds,
        precomputed_log_fp_all=precomputed_log_fp_all,
        return_log_fp_all=return_log_fp_all,
    )
    if calibration is None:
        print(f"  [{dataset_name}] SKIP {comp_key}: calibration returned None")
        return None, None

    save_results({comp_key: calibration}, None, config, logger)
    log_fp_all = calibration.get('log_fp_all_fits') if return_log_fp_all else None
    return comp_key, log_fp_all


def _ingestion_config(args, dataset_name: str) -> Dict:
    """PipelineConfig fields recording which input this dataset is calibrated on."""
    return dict(ingestion_profile=getattr(args, "ingestion_profile", None) or "v2_pp",
                dataframe_sha256=getattr(args, "dataframe_sha256", None),
                fit_input_sha256=(getattr(args, "fit_input_hashes", None) or {}).get(dataset_name))


def _probe_config(dataset_name: str, args, clinvar_release: str) -> PipelineConfig:
    """Config carrying only what decides the Scoreset (no calibration settings)."""
    return PipelineConfig(
        dataset_csv=args.dataset,
        dataset_name=dataset_name,
        output_dir=args.output_dir,
        components=[2],
        benign_method="avg",
        clinvar_release=clinvar_release,
        min_clinvar_star=args.min_clinvar_star,
        population_type=args.population_type,
        synonymous_exclusive=getattr(args, "synonymous_exclusive", False),
        missense_controls_only=getattr(args, "missense_controls_only", False),
        missense_plp_only=getattr(args, "missense_plp_only", False),
        plp_subsample_n=_parse_plp_subsample_n(getattr(args, "plp_subsample_n", None)),
        plp_subsample_seed=getattr(args, "plp_subsample_seed", 0),
        extra_sample=getattr(args, "extra_sample", None),
        force_benign_reference=getattr(args, "force_benign_reference", False),
        spliceai_threshold=_parse_spliceai_threshold(getattr(args, "spliceai_threshold", "0.2")),
        vep_splice_filter=not getattr(args, "disable_vep_splice_filter", False),
        **_ingestion_config(args, dataset_name),
    )


def _input_hash(dataset_name: str, dataset_df: pd.DataFrame, clinvar_mode: str, args) -> str:
    """Hash of the scores and sample memberships this run would calibrate."""
    release = "2018" if clinvar_mode == "2018" else (getattr(args, "clinvar_release", None) or "2025")
    d = dataset_df.copy()
    d["Dataset"] = dataset_name
    return load_dataset_from_df(d, _probe_config(dataset_name, args, release)).fit_input_sha256()


def _detect_benign_sample_availability(dataset_df: pd.DataFrame, dataset_name: str, args) -> Tuple[bool, bool]:
    """Cheaply build a Scoreset for this dataset (no fitting) just to check
    which of the two benign-defining samples (Benign/Likely Benign,
    Synonymous) actually have any rows -- so callers can decide whether
    "avg" would be identical to "benign" (no synonymous) and whether a
    "synonymous" combo is even runnable, without waiting for a full
    _run_one_combo pass to find out.

    Returns (has_benign, has_synonymous).
    """
    probe_config = _probe_config(dataset_name, args, getattr(args, "clinvar_release", None) or "2025")
    scoreset = load_dataset_from_df(dataset_df, probe_config)
    has_benign = False
    has_synonymous = False
    for i, sample_name in enumerate(scoreset.sample_names):
        if scoreset.sample_counts[i] == 0:
            continue
        if sample_name == "Benign/Likely Benign":
            has_benign = True
        elif sample_name == "Synonymous":
            has_synonymous = True
    return has_benign, has_synonymous


def run_all_configs_for_dataset(
    dataset_name: str,
    df: pd.DataFrame,
    bootstrap_results: Dict,
    args,
    selected_config: Optional[Tuple[str, str]],
    clinvar_mode: str = "default",
    overrides: Optional[Dict] = None,
) -> None:
    """
    Run calibrations for every fitted n_c (2c, 3c, and 4c where run) x avg/benign
    and save JSON + lr_values to disk.  No visualization is generated here.

    Parallelism budget: n_jobs_inner (per-dataset CPU budget) is divided
    evenly across however many combos run concurrently.
    """
    import multiprocessing as _mp

    output_dir = Path(args.output_dir) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_name = dataset_name.replace("_clinvar_2018", "")
    dataset_df = df[df["Dataset"] == csv_name].copy()
    dataset_df["Dataset"] = dataset_name
    if len(dataset_df) == 0:
        print(f"  SKIP {dataset_name}: no rows in CSV")
        return

    clinvar_release = "2018" if clinvar_mode == "2018" else (getattr(args, "clinvar_release", None) or "2025")

    # Extract fits by n_c once in the parent process
    fits_by_nc: Dict[str, list] = {}
    seeds_by_nc: Dict[str, np.ndarray] = {}
    for n_c_str in fitted_component_keys(bootstrap_results):
        fits, seeds = [], []
        for seed in sorted(bootstrap_results, key=lambda k: int(k)):
            if n_c_str in bootstrap_results[seed] and bootstrap_results[seed][n_c_str] is not None:
                fits.append(bootstrap_results[seed][n_c_str])
                seeds.append(int(seed))
        if fits:
            fits_by_nc[n_c_str] = fits
            seeds_by_nc[n_c_str] = np.array(seeds)

    # A dataset with no Synonymous sample makes "avg" and "benign" compute the
    # exact same thing -- process_component_fits silently forces avg->benign
    # in that case (see its "No synonymous sample" warning). Detect this up
    # front so we can skip the redundant second run and just duplicate the
    # first one's output instead of paying for prior estimation, LR curves,
    # and variant-evidence assignment twice for an identical result.
    _, has_synonymous = _detect_benign_sample_availability(dataset_df, dataset_name, args)

    want_configs = [(nc, bm) for nc in fits_by_nc for bm in ("avg", "benign")]
    if has_synonymous and getattr(args, "include_synonymous_benign_method", False):
        want_configs += [(nc, "synonymous") for nc in fits_by_nc]

    # Determine which combos need to run
    combos_to_run = []
    redundant_avg_nc = set()  # n_c strings where avg==benign (no synonymous) -> copy, don't recompute
    for n_c_str, benign_method in want_configs:
        if n_c_str not in fits_by_nc:
            continue
        if benign_method == "synonymous" and not has_synonymous:
            continue  # shouldn't happen given the has_synonymous gate above, but stay safe
        if benign_method == "avg" and not has_synonymous:
            redundant_avg_nc.add(n_c_str)
            continue
        comp_key = f"{n_c_str}_{benign_method}"
        calib_path = output_dir / f"{dataset_name}_{comp_key}_calibration.json"
        old_calib_path = output_dir / f"{dataset_name}_{n_c_str}_calibration.json"
        is_selected = (n_c_str, benign_method) == selected_config
        use_old = (not calib_path.exists()) and is_selected and old_calib_path.exists()
        if args.skip_existing and (calib_path.exists() or use_old):
            label = f"{comp_key} (from {n_c_str})" if use_old else comp_key
            print(f"  SKIP {label}: already exists")
        else:
            combos_to_run.append((n_c_str, benign_method))

    if not combos_to_run and not redundant_avg_nc:
        return

    # Group combos by n_c: avg runs before benign within each group so log_fp
    # can be shared.  Groups run sequentially so the inner loky bootstrap pool
    # gets all available CPUs without competing with a sibling thread's pool.
    nc_groups: Dict[str, list] = {}
    for n_c_str, benign_method in combos_to_run:
        nc_groups.setdefault(n_c_str, []).append(benign_method)

    if args.n_jobs_inner == -1:
        total_inner = _mp.cpu_count()
    else:
        total_inner = max(1, args.n_jobs_inner)
    # Give all inner CPUs to bootstrap workers — no division needed since n_c
    # groups run one at a time.
    n_bootstrap_jobs = total_inner

    liberal_mono = (overrides or {}).get("liberal_monotonicity", True)
    postprocess = (overrides or {}).get(
        "postprocess_point_ranges", not getattr(args, "no_postprocess", False)
    )
    filter_pathogenic_sample_by_lr = getattr(args, "filter_pathogenic_sample_by_lr", False)
    pathomechanism_method = getattr(args, "pathomechanism_method", None)
    for n_c_str, benign_methods in nc_groups.items():
        ordered = sorted(benign_methods, key=lambda m: 0 if m == "avg" else 1)
        both_needed = set(ordered) == {"avg", "benign"}
        log_fp_all: Optional[np.ndarray] = None
        for benign_method in ordered:
            is_avg = benign_method == "avg"
            comp_key, returned_log_fp = _run_one_combo(
                n_c_str, benign_method,
                fits_by_nc[n_c_str], seeds_by_nc[n_c_str],
                dataset_df, dataset_name, clinvar_release,
                str(output_dir), args, n_bootstrap_jobs,
                precomputed_log_fp_all=log_fp_all if not is_avg else None,
                return_log_fp_all=is_avg and both_needed,
                liberal_monotonicity=liberal_mono,
                postprocess_point_ranges=postprocess,
                filter_pathogenic_sample_by_lr=filter_pathogenic_sample_by_lr,
                pathomechanism_method=pathomechanism_method,
            )
            if is_avg and returned_log_fp is not None:
                log_fp_all = returned_log_fp

    # No-synonymous datasets: "avg" was skipped above since it's identical to
    # "benign" -- duplicate benign's output under the avg filenames (with the
    # n_c/benign_method fields patched to say "avg") instead of leaving no
    # avg output at all, so anything expecting an avg config to exist (e.g.
    # a dataset_configs entry with benign_method="avg" as the selected
    # config) still finds one.
    for n_c_str in redundant_avg_nc:
        avg_calib = output_dir / f"{dataset_name}_{n_c_str}_avg_calibration.json"
        avg_lr = output_dir / f"{dataset_name}_{n_c_str}_avg_lr_values.json.gz"
        benign_calib = output_dir / f"{dataset_name}_{n_c_str}_benign_calibration.json"
        benign_lr = output_dir / f"{dataset_name}_{n_c_str}_benign_lr_values.json.gz"
        if avg_calib.exists() and avg_lr.exists():
            continue
        if not (benign_calib.exists() and benign_lr.exists()):
            continue  # benign itself didn't produce output (e.g. failed) -- nothing to copy
        with open(benign_calib) as f:
            cal = json.load(f)
        cal["n_c"] = f"{n_c_str}_avg"
        cal["benign_method"] = "avg"
        with open(avg_calib, "w") as f:
            json.dump(cal, f, indent=2)
        with gzip.open(benign_lr, "rt", encoding="utf-8") as f:
            lr = json.load(f)
        lr["n_c"] = f"{n_c_str}_avg"
        with gzip.open(avg_lr, "wt", encoding="utf-8") as f:
            json.dump(lr, f)
        print(f"  {n_c_str}_avg: no Synonymous sample -- identical to {n_c_str}_benign, copied instead of recomputing")


def _compute_all_configs_metrics(
    scoreset,
    cal_paths: Dict,  # comp_key → Path to raw calibration JSON
) -> Dict:
    """Compute confusion matrix, MCC, and coverage for each (n_c, benign) config.

    Loads point_ranges from the raw calibration JSON (same as analyze_pipeline_output.py
    / _recompute_points_from_calibration) to avoid any format mismatch introduced by
    _load_calibration_from_disk.

    Follows the same sign convention as build_confusion_matrix:
      pts < 0  → Normal  (benign evidence)
      pts == 0 → IR
      pts > 0  → Abnormal (pathogenic evidence)
    """
    from src.assay_calibration.plot_utils.utils import assign_points

    sample_names = [s[1] for s in scoreset.samples]
    if ("Pathogenic/Likely Pathogenic" not in sample_names
            or "Benign/Likely Benign" not in sample_names):
        return {}

    plp_col = sample_names.index("Pathogenic/Likely Pathogenic")
    blb_col = sample_names.index("Benign/Likely Benign")
    plp_mask = scoreset.sample_assignments[:, plp_col].astype(bool)
    blb_mask = scoreset.sample_assignments[:, blb_col].astype(bool)
    raw_scores = np.array(scoreset.scores, dtype=float)

    metrics = {}
    for comp_key, cal_path in cal_paths.items():
        try:
            with open(cal_path) as f:
                cal = json.load(f)
            if not cal.get("point_ranges"):
                continue

            points = np.array([assign_points(s, cal["point_ranges"]) for s in raw_scores])

            plp_pts = points[plp_mask]
            blb_pts = points[blb_mask]

            tp = int((plp_pts > 0).sum())
            fn_v = int((plp_pts < 0).sum())
            ir_plp = int((plp_pts == 0).sum())
            fp = int((blb_pts > 0).sum())
            tn = int((blb_pts < 0).sum())
            ir_blb = int((blb_pts == 0).sum())

            denom = float(((tp + fp) * (tp + fn_v) * (tn + fp) * (tn + fn_v)) ** 0.5)
            mcc = float((tp * tn - fp * fn_v) / denom) if denom > 0 else 0.0
            n_total = len(plp_pts) + len(blb_pts)
            n_classified = tp + tn + fp + fn_v
            coverage = float(n_classified / n_total) if n_total > 0 else 0.0
            accuracy = float((tp + tn) / n_classified) if n_classified > 0 else 0.0

            metrics[comp_key] = {
                "TP": tp, "TN": tn, "FP": fp, "FN": fn_v,
                "IR_PLP": ir_plp, "IR_BLB": ir_blb,
                "MCC": round(mcc, 4),
                "accuracy": round(accuracy, 4),
                "coverage": round(coverage, 4),
                "n_PLP": int(len(plp_pts)),
                "n_BLB": int(len(blb_pts)),
            }
        except Exception as e:
            print(f"  Metrics: failed for {comp_key}: {e}")

    return metrics


def generate_all_configs_viz(
    dataset_name: str,
    df: pd.DataFrame,
    bootstrap_results: Dict,
    args,
    selected_config: Optional[Tuple[str, str]],
    clinvar_mode: str = "default",
    overrides: Optional[Dict] = None,
) -> None:
    """
    Load saved calibrations from disk and generate:
      - per-config confusion metrics JSON (MCC, coverage, TP/TN/FP/FN)
      - individual best-config viz per (n_c, benign) combo
      - 4-way comparison PNG
    Skips any PNG that already exists when --skip-existing is set.
    """
    output_dir = Path(args.output_dir) / dataset_name
    logger = setup_logging(str(output_dir), dataset_name)

    clinvar_release = "2018" if clinvar_mode == "2018" else (getattr(args, "clinvar_release", None) or "2025")

    csv_name = dataset_name.replace("_clinvar_2018", "")
    dataset_df = df[df["Dataset"] == csv_name].copy()
    dataset_df["Dataset"] = dataset_name

    config_load = PipelineConfig(
        dataset_csv=args.dataset,
        dataset_name=dataset_name,
        output_dir=str(output_dir),
        components=[2],
        use_median_prior=True,
        use_2c_equation=False,
        manual_prior=getattr(args, "manual_prior", None),
        liberal_monotonicity=(overrides or {}).get("liberal_monotonicity", True),
        postprocess_point_ranges=(overrides or {}).get(
            "postprocess_point_ranges", not getattr(args, "no_postprocess", False)
        ),
        benign_method="avg",
        clinvar_release=clinvar_release,
        min_clinvar_star=args.min_clinvar_star,
        population_type=args.population_type,
        point_values=[1, 2, 3, 4, 5, 6, 7, 8],
        n_jobs=1,
        synonymous_exclusive=getattr(args, "synonymous_exclusive", False),
        missense_controls_only=getattr(args, "missense_controls_only", False),
        missense_plp_only=getattr(args, "missense_plp_only", False),
        plp_subsample_n=_parse_plp_subsample_n(getattr(args, "plp_subsample_n", None)),
        plp_subsample_seed=getattr(args, "plp_subsample_seed", 0),
        extra_sample=getattr(args, "extra_sample", None),
        force_benign_reference=getattr(args, "force_benign_reference", False),
        seed=getattr(args, "seed", None),
        pathogenic_percentile=getattr(args, "pathogenic_percentile", 5.0),
        benign_percentile=getattr(args, "benign_percentile", None),
        spliceai_threshold=_parse_spliceai_threshold(getattr(args, "spliceai_threshold", "0.2")),
        vep_splice_filter=not getattr(args, "disable_vep_splice_filter", False),
        **_ingestion_config(args, dataset_name),
    )
    scoreset = load_dataset_from_df(dataset_df, config_load)

    fits_by_nc: Dict[str, list] = {}
    for n_c_str in fitted_component_keys(bootstrap_results):
        fits = [bootstrap_results[seed][n_c_str]
                for seed in sorted(bootstrap_results, key=lambda k: int(k))
                if n_c_str in bootstrap_results[seed] and bootstrap_results[seed][n_c_str] is not None]
        if fits:
            fits_by_nc[n_c_str] = fits

    # Candidate combos to look for on disk: every fitted n_c x avg/benign, plus synonymous
    # variants if --include-synonymous-benign-method was used (loading is
    # tolerant of missing files below, so it's safe to always list these --
    # they're simply skipped when absent, e.g. no Synonymous sample).
    all_configs_effective = [(nc, bm) for nc in fits_by_nc for bm in ("avg", "benign")]
    if getattr(args, "include_synonymous_benign_method", False):
        all_configs_effective += [(nc, "synonymous") for nc in fits_by_nc]

    # Load calibrations from disk (new or old format)
    cal_paths: Dict[str, Path] = {}   # raw JSON paths, for metrics computation
    calibrations: Dict[str, Dict] = {}
    for n_c_str, benign_method in all_configs_effective:
        comp_key = f"{n_c_str}_{benign_method}"
        calib_path = output_dir / f"{dataset_name}_{comp_key}_calibration.json"
        lr_path = output_dir / f"{dataset_name}_{comp_key}_lr_values.json.gz"
        old_calib = output_dir / f"{dataset_name}_{n_c_str}_calibration.json"
        old_lr = output_dir / f"{dataset_name}_{n_c_str}_lr_values.json.gz"
        is_selected = (n_c_str, benign_method) == selected_config

        if calib_path.exists() and lr_path.exists():
            src_c, src_lr = calib_path, lr_path
        elif is_selected and old_calib.exists() and old_lr.exists():
            src_c, src_lr = old_calib, old_lr
        else:
            continue

        cal_paths[comp_key] = src_c
        try:
            calibrations[comp_key] = _load_calibration_from_disk(src_c, src_lr)
        except Exception as e:
            logger.warning(f"  Could not load {comp_key}: {e}")

    # Per-config metrics (confusion matrix, MCC, coverage)
    metrics: Dict = {}
    try:
        metrics = _compute_all_configs_metrics(scoreset, cal_paths)
        if metrics:
            metrics_path = output_dir / f"{dataset_name}_config_metrics.json"
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"  Saved: {metrics_path}")
            print(f"\n  Config metrics for {dataset_name}:")
            hdr = f"  {'Config':<22} {'MCC':>8} {'Acc':>7} {'Cov':>7} {'TP':>5} {'TN':>5} {'FP':>5} {'FN':>5} {'IR_P':>6} {'IR_B':>6}"
            print(hdr)
            print("  " + "-" * (len(hdr) - 2))
            for ck in [f"{n}_{b}" for n, b in all_configs_effective]:
                if ck not in metrics:
                    continue
                m = metrics[ck]
                sel = " *" if (selected_config and ck == f"{selected_config[0]}_{selected_config[1]}") else ""
                print(f"  {ck:<22} {m['MCC']:>8.3f} {m.get('accuracy', 0.0):>7.3f} {m['coverage']:>7.3f} "
                      f"{m['TP']:>5} {m['TN']:>5} {m['FP']:>5} {m['FN']:>5} "
                      f"{m['IR_PLP']:>6} {m['IR_BLB']:>6}{sel}")
    except Exception as e:
        logger.warning(f"  Metrics computation failed: {e}")

    # Individual viz per combo
    for n_c_str, benign_method in all_configs_effective:
        comp_key = f"{n_c_str}_{benign_method}"
        if comp_key not in calibrations or n_c_str not in fits_by_nc:
            continue
        fig_path = output_dir / f"{dataset_name}_{comp_key}_visualization.png"
        if args.skip_existing and fig_path.exists():
            print(f"  SKIP viz {comp_key}: already exists")
            continue

        calib = calibrations[comp_key]
        child_pid = os.fork()
        if child_pid == 0:
            try:
                from src.assay_calibration.plot_utils.utils import plot_scoreset_best_config, reference_config_label
                fig = plot_scoreset_best_config(
                    dataset=dataset_name,
                    scoreset=scoreset,
                    indv_summary=calib,
                    fits=fits_by_nc[n_c_str],
                    score_range=np.asarray(calib["score_range"]),
                    config=reference_config_label(
                        benign_method, scoreset,
                        getattr(config_load, "force_benign_reference", False)),
                    n_c=comp_key,
                    n_samples=scoreset.n_samples,
                    relax=False,
                    flipped=calib.get("scoreset_flipped", False),
                    pathogenic_percentile=config_load.pathogenic_percentile,
                    benign_percentile=config_load.benign_percentile,
                )
                fig.savefig(fig_path, dpi=150)
                os._exit(0)
            except Exception:
                os._exit(1)
        else:
            ok = _wait_child(child_pid, 600, str(fig_path), logger)
            if ok:
                logger.info(f"  Saved: {fig_path}")

    # Comparison viz
    comp_path = output_dir / f"{dataset_name}_comparison.png"
    if args.skip_existing and comp_path.exists():
        print(f"  SKIP comparison viz: already exists")
        return

    child_pid = os.fork()
    if child_pid == 0:
        try:
            fig = plot_all_configs_comparison(
                dataset_name=dataset_name,
                scoreset=scoreset,
                fits_by_nc=fits_by_nc,
                calibrations=calibrations,
                selected_config=selected_config,
                metrics=metrics or None,
                pathogenic_percentile=config_load.pathogenic_percentile,
                benign_percentile=config_load.benign_percentile,
            )
            if fig is not None:
                fig.savefig(comp_path, dpi=120, bbox_inches="tight")
            os._exit(0)
        except Exception:
            import traceback; traceback.print_exc()
            os._exit(1)
    else:
        ok = _wait_child(child_pid, 600, str(comp_path), logger)
        if ok:
            print(f"  Saved comparison: {comp_path}")


# ── EXPERIMENTAL: evidence-point-width percentile ──────────────────────────
# Not user-facing; no default path reaches it unless --pathogenic-percentile is
# given the literal string below.
EVIDENCE_POINT_MODE = "tavtigian_evidence_point"

# Tavtigian constant at the 0.1 prior. Deliberately FIXED rather than taken from
# each calibration's own fitted prior: the target is meant to be one fixed unit
# of evidence resolution shared across datasets, so letting it float with the
# prior would make the same nominal setting mean different things per gene --
# and would couple the percentile choice to a quantity the percentile is itself
# used to estimate.
EVIDENCE_POINT_C = 350.0

# Populated once a bootstrap LR matrix is seen (see _load_lr_values). Kept as a
# module-level cell rather than threaded through every call site because this is
# an experimental switch; a production version should pass the resolved value
# explicitly instead of relying on resolution order.
_EVIDENCE_POINT_RESOLVED = {"requested": False, "path": None, "ben": None,
                            "reached": None}


def request_evidence_point_resolution(config):
    """Arm the resolver when the experimental sentinel was requested.

    Returns True when config asked for it, so callers can tell the difference
    between "not requested" and "requested but no full matrix was available".
    """
    want = (getattr(config, "pathogenic_percentile", None) == EVIDENCE_POINT_MODE)
    _EVIDENCE_POINT_RESOLVED["requested"] = bool(want)
    return bool(want)


def evidence_point_percentiles(default_path=5.0, default_ben=95.0):
    """Resolved (path, ben) percentiles, or the defaults when the sentinel was
    never requested or never resolvable (compact lr_values format)."""
    r = _EVIDENCE_POINT_RESOLVED
    if r.get("requested") and r.get("path") is not None:
        return r["path"], r["ben"]
    return default_path, default_ben


def evidence_point_log_width(C=EVIDENCE_POINT_C):
    """Log-LR width of one Tavtigian evidence point.

    mv_calibration._thresholds defines tau_p = C ** (pv / 8) for point value pv,
    so adjacent point values sit ln(C)/8 apart in log-LR. That spacing is the
    resolution the calibration is actually read at: a bootstrap band narrower
    than this cannot move a variant between adjacent evidence points.
    """
    return float(np.log(C) / 8.0)


def resolve_evidence_point_percentile(lr_matrix, C=EVIDENCE_POINT_C,
                                      max_percentile=25.0, min_percentile=0.5):
    """Smallest symmetric percentile pair whose median bootstrap band is within
    one evidence point.

    lr_matrix : (n_bootstraps, n_variants) log-LR, as built by Analysis.run.

    Returns (path_percentile, ben_percentile, reached) where `reached` is False
    when even `max_percentile` leaves the band wider than one evidence point --
    i.e. the bootstrap spread exceeds what any percentile can make conservative.
    Callers should treat reached=False as "this calibration does not resolve to
    one evidence point", not as a licence to keep narrowing: pushing further
    just converges on the median and reports no conservatism at all.
    """
    target = evidence_point_log_width(C)
    mat = np.asarray(lr_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2:
        return 5.0, 95.0, False

    def band(x):
        lo = np.nanpercentile(mat, x, axis=0)
        hi = np.nanpercentile(mat, 100.0 - x, axis=0)
        return float(np.nanmedian(hi - lo))

    if band(min_percentile) <= target:
        x = min_percentile
    elif band(max_percentile) > target:
        return max_percentile, 100.0 - max_percentile, False
    else:
        lo_x, hi_x = min_percentile, max_percentile
        for _ in range(40):                       # bisection; band is monotone in x
            mid = 0.5 * (lo_x + hi_x)
            if band(mid) > target:
                lo_x = mid
            else:
                hi_x = mid
        x = hi_x
    return float(x), float(100.0 - x), True


def _percentile_or_mode(value):
    """argparse type: a float percentile, or the experimental mode string."""
    if isinstance(value, str) and value.strip().lower() == EVIDENCE_POINT_MODE:
        return EVIDENCE_POINT_MODE
    return float(value)


def main():
    parser = argparse.ArgumentParser(
        description="IGVF Batch Calibration Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--ingestion-profile", default=None,
                        help="Named dataframe + label rules (data_utils/ingestion.py): v2_pp (default), v3_pp "
                             "(ExCALIBR paper), v2_pp_ldlr. Sets --dataset when that is omitted. The run stops "
                             "if the fits were made from different input.")
    parser.add_argument("--dataset", default=None,
                       help="Path to input CSV/TSV with all datasets (must have 'Dataset' column)")
    parser.add_argument("--dataset-configs", default=None,
                       help="Path to JSON config mapping dataset names to [n_c, benign_method, {overrides}]. "
                            "If omitted, all datasets in --precomputed-fits are processed with "
                            "default settings (2c+3c, avg, model selection enabled).")
    parser.add_argument("--precomputed-fits", required=True,
                       help="Path to precomputed bootstrap fits (gzipped JSON)")
    parser.add_argument("--output-dir", default="./igvf_output",
                       help="Output directory (default: ./igvf_output)")

    # OOB
    parser.add_argument("--oob", action="store_true",
                       help="Compute OOB per-variant evidence")
    parser.add_argument("--splits-file", default=None,
                       help="Path to precomputed splits pickle for OOB")
    parser.add_argument("--oob-min-samples", type=int, default=1,
                       help="Min OOB samples per variant (default: 1)")

    # Filtering
    parser.add_argument("--datasets", nargs="*", default=None,
                       help="Only process these dataset names (default: all in config)")

    # Parallelization. Datasets are always processed one at a time (not
    # in parallel with each other) -- --n-jobs-inner is the only dial, and
    # controls how many CPUs each dataset's own bootstrap fitting/config
    # combos use. (An earlier --n-jobs "datasets in parallel" option was
    # removed: combined with --n-jobs-inner's -1/all-CPUs default it was
    # easy to accidentally oversubscribe the machine by N-datasets-worth of
    # all-CPU inner pools at once.)
    parser.add_argument("--n-jobs-inner", type=int, default=-1,
                       help="Number of parallel jobs within each dataset (default: -1 = all CPUs)")

    # Reproducibility
    parser.add_argument("--seed", type=parse_master_seed, default=DEFAULT_MASTER_SEED,
                       help="Master seed for full reproducibility, forwarded to every "
                            "PipelineConfig built in this batch run. Default 0: fully "
                            "reproducible, matches historical behavior. Any other int: also "
                            "perturbs bootstrap composition (where applicable). 'none': "
                            "explicit opt-out, true entropy (non-reproducible).")

    # ClinVar
    parser.add_argument("--clinvar-release", default=None, choices=["2026", "2025", "2018"],
                       help="ClinVar release to use. Mandatory when --dataset is IGVF-formatted "
                            "(i.e. has an 'auth_reported_score' column and therefore loads as a "
                            "Scoreset, whose preprocessing is ClinVar-release-aware); optional and "
                            "unused for plain score/sample_assignments datasets, which load as a "
                            "BasicScoreset and have no ClinVar-release-dependent behavior.")
    parser.add_argument("--min-clinvar-star", type=int, default=1)
    parser.add_argument("--population-type", default="gnomAD",
                       choices=["all_variants", "all_nsSNV", "all_missense_nsSNV",
                                "gnomAD", "gnomAD_nsSNV", "gnomAD_missense_nsSNV"])

    # Manual prior override (batch-wide -- applies to every dataset in this run)
    parser.add_argument("--manual-prior", type=float, default=None,
                       help="Manually set the prior probability (0-1) for every dataset in "
                            "this batch, skipping empirical prior estimation entirely. "
                            "Omit for the default per-dataset estimated prior.")

    # Skip already-completed datasets
    parser.add_argument("--skip-existing", action="store_true",
                       help="Skip datasets whose calibration JSON output already exists "
                            "(useful for resuming a failed run)")

    parser.add_argument("--force-benign-reference", action="store_true",
                       help="Use only B/LB as the benign reference for lr+ and the prior, overriding each "
                            "dataset's benign_method; datasets without B/LB go to PU mode (no synonymous fallback).")
    parser.add_argument("--missense-controls-only", action="store_true",
                       help="Load Scoreset with missense_controls_only=True (P/LP and B/LB restricted to "
                            "missense). Must match the hpc/prepare.py run that produced --precomputed-fits.")
    parser.add_argument("--missense-plp-only", action="store_true",
                       help="Restrict only the P/LP sample to missense (B/LB, population, synonymous unchanged). "
                            "Must match the hpc/prepare.py run that produced --precomputed-fits.")
    parser.add_argument("--plp-subsample-n", default=None,
                       help="Keep the P/LP label on a random subset of this many P/LP rows ('missense' = the "
                            "dataset's number of missense P/LP). Must match the hpc/prepare.py run.")
    parser.add_argument("--plp-subsample-seed", type=int, default=0,
                       help="Seed for --plp-subsample-n.")
    parser.add_argument("--extra-sample", dest="extra_sample", default=None,
                       choices=["all_assayed", "all_snv", "all_nsSNV", "all_missense_snv", "ptv"],
                       help="5th sample used in fitting but not in lr+/prior (e.g. 'ptv'). Must match "
                            "the hpc/prepare.py run that produced --precomputed-fits.")
    parser.add_argument("--synonymous-exclusive", action="store_true",
                       help="Load Scoreset with synonymous_exclusive=True: synonymous variants "
                            "are assigned only to the synonymous sample, not also to P/LP or B/LB. "
                            "Matches the behaviour used in legacy author-label analysis.")

    # Splice-filter ablation knobs -- same two knobs hpc/prepare.py already
    # exposes for the bootstrap-fitting side (analysis/build_splice_ablation_jobs.py).
    # Needed here too so a second-stage run (turning a splice-ablation
    # condition's precomputed bootstrap fits into calibration output) scores
    # the SAME variant population those fits were calibrated against,
    # instead of silently falling back to Scoreset.splicing_filter's own
    # hardcoded defaults (spliceai_threshold=0.2, vep_splice_filter=True)
    # regardless of which condition --precomputed-fits came from.
    parser.add_argument("--spliceai-threshold", default="0.2",
                       help="Ablation: SpliceAI DS_{AG,AL,DG,DL} threshold used by "
                            "Scoreset.splicing_filter for assays that don't detect "
                            "splice effects (default: 0.2, matching the prior "
                            "hardcoded behavior). Pass 'none' to disable SpliceAI-"
                            "score-based filtering entirely (keep all rows regardless "
                            "of SpliceAI score).")
    parser.add_argument("--disable-vep-splice-filter", action="store_true",
                       help="Ablation: skip the VEP splice-consequence-based row drop "
                            "in Scoreset.splicing_filter (default: filter is applied, "
                            "matching prior hardcoded behavior).")

    # ClinVar 2018 gene override
    parser.add_argument("--no-clinvar-2018", action="store_true",
                       help="Disable automatic ClinVar 2018 mode for BRCA1/MSH2/PTEN/TP53 datasets; "
                            "use default dataset names and ClinVar release instead")

    # Model selection override
    parser.add_argument("--auto-select-model", action="store_true",
                       help="Use bootstrap paired test to auto-select n_c instead of config")
    parser.add_argument("--sample-names", type=str, nargs="+", default=None,
                       help="Explicit sample names matching column order in data "
                            "(applied to all datasets; e.g. 'Pathogenic/Likely Pathogenic' "
                            "'Benign/Likely Benign' gnomAD Synonymous)")
    parser.add_argument("--debug", action="store_true",
                       help="Enable debug logging (component params, flip detection, point ranges)")
    parser.add_argument("--pathogenic-percentile", type=_percentile_or_mode, default=5.0,
                       help="Conservative (lower-bound/pathogenic-direction) percentile used for "
                            "all bootstrap LR+/threshold percentile calculations (conservative "
                            "thresholds, C-range, OOB LR percentiles, per-variant LR percentiles). "
                            "Paired by default with 100-p as the upper (benign-direction) bound -- "
                            "override that independently with --benign-percentile. Global, "
                            "batch-wide -- applies uniformly to every dataset in the run; not "
                            "settable per-dataset via --dataset-configs. "
                            "Default: 5.0 (matches prior hardcoded 5th/95th behavior). "
                            "EXPERIMENTAL: may also be the string "
                            "'tavtigian_evidence_point', which solves for the percentile "
                            "whose bootstrap band equals one Tavtigian evidence point "
                            "instead of using a fixed 5 -- see "
                            "resolve_evidence_point_percentile.")
    parser.add_argument("--benign-percentile", type=_percentile_or_mode, default=None,
                       help="Upper (benign-direction) percentile, independent of "
                            "--pathogenic-percentile. Omit to keep the historical symmetric "
                            "pairing (100 - pathogenic-percentile); set explicitly to decouple "
                            "the two, e.g. to sweep --pathogenic-percentile while always keeping "
                            "the benign-direction bound at the 95th percentile. Global, batch-wide "
                            "-- not settable per-dataset via --dataset-configs.")
    parser.add_argument("--exclude-degenerate-prior-fits", action="store_true", default=False,
                       help="Leave bootstrap fits whose standard-mode prior EM never left its 0.5 "
                            "start (pathogenic and benign-reference densities coincide, so the "
                            "prior is undefined) out of the median prior, prior percentiles and "
                            "OOB median prior; they are still used for every LR+ percentile. "
                            "Off by default (published calibrations do not use it). Global, "
                            "batch-wide.")
    parser.add_argument("--keep-extreme-prior-fits", action="store_true", default=False,
                       help="Sensitivity option: keep bootstrap fits whose standard EM prior is "
                            "<= 0.001 or >= 0.999 (normally dropped from every LR+ percentile, "
                            "the median prior and OOB); only the final median prior (dataset "
                            "and per-variant OOB) is clipped to [0.001, 0.999]. Off by default.")
    # EXPERIMENTAL, hidden: LR-filter cleaning of the pathogenic sample. Kept for
    # experimentation only -- mutually exclusive with --pathomechanism-prior below.
    # Parses with default=None; resolve_prior_mode reconciles it after parsing.
    # Global, batch-wide.
    parser.add_argument("--filter-pathogenic-sample-by-lr",
                       dest="filter_pathogenic_sample_by_lr", action="store_true", default=None,
                       help=argparse.SUPPRESS)
    parser.add_argument("--no-filter-pathogenic-sample-by-lr",
                       dest="filter_pathogenic_sample_by_lr", action="store_false", default=None,
                       help=argparse.SUPPRESS)
    parser.add_argument("--pathomechanism-prior",
                       dest="pathomechanism_prior_enabled", action="store_true", default=None,
                       help="[PN/PU mode only] Enable the dual LR+/prior pathomechanism "
                            "approach: decompose the pathogenic-labeled sample's score "
                            "density into P(M=1|Y=1)*f_D(x) + (1-P(M=1|Y=1))*f_N(x), where f_N is FIXED to "
                            "an anchor density (benign/synonymous blend in PN mode, raw gnomAD in "
                            "PU mode -- anchored, no label-switching), P(M=1|Y=1) (M = mechanism-"
                            "detectable indicator) is the estimated fraction of PLP-labeled "
                            "variants whose disease mechanism this assay actually measures, and "
                            "f_D ('assay-relevant pathogenic' density) "
                            "feeds a genuinely separate pathogenic-direction (PS3) prior+LR+ pair "
                            "(reported as pathomechanism_prior, i.e. P(Y=1,M=1) = P(pathogenic AND "
                            "mechanism-detectable)) in the calibration JSON. The benign-direction "
                            "(BS3) prior+LR+ pair (reported as prior, i.e. P(Y=1) = P(pathogenic, any "
                            "mechanism)) always stays raw/mechanism-agnostic. "
                            "PLP_frac_pathomechanism_measured (the P(M=1|Y=1) estimate) and stability "
                            "flags are reported in the calibration JSON. Mutually exclusive with "
                            "--filter-pathogenic-sample-by-lr. Global, batch-wide flag applied to "
                            "every dataset in the run -- it cannot be set per-dataset via "
                            "--dataset-configs. Default: off (raw single LR+/prior).")
    parser.add_argument("--no-pathomechanism-prior",
                       dest="pathomechanism_prior_enabled", action="store_false", default=None,
                       help=argparse.SUPPRESS)
    # EXPERIMENTAL, hidden: which f_D construction --pathomechanism-prior uses.
    # Only meaningful when --pathomechanism-prior is enabled; defaults to
    # 'boundary' (Blanchard-Lee-Scott boundary/min-ratio estimator, closed-form,
    # operates on densities directly -- see PipelineConfig.pathomechanism_method's
    # docstring) when unset. 'subtraction'/'masking' (older, weight-vector-based
    # constructions) are kept only for dev/debugging comparison against
    # 'boundary', not a top-level user-facing choice. Global, batch-wide.
    parser.add_argument("--pathomechanism-method",
                       dest="pathomechanism_method", choices=["off", "subtraction", "masking", "boundary", "subtraction_grid"],
                       default=None,
                       help=argparse.SUPPRESS)
    parser.add_argument("--no-postprocess", action="store_true",
                       help="Skip point-range postprocessing (monotonicity enforcement and "
                            "extend-to-limits). Returns raw LR-threshold-crossing intervals "
                            "as fitted. Intended for bidirectional assays (e.g. LoF/GoF in "
                            "one assay) where standard monotonicity assumptions do not hold.")
    # Auto-detect bidirectional assays per bootstrap fit (majority vote across
    # fits) instead of requiring --no-postprocess by hand. On by default.
    # Global, batch-wide, like --no-postprocess. See PipelineConfig.auto_bidirectional
    # and BIDIRECTIONAL_VOTE_THRESHOLD / clean_benign_fragments_no_extend /
    # clean_bidirectional_pathogenic_evidence in fit_utils/point_ranges.py.
    parser.add_argument("--auto-bidirectional", dest="auto_bidirectional",
                       action="store_true", default=True,
                       help="(default: on) Auto-detect bidirectional assays from mixture-component "
                            "weights (a pathogenic-like component on each side of a benign-like "
                            "component) and, when a majority of bootstrap fits show the pattern, "
                            "skip standard monotonicity enforcement for a dataset's pathogenic "
                            "tiers (benign tiers still get cleaned up, just without extend-to-limits) "
                            "instead of the standard monotonicity/extend-to-xlims postprocessing. "
                            "Only applies for n_c >= 3.")
    parser.add_argument("--no-auto-bidirectional", dest="auto_bidirectional",
                       action="store_false",
                       help="Disable automatic bidirectional-assay detection; use standard "
                            "monotonicity postprocessing unconditionally (or combine with "
                            "--no-postprocess to disable postprocessing entirely). Global, "
                            "batch-wide -- not settable per-dataset via --dataset-configs.")
    # Hidden: disable prune_small_benign_blocks on the auto-bidirectional path
    # (PipelineConfig.benign_island_min_frac -> 0).
    parser.add_argument("--no-benign-island-prune", dest="benign_island_prune",
                       action="store_false", default=True,
                       help=argparse.SUPPRESS)
    parser.add_argument("--viz-only", action="store_true",
                       help="Regenerate visualizations only — skip variant tables and calibration JSON save "
                            "(useful for rerunning after fixing a plot bug)")
    parser.add_argument("--all-configs", action="store_true",
                       help="Run all 4 (2c/3c)×(avg/benign) configurations per dataset, "
                            "generate individual and comparison visualizations. "
                            "The config from --dataset-configs is used only to mark the 'selected' "
                            "config in the comparison plot.")
    parser.add_argument("--include-synonymous-benign-method", action="store_true",
                       help="With --all-configs, also run the 'synonymous' benign_method "
                            "(benign defined via the Synonymous sample alone) for each "
                            "(n_c) where the dataset actually has a Synonymous sample. "
                            "Silently skipped for datasets without one. Not included in "
                            "the avg/benign comparison PNG grid -- calibration.json/"
                            "lr_values.json.gz and config_metrics.json only.")
    parser.add_argument("--generate-config-template", metavar="OUTPUT_JSON",
                       help="Write a config template JSON (all datasets with n_c/benign_method=null) "
                            "and exit. Preserves override fields from --dataset-configs if provided.")
    parser.add_argument("--acmg-mapping-method",
                       choices=["tavtigian", "acmg_bayes", "lp_anchored", "lp_anchored_b044", "lp_anchored_lb50", "all"],
                       default="tavtigian",
                       help="ACMG-mapping method (default: tavtigian). "
                            "'acmg_bayes' = prior-adaptive posterior-based classification, "
                            "exact at every ACMG boundary for every prior, with a "
                            "display-only ACMG point label for reporting (supersedes the "
                            "former separate 'piecewise'/'continuous'/'strict_additive' "
                            "options); 'all' runs tavtigian and acmg_bayes and writes "
                            "per-method output files for comparison. 'lp_anchored' (sensitivity "
                            "analyses only, not production): 6 points give exactly a 0.90 "
                            "posterior at the dataset prior, priors above 0.5 treated as 0.5; "
                            "benign thresholds fixed at Tavtigian's C = 350 (prior-independent). "
                            "'lp_anchored_b044' (sensitivity only): same, but benign "
                            "thresholds anchored at prior 0.044 (C ~= 1135). 'lp_anchored_lb50' "
                            "(sensitivity only): pathogenic as lp_anchored; -1 point gives exactly a "
                            "0.10 posterior at a 50% prior for every dataset, benign points strictly "
                            "additive (LR- = 9^-k at -k points).")
    parser.add_argument("--tavtigian-posterior-decimals", choices=["none", "3"], default=None,
                       help="Rounding of rule posteriors when solving for Tavtigian's c: 'none' = exact (c = smallest integer meeting every combining rule; 351 at prior 0.1), '3' = round to 3 decimals as in the ExCALIBR manuscript (348 at prior 0.1). Default: the EXCALIBR_TAVTIGIAN_POSTERIOR_DECIMALS environment variable, else exact.")
    parser.add_argument("--no-output-suffix", action="store_true",
                       help="With a single --acmg-mapping-method, write production file names "
                            "(no _<method> suffix; the suffix is also appended to the Dataset "
                            "name, which changes name-keyed lookups). Use a separate --output-dir.")
    parser.add_argument("--acmg-bayes-targets", type=json.loads, default=None,
                       help="Override acmg_bayes target posteriors as a JSON object, "
                            "e.g. '{\"LB\": 0.01, \"B\": 0.001}'. Any key not given falls "
                            "back to the standard targets (P=0.99, LP=0.90, LB=0.10, "
                            "B=0.01). Ignored when acmg-mapping-method=tavtigian.")
    parser.add_argument("--acmg-bayes-floor-at-neutral", action="store_true",
                       help="Clamp LB/B/LP/P targets against the gene's own prior so no "
                            "threshold ever requires evidence in the wrong direction (e.g. "
                            "without this, a rare gene can classify a variant 'Likely "
                            "Benign' from evidence that actually favours pathogenicity). "
                            "Ignored when acmg-mapping-method=tavtigian.")

    args = parser.parse_args()

    if args.dataset is None and args.ingestion_profile is None:
        parser.error("give --dataset or --ingestion-profile")
    try:
        _profile, args.dataset = resolve_profile(args.ingestion_profile, args.dataset)
    except ValueError as e:
        parser.error(str(e))
    args.ingestion_profile = _profile.name

    # Process-wide (read at call time by get_tavtigian_constant and inherited
    # by joblib workers), so every threshold computation in this run agrees.
    if args.tavtigian_posterior_decimals is not None:
        os.environ["EXCALIBR_TAVTIGIAN_POSTERIOR_DECIMALS"] = args.tavtigian_posterior_decimals

    # Combine the visible --pathomechanism-prior on/off toggle with the hidden
    # --pathomechanism-method sub-choice into the single value resolve_prior_mode
    # expects, defaulting the sub-choice to "subtraction_grid" when enabled
    # (subtraction, grid-boundary fallback for a benign reference < 10 variants;
    # see PipelineConfig.pathomechanism_method).
    if args.pathomechanism_prior_enabled:
        pm_flag = args.pathomechanism_method or "subtraction_grid"
    elif args.pathomechanism_prior_enabled is False:
        pm_flag = "off"
    else:
        pm_flag = args.pathomechanism_method  # None unless explicitly set

    # Reconcile the mutually-exclusive prior-cleaning flags (defaults to off:
    # raw single LR+/prior). Applies batch-wide.
    args.filter_pathogenic_sample_by_lr, args.pathomechanism_method = resolve_prior_mode(
        args.filter_pathogenic_sample_by_lr, pm_flag
    )

    print("=" * 80)
    print("BATCH CALIBRATION PIPELINE")
    print("=" * 80)

    # Load precomputed fits
    print(f"\nLoading precomputed fits from {args.precomputed_fits}...")
    with gzip.open(args.precomputed_fits, "rt", encoding="utf-8") as f:
        all_bootstrap_results = json.load(f)
    print(f"Loaded fits for {len(all_bootstrap_results)} datasets")

    # Load dataset configs (or auto-discover from precomputed fits)
    if args.dataset_configs is not None:
        with open(args.dataset_configs, "r") as f:
            dataset_configs = json.load(f)
        print(f"\nLoaded {len(dataset_configs)} dataset configurations")
    else:
        # No config provided: auto-discover all datasets from precomputed fits
        # Default: process both 2c and 3c with model selection, avg benign method
        print(f"\nNo --dataset-configs provided; using defaults for all "
              f"{len(all_bootstrap_results)} datasets (both 2c+3c, model selection)")
        dataset_configs = {
            name: ["all", "avg"]  # "all" = process 2c+3c with model selection
            for name in all_bootstrap_results
        }

    # Load input data
    sep = "\t" if args.dataset.endswith((".tsv", ".tsv.gz")) else ","
    print(f"\nLoading dataset CSV from {args.dataset}...")
    df = pd.read_csv(args.dataset, sep=sep)
    print(f"Loaded {len(df)} rows")

    # load_dataset_from_df (pipeline/utils.py) builds a Scoreset -- not a
    # BasicScoreset -- iff the dataframe has "auth_reported_score" (IGVF
    # format); only Scoreset's preprocessing is ClinVar-release-aware, so
    # only that case requires --clinvar-release to have been passed.
    if "auth_reported_score" in df.columns and args.clinvar_release is None:
        parser.error(
            "--clinvar-release is required: --dataset is IGVF-formatted "
            "(has an 'auth_reported_score' column), so it loads as a Scoreset, "
            "whose preprocessing depends on the ClinVar release."
        )

    # Datasets requested for OOB that the splits pickle does not cover; see
    # the per-dataset lookup below and the parser.error after that loop.
    datasets_missing_splits = []

    # Load splits. --oob is a hard requirement for --splits-file, not a
    # best-effort request: this script consumes *precomputed* fits, so the
    # per-bootstrap train/val membership OOB needs exists nowhere in its
    # inputs (the fits JSON stores fitted parameters per seed, not resample
    # composition -- that lives in hpc/prepare.py's `shared_data`). Without
    # the pickle, compute_variant_table would just log a warning and emit a
    # table with no oob_points column while still exiting 0 -- a silent
    # downgrade that is indistinguishable downstream from a run that never
    # asked for OOB. Fail here instead.
    all_splits = None
    if args.oob:
        if not args.splits_file:
            parser.error(
                "--oob requires --splits-file: this script runs from precomputed "
                "fits, which do not carry per-bootstrap train/val composition, so "
                "OOB evidence cannot be computed without a splits pickle. "
                "Regenerate one with hpc/prepare.py pillar_project + "
                "test/regenerate_pp_splits.py (see that script's docstring)."
            )
        if not os.path.exists(args.splits_file):
            parser.error(f"--splits-file does not exist: {args.splits_file}")
        print(f"\nLoading splits from {args.splits_file}...")
        with open(args.splits_file, "rb") as f:
            all_splits = pickle.load(f)
        print(f"Loaded splits for {len(all_splits)} datasets")

    # Process datasets
    os.makedirs(args.output_dir, exist_ok=True)

    def _gene_of(dataset_name: str) -> str:
        """Extract gene name (first underscore-delimited token, strip _clinvar_2018)."""
        base = dataset_name.replace("_clinvar_2018", "")
        return base.split("_")[0]

    # Drive iteration from CSV datasets; configs are optional per-dataset overrides.
    # --datasets is matched below against the *effective* (ClinVar-2018-suffixed)
    # name as well as the bare CSV name, since dataset_configs and this batch's
    # own output/config keys use the suffixed form (e.g. "..._clinvar_2018") for
    # BRCA1/MSH2/PTEN/TP53 datasets, while df["Dataset"] never carries it.
    csv_datasets = sorted(df["Dataset"].unique())
    requested_datasets = set(args.datasets) if args.datasets else None

    # --generate-config-template: emit a blank config and exit
    if getattr(args, "generate_config_template", None):
        template = {}
        for dataset_name in csv_datasets:
            if not getattr(args, "no_clinvar_2018", False) and _gene_of(dataset_name) in GENES_2018:
                eff = f"{dataset_name}_clinvar_2018"
            else:
                eff = dataset_name
            if requested_datasets and eff not in requested_datasets and dataset_name not in requested_datasets:
                continue
            if eff not in all_bootstrap_results and dataset_name not in all_bootstrap_results:
                continue
            existing = (dataset_configs.get(eff) or dataset_configs.get(dataset_name) or [])
            if isinstance(existing, list) and len(existing) > 2 and isinstance(existing[2], dict):
                overrides = existing[2]
            elif isinstance(existing, dict):
                overrides = {k: v for k, v in existing.items() if k not in ("n_c", "benign_method")}
            else:
                overrides = {}
            entry = {"n_c": None, "benign_method": None}
            if overrides:
                entry.update(overrides)
            template[eff] = entry
        out_path = args.generate_config_template
        with open(out_path, "w") as f:
            json.dump(template, f, indent=2)
        print(f"Config template written to {out_path} ({len(template)} datasets)")
        return
        print(f"Filtered to {len(csv_datasets)} requested datasets")

    # Precomputed-fits files are frozen artifacts of a past run and may still
    # key some datasets under an older/renamed identifier than the one in the
    # current dataset CSV (e.g. "BRCA2_Huang_2026" before that dataset was
    # renamed to "BRCA2_Huang_2025_SGE" in the master TSV). Reuse
    # analysis.discovery's DATASET_RENAMES (old name -> current name) as the
    # single source of truth for these renames, inverted here since we're
    # going from the *current* dataset CSV name back to the old fits key.
    from analysis.discovery import DATASET_RENAMES
    DATASET_NAME_ALIASES = {new: old for old, new in DATASET_RENAMES.items()}

    datasets_to_process = []
    for dataset_name in csv_datasets:
        # Determine ClinVar mode
        if not getattr(args, "no_clinvar_2018", False) and _gene_of(dataset_name) in GENES_2018:
            clinvar_mode = "2018"
            effective_dataset_name = f"{dataset_name}_clinvar_2018"
            bootstrap_key = effective_dataset_name
        else:
            clinvar_mode = "default"
            effective_dataset_name = dataset_name
            bootstrap_key = dataset_name

        if (requested_datasets
                and effective_dataset_name not in requested_datasets
                and dataset_name not in requested_datasets):
            continue

        if bootstrap_key not in all_bootstrap_results:
            aliased_key = DATASET_NAME_ALIASES.get(bootstrap_key)
            if aliased_key and aliased_key in all_bootstrap_results:
                bootstrap_key = aliased_key
            else:
                print(f"  SKIP {dataset_name}: not in precomputed fits "
                      f"(tried '{bootstrap_key}')")
                continue

        # Look up config; fall back to running all components with model selection
        config_entry = (
            dataset_configs.get(effective_dataset_name)
            or dataset_configs.get(dataset_name)
            or ["all", "avg"]
        )

        n_c, benign_method, overrides = parse_dataset_config(config_entry)

        # In single-dataset mode, skip entries with no config set yet (pending inspection)
        if n_c == "" and benign_method == "" and not getattr(args, "all_configs", False):
            print(f"  SKIP {effective_dataset_name}: n_c/benign_method not configured (use --all-configs to generate vizs for inspection)")
            continue

        # Auto-select model if requested (only when config specifies a single n_c;
        # "all" already handles model selection inside run_single_dataset)
        if args.auto_select_model and n_c != "all":
            try:
                test_result = bootstrap_paired_test(
                    all_bootstrap_results[bootstrap_key], verbose=False
                )
                n_c = f"{test_result['conservative_k']}c"
            except Exception:
                pass  # fallback to config

        # Skip if outputs already exist (not applicable when --all-configs handles its own skips)
        if args.skip_existing and not getattr(args, "all_configs", False):
            if n_c == "all":
                # Only expect components that actually have fits in the bootstrap results
                boot = all_bootstrap_results[bootstrap_key]
                available = {"2c", "3c"} & {k for seed in boot.values()
                                              for k in (seed if isinstance(seed, dict) else {})}
                components_to_check = [c for c in ["2c", "3c"] if c in available] or ["2c", "3c"]
            else:
                components_to_check = [n_c]
            # run_single_dataset now writes compound "{n_c}_{benign_method}"
            # filenames (see its comment on bare_to_compound) -- check that
            # naming, not the bare n_c this dict used before.
            existing = [
                c for c in components_to_check
                if os.path.exists(os.path.join(
                    args.output_dir, effective_dataset_name,
                    f"{effective_dataset_name}_{c}_{benign_method}_calibration.json"
                ))
            ]
            if set(existing) == set(components_to_check):
                print(f"  SKIP {effective_dataset_name}: output already exists ({', '.join(existing)})")
                continue

        # Get splits for this dataset. Under --oob a dataset missing from the
        # pickle is an error, not a per-dataset downgrade: the splits pickle
        # and the fits file must cover the same datasets, and a pickle that
        # predates a newly added dataset (or a dataset renamed since) would
        # otherwise yield a table silently lacking oob_points for exactly
        # that dataset. Collected and reported together after this loop so
        # one run names every gap instead of dying on the first.
        dataset_splits = None
        if all_splits is not None:
            if effective_dataset_name not in all_splits:
                datasets_missing_splits.append(effective_dataset_name)
            else:
                dataset_splits = all_splits[effective_dataset_name]

        # Slice out just this dataset's rows here, once, in the parent process
        # -- so process-based parallel dispatch (joblib's loky backend) only
        # ever copies this small per-dataset frame into each worker, instead
        # of the entire multi-dataset input CSV/TSV (which can be several GB
        # and would otherwise get fully duplicated into every worker).
        dataset_df_slice = df[df["Dataset"] == dataset_name].copy()

        datasets_to_process.append((
            effective_dataset_name,
            dataset_df_slice,
            all_bootstrap_results[bootstrap_key],
            n_c, benign_method, overrides, dataset_splits,
            clinvar_mode,
        ))

    if datasets_missing_splits:
        parser.error(
            f"--oob: {len(datasets_missing_splits)} requested dataset(s) have no "
            f"entry in --splits-file ({args.splits_file}): "
            f"{sorted(datasets_missing_splits)}. Regenerate the splits pickle "
            "against the current --dataset (hpc/prepare.py pillar_project + "
            "test/regenerate_pp_splits.py --merge-into), or exclude these "
            "datasets with --datasets."
        )

    # Fits and calibration must use the same scores and labels. Checked for every
    # dataset before anything runs, so a mismatch cannot surface hours in.
    args.dataframe_sha256 = file_sha256(args.dataset)
    if "auth_reported_score" in df.columns:
        from joblib import Parallel, delayed
        _hashes = Parallel(n_jobs=8)(
            delayed(_input_hash)(name, d, cv_mode, args)
            for name, d, _b, _n, _m, _o, _s, cv_mode in datasets_to_process)
        args.fit_input_hashes = {t[0]: h for t, h in zip(datasets_to_process, _hashes)}
        records = load_fit_inputs(args.precomputed_fits)
        problems = check_fit_inputs(records, args.fit_input_hashes, args.ingestion_profile)
        if problems:
            parser.error("the fits and this run disagree on the input data:\n  " + "\n  ".join(problems))
        print(f"Input check: {len(_hashes)} datasets, profile {args.ingestion_profile}"
              + (" (all match the fits)" if records is not None else " (fits predate input records; not checked)"))

    # --all-configs: calibration + viz per dataset, one dataset at a time
    if getattr(args, "all_configs", False):
        from argparse import Namespace as _NS

        ac_args = _NS(**vars(args))

        def _all_configs_job(name, boot_results, sel_cfg, cv_mode, ovr):
            if not getattr(ac_args, "viz_only", False):
                run_all_configs_for_dataset(name, df, boot_results, ac_args, sel_cfg, cv_mode, ovr)
            generate_all_configs_viz(name, df, boot_results, ac_args, sel_cfg, cv_mode, ovr)

        jobs = []
        for name, _dataset_df, boot_results, n_c, benign, ovr, _splits, cv_mode in datasets_to_process:
            if n_c == "" and benign == "":
                sel_cfg = None  # no config selected yet; comparison plot shows all without highlight
            else:
                sel_nc = n_c if n_c in fitted_component_keys(boot_results) else "3c"
                sel_benign = benign if benign in ("avg", "benign") else "avg"
                sel_cfg = (sel_nc, sel_benign)
            jobs.append((name, boot_results, sel_cfg, cv_mode, ovr))

        print(f"\n[all-configs] {len(jobs)} datasets  (n_jobs_inner={ac_args.n_jobs_inner})...")
        for idx, (name, boot_results, sel_cfg, cv_mode, ovr) in enumerate(jobs, 1):
            print(f"\n{'='*80}\n[{idx}/{len(jobs)}] {name}  (selected: {sel_cfg})\n{'='*80}")
            _all_configs_job(name, boot_results, sel_cfg, cv_mode, ovr)
        print(f"\n{'='*80}\nALL-CONFIGS COMPLETE\n{'='*80}")
        return

    acmg_mapping_methods = (["tavtigian", "acmg_bayes"]
                             if args.acmg_mapping_method == "all"
                             else [args.acmg_mapping_method])
    suffix = (lambda m: "" if (len(acmg_mapping_methods) == 1
                               and (m == "tavtigian" or args.no_output_suffix))
              else f"_{m}")

    print(f"\nProcessing {len(datasets_to_process)} datasets × "
          f"{len(acmg_mapping_methods)} ACMG-mapping method(s)...")

    # Datasets are always processed one at a time; --n-jobs-inner controls
    # parallelism within each dataset's own bootstrap fitting.
    idx = 0
    for name, dataset_df, boot_results, n_c, benign, ovr, splits, cv_mode in datasets_to_process:
        idx += 1
        for acmg_mapping_method in acmg_mapping_methods:
            print(f"\n{'='*80}")
            print(f"[{idx}/{len(datasets_to_process)}] {name} "
                  f"({n_c}, {benign}, acmg_mapping_method={acmg_mapping_method})")
            print(f"{'='*80}")
            run_single_dataset(name, dataset_df, boot_results, n_c, benign, ovr, args, splits,
                               acmg_mapping_method=acmg_mapping_method,
                               output_name_suffix=suffix(acmg_mapping_method),
                               clinvar_mode=cv_mode)

    print(f"\n{'='*80}")
    print("BATCH PROCESSING COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

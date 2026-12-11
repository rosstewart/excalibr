"""
Shared analyze-core for the FGFR/TP53/LABEL-seq/CARD11/predictor-mv/combined
gene-sets: build an MVCalibrationAnalysis and run it.

Every ingestion module in multivariate_data/ uses the same fixed sample-role
ordering (pathogenic=0, benign=1, gnomad=2, synonymous=3, with any extra
samples -- TP53's RPV, CARD11's BENTA/CADINS -- appended after), so one
function covers every gene-set's analyze driver below instead of
reconstructing the same MVCalibrationAnalysis call per gene-set.
"""

import hashlib
import os
import pickle
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd

from .mv_calibration import MVCalibrationAnalysis, _PARTIAL_PATTERN_MODES

# Display names for the four partial_pattern_mode values, matching how
# they've been discussed: "none" (no gate at all -- always trust the global
# weights), "old_gate" (historical asymmetric behavior), "pu_unmix"
# (population-unmixing when one side lacks pattern coverage), "conservative"
# (project down to the largest jointly-supported sub-pattern).
MODE_DISPLAY_NAMES = {
    "trust_global": "none",
    "gate": "old_gate",
    "local_unmixing": "pu_unmix",
    "project": "conservative",
}


def build_gene_set_analysis(
    ms,
    gene: str,
    fits_json_path: str,
    dataset_name: Optional[str] = None,
    dataset_suffix: str = "_mv",
    auxiliary_pathogenic_indices: Optional[list] = None,
    benign_method: str = "avg",
    gene_set: Optional[str] = None,
    mvcal_kwargs: Optional[dict] = None,
) -> MVCalibrationAnalysis:
    """Build (but do not run) an MVCalibrationAnalysis for one gene's fits.

    ``dataset_name`` should be the exact results-JSON key hpc/prepare.py
    saved this gene's fits under (see
    multivariate_data/common.gene_set_dataset_label) -- pass it explicitly
    rather than relying on ``dataset_suffix`` reconstructing
    ``f"{gene}{dataset_suffix}"``, since this package's gene-set labels
    (``"{gene}_{gene_set}_mv"``) don't match that pattern for
    gene_set != "" (e.g. FGFR1's fits are keyed "FGFR1_fgfr_mv", not
    "FGFR1_mv"). ``dataset_suffix`` still applies where dataset_name is
    left as None (e.g. predictor-mv's "_predictors_mv" convention already
    matches its own dataset_suffix by construction).

    ``gene_set``, if given as "combined", forces ``benign_method="benign"``
    (unless the caller already overrode ``benign_method`` to something
    other than the "avg" default) -- belt-and-suspenders for the combined
    gene-set, where Synonymous-labeled rows structurally never have
    predictor-dimension scores (no predictor carries a synonymous concept
    at all). ``partial_pattern_mode="trust_global"`` (the sole production
    default -- see mv_calibration.py's _PARTIAL_PATTERN_MODES comment)
    already computes real per-pattern support for the benign side and
    falls back to Benign-only whenever Synonymous lacks joint coverage of
    the pattern, so this override is no longer load-bearing for
    correctness; it's kept as an explicit, cheap guarantee for this one
    gene-set rather than relying on per-pattern gating alone. Predictor-
    only gene-sets need no equivalent override: their ms structurally
    never has a non-empty Synonymous column at all (PredictorScoreset only
    has 3 sample-role columns), so "avg" is already a no-op there.
    """
    if gene_set == "combined" and benign_method == "avg":
        benign_method = "benign"
    mvcal_kwargs = dict(mvcal_kwargs or {})
    if os.environ.get("MV_STRATA", "").lower() == "true" and "strata" not in mvcal_kwargs:
        strata, arm = stratify_for_scoring(ms, gene, gene_set, dataset_name)
        mvcal_kwargs.update(strata=strata, strata_arm=arm)
        from ..fit_utils.strata import ARM_BENIGN_METHOD
        benign_method = ARM_BENIGN_METHOD.get(arm, benign_method)
    return MVCalibrationAnalysis(
        ms, gene, fits_json_path,
        pathogenic_idx=0, benign_idx=1, gnomad_idx=2, synonymous_idx=3,
        auxiliary_pathogenic_indices=auxiliary_pathogenic_indices,
        benign_method=benign_method,
        dataset_name=dataset_name,
        dataset_suffix=dataset_suffix,
        gene_set=gene_set,
        **mvcal_kwargs,
    )


_INTEGRATED_CACHE = {}


def stratify_for_scoring(ms, gene, gene_set, dataset_name=None):
    """Rebuild the strata of ``ms`` exactly as hpc/prepare.py did for the
    fit, check them against the run's strata/<dataset>.json ($MV_STRATA_DIR),
    and rewrite ms's sample columns to the scoring arm IN PLACE
    (fit_utils/strata.apply_arm). Arm: $MV_STRATA_ARM, else "missense" for
    the combined gene set and "pooled" otherwise; evaluation controls from
    $MV_STRATA_EVAL_ARM, else the gene set's main arm (so sensitivity arms
    are evaluated on the same controls). Returns (strata, arm)."""
    import json
    from ..fit_utils.strata import row_annotations, build_strata, apply_arm, ARMS, membership_annotations
    main = "missense" if str(gene_set).startswith("combined") else "pooled"
    arm = os.environ.get("MV_STRATA_ARM") or main
    eval_arm = os.environ.get("MV_STRATA_EVAL_ARM") or main
    if arm not in ARMS or eval_arm not in ARMS:
        raise ValueError(f"unknown strata arm {arm!r}/{eval_arm!r}; choose from {sorted(ARMS)}")
    df = None
    if getattr(ms, "_row_atoms", None) is not None and getattr(ms, "row_meta", None) is None:
        from ..multivariate_data.combined import DEFAULT_INTEGRATED_DATAFRAME
        if DEFAULT_INTEGRATED_DATAFRAME not in _INTEGRATED_CACHE:
            _INTEGRATED_CACHE[DEFAULT_INTEGRATED_DATAFRAME] = pd.read_csv(
                DEFAULT_INTEGRATED_DATAFRAME, sep="\t", low_memory=False)
        df = _INTEGRATED_CACHE[DEFAULT_INTEGRATED_DATAFRAME]
    sidecar = None
    sdir = os.environ.get("MV_STRATA_DIR")
    if sdir and dataset_name and os.path.exists(os.path.join(sdir, f"{dataset_name}.json")):
        with open(os.path.join(sdir, f"{dataset_name}.json")) as f:
            sidecar = json.load(f)
    # membership-only strata (fit with --strata-by membership): from the run's
    # sidecar, or $MV_STRATA_BY=membership when there is none
    by = (sidecar or {}).get("strata_by") or os.environ.get("MV_STRATA_BY") or "consequence"
    ann = membership_annotations(ms) if by == "membership" else row_annotations(ms, df, gene=gene)
    strata = build_strata(ms, ann, min_stratum=int(os.environ.get("MV_STRATA_MIN", 5)))
    if sidecar is not None and (sidecar["names"] != list(strata.names)
                                or sidecar["counts"] != strata.counts.tolist()):
        raise ValueError(f"{dataset_name}: rebuilt strata differ from the fit's "
                         f"({list(zip(strata.names, strata.counts.tolist()))} vs "
                         f"{list(zip(sidecar['names'], sidecar['counts']))})")
    apply_arm(ms, strata, arm, eval_arm=eval_arm)
    return strata, arm


def run_gene_set_analysis(
    ms,
    gene: str,
    fits_json_path: str,
    dataset_name: Optional[str] = None,
    dataset_suffix: str = "_mv",
    auxiliary_pathogenic_indices: Optional[list] = None,
    benign_method: str = "avg",
    gene_set: Optional[str] = None,
    mvcal_kwargs: Optional[dict] = None,
    **run_kwargs,
) -> MVCalibrationAnalysis:
    """Build and run an MVCalibrationAnalysis for one gene's fits.

    ``run_kwargs`` are forwarded to ``MVCalibrationAnalysis.run(...)``
    (e.g. ``path_percentile``, ``min_valid_boots``,
    ``reestimate_marginal_weights``). See build_gene_set_analysis's
    docstring for what ``gene_set="combined"`` does to ``benign_method``.
    """
    analysis = build_gene_set_analysis(
        ms, gene, fits_json_path,
        dataset_name=dataset_name, dataset_suffix=dataset_suffix,
        auxiliary_pathogenic_indices=auxiliary_pathogenic_indices,
        benign_method=benign_method, gene_set=gene_set, mvcal_kwargs=mvcal_kwargs,
    )
    analysis.run(**run_kwargs)
    return analysis


def run_gene_set_analysis_cached(
    ms,
    gene: str,
    fits_json_path: str,
    cache_dir: str,
    dataset_name: Optional[str] = None,
    dataset_suffix: str = "_mv",
    auxiliary_pathogenic_indices: Optional[list] = None,
    benign_method: str = "avg",
    gene_set: Optional[str] = None,
    mvcal_kwargs: Optional[dict] = None,
    force_recompute: bool = False,
    **run_kwargs,
) -> MVCalibrationAnalysis:
    """Like run_gene_set_analysis, but caches ``analysis.results`` (the
    output of ``.run()``, covering every config at once) to disk.

    ``.run()`` re-parses every bootstrap fit in ``fits_json_path`` and
    re-estimates priors/thresholds/points for all configs on every call --
    cheap next to precompute_mv_plot_data_cached's per-config bootstrap
    sweeps, but not free, and pointless to repeat when only plot aesthetics
    are being iterated on. Cache key covers everything that affects the
    result: the gene, the fits file's identity (path + mtime + size, so a
    re-fit/re-aggregate invalidates old cache entries automatically), and
    every run_kwargs value (path_percentile, partial_pattern_mode, etc.).
    See build_gene_set_analysis's docstring for what ``gene_set="combined"``
    does to ``benign_method`` -- included in the cache key via
    ``benign_method``'s own already-resolved value, not ``gene_set`` itself,
    so a stale cache entry from before this override existed is correctly
    invalidated (the resolved benign_method differs).
    """
    analysis = build_gene_set_analysis(
        ms, gene, fits_json_path,
        dataset_name=dataset_name, dataset_suffix=dataset_suffix,
        auxiliary_pathogenic_indices=auxiliary_pathogenic_indices,
        benign_method=benign_method, gene_set=gene_set, mvcal_kwargs=mvcal_kwargs,
    )

    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(fits_json_path)
    key_material = repr({
        "gene": gene,
        "fits_json_path": fits_json_path,
        "fits_mtime": st.st_mtime,
        "fits_size": st.st_size,
        "dataset_name": dataset_name,
        "dataset_suffix": dataset_suffix,
        "auxiliary_pathogenic_indices": auxiliary_pathogenic_indices,
        "benign_method": analysis.benign_method,
        "run_kwargs": sorted(run_kwargs.items()),
        # the data the fits are scored on (rows, labels: release, row builder,
        # strata arm) and the strata arm itself
        "ms_digest": hashlib.sha1(np.ascontiguousarray(np.asarray(ms.scores, dtype=float)).tobytes()
                                  + np.ascontiguousarray(np.asarray(ms._sample_assignments, dtype=bool)).tobytes()
                                  ).hexdigest(),
        "strata_arm": getattr(analysis, "strata_arm", None),
        "eval_arm": os.environ.get("MV_STRATA_EVAL_ARM"),
    })
    key = hashlib.sha1(key_material.encode()).hexdigest()[:16]
    cache_path = os.path.join(cache_dir, f"{gene}_run_{key}.pkl")

    if not force_recompute and os.path.exists(cache_path):
        print(f"  Loading cached analysis.run() results: {cache_path}")
        with open(cache_path, "rb") as f:
            analysis.results = pickle.load(f)
        return analysis

    analysis.run(**run_kwargs)
    with open(cache_path, "wb") as f:
        pickle.dump(analysis.results, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Cached analysis.run() results: {cache_path}")
    return analysis


def report_configs_and_modes(
    analysis: MVCalibrationAnalysis,
    modes=_PARTIAL_PATTERN_MODES,
    mode_labels: Optional[dict] = None,
    **run_kwargs,
) -> pd.DataFrame:
    """One flat table, one row per (config, mode): n_boots, prior, C_path/
    C_ben, path/negative correct-and-wrong %, point distribution.

    Runs ``analysis`` once per mode (via compare_partial_pattern_modes) so
    every mode is evaluated against the exact same underlying bootstrap
    fits -- only the partial-pattern handling differs between rows.
    ``run_kwargs`` (path_percentile, min_valid_boots, etc.) are held fixed
    across all modes.
    """
    mode_labels = mode_labels if mode_labels is not None else MODE_DISPLAY_NAMES
    all_results = analysis.compare_partial_pattern_modes(modes=modes, **run_kwargs)

    rows = []
    for mode, results in all_results.items():
        label = mode_labels.get(mode, mode)
        for config, r in results.items():
            if r is None:
                rows.append({"config": config, "mode": label, "status": "failed"})
                continue
            rows.append({
                "config": config,
                "mode": label,
                "n_boots": r["n_valid"],
                "prior": round(r["median_prior"], 4),
                "C_path": round(r["C_path"], 1),
                "C_ben": round(r["C_ben"], 1),
                "path_correct%": round(r["path_correct"] * 100, 1),
                "path_wrong%": round(r["path_wrong"] * 100, 1),
                "neg_correct%": round(r["neg_correct"] * 100, 1),
                "neg_wrong%": round(r["neg_wrong"] * 100, 1),
                "point_dist": dict(sorted(Counter(r["points"]).items())),
            })
    return pd.DataFrame(rows)

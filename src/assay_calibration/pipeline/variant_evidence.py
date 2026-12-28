"""
Per-variant evidence assignment (standard and out-of-bag).

Standard: assigns points using the global calibration (point_ranges) for every variant.
OOB: for each variant, rebuilds calibration using only bootstrap iterations where
     that variant was held out (validation set), then assigns points.
     This matches the full processing logic from assign_points.py.
"""
import os
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from joblib import Parallel, delayed
import logging

from ..fit_utils.fit import calculate_score_ranges, calculate_score_ranges_dual, thresholds_from_prior
from ..fit_utils.point_ranges import (
    _PATHOMECHANISM_MATCH_FRAC_FLOOR,
    enforce_monotonicity_point_ranges,
    drop_wrong_side_pathogenic_fragments,
    order_swap_guard,
    drop_two_sided_benign_evidence,
    extend_points_to_xlims,
    clean_benign_fragments_no_extend,
    clean_bidirectional_pathogenic_evidence,
    prune_small_benign_blocks,
)
from .config import PipelineConfig

_MODULE_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _assign_points(score: float, point_ranges: Dict) -> int:
    """Return the evidence point value whose sub-range contains *score*, else 0.

    `point_ranges` is the raw {key: [[lo, hi], ...]} structure (a point value
    may have zero, one, or multiple disjoint sub-ranges -- e.g. from
    bidirectional postprocessing, see `clean_bidirectional_pathogenic_evidence`)
    -- every sub-range is checked directly, with no prior flattening step.
    Flattening multiple disjoint sub-ranges into their bounding interval
    (the old behavior) silently merged the neutral score band between two
    real islands into one of them.
    """
    if score is None or np.isnan(score):
        return 0
    for key, ranges in point_ranges.items():
        if isinstance(ranges, np.ndarray):
            ranges = ranges.tolist()
        if not ranges:
            continue
        subranges = ranges if isinstance(ranges[0], (list, tuple, np.ndarray)) else [ranges]
        for lo, hi in subranges:
            if lo <= score <= hi:
                return int(key)
    return 0


def _get_variant_ids(scoreset) -> List[str]:
    """Best-effort variant ID extraction; falls back to integer index.

    *key* here is exactly get_variants_by_id's own grouping key
    (mavedb_variant_urn when the variant has one, else variant.ID) -- use it
    directly rather than re-deriving an id from v.ID, which is a different,
    typically-unset attribute (renders as the literal string "None" in every
    exported id otherwise). Two variants that are genomically identical
    (same Gene/Chrom/hgvs_c) but are distinct MaveDB library entries with
    independently measured scores -- e.g. different barcoded/codon-level
    designs collapsing to the same net single-nucleotide cDNA change -- are
    correctly kept as separate groups by get_variants_by_id (grouped by
    mavedb_variant_urn), but previously collided into one exported
    variant_id string once v.ID (None for both) made the distinguishing
    field disappear. Using *key* preserves that distinction end to end.
    """
    ids = []
    if hasattr(scoreset, "get_variants_by_id") and hasattr(scoreset, "_keep_mask"):
        variants_by_id = scoreset.get_variants_by_id()
        kept = 0
        for all_idx, (key, variants) in enumerate(variants_by_id.items()):
            if scoreset._keep_mask[all_idx]:
                v = variants[0]
                if hasattr(v, "ID"):
                    ids.append(f"{key}_{v.Gene}_{v.Chrom}_{v.hgvs_c}")
                else:
                    ids.append(f"variant_{kept}")
                kept += 1
    else:
        ids = [f"variant_{i}" for i in range(len(scoreset.scores))]
    return ids


def _get_variant_aa_fields(scoreset) -> Optional[List[Dict]]:
    """Per-kept-variant {nucleotide_or_aa, aa_ref, aa_pos, aa_alt}, aligned
    1:1 with _get_variant_ids's output -- exact structural mirror of
    _get_variant_is_vus/_get_variant_is_snv (same _keep_mask gate, same
    lockstep with the kept-population loop).

    These fields distinguish an amino-acid-level (protein-level) assay
    measurement from a nucleotide-level one -- needed because a single
    aa-level measurement is routinely stored as multiple master-TSV rows
    (one per degenerate codon that produces the same amino-acid change), so
    the Chrom/hgvs_c that _get_variant_ids picks (`variants[0]`) is an
    arbitrary choice among those codons for aa-level rows, not a stable
    identity -- see analysis.multi_scoreset.genomic_variant_key, which uses
    these fields instead of Chrom/hgvs_c for aa-level cross-assay matching.
    Read off variants[0], same object _get_variant_ids itself uses for
    Gene/Chrom/hgvs_c -- these four fields are constant within a
    mavedb_variant_urn group (verified against the master TSV), so this is
    exact, not an approximation.
    """
    if not (hasattr(scoreset, "get_variants_by_id") and hasattr(scoreset, "_keep_mask")):
        return None
    fields = []
    variants_by_id = scoreset.get_variants_by_id()
    for all_idx, (_, variants) in enumerate(variants_by_id.items()):
        if scoreset._keep_mask[all_idx]:
            v0 = variants[0]
            fields.append({
                "nucleotide_or_aa": getattr(v0, "nucleotide_or_aa", None),
                "aa_ref": getattr(v0, "aa_ref", None),
                "aa_pos": getattr(v0, "aa_pos", None),
                "aa_alt": getattr(v0, "aa_alt", None),
            })
    return fields


def _get_variant_is_vus(scoreset) -> Optional[List[bool]]:
    """Per-kept-variant VUS flag, aligned 1:1 with _get_variant_ids's output.

    Always ClinVar-2025-based, regardless of the Scoreset's own
    clinvar_release (used only for that variant's own P/LP/B/LB
    classification) -- see Variant.is_vus in data_utils/dataset.py, which is
    hardcoded to clinvar_sig_2025 ("VUS ALWAYS 2025") even
    for clinvar_2018-mode datasets (BRCA1/MSH2/PTEN/TP53). Deriving VUS by
    negation from the `sample` column instead (not P/LP, not B/LB, not
    gnomAD, not Synonymous) would silently use whichever release the dataset
    itself loaded controls from, which is wrong for clinvar_2018 datasets.

    Returns None (not a per-row list) when the Scoreset has no per-variant
    ClinVar annotation at all (e.g. BasicScoreset) -- same "only export if
    the scoreset actually has this information" contract as auth_labels.
    A group with multiple raw rows (deduplicated by ID) counts as VUS if ANY
    row in the group does, matching how Scoreset itself builds _vus_scores
    at construction time.
    """
    if not (hasattr(scoreset, "get_variants_by_id") and hasattr(scoreset, "_keep_mask")):
        return None
    is_vus = []
    variants_by_id = scoreset.get_variants_by_id()
    for all_idx, (_, variants) in enumerate(variants_by_id.items()):
        if scoreset._keep_mask[all_idx]:
            is_vus.append(any(getattr(v, "is_vus", False) for v in variants))
    return is_vus


def _get_variant_is_snv(scoreset) -> Optional[List[bool]]:
    """Per-kept-variant SNV flag, aligned 1:1 with _get_variant_ids's output --
    exact structural mirror of _get_variant_is_vus (same _keep_mask gate, same
    lockstep with the kept-population loop). A group counts as SNV if ANY raw
    row in it does (see Variant.is_snv), matching is_vus's any-of-group rule.
    """
    if not (hasattr(scoreset, "get_variants_by_id") and hasattr(scoreset, "_keep_mask")):
        return None
    is_snv = []
    variants_by_id = scoreset.get_variants_by_id()
    for all_idx, (_, variants) in enumerate(variants_by_id.items()):
        if scoreset._keep_mask[all_idx]:
            is_snv.append(any(getattr(v, "is_snv", False) for v in variants))
    return is_snv


def _get_vus_only_extra_rows(scoreset) -> List[Dict]:
    """Extra per-variant rows for ClinVar-VUS variants that `_get_variant_ids`/
    `_get_variant_is_vus` drop -- variants outside every fitting-relevant
    sample group (Pathogenic/Benign/population/Synonymous), so
    `scoreset._keep_mask` is False for them even though they're perfectly
    real, analyzable variants. `keep_mask`/`sample_assignments`/
    `scoreset.scores` (the fitting-relevant Scoreset internals) are NEVER
    touched here or anywhere in this module -- this is a purely additive,
    independent side-channel, read directly off the raw Variant objects via
    the same re-callable `get_variants_by_id()` grouping `_get_variant_ids`
    itself uses (so a group's inclusion/exclusion can never disagree between
    the two: `_keep_mask` is computed once per group, never partially).

    Returns one dict per excluded VUS group: {variant_id, score, auth_label,
    is_vus (always True), is_snv, nucleotide_or_aa, aa_ref, aa_pos, aa_alt}.
    `variant_id` reuses _get_variant_ids's own id-construction convention so
    ids stay unique and consistent whether a variant ends up in the main
    (kept) population or here.
    """
    if not (hasattr(scoreset, "get_variants_by_id") and hasattr(scoreset, "_keep_mask")):
        return []
    extra = []
    variants_by_id = scoreset.get_variants_by_id()
    excluded = 0
    for all_idx, (key, variants) in enumerate(variants_by_id.items()):
        if scoreset._keep_mask[all_idx]:
            continue
        if not any(getattr(v, "is_vus", False) for v in variants):
            continue
        v0 = variants[0]
        if hasattr(v0, "ID"):
            variant_id = f"{key}_{v0.Gene}_{v0.Chrom}_{v0.hgvs_c}"
        else:
            variant_id = f"vus_only_{excluded}"
        extra.append({
            "variant_id": variant_id,
            "score": float(v0.assay_score),
            "auth_label": v0.auth_label,
            "is_vus": True,
            "is_snv": any(getattr(v, "is_snv", False) for v in variants),
            "nucleotide_or_aa": getattr(v0, "nucleotide_or_aa", None),
            "aa_ref": getattr(v0, "aa_ref", None),
            "aa_pos": getattr(v0, "aa_pos", None),
            "aa_alt": getattr(v0, "aa_alt", None),
        })
        excluded += 1
    return extra


def get_all_variant_groups(scoreset, point_ranges: Dict) -> List[Dict]:
    """Every `get_variants_by_id()` group for `scoreset` -- ExCALIBR's full
    scored population (every variant the underlying assay measured),
    regardless of `_keep_mask`/`is_vus`. `compute_variant_table` (and
    therefore `load_all_variants`) only ever exports the kept
    calibration-relevant sample-group population plus ClinVar-VUS variants
    outside it (`_get_vus_only_extra_rows`) -- the remainder (assay-scored
    variants that are neither a labeled control nor a ClinVar VUS, often the
    majority of a dataset) never appears anywhere in that output. Use this
    function instead when a count needs to reflect literally everything the
    assay measured (e.g. a manuscript's "variant effect measurements" total),
    not just the subset ExCALIBR's own evidence/confusion-matrix pipeline
    analyzes.

    Returns one dict per group: {variant_id, score, standard_points, is_vus,
    nucleotide_or_aa, aa_ref, aa_pos, aa_alt, gene_symbol, chrom, pos, ref,
    alt, transcript_id, hgvs_c, hgvs_p, mavedb_urn, is_benign, is_pathogenic,
    is_gnomad, simplified_consequence, input_row_ids, row_is_benign,
    row_is_pathogenic, row_is_vus, row_is_gnomad, group_n_rows}.
    `standard_points` is always
    the in-bag assignment (`_assign_points` against `point_ranges`) -- no
    OOB points are available for most of this population, since a variant
    outside every fitting-relevant sample group was never part of any
    bootstrap's training/validation split (same reasoning
    `_get_vus_only_extra_rows`'s docstring already gives for its own extra
    rows).

    The `gene_symbol`/`chrom`/.../`simplified_consequence` fields are cheap
    reads off `v0`'s `__dict__` (populated directly from the master TSV row
    by `Variant.__init__`, see `data_utils/dataset.py`) -- added for
    `analysis.all_variant_evidence`'s variant-assay/variant-aggregate CSV
    tables, which need real variant identity/classification, not just
    scores. `is_benign`/`is_pathogenic`/`is_gnomad` are OR'd across every
    variant in the group (same promotion rule
    `test/create_all_variant_evidence_csv.ipynb` uses when several
    degenerate-codon rows collapse into one group).

    `input_row_ids` is the list of the group's member rows' `_input_row_id`
    values (empty when the caller didn't inject that column),
    `row_is_*` are the same members' own un-promoted membership flags
    (parallel lists), and `group_n_rows` is the member count.
    The grain of this function is
    unchanged -- still one dict per MEASURED variant, which is what
    `analyze_pipeline_output.py`'s "variant effect measurements" total
    counts -- but a caller that needs per-input-row output (e.g.
    `analysis.all_variant_evidence`'s variant-assay table, which must keep
    every nucleotide route to an aa-level measurement rather than just
    `v0`'s) can explode on `input_row_ids` and join back to its own input
    dataframe. Note `score` here is the GROUP score, i.e. the mean over the
    member rows when the Scoreset was built with `score_avg=True` (the
    default) -- it is not any single member's raw `auth_reported_score`.
    """
    if not (hasattr(scoreset, "get_variants_by_id")):
        return []
    # Downsampling shrinks _scores/_sample_assignments via
    # _keep_mask_downsample without touching _keep_mask/_variant_codes/_ids,
    # which breaks the group-index <-> array-index correspondence every
    # caller of get_variants_by_id relies on (MultiScoreset._get_variant_keys
    # raises on the same mismatch). Nothing here indexes those arrays today,
    # but the row->group mapping this function now exports would be silently
    # misaligned against them.
    if getattr(scoreset, "_keep_mask_downsample", None) is not None:
        raise ValueError(
            "get_all_variant_groups does not support a downsampled Scoreset: "
            "_keep_mask_downsample shrinks scores/_sample_assignments without "
            "updating _keep_mask/_variant_codes/_ids, so group indices no longer "
            "align with the score arrays."
        )
    rows = []
    for key, variants in scoreset.get_variants_by_id().items():
        v0 = variants[0]
        if not hasattr(v0, "ID"):
            continue
        score = float(v0.assay_score)
        rows.append({
            "variant_id": f"{key}_{v0.Gene}_{v0.Chrom}_{v0.hgvs_c}",
            "score": score,
            "standard_points": _assign_points(score, point_ranges),
            "is_vus": any(getattr(v, "is_vus", False) for v in variants),
            "nucleotide_or_aa": getattr(v0, "nucleotide_or_aa", None),
            "aa_ref": getattr(v0, "aa_ref", None),
            "aa_pos": getattr(v0, "aa_pos", None),
            "aa_alt": getattr(v0, "aa_alt", None),
            "gene_symbol": getattr(v0, "Gene", None),
            "chrom": getattr(v0, "Chrom", None),
            "pos": getattr(v0, "hg38_start", None),
            "ref": getattr(v0, "ref_allele", None),
            "alt": getattr(v0, "alt_allele", None),
            "transcript_id": getattr(v0, "Ensembl_transcript_ID", None),
            "hgvs_c": getattr(v0, "hgvs_c", None),
            "hgvs_p": getattr(v0, "hgvs_p", None),
            "mavedb_urn": v0.row.get("MaveDB Score Set URN") if hasattr(v0, "row") else None,
            "is_benign": any(getattr(v, "is_benign", False) for v in variants),
            "is_pathogenic": any(getattr(v, "is_pathogenic", False) for v in variants),
            "is_gnomad": any(getattr(v, "is_gnomAD", False) for v in variants),
            "simplified_consequence": getattr(v0, "simplified_consequence", None),
            # Read off `row` rather than `__dict__`: Variant._init_variant_info
            # copies every input column into __dict__ too, but `row` is the
            # authoritative record and cannot be shadowed by an attribute the
            # class sets after that copy.
            "input_row_ids": [
                v.row["_input_row_id"] for v in variants
                if hasattr(v, "row") and "_input_row_id" in v.row
            ],
            # Per-member (NOT OR-promoted) copies of the membership flags,
            # parallel to input_row_ids. Taken from the Variant objects so the
            # class's own ClinVar-release/min_clinvar_star logic is reused
            # rather than reimplemented against the raw clinvar_sig_* columns.
            "row_is_benign": [bool(getattr(v, "is_benign", False)) for v in variants],
            "row_is_pathogenic": [bool(getattr(v, "is_pathogenic", False)) for v in variants],
            "row_is_vus": [bool(getattr(v, "is_vus", False)) for v in variants],
            "row_is_gnomad": [bool(getattr(v, "is_gnomAD", False)) for v in variants],
            "group_n_rows": len(variants),
        })
    return rows


# ---------------------------------------------------------------------------
# Standard (in-bag) per-variant assignment
# ---------------------------------------------------------------------------

def _compute_bootstrap_lr_percentiles(
    scores: np.ndarray,
    calibration: Dict,
    percentile: float = 5.0,
    benign_percentile: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
           Optional[np.ndarray], Optional[np.ndarray]]:
    """Interpolate per-bootstrap LR+ curves at each variant score and return
    (lr_plus_5th, lr_plus_95th, posterior_5th, posterior_95th) arrays of shape
    (n_variants,), or (None, None, None, None) when bootstrap curves unavailable.

    ``benign_percentile`` defaults to ``100 - percentile`` (historical
    symmetric pairing) when not given explicitly.
    """
    if benign_percentile is None:
        benign_percentile = 100 - percentile
    score_range = np.asarray(calibration.get("score_range", []))
    if len(score_range) == 0:
        return None, None, None, None

    # Resolve per-bootstrap log-LR+ matrix: prefer log_lr_plus (direct), else
    # compute from log_fp - log_fb
    if "log_lr_plus" in calibration:
        log_lr = np.asarray(calibration["log_lr_plus"])
    elif "log_fp" in calibration and "log_fb" in calibration:
        log_lr = np.asarray(calibration["log_fp"]) - np.asarray(calibration["log_fb"])
    else:
        return None, None, None, None

    if log_lr.ndim != 2 or log_lr.shape[1] != len(score_range):
        return None, None, None, None

    prior = float(calibration["prior"])

    # Interpolate each bootstrap curve at all variant scores: (n_boots, n_variants)
    log_lr_at_scores = np.array([
        np.interp(scores, score_range, log_lr[i],
                  left=np.nan, right=np.nan)
        for i in range(log_lr.shape[0])
    ])

    lr_5 = np.exp(np.nanpercentile(log_lr_at_scores, percentile, axis=0))
    lr_95 = np.exp(np.nanpercentile(log_lr_at_scores, benign_percentile, axis=0))

    def _posterior(lr_arr: np.ndarray) -> np.ndarray:
        out = np.full_like(lr_arr, np.nan)
        valid = (lr_arr > 0) & ~np.isnan(lr_arr)
        out[valid] = (prior * lr_arr[valid]) / (prior * lr_arr[valid] + (1.0 - prior))
        return out

    return lr_5, lr_95, _posterior(lr_5), _posterior(lr_95)


def _build_standard_table(scoreset, calibration: Dict, percentile: float = 5.0,
                           benign_percentile: Optional[float] = None) -> pd.DataFrame:
    """Assign every variant its evidence points from the global calibration.

    Always includes standard_points.  Also includes lr_plus_5th, lr_plus_95th,
    posterior_5th, posterior_95th when bootstrap LR+ curves are present in the
    calibration dict. Column names stay fixed regardless of `percentile`/
    `benign_percentile` (schema stability) -- only the values used to
    populate them change. ``benign_percentile`` defaults to
    ``100 - percentile`` when not given explicitly.
    """
    point_ranges = calibration["point_ranges"]
    ids = _get_variant_ids(scoreset)

    scores = np.array([float(scoreset.scores[i]) for i in range(len(scoreset.scores))])
    lr_5, lr_95, post_5, post_95 = _compute_bootstrap_lr_percentiles(
        scores, calibration, percentile, benign_percentile)
    has_percentiles = lr_5 is not None
    auth_labels = getattr(scoreset, "auth_labels", None)
    is_vus = _get_variant_is_vus(scoreset)
    is_snv = _get_variant_is_snv(scoreset)
    aa_fields = _get_variant_aa_fields(scoreset)

    rows = []
    for idx in range(len(scoreset.scores)):
        score = scores[idx]
        pts = _assign_points(score, point_ranges)

        # scoreset._sample_assignments is a multi-label one-hot row — a
        # variant can genuinely belong to more than one sample category at
        # once (e.g. both Synonymous and gnomAD/population, since consequence
        # type and population frequency are independent axes; see
        # Scoreset._init_matrices's independent `if` checks, not `elif`).
        # Keep every matching category, pipe-separated, rather than
        # collapsing to whichever comes first — that collapse silently
        # dropped real multi-label membership for anything downstream that
        # filtered on exact-equality "sample" strings.
        matched = [
            scoreset.sample_names[s_idx]
            for s_idx in range(len(scoreset.sample_names))
            if scoreset._sample_assignments[idx, s_idx]
        ]
        sample = "|".join(matched) if matched else "Unknown"

        row = {
            "variant_id": ids[idx] if idx < len(ids) else f"variant_{idx}",
            "score": score,
            "sample": sample,
            "standard_points": pts,
        }
        if has_percentiles:
            row["lr_plus_5th"] = float(lr_5[idx])
            row["lr_plus_95th"] = float(lr_95[idx])
            row["posterior_5th"] = float(post_5[idx])
            row["posterior_95th"] = float(post_95[idx])
        if auth_labels is not None:
            row["auth_label"] = auth_labels[idx]
        if is_vus is not None:
            row["is_vus"] = is_vus[idx]
        if is_snv is not None:
            row["is_snv"] = is_snv[idx]
        if aa_fields is not None:
            row.update(aa_fields[idx])

        rows.append(row)

    # Pure ClinVar-VUS variants outside every fitting-relevant sample group
    # (keep_mask=False) never appear in the loop above -- append their rows
    # here, scored the same way (standard_points from the same point_ranges;
    # bootstrap percentiles re-interpolated on just these extra scores), but
    # with no sample-group membership (sample="Unknown") and correctly no
    # oob_points downstream (they were never part of fitting/held out of a
    # bootstrap -- see compute_variant_table's OOB merge, a plain left-merge
    # that leaves these NaN, and analysis/plot_common.py::effective_points,
    # which already falls back to standard_points whenever oob is NaN).
    extra = _get_vus_only_extra_rows(scoreset)
    if extra:
        extra_scores = np.array([e["score"] for e in extra])
        ex_lr_5, ex_lr_95, ex_post_5, ex_post_95 = _compute_bootstrap_lr_percentiles(
            extra_scores, calibration, percentile, benign_percentile)
        for i, e in enumerate(extra):
            row = {
                "variant_id": e["variant_id"],
                "score": e["score"],
                "sample": "Unknown",
                "standard_points": _assign_points(e["score"], point_ranges),
            }
            if has_percentiles:
                row["lr_plus_5th"] = float(ex_lr_5[i]) if ex_lr_5 is not None else np.nan
                row["lr_plus_95th"] = float(ex_lr_95[i]) if ex_lr_95 is not None else np.nan
                row["posterior_5th"] = float(ex_post_5[i]) if ex_post_5 is not None else np.nan
                row["posterior_95th"] = float(ex_post_95[i]) if ex_post_95 is not None else np.nan
            if auth_labels is not None:
                row["auth_label"] = e["auth_label"]
            if is_vus is not None:
                row["is_vus"] = e["is_vus"]
            if is_snv is not None:
                row["is_snv"] = e["is_snv"]
            if aa_fields is not None:
                row["nucleotide_or_aa"] = e["nucleotide_or_aa"]
                row["aa_ref"] = e["aa_ref"]
                row["aa_pos"] = e["aa_pos"]
                row["aa_alt"] = e["aa_alt"]
            rows.append(row)

    return pd.DataFrame(rows)


def _classify_continuous_one(l5, l95, prior, targets, floor_at_neutral):
    """One variant's (lr_plus, posterior, classification, display_points) from
    its 5th/95th-percentile log(LR+) bounds -- factored out of
    _build_continuous_table's per-idx loop so the extra (VUS-only,
    keep_mask=False) rows it appends can reuse the identical decision logic
    rather than duplicating it. See _build_continuous_table's own docstring
    for the pathogenic/benign-candidate selection rule this implements.
    """
    from assay_calibration.fit_utils.bayesian_thresholds import (
        bayes_posterior_from_lr, continuous_classify, piecewise_display_points,
    )

    if np.isnan(l5) and np.isnan(l95):
        return np.nan, np.nan, "Unknown", np.nan

    cat_p5 = (str(continuous_classify(np.exp(l5), prior, targets, floor_at_neutral))
              if not np.isnan(l5) else "Unknown")
    cat_p95 = (str(continuous_classify(np.exp(l95), prior, targets, floor_at_neutral))
               if not np.isnan(l95) else "Unknown")
    path_ok = cat_p5 in ("LP", "P")
    ben_ok = cat_p95 in ("LB", "B")

    if path_ok and ben_ok:
        use_path = abs(l5) >= abs(l95)
    elif path_ok:
        use_path = True
    elif ben_ok:
        use_path = False
    else:
        use_path = None

    if use_path is None:
        l_rep = l5 if (not np.isnan(l5) and (np.isnan(l95) or abs(l5) <= abs(l95))) else l95
        lr_i = float(np.exp(l_rep))
        post_i = float(bayes_posterior_from_lr(lr_i, prior))
        return lr_i, post_i, "VUS", 0.0

    l_use = l5 if use_path else l95
    lr_i = float(np.exp(l_use))
    post_i = float(bayes_posterior_from_lr(lr_i, prior))
    label = cat_p5 if use_path else cat_p95
    display_pts = float(piecewise_display_points(l_use, prior, targets, floor_at_neutral))
    return lr_i, post_i, label, display_pts


def _build_continuous_table(scoreset, calibration: Dict, config) -> pd.DataFrame:
    """ACMG-Bayes per-variant table.

    Never classifies from a single median/point-estimate log(LR+) curve.
    Instead, mirrors point_ranges.py's discrete OOB evidence-assignment rule
    (5th percentile of the bootstrap log(LR+) distribution for
    pathogenic-direction evidence, 95th percentile for benign-direction
    evidence -- the same conservative bounds _build_standard_table already
    uses for Tavtigian's standard_points via
    _compute_bootstrap_lr_percentiles), generalized to the continuous
    posterior/classification/display-point representation:

      - Evaluate the pathogenic candidate from the 5th-percentile bound and
        the benign candidate from the 95th-percentile bound independently.
      - A candidate is only used if it actually leaves VUS under
        continuous_classify at the gene's prior/targets -- NOT if its
        log(LR+) is merely positive/negative. A hardcoded log(LR+)=0 cutoff
        is only correct when the real LP/LB decision boundary happens to
        sit at neutral evidence; it doesn't in general (e.g. prior below the
        LB target with floor_at_neutral off, where the real LB boundary
        sits at a *positive* log(LR+) -- exactly the miscalibration this
        method exists to fix).
      - If both candidates leave VUS (shouldn't normally happen), keep
        whichever is farther from neutral. If neither does, the variant is
        VUS by construction, and the milder (closer-to-neutral) bound is
        reported as lr_plus/posterior for display only.
    """
    import sys, os
    _SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    from assay_calibration.fit_utils.bayesian_thresholds import (
        bayes_posterior_from_lr, continuous_classify, piecewise_display_points,
    )

    prior = float(calibration["prior"])
    targets = getattr(config, "acmg_bayes_targets", None)
    floor_at_neutral = getattr(config, "acmg_bayes_floor_at_neutral", False)
    percentile = getattr(config, "pathogenic_percentile", 5.0)
    benign_percentile = getattr(config, "benign_percentile", None)
    ids = _get_variant_ids(scoreset)
    auth_labels = getattr(scoreset, "auth_labels", None)
    is_vus = _get_variant_is_vus(scoreset)
    is_snv = _get_variant_is_snv(scoreset)
    aa_fields = _get_variant_aa_fields(scoreset)

    scores = np.array([float(scoreset.scores[i]) for i in range(len(scoreset.scores))])
    lr_5, lr_95, _, _ = _compute_bootstrap_lr_percentiles(scores, calibration, percentile, benign_percentile)
    if lr_5 is None:
        raise ValueError(
            "_build_continuous_table (ACMG-Bayes) requires bootstrap log(LR+) curves "
            "(calibration['log_lr_plus'] as a per-bootstrap matrix, or log_fp/log_fb) "
            "to compute the 5th/95th percentile bounds -- ACMG-Bayes never classifies "
            "from a single median/point-estimate curve."
        )
    log_lr_5 = np.log(lr_5)
    log_lr_95 = np.log(lr_95)

    rows = []
    for idx in range(len(scoreset.scores)):
        score = scores[idx]
        lr_i, post_i, label, display_pts = _classify_continuous_one(
            log_lr_5[idx], log_lr_95[idx], prior, targets, floor_at_neutral)

        # See _build_standard_table's identical logic — sample_assignments is
        # multi-label; keep every matching category, pipe-separated.
        matched = [
            scoreset.sample_names[s_idx]
            for s_idx in range(len(scoreset.sample_names))
            if scoreset._sample_assignments[idx, s_idx]
        ]
        sample = "|".join(matched) if matched else "Unknown"

        row = {
            "variant_id": ids[idx] if idx < len(ids) else f"variant_{idx}",
            "score": score,
            "sample": sample,
            "lr_plus": lr_i,
            "posterior": post_i,
            "classification": label,
            "display_points": display_pts,
        }
        if auth_labels is not None:
            row["auth_label"] = auth_labels[idx]
        if is_vus is not None:
            row["is_vus"] = is_vus[idx]
        if is_snv is not None:
            row["is_snv"] = is_snv[idx]
        if aa_fields is not None:
            row.update(aa_fields[idx])
        rows.append(row)

    # Pure ClinVar-VUS variants outside every fitting-relevant sample group
    # (keep_mask=False) -- see _build_standard_table's identical block for
    # the full rationale. Classified via the same _classify_continuous_one
    # helper on bootstrap percentiles re-interpolated for just these scores;
    # sample="Unknown" (no group membership).
    extra = _get_vus_only_extra_rows(scoreset)
    if extra:
        extra_scores = np.array([e["score"] for e in extra])
        ex_lr_5, ex_lr_95, _, _ = _compute_bootstrap_lr_percentiles(
            extra_scores, calibration, percentile, benign_percentile)
        ex_log_lr_5 = np.log(ex_lr_5) if ex_lr_5 is not None else np.full(len(extra), np.nan)
        ex_log_lr_95 = np.log(ex_lr_95) if ex_lr_95 is not None else np.full(len(extra), np.nan)
        for i, e in enumerate(extra):
            lr_i, post_i, label, display_pts = _classify_continuous_one(
                ex_log_lr_5[i], ex_log_lr_95[i], prior, targets, floor_at_neutral)
            row = {
                "variant_id": e["variant_id"],
                "score": e["score"],
                "sample": "Unknown",
                "lr_plus": lr_i,
                "posterior": post_i,
                "classification": label,
                "display_points": display_pts,
            }
            if auth_labels is not None:
                row["auth_label"] = e["auth_label"]
            if is_vus is not None:
                row["is_vus"] = e["is_vus"]
            if is_snv is not None:
                row["is_snv"] = e["is_snv"]
            if aa_fields is not None:
                row["nucleotide_or_aa"] = e["nucleotide_or_aa"]
                row["aa_ref"] = e["aa_ref"]
                row["aa_pos"] = e["aa_pos"]
                row["aa_alt"] = e["aa_alt"]
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# OOB helpers
# ---------------------------------------------------------------------------

def _validate_splits_against_scoreset(
    scoreset,
    dataset_splits: Dict[int, Dict],
    config: PipelineConfig,
) -> None:
    """Fail loudly when `dataset_splits` was generated against a different
    variant population than `scoreset`.

    `val_variant_indices` are positional indices into `scoreset.scores`, so a
    splits pickle built before the input dataframe / ClinVar release / splice
    filters changed indexes the *wrong* variants. `_build_oob_mapping` does no
    bounds checking: an out-of-range index just accumulates under a variant
    position that does not exist and drops out of the merge, so a stale pickle
    used to surface only as unexplained OOB coverage loss.

    Two tests, because a bounds check alone catches only the population-shrank
    case. Populations can also grow, and stale-but-in-bounds indices silently
    point at the wrong variants rather than dropping out.

    1. `max(val_variant_indices) >= n_pop` -- impossible; the population shrank.
    2. `max(val_variant_indices) + 1 != n_pop` -- across 1000 bootstraps every
       variant lands in some validation fold with probability ~1 (missing all
       of them requires ~0.63**n_bootstraps), so the largest index seen is
       exactly `n_pop - 1` for a matching pickle. Verified against a real
       91-dataset splits pickle: `max_idx + 1` equalled the population the
       pipeline logged at run time for all 87 datasets whose splits were
       current, and differed only for the 3 known-stale ones. Only applied when
       there are enough seeds for the argument to hold, since with a handful of
       bootstraps the top indices legitimately may never be OOB.

    Neither test can catch a population that changed *composition* while
    keeping its size, so the real invariant remains "regenerate the pickle
    whenever the dataframe, clinvar_release, or splice-filter settings change".
    """
    # Below this, "the largest index is n_pop - 1" stops being a safe inference
    # and the exact test would false-positive on a legitimately small run.
    _MIN_SEEDS_FOR_EXACT_CHECK = 50

    n_pop = len(scoreset.scores)
    max_idx = -1
    n_indexed_seeds = 0
    for split in dataset_splits.values():
        indices = split.get("val_variant_indices")
        if indices is None:
            continue
        n_indexed_seeds += 1
        arr = np.asarray(indices)
        if arr.size:
            max_idx = max(max_idx, int(arr.max()))

    if max_idx < 0:
        return  # legacy score-matched splits carry no indices to validate

    remedy = (
        "Regenerate the splits against the current dataframe / clinvar_release / "
        "splice-filter settings (hpc/prepare.py pillar_project + "
        "test/regenerate_pp_splits.py) rather than computing OOB evidence from "
        "mismatched variant indices."
    )

    if max_idx >= n_pop:
        raise ValueError(
            f"Stale splits for dataset '{config.dataset_name}': "
            f"val_variant_indices reach {max_idx} but the current scoreset has "
            f"only {n_pop} variants (valid indices 0..{n_pop - 1}). The splits "
            f"were generated against a larger variant population. {remedy}"
        )

    if n_indexed_seeds >= _MIN_SEEDS_FOR_EXACT_CHECK and max_idx + 1 != n_pop:
        raise ValueError(
            f"Stale splits for dataset '{config.dataset_name}': the splits were "
            f"generated against a population of {max_idx + 1} variants, but the "
            f"current scoreset has {n_pop}. Across {n_indexed_seeds} bootstrap "
            "seeds every variant should appear in some validation fold, so the "
            f"largest val_variant_index should be {n_pop - 1}, not {max_idx}. "
            f"The indices therefore refer to a different variant population. {remedy}"
        )


def _build_oob_mapping(
    scoreset,
    dataset_splits: Dict[int, Dict],
    valid_bootstrap_seeds: np.ndarray,
) -> Dict[int, List[int]]:
    """
    Map each variant index -> list of *filtered* bootstrap indices where it
    appeared in the validation (OOB) set.

    Parameters
    ----------
    valid_bootstrap_seeds : 1-D int array
        ``valid_bootstrap_seeds[filtered_idx]`` is the original bootstrap seed.
    """
    seed_to_filtered = {int(s): i for i, s in enumerate(valid_bootstrap_seeds)}

    n_seeds_in_splits = len(dataset_splits)
    n_seeds_valid = len(seed_to_filtered)
    print(f"  OOB debug: {n_seeds_in_splits} seeds in splits, "
          f"{n_seeds_valid} valid after prior filtering")

    # Check whether any split has val_variant_indices (new index-based format)
    has_indices = any(
        split.get("val_variant_indices") is not None
        for split in dataset_splits.values()
    )

    variant_oob: Dict[int, List[int]] = defaultdict(list)

    if has_indices:
        n_index_total = 0
        n_index_hits = 0
        for seed, split in dataset_splits.items():
            if seed not in seed_to_filtered:
                continue
            fidx = seed_to_filtered[seed]
            indices = split.get("val_variant_indices")
            if indices is None:
                continue
            for vidx in indices:
                variant_oob[int(vidx)].append(fidx)
                n_index_hits += 1
            n_index_total += len(indices)
        print(f"  OOB debug: index-based matching — {n_index_hits}/{n_index_total} "
              f"observations mapped ({len(scoreset.scores)} total variants)")
    else:
        # Legacy fallback: match by (score, class_idx) float equality
        score_cls_map = defaultdict(list)
        for idx in range(len(scoreset.scores)):
            sc = scoreset.scores[idx]
            for cls in np.where(scoreset._sample_assignments[idx])[0]:
                score_cls_map[(sc, int(cls))].append(idx)

        print(f"  OOB debug: score-based matching (legacy) — "
              f"{len(score_cls_map)} unique (score, class) keys, "
              f"{len(scoreset.scores)} total variants")

        n_val_obs_total = 0
        n_val_obs_matched = 0

        for seed, split in dataset_splits.items():
            if seed not in seed_to_filtered:
                continue
            fidx = seed_to_filtered[seed]
            for obs, assign in zip(split["val_observations"],
                                   split["val_sample_assignments"]):
                n_val_obs_total += 1
                cls = int(np.where(assign)[0][0])
                matches = score_cls_map.get((obs, cls), [])
                if matches:
                    n_val_obs_matched += 1
                for vidx in matches:
                    variant_oob[vidx].append(fidx)

        print(f"  OOB debug: {n_val_obs_matched}/{n_val_obs_total} val observations "
              f"matched a scoreset variant")

        if n_val_obs_total > 0 and n_val_obs_matched == 0:
            sample_split_key = None
            for seed in list(dataset_splits.keys())[:1]:
                if seed in seed_to_filtered:
                    obs = dataset_splits[seed]["val_observations"]
                    assign = dataset_splits[seed]["val_sample_assignments"]
                    if len(obs) > 0:
                        sample_split_key = (obs[0], int(np.where(assign[0])[0][0]))
                        break
            sample_scoreset_key = next(iter(score_cls_map.keys()), None)
            print(f"  OOB debug: KEY MISMATCH DETECTED")
            print(f"    Sample split key:    {sample_split_key} "
                  f"(types: {type(sample_split_key[0]).__name__ if sample_split_key else '?'}, "
                  f"{type(sample_split_key[1]).__name__ if sample_split_key else '?'})")
            print(f"    Sample scoreset key: {sample_scoreset_key} "
                  f"(types: {type(sample_scoreset_key[0]).__name__ if sample_scoreset_key else '?'}, "
                  f"{type(sample_scoreset_key[1]).__name__ if sample_scoreset_key else '?'})")

    # Report OOB coverage stats
    if variant_oob:
        oob_counts = [len(v) for v in variant_oob.values()]
        print(f"  OOB debug: {len(variant_oob)} variants with OOB data, "
              f"median {np.median(oob_counts):.0f} boots/variant "
              f"(range {min(oob_counts)}-{max(oob_counts)})")

    return dict(variant_oob)


def _process_variant_oob(
    variant_idx: int,
    oob_indices: List[int],
    score: float,
    priors: np.ndarray,
    log_fp: np.ndarray,
    log_fb: np.ndarray,
    score_range: np.ndarray,
    point_values: List[int],
    flipped: bool,
    liberal: bool,
    min_samples: int = 1,
    acmg_mapping_method: str = "tavtigian",
    percentile: float = 5.0,
    benign_percentile: Optional[float] = None,
    postprocess: bool = True,
    force_no_postprocess: bool = False,
    benign_center: Optional[float] = None,
    benign_island_reference_scores: Optional[np.ndarray] = None,
    benign_island_min_frac: float = 0.0,
    prior_degenerate: Optional[np.ndarray] = None,
    keep_extreme_prior: bool = False,
    drop_wrong_side_pathogenic: bool = False,
    order_swap: bool = False,
    two_sided_benign: bool = False,
    pathogenic_side_support_scores: Optional[np.ndarray] = None,
    priors_pathogenic: Optional[np.ndarray] = None,
    log_lr_pathogenic: Optional[np.ndarray] = None,
) -> Tuple[int, Optional[Dict]]:
    """
    Compute OOB evidence for one variant using FULL in-bag processing logic.

    prior_degenerate (aligned with priors): fits whose prior is undefined
    (PipelineConfig.exclude_degenerate_prior_fits) are left out of this
    variant's OOB median prior but kept for its OOB LR+.

    priors_pathogenic / log_lr_pathogenic (aligned with priors / log_fp; both
    or neither): the pathomechanism two-LR/two-prior scheme
    (PipelineConfig.pathomechanism_method). Pathogenic-direction ranges come
    from the unmixed curve log_lr_pathogenic at the OOB median of
    priors_pathogenic (P(Y=1,M=1)); benign-direction ranges from
    log_fp - log_fb at the OOB median of priors (P(Y=1)) -- the same
    calculate_score_ranges_dual call, floor and fit filter as the in-bag
    branch in visualize.py's process_component_fits. Without them (default)
    the single-prior path below is unchanged.

    Steps (the same as the in-bag calibration in visualize.py's process_component_fits):
    1. Subset to OOB bootstraps
    2. Filter invalid priors
    3. Compute OOB median prior
    4. Compute OOB LR+ and filter NaN columns
    5. calculate_score_ranges (median prior, 5th/95th percentile LR+)
    6. Postprocess -- same branch the global in-bag fit took for this dataset
       (see visualize.py's process_component_fits): bidirectional cleanup
       (clean_benign_fragments_no_extend + prune_small_benign_blocks +
       clean_bidirectional_pathogenic_evidence) when force_no_postprocess is True, else the plain
       enforce_monotonicity_point_ranges -> extend_points_to_xlims ->
       enforce_monotonicity_point_ranges sequence, else no postprocessing at all.
       force_no_postprocess/benign_center/benign_island_* are dataset-level values computed once
       from the FULL bootstrap ensemble in visualize.py -- reused verbatim here,
       never recomputed from this variant's (much smaller, noisier) OOB subset.
    9. Flatten and assign points

    Returns (variant_idx, result_dict) or (variant_idx, {"_fail": reason}).
    """

    if len(oob_indices) < min_samples:
        return variant_idx, {"_fail": f"too_few_oob ({len(oob_indices)}<{min_samples})"}

    dual = priors_pathogenic is not None and log_lr_pathogenic is not None
    oob_priors = priors[oob_indices]
    oob_fp = log_fp[oob_indices]
    oob_fb = log_fb[oob_indices]
    oob_degen = (np.asarray(prior_degenerate, dtype=bool)[oob_indices] if prior_degenerate is not None
                 else np.zeros(len(oob_indices), dtype=bool))

    def _prior_ok(pr_arr):
        if keep_extreme_prior:
            # PipelineConfig.keep_extreme_prior_fits: 0/1 priors kept, median clipped below
            return ~np.isnan(pr_arr) & (pr_arr >= 0) & (pr_arr <= 1)
        return ~np.isnan(pr_arr) & (pr_arr > 0) & (pr_arr < 1)

    # Filter invalid priors (dual: a fit counts only if both priors are valid, as in-bag)
    valid = _prior_ok(oob_priors)
    if dual:
        oob_priors_p = np.asarray(priors_pathogenic, dtype=float)[oob_indices]
        oob_llp = np.asarray(log_lr_pathogenic, dtype=float)[oob_indices]
        valid &= _prior_ok(oob_priors_p)
        oob_priors_p, oob_llp = oob_priors_p[valid], oob_llp[valid]
    n_valid = int(valid.sum())
    oob_priors, oob_fp, oob_fb = oob_priors[valid], oob_fp[valid], oob_fb[valid]
    oob_degen = oob_degen[valid]

    if len(oob_priors) < min_samples:
        return variant_idx, {"_fail": f"too_few_valid_priors ({n_valid}<{min_samples})"}

    # Undefined priors (if flagged) are left out of the median only; all
    # valid fits still enter the OOB LR+ below.
    prior = float(np.nanmedian(oob_priors[~oob_degen] if (~oob_degen).any() else oob_priors))
    if keep_extreme_prior:
        from .config import EXTREME_PRIOR_CLIP
        prior = float(np.clip(prior, EXTREME_PRIOR_CLIP, 1 - EXTREME_PRIOR_CLIP))
    if prior <= 0 or prior >= 1:
        return variant_idx, {"_fail": f"invalid_median_prior ({prior})"}
    prior_p = float(np.nanmedian(oob_priors_p)) if dual else np.nan

    # Compute OOB LR+
    lr_plus = oob_fp - oob_fb
    nan_counts = np.isnan(lr_plus).sum(0)
    subset = nan_counts < lr_plus.shape[0]
    if not np.any(subset):
        return variant_idx, {"_fail": f"all_lr_nan (shape={lr_plus.shape})"}

    vsr = score_range[subset]
    vlr = lr_plus[:, subset]
    _benign_percentile = benign_percentile if benign_percentile is not None else 100 - percentile

    try:
        # Step 5: calculate_score_ranges (same as in-bag median_prior branch)
        if dual:
            pr_p, pr_b, _, _ = calculate_score_ranges_dual(
                np.nanpercentile(oob_llp[:, subset], percentile, axis=0),
                np.nanpercentile(vlr, _benign_percentile, axis=0),
                prior_p, prior, vsr, point_values, acmg_mapping_method=acmg_mapping_method,
            )
            pr = {**pr_p, **pr_b}
            # Same floor as in-bag: a tiny P(Y=1,M=1) degenerates the C search, so no pathogenic ranges
            if not np.isfinite(prior_p) or prior_p < _PATHOMECHANISM_MATCH_FRAC_FLOOR or prior_p >= 1:
                for point in pr_p:
                    pr[point] = []
        else:
            pr_p, pr_b, C = calculate_score_ranges(
                np.nanpercentile(vlr, percentile, axis=0),
                np.nanpercentile(vlr, _benign_percentile, axis=0),
                prior, vsr, point_values, acmg_mapping_method=acmg_mapping_method,
            )
            pr = {**pr_p, **pr_b}

        # Check if prior is valid (matches in-bag check)
        if prior <= 0 or prior >= 1:
            for point in pr:
                pr[point] = []

        if force_no_postprocess:
            # Same branch as the in-bag fit for this dataset: auto-detected
            # bidirectional assay, postprocess_point_ranges is force-overridden
            # regardless of its raw value (matches visualize.py's
            # `elif force_no_postprocess:` branch).
            clean_benign_fragments_no_extend(pr, point_values, vsr, liberal=liberal)
            if benign_island_reference_scores is not None:
                prune_small_benign_blocks(
                    pr, point_values, benign_island_reference_scores, min_frac=benign_island_min_frac,
                )
            clean_bidirectional_pathogenic_evidence(
                pr, point_values, vsr, benign_center, liberal=liberal, inf=True,
            )
        elif postprocess:
            # Step 5b: same pathogenic side rule as the in-bag plain path, with the
            # dataset-level benign_center and support sample (flags are in-bag only).
            if drop_wrong_side_pathogenic:
                drop_wrong_side_pathogenic_fragments(
                    pr, point_values, benign_center, flipped, support_scores=pathogenic_side_support_scores,
                )
            # Step 5c: two-sided benign rule (as in-bag)
            if two_sided_benign:
                drop_two_sided_benign_evidence(pr, point_values, benign_center, flipped, vsr)
            # Step 6: enforce monotonicity (first pass)
            enforce_monotonicity_point_ranges(pr, point_values, vsr, flipped, liberal)

            # Step 6b: order + swap guard before extension (as in-bag)
            if order_swap:
                order_swap_guard(pr, point_values, flipped)

            # Step 7: extend to xlims
            extend_points_to_xlims(pr, point_values, vsr, flipped, inf=True)

            # Step 8: enforce monotonicity (second pass)
            enforce_monotonicity_point_ranges(pr, point_values, vsr, flipped, liberal)
        # else: no postprocessing at all (matches visualize.py's --no-postprocess branch).

        # Step 9: flatten and assign
        pts = _assign_points(score, pr)
    except Exception as e:
        return variant_idx, {"_fail": f"exception: {type(e).__name__}: {str(e)[:200]}"}

    out = {
        "points": pts,
        "n_oob": len(oob_indices),
        "n_oob_valid": n_valid,
        "oob_prior": prior,
        "score": float(score),
    }
    if dual:
        out["oob_prior_pathogenic"] = prior_p
    return variant_idx, out


def _compute_oob_evidence(
    scoreset,
    calibration: Dict,
    dataset_splits: Dict[int, Dict],
    config: PipelineConfig,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Dict]:
    """Run OOB evidence computation for all variants that have enough OOB samples."""

    def log(msg):
        (logger.info if logger else _MODULE_LOGGER.debug)(msg)

    priors = np.asarray(calibration["priors"])
    log_fp = np.asarray(calibration["log_fp"])
    log_fb = np.asarray(calibration["log_fb"])
    # Pathomechanism calibrations (two-LR/two-prior): OOB pathogenic evidence from the
    # unmixed curve at P(Y=1,M=1), as in-bag. Absent/None otherwise -> single-prior path.
    priors_pathogenic = calibration.get("priors_pathogenic", None)
    log_lr_pathogenic = calibration.get("log_lr_pathogenic", None)
    if priors_pathogenic is None or log_lr_pathogenic is None:
        priors_pathogenic = log_lr_pathogenic = None
    else:
        priors_pathogenic = np.asarray(priors_pathogenic, dtype=float)
        log_lr_pathogenic = np.asarray(log_lr_pathogenic, dtype=float)
        if len(priors_pathogenic) != len(priors) or log_lr_pathogenic.shape != log_fp.shape:
            raise ValueError(
                f"pathomechanism OOB: priors_pathogenic {priors_pathogenic.shape} / log_lr_pathogenic "
                f"{log_lr_pathogenic.shape} not aligned with priors {priors.shape} / log_fp {log_fp.shape}")
        log(f"  OOB pathomechanism scheme: pathogenic side from log_lr_pathogenic at P(Y=1,M=1)")
    score_range = np.asarray(calibration["score_range"])
    flipped = calibration.get("scoreset_flipped", False)
    # Dataset-level bidirectional-postprocessing decision from the global
    # in-bag fit (visualize.py's process_component_fits). Deliberately absent
    # from on-disk *_calibration.json (not in calibration_compact's whitelist
    # in pipeline/utils.py:save_results), so any calibration dict reconstructed
    # purely from disk JSON falls back to "no override" here.
    force_no_postprocess = calibration.get("force_no_postprocess", False)
    benign_center = calibration.get("benign_center", None)
    # Same population-sample reference + cutoff the in-bag fit used for
    # prune_small_benign_blocks (also in-memory only; absent -> no pruning).
    benign_island_reference_scores = calibration.get("benign_island_reference_scores", None)
    if benign_island_reference_scores is not None:
        benign_island_reference_scores = np.asarray(benign_island_reference_scores, dtype=float)
    benign_island_min_frac = calibration.get("benign_island_min_frac", 0.0) or 0.0
    # Plain-path pathogenic side rule: on only if the in-bag fit applied it
    # (in-memory key; absent for calibrations reconstructed from disk JSON).
    drop_wrong_side = bool(calibration.get("drop_wrong_side_pathogenic", False))
    # Order + swap guard: on only if the in-bag fit applied it (absent -> off, as for the side rule).
    order_swap = bool(calibration.get("order_swap_guard", False))
    # Two-sided benign rule: on only if the in-bag fit applied it (absent -> off).
    two_sided_benign = bool(calibration.get("drop_two_sided_benign", False))
    side_support = calibration.get("pathogenic_side_support_scores", None)
    if side_support is not None:
        side_support = np.asarray(side_support, dtype=float)
    valid_seeds = np.asarray(calibration["valid_bootstrap_seeds"])
    prior_degenerate = calibration.get("prior_degenerate", None)
    if prior_degenerate is not None:
        prior_degenerate = np.asarray(prior_degenerate, dtype=bool)
        if len(prior_degenerate) != len(priors):
            prior_degenerate = None

    oob_map = _build_oob_mapping(scoreset, dataset_splits, valid_seeds)
    log(f"  OOB mapping built: {len(oob_map)} variants have OOB data")

    liberal = config.liberal_monotonicity
    postprocess = getattr(config, "postprocess_point_ranges", True)
    n_cores = config.n_jobs if config.n_jobs > 0 else (os.cpu_count() or 1)

    oob_acmg_mapping_method = getattr(config, "acmg_mapping_method", "tavtigian")
    raw = Parallel(n_jobs=min(len(oob_map), n_cores), verbose=5)(
        delayed(_process_variant_oob)(
            vidx, oob_idx, scoreset.scores[vidx],
            priors, log_fp, log_fb, score_range,
            config.point_values, flipped, liberal,
            min_samples=config.oob_min_samples,
            acmg_mapping_method=oob_acmg_mapping_method,
            percentile=getattr(config, "pathogenic_percentile", 5.0),
            benign_percentile=getattr(config, "benign_percentile", None),
            postprocess=postprocess,
            force_no_postprocess=force_no_postprocess,
            benign_center=benign_center,
            benign_island_reference_scores=benign_island_reference_scores,
            benign_island_min_frac=benign_island_min_frac,
            prior_degenerate=prior_degenerate,
            keep_extreme_prior=getattr(config, "keep_extreme_prior_fits", False),
            drop_wrong_side_pathogenic=drop_wrong_side,
            order_swap=order_swap,
            two_sided_benign=two_sided_benign,
            pathogenic_side_support_scores=side_support,
            priors_pathogenic=priors_pathogenic,
            log_lr_pathogenic=log_lr_pathogenic,
        )
        for vidx, oob_idx in oob_map.items()
    )

    # Map filtered index -> variant ID, separating successes from failures
    ids = _get_variant_ids(scoreset)
    out = {}
    fail_reasons = defaultdict(int)

    for vidx, result in raw:
        if result is None:
            fail_reasons["returned_None"] += 1
        elif "_fail" in result:
            reason = result["_fail"].split(" (")[0].split(":")[0]
            fail_reasons[reason] += 1
        else:
            vid = ids[vidx] if vidx < len(ids) else f"variant_{vidx}"
            out[vid] = result

    log(f"  OOB evidence computed for {len(out)}/{len(oob_map)} variants")
    if fail_reasons:
        log(f"  OOB failure breakdown:")
        for reason, count in sorted(fail_reasons.items(), key=lambda x: -x[1]):
            log(f"    {reason}: {count}")

        examples = [(vidx, r) for vidx, r in raw if r is not None and "_fail" in r][:5]
        if examples:
            log(f"  Example failures:")
            for vidx, r in examples:
                n_oob = len(oob_map.get(vidx, []))
                log(f"    variant {vidx} (score={scoreset.scores[vidx]:.4f}, "
                    f"n_oob_boots={n_oob}): {r['_fail']}")

    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_variant_table(
    scoreset,
    calibration: Dict,
    config: PipelineConfig,
    dataset_splits: Optional[Dict[int, Dict]] = None,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Build a per-variant evidence table.

    Always includes ``standard_points`` (from global calibration).
    When ``config.compute_oob`` is True and *dataset_splits* is provided,
    also includes ``oob_points``, ``oob_n_boots``, and ``oob_prior``.

    Returns
    -------
    pd.DataFrame
    """

    def log(msg):
        (logger.info if logger else _MODULE_LOGGER.debug)(msg)

    # --- standard assignment (always) ---
    acmg_mapping_method = calibration.get(
        "acmg_mapping_method",
        getattr(config, "acmg_mapping_method", "tavtigian"),
    )
    if acmg_mapping_method == "acmg_bayes":
        df = _build_continuous_table(scoreset, calibration, config)
    else:
        df = _build_standard_table(
            scoreset, calibration,
            getattr(config, "pathogenic_percentile", 5.0),
            getattr(config, "benign_percentile", None),
        )
    log(f"  Standard evidence assigned to {len(df)} variants "
        f"(acmg_mapping_method={acmg_mapping_method})")

    # --- OOB assignment (optional) ---
    if config.compute_oob and acmg_mapping_method == "acmg_bayes":
        log("  Note: OOB evidence not supported for acmg_bayes acmg_mapping_method; skipping")
    elif config.compute_oob:
        # Both of these were warn-and-skip, which produced a table with no
        # oob_points column on a successful exit -- downstream consumers
        # (analysis/discovery.py, the evidence tables) cannot tell that apart
        # from a deliberately in-bag run, so a missing splits pickle or a
        # calibration from an older schema silently became "no OOB evidence
        # exists for this dataset". compute_oob=True is an explicit request;
        # if it cannot be honored, that is a failure.
        if dataset_splits is None:
            raise ValueError(
                "config.compute_oob is True but no dataset_splits were provided. "
                "OOB evidence requires per-bootstrap train/val membership; pass "
                "the splits for this dataset (run_igvf_batch.py --splits-file, or "
                "run_pipeline.py's _recover_splits_from_seeds) or set "
                "compute_oob=False."
            )
        if "valid_bootstrap_seeds" not in calibration:
            raise ValueError(
                "config.compute_oob is True but the calibration has no "
                "'valid_bootstrap_seeds' key, so OOB bootstrap indices cannot be "
                "resolved. Recompute the calibration, or set compute_oob=False."
            )
        else:
            _validate_splits_against_scoreset(scoreset, dataset_splits, config)
            log("  Computing OOB evidence...")
            oob = _compute_oob_evidence(
                scoreset, calibration, dataset_splits, config, logger,
            )
            if oob:
                oob_df = pd.DataFrame([
                    {"variant_id": vid, "oob_points": r["points"],
                     "oob_n_boots": r["n_oob_valid"], "oob_prior": r["oob_prior"]}
                    for vid, r in oob.items()
                ])
                df = df.merge(oob_df, on="variant_id", how="left")
            else:
                df["oob_points"] = np.nan
                df["oob_n_boots"] = 0
                df["oob_prior"] = np.nan

            n_oob = df["oob_points"].notna().sum()
            log(f"  OOB evidence assigned to {n_oob}/{len(df)} variants")

            # Quick concordance summary
            both = df.dropna(subset=["oob_points"])
            if len(both) > 0:
                agree = (both["standard_points"] == both["oob_points"]).sum()
                log(f"  Standard/OOB agreement: {agree}/{len(both)} "
                    f"({100*agree/len(both):.1f}%)")

    return df

"""
Path constants for mv_analysis. All *_UV_CALIB_DIR / *_UV_CALIB constants
below point to existing UNIVARIATE (UV) ExCALIBR calibration outputs on
disk -- this is the ground-truth UV data mv_analysis compares its
multivariate (MV) results against. None of these are MV data; MV fits/
results live under jobs_all_1000b_8f/ and its aggregated
bootstrap_results.json.gz (see hpc/aggregate_results.py), passed in
separately via --results-json.

Every constant can be overridden with a matching MV_* environment variable,
same convention as analysis/config.py, but this module intentionally does
not import from analysis/ -- the UV analysis package was only a structural
reference, not a shared dependency.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    return os.environ.get(name, default)


# TP53 + the 19 "integrated" genes (BRCA1, BRCA2, MSH2, PTEN, ASPA, etc.)
# ingested from the shared multi-assay dataframe -- one dir per dataset,
# files named "<name>_<n_c>_<benign_method>_variants.csv".
EXC_PP_CLINVAR2025_UV_CALIB = _env(
    "MV_EXC_PP_UV_CALIB", "/data/ross/assay_calibration/exc_pp_clinvar2025_calib")

# The 17 LABEL-seq pathway genes -- one dir per (gene, assay, treatment),
# files named "<name>_3c_variants.csv".
LABELSEQ_UV_CALIB_DIR = _env(
    "MV_LABELSEQ_UV_CALIB", "/data/ross/assay_calibration/labelseq_uv_calib")

# Computational-predictor-only UV calibrations -- one dir per
# (predictor, gene), files named "<PREDICTOR>_<GENE>_3c_variants.csv".
PREDICTOR_UV_CALIB_DIR = _env(
    "MV_PREDICTOR_UV_CALIB",
    "/data/ross/assay_calibration/predictor_calibrations/predictor_calibration_output")

# Independent (univariate) predictor evidence used as the baseline throughout:
# "chen" = Chen et al. gene-specific thresholds applied to our raw scores
# (uv_sources.load_chen_predictor_uv_points); "excalibr" = our own ExCALIBR fits
# under PREDICTOR_UV_CALIB_DIR (kept for the baseline comparison).
PREDICTOR_UV_SOURCE = _env("MV_PREDICTOR_UV_SOURCE", "chen")
CHEN_PREDICTOR_THRESHOLDS = {
    "REVEL": "/data/ross/assay_calibration/predictor_calibrations/REVEL_gene_specific_calibration.csv",
    "MP2": "/data/ross/assay_calibration/predictor_calibrations/MP2_gene_specific_calibrations.csv",
    "AM": "/data/ross/assay_calibration/predictor_calibrations/AM_gene_specific_calibrations.csv",
}
# Thresholds missing from the CSVs above but published in Chen et al.'s
# Supplementary Figure 3 (REVEL JAG1/SCN5A), read from the figure.
CHEN_PREDICTOR_THRESHOLDS_SUPPLEMENT = os.path.join(_ROOT, "mv_analysis", "data", "chen_predictor_thresholds_supplement.csv")
# Per-variant Chen evidence table; used only for its domain-aggregate points
# where Chen published no gene-specific calibration (MutPred2 F9).
CHEN_PREDICTOR_TABLE = _env(
    "MV_CHEN_PREDICTOR_TABLE",
    "/data/ross/assay_calibration/exc_pp_clinvar2025_calib/tables/predictor_only_evidence.csv.gz")

# CARD11 lof/gof UV calibrations, range-based CSV format (different from
# the point-per-row format used by the three sources above).
CARD11_UV_CALIB_DIR = _env(
    "MV_CARD11_UV_CALIB", "/data/ross/assay_calibration/CARD11/results_data101326/calibration_results")

# Univariate ExCALIBR calibrations (3 components, 1,000 bootstraps, B/LB as
# the benign reference) for the TP53 readouts the integrated calibrations lack,
# fitted on the joint model's own scores and samples
# (<dir>/<dataset>/<dataset>_3c_benign_calibration.json). KawOligo is
# categorical: its levels take the points of the categorical calibration
# below; the ExCALIBR run on the earlier jittered encoding (tp53.KAWOLIGO_MAP
# plus noise) is the fallback, scored at each level's jitter-free value
# (uv_sources._tp53_extra_uv_rows).
TP53_EXTRA_UV_CALIB_DIR = _env(
    "MV_TP53_EXTRA_UV_CALIB", "/data/ross/assay_calibration/exc_tp53_missing_uv_3c_102726/calibration")
TP53_EXTRA_UV_DIMS = {"Kotler_RFS": "TP53_Kotler_RFS", "DN_score": "TP53_DN_score", "log_TempSens": "TP53_TempSens",
                      "KawOligo": "TP53_KawOligo"}
# TP53's readouts calibrated in the standard pipeline: calibration dataset ->
# its column in TP53_ANNOTATED_VARIANTS_PATH (the joint model's input), to
# which the calibration is applied directly (uv_sources.load_tp53_uv_points)
TP53_UV_COLUMNS = {
    **{f"TP53_Kato_2003_{r}_clinvar_2018": r for r in ("WAF1nWT", "MDM2nWT", "BAXnWT", "h1433snWT", "AIP1nWT",
                                                      "GADD45nWT", "NOXAnWT", "P53R2nWT")},
    "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018": "Giac_WT_Nut",
    "TP53_Giacomelli_2018_p53null_Nutlin3_clinvar_2018": "Giac_NULL_Nut",
    "TP53_Giacomelli_2018_p53null_etoposide_clinvar_2018": "Giac_Etop",
    "TP53_Funk_2025_clinvar_2018": "Funk_RFS",
}
# categorical readouts' independent calibration: mv_analysis/categorical_uv.py's
# design (frequency / shrunk / ordinal), read from <dataset>_categorical/ in
# TP53_EXTRA_UV_CALIB_DIR; empty falls back to the jittered continuous fit
TP53_CATEGORICAL_UV_DESIGN = _env("MV_TP53_CATEGORICAL_UV_DESIGN", "shrunk")

# TSC2 (Biar et al. 2026) VAMP-seq / immune SGE / cliPE UV calibrations, the
# same range-based CSV format as CARD11's (tsc2_calibrations.csv, written by
# TSC2_Biar/run_uv.sh finalize).
TSC2_UV_CALIB_DIR = _env(
    "MV_TSC2_UV_CALIB", "/data/ross/assay_calibration/TSC2/results_data102726/calibration_results")

# Raw per-predictor input CSVs (protein_variant, score, sample_assignments)
# used both to build the predictor-mv MultiScoreset (multivariate_data/
# predictors.py) and, here, to bridge predictor UV calibration outputs'
# positional "variant_N" ids back to protein_variant strings -- verified
# empirically (see uv_sources.py) that the UV pipeline consumed the exact
# same filtered per-predictor CSVs in the same row order, so this positional
# bridge is safe.
PREDICTOR_RAW_DATA_DIR = _env(
    "MV_PREDICTOR_RAW_DATA", "/data/ross/assay_calibration/predictor_calibrations/single_gene_calibration_data")

# Real UV calibration data (activation/pemr/futr assays, fit on log-transformed
# scores -- hence "logscores"), confirmed present on disk and wired up via
# uv_sources.load_fgfr_uv_points (verified: reproduces the exact same
# standard_points distribution as the calibration's own exported variants.csv
# for all 3 assays, all 1462 FGFR ms variants bridged).
# 1,000 bootstrap iterations x 100 fits per component count (FGFR_Tangermann/run_uv.sh); the earlier
# 20-iteration calibration is /data/ross/assay_calibration/FGFR/uv_calib_logscores
FGFR_UV_CALIB_DIR = "/data/ross/assay_calibration/FGFR/uv_1000b_103026/calibration"

# Canonical n_c/benign_method per dataset for the exc_pp_clinvar2025_calib
# source (same file the UV/analysis/ package uses to pick "the" calibration
# for a dataset -- see analysis/config.py's DATASET_CONFIGS).
DATASET_CONFIGS_PATH = _env(
    "MV_DATASET_CONFIGS", os.path.join(_ROOT, "src/igvf_configs/dataset_configs_aug_2026.json"))

# Raw TP53 source table used to bridge exc_pp UV variant_ids (nucleotide-level
# hgvs_c) onto TP53's own BasicMultiScoreset ids (protein short-form, e.g.
# "R175H", stored in the "Variant" column) -- see uv_sources.py's
# tp53_bridge_source().
TP53_ANNOTATED_VARIANTS_PATH = _env(
    "MV_TP53_ANNOTATED_VARIANTS", "/data/ross/assay_calibration/TP53/tp53_annotated_variants.csv")

# Shared multi-assay dataframe used both to build the "combined"
# (predictor+functional) gene-set's functional dimensions (see
# multivariate_data/combined.py) and, here, to bridge exc_pp UV variant_ids
# onto whichever variant-identity strategy those genes' Scoresets use.
INTEGRATED_VARIANT_EFFECT_DATASET_PATH = _env(
    "MV_INTEGRATED_DATAFRAME",
    "/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz")

# Genes ingested via the LABEL-seq pathway loader.
LABELSEQ_GENES = (
    "araf", "braf", "craf", "egfr", "erbb2", "grb2", "kras", "ksr1", "ksr2",
    "mek1", "mek2", "met", "mras", "ret", "shp2", "sos1", "sos2",
)

# FGFR paralogs.
FGFR_GENES = ("FGFR1", "FGFR2", "FGFR3", "FGFR4")


# ---------------------------------------------------------------------------
# MV results/provenance registry
# ---------------------------------------------------------------------------
# Every ad hoc script this session hardcoded its own copy of: which results
# JSON, which dataset-key naming convention ({gene}_labelseq_mv vs {GENE}_mv
# vs {GENE}_mv_clinvar_2018 for the GENES_2018 special case vs TP53_tp53_mv
# for the dedicated TP53 gene-set), which MultiScoreset builder. This is the
# single place that knowledge should live instead.

# Canonical (production) results -- v3 confirmed as the current/correct one
# (v2 exists on disk too but is superseded/unused).
#
# NOTE: these predate the Sept 2026 EM fixes (completed-data M-step, Gamma
# ridge, corrected Delta cap, q=1/q=2 alignment) and were moved under
# multivariate/pre_092026_em_fixes/ when the refit landed. They are kept
# wired up so existing registry-driven analyses still resolve, but any
# comparison against post-fix fits must account for the fitter differences.
CANONICAL_RESULTS_JSON = _env(
    "MV_CANONICAL_RESULTS",
    "/data/ross/assay_calibration/multivariate/pre_092026_em_fixes/"
    "jobs_all_1000b_8f_v2/bootstrap_results_v3.json.gz")

# Experimental staged-init all_assayed results (mv_analysis/
# experimental_staged_fit.py) -- NOT wired into hpc/prepare.py's production
# path yet (see the cockpit plan's item 2). Only labelseq/integrated support
# all_assayed at all: predictor/combined/card11/tp53 retain no unlabeled bulk
# at ingestion, confirmed this session.
EXPERIMENTAL_STAGED_FIT_DIR = _env(
    "MV_EXPERIMENTAL_STAGED_FIT_DIR",
    "/data/ross/assay_calibration/multivariate/pre_092026_em_fixes/experimental_staged_fit")

GENE_SETS_SUPPORTING_ALL_ASSAYED = ("labelseq", "integrated")

# ---------------------------------------------------------------------------
# Paper-analysis notebook (mv_analysis/analyze_mv_pipeline_output.py) config
# ---------------------------------------------------------------------------
# Named by ROLE ("the fits backing the current paper draft"), not by run
# name -- a future refit is a one-line path update here, not a rename of
# every downstream reference. This is the post-Sept-2026-EM-fixes run
# (backtracking removed from cfusn/fit.py, raise_on_error default flipped,
# staged-init restart diversity fixed, Gamma ridge/Delta cap corrections --
# see git history), superseding CANONICAL_RESULTS_JSON above for anything
# actually going into the manuscript.
PAPER_FITS_DIR = _env(
    "MV_PAPER_FITS_DIR", "/data/ross/assay_calibration/multivariate/jobs_all_100b_3f_092026")

# Aggregation output (hpc/aggregate_results.py {PAPER_FITS_DIR}) -- the
# paper notebook's stage 0 generates this if it doesn't exist yet.
PAPER_RESULTS_JSON = _env("MV_PAPER_RESULTS_JSON", f"{PAPER_FITS_DIR}/bootstrap_results.json.gz")

# A paper fit root merged from per-dataset picks (mv_analysis/paper_models.py merge)
# carries paper_models.json: one model per data set (family, K, extra sample,
# source condition). It replaces FIXED_MV_CONFIGS and the max-MCC choice, sets
# each staged data set's all_assayed extra sample, and keeps P-KNN / out-of-bag
# outputs inside the root so they cannot be reused across fit roots.
from mv_analysis.paper_models import load_merged_models as _load_merged_models  # noqa: E402
PAPER_MODELS = _load_merged_models(PAPER_FITS_DIR)

# Pattern-specific sample weights for partially measured variants (Ross
# 2026-12-08): the paper scores with support0.1_loo_train, i.e. each bootstrap
# fit re-estimates a sample's weights for an observation pattern from its own
# training rows when < 10% of them are measured on the pattern, scoring each
# row with weights estimated without it (mv_analysis/pattern_weights.py, sim:
# analysis/bootstrap_design_sim/pattern_weight_sim.py). The paper pipeline sets
# MV_PATTERN_WEIGHT_MODE=PAPER_PATTERN_WEIGHT_MODE for every stage; unset
# (or "global") keeps production's one weight vector per sample. Expanded here
# into the MV_MARGINAL_WEIGHT_* knobs before any worker pool starts, since the
# bootstrap workers read them from the environment.
PAPER_PATTERN_WEIGHT_MODE = "support0.1_loo_train"

# Control-free zeroing (support_zeroing.py, rule eff1ben_pside; adopted for
# LABEL-seq by Ross 2026-12-14, shared by ExCALIBR-MV): benign evidence where a
# fit expects < 1 control from the benign reference, and pathogenic evidence
# where it expects < 1 P/LP control and the variant is not beyond the benign
# reference's range on an abnormal side, set to 0 after the points are assigned.
# The benign reference (B/LB, synonymous or both, by benign_method) is used for
# both support and beyond (Ross 2026-12-14, 2026-12-16). In-sample points use
# in-sample support; out-of-bag points use each row's out-of-bag support (Ross
# 2026-12-16). The paper pipeline sets MV_SUPPORT_ZEROING from
# PAPER_SUPPORT_ZEROING for every stage (read by MVCalibrationAnalysis.run and
# production_oob). On by default since Ross's OK on 2026-12-16 (impact check:
# /data/ross/assay_calibration/multivariate/support_zero_check_121426).
PAPER_SUPPORT_ZEROING = True
SUPPORT_ZEROING = _env("MV_SUPPORT_ZEROING", "0") == "1"
PATTERN_WEIGHT_MODE = _env("MV_PATTERN_WEIGHT_MODE", "global")
if PATTERN_WEIGHT_MODE != "global":
    from mv_analysis.pattern_weights import MODES as _PW_MODES  # noqa: E402
    os.environ.update(_PW_MODES[PATTERN_WEIGHT_MODE])
    os.environ.setdefault("MV_TRAIN_ROWS_PROVIDER", "mv_analysis.pattern_weights:provide_train_rows")

# A run whose predictor readouts were fit on transformed scores (hpc/prepare.py
# --predictor-transform) carries a predictor_transform.txt marker: rebuild the
# scores on that same scale, or every predictor LR would be evaluated off-scale.
# An explicit $MV_PREDICTOR_TRANSFORM still wins.
_PTX_MARKER = os.path.join(PAPER_FITS_DIR, "predictor_transform.txt")
if "MV_PREDICTOR_TRANSFORM" not in os.environ and os.path.exists(_PTX_MARKER):
    with open(_PTX_MARKER) as _f:
        os.environ["MV_PREDICTOR_TRANSFORM"] = _f.read().strip()

# A run whose combined models were fit on the intersection population
# (hpc/prepare.py --combined-population intersection) carries a
# combined_population.txt marker; combined multiscoresets must then be rebuilt
# on the same rows, or the stored fits' row shapes would not match.
# $MV_COMBINED_POPULATION (union|intersection) wins.
COMBINED_POPULATION = os.environ.get("MV_COMBINED_POPULATION", "")
if not COMBINED_POPULATION:
    for _d in (PAPER_FITS_DIR, os.path.dirname(PAPER_FITS_DIR.rstrip("/"))):
        _m = os.path.join(_d, "combined_population.txt")
        if os.path.exists(_m):
            with open(_m) as _f:
                COMBINED_POPULATION = _f.read().strip()
            break
COMBINED_POPULATION = COMBINED_POPULATION or "union"

# A run built with hpc/prepare.py --no-predictor-label-copies carries a
# predictor_label_copies.txt marker ("false"): combined multiscoresets are then
# rebuilt with one row per variant (no __predictor_dup rows). Default True
# (the paper's union fits); $MV_PREDICTOR_LABEL_COPIES (true|false) wins.
_PLC = os.environ.get("MV_PREDICTOR_LABEL_COPIES", "")
if not _PLC:
    for _d in (PAPER_FITS_DIR, os.path.dirname(PAPER_FITS_DIR.rstrip("/"))):
        _m = os.path.join(_d, "predictor_label_copies.txt")
        if os.path.exists(_m):
            with open(_m) as _f:
                _PLC = _f.read().strip()
            break
if _PLC.lower() not in ("", "true", "false"):
    raise ValueError(f"MV_PREDICTOR_LABEL_COPIES must be true or false, not {_PLC!r}")
PREDICTOR_LABEL_COPIES = _PLC.lower() != "false"
def _marker(name):
    for _d in (PAPER_FITS_DIR, os.path.dirname(PAPER_FITS_DIR.rstrip("/"))):
        _m = os.path.join(_d, name)
        if os.path.exists(_m):
            with open(_m) as _f:
                return _f.read().strip()
    return None


# Runs prepared from 2026-11-19 on carry row_builder.txt ("v2": rows.py's
# combined rows, averaged merged functional rows) and clinvar_release.txt
# ("2025"); both are exported so the builders in src/ rebuild the same rows
# and labels. A fits directory WITHOUT these markers predates them: it was
# built with the legacy rows and ClinVar 2026 labels, so it is re-scored that
# way (legacy reproduction only -- every new run is 2025/v2). $MV_ROW_BUILDER
# and $MV_CLINVAR_DEFAULT_RELEASE win.
ROW_BUILDER = os.environ.get("MV_ROW_BUILDER") or _marker("row_builder.txt") or "legacy"
CLINVAR_DEFAULT_RELEASE = (os.environ.get("MV_CLINVAR_DEFAULT_RELEASE") or _marker("clinvar_release.txt")
                           or "2026")
if ROW_BUILDER not in ("v2", "legacy"):
    raise ValueError(f"MV_ROW_BUILDER must be v2 or legacy, not {ROW_BUILDER!r}")
os.environ["MV_ROW_BUILDER"] = ROW_BUILDER
os.environ["MV_CLINVAR_DEFAULT_RELEASE"] = CLINVAR_DEFAULT_RELEASE
# Consequence-stratified runs (hpc/prepare.py --strata) carry strata.txt and a
# strata/ directory of per-dataset layouts; scoring composes the stratum
# weights into the arm's composite samples (gene_set_analysis.stratify_for_scoring).
STRATA = (os.environ.get("MV_STRATA") or _marker("strata.txt") or "false").lower() == "true"
os.environ["MV_STRATA"] = "true" if STRATA else "false"
if STRATA and "MV_STRATA_DIR" not in os.environ:
    for _d in (PAPER_FITS_DIR, os.path.dirname(PAPER_FITS_DIR.rstrip("/"))):
        if os.path.isdir(os.path.join(_d, "strata")):
            os.environ["MV_STRATA_DIR"] = os.path.join(_d, "strata")
            break
# Univariate baselines with the run's ClinVar release: 2025 runs use the 2025
# refits (2026-11-20, same settings as before), legacy runs the earlier ones.
# $MV_TSC2_UV_CALIB / $MV_FGFR_UV_CALIB win.
if CLINVAR_DEFAULT_RELEASE == "2025":
    if "MV_TSC2_UV_CALIB" not in os.environ:
        TSC2_UV_CALIB_DIR = "/data/ross/assay_calibration/TSC2/results_clinvar2025_111926/calibration_results"
    FGFR_UV_CALIB_DIR = os.environ.get(
        "MV_FGFR_UV_CALIB", "/data/ross/assay_calibration/FGFR/uv_1000b_clinvar2025_111926/calibration")
else:
    FGFR_UV_CALIB_DIR = os.environ.get("MV_FGFR_UV_CALIB", FGFR_UV_CALIB_DIR)
if CLINVAR_DEFAULT_RELEASE != "2025" or ROW_BUILDER != "v2":
    print(f"[mv_analysis.config] {PAPER_FITS_DIR}: legacy run (rows={ROW_BUILDER}, "
          f"ClinVar default release {CLINVAR_DEFAULT_RELEASE}); re-scoring it as it was fit.")

if COMBINED_POPULATION not in ("union", "intersection"):
    raise ValueError(f"MV_COMBINED_POPULATION must be union or intersection, not {COMBINED_POPULATION!r}")

# Run-specific figure output, NOT the paper repo's Figures/mv/ -- matches
# the tp53_pca10_run/figures precedent; copying into the paper repo is a
# separate, deliberate step the user does themselves.
#
# Gene sets held back from the paper (2026-10-27: LABEL-seq and CARD11, for a
# later revision). Every paper output filters on this; with exclusions the
# outputs go to their own figures dir, leaving the full-panel version in
# figures/. Reincorporate with MV_PAPER_EXCLUDE_GENE_SETS="".
PAPER_EXCLUDED_GENE_SETS = tuple(
    s.strip() for s in _env("MV_PAPER_EXCLUDE_GENE_SETS", "labelseq,card11").split(",") if s.strip())
PAPER_FIGURES_DIR = _env(
    "MV_PAPER_FIGURES_DIR",
    f"{PAPER_FITS_DIR}/figures_excl_{'_'.join(PAPER_EXCLUDED_GENE_SETS)}" if PAPER_EXCLUDED_GENE_SETS
    else f"{PAPER_FITS_DIR}/figures")


def paper_includes(gene_set_or_key):
    """False for a gene set held back from the paper; accepts a gene-set name
    or a "{gene_set}__{gene}[__cN]" key."""
    return str(gene_set_or_key).split("__")[0] not in PAPER_EXCLUDED_GENE_SETS

# Categorized subdirectories under PAPER_FIGURES_DIR -- every save-path call
# site should build off these rather than hardcoding "{PAPER_FIGURES_DIR}/foo"
# directly, so the directory stays organized by figure/data TYPE (not a flat
# dump) as new outputs get added. See the figures-directory restructure plan
# for the full rationale/mapping of pre-existing files into this scheme.
PAPER_FUNCTIONAL_DIR = f"{PAPER_FIGURES_DIR}/functional"
PAPER_PREDICTOR_DIR = f"{PAPER_FIGURES_DIR}/predictor"
PAPER_COMBINED_DIR = f"{PAPER_FIGURES_DIR}/combined"
PAPER_POOLED_DIR = f"{PAPER_FIGURES_DIR}/pooled"
PAPER_ACCURACY_DIR = f"{PAPER_FIGURES_DIR}/accuracy"
PAPER_CONFUSIONS_DIR = f"{PAPER_FIGURES_DIR}/confusions"
PAPER_VUS_RECLASSIFICATION_DIR = f"{PAPER_FIGURES_DIR}/vus_reclassification"
PAPER_BRNICH_COMPARISON_DIR = f"{PAPER_FIGURES_DIR}/brnich_comparison"
PAPER_PER_GENE_DIR = f"{PAPER_FIGURES_DIR}/per_gene"
PAPER_TP53_RPV_DIR = f"{PAPER_FIGURES_DIR}/tp53_rpv"
PAPER_RET_EVIDENCE_DIR = f"{PAPER_FIGURES_DIR}/ret_evidence"
PAPER_CARD11_PHENOTYPE_DIR = f"{PAPER_FIGURES_DIR}/card11_phenotype"
PAPER_CARTOONS_DIR = f"{PAPER_FIGURES_DIR}/cartoons"
PAPER_CORRELATION_DIR = f"{PAPER_FIGURES_DIR}/correlation"
PAPER_CACHE_DIR = f"{PAPER_FIGURES_DIR}/.cache"
PAPER_PKNN_DIR = f"{PAPER_FIGURES_DIR}/pknn"
PAPER_PRODUCTION_OOB_DIR = f"{PAPER_FIGURES_DIR}/production_oob"
PAPER_STRENGTH_DIR = f"{PAPER_FIGURES_DIR}/strength"
# P-KNN comparison-method runs (comparison_methods/pknn_runs.py) and the
# production-scored out-of-bag evaluation (production_oob.py, under
# PKNN_DIR/production_oob): per-dataset inputs and out-of-sample results.
PKNN_DIR = _env("MV_PKNN_DIR", f"{PAPER_FITS_DIR}/pknn" if PAPER_MODELS
                else "/data/ross/assay_calibration/multivariate/pknn_101626")

# The manuscript source tree (main_102826.tex / ExCALIBR_MV_supp.tex). The
# paper notebook's "manuscript" section writes Figures/generated/macros.tex
# here and copies every figure the .tex includes from PAPER_FIGURES_DIR into
# Figures/generated/, mirroring analysis/analyze_pipeline_output.py's
# MANUSCRIPT_FIGURE_DIR for the univariate paper.
# Since 2026-12-05 the manuscript lives in the four-paper hub (local only);
# ExCALIBR-MV_latex_092026/ (main_102826.tex) is the archived conference tree.
MANUSCRIPT_DIR = _env("MV_MANUSCRIPT_DIR", os.path.join(
    _ROOT, "four_paper_planning", "03_ExCALIBR-MV_nolabelseq_or_phenotype"))
MANUSCRIPT_MAIN_TEX = os.path.join(
    MANUSCRIPT_DIR, "main_102826.tex" if MANUSCRIPT_DIR.rstrip("/").endswith("ExCALIBR-MV_latex_092026")
    else "ExCALIBR_MV.tex")  # the canonical main text
MANUSCRIPT_SUPP_TEX = os.path.join(MANUSCRIPT_DIR, "ExCALIBR_MV_supp.tex")
MANUSCRIPT_FIGURE_DIR = os.path.join(MANUSCRIPT_DIR, "Figures")
MANUSCRIPT_GENERATED_DIR = os.path.join(MANUSCRIPT_FIGURE_DIR, "generated")

# The three computational predictors calibrated together for the "predictor"
# and "combined" gene-sets (see src/assay_calibration/multivariate_data/
# predictors.py) -- named here once for the per-individual-predictor
# comparison (mv_analysis/report.py's individual_predictor_comparison).
PREDICTOR_NAMES = ("REVEL", "AlphaMissense", "MutPred2")


# Per-(gene, gene_set) component counts fixed by author decision instead of
# chosen by MCC. Every MV config selector (mv_cockpit.pick_best_canonical_config,
# select_canonical_mv_rows below and its callers) honours this one map.
FIXED_MV_CONFIGS = {("TP53", "tp53"): "4c_unc"}  # TP53: 4 components throughout (2026-10-07)


def tp53_config():
    """TP53 functional config for the paper: the picked model of a picks-merged
    root, else the fixed four components (author decision, 2026-10-07)."""
    if PAPER_MODELS:
        from mv_analysis.paper_models import config_for
        cfg = config_for(PAPER_MODELS, "TP53", "tp53")
        if cfg:
            return cfg
    return FIXED_MV_CONFIGS[("TP53", "tp53")]


def fixed_mv_config(gene, gene_set):
    # a picks-merged root holds only the chosen config of each data set
    if PAPER_MODELS:
        return None
    return FIXED_MV_CONFIGS.get((str(gene).upper(), gene_set))


def select_canonical_mv_rows(t):
    """One MV row per (gene, gene_set, cluster) from a results table already
    filtered to MV rows at one threshold: the highest-MCC config (ties: more
    determinate calls), or the fixed config from FIXED_MV_CONFIGS."""
    if "gene_set" in t.columns:
        fixed = [fixed_mv_config(g, gs) for g, gs in zip(t["gene"], t["gene_set"])]
        keep = [f is None or c == f for f, c in zip(fixed, t["config"] if "config" in t.columns
                                                     else t["method"].str.replace("MV ", "", regex=False))]
        t = t[keep]
    keys = [k for k in ("gene", "gene_set", "cluster") if k in t.columns]
    return t.sort_values(["mcc", "determinate"], ascending=False).groupby(keys, as_index=False).head(1)


def canonical_dataset_name(gene: str, gene_set: str, results_json: str = None) -> str:
    """Resolve the results-JSON top-level key for `gene`'s canonical fit
    under `gene_set`. Reuses the existing, already-correct resolvers instead
    of re-deriving the naming rules here: `gene_set_dataset_label` (regular
    "{gene}_{gene_set}_mv" formula -- labelseq/tp53/card11/combined/fgfr),
    `predictor_dataset_label` ("{gene}_predictors_mv" -- NOTE plural
    "predictors", not the generic formula's "{gene}_predictor_mv", confirmed
    against real results-JSON keys), and `_find_dataset_key` (irregular
    per-gene lookup, needed for the plain-"integrated" gene-set's
    GENES_2018/`_mv_clinvar_2018` special-casing and other exceptions like
    "TP53_tp53_mv" existing alongside "TP53_mv_clinvar_2018"). Deferred
    imports to avoid a circular import with mv_analysis.gene_performance_scatter
    (which imports this module).

    `results_json`, if given, overrides `CANONICAL_RESULTS_JSON` for the
    "integrated" branch's `_find_dataset_key` scan -- e.g. pass
    `PAPER_RESULTS_JSON` to resolve dataset keys against the post-Sept-2026
    fits instead of the pre-fix ones this constant now points to.
    """
    results_json = results_json or CANONICAL_RESULTS_JSON
    if gene_set == "integrated":
        from mv_analysis.gene_performance_scatter import _find_dataset_key
        return _find_dataset_key(results_json, gene.upper())
    if gene_set == "predictor":
        from src.assay_calibration.multivariate_data.predictors import predictor_dataset_label
        return predictor_dataset_label(gene.upper())
    from src.assay_calibration.multivariate_data.common import gene_set_dataset_label
    if gene_set == "fgfr":
        # "FGFR_combined" is already the exact combined-output name (mixed
        # case) -- .upper() would give "FGFR_COMBINED", which doesn't match
        # the real key "FGFR_combined_fgfr_mv" (confirmed via a real
        # KeyError). Use the gene name as given, no case transform.
        gene_key = gene
    else:
        gene_key = gene.lower() if gene_set == "labelseq" else gene.upper()
    return gene_set_dataset_label(gene_key, gene_set)


def _cluster_suffixed_name(dataset_name: str, cluster_idx: int) -> str:
    """Mirrors hpc/prepare.py's `_cluster_suffixed_label` exactly (same
    insertion point -- right before the first "_mv" marker) so a dataset
    name built here always matches what job generation actually wrote.
    cluster_idx==0 (the most-informative cluster) is unsuffixed."""
    if cluster_idx == 0:
        return dataset_name
    marker = "_mv"
    pos = dataset_name.find(marker)
    if pos == -1:
        return f"{dataset_name}_cluster{cluster_idx + 1}"
    return f"{dataset_name[:pos]}_cluster{cluster_idx + 1}{dataset_name[pos:]}"


def list_gene_cluster_variants(gene: str, gene_set: str, results_json: str = None,
                                max_clusters: int = 10) -> "list[str]":
    """[primary_dataset_name, cluster2_name, cluster3_name, ...] -- every
    dataset-name variant actually present in `results_json` for this
    (gene, gene_set), in cluster-informativeness order (see
    Fit._select_all_calibration_clusters / hpc/prepare.py's per-disjoint-
    cluster job generation). For the common single-cluster case this is
    just `[canonical_dataset_name(...)]`; for a gene like BRCA2 under
    --gene-set integrated (8 dims split into a 3-dim and a 4-dim disjoint
    cluster) it also finds "BRCA2_cluster2_mv" if that job has been run and
    aggregated. Stops at the first missing cluster index (no gaps expected
    -- job generation always numbers clusters contiguously from 1).
    """
    results_json = results_json or CANONICAL_RESULTS_JSON
    from mv_analysis.gene_performance_scatter import _load_raw
    raw = _load_raw(results_json)
    primary = canonical_dataset_name(gene, gene_set, results_json=results_json)
    variants = [primary]
    for cluster_idx in range(1, max_clusters):
        candidate = _cluster_suffixed_name(primary, cluster_idx)
        if candidate not in raw:
            break
        variants.append(candidate)
    return variants


def build_ms_for_gene_cluster(gene_set: str, gene: str, cluster_idx: int = 0,
                               min_overlap_rows: int = 30, results_json: str = None):
    """Build `gene`'s MultiScoreset restricted to disjoint assay-dimension
    cluster `cluster_idx` (0 = most informative, matching
    `Fit._select_all_calibration_clusters`'s ranking -- same ranking
    hpc/prepare.py's job generation uses, so cluster_idx N here always
    corresponds to whatever job generation labeled "_clusterN+1_mv").

    No-op (returns the ms unrestricted) when the gene has only one
    qualifying cluster covering all its dims -- the common case, and
    exactly matches what `build_multiscoresets_for_gene_set` already
    returned before per-cluster fitting existed, so single-cluster genes
    are unaffected by this function existing.

    Needed because, once a gene has multiple clusters, EVERY cluster's
    fit (including cluster 0, the "primary"/unsuffixed dataset name) only
    used a SUBSET of the gene's full dimension set -- rebuilding the full,
    unrestricted ms and scoring against a cluster's fit would trip the
    fit-vs-dataset shape guard (`MVCalibrationAnalysis._validate_fit_shape`),
    exactly as it did for BRCA2 before this was understood.
    """
    gene_key = gene.lower() if gene_set == "labelseq" else gene.upper()

    # MV_EXTRA_SAMPLE=all_assayed (opt-in): rebuild with the all-assayed extra
    # sample, as fits made with --extra-sample all_assayed were (5 samples, the
    # unlabelled assayed rows kept), so stored weights and out-of-bag rows match.
    extra = os.environ.get("MV_EXTRA_SAMPLE") or None
    if extra is None and PAPER_MODELS:  # staged picks were fit with the all_assayed sample
        from mv_analysis.paper_models import extra_sample_for
        extra = extra_sample_for(PAPER_MODELS, gene, gene_set, cluster_idx)

    def _build():
        ms_map = build_multiscoresets_for_gene_set(gene_set, genes=[gene], regularization_type=extra)
        ms = ms_map.get(gene_key) or ms_map.get(gene) or next(iter(ms_map.values()))
        if os.environ.get("MV_SIM_SCORES"):  # bootstrap-design simulation: swap in simulated scores
            from analysis.bootstrap_design_sim.real_scenarios import apply_hook_by_match
            ms = apply_hook_by_match(ms)
        return ms

    return restrict_ms_to_stored_fit(_build(), gene, gene_set, cluster_idx=cluster_idx,
                                     results_json=results_json, rebuild=_build,
                                     min_overlap_rows=min_overlap_rows)


def restrict_ms_to_stored_fit(ms, gene: str, gene_set: str, cluster_idx: int = 0,
                              results_json: str = None, rebuild=None, min_overlap_rows: int = 30):
    """See _restrict_ms_to_stored_fit. For a combined ms built on the
    intersection population (COMBINED_POPULATION), the rows are restricted
    again on the selected dimensions, exactly as hpc/prepare.py did per
    cluster, so stored out-of-bag masks index the same rows."""
    ms = _restrict_ms_to_stored_fit(ms, gene, gene_set, cluster_idx, results_json, rebuild, min_overlap_rows)
    if gene_set == "combined" and getattr(ms, "combined_population", None) == "intersection":
        from src.assay_calibration.multivariate_data.combined import restrict_to_both_modalities
        restrict_to_both_modalities(ms)
    return with_fitted_phenotype_samples(ms, gene, gene_set, cluster_idx, results_json)


def with_fitted_phenotype_samples(ms, gene, gene_set, cluster_idx=0, results_json=None):
    """Genes with phenotype-specific groups (phenotype_samples.
    PHENOTYPE_SAMPLE_GROUPS, e.g. RET's MEN2 / Hirschsprung) are fit with
    them as extra samples (hpc/prepare.py). Rebuild them whenever the stored
    fit has those sample rows (older post hoc runs do not), so the data --
    and any bootstrap split regenerated from it -- is the fit's. Pathogenic
    evidence is unaffected: it uses the P/LP sample only."""
    from mv_analysis.phenotype_samples import phenotype_roles, with_phenotype_samples
    roles = phenotype_roles(gene_set, gene)
    if not roles:
        return ms
    n_fit = _stored_fit_n_samples(gene, gene_set, cluster_idx, results_json)
    if n_fit is not None and n_fit > max(roles.values()) and len(ms.sample_assignments[0]) < n_fit:
        ms = with_phenotype_samples(ms, gene_set, gene)
    return ms


def _restrict_ms_to_stored_fit(ms, gene: str, gene_set: str, cluster_idx: int = 0,
                               results_json: str = None, rebuild=None, min_overlap_rows: int = 30):
    """Restrict an already-built MultiScoreset to the dimensions the stored fit
    for `gene`/`cluster_idx` was trained on (see build_ms_for_gene_cluster).
    `rebuild`: zero-argument callable that rebuilds the same data, called
    inside common.allow_derived_datasets() when the stored fit predates the
    derived-dataset exclusion (it has more dimensions than `ms`). Lets callers
    that build their own variant population (e.g. keeping ClinVar VUS) share
    the same dimension matching."""
    import numpy as np
    from src.assay_calibration.fit_utils.fit import Fit
    from src.assay_calibration.multivariate_data.redundancy_collapse import select_dims
    from src.assay_calibration.multivariate_data.combined import combined_calibration_clusters

    def _clusters(ms, obs):
        # combined: the functional panel's clusters, each joined by the
        # predictors -- the same rule hpc/prepare.py generated the fits with
        if obs.ndim != 2 or obs.shape[1] < 2:
            return []
        if gene_set == "combined":
            return combined_calibration_clusters(obs, list(ms.dataset_names), min_overlap_rows=min_overlap_rows)
        return Fit._select_all_calibration_clusters(obs, min_overlap_rows=min_overlap_rows)

    obs = np.asarray(ms.scores, dtype=float)
    clusters = _clusters(ms, obs)

    # Match the dimensions the STORED fit was trained on. Fits record their
    # datasets ("assay_datasets") since per-cluster job generation; older fits
    # (e.g. jobs_all_100b_3f_092026) do not, and were trained under the older
    # largest-by-dimension-count selection -- for BRCA2 that is the 4-dim
    # Sahu_2023 cluster, which the current informativeness ranking puts
    # SECOND, and for KCNH2 a 2-dim subset of 3 connected dims. Scoring the
    # current cluster_idx subset against such a fit trips the fit-vs-dataset
    # shape guard, so pick the candidate subset the fit actually used.
    def _candidates(obs, clusters):
        cands = []
        if cluster_idx < len(clusters):
            cands.append(list(clusters[cluster_idx]))
        cands += [list(c) for c in clusters]
        if obs.ndim == 2 and obs.shape[1] > 1:
            cands.append(list(Fit._select_calibration_dims(obs, min_overlap_rows=min_overlap_rows)))
            # the old largest-by-count component, from the pairwise-overlap graph
            cands += sorted([list(c) for c in clusters], key=len, reverse=True)
        cands.append(list(range(obs.shape[1])))
        return cands

    fit_info = _stored_fit_dims(gene, gene_set, cluster_idx, results_json)
    if fit_info is not None and (fit_info[1] > obs.shape[1] or (
            not fit_info[0] and not any(len(c) == fit_info[1] for c in _candidates(obs, clusters)))):
        # Fit trained before derived (composite) datasets were excluded
        # (common.DERIVED_DATASETS): rebuild with them so it can still be
        # scored until refit. Independent baselines still exclude them.
        # Also when no current subset has the fit's dimension count (BRCA2:
        # the paper fit's 4-dim Sahu_2023 cluster included the global score).
        from src.assay_calibration.multivariate_data.common import allow_derived_datasets
        legacy = None
        if rebuild is not None:
            with allow_derived_datasets():
                legacy = rebuild()
        if legacy is not None and legacy.n_assays > ms.n_assays:
            print(f"  [{gene}] stored {gene_set} fit predates the derived-dataset exclusion; "
                  f"scoring it on its original {legacy.n_assays} datasets until refit")
            ms = legacy
            obs = np.asarray(ms.scores, dtype=float)
            clusters = _clusters(ms, obs)
    if fit_info is not None:
        fit_names, fit_ndim = fit_info
        if fit_names:
            dims = [ms.dataset_names.index(n) for n in fit_names if n in ms.dataset_names]
            if len(dims) == len(fit_names):
                if len(dims) < obs.shape[1]:
                    select_dims(ms, dims)
                return ms
        candidates = _candidates(obs, clusters)
        for dims in candidates:
            if len(dims) == fit_ndim:
                if len(dims) < obs.shape[1]:
                    if list(dims) != candidates[0]:
                        print(f"  [{gene}] scoring stored fit on its {fit_ndim} fitted dims "
                              f"{[ms.dataset_names[i] for i in dims]} (not cluster {cluster_idx + 1} "
                              f"of the current ranking)")
                    select_dims(ms, dims)
                return ms
        # No candidate matches; fall through so the shape guard reports it.

    if len(clusters) <= 1 and not (clusters and len(clusters[0]) < obs.shape[1] and gene_set == "combined"):
        return ms
    if cluster_idx >= len(clusters):
        raise ValueError(
            f"{gene}/{gene_set} has only {len(clusters)} qualifying cluster(s), "
            f"requested cluster_idx={cluster_idx}."
        )
    select_dims(ms, clusters[cluster_idx])
    return ms


def _stored_fit_n_samples(gene, gene_set, cluster_idx, results_json=None):
    """Number of sample weight rows of the stored fit for this gene/cluster
    (the samples it was fit with), or None if absent."""
    entry = _stored_fit_entry(gene, gene_set, cluster_idx, results_json)
    return None if entry is None else len(entry["fit"]["weights"])


def _stored_fit_dims(gene, gene_set, cluster_idx, results_json=None):
    """(assay_datasets or None, n_dims) of the stored fit for this gene/
    cluster in `results_json` (default PAPER_RESULTS_JSON), or None if absent."""
    entry = _stored_fit_entry(gene, gene_set, cluster_idx, results_json)
    if entry is None:
        return None
    fit = entry["fit"]
    # + categorical dims (experimental location-model fits keep them out of
    # the continuous component_params)
    n_cat = len((fit.get("cat_spec") or {}).get("positions", []))
    return entry.get("assay_datasets"), len(fit["component_params"][0][0]) + n_cat


def _stored_fit_entry(gene, gene_set, cluster_idx, results_json=None):
    """The first stored bootstrap entry with a fit for this gene/cluster in
    `results_json` (default PAPER_RESULTS_JSON), or None if absent."""
    results_json = results_json or PAPER_RESULTS_JSON
    try:
        from mv_analysis.gene_performance_scatter import _load_raw
        raw = _load_raw(results_json)
        name = canonical_dataset_name(gene, gene_set, results_json=results_json)
        if cluster_idx:
            name = _cluster_suffixed_name(name, cluster_idx)
        boots = raw.get(name)
    except Exception:
        return None
    if not boots:
        return None
    for b in boots.values():
        for entry in (b or {}).values():
            fit = (entry or {}).get("fit") if isinstance(entry, dict) else None
            if fit and fit.get("component_params"):
                return entry
    return None


def staged_init_results_path(gene: str, gene_set: str, n_components: int = 6) -> str:
    if gene_set == "labelseq":
        return (f"{EXPERIMENTAL_STAGED_FIT_DIR}/{gene.lower()}_all_assayed_"
                f"bootstrap_results_stagedinit_big.json.gz")
    if gene_set == "integrated":
        return (f"{EXPERIMENTAL_STAGED_FIT_DIR}/{gene.upper()}_integrated_all_assayed_"
                f"bootstrap_results_stagedinit_big.json.gz")
    raise ValueError(
        f"gene_set={gene_set!r} does not support staged_init_all_assayed -- no "
        f"unlabeled bulk is retained at ingestion for predictor/combined/card11/tp53 "
        f"(confirmed this session). Supported: {GENE_SETS_SUPPORTING_ALL_ASSAYED}."
    )


def staged_init_dataset_name(gene: str, gene_set: str) -> str:
    if gene_set == "labelseq":
        return f"{gene.upper()}_labelseq_mv"
    if gene_set == "integrated":
        return f"{gene.upper()}_mv"
    raise ValueError(
        f"gene_set={gene_set!r} does not support staged_init_all_assayed. "
        f"Supported: {GENE_SETS_SUPPORTING_ALL_ASSAYED}."
    )


def staged_init_config_label(n_components: int = 6) -> str:
    return f"all_assayed_{n_components}c_stagedinit_big"


def build_multiscoresets_for_gene_set(gene_set: str, genes=None, regularization_type=None,
                                       redundancy_collapse_preset=None):
    """MultiScoreset builder dispatch by gene_set -- one entry point for
    every gene_set the paper analysis notebook needs (labelseq, integrated,
    predictor, card11, tsc2, tp53, fgfr, combined), instead of each caller
    reimplementing the per-gene-set ingestion logic that used to live only
    inline inside mv_analysis/gene_performance_scatter.py's panel builders.

    `regularization_type` (all_assayed staged-init support) only applies to
    labelseq/integrated (GENE_SETS_SUPPORTING_ALL_ASSAYED) -- predictor/
    combined/card11/tsc2/tp53/fgfr retain no unlabeled bulk at ingestion
    (confirmed this session), so a non-None value there raises rather than
    being silently ignored.

    `redundancy_collapse_preset`: for gene_set="tp53", defaults (when left
    as `None`, i.e. no explicit preference) to `TP53_DEFAULT_COLLAPSE_PRESET`
    -- matching hpc/prepare.py's own default for the dedicated TP53
    ingestion path, and matching what TP53's actual production fit
    (TP53_tp53_mv, e.g. under jobs_all_100b_3f_092026) was trained on (10
    dims, not the raw 16 -- confirmed via the fit-vs-dataset shape guard
    rejecting the un-collapsed ms). Pass `redundancy_collapse_preset=False`
    (not None) to explicitly opt OUT and get the raw 16-dim ms, mirroring
    hpc/prepare.py's --no-default-redundancy-collapse.
    """
    if regularization_type is not None and gene_set not in GENE_SETS_SUPPORTING_ALL_ASSAYED:
        raise ValueError(
            f"gene_set={gene_set!r} does not support regularization_type={regularization_type!r} -- "
            f"no unlabeled bulk is retained at ingestion. Supported: {GENE_SETS_SUPPORTING_ALL_ASSAYED}."
        )
    if gene_set in ("tp53", "combined") and redundancy_collapse_preset is None:
        # Deferred import from hpc/prepare.py -- the single source of truth
        # for this default (mv_analysis/build.py already imports prepare.py
        # directly the same way, confirming it's import-safe: no top-level
        # side effects beyond function/argparse definitions).
        import sys as _sys
        from pathlib import Path as _Path
        _hpc_dir = str(_Path(_ROOT) / "hpc")
        if _hpc_dir not in _sys.path:
            _sys.path.insert(0, _hpc_dir)
        import prepare as _hpc_prepare
        redundancy_collapse_preset = _hpc_prepare.TP53_DEFAULT_COLLAPSE_PRESET
    if redundancy_collapse_preset is False:
        redundancy_collapse_preset = None

    if gene_set == "labelseq":
        from src.assay_calibration.multivariate_data.labelseq import build_labelseq_multiscoresets
        ms_map = build_labelseq_multiscoresets(genes=genes, regularization_type=regularization_type)
    elif gene_set == "integrated":
        from mv_analysis.integrated_gene_data import build_integrated_multiscoresets
        ms_map = build_integrated_multiscoresets(genes=genes, regularization_type=regularization_type)
    elif gene_set == "tp53":
        from src.assay_calibration.multivariate_data.tp53 import build_tp53_multiscoreset
        ms_map = {"TP53": build_tp53_multiscoreset()}
    elif gene_set == "card11":
        from src.assay_calibration.multivariate_data.card11 import build_card11_multiscoreset
        ms_map = {"CARD11": build_card11_multiscoreset()}
    elif gene_set == "tsc2":
        from src.assay_calibration.multivariate_data.tsc2 import build_tsc2_multiscoreset
        ms_map = {"TSC2": build_tsc2_multiscoreset()}
    elif gene_set == "fgfr":
        from src.assay_calibration.multivariate_data.fgfr import build_fgfr_multiscoresets
        # `genes` here filters the RAW paralog names (FGFR1-4) before
        # combining, not the combined OUTPUT key "FGFR_combined" -- a caller
        # asking for the combined gene by its own output name (e.g. genes=
        # ["FGFR_combined"], matching every other gene-set's "genes filters
        # what you get back" convention) would otherwise filter df_fgfr down
        # to zero rows (no raw gene is literally named "FGFR_combined"),
        # confirmed via a real ValueError ("assayed_variant_level must be
        # constant across rows; got []"). Treat that specific case as "no
        # filter" (every paralog, default combine_genes=True behavior).
        fgfr_genes = None if genes in (None, ["FGFR_combined"], ["FGFR"]) else genes  # "FGFR": dataset-name prefix
        ms_map = build_fgfr_multiscoresets(genes=fgfr_genes)
    elif gene_set == "predictor":
        from src.assay_calibration.multivariate_data.predictors import load_predictor_ms, DEFAULT_GENES
        target_genes = list(genes) if genes else list(DEFAULT_GENES)
        ms_map = {}
        for gene in target_genes:
            try:
                ms_map[gene] = load_predictor_ms(gene, PREDICTOR_RAW_DATA_DIR)
            except ValueError as e:
                print(f"  [{gene}] could not build predictor ms: {e}")
    elif gene_set == "combined":
        # Mirrors gene_performance_scatter.build_panel_c's per-gene loop
        # exactly (functional dims via build_functional_scoresets, merged
        # with predictor dims via build_combined_multiscoreset) -- not
        # duplicated logic, just lifted out of that panel-specific function
        # so any caller can build a "combined" gene's ms directly.
        import pandas as pd
        from src.assay_calibration.multivariate_data.combined import (
            build_functional_scoresets, build_combined_multiscoreset,
            get_functionally_assayed_protein_variants, DEFAULT_INTEGRATED_DATAFRAME,
        )
        from src.assay_calibration.multivariate_data.predictors import DEFAULT_GENES
        from src.assay_calibration.multivariate_data.common import (
            resolve_clinvar_release, functional_datasets_for_gene,
        )
        target_genes = list(genes) if genes else list(DEFAULT_GENES)
        df_integrated = pd.read_csv(DEFAULT_INTEGRATED_DATAFRAME, sep="\t", low_memory=False)
        ms_map = {}
        for gene in target_genes:
            datasets = functional_datasets_for_gene(df_integrated, gene)
            if not datasets:
                print(f"  [{gene}] no functional datasets, skipping")
                continue
            functional_scoresets = build_functional_scoresets(
                df_integrated, gene, datasets, clinvar_release=resolve_clinvar_release(gene))
            functionally_assayed = get_functionally_assayed_protein_variants(df_integrated, gene, datasets)
            ms = build_combined_multiscoreset(
                gene, functional_scoresets, datasets, PREDICTOR_RAW_DATA_DIR,
                functionally_assayed_variants=functionally_assayed,
                # Explicit union, matching what the fit was actually trained
                # on (hpc/prepare.py's combined branch also locks this to
                # False) -- analysis-side callers rely entirely on
                # mv_analysis.report._eval_labels's gene_set="combined"
                # masking to restrict to the intersection subset at
                # evaluation time, rather than pre-filtering the ms itself
                # (which would mismatch the stored fit's variant/weight-row
                # shape, same issue seen for TP53/BRCA2's role-count
                # mismatch warnings this session).
                require_both_modalities=COMBINED_POPULATION == "intersection",
                predictor_label_copies=PREDICTOR_LABEL_COPIES,
                row_builder=ROW_BUILDER, df_integrated=df_integrated)
            if ms is None:
                print(f"  [{gene}] could not build combined ms, skipping")
                continue
            ms_map[gene] = ms
    else:
        raise ValueError(
            f"No MultiScoreset builder registered for gene_set={gene_set!r}. Currently registered: "
            f"'labelseq', 'integrated', 'tp53', 'card11', 'tsc2', 'fgfr', 'predictor', 'combined'."
        )
    if redundancy_collapse_preset is not None:
        from src.assay_calibration.multivariate_data import redundancy_collapse as rc
        rc.apply_preset(ms_map, redundancy_collapse_preset)
    return ms_map

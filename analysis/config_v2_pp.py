"""
analysis.config with the input and output paths frozen at the published
(September 2026, ingestion profile v2_pp) run.

The consequence paper and the exploratory studies behind it read the main
univariate calibrations through this module, so repointing analysis.config at a
newer ExCALIBR run (v3_pp) does not change their data. Move a paper over by
changing its import, not this file.
"""
from analysis.config import *  # noqa: F401,F403

OUTPUT_DIR = "/data/ross/assay_calibration/exc_pp_clinvar2025_calib"
DATASET_TSV = "/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz"
DATASET_CONFIGS = "/home/rcstewart/exCALIBR/src/igvf_configs/dataset_configs_aug_2026.json"
SPLITS_FILE = "/data/ross/assay_calibration/dataset_splits_recovered_20260917.pkl"
PRECOMPUTED_FITS = ("/data/ross/assay_calibration/pp_final_clinvar2025_bootstraps/"
                    "final_clinvar2025_bootstrap_results.json.gz")

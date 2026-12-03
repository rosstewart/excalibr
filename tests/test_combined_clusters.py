"""combined_calibration_clusters (multivariate_data/combined.py)."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.assay_calibration.multivariate_data.combined import combined_calibration_clusters  # noqa: E402

NAMES = ["REVEL", "MutPred2", "AlphaMissense", "A1", "A2", "B1", "B2", "C1"]


def _obs():
    # predictors everywhere; functional blocks A (rows 0-49), B (50-99), C (100-119)
    # never share a variant
    X = np.full((150, 8), np.nan)
    X[:, :3] = np.random.default_rng(0).normal(size=(150, 3))
    X[:50, 3:5] = 1.0
    X[50:100, 5:7] = 1.0
    X[100:120, 7] = 1.0
    return X


def test_functional_clusters_each_get_the_predictors():
    cl = combined_calibration_clusters(_obs(), NAMES, min_overlap_rows=1, min_both_rows=0)
    assert sorted(map(tuple, cl)) == [(0, 1, 2, 3, 4), (0, 1, 2, 5, 6)]   # isolated C1 dropped


def test_single_functional_readout_keeps_all_columns():
    X = _obs()[:, [0, 1, 2, 3]]
    assert combined_calibration_clusters(X, NAMES[:4], min_overlap_rows=1, min_both_rows=0) == [[0, 1, 2, 3]]


def test_too_few_rows_on_both_modalities_dropped():
    # cluster B (rows 50-99) shrunk to 40 rows with both modalities: below 100
    X = _obs()
    big = np.full((200, 8), np.nan)
    big[:, :3] = 1.0
    big[:150, 3:5] = 1.0          # cluster A: 150 rows on both modalities
    big[150:190, 5:7] = 1.0       # cluster B: 40
    assert combined_calibration_clusters(big, NAMES, min_overlap_rows=1) == [[0, 1, 2, 3, 4]]
    assert len(combined_calibration_clusters(big, NAMES, min_overlap_rows=1, min_both_rows=0)) == 2
    assert combined_calibration_clusters(X, NAMES, min_overlap_rows=1, min_both_rows=50) != []


def test_non_overlapping_readouts_not_chained_by_predictors():
    # two functional readouts that share no variant: each joins the predictors
    # on its own (SCN5A-like), never one cluster through the predictors
    X = np.full((400, 5), np.nan)
    X[:, :3] = 1.0
    X[:200, 3] = 1.0
    X[200:, 4] = 1.0
    cl = combined_calibration_clusters(X, NAMES[:5], min_overlap_rows=30)
    assert sorted(map(tuple, cl)) == [(0, 1, 2, 3), (0, 1, 2, 4)]
    X[:, :3] = np.nan
    X[:50, :3] = 1.0              # only 50 rows on both modalities per readout
    assert combined_calibration_clusters(X, NAMES[:5], min_overlap_rows=30) == []

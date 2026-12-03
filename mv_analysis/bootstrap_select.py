"""Per-bootstrap model choice ACROSS fitting arms by a common held-out score (2026-12-03).

Analysis only; nothing here changes fits or existing outputs. Companion to
mv_analysis/bootstrap_model_choice.py (MV main: choice within a family, where
every arm holds out the same rows and the stored val_ll is comparable).

Across arms the stored val_ll is not comparable: a standard fit's val_ll is the
held-out labelled rows (P/LP, B/LB, population, synonymous) under each row's
own sample weights, while a staged all-assayed fit's is the label-free pool
density on held-out all-assayed rows, and the arms resample differently. The
common score used here:

  * rows: labelled rows of the standard scoreset that are out of bag in EVERY
    candidate arm's resample for that bootstrap seed (no candidate saw them);
  * score: mean over those rows of log sum_k w[s(row), k] f_k(x_row), with
    s(row) the row's one-hot sample in the standard arm's split and w each
    fit's own per-sample weights -- the standard val_ll formula, so for a
    standard fit on its own full held-out set it reproduces the stored val_ll.

A staged all-assayed fit becomes a standard-shaped fit by dropping its pool
weight row (the all-assayed sample is last): its components and labelled
samples' weights are unchanged, so scored on the standard scoreset it gives
exactly the evidence it gives on the all-assayed scoreset (checked on LABEL-seq
MRAS staged K4: identical points and log LR+ on every standard row).

Consequence-stratified fits are fit with stratum samples: pass `row_weights`
(fit entry, row indices) -> (n_rows, K) weights, e.g. composed as
gene_set_analysis.stratify_for_scoring does, instead of the default
w[s(row)].
"""
import gzip
import json
import pickle
from pathlib import Path

import numpy as np


def is_pool_fit(entry):
    """True for a fit whose components were fit on the all-assayed pool."""
    return (entry.get("fit") or {}).get("component_pool") == "all_assayed"


def as_standard_fit(entry):
    """A copy of a stored fit entry with the all-assayed pool weight row
    dropped (pool fits only; others returned unchanged)."""
    if not is_pool_fit(entry):
        return entry
    e = json.loads(json.dumps(entry))
    e["fit"]["weights"] = e["fit"]["weights"][:-1]
    e["fit"]["component_pool_trimmed"] = True
    return e


def component_log_pdfs(X, entry):
    """(K, N) log-densities of a stored fit's components (NaN-marginalised),
    by the production fitter's own density (cfusn log_joint_densities)."""
    from src.assay_calibration.fit_utils.cfusn.density_utils import log_joint_densities
    params = [(np.asarray(mu, float), np.asarray(De, float), np.asarray(G, float))
              for mu, De, G in entry["fit"]["component_params"]]
    return np.asarray(log_joint_densities(np.asarray(X, float), params, np.ones(len(params)),
                                          multivariate=True), float)


def heldout_ll(entry, X, sample_idx, row_weights=None, rows=None):
    """Mean log-likelihood of rows X under the fit, each row under its own
    sample's weights (sample_idx: the row's sample column); None if no row."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return None
    lp = component_log_pdfs(X, entry)                       # (K, n)
    if row_weights is not None:
        W = np.asarray(row_weights(entry, rows), float)     # (n, K)
    else:
        W = np.asarray(entry["fit"]["weights"], float)[np.asarray(sample_idx, int)]
    with np.errstate(divide="ignore"):
        lw = np.log(np.maximum(W, 0)).T + lp                # (K, n)
    m = np.max(lw, axis=0)
    ll = m + np.log(np.sum(np.exp(lw - m), axis=0))
    ll = ll[np.isfinite(ll)]
    return float(ll.mean()) if len(ll) else None


def job_heldout(jobs_dir, dataset_name, conditions=None):
    """{(condition, seed): (val row indices, val one-hot sample column)} from a
    bundle's job pickles (rows in that condition's scoreset)."""
    out = {}
    for a in sorted(Path(jobs_dir).glob("array_*.pkl")):
        with open(a, "rb") as f:
            for job in pickle.load(f):
                if job["dataset_name"] != dataset_name:
                    continue
                cond = job.get("condition")
                if conditions is not None and cond not in conditions:
                    continue
                sd = job["shared_data"]
                S = np.asarray(sd["val_sample_assignments"], bool)
                out[(cond, int(job["bootstrap_seed"]))] = (np.asarray(sd["val_variant_indices"], int),
                                                           S.argmax(axis=1), S.any(axis=1))
    return out


def common_heldout_rows(per_arm_rows, std_arm):
    """Rows (standard-scoreset indices) held out in every arm, with their
    one-hot sample in the standard split. per_arm_rows: {arm: (row indices in
    standard-scoreset space, sample idx or None)}; std_arm names the arm whose
    sample assignment is used."""
    rows = None
    for arm, (r, _) in per_arm_rows.items():
        s = set(int(x) for x in r if x >= 0)
        rows = s if rows is None else rows & s
    rows = np.array(sorted(rows or []), int)
    r_std, s_std = per_arm_rows[std_arm]
    pos = {int(x): i for i, x in enumerate(r_std)}
    return rows, np.array([s_std[pos[x]] for x in rows], int)


def write_merged(path, dataset_name, merged):
    """Write {seed: {config: fit entry}} as a results JSON the pipeline scores
    (MV_PAPER_RESULTS_JSON). Never point this at a fit root's own file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump({dataset_name: merged}, f)
    return path

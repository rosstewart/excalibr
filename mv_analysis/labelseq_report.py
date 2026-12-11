#!/usr/bin/env python3
"""LABEL-seq per-variant evidence, Brnich regions, assay attribution and
sankeys -- for the LABEL-seq manuscript, NOT the ExCALIBR-MV paper (LABEL-seq
is held back from it; nothing here writes into the paper's outputs).

Composes the multivariate pipeline's own pieces:
  production_oob._mv_one             out-of-bag joint-model points, NU genes included
  variant_tables.model_columns       points, LR+ percentiles, prior, posterior, ExCALIBR points
  review_assay_contribution.score_masked + review_decomposition.shapley
                                     what each readout contributes (readouts
                                     marginalized out of the stored fits)
  brnich_regions                     Brnich evidence from synonymous z-score regions

Stages (python -m mv_analysis.labelseq_report <stage> ...):
  oob          out-of-bag joint-model fits per bootstrap split, all 17 genes
               (exact splits from the run's job pickles, per condition)
  attribution  every readout subset of every gene, scored on all measured
               variants; per-variant Shapley terms and leave-one-out changes
               of the combined log LR+
  table        labelseq_variant_table.tsv.gz (one row per protein variant),
               labelseq_input_with_evidence.tsv.gz (the LABEL-seq input with
               those columns), brnich_readouts.csv, checks.json, README.md
  validation   brnich_validation.csv: full-readout Brnich counts and OddsPaths
               against the earlier per-gene LABELseq_brnich.csv
  sankeys      sankeys/<scope>/... and fig_attribution_<scope>.png, scopes
               non_nu (11 genes with P/LP controls) and all (17 genes)
  all          everything in order

Run settings (environment, defaults = the archived tau 0.1 final run, whose
LABEL-seq fits used ClinVar 2026 controls):
  MV_LABELSEQ_FITS_DIR        merged fits (bootstrap_results.json.gz, conditions.json)
  MV_LABELSEQ_PKNN_DIR        P-KNN prep of that run (model rows, configs)
  MV_LABELSEQ_OUTPUT_DIR      where everything is written
  MV_LABELSEQ_CLINVAR_RELEASE the fits' ClinVar release: control labels and the VUS definition
They are set here, before mv_analysis.config is imported, so this must run as
its own process (mv_cockpit's labelseq-report shells out to it).
"""
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# MV_LABELSEQ_REVIEW_RUN=<stage-1 bundle root> (hpc/build_v2_bundles.py labelseq): the
# review stages read that run's arms (<root>/<arm>/labelseq/tau_0.1) instead of the
# archived fits + old-fitter staged fits, write to MODEL_DEV_DIR/review_<root name>/,
# and default the fits dir and ClinVar release to the run's (its marker).
LABELSEQ_REVIEW_RUN = os.environ.get("MV_LABELSEQ_REVIEW_RUN")
_RUN_STD = f"{LABELSEQ_REVIEW_RUN}/kmeans_standard/labelseq/tau_0.1" if LABELSEQ_REVIEW_RUN else None
_RUN_RELEASE = (Path(LABELSEQ_REVIEW_RUN) / "kmeans_standard/labelseq/clinvar_release.txt").read_text().strip() \
    if LABELSEQ_REVIEW_RUN else None
LABELSEQ_FITS_DIR = os.environ.get(
    "MV_LABELSEQ_FITS_DIR", _RUN_STD or "/data/ross/assay_calibration/multivariate/jobs_final_tau_100b_3f_101826/final")
LABELSEQ_PKNN_DIR = os.environ.get("MV_LABELSEQ_PKNN_DIR", "/data/ross/assay_calibration/multivariate/pknn_tau01_102626")
LABELSEQ_OUTPUT_DIR = Path(os.environ.get("MV_LABELSEQ_OUTPUT_DIR", "/data/ross/assay_calibration/labelseq/mv_outputs"))
LABELSEQ_CLINVAR_RELEASE = os.environ.get("MV_LABELSEQ_CLINVAR_RELEASE", _RUN_RELEASE or "2026")

if "mv_analysis.config" in sys.modules:
    raise RuntimeError("mv_analysis.labelseq_report sets the run's paths before mv_analysis.config is imported; "
                       "run it as its own process (python -m mv_analysis.labelseq_report ...)")
os.environ.update({
    "MV_PAPER_FITS_DIR": LABELSEQ_FITS_DIR,
    "MV_PAPER_RESULTS_JSON": f"{LABELSEQ_FITS_DIR}/bootstrap_results.json.gz",
    "MV_PKNN_DIR": LABELSEQ_PKNN_DIR,
    "MV_PAPER_EXCLUDE_GENE_SETS": "",
    "MV_PAPER_FIGURES_DIR": str(LABELSEQ_OUTPUT_DIR / "pipeline"),
    "MV_REVIEW_DIR": str(LABELSEQ_OUTPUT_DIR / "review"),
    "MV_PRODUCTION_OOB_DIR": str(LABELSEQ_OUTPUT_DIR / "production_oob"),
    "MV_CLINVAR_DEFAULT_RELEASE": LABELSEQ_CLINVAR_RELEASE,
})
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import functools  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mv_analysis import config  # noqa: E402

ARCHIVE_FIGURES = Path(LABELSEQ_FITS_DIR) / "figures"  # the full-panel paper outputs (with LABEL-seq), archived
ARCHIVE_OOB = Path(LABELSEQ_PKNN_DIR) / "production_oob"
OLD_BRNICH_CSV = "/data/ross/assay_calibration/labelseq/LABELseq_brnich.csv"
ATTR_DIR = LABELSEQ_OUTPUT_DIR / "attribution"
WIDE = LABELSEQ_OUTPUT_DIR / "labelseq_variant_table.tsv.gz"
LONG = LABELSEQ_OUTPUT_DIR / "labelseq_input_with_evidence.tsv.gz"
ROWS_TAG = "allrows"  # score_masked cache tag: the model's rows plus every other measured variant

# Brnich settings: (abnormal rule, controls) -> column stem; main first. DMSO
# abundance is always the untreated abundance in genes without one.
BRNICH_SETTINGS = [("all", "brnich"), ("missense", "brnich_missensecontrols")]  # (controls, column prefix)
VUS_COL = f"is_vus_{LABELSEQ_CLINVAR_RELEASE}"  # VUS = the fits' ClinVar release
LOG_LR_PERCENTILES = tuple(range(5, 100, 5))  # mv_log_lr_p5 ... mv_log_lr_p95
BRNICH_MAIN = "brnich"  # per-readout Brnich, strongest readout per gene, controls of all variant types


# ---------------------------------------------------------------- models

@functools.lru_cache(maxsize=1)
def labelseq_models():
    """[(key, prep meta)] for every LABEL-seq model in the run's P-KNN prep."""
    out = []
    for p in sorted((Path(config.PKNN_DIR) / "prep").glob("labelseq__*.json")):
        m = json.load(open(p))
        out.append((m["key"], m))
    return out


def is_nu(meta):
    """Negative-unlabelled model: no P/LP controls."""
    return int(meta["eval_P"]) == 0


def _split_fits_dir(meta):
    """The condition directory a model's fits came from (conditions.json
    dataset_source), whose job pickles hold its exact bootstrap splits."""
    f = Path(LABELSEQ_FITS_DIR) / "conditions.json"
    src = json.load(open(f)).get("dataset_source", {}).get(meta["dataset_name"]) if f.exists() else None
    if src is None:
        return None
    p = Path(src)
    return str(p if p.is_absolute() else Path(LABELSEQ_FITS_DIR).parent / src)


# ---------------------------------------------------------------- stage: oob

def stage_oob(workers=8):
    """production_oob._mv_one for every LABEL-seq model (NU included), into
    this report's own production_oob dir, with each model's exact bootstrap
    splits from its condition's job pickles. The models the paper run already
    evaluated must have the archived per-fit log LR+, priors and seeds; their
    out-of-bag masks are compared and reported (the paper run regenerated its
    splits, which does not reproduce RET's: the pickles' validation rows
    match the model's rows exactly, the regenerated ones do not)."""
    from mv_analysis import production_oob as PO
    PO.OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(k, _split_fits_dir(m)) for k, m in labelseq_models() if not (PO.OUT / k / "mv.npz").exists()]
    print(f"[oob] {len(tasks)} models to fit-score", flush=True)
    if tasks:
        PO._pool(PO._mv_one, tasks, workers, "mv")
    report = {}
    for k, m in labelseq_models():
        f = PO.OUT / k / "mv.npz"
        if not f.exists():
            raise RuntimeError(f"[oob] {k}: no mv.npz")
        a = np.load(f)
        old = ARCHIVE_OOB / k / "mv.npz"
        if old.exists():
            b = np.load(old)
            same = (np.array_equal(a["seeds"], b["seeds"]) and np.allclose(a["L"], b["L"], equal_nan=True)
                    and np.allclose(a["priors"], b["priors"]))
            if not same:
                raise AssertionError(f"[oob] {k}: per-fit log LR+ / priors / seeds differ from the archived mv.npz")
            report[k] = "identical to archived" if np.array_equal(a["oob"], b["oob"]) else \
                f"same fits; out-of-bag masks differ from archived in {(a['oob'] != b['oob']).mean():.1%} of entries " \
                "(archived splits regenerated; these from the job pickles)"
        else:
            report[k] = f"new ({int(a['oob'].shape[0])} splits; NU)" if is_nu(m) else "new"
    for k, v in report.items():
        print(f"  {k}: {v}", flush=True)
    (LABELSEQ_OUTPUT_DIR / "oob_check.json").write_text(json.dumps(report, indent=1))
    return report


# ---------------------------------------------------------------- stage: attribution

@functools.lru_cache(maxsize=2)
def _scored_ms(key):
    """The model's MultiScoreset plus every other measured variant (the rows
    variant_tables.model_columns scores, in the same order)."""
    from mv_analysis import variant_tables as V
    from mv_analysis.comparison_methods import pknn_runs as RP
    d, m = RP.load_prep(key)
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(m["gene_set"], m["gene"], cluster_idx=m["cluster_idx"],
                                              results_json=config.PAPER_RESULTS_JSON)
        assert [str(v) for v in ms.kept_variants] == list(d["variants"]), f"{key}: model rows differ from the prep"
        ids_x, X_x = V._extra_rows(m, ms)
    return V._ExtendedMS(ms, ids_x, X_x) if len(ids_x) else ms


def _combined_log_lr(L):
    from analysis.all_variant_evidence import _combine_directional_log_lr
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return _combine_directional_log_lr(np.nanpercentile(L, 5, axis=0), np.nanpercentile(L, 95, axis=0))


def _subset_job(key, S, masked):
    from mv_analysis import review_assay_contribution as A
    warnings.filterwarnings("ignore")
    try:
        L, _, _ = A.score_masked(key, masked, ms=_scored_ms(key), rows_tag=ROWS_TAG)
        return key, S, _combined_log_lr(L)
    except Exception as e:  # noqa: BLE001 -- reported, never silently dropped
        return key, S, f"FAILED {type(e).__name__}: {e}"


def stage_attribution(workers=12):
    """Per model and readout subset S (readouts outside S marginalized out of
    the stored fits): v(S) = the combined log LR+ (5th-percentile bound
    floored at 0 or 95th capped at 0, whichever is farther from 0) of every
    scored variant; v({}) = 0. Exact Shapley terms (sum to v(all)) and
    leave-one-out changes v(all) - v(all but r) -> attribution/<key>.npz."""
    from mv_analysis import review_decomposition as D
    ATTR_DIR.mkdir(parents=True, exist_ok=True)
    # warm the all-measured-variant MultiScoreset cache once (workers would race to build it)
    with contextlib.redirect_stdout(io.StringIO()):
        config.build_multiscoresets_for_gene_set("labelseq", genes=[m["gene"] for _, m in labelseq_models()],
                                                 regularization_type="all_assayed")
    spec = {}
    for k, m in labelseq_models():
        if (ATTR_DIR / f"{k}.npz").exists():
            continue
        names = [str(n) for n in np.load(Path(config.PKNN_DIR) / "prep" / f"{k}.npz")["dims"]]
        spec[k] = names
    jobs = [(k, S, tuple(n for i, n in enumerate(names) if not S >> i & 1))
            for k, names in spec.items() for S in range(1, 1 << len(names))]
    jobs.sort(key=lambda j: (-len(spec[j[0]]), j[0], j[1]))
    print(f"[attribution] {len(spec)} models, {len(jobs)} readout subsets", flush=True)
    res = {k: {} for k in spec}
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_subset_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            k, S, v = f.result()
            if isinstance(v, str):
                failed.append((k, S, v))
                print(f"  {k} subset {S}: {v}", flush=True)
            else:
                res[k][S] = v
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} subsets", flush=True)
    if failed:
        raise RuntimeError(f"[attribution] {len(failed)} subsets failed")
    for k, names in spec.items():
        n, full = len(names), (1 << len(names)) - 1
        nr = len(res[k][full])
        v = np.zeros((1 << n, nr))
        for S in range(1, 1 << n):
            v[S] = np.nan_to_num(res[k][S])  # no readout of S measured: no evidence
        phi = D.shapley(v, n)
        assert np.allclose(phi.sum(0), v[full]), f"{k}: Shapley terms do not sum to the combined log LR+"
        loo = np.stack([v[full] - v[full & ~(1 << i)] for i in range(n)])
        np.savez_compressed(ATTR_DIR / f"{k}.npz", readouts=np.asarray(names), v_full=res[k][full], phi=phi, loo=loo,
                            variants=np.asarray([str(x) for x in _scored_ms(k).kept_variants]))
        print(f"  {k}: {n} readouts, {nr} variants -> {ATTR_DIR / (k + '.npz')}", flush=True)


# ---------------------------------------------------------------- stage: table

def _consequence(pkey):
    s = str(pkey)
    if s.endswith("="):
        return "synonymous"
    if "Ter" in s or s.endswith("*"):
        return "nonsense"
    return "missense"


def _dicts(names, M, decimals=4):
    """JSON dict per row {name: value} over the non-missing entries of M (rows x names)."""
    out = []
    for row in np.asarray(M, float):
        d = {n: round(float(x), decimals) for n, x in zip(names, row) if np.isfinite(x)}
        out.append(json.dumps(d) if d else None)
    return out


def _labels(df_in):
    """Per protein variant (input rows aggregated): ClinVar significance and
    review status for 2025 and 2026 (distinct values joined by ' | '), VUS in
    each release (any of its nucleotide variants), the full mapped_hgvs_p and
    the input's consequence."""
    from mv_analysis.variant_tables import labelseq_protein_key
    d = df_in.assign(protein_variant=df_in["hgvs_p"].map(labelseq_protein_key))

    def j(s):
        v = sorted({str(x) for x in s.dropna()})
        return " | ".join(v) if v else None
    agg = {c: j for c in ("clinvar_sig_2025", "clinvar_star_2025", "clinvar_sig_2026", "clinvar_star_2026",
                          "simplified_consequence") if c in d.columns}
    agg["hgvs_p"] = "first"
    out = d.groupby("protein_variant").agg(agg).rename(columns={"hgvs_p": "mapped_hgvs_p",
                                                                 "simplified_consequence": "input_consequence"})
    # VUS: any of the protein variant's nucleotide variants "Uncertain significance"
    for rel in ("2025", "2026"):
        out[f"is_vus_{rel}"] = d.assign(v=d[f"clinvar_sig_{rel}"] == "Uncertain significance") \
            .groupby("protein_variant")["v"].any()
    return out


def _gene_base(key, meta):
    """One model's rows without the Brnich columns, plus what Brnich needs."""
    from mv_analysis import brnich_regions as B
    from mv_analysis import variant_tables as V
    df, st = V.model_columns(key, meta, extra=True)
    ms, keep = st["ms"], st["keep"]
    names = [B.readout_name(n) for n in ms.dataset_names]
    X = np.asarray(ms.scores, float)[keep]
    pk = [V.labelseq_protein_key(v) for v in df.index]

    def sample(s):  # a model without that sample (NU: no P/LP) has no such column
        c = f"sample_{s}"
        return df[c].to_numpy(bool) if c in df.columns else np.zeros(len(df), bool)
    syn, plp, blb = sample("synonymous"), sample("PLP"), sample("BLB")
    out = pd.DataFrame({"gene": meta["gene"].upper(), "is_nu": is_nu(meta), "protein_variant": pk})
    out["consequence"] = [_consequence(p) for p in pk]
    out["fit_clinvar_release"] = LABELSEQ_CLINVAR_RELEASE
    out["fit_control_label"] = np.where(plp, "P/LP", np.where(blb, "B/LB", None))
    for s in ("PLP", "BLB", "gnomAD", "synonymous"):
        out[f"sample_{s}"] = sample(s)
    out["mv_fitted"] = df["fitted"].to_numpy(bool)
    out["scores"] = _dicts(names, X)
    out["syn_z"] = _dicts(names, B.synonymous_z(X, syn))
    uv = {c.split("__", 1)[1]: df[c].to_numpy(float) for c in df.columns if c.startswith("excalibr_points__")}
    uv_names = [B.readout_name(n) for n in uv]
    out["excalibr_points"] = _dicts(uv_names, np.column_stack(list(uv.values())) if uv else np.empty((len(df), 0)), 0)
    out["excalibr_combined_points"] = df["excalibr_nonconflicting_points"].to_numpy(float) \
        if "excalibr_nonconflicting_points" in df.columns else np.nan
    out["mv_points"] = df["points"].to_numpy(float)
    for q in V.EXTRA_PERCENTILES:
        out[f"mv_points_p{q}"] = df[f"points_p{q}"].to_numpy(float)
    out["mv_points_median_lr"] = df["points_median_lr"].to_numpy(float)
    out["mv_points_oob"] = df["points_out_of_bag"].to_numpy(float)
    out["mv_n_oob_fits"] = df["n_out_of_bag_fits"].to_numpy(float)
    out["mv_evidence_code"] = df["evidence_code"].to_numpy()
    for p in LOG_LR_PERCENTILES:
        out[f"mv_log_lr_p{p}"] = df[f"log_lr_plus_p{p}"].to_numpy(float)
    out["mv_log_lr_combined"] = df["log_lr_combined"].to_numpy(float)
    out["mv_lr_plus"] = df["lr_plus"].to_numpy(float)
    out["mv_prior_median"] = df["prior"].to_numpy(float)
    out["mv_posterior"] = df["posterior"].to_numpy(float)
    # readout attribution (stage_attribution), aligned on the scored rows
    a = np.load(ATTR_DIR / f"{key}.npz")
    assert list(a["variants"]) == [str(v) for v in ms.kept_variants], f"{key}: attribution rows differ"
    assert [B.readout_name(n) for n in a["readouts"]] == names, f"{key}: attribution readouts differ"
    vf = np.asarray(a["v_full"], float)[keep]
    assert np.allclose(vf, out["mv_log_lr_combined"], equal_nan=True), \
        f"{key}: attribution's full-model log LR+ differs from the table's"
    phi, loo = np.asarray(a["phi"])[:, keep].T, np.asarray(a["loo"])[:, keep].T
    tot = np.abs(phi).sum(1, keepdims=True)
    share = np.where(tot > 0, np.abs(phi) / np.where(tot > 0, tot, 1), np.nan)
    measured = ~np.isnan(X)
    out["mv_shapley"] = _dicts(names, np.where(measured, phi, np.nan))
    out["mv_shapley_share"] = _dicts(names, np.where(measured, share, np.nan))
    out["mv_loo"] = _dicts(names, np.where(measured, loo, np.nan))
    return out, dict(X=X, names=names, syn=syn, plp=plp, blb=blb)


def _base_cache_file(key, meta):
    """Cache file for _gene_base, keyed by everything it reads: the code
    (variant_tables, production_oob, _gene_base itself), the prep, the
    out-of-bag fits, the attribution, the stored fits and the gene's
    univariate calibrations. Any change gives a new file name."""
    import hashlib
    import inspect
    from mv_analysis import production_oob as PO
    from mv_analysis import variant_tables as V
    h = hashlib.md5(inspect.getsource(_gene_base).encode())
    for mod in (V, PO):
        h.update(Path(mod.__file__).read_bytes())
    files = [Path(config.PKNN_DIR) / "prep" / f"{key}{ext}" for ext in (".npz", ".json")] + \
        [PO.OUT / key / "mv.npz", ATTR_DIR / f"{key}.npz", Path(config.PAPER_RESULTS_JSON)] + \
        sorted(Path(config.LABELSEQ_UV_CALIB_DIR).glob(f"{meta['gene'].lower()}_*/*"))
    for f in files:
        st = f.stat()
        h.update(f"{f}|{st.st_size}|{st.st_mtime}".encode())
    return LABELSEQ_OUTPUT_DIR / "cache" / "table" / f"{key}_{h.hexdigest()}.pkl"


def gene_rows(key, meta):
    """The wide table's rows for one model (one row per scored protein
    variant): the cached base columns plus every Brnich setting."""
    import pickle
    from mv_analysis import brnich_regions as B
    f = _base_cache_file(key, meta)
    if f.exists():
        out, st = pickle.loads(f.read_bytes())
    else:
        out, st = _gene_base(key, meta)
        f.parent.mkdir(parents=True, exist_ok=True)
        for old in f.parent.glob(f"{key}_*.pkl"):
            old.unlink()
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_bytes(pickle.dumps((out, st)))
        os.replace(tmp, f)
    out = out.copy()
    X, names, syn, plp, blb = st["X"], st["names"], st["syn"], st["plp"], st["blb"]
    # Brnich evidence, every setting
    mis = np.array([c == "missense" for c in out["consequence"]])
    pats = []
    for ctrl, pre in BRNICH_SETTINGS:
        keep = mis if ctrl == "missense" else True  # missense: both control classes missense only
        ev, pt = B.per_readout_brnich(X, names, syn, plp & keep, blb & keep, pseudocount="if_zero")
        for c in ("points", "code", "readout", "bin", "oddspath", "readout_points"):
            out[f"{pre}_{c}"] = ev[c].to_numpy()
        pats.append(pt.assign(gene=meta["gene"].upper(), controls=ctrl))
    return out, pd.concat(pats, ignore_index=True)


README = """# LABEL-seq per-variant functional evidence

## Important Notes

1. **ClinVar release.** The controls (P/LP, B/LB) the models were calibrated
   on are from ClinVar {rel}, and the VUS in the sankeys are ClinVar {rel} VUS
   (`is_vus_{rel}`). Both the 2025 and 2026 ClinVar labels are in the table.
2. **Genes without P/LP controls** (ARAF, ERBB2, GRB2, KSR1, KSR2, SOS2;
   `is_nu`): We can still assign evidence; however, positive points should be
   interpreted as functional abnormality rather than pathogenicity.

## Files

- `labelseq_variant_table.tsv.gz`: one row per gene and protein variant.
- `labelseq_input_with_evidence.tsv.gz`: the LABEL-seq input (one row per
  variant, assay and treatment) with the columns below appended.
- `brnich_readouts.csv`: per gene, controls setting and readout: control
  counts in each bin, OddsPaths, the points each bin gives, and the readout's
  rank.
- `archive_multireadout_brnich_112326/`: the earlier multi-readout Brnich
  (its columns, sankeys and comparison with `LABELseq_brnich.csv`).
- `sankeys/<scope>/<source>/<sample>_<source>_to_mv.png`: flows from another
  method to ExCALIBR-MV, each with its flows as CSV; all figures summarised in
  `sankeys/summary.csv`.
  - scope: `non_nu` (the 11 genes with P/LP controls) or `all` (17 genes).
  - source: `excalibr` or `brnich`.
  - sample: `vus` (ClinVar {rel} VUS), `plp`, `blb`, `blb_nonsyn` (B/LB
    without synonymous variants).
  - P/LP and B/LB use in-sample ExCALIBR-MV points (each control helped fit
    the model), as do ExCALIBR and Brnich. `<source>_oob/` repeats the
    control figures with out-of-bag ExCALIBR-MV points; ExCALIBR and Brnich
    stay in-sample there (no out-of-bag version of them exists yet).
- `fig_attribution_*.png`: per gene, each readout's mean signed share of the
  ExCALIBR-MV evidence (right of 0: toward pathogenic; left: toward benign),
  for VUS with pathogenic and with benign evidence and for P/LP and B/LB
  controls with evidence in their own direction. Readouts ordered by how many
  genes have them; activity in reds, abundance in blues (KRAS's extra
  abundance readouts in purples), interaction in green.
- `figures_non_nu/<source>_to_mv_panels.png`: ExCALIBR or main Brnich ->
  ExCALIBR-MV (in-sample) for the 11 genes with P/LP controls; panels a P/LP,
  b B/LB, c VUS.
- `checks.json`, `oob_check.json`: internal consistency checks.

## Columns

Points: positive = pathogenic (PS3), negative = benign (BS3); Supporting 1,
Moderate 2, Strong 4, Very Strong 8. Dictionary columns are JSON keyed by
readout (e.g. `abundance_HSP90i`), measured readouts only. Logs are natural
logs.

| column | meaning |
|---|---|
| `gene`, `protein_variant`, `consequence` | gene; protein change (e.g. `p.Ala334=`); synonymous / missense / nonsense |
| `mv_points` | ExCALIBR-MV points: 5th percentile of log LR+ over 100 bootstrap fits against the pathogenic thresholds, 95th percentile against the benign thresholds (Tavtigian et al.), at the gene's prior |
| `mv_points_p10` ... `mv_points_p45` | the same with less conservative percentiles: `mv_points_p10` uses the 10th percentile against the pathogenic thresholds and the 90th against the benign, and so on in steps of 5 (`mv_points` is the 5th / 95th) |
| `mv_points_median_lr` | the same from the median LR+ |
| `mv_points_oob`, `mv_n_oob_fits` | the same from only the fits that left the variant out, and how many; differs from `mv_points` only for controls |
| `mv_evidence_code` | PS3 / BS3 strength of `mv_points` |
| `excalibr_combined_points` | ExCALIBR, readouts calibrated separately and combined: the strongest when they agree in direction, 0 when they conflict |
| `excalibr_points` | {{readout: ExCALIBR points}} |
| `mv_log_lr_p5` ... `mv_log_lr_p95` | percentiles of log LR+ over the fits, every 5 (`mv_log_lr_p50` is the median) |
| `mv_log_lr_combined` | the log LR+ `mv_points` is based on: the 5th percentile if above 0, the 95th if below 0, otherwise 0 |
| `mv_lr_plus` | `mv_log_lr_combined` as an LR+ (nudged by at most 0.002 on the log scale for the few variants exactly at a threshold, to agree with `mv_points`) |
| `mv_prior_median` | the gene's prior probability of pathogenicity (median over the fits) |
| `mv_posterior` | posterior from `mv_lr_plus` and `mv_prior_median` |
| `mv_shapley_share` | {{readout: share}}: abs(contribution) / sum of abs(contributions) |
| `mv_shapley` | {{readout: contribution}} to `mv_log_lr_combined` (+ toward pathogenic, - toward benign), averaged over all combinations of the other readouts, which are removed from the fitted model (no refit); sums to `mv_log_lr_combined` |
| `mv_loo` | {{readout: change}}: `mv_log_lr_combined` minus its value without that readout |
| `brnich_points`, `brnich_code` | Brnich et al. (2020) evidence from the gene's strongest readout the variant was measured in (`Not measured`: in no usable readout; `Not computable`: the gene has no P/LP controls). Each readout on its own: z-scored against the gene's synonymous variants; normal abs(z) <= 2, abnormal abs(z) >= 3, otherwise intermediate (no evidence); an OddsPath for each bin from the controls measured in that readout, +1 pseudocount only to a zero count (one misclassified variant per class when necessary, as the IGVF Pillar Project); at most Supporting with 10 or fewer controls; abnormal gives only pathogenic and normal only benign evidence. Readouts are ranked per gene by the evidence their OddsPaths reach (readouts with 11 or more controls first, then abnormal points + abs(normal points), then the number of variants the readout gives evidence to, then the OddsPaths), following Calhoun et al. (2026); all readouts are eligible (`brnich_readouts.csv`) |
| `brnich_readout`, `brnich_bin`, `brnich_oddspath` | the readout used, the variant's bin in it and that bin's OddsPath |
| `brnich_readout_points` | {{readout: points}} from every usable readout the variant was measured in |
| `brnich_missensecontrols_...` | the same with P/LP and B/LB controls restricted to missense variants (its own readout ranking) |
| `is_nu` | gene has no P/LP controls |
| `fit_clinvar_release` | ClinVar release of the fits' controls |
| `fit_control_label` | P/LP or B/LB if the variant was a control in the fits |
| `is_vus_2025`, `is_vus_2026` | a nucleotide variant of the protein variant is ClinVar "Uncertain significance" in that release |
| `clinvar_sig_2025`, `clinvar_star_2025`, `clinvar_sig_2026`, `clinvar_star_2026` | ClinVar significance and review status (different values across the variant's nucleotide variants joined by ` | `) |
| `sample_PLP`, `sample_BLB`, `sample_gnomAD`, `sample_synonymous` | the groups of variants ExCALIBR-MV was fitted to |
| `mv_fitted` | in at least one of those groups |
| `mapped_hgvs_p`, `input_consequence` | protein change with its RefSeq protein; consequence as given in the input |
| `scores` | {{readout: score}} as used in the fits (activity on a log10 scale) |
| `syn_z` | {{readout: z-score}} against the gene's synonymous variants |
"""


def column_order(cols):
    """The tables' column order: identity, points, LR+ / prior / posterior,
    readout contributions, Brnich (main setting first), then labels, samples
    and data. Columns not listed keep their order at the end."""
    brnich = [f"{pre}_{c}" for _, pre in BRNICH_SETTINGS
              for c in ("points", "code", "readout", "bin", "oddspath", "readout_points")]
    order = (["gene", "protein_variant", "consequence"]
             + ["mv_points"] + [f"mv_points_p{q}" for q in range(10, 50, 5)]
             + ["mv_points_median_lr", "mv_points_oob", "mv_n_oob_fits", "mv_evidence_code",
                "excalibr_combined_points", "excalibr_points"]
             + [f"mv_log_lr_p{p}" for p in LOG_LR_PERCENTILES] + ["mv_log_lr_combined", "mv_lr_plus",
                "mv_prior_median", "mv_posterior"]
             + ["mv_shapley_share", "mv_shapley", "mv_loo"]
             + brnich
             + ["is_nu", "fit_clinvar_release", "fit_control_label", "is_vus_2025", "is_vus_2026", "clinvar_sig_2025", "clinvar_star_2025", "clinvar_sig_2026",
                "clinvar_star_2026", "sample_PLP", "sample_BLB", "sample_gnomAD",
                "sample_synonymous", "mv_fitted", "mapped_hgvs_p", "input_consequence", "scores", "syn_z"])
    cols = list(cols)
    return [c for c in order if c in cols] + [c for c in cols if c not in order]


def _gene_rows_job(key, meta):
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        return key, gene_rows(key, meta)


def _labelseq_input_cached():
    """build_labelseq_dataframe, cached on disk by its source file and the
    code that builds it (not the rest of labelseq.py)."""
    import hashlib
    import inspect
    import pickle
    from src.assay_calibration.multivariate_data import labelseq as LS
    src = Path(LS.DEFAULT_DATA_PATH)
    st = src.stat()
    h = hashlib.md5(f"{src}|{st.st_size}|{st.st_mtime}|fill={LS.fill_annotation_default()}".encode())
    for fn in (LS.build_labelseq_dataframe, LS.fill_nucleotide_annotation, LS.fill_annotation_default,
               LS._parse_first_hgvs_c):
        h.update(inspect.getsource(fn).encode())
    h.update(repr((LS.VEP_CONSEQUENCE_MAPPING, LS._NUCLEOTIDE_ANNOTATION_PREFIXES,
                   LS._NUCLEOTIDE_ANNOTATION_COLUMNS)).encode())
    f = LABELSEQ_OUTPUT_DIR / "cache" / f"labelseq_input_{h.hexdigest()}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    with contextlib.redirect_stdout(io.StringIO()):
        df = LS.build_labelseq_dataframe()
    f.parent.mkdir(parents=True, exist_ok=True)
    for old in f.parent.glob("labelseq_input_*.pkl"):
        old.unlink()
    tmp = f.with_name(f.name + f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(df))
    os.replace(tmp, f)
    return df


GZIP = {"method": "gzip", "compresslevel": 6}  # near level 9's size, about twice as fast
WIDE_PKL = LABELSEQ_OUTPUT_DIR / "cache" / "wide.pkl"  # the table stage's wide table, for write_long_table
LONG_STAMP = LABELSEQ_OUTPUT_DIR / "cache" / "long_from_wide.md5"  # which wide table the input table was built from


def write_long_table(genes=None):
    """labelseq_input_with_evidence.tsv.gz: the LABEL-seq input with the wide
    table's per-variant columns appended (the input keeps its own gene,
    ClinVar and consequence columns). Built by the bundle stage from the last
    table stage, so column changes don't rewrite these 1.4M rows. genes:
    the table's genes (default: every model of the P-KNN prep)."""
    from mv_analysis import variant_tables as V
    V._labelseq_input = functools.lru_cache(maxsize=1)(_labelseq_input_cached)
    wide = pd.read_pickle(WIDE_PKL)
    longs = []
    for key, gene in ([(g, g) for g in genes] if genes else [(k, m["gene"]) for k, m in labelseq_models()]):
        r = wide[wide["gene"] == gene.upper()]
        df_in, _, pkey = V.input_table(gene, {"labelseq"})
        drop = list(dict.fromkeys(["gene", "mapped_hgvs_p", "input_consequence"] + \
            [c for c in r.columns if c in df_in.columns and c != "protein_variant"]))
        longs.append(df_in.assign(protein_variant=pkey.to_numpy())
                     .merge(r.drop(columns=drop), on="protein_variant", how="left", validate="many_to_one"))
        assert len(longs[-1]) == len(df_in), f"{key}: the input-joined table changed the input's row count"
    pd.concat(longs, ignore_index=True).to_csv(LONG, sep="\t", index=False, compression=GZIP)
    LONG_STAMP.write_text(_wide_digest())
    print(f"[bundle] input-joined -> {LONG}", flush=True)


def _wide_digest():
    import hashlib
    return hashlib.md5(WIDE_PKL.read_bytes()).hexdigest()


def stage_table(workers=6):
    from mv_analysis import variant_tables as V
    warnings.filterwarnings("ignore")
    V._labelseq_input = functools.lru_cache(maxsize=1)(_labelseq_input_cached)
    LABELSEQ_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # per-model scoring in parallel (each re-scores ~10k variants with its stored fits)
    done = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_gene_rows_job, k, m) for k, m in labelseq_models()]
        for f in as_completed(futs):
            k, res = f.result()
            done[k] = res
            print(f"[table] {k}: {len(res[0]):,} variants scored ({len(done)}/{len(futs)})", flush=True)
    rows, pats, checks = [], [], {}
    for key, m in labelseq_models():
        r, p = done[key]
        df_in, _, _ = V.input_table(m["gene"], {"labelseq"})
        lab = _labels(df_in)
        r = r.join(lab, on="protein_variant")
        for rel in ("2025", "2026"):
            r[f"is_vus_{rel}"] = r[f"is_vus_{rel}"].fillna(False).astype(bool)
        r = r[column_order(r.columns)]
        rows.append(r)
        pats.append(p)
        checks[key] = _check_against_archive(key, m, r)
    wide = pd.concat(rows, ignore_index=True)
    wide = wide[column_order(wide.columns)]
    wide.to_csv(WIDE, sep="\t", index=False, compression=GZIP)
    WIDE_PKL.parent.mkdir(parents=True, exist_ok=True)
    wide.to_pickle(WIDE_PKL)
    pats = pd.concat(pats, ignore_index=True)
    pats[["gene", "controls"] + [c for c in pats.columns if c not in ("gene", "controls")]] \
        .to_csv(LABELSEQ_OUTPUT_DIR / "brnich_readouts.csv", index=False)
    print(f"[table] {len(wide):,} variants -> {WIDE}", flush=True)
    (LABELSEQ_OUTPUT_DIR / "checks.json").write_text(json.dumps(checks, indent=1))
    (LABELSEQ_OUTPUT_DIR / "README.md").write_text(_readme())
    bad = {k: v for k, v in checks.items() if any(isinstance(x, dict) and x.get("mismatch") for x in v.values())}
    print(f"[table] checks: {len(checks) - len(bad)}/{len(checks)} models agree with the archive"
          + (f"; MISMATCHES: {json.dumps(bad)}" if bad else ""), flush=True)
    return wide


def _check_against_archive(key, meta, r):
    """The archived full-panel outputs (strength_points.csv: in-sample joint
    and independent points of the controls; the VUS reclassification CSV)
    against this table."""
    from mv_analysis.variant_tables import labelseq_protein_key
    out = {}
    sp = pd.read_csv(ARCHIVE_FIGURES / "strength" / "strength_points.csv", low_memory=False)
    sp = sp[(sp["key"] == key) & sp["sample"].isin(["P/LP", "B/LB"])].copy()
    sp["protein_variant"] = sp["variant"].map(labelseq_protein_key)
    t = r.set_index("protein_variant")
    if len(sp):
        j = sp.join(t[["mv_points", "excalibr_combined_points"]], on="protein_variant")
        out["controls_mv_points"] = dict(n=len(j), mismatch=int((j["joint_points"] != j["mv_points"]).sum()))
        out["controls_excalibr_points"] = dict(n=len(j), mismatch=int(
            (j["indep_points"] != j["excalibr_combined_points"].fillna(0)).sum()))
    v = pd.read_csv(ARCHIVE_FIGURES / "vus_reclassification" / "functional_true_clinvar_vus_points.csv")
    v = v[(v["gene_set"] == "labelseq") & (v["gene"] == meta["gene"].lower())]
    if len(v):
        j = v.join(t[["mv_points", "excalibr_combined_points"]], on="variant_key", rsuffix="_t")
        out["vus_mv_points"] = dict(n=len(j), missing=int(j["mv_points"].isna().sum()),
                                    mismatch=int(((j["our_points"] != j["mv_points"]) & j["mv_points"].notna()).sum()))
        out["vus_excalibr_points"] = dict(n=len(j), mismatch=int(
            ((j["indep_points"] != j["excalibr_combined_points"].fillna(0)) & j["mv_points"].notna()).sum()))
    return out


# ---------------------------------------------------------------- stage: validation

def stage_validation():
    """ARCHIVED with the multi-readout Brnich (needs its brnich_readouts
    column; last output in archive_multireadout_brnich_112326/).
    Full-readout Brnich (every readout of the gene's main-setting set
    measured) per gene, both region rules and both control sets, with the
    earlier CSV's always-+1 pseudocount and the manuscript's +1-if-zero, next
    to that CSV's values."""
    from mv_analysis import brnich_regions as B
    from mv_analysis.mv_cockpit import BRNICH_TO_EXCALIBR
    wide = pd.read_csv(WIDE, sep="\t", low_memory=False)
    old = pd.read_csv(OLD_BRNICH_CSV)
    old["gene"] = old["gene"].replace(BRNICH_TO_EXCALIBR)
    old = old.set_index("gene")
    recs = []
    for gene, g in wide.groupby("gene"):
        z = g["syn_z"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
        dims = sorted({r for s in g["brnich_readouts"].dropna() for r in s.split(";")})
        Z = np.array([[d.get(r, np.nan) for r in dims] for d in z], float)
        full = ~np.isnan(Z).any(1) if len(dims) else np.zeros(len(g), bool)
        plp, blb = g["sample_PLP"].to_numpy(bool), g["sample_BLB"].to_numpy(bool)
        mis = (g["consequence"] == "missense").to_numpy()
        for rule in ("all", "any"):
            reg = B.regions(Z[full], rule) if full.any() else np.array([], object)
            for ctrl in ("all", "missense"):
                keep = mis if ctrl == "missense" else np.ones(len(g), bool)
                p_, b = plp & keep, blb & keep
                for pc in ("always", "if_zero"):
                    st = B.pattern_oddspath(reg[(p_ | b)[full]], p_[full][(p_ | b)[full]], b[full][(p_ | b)[full]],
                                            int((reg == "abnormal").sum()), int((reg == "normal").sum()), pc)
                    rec = dict(gene=gene, readouts=";".join(dims), n_readouts=len(dims), rule=rule, controls=ctrl,
                               pseudocount=pc, **{k: st[k] for k in ("n_plp", "n_blb", "plp_normal", "blb_normal",
                                                                     "plp_abnormal", "blb_abnormal",
                                                                     "oddspath_abnormal", "oddspath_normal")})
                    if gene in old.index:
                        o = old.loc[gene]
                        sfx = "missense" if ctrl == "missense" else "all"
                        rec.update(old_mode=o["mode"], old_n_path=o["n_path"],
                                   old_n_benign=o["n_benign_missense" if ctrl == "missense" else "n_benign_all"],
                                   old_n_path_inside=o["n_path_inside"], old_n_path_outside=o["n_path_outside"],
                                   old_oddspath_abnormal=o[f"op_outside_{sfx}"], old_oddspath_normal=o[f"op_inside_{sfx}"],
                                   old_code_abnormal=o[f"evidence_outside_{sfx}"], old_code_normal=o[f"evidence_inside_{sfx}"])
                    recs.append(rec)
    out = pd.DataFrame(recs)
    out.to_csv(LABELSEQ_OUTPUT_DIR / "brnich_validation.csv", index=False)
    print(f"[validation] -> {LABELSEQ_OUTPUT_DIR / 'brnich_validation.csv'}", flush=True)
    return out


# ---------------------------------------------------------------- stage: sankeys

TIERS = [  # (label, lo, hi), most pathogenic first
    ("Very Strong (+8)", 8, 8), ("Strong (+4 to +7)", 4, 7), ("Moderate (+2, +3)", 2, 3), ("Supporting (+1)", 1, 1),
    ("No evidence (0)", 0, 0),
    ("Supporting (-1)", -1, -1), ("Moderate (-2, -3)", -3, -2), ("Strong (-4 to -7)", -7, -4), ("Very Strong (-8)", -8, -8)]
NOT_COMPUTABLE = "Not computable"
NOT_MEASURED = "Not measured"
SAMPLES = {  # name -> (label, row filter, controls?)
    "vus": ("VUS", lambda w: w[VUS_COL], False),
    "plp": ("P/LP", lambda w: w["sample_PLP"], True),
    "blb": ("B/LB", lambda w: w["sample_BLB"], True),
    "blb_nonsyn": ("B/LB non-synonymous", lambda w: w["sample_BLB"] & (w["consequence"] != "synonymous"), True),
}
SOURCES = {  # name -> (header, column, NaN means)
    "excalibr": ("ExCALIBR", "excalibr_combined_points", "no evidence"),
    "brnich": ("Brnich et al.", f"{BRNICH_MAIN}_points", NOT_COMPUTABLE),
}


def _tier_colors():
    from mv_analysis.sankey_plot_flat import STRENGTH_COLOR
    c = {t[0]: STRENGTH_COLOR.get(t[1], "#e0e0e0") for t in TIERS}
    c["No evidence (0)"] = "#e0e0e0"
    c[NOT_COMPUTABLE] = "#ffffff"
    c[NOT_MEASURED] = "#f4f4f4"
    return c


def to_tier(points, nan_as, nan_labels=None):
    """Tier label per value; a missing value is `nan_as` (or, with
    `nan_labels`, that row's label, e.g. a Brnich code "Not measured")."""
    p = pd.Series(points, dtype=float)
    out = pd.Series(nan_as if nan_as == NOT_COMPUTABLE else "No evidence (0)", index=p.index, dtype=object)
    if nan_labels is not None:
        lab = pd.Series(nan_labels, index=p.index)
        ok = p.isna() & lab.isin([NOT_COMPUTABLE, NOT_MEASURED])
        out[ok] = lab[ok]
    q = p.round().clip(-8, 8)
    for name, lo, hi in TIERS:
        out[(q >= lo) & (q <= hi)] = name
    return out


def _source_tier(sub, col, nan_as):
    """Tiers of a sankey source column; Brnich's missing values keep their
    code (Not computable / Not measured)."""
    code = col[: -len("_points")] + "_code" if col.endswith("_points") else None
    if nan_as == NOT_COMPUTABLE and code in sub.columns:
        return to_tier(sub[col], nan_as, sub[code])
    return to_tier(sub[col] if nan_as == NOT_COMPUTABLE else sub[col].fillna(0), nan_as)


def _draw_sankey(ax, src_tier, tgt_tier, left, right):
    """One sankey on `ax`; returns (flow counts, tier order)."""
    from mv_analysis.sankey_plot_flat import plot_categorical_sankey
    order = [t[0] for t in TIERS] + [NOT_MEASURED, NOT_COMPUTABLE]
    flow = (pd.DataFrame({"source": src_tier.to_numpy(), "target": tgt_tier.to_numpy()})
            .groupby(["source", "target"]).size().reset_index(name="count"))
    colors = _tier_colors()
    plot_categorical_sankey(flow, order, order, colors, colors, ax=ax, source_fontsize=9, target_fontsize=9,
                            show_target_counts=True, gap_frac=0.012, min_frac=0.015, gradient=True)
    for x, h in ((0.0, left), (1.0, right)):
        ax.text(x, -0.035, h, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=11,
                fontweight="bold")
    return flow, order


def sankey_figure(src_tier, tgt_tier, left, right, out_stem, exts=("pdf", "png"), flows=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    flow, order = _draw_sankey(ax, src_tier, tgt_tier, left, right)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        fig.savefig(f"{out_stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    if flows:
        (flow.pivot_table(index="source", columns="target", values="count", fill_value=0)
         .reindex(index=order, columns=order, fill_value=0).rename_axis(index=left, columns=right)
         .to_csv(f"{out_stem}_flows.csv"))


FIG_DIR = LABELSEQ_OUTPUT_DIR / "figures_non_nu"
FIG_PANELS = (("plp", "P/LP"), ("blb", "B/LB"), ("vus", "VUS"))


def _fit_xlim_to_labels(fig, ax, pad=0.01):
    """Shrink the sankey's fixed x margins to the extent of its labels."""
    for _ in range(3):  # label widths in data units change with the limits
        fig.canvas.draw()
        r, inv = fig.canvas.get_renderer(), ax.transData.inverted()
        xs = [0.0, 1.0]
        for t in ax.texts:
            bb = t.get_window_extent(r)
            xs += [inv.transform((bb.x0, bb.y0))[0], inv.transform((bb.x1, bb.y1))[0]]
        ax.set_xlim(min(xs) - pad, max(xs) + pad)


def stage_figures():
    """figures_non_nu/<source>_to_mv_panels.png: ExCALIBR or main Brnich ->
    ExCALIBR-MV (in-sample) for the 11 genes with P/LP controls, panels a P/LP,
    b B/LB, c VUS; each panel letter at its panel's left edge, level with its
    title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wide = pd.read_csv(WIDE, sep="\t", low_memory=False)
    w = wide[~wide["is_nu"]]
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIG_DIR.glob("*.png"):
        old.unlink()
    for src in ("excalibr", "brnich"):
        left, col, nan_as = SOURCES[src]
        fig, axes = plt.subplots(1, len(FIG_PANELS), figsize=(6.5 * len(FIG_PANELS), 7.5))
        for ax, (smp, title) in zip(axes, FIG_PANELS):
            sub = w[SAMPLES[smp][1](w).astype(bool)]
            _draw_sankey(ax, _source_tier(sub, col, nan_as), to_tier(sub["mv_points"], "no evidence"), left,
                         "ExCALIBR-MV")
            ax.set_title(f"{title} (n = {len(sub):,})", fontsize=13, fontweight="bold", pad=10)
        for ax in axes:
            _fit_xlim_to_labels(fig, ax)
        fig.tight_layout(w_pad=1.0)
        fig.canvas.draw()
        r, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
        for ax, letter in zip(axes, "abc"):
            x0 = ax.get_tightbbox(r).x0
            tb = ax.title.get_window_extent(r)
            fx, fy = inv.transform((x0, (tb.y0 + tb.y1) / 2))
            fig.text(fx, fy, letter, ha="left", va="center", fontsize=18, fontweight="bold")
        fig.savefig(FIG_DIR / f"{src}_to_mv_panels.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"[figures] -> {FIG_DIR}", flush=True)


def _summary(src, tgt):
    s, t = pd.Series(src, dtype=float), pd.Series(tgt, dtype=float)
    return dict(n=len(s), source_not_computable=int(s.isna().sum()),
                source_any=int((s.fillna(0) != 0).sum()), target_any=int((t != 0).sum()),
                source_pathogenic=int((s > 0).sum()), target_pathogenic=int((t > 0).sum()),
                source_benign=int((s < 0).sum()), target_benign=int((t < 0).sum()),
                source_moderate_plus=int((s.abs() >= 2).sum()), target_moderate_plus=int((t.abs() >= 2).sum()),
                gained=int(((s.fillna(0) == 0) & (t != 0)).sum()), lost=int(((s.fillna(0) != 0) & (t == 0)).sum()),
                direction_flip=int((s * t < 0).sum()))


def stage_sankeys(sources=None, scopes=("non_nu", "all"), oob_label=" (out-of-bag)"):
    """Every sankey (or only those of `sources`, keys of SOURCES; summary.csv
    keeps the other sources' rows) and, unless `sources` leaves it out, the
    attribution figures ("attribution"). scopes: non_nu (11 genes with P/LP)
    and/or all (17 genes); oob_label: the out-of-bag target's header suffix
    (paper picks at q != 5: out-of-bag points exist at p5/p95 only)."""
    wide = pd.read_csv(WIDE, sep="\t", low_memory=False)
    out_dir = LABELSEQ_OUTPUT_DIR / "sankeys"
    run = dict(SOURCES) if not sources else {k: v for k, v in SOURCES.items() if k in sources}
    figures = not sources or "attribution" in sources
    summ = []
    for scope in scopes:
        w = wide[~wide["is_nu"]] if scope == "non_nu" else wide
        for sname, (slabel, filt, controls) in SAMPLES.items():
            sub = w[filt(w).astype(bool)]
            for mv_col, mv_tag in (("mv_points", ""), ("mv_points_oob", "_oob")):
                if mv_tag and not controls:
                    continue  # VUS are never in a sample: out-of-bag = in-sample
                for src, (left, col, nan_as) in run.items():
                    stem = out_dir / scope / (f"{src}{mv_tag}") / f"{sname}_{src}_to_mv{mv_tag}"
                    s = sub[col] if nan_as == NOT_COMPUTABLE else sub[col].fillna(0)
                    sankey_figure(_source_tier(sub, col, nan_as), to_tier(sub[mv_col], "no evidence"), left,
                                  "ExCALIBR-MV" + (oob_label if mv_tag else ""), stem)
                    summ.append(dict(scope=scope, sample=slabel, source=left, target_points=mv_col,
                                     **_summary(s, sub[mv_col])))
        if figures:
            _attribution_figure(w, LABELSEQ_OUTPUT_DIR / f"fig_attribution_{scope}", readout_order(wide))
    summ = pd.DataFrame(summ)
    f = out_dir / "summary.csv"
    if sources and f.exists():
        keep = pd.read_csv(f)
        labels = {v[0] for v in run.values()}
        summ = pd.concat([keep[~keep["source"].isin(labels) & keep["source"].isin([v[0] for v in SOURCES.values()])],
                          summ], ignore_index=True)
    summ.to_csv(f, index=False)
    print(f"[sankeys] {len(summ)} figures -> {out_dir}", flush=True)


# Readout colours by family: activity reds, abundance blues (KRAS's extra
# abundance readouts purples), interaction greens; the untreated readout
# darkest, treatments lighter. Unlisted readouts get a shade of their family.
READOUT_COLORS = {"activity_No_treatment": "#cb181d", "activity_SerumStarve": "#fc9272",
                  "abundance_No_treatment": "#08519c", "abundance_HSP90i": "#4292c6", "abundance_DMSO": "#9ecae1",
                  "abundance_CIAR": "#54278f", "abundance_LZTR1ko": "#8c6bb1", "abundance_LZTR1koCIAR": "#bcbddc",
                  "interaction_LZTR1": "#31a354"}
_FAMILY_CMAPS = {"activity": "Reds", "abundance": "Blues", "interaction": "Greens"}


def readout_order(w):
    """Readouts by how many genes measure them, then by how many variants."""
    genes, variants = {}, {}
    for gene, v in zip(w["gene"], w["mv_shapley"]):
        if isinstance(v, str):
            for r in json.loads(v):
                genes.setdefault(r, set()).add(gene)
                variants[r] = variants.get(r, 0) + 1
    return sorted(genes, key=lambda r: (-len(genes[r]), -variants[r], r))


def readout_colors(readouts):
    import matplotlib
    out, extra = {}, {}
    for r in readouts:
        if r in READOUT_COLORS:
            out[r] = READOUT_COLORS[r]
        else:
            extra.setdefault(r.split("_", 1)[0], []).append(r)
    for fam, rs in extra.items():
        cmap = matplotlib.colormaps[_FAMILY_CMAPS.get(fam, "Greys")]
        for r, x in zip(rs, np.linspace(0.75, 0.35, len(rs))):
            out[r] = matplotlib.colors.to_hex(cmap(x))
    return out


def _signed_shares(col):
    """Per variant {readout: signed share}: Shapley term / sum of abs(terms)
    over the measured readouts (+ toward pathogenic, - toward benign; the
    absolute shares sum to 1)."""
    out = []
    for v in col.dropna():
        d = json.loads(v)
        tot = sum(abs(x) for x in d.values())
        if tot > 0:
            out.append({r: x / tot for r, x in d.items()})
    return out


def _attribution_figure(w, stem, readouts=None):
    """Per gene: each readout's mean signed share of the joint-model evidence
    (Shapley term / sum of abs(terms); right = toward pathogenic, left =
    toward benign), for VUS with pathogenic and with benign evidence and for
    P/LP and B/LB controls with evidence in their own direction. Readouts
    pushing against a variant's call show up on the other side of 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = w["mv_points"]
    groups = [("VUS, pathogenic evidence", w[VUS_COL] & (pts > 0)),
              ("VUS, benign evidence", w[VUS_COL] & (pts < 0)),
              ("P/LP, pathogenic evidence", w["sample_PLP"] & (pts > 0)),
              ("B/LB, benign evidence", w["sample_BLB"] & (pts < 0))]
    genes = sorted(w["gene"].unique())
    readouts = readouts or readout_order(w)  # most common first, stacked nearest 0
    col = readout_colors(readouts)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 0.35 * len(genes) + 1.8), sharey=True)
    for ax, (title, mask) in zip(axes, groups):
        g = w[mask.astype(bool)]
        for i, gene in enumerate(genes):
            sh = _signed_shares(g.loc[g["gene"] == gene, "mv_shapley"])
            if not sh:
                continue
            mean = pd.DataFrame(sh).fillna(0).mean()
            right = left = 0.0
            for r in readouts:
                x = float(mean.get(r, 0.0))
                if x > 0:
                    ax.barh(i, x, left=right, color=col[r], edgecolor="white", lw=0.5)
                    right += x
                elif x < 0:
                    ax.barh(i, x, left=left, color=col[r], edgecolor="white", lw=0.5)
                    left += x
            ax.text(1.04, i, f"n={len(sh)}", va="center", fontsize=7)
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-1.05, 1.3)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel("mean signed share of the evidence\n(< 0 toward benign, > 0 toward pathogenic)", fontsize=8)
    axes[0].set_yticks(range(len(genes)))
    axes[0].set_yticklabels(genes, fontsize=8)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[r]) for r in readouts]
    fig.legend(handles, readouts, loc="lower center", ncol=len(readouts), fontsize=8, frameon=False,
               handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main

# The main download: the two tables and the in-sample ExCALIBR / main Brnich
# -> ExCALIBR-MV sankeys for VUS, P/LP and B/LB. Its README is README with this
# Files section.
MAIN_SOURCES, MAIN_SAMPLES = ("excalibr", "brnich"), ("vus", "plp", "blb")
README_MAIN_FILES = """## Files

- `labelseq_variant_table.tsv.gz`: one row per gene and protein variant.
- `labelseq_input_with_evidence.tsv.gz`: the LABEL-seq input (one row per
  variant, assay and treatment) with the columns below appended.
- `sankeys/<scope>/<source>/<sample>_<source>_to_mv.png` (and `.pdf`; flows
  as `_flows.csv`): flows from ExCALIBR or Brnich to ExCALIBR-MV.
  - scope: `all` (17 genes) or `non_nu` (the 11 genes with P/LP controls).
  - source: `excalibr`, or `brnich` (main Brnich setting).
  - sample: `vus` (ClinVar {rel} VUS), `plp`, `blb`.
  - All three methods use in-sample points: P/LP and B/LB controls helped
    calibrate each method.
- `figures_non_nu/<source>_to_mv_panels.png`: ExCALIBR or main Brnich ->
  ExCALIBR-MV (in-sample) for the 11 genes with P/LP controls; panels a P/LP,
  b B/LB, c VUS.

"""


def _readme(main=False, picks=None):
    """README.md (main: the main download's). picks (labelseq_paper's
    picks_resolved.json): the release on the paper picks -- the 11 genes with
    P/LP controls, one picked model each at its own percentiles."""
    text = README.format(fits=LABELSEQ_FITS_DIR, pknn=LABELSEQ_PKNN_DIR, rel=LABELSEQ_CLINVAR_RELEASE)
    if main:
        a, b = text.index("## Files"), text.index("## Columns")
        text = text[:a] + README_MAIN_FILES.format(rel=LABELSEQ_CLINVAR_RELEASE) + text[b:]
    return _readme_picks(text, picks) if picks else text


def _readme_picks(text, picks):
    """README text for the release on the paper picks (see _readme)."""
    def sub(a, b):
        nonlocal text
        assert a in text, f"README template changed: {a[:60]!r}"
        text = text.replace(a, b)
    models = "\n".join(f"| {g.upper()} | {'staged' if s['pool'] else 'standard'} K{s['K']} | {s['q']:g} | {s['q_ben']:g} |"
                       for g, s in picks["genes"].items())
    a, b = text.index("2. **Genes without P/LP controls**"), text.index("## Files")
    text = text[:a] + (
        "2. **Models.** One ExCALIBR-MV model per gene, the LABEL-seq paper picks "
        f"({picks.get('status') or 'see the paper'}). Points use the q-th percentile of log LR+ over the bootstrap fits "
        "against the pathogenic thresholds and the q_ben-th against the benign ones (`mv_q`, `mv_q_ben`). "
        "Out-of-bag points exist only at the 5th / 95th percentiles, for the controls.\n\n"
        "| gene | model | q | q_ben |\n|---|---|---|---|\n" + models + "\n\n") + text[b:]
    for line in ("- `archive_multireadout_brnich_112326/`: the earlier multi-readout Brnich\n"
                 "  (its columns, sankeys and comparison with `LABELseq_brnich.csv`).\n",):
        if line in text:
            text = text.replace(line, "")
    for old in ("  - scope: `non_nu` (the 11 genes with P/LP controls) or `all` (17 genes).",
                "  - scope: `all` (17 genes) or `non_nu` (the 11 genes with P/LP controls)."):
        if old in text:
            text = text.replace(old, "  - scope: `non_nu` (the 11 genes with P/LP controls).")
    text = text.replace("- `checks.json`, `oob_check.json`: internal consistency checks.",
                        "- `checks.json`: internal consistency checks.")
    sub("| `mv_points` | ExCALIBR-MV points: 5th percentile of log LR+ over 100 bootstrap fits against the pathogenic "
        "thresholds, 95th percentile against the benign thresholds (Tavtigian et al.), at the gene's prior |",
        "| `mv_points` | ExCALIBR-MV points: the `mv_q`-th percentile of log LR+ over the gene's bootstrap fits against the "
        "pathogenic thresholds, the `mv_q_ben`-th against the benign thresholds (Tavtigian et al.), at the gene's prior |\n"
        "| `mv_model`, `mv_q`, `mv_q_ben` | the gene's picked model (standard or staged all-assayed, K components) and its "
        "percentiles |\n"
        "| `mv_points_p5` | the same at the 5th / 95th percentiles |")
    sub("| `mv_points_oob`, `mv_n_oob_fits` | the same from only the fits that left the variant out, and how many; "
        "differs from `mv_points` only for controls |",
        "| `mv_points_oob`, `mv_n_oob_fits` | for the controls: 5th / 95th percentile points from only the fits that left "
        "the control's label out, and how many; empty for other variants |")
    sub("| `mv_log_lr_combined` | the log LR+ `mv_points` is based on: the 5th percentile if above 0, the 95th if below 0, "
        "otherwise 0 |",
        "| `mv_log_lr_combined` | the log LR+ `mv_points` is based on: the `mv_q`-th percentile if above 0, the "
        "`mv_q_ben`-th if below 0, otherwise 0 |")
    sub("| `is_nu` | gene has no P/LP controls |",
        "| `is_nu` | gene has no P/LP controls (always false here) |\n"
        "| `in_standard_rows` | among the rows of the standard (labelled + gnomAD + synonymous) scoreset |")
    sub("| `sample_PLP`, `sample_BLB`, `sample_gnomAD`, `sample_synonymous` | the groups of variants ExCALIBR-MV was "
        "fitted to |",
        "| `sample_PLP`, `sample_BLB`, `sample_gnomAD`, `sample_synonymous` | the groups of variants ExCALIBR-MV was "
        "fitted to (a staged all-assayed model also fits its components to every assayed variant) |")
    return text


def stage_bundle(genes=None, picks=None):
    """The two downloads, beside the output directory:
    labelseq_mv_results_main_<date>.tar.gz (the tables, the in-sample
    ExCALIBR / main Brnich sankeys for VUS, P/LP and B/LB, and README_main.md
    as README.md) and labelseq_mv_results_full_<date>.tar.gz (every output).
    genes / picks: the paper picks' release (write_long_table, _readme);
    outputs it doesn't have (oob_check.json) are left out."""
    import datetime
    import tarfile
    out = LABELSEQ_OUTPUT_DIR
    if not LONG.exists() or not LONG_STAMP.exists() or LONG_STAMP.read_text() != _wide_digest():
        write_long_table(genes)
    (out / "README.md").write_text(_readme(picks=picks))
    (out / "README_main.md").write_text(_readme(main=True, picks=picks))
    tables = ["labelseq_variant_table.tsv.gz", "labelseq_input_with_evidence.tsv.gz"]
    figures = sorted(str(f.relative_to(out)) for f in FIG_DIR.glob("*.png"))
    sankeys = sorted(f.relative_to(out) for scope in ("all", "non_nu") for src in MAIN_SOURCES
                     for smp in MAIN_SAMPLES for f in (out / "sankeys" / scope / src).glob(f"{smp}_{src}_to_mv*"))
    full = ["README.md"] + tables + ["brnich_readouts.csv", "checks.json", "oob_check.json"] + \
        sorted(f.name for f in out.glob("fig_attribution_*")) + ["sankeys", FIG_DIR.name]
    full = [m for m in full if (out / m).exists()]
    tag = datetime.date.today().strftime("%m%d%y")
    for name, members in (("main", [("README_main.md", "README.md")] + [(t, t) for t in tables + list(map(str, sankeys)) + figures]),
                          ("full", [(m, m) for m in full])):
        f = out.parent / f"labelseq_mv_results_{name}_{tag}.tar.gz"
        tmp = f.with_name(f.name + ".tmp")
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for src, arc in members:
                tar.add(out / src, arcname=arc)
        os.replace(tmp, f)
        print(f"[bundle] {name}: {f} ({f.stat().st_size / 1e6:.0f} MB, {len(members)} entries)", flush=True)


EV3D_DIR = LABELSEQ_OUTPUT_DIR / "evidence_3d"
EV3D_PERCENTILES = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)  # q: q-th pct vs pathogenic, (100 - q)-th vs benign
EV3D_AXES = ("abundance_No_treatment", "abundance_HSP90i", "activity_No_treatment")


def _points_at_percentile(r, q):
    """Points from one analysis result (`MVCalibrationAnalysis.results[c]`):
    the q-th percentile of log LR+ over the fits against the pathogenic
    thresholds, the (100 - q)-th against the benign (q = 5: its `points`)."""
    L = np.asarray(r["lr_matrix"], float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(L, q, axis=0), np.nanpercentile(L, 100 - q, axis=0)
    tp, tb = np.asarray(r["tau_p_log"]), np.asarray(r["tau_b_log"])
    pts = np.zeros(L.shape[1])
    for pv in range(1, len(tp) + 1):
        pts[lo >= tp[pv - 1]] = pv
    for pv in range(1, len(tb) + 1):
        pts[hi <= tb[pv - 1]] = -pv
    return np.where(np.isfinite(lo) & np.isfinite(hi), pts, np.nan)


def stage_evidence_3d(workers=4):
    """RET: 3D scatter of the fitted variants (P/LP, B/LB, gnomAD,
    synonymous; complete cases) colored by pathogenicity points (P/LP vs
    B/LB, not phenotype-specific), a row per percentile choice and a column
    per model: the archived run's 3c_unc and 4c_unc (the one used) and the
    experimental staged-init K=6 all_assayed fit (pre-Sept-2026 fitter;
    config.staged_init_results_path), the fit behind the RET MEN2 /
    Hirschsprung phenotype figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from mv_analysis import brnich_regions as B
    from mv_analysis.comparison_methods import pknn_runs as RP
    from mv_analysis.gene_3d_evidence import _evidence_style
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS, load_gene
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    from src.assay_calibration.multivariate_analysis.visualize_fit import POINT_CMAP
    EV3D_DIR.mkdir(parents=True, exist_ok=True)
    rj = config.PAPER_RESULTS_JSON
    d, m = RP.load_prep("labelseq__ret")
    with contextlib.redirect_stdout(io.StringIO()):
        ms = config.build_ms_for_gene_cluster(m["gene_set"], m["gene"], cluster_idx=m["cluster_idx"], results_json=rj)
        an = build_gene_set_analysis(ms, "ret", rj, dataset_name=m["dataset_name"], gene_set=m["gene_set"])
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
        ms_s, an_s, cfg_s = load_gene("labelseq", "staged_init_all_assayed", "ret", n_components=6)
    ids = [str(v) for v in ms.kept_variants]
    pos_s = {str(v): i for i, v in enumerate(ms_s.kept_variants)}
    take = np.array([pos_s.get(v, -1) for v in ids])
    models = [("3c_unc", an.results["3c_unc"], None), ("4c_unc (used)", an.results[m["config"]], None),
              ("staged K=6 (experimental)", an_s.results[cfg_s], take)]
    assert m["config"] == "4c_unc"
    pts = {}
    for name, r, idx in models:
        assert np.array_equal(np.nan_to_num(_points_at_percentile(r, 5)), np.nan_to_num(np.asarray(r["points"], float))), \
            f"{name}: percentile rule does not reproduce the points"
        for q in EV3D_PERCENTILES:
            p = _points_at_percentile(r, q)
            pts[(name, q)] = p if idx is None else np.where(idx >= 0, p[np.maximum(idx, 0)], np.nan)
    assert np.array_equal(np.nan_to_num(pts[("4c_unc (used)", 5)]), np.nan_to_num(np.asarray(d["mv_points"], float)))
    names = [B.readout_name(n) for n in ms.dataset_names]
    X = np.asarray(ms.scores, float)[:, [names.index(a) for a in EV3D_AXES]]
    sa = np.asarray(ms._sample_assignments, bool)
    plp, other = sa[:, 0], sa[:, 1:4].any(1) & ~sa[:, 0]
    complete = ~np.isnan(X).any(1) & (take >= 0)
    lims = [(np.nanmin(X[complete, k]), np.nanmax(X[complete, k])) for k in range(3)]
    norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
    nr, nc = len(EV3D_PERCENTILES), len(models)
    fig = plt.figure(figsize=(4.4 * nc, 4.2 * nr))
    gs = fig.add_gridspec(nr, nc, hspace=0.12, wspace=0.0, top=0.978, bottom=0.005)
    rows = []
    for i, q in enumerate(EV3D_PERCENTILES):
        for j, (name, _, _) in enumerate(models):
            p = pts[(name, q)]
            ax = fig.add_subplot(gs[i, j], projection="3d")
            for mask, marker, ec in ((other & complete, "o", None), (plp & complete, "^", "k")):
                face, edge, size = _evidence_style(np.nan_to_num(p[mask]), norm, 8)
                ax.scatter(*X[mask].T, c=face, edgecolors=ec if ec else edge, linewidths=0.6 if ec else 0.3,
                           s=size * (1.6 if ec else 1), marker=marker, depthshade=False)
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
            ax.view_init(elev=20, azim=-60)
            ax.set_xlabel("abundance", fontsize=7, labelpad=-6); ax.set_ylabel("abundance HSP90i", fontsize=7, labelpad=-6)
            ax.set_zlabel("activity (log10)", fontsize=7, labelpad=-6)
            ax.tick_params(labelsize=6, pad=-2)
            P, N = p[plp & (take >= 0)], p[sa[:, 1] & (take >= 0)]
            ax.set_title(f"{name}\n" + ("median" if q == 50 else f"p{q} / p{100 - q}")
                         + f"  P/LP {int((P > 0).sum())}+/{int((P < 0).sum())}-,"
                         f" B/LB {int((N > 0).sum())}+/{int((N < 0).sum())}-", fontsize=8)
            for s, col in ((0, "P/LP"), (1, "B/LB"), (2, "gnomAD"), (3, "synonymous")):
                x = p[sa[:, s] & (take >= 0)]
                rows.append(dict(model=name, percentile=q, sample=col, n=len(x), pathogenic=int((x > 0).sum()),
                                 benign=int((x < 0).sum()), moderate_plus=int((np.abs(x) >= 2).sum())))
    fig.suptitle("RET: pathogenicity points (P/LP vs B/LB) by model and percentile\n"
                 "rows: q-th percentile of log LR+ vs pathogenic thresholds, (100 - q)-th vs benign; "
                 "triangles P/LP, circles B/LB, gnomAD, synonymous (measured in all 3 readouts)",
                 fontsize=11, y=0.997)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=POINT_CMAP), cax=fig.add_axes([0.93, 0.46, 0.012, 0.08]))
    cb.set_label("Points")
    cb.set_ticks([-8, -4, -2, -1, 0, 1, 2, 4, 8])
    f = EV3D_DIR / "ret_pathogenicity_points_by_model_percentile.png"
    fig.savefig(f, dpi=110, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(f.with_name("ret_pathogenicity_counts_by_model_percentile.csv"), index=False)
    pd.DataFrame({f"{n}|{q}": v for (n, q), v in pts.items()}, index=ids) \
        .assign(**{f"sample_{s}": sa[:, k] for k, s in enumerate(["PLP", "BLB", "gnomAD", "synonymous"])}) \
        .to_csv(f.with_name("ret_pathogenicity_points_by_model_percentile.csv"))
    for old in EV3D_DIR.glob("ret_pathogenicity_points_by_config.*"):
        old.unlink()
    print(f"[evidence3d] -> {f}", flush=True)


MODEL_DEV_DIR = Path(os.environ.get("MV_LABELSEQ_MODEL_DEV_DIR", "/data/ross/assay_calibration/labelseq/model_dev"))
PCORE_GENES = ["braf", "craf", "egfr", "kras", "mek1", "mek2", "met", "mras", "ret", "shp2", "sos1"]  # genes with P/LP


def _kscreen_one(gene, k_grid=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24), n_boot=10, min_rows=300, seed=0):
    """Label-free K screen for one gene on its standardized all-assayed scores:
    Gaussian-mixture BIC over K in `k_grid` and the effective number of
    components of a Dirichlet-process mixture (weight > 1%), each on the
    complete cases and on every readout pattern with >= `min_rows` variants
    (its own readouts), over `n_boot` bootstrap resamples. Gaussian clusters
    over-count skewed groups, so read the result as an upper range for the
    skew-normal K."""
    from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        m = config.build_multiscoresets_for_gene_set("labelseq", genes=[gene], regularization_type="all_assayed")
    ms = m.get(gene) or next(iter(m.values()))
    from mv_analysis import brnich_regions as B
    names = [B.readout_name(n) for n in ms.dataset_names]
    X = np.asarray(ms.scores, float)
    X = (X - np.nanmean(X, 0)) / np.where(np.nanstd(X, 0) > 0, np.nanstd(X, 0), 1)
    obs = ~np.isnan(X)
    pats = {}
    full = obs.all(1)
    if full.sum() >= min_rows:
        pats["complete"] = (full, list(range(X.shape[1])))
    keys, counts = np.unique(obs, axis=0, return_counts=True)
    for k, c in zip(keys, counts):
        if c >= min_rows and not k.all() and k.sum() >= 1:
            pats["+".join(names[i] for i in np.flatnonzero(k))] = ((obs == k).all(1), list(np.flatnonzero(k)))
    rng = np.random.default_rng(seed)
    rows = []
    for pname, (mask, dims) in pats.items():
        Y = X[mask][:, dims]
        for b in range(n_boot):
            Yb = Y[rng.integers(0, len(Y), len(Y))]
            bics = []
            for k in k_grid:
                g = GaussianMixture(k, covariance_type="full", n_init=2, random_state=b, reg_covar=1e-4).fit(Yb)
                bics.append(g.bic(Yb))
            bics, kg = np.asarray(bics), np.asarray(k_grid)
            k_max = int(kg.max())
            dp = BayesianGaussianMixture(n_components=k_max, weight_concentration_prior_type="dirichlet_process",
                                         weight_concentration_prior=1.0 / k_max, covariance_type="full",
                                         max_iter=2000, n_init=1, random_state=b, reg_covar=1e-4).fit(Yb)
            rows.append(dict(gene=gene.upper(), pattern=pname, n_dims=len(dims), n_rows=int(mask.sum()), boot=b,
                             bic_k=int(kg[np.argmin(bics)]),
                             bic_k_within10=int(kg[np.flatnonzero(bics <= bics.min() + 10).min()]),
                             dp_k_eff=int((dp.weights_ > 0.01).sum())))
    return rows


def stage_kscreen(genes=None, workers=6):
    """K screen (label-free, before full fits) for each gene with P/LP ->
    MODEL_DEV_DIR/kscreen/kscreen_{by_boot,summary}.csv."""
    from joblib import Parallel, delayed
    genes = genes or PCORE_GENES
    out = MODEL_DEV_DIR / "kscreen"
    out.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=workers)(delayed(_kscreen_one)(g) for g in genes)
    d = pd.DataFrame([r for rr in res for r in rr])
    d.to_csv(out / "kscreen_by_boot.csv", index=False)
    g = d.groupby(["gene", "pattern", "n_dims", "n_rows"])
    s = pd.DataFrame({
        "bic_k_median": g.bic_k.median(), "bic_k_range": g.bic_k.agg(lambda x: f"{x.min()}-{x.max()}"),
        "bic_k_within10_median": g.bic_k_within10.median(),
        "dp_k_eff_median": g.dp_k_eff.median(), "dp_k_eff_range": g.dp_k_eff.agg(lambda x: f"{x.min()}-{x.max()}"),
    }).reset_index().sort_values(["gene", "n_rows"], ascending=[True, False])
    s.to_csv(out / "kscreen_summary.csv", index=False)
    print(s.to_string(index=False), flush=True)
    print(f"[kscreen] -> {out}", flush=True)


REVIEW_DIR = MODEL_DEV_DIR / (f"review_{Path(LABELSEQ_REVIEW_RUN).name}" if LABELSEQ_REVIEW_RUN else "review")
REVIEW_PERCENTILES = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
# stage-1 run arms: (arm directory, review family); the strata-test arms hold each
# gene's pick at its own K with membership-combination strata (paired seeds)
REVIEW_RUN_ARMS = (("kmeans_standard", "standard"), ("staged_allassayed", "staged all-assayed"),
                   ("kmeans_standard_membstrata", "strata test"), ("staged_allassayed_membstrata", "strata test"))


def _stored_boots(path, dataset, cfg):
    """[(bootstrap, params, weights)] from a results JSON: production layout
    ([ds][boot][cfg] -> entry with "fit") or the experimental layout
    ([ds][boot][cfg] -> fit dict)."""
    import gzip
    with gzip.open(path, "rt") as f:
        raw = json.load(f)[dataset]
    out = []
    for b, e in raw.items():
        fit = (e or {}).get(cfg)
        fit = fit.get("fit", fit) if isinstance(fit, dict) else None
        if not fit or not fit.get("component_params"):
            continue
        params = []
        for p in fit["component_params"]:
            De = np.asarray(p[1], float)
            params.append((np.asarray(p[0], float), De.ravel() if De.ndim == 2 and De.shape[1] == 1 else De,
                           np.asarray(p[2], float)))
        out.append((int(b), params, np.asarray(fit["weights"], float)))
    return sorted(out, key=lambda t: t[0])


def _review_extra_models(gene):
    """Non-standard review models: (name, family, K, fit json path, config) for
    the experimental all-assayed staged-init K3-6 and default-init K6 fits and
    any Gaussian-basis pilots."""
    sd = config.EXPERIMENTAL_STAGED_FIT_DIR
    extra = [(f"staged K{k} (old fitter)", "staged-init all-assayed", k,
              f"{sd}/{gene}_all_assayed_bootstrap_results_stagedinit_big{'' if k == 6 else f'_k{k}'}.json.gz",
              f"all_assayed_{k}c_stagedinit_big") for k in (3, 4, 5, 6)]
    extra.append(("default-init K6 (old fitter)", "default-init all-assayed", 6,
                  f"{sd}/{gene}_all_assayed_bootstrap_results_default_big.json.gz", "all_assayed_6c_default_big"))
    for p in sorted((MODEL_DEV_DIR / "gauss_pilot" / gene).glob("gauss_*c_shrink*.json.gz")):
        cfg = p.name.replace(".json.gz", "")
        k, c = cfg.split("_")[1][:-1], cfg.split("shrink")[1]
        extra.append((f"gaussian K{k} c={c}", "gaussian basis", int(k), str(p), cfg))
    return [e for e in extra if Path(e[3]).exists()]


def _run_specs(gene):
    """Review models of the stage-1 run (MV_LABELSEQ_REVIEW_RUN): dicts with name,
    family, K, path (results JSON), dsn (dataset key), cfg, pool (all-assayed
    component pool: score on the all-assayed rows), cond (condition dir).
    Names: "standard <K>c_unc", "staged K<K>", "<base> · membership strata"."""
    import gzip
    out = []
    dsn = f"{gene}_labelseq_mv"
    for arm, fam in REVIEW_RUN_ARMS:
        cond = Path(LABELSEQ_REVIEW_RUN) / arm / "labelseq" / "tau_0.1"
        path = cond / "bootstrap_results.json.gz"
        if not path.exists():
            continue
        with gzip.open(path, "rt") as f:
            boots = json.load(f).get(dsn, {})
        cfgs = sorted({c for e in boots.values() for c in e}, key=lambda c: int(c.split("c_")[0]))
        pool = arm.startswith("staged")
        for c in cfgs:
            k = int(c.split("c_")[0])
            base = f"staged K{k}" if pool else f"standard {c}"
            out.append(dict(name=base if fam != "strata test" else f"{base} · membership strata", family=fam, K=k,
                            path=str(path), dsn=dsn, cfg=c, pool=pool, cond=str(cond)))
    return out


def _run_ms(gene, meta, results_json, pool):
    """The scoreset a stage-1 run fit was made on: the standard rows, or with
    pool=True every assayed variant with the all-assayed extra sample (after
    any phenotype samples), as prepare.py built it -- so stored weights and
    out-of-bag rows line up."""
    old = os.environ.get("MV_EXTRA_SAMPLE")
    if pool:
        os.environ["MV_EXTRA_SAMPLE"] = "all_assayed"
    else:
        os.environ.pop("MV_EXTRA_SAMPLE", None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return config.build_ms_for_gene_cluster("labelseq", gene, cluster_idx=meta["cluster_idx"],
                                                    results_json=results_json)
    finally:
        if old is None:
            os.environ.pop("MV_EXTRA_SAMPLE", None)
        else:
            os.environ["MV_EXTRA_SAMPLE"] = old


def _run_analyses(gene, meta, workers=2):
    """{spec name: (spec, analysis result, ms)} for every stage-1 run model of
    one gene; one analysis per results file (it scores every config in it)."""
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    out, done = {}, {}
    for s in _run_specs(gene):
        key = s["path"]
        if key not in done:
            ms = _run_ms(gene, meta, s["path"], s["pool"])
            with contextlib.redirect_stdout(io.StringIO()):
                a = build_gene_set_analysis(ms, gene, s["path"], dataset_name=s["dsn"], gene_set="labelseq")
                with fast_results_json(s["path"]):
                    a.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
            done[key] = (a, ms)
        a, ms = done[key]
        if a.results.get(s["cfg"]) is not None:
            out[s["name"]] = (s, a, ms)
    return out


def review_fig_slug(name):
    """File stem for a review model's fit figure (matches the page's JS)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _review_fig_job(gene, models=None, workers=4):
    """Fit figures (report_gene.generate_gene_report: composite marginals with
    components, marginal LR+, and for D<=3 the joint point regions) for every
    review model of one gene -> REVIEW_DIR/fig/<gene>/<slug>.webp. Runs in
    its own process."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import matplotlib
    matplotlib.use("Agg")
    from mv_analysis.comparison_methods import pknn_runs as RP
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.k_review import _trim_and_webp
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    from src.assay_calibration.multivariate_analysis.report_gene import generate_gene_report
    warnings.filterwarnings("ignore")
    out = REVIEW_DIR / "fig" / gene
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_png"
    _, meta = RP.load_prep(f"labelseq__{gene}")
    rj = config.PAPER_RESULTS_JSON
    todo = []
    if LABELSEQ_REVIEW_RUN:
        specs = [s for s in _run_specs(gene)
                 if not (models and s["name"] not in models) and not (out / f"{review_fig_slug(s['name'])}.webp").exists()]
        mss = {pool: _run_ms(gene, meta, next(s["path"] for s in specs if s["pool"] == pool), pool)
               for pool in {s["pool"] for s in specs}}
        todo = [(s["name"], mss[s["pool"]], s["path"], s["dsn"], s["cfg"]) for s in specs]
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            ms = config.build_ms_for_gene_cluster("labelseq", gene, cluster_idx=meta["cluster_idx"], results_json=rj)
            m_s = config.build_multiscoresets_for_gene_set("labelseq", genes=[gene], regularization_type="all_assayed")
        ms_s = m_s.get(gene) or next(iter(m_s.values()))
        todo = [(f"standard {c}", ms, rj, meta["dataset_name"], c) for c in ("3c_unc", "4c_unc")]
        todo += [(n, ms_s, p, f"{gene.upper()}_labelseq_mv", c) for n, _, _, p, c in _review_extra_models(gene)]
    done, cache = [], {}
    for name, m, path, dsn, cfg in todo:
        dest = out / f"{review_fig_slug(name)}.webp"
        if (models and name not in models) or dest.exists():
            continue
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            if (id(m), path) not in cache:  # one analysis per results file and scoreset (all its configs)
                a = build_gene_set_analysis(m, gene, path, dataset_name=dsn, gene_set="labelseq")
                with fast_results_json(path):
                    a.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
                cache = {(id(m), path): a}
            a = cache[(id(m), path)]
            if a.results.get(cfg) is None:
                continue
            generate_gene_report(a, gene.upper(), str(tmp), configs=[cfg], cache_dir=False)
        pngs = list(tmp.glob(f"{gene.upper()}_{cfg}_mv_calibration.png"))
        if pngs:
            _trim_and_webp(pngs[0], dest)
            done.append(name)
            print(f"[reviewfigs] {gene} {name}: {time.time() - t:.0f}s", flush=True)
        for f in tmp.iterdir():
            f.unlink()
    if tmp.exists():
        tmp.rmdir()
    return gene, done


def stage_review_figs(genes=None, workers=11, models=None):
    """Fit figures for the review page -> REVIEW_DIR/fig/<gene>/<slug>.webp."""
    from joblib import Parallel, delayed
    genes = genes or PCORE_GENES
    inner = max(1, 4 if workers >= len(genes) else 16 // max(workers, 1))
    for g, done in Parallel(n_jobs=min(workers, len(genes)))(delayed(_review_fig_job)(g, models, inner) for g in genes):
        print(f"[reviewfigs] {g}: {len(done)} figures", flush=True)


def _nn_support_dist(A, B, exclude_self=False):
    """Nearest distance from each row of A to the rows of B: RMS over the
    dims both observe (synonymous-SD units); inf when no shared dim."""
    out = np.full(len(A), np.inf)
    for i, a in enumerate(A):
        m = ~np.isnan(a) & ~np.isnan(B)
        k = m.sum(1)
        dd = np.sqrt(np.where(m, (B - a) ** 2, 0).sum(1) / np.maximum(k, 1))
        dd[k == 0] = np.inf
        if exclude_self:
            dd[i] = np.inf
        out[i] = dd.min() if len(dd) else np.inf
    return out


def stage_review_support(genes=None, quantile=95):
    """Control support per review row, for the page's "unsupported evidence"
    check: each row's nearest distance (synonymous-SD units, shared dims) to a
    P/LP and to a B/LB control, and per class the support radius = the
    `quantile`-th percentile of each control's distance to its nearest
    same-class control. Pathogenic points on a non-control row farther than
    the P/LP radius from every P/LP (benign points: B/LB) are unsupported.
    Adds rows.dP / rows.dB and support = {rP, rB, quantile} to
    REVIEW_DIR/<gene>.json."""
    genes = genes or PCORE_GENES
    for gene in genes:
        p = REVIEW_DIR / f"{gene}.json"
        d = json.loads(p.read_text())
        r = d["rows"]
        X = np.array([[np.nan if v is None else v for v in x] for x in r["X"]], float)
        syn = np.asarray(r["syn"], bool)
        Z = (X - np.nanmean(X[syn], 0)) / np.nanstd(X[syn], 0)
        lab = np.asarray(r["label"])
        P, B = Z[lab == 1], Z[lab == 0]
        rP = float(np.percentile(_nn_support_dist(P, P, True), quantile)) if len(P) > 1 else float("inf")
        rB = float(np.percentile(_nn_support_dist(B, B, True), quantile)) if len(B) > 1 else float("inf")
        fin = lambda v: [None if not np.isfinite(x) else round(float(x), 3) for x in v]
        r["dP"], r["dB"] = fin(_nn_support_dist(Z, P)), fin(_nn_support_dist(Z, B))
        d["support"] = {"rP": rP, "rB": rB, "quantile": quantile}
        p.write_text(json.dumps(d))
        print(f"[reviewsupport] {gene}: radius P/LP {rP:.2f}, B/LB {rB:.2f}", flush=True)


def stage_review_unsup(genes=None, n_boot=10):
    """Effective-control support of each review row under each model, for the
    page's unsupported-zero rule: with component posteriors r_k(x) under the
    mean of the P/LP, B/LB, population and synonymous weights,
    effP(x) = sum_k r_k(x) n_P w_Pk and effB(x) = sum_k r_k(x) n_B w_Bk, the
    expected number of P/LP (B/LB) controls in the components a variant sits
    in. Median over the first `n_boot` bootstrap fits. Adds models[i].effP /
    effB to REVIEW_DIR/<gene>.json (Gaussian-basis models skipped)."""
    from mv_analysis.comparison_methods import pknn_runs as RP
    from mv_analysis.experimental_staged_fit import _sample_log_pdfs
    from scipy.special import logsumexp
    genes = genes or PCORE_GENES
    for gene in genes:
        p = REVIEW_DIR / f"{gene}.json"
        d = json.loads(p.read_text())
        r = d["rows"]
        X = np.array([[np.nan if v is None else v for v in x] for x in r["X"]], float)
        nP, nB = int(np.sum(r["plp"])), int(np.sum(r["blb"]))
        _, meta = RP.load_prep(f"labelseq__{gene}")
        src = {f"standard {c}": (str(config.PAPER_RESULTS_JSON), meta["dataset_name"], c) for c in ("3c_unc", "4c_unc")}
        src.update({n: (pth, f"{gene.upper()}_labelseq_mv", c) for n, fam, k, pth, c in _review_extra_models(gene)
                    if fam != "gaussian basis"})
        for m in d["models"]:
            if m["name"] not in src:
                continue
            boots = _stored_boots(*src[m["name"]])[:n_boot]
            eP, eB = [], []
            for _, params, W in boots:
                lp = _sample_log_pdfs(X, params)                       # (K, N)
                w0 = np.clip(W[:4].mean(0), 1e-12, None)
                lr = np.log(w0)[:, None] + lp
                post = np.exp(lr - logsumexp(lr, axis=0, keepdims=True))
                eP.append(nP * (W[0][:, None] * post).sum(0))
                eB.append(nB * (W[1][:, None] * post).sum(0))
            m["effP"] = [round(float(v), 2) for v in np.nanmedian(eP, 0)]
            m["effB"] = [round(float(v), 2) for v in np.nanmedian(eB, 0)]
        p.write_text(json.dumps(d))
        print(f"[reviewunsup] {gene}: done", flush=True)


def stage_review_kdiag(genes=None):
    """Label-free K diagnostics for the review models, as in MV's k_choice:
    per model, the share of bootstraps with a collapsed component (empty or
    spike, k_choice.collapse_signals; for the all-assayed fits an "empty"
    component may only carry unlabelled all-assayed mass) and the mean held-out log-likelihood per
    row, with its paired difference to the family's best K (a seed holds out
    the same rows at every K within a family: standard = the production fits,
    all-assayed = the experimental staged-init fits). -> REVIEW_DIR/kdiag.json."""
    import gzip
    from mv_analysis.k_choice import collapse_signals
    genes = genes or PCORE_GENES
    with gzip.open(config.PAPER_RESULTS_JSON, "rt") as f:
        prod = json.load(f)
    out = {}
    raw = {}
    for gene in genes:
        rows = []  # (family, name, seed, val_ll, collapsed)
        if LABELSEQ_REVIEW_RUN:  # stage-1 run: production layout in every arm
            for s in _run_specs(gene):
                if s["path"] not in raw:
                    with gzip.open(s["path"], "rt") as f:
                        raw = {s["path"]: json.load(f)}
                for b, by_cfg in raw[s["path"]].get(s["dsn"], {}).items():
                    rec = by_cfg.get(s["cfg"])
                    if isinstance(rec, dict) and "fit" in rec:
                        e, sp, _, _ = collapse_signals(rec["fit"])
                        fam = s["family"] if s["family"] != "strata test" else s["name"]
                        rows.append((fam, s["name"], str(b), rec.get("val_ll"), e > 0, sp > 0))
        P = {} if LABELSEQ_REVIEW_RUN else prod.get(f"{gene}_labelseq_mv", {})
        # production layout: {ds: {seed: {cfg: {fit, val_ll, ...}}}}
        for b, by_cfg in P.items():
            for cfg, rec in by_cfg.items():
                if not isinstance(rec, dict) or "fit" not in rec:
                    continue
                e, s, _, _ = collapse_signals(rec["fit"])
                rows.append(("standard", f"standard {cfg}", str(b), rec.get("val_ll"), e > 0, s > 0))
        for name, fam, k, path, cfg in ([] if LABELSEQ_REVIEW_RUN else _review_extra_models(gene)):
            if fam == "gaussian basis":
                continue
            with gzip.open(path, "rt") as f:
                E = json.load(f)
            for b, by_cfg in next(iter(E.values())).items():
                rec = by_cfg.get(cfg)
                if rec is None:
                    continue
                e, s, _, _ = collapse_signals(rec)
                rows.append(("all-assayed " + fam.split()[0], name, str(b), rec.get("fit_val_ll"), e > 0, s > 0))
        D = pd.DataFrame(rows, columns=["family", "name", "seed", "val_ll", "empty", "spike"])
        D["collapsed"] = D["empty"] | D["spike"]
        g = {}
        for fam, F in D.groupby("family"):
            V = F.pivot_table(index="seed", columns="name", values="val_ll").dropna()
            m = V.mean() if not V.empty else pd.Series(dtype=float)
            best = m.idxmax() if len(m) else None
            for name, H in F.groupby("name"):
                rec = dict(family=fam, collapse=float(H.collapsed.mean()), empty=float(H["empty"].mean()),
                           spike=float(H["spike"].mean()), n_boot=int(len(H)))
                if best is not None and name in V:
                    dif = V[name] - V[best]
                    rec.update(heldout=float(m[name]), heldout_diff=float(m[name] - m[best]),
                               heldout_diff_se=float(dif.std(ddof=1) / np.sqrt(len(dif))) if name != best else 0.0,
                               n_heldout=int(len(V)), heldout_outlier=bool(V[name].min() < -100))
                g[name] = rec
        out[gene.upper()] = g
        print(f"[reviewkdiag] {gene}: {len(g)} models", flush=True)
    (REVIEW_DIR / "kdiag.json").write_text(json.dumps(out))
    print(f"[reviewkdiag] -> {REVIEW_DIR / 'kdiag.json'}", flush=True)


def _review_gene(gene, workers=2):
    """Everything the review page shows for one gene, from stored fits: the
    standard model's fitted rows (scores, samples, labels), and for every
    model (standard configs; experimental all-assayed staged-init K3-6 and
    default-init K6; Gaussian-basis pilots when present) the points at each
    percentile pair, bootstrap 0's components (moments + per-sample weights)
    and every bootstrap's component means."""
    from mv_analysis import brnich_regions as B
    from mv_analysis.comparison_methods import pknn_runs as RP
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.k_advisor import _component_moments
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from mv_analysis.report import _eval_labels
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    warnings.filterwarnings("ignore")
    d, meta = RP.load_prep(f"labelseq__{gene}")
    rj = config.PAPER_RESULTS_JSON
    if LABELSEQ_REVIEW_RUN:
        run = _run_analyses(gene, meta, workers)
        ms = next((m for s, _, m in run.values() if not s["pool"]), None)
        ms_s = next((m for s, _, m in run.values() if s["pool"]), None)
        # a run with one model per gene (labelseq_tier bundles) has only one arm's
        # scoreset: rebuild the other from the same stored fit
        any_path = next(iter(run.values()))[0]["path"]
        ms = ms if ms is not None else _run_ms(gene, meta, any_path, False)
        ms_s = ms_s if ms_s is not None else _run_ms(gene, meta, any_path, True)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            ms = config.build_ms_for_gene_cluster("labelseq", gene, cluster_idx=meta["cluster_idx"], results_json=rj)
            an = build_gene_set_analysis(ms, gene, rj, dataset_name=meta["dataset_name"], gene_set="labelseq")
            with fast_results_json(rj):
                an.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
            m_s = config.build_multiscoresets_for_gene_set("labelseq", genes=[gene], regularization_type="all_assayed")
        ms_s = m_s.get(gene) or next(iter(m_s.values()))
    ids = [str(v) for v in ms.kept_variants]
    pos = {str(v): i for i, v in enumerate(ms_s.kept_variants)}
    take = np.array([pos.get(v, -1) for v in ids])
    X = np.asarray(ms.scores, float)
    sa = np.asarray(ms._sample_assignments, bool)
    ev, lab = _eval_labels(ms, 0, 1, "labelseq")
    label = np.full(len(ids), -1)
    label[np.flatnonzero(ev)] = lab
    names = [B.readout_name(n) for n in ms.dataset_names]
    if LABELSEQ_REVIEW_RUN:
        models = [(n, s["family"], s["K"], False, a.results[s["cfg"]], s["path"], s["dsn"], s["cfg"],
                   take if s["pool"] else None) for n, (s, a, _) in run.items()]
    else:
        models = [(f"standard {c}", "standard", int(c.split("c_")[0]), c == meta["config"], an.results[c], rj,
                   meta["dataset_name"], c, None) for c in an.results if an.results[c] is not None]
    for name, fam, k, path, cfg in ([] if LABELSEQ_REVIEW_RUN else _review_extra_models(gene)):
        if not Path(path).exists():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            a = build_gene_set_analysis(ms_s, gene, path, dataset_name=f"{gene.upper()}_labelseq_mv", gene_set="labelseq")
            a.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
        if a.results.get(cfg) is not None:
            models.append((name, fam, k, False, a.results[cfg], path, f"{gene.upper()}_labelseq_mv", cfg, take))
    syn_mu, syn_sd = np.nanmean(X[sa[:, 3]], 0), np.nanstd(X[sa[:, 3]], 0)
    out_models = []
    for name, fam, k, used, r, path, dsn, cfg, idx in models:
        pts = {}
        for q in REVIEW_PERCENTILES:
            p = _points_at_percentile(r, q)
            if idx is not None:
                p = np.where(idx >= 0, p[np.maximum(idx, 0)], np.nan)
            pts[str(q)] = [None if not np.isfinite(v) else int(v) for v in p]
        boots = _stored_boots(path, dsn, cfg)
        comps, means = [], []
        for bi, (b, params, W) in enumerate(boots):
            for c in range(len(params)):
                mu, S = _component_moments(params, c, range(X.shape[1]))
                if bi == 0:
                    wb = (W[1] + W[3]) / 2 if len(W) > 3 else W[1]
                    comps.append(dict(mean=np.round(mu, 4).tolist(), cov=np.round(S, 5).tolist(),
                                      z=np.round((mu - syn_mu) / syn_sd, 2).tolist(),
                                      w_plp=round(float(W[0, c]), 4), w_blb=round(float(W[1, c]), 4),
                                      w_gnomad=round(float(W[2, c]), 4), w_syn=round(float(W[3, c]), 4) if len(W) > 3 else None,
                                      w_benign=round(float(wb[c]), 4)))
                means.append([b, c] + np.round(mu, 4).tolist())
        rec = dict(name=name, family=fam, K=k, used=bool(used), points=pts, components=comps,
                   component_means=means, median_prior=round(float(r["median_prior"]), 4), n_boots=len(boots))
        if LABELSEQ_REVIEW_RUN:
            # out-of-bag p5/p95 points per control (bootscheme_compare score), on the review rows
            f = Path(run[name][0]["cond"]) / "bootscheme_oob.csv"
            if f.exists():
                o = pd.read_csv(f).query("dataset == @dsn and config == @cfg")
                n_rows = len(ms_s.kept_variants) if idx is not None else len(ids)
                v = np.full(n_rows, np.nan)
                v[o.row.to_numpy(int)] = o.points.to_numpy(float)
                if idx is not None:
                    v = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
                rec["oob"] = [None if not np.isfinite(x) else int(x) for x in v]
        out_models.append(rec)
    rows = dict(id=[i.split(":")[-1].strip("',()") for i in ids], X=[[None if np.isnan(v) else round(float(v), 4)
                                                                        for v in x] for x in X],
                plp=sa[:, 0].astype(int).tolist(), blb=sa[:, 1].astype(int).tolist(),
                gnomad=sa[:, 2].astype(int).tolist(), syn=sa[:, 3].astype(int).tolist(),
                label=label.tolist(), n_readouts=(~np.isnan(X)).sum(1).astype(int).tolist(),
                consequence=None)
    rows["consequence"] = [_consequence(i.split(":")[-1].strip("',()")) for i in ids]
    ks = MODEL_DEV_DIR / "kscreen" / "kscreen_summary.csv"
    kscreen = pd.read_csv(ks).query("gene == @gene.upper()").to_dict("records") if ks.exists() else []
    gm = MODEL_DEV_DIR / "gauss_pilot" / gene / "metrics.csv"
    gauss_ll = (pd.read_csv(gm).groupby("K").val_ll.first().round(4).to_dict() if gm.exists() else {})
    return dict(gene=gene.upper(), readouts=names, n_dims=len(names), used_config=meta["config"], rows=rows,
                models=out_models, percentiles=list(REVIEW_PERCENTILES), kscreen=kscreen,
                gauss_val_ll={str(k): v for k, v in gauss_ll.items()})


def _review_job(gene, workers):
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    data = _review_gene(gene, workers)
    (REVIEW_DIR / f"{gene}.json").write_text(json.dumps(data, separators=(",", ":")))
    return gene, len(data["models"])


def stage_review(genes=None, workers=11):
    """Review-page data per gene -> MODEL_DEV_DIR/review/<gene>.json."""
    from joblib import Parallel, delayed
    genes = genes or PCORE_GENES
    for g, n in Parallel(n_jobs=min(workers, len(genes)))(delayed(_review_job)(g, 2) for g in genes):
        print(f"[review] {g}: {n} models", flush=True)
    print(f"[review] -> {REVIEW_DIR}", flush=True)


# ---------------------------------------------------------------------------
# Per-bootstrap model choice by held-out likelihood vs the picks (Ross 2026-12-03;
# shared helpers in mv_analysis/bootstrap_select.py, MV's within-family version in
# mv_analysis/bootstrap_model_choice.py)
# ARCHIVED (Ross 2026-12-03): per-dataset model selection kept; per-bootstrap
# choice weakened evidence for 7/11 genes. Outputs in
# model_dev/archive_bootsel_stage1_120326/; kept runnable for reference.
# ---------------------------------------------------------------------------

# Ross's stage-1 picks (page db, 2026-12-02): (arm, K)
BOOTSEL_PICKS = {"braf": ("std", 6), "craf": ("stg", 3), "egfr": ("stg", 4), "kras": ("stg", 3), "mek1": ("std", 4),
                 "mek2": ("std", 3), "met": ("std", 4), "mras": ("stg", 4), "ret": ("stg", 6), "shp2": ("std", 6),
                 "sos1": ("std", 3)}
BOOTSEL_ARMS = {"std": "kmeans_standard", "stg": "staged_allassayed"}
BOOTSEL_CONFIGS = ("pick", "bestll_std", "bestll_stg", "bestll_x", "meanll_x")


def _bootsel_dir():
    return MODEL_DEV_DIR / f"bootsel_{Path(LABELSEQ_REVIEW_RUN).name}"


def _bootsel_splits():
    """{(arm, dataset, seed): (held-out rows, their one-hot sample column)} of
    the run's two arms, read once from its job pickles (cached)."""
    import pickle
    from mv_analysis import bootstrap_select as BS
    f = _bootsel_dir() / "splits.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    conds = {f"{a}/labelseq/tau_0.1": k for k, a in BOOTSEL_ARMS.items()}
    out = {}
    for g in PCORE_GENES:
        for (cond, seed), (rows, s, _) in BS.job_heldout(Path(LABELSEQ_REVIEW_RUN) / "jobs", f"{g}_labelseq_mv",
                                                         set(conds)).items():
            out[(conds[cond], g, seed)] = (rows, s)
        print(f"[bootsel] splits {g}", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def _bootsel_gene(gene, splits, workers=4):
    """Choices, common held-out scores, merged results file and in-sample
    points per config for one gene (all candidates standard-shaped, scored on
    the standard rows)."""
    import gzip
    from mv_analysis import bootstrap_select as BS
    from mv_analysis.comparison_methods import pknn_runs as RP
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from mv_analysis.report import _eval_labels
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    warnings.filterwarnings("ignore")
    _, meta = RP.load_prep(f"labelseq__{gene}")
    dsn = f"{gene}_labelseq_mv"
    path = {k: Path(LABELSEQ_REVIEW_RUN) / a / "labelseq" / "tau_0.1" / "bootstrap_results.json.gz"
            for k, a in BOOTSEL_ARMS.items()}
    ms = _run_ms(gene, meta, str(path["std"]), False)
    ms_s = _run_ms(gene, meta, str(path["stg"]), True)
    pos = {str(v): i for i, v in enumerate(ms.kept_variants)}
    pool2std = np.array([pos.get(str(v), -1) for v in ms_s.kept_variants])
    res = {}
    for k, p in path.items():
        with gzip.open(p, "rt") as f:
            res[k] = json.load(f)[dsn]
    X = np.asarray(ms.scores, float)
    pick = f"{BOOTSEL_PICKS[gene][0]}__{BOOTSEL_PICKS[gene][1]}c_unc"
    seeds = sorted(set(map(int, res["std"])) & set(map(int, res["stg"])))
    table, cands_by_seed = [], {}
    for seed in seeds:
        vs, ss = splits[("std", gene, seed)]
        vp, _ = splits[("stg", gene, seed)]
        vp = pool2std[vp]
        rows, S = BS.common_heldout_rows({"std": (vs, ss), "stg": (vp[vp >= 0], None)}, "std")
        cands = {}
        for k in ("std", "stg"):
            for cfg, e in (res[k].get(str(seed)) or {}).items():
                if e and e.get("val_ll") is not None and np.isfinite(e["val_ll"]):
                    cands[f"{k}__{cfg}"] = BS.as_standard_fit(e)
        for name, e in cands.items():
            table.append(dict(seed=seed, model=name, arm=name[:3], K=int(name.split("__")[1].split("c")[0]),
                              val_ll=float(e["val_ll"]), val_x=BS.heldout_ll(e, X[rows], S), n_common=len(rows)))
        cands_by_seed[seed] = cands
    T = pd.DataFrame(table)
    ok = T.dropna(subset=["val_x"])
    n_seed = ok.groupby("model").seed.nunique()
    meanx = ok.groupby("model").val_x.mean()
    meanll_x = meanx[n_seed >= 0.9 * n_seed.max()].idxmax()
    merged, choice = {}, []
    for seed, cands in cands_by_seed.items():
        t = T[T.seed == seed]
        row = {"seed": seed}
        for name, sub, col in (("bestll_std", t[t.arm == "std"], "val_ll"), ("bestll_stg", t[t.arm == "stg"], "val_ll"),
                               ("bestll_x", t.dropna(subset=["val_x"]), "val_x")):
            row[name] = sub.loc[sub[col].idxmax(), "model"] if len(sub) else None
        row["pick"] = pick if pick in cands else None
        row["meanll_x"] = meanll_x if meanll_x in cands else None
        merged[str(seed)] = {c: cands[row[c]] for c in BOOTSEL_CONFIGS if row.get(c)}
        choice.append(row)
    C = pd.DataFrame(choice)
    out = _bootsel_dir()
    mp = BS.write_merged(out / "merged" / f"{gene}.json.gz", dsn, merged)
    with contextlib.redirect_stdout(io.StringIO()):
        an = build_gene_set_analysis(ms, gene, str(mp), dataset_name=dsn, gene_set="labelseq")
        with fast_results_json(str(mp)):
            an.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
    ev, lab = _eval_labels(ms, 0, 1, "labelseq")
    label = np.full(len(X), -1)
    label[np.flatnonzero(ev)] = lab
    pts = {c: [None if not np.isfinite(v) else int(v) for v in _points_at_percentile(an.results[c], 5)]
           for c in BOOTSEL_CONFIGS if an.results.get(c) is not None}
    rec = dict(gene=gene.upper(), pick=pick, meanll_x=meanll_x, label=label.tolist(),
               n_readouts=(~np.isnan(X)).sum(1).astype(int).tolist(), points=pts,
               median_prior={c: float(an.results[c]["median_prior"]) for c in pts},
               choices=C.to_dict("records"), n_common_median=float(T.groupby("seed").n_common.first().median()))
    T.to_csv(out / f"{gene}_val.csv", index=False)
    (out / f"{gene}.json").write_text(json.dumps(rec, separators=(",", ":")))
    return gene, C


def stage_bootsel(genes=None, workers=11):
    """Per-bootstrap model choice by held-out likelihood vs the picks, on the
    review run (MV_LABELSEQ_REVIEW_RUN, both arms, K 3-6) -> MODEL_DEV_DIR/
    bootsel_<run>/: merged results files (merged/<gene>.json.gz; never in the
    fit roots), per-gene choices + common held-out scores (<gene>_val.csv) and
    in-sample p5/p95 points per config (<gene>.json). Configs:
      pick        Ross's stage-1 pick
      bestll_std  per bootstrap, the standard fit (K 3-6) with the highest stored val_ll
      bestll_stg  per bootstrap, the staged fit (K 3-6) with the highest stored val_ll
                  (label-free pool likelihood)
      bestll_x    per bootstrap, the best of all 8 by the common held-out score
                  (bootstrap_select: labelled rows held out in both arms, each
                  row under its own sample's weights; staged fits trimmed)
      meanll_x    the single model with the best mean common score
    """
    from joblib import Parallel, delayed
    if not LABELSEQ_REVIEW_RUN:
        raise SystemExit("bootsel needs MV_LABELSEQ_REVIEW_RUN=<run root with kmeans_standard + staged_allassayed>")
    genes = genes or PCORE_GENES
    splits = _bootsel_splits()
    for g, C in Parallel(n_jobs=min(workers, len(genes)))(delayed(_bootsel_gene)(g, splits, 2) for g in genes):
        print(f"[bootsel] {g}: bestll_x picks {C.bestll_x.value_counts().to_dict()}", flush=True)


# ---------------------------------------------------------------- paper model (labelseq_paper.py)

def _points_at(r, q, q_ben=None):
    """_points_at_percentile with its own benign percentile: pathogenic points
    from the q-th percentile of log LR+, benign from the q_ben-th (default
    100 - q), against the result's thresholds."""
    q_ben = 100 - q if q_ben is None else q_ben
    L = np.asarray(r["lr_matrix"], float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        lo, hi = np.nanpercentile(L, q, axis=0), np.nanpercentile(L, q_ben, axis=0)
    tp, tb = np.asarray(r["tau_p_log"]), np.asarray(r["tau_b_log"])
    pts = np.zeros(L.shape[1])
    for pv in range(1, len(tp) + 1):
        pts[lo >= tp[pv - 1]] = pv
    for pv in range(1, len(tb) + 1):
        pts[hi <= tb[pv - 1]] = -pv
    return np.where(np.isfinite(lo) & np.isfinite(hi), pts, np.nan)


def _paper_score(gene, ms, rj, dsn, cfg, roles, aux, train, workers):
    """One picked fit's analysis result on the scoreset ms (stored fits only):
    build_gene_set_analysis + run, as the production pipeline scores it.
    aux: also the phenotype groups (roles); train: each fit's training rows
    for pattern-weight re-estimation (_pattern_train_rows), else None."""
    from mv_analysis.gene_performance_scatter import fast_results_json
    from mv_analysis.mv_cockpit import DEFAULT_RUN_KWARGS
    from src.assay_calibration.multivariate_analysis.gene_set_analysis import build_gene_set_analysis
    with contextlib.redirect_stdout(io.StringIO()):
        an = build_gene_set_analysis(ms, gene, rj, dataset_name=dsn, gene_set="labelseq",
                                     auxiliary_pathogenic_indices=sorted(roles.values()) if aux else None)
        an.configs = [cfg]
        if train is not None:  # each fit's training rows (pattern weights); else run() would ask config's provider
            assert an.ms is ms
            an.boot_train_rows = train
        with fast_results_json(rj):
            an.run(partial_pattern_mode="trust_global", n_jobs=workers, **DEFAULT_RUN_KWARGS)
    r = an.results.get(cfg)
    if r is None:
        raise RuntimeError(f"{gene}: no result for {dsn} {cfg} in {rj}")
    return r


def _paper_checks(gene, spec):
    """stage_paper_model's run checks: this process reads the pick's results
    file, the ClinVar marker matches, the pattern-weight mode is the pick's.
    Returns (results json, marker)."""
    cond = Path(spec["condition"])
    rj = str(cond / "bootstrap_results.json.gz")
    assert Path(config.PAPER_RESULTS_JSON).resolve() == Path(rj).resolve(), \
        f"{gene}: run with MV_LABELSEQ_FITS_DIR={cond} (got {config.PAPER_RESULTS_JSON})"
    marker = cond.parent / "clinvar_release.txt"
    got = marker.read_text().strip() if marker.exists() else None
    if got != spec["clinvar_release"] or LABELSEQ_CLINVAR_RELEASE != spec["clinvar_release"]:
        raise RuntimeError(f"{gene}: ClinVar marker {marker} says {got!r}; picks expect "
                           f"{spec['clinvar_release']!r} (process: {LABELSEQ_CLINVAR_RELEASE!r})")
    pw_mode = spec.get("pattern_weight_mode", "global")
    if config.PATTERN_WEIGHT_MODE != pw_mode:
        raise RuntimeError(f"{gene}: run with MV_PATTERN_WEIGHT_MODE={pw_mode} (got {config.PATTERN_WEIGHT_MODE})")
    return rj, got


def stage_paper_model(gene, spec, out_dir, workers=4):
    """One picked LABEL-seq model, scored for the paper pipeline
    (mv_analysis/labelseq_paper.py), from its stored fits only.

    spec (labelseq_paper.resolve_pick): condition (fit directory with
    bootstrap_results.json.gz), dataset, config, pool (fitted with the
    all-assayed component pool), q / q_ben (percentiles of log LR+ for the
    pathogenic / benign bound), q_phenotype (the same for phenotype evidence),
    clinvar_release (expected; checked against the run's marker).

    Rows are every assayed variant of the gene (the all-assayed scoreset), for
    either arm: a standard-arm fit is scored on them too, and its scores on
    its own rows are checked to be unchanged. std_row marks the standard
    model's rows, eval_label the controls as the review pages count them
    (report._eval_labels: 1 P/LP, 0 B/LB, -1 not a control).

    Single-readout refits (labelseq_paper stage single_fit_<gene>): spec
    "readouts" names the fit's readout(s) and "name" the output stem. The
    scoreset is then restricted to those readouts (by the fit's stored
    assay_datasets) and to the rows observed on them, and the univariate
    comparator is skipped.

    Pattern weights: spec "pattern_weight_mode" (default "global", production)
    names a mv_analysis.pattern_weights mode, e.g. the MV paper's
    support0.1_loo_train; the process must run with MV_PATTERN_WEIGHT_MODE set
    to it (checked). A _train mode re-estimates each fit's weights from that
    fit's own training resample, recovered from the run's job pickles
    (_pattern_train_rows); P/LP vs B/LB evidence only, since phenotype LRs keep
    the global weights.

    Writes <out_dir>/<gene>.npz (per-fit log LR+ L, thresholds, points at
    q / q_ben and at 5 / 95, out-of-bag p5/p95 points of the controls, and per
    phenotype group of PHENOTYPE_SAMPLE_GROUPS its own L, thresholds, prior,
    points at q_phenotype and member rows) and <gene>.json (spec, counts,
    checks), plus uv_points: the univariate nonconflicting comparator on the
    standard rows."""
    from mv_analysis import brnich_regions as B
    from mv_analysis.phenotype_samples import phenotype_masks, phenotype_roles
    from mv_analysis.report import _eval_labels, _uv_nonconflicting_points
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cond = Path(spec["condition"])
    rj = str(cond / "bootstrap_results.json.gz")
    assert Path(config.PAPER_RESULTS_JSON).resolve() == Path(rj).resolve(), \
        f"{gene}: run with MV_LABELSEQ_FITS_DIR={cond} (got {config.PAPER_RESULTS_JSON})"
    marker = cond.parent / "clinvar_release.txt"
    got = marker.read_text().strip() if marker.exists() else None
    if got != spec["clinvar_release"] or LABELSEQ_CLINVAR_RELEASE != spec["clinvar_release"]:
        raise RuntimeError(f"{gene}: ClinVar marker {marker} says {got!r}; picks expect "
                           f"{spec['clinvar_release']!r} (process: {LABELSEQ_CLINVAR_RELEASE!r})")
    cfg, dsn, meta = spec["config"], spec["dataset"], {"cluster_idx": 0}
    roles = phenotype_roles("labelseq", gene)
    groups = sorted(roles, key=roles.get)

    pw_mode = spec.get("pattern_weight_mode", "global")
    if config.PATTERN_WEIGHT_MODE != pw_mode:
        raise RuntimeError(f"{gene}: run with MV_PATTERN_WEIGHT_MODE={pw_mode} (got {config.PATTERN_WEIGHT_MODE})")

    def _score(ms, aux, train=None):
        return _paper_score(gene, ms, rj, dsn, cfg, roles, aux, train, workers)

    ms_a = _run_ms(gene, meta, rj, True)  # every assayed variant (+ all_assayed sample)
    ms_s = _run_ms(gene, meta, rj, False)  # the standard model's rows
    single = spec.get("readouts")
    if single:  # a single-readout refit: its readout(s) only, rows observed on them
        from src.assay_calibration.multivariate_data.combined import select_variants
        for ms in (ms_a, ms_s):
            names = [str(n) for n in ms.dataset_names]
            assert names == list(single), f"{gene}: scoreset readouts {names}, refit has {single}"
            observed = ~np.isnan(np.asarray(ms.scores, float)).all(axis=1)
            if not observed.all():
                select_variants(ms, observed)
    train_a, train_s, pw_info = _pattern_train_rows(spec, ms_a, ms_s) if pw_mode != "global" else (None, None, {})
    r = _score(ms_a, bool(roles), train_a)
    if pw_info.get("n_seeds") is not None and pw_info["n_seeds"] < len(r["lr_matrix"]):
        raise RuntimeError(f"{gene}: training rows for {pw_info['n_seeds']} fits, results have {len(r['lr_matrix'])}")
    ids = [str(v) for v in ms_a.kept_variants]
    pos = {v: i for i, v in enumerate(ids)}
    std_ids = [str(v) for v in ms_s.kept_variants]
    take = np.array([pos.get(v, -1) for v in std_ids])
    assert (take >= 0).all(), f"{gene}: standard rows missing from the all-assayed rows"
    L = np.asarray(r["lr_matrix"], float)
    native = ms_a if spec["pool"] else ms_s
    if not spec["pool"]:  # the fit's own rows must score the same on the all-assayed rows
        r_s = _score(ms_s, False, train_s)
        assert np.allclose(np.asarray(r_s["lr_matrix"], float), L[:, take], equal_nan=True), \
            f"{gene}: standard fit scores its rows differently on the all-assayed rows"
        assert np.isclose(r_s["median_prior"], r["median_prior"]), f"{gene}: prior differs on the all-assayed rows"
    p5 = np.asarray(r["points"], float)
    assert np.array_equal(np.nan_to_num(_points_at(r, 5)), np.nan_to_num(p5)), f"{gene}: q = 5 does not give the points"
    ev, lab = _eval_labels(ms_s, 0, 1, "labelseq")
    std_row = np.zeros(len(ids), bool)
    std_row[take] = True
    eval_label = np.full(len(ids), -1)
    eval_label[take[np.flatnonzero(ev)]] = lab
    # the comparator: each readout calibrated alone (univariate ExCALIBR), combined by the
    # nonconflicting rule, on the standard rows (as the P-KNN prep / gene performance scatter)
    with contextlib.redirect_stdout(io.StringIO()):
        uv = None if single else _uv_nonconflicting_points(gene, "labelseq", ms_s)
    uv_points = np.full(len(ids), np.nan)
    if uv is not None:
        uv_points[take] = np.nan_to_num(np.asarray(uv, float))
    # out-of-bag p5/p95 points of the controls (bootscheme_compare score), rows of the fit's own scoreset
    oob = np.full(len(ids), np.nan)
    f = cond / "bootscheme_oob.csv"
    n_oob = 0
    if f.exists():
        o = pd.read_csv(f).query("dataset == @dsn and config == @cfg")
        nat_ids = [str(v) for v in native.kept_variants]
        rows = np.array([pos[nat_ids[i]] for i in o.row.to_numpy(int)])
        oob[rows] = o.points.to_numpy(float)
        n_oob = len(o)
    X = np.asarray(ms_a.scores, float)
    sa = np.asarray(ms_a._sample_assignments, bool)
    out = dict(ids=np.asarray(ids), dims=np.asarray([B.readout_name(n) for n in ms_a.dataset_names]), X=X, sa=sa,
               sample_names=np.asarray([str(n) for n in getattr(ms_a, "_sample_names", ms_a.sample_names)]),
               std_row=std_row, eval_label=eval_label, L=L.astype(np.float32),
               priors=np.asarray(r["priors"], float), median_prior=float(r["median_prior"]),
               tau_p_log=np.asarray(r["tau_p_log"], float), tau_b_log=np.asarray(r["tau_b_log"], float),
               points_p5=p5, points_q=_points_at(r, spec["q"], spec["q_ben"]), oob_points_p5=oob, uv_points=uv_points,
               groups=np.asarray(groups))
    pm = phenotype_masks(ms_a, "labelseq", gene) if roles else {}
    for g in groups:
        a = r["aux_results"][roles[g]]
        out[f"aux_L__{g}"] = np.asarray(a["lr_matrix"], float).astype(np.float32)
        out[f"aux_tau_p__{g}"] = np.asarray(a["tau_p_log"], float)
        out[f"aux_tau_b__{g}"] = np.asarray(a["tau_b_log"], float)
        out[f"aux_prior__{g}"] = float(a["median_prior"])
        out[f"aux_points__{g}"] = _points_at(a, spec["q_phenotype"])
        out[f"aux_points_p5__{g}"] = np.asarray(a["points"], float)
        out[f"members__{g}"] = pm[g]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = spec.get("name", gene)
    tmp = out_dir / f"{stem}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_dir / f"{stem}.npz")
    info = dict(gene=gene, spec=spec, results_json=rj, clinvar_marker=got, n_rows=len(ids), n_std_rows=int(std_row.sum()),
                n_boots=int(L.shape[0]), n_valid=int(r.get("n_valid", L.shape[0])), n_oob_rows=n_oob,
                n_plp=int((eval_label == 1).sum()), n_blb=int((eval_label == 0).sum()),
                median_prior=round(float(r["median_prior"]), 4), readouts=out["dims"].tolist(),
                pattern_weight_mode=pw_mode, pattern_weights=pw_info,
                groups={g: dict(role=roles[g], n=int(pm[g].sum()), prior=round(out[f"aux_prior__{g}"], 4)) for g in groups},
                seconds=round(time.time() - t0, 1))
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=1))
    print(f"[paper-model] {stem}: {info['n_rows']} rows ({info['n_std_rows']} standard), {info['n_boots']} fits, "
          f"P/LP {info['n_plp']} B/LB {info['n_blb']}, prior {info['median_prior']}, groups {list(info['groups'])} "
          f"[{info['seconds']}s]", flush=True)
    return info


def _pattern_train_rows(spec, ms_a, ms_s):
    """Each bootstrap fit's training rows for pattern-weight re-estimation, as
    rows of ms_a (always scored) and of ms_s (scored for the standard-arm
    check): {seed: {sample: rows, with repeats}} (pattern_weights.train_rows,
    matched in the fit's own scoreset: ms_a for a pool fit, ms_s otherwise).
    A standard fit's rows are mapped onto ms_a by variant id; ms_a's
    all-assayed sample (after the fit's samples) gets none, so it keeps its
    global weights. ({}, {}) when no row is partially measured (nothing is
    re-estimated, e.g. single-readout refits); (None, None) for a mode that
    re-estimates from all of a sample's rows."""
    from mv_analysis.pattern_weights import MODES, train_rows
    mode = spec["pattern_weight_mode"]
    obs = ~np.isnan(np.asarray(ms_a.scores, float))
    n_partial = int((obs.any(axis=1) & ~obs.all(axis=1)).sum())
    info = dict(mode=mode, n_partial_rows=n_partial)
    if (MODES[mode] or {}).get("MV_MARGINAL_WEIGHT_TRAIN") != "1":
        return None, None, info
    if not n_partial:
        return {}, {}, info
    native = ms_a if spec["pool"] else ms_s
    with contextlib.redirect_stdout(io.StringIO()):
        rows, _, miss = train_rows(spec["condition"], spec["dataset"], native)
    if miss:
        raise RuntimeError(f"{spec['gene']}: {miss} training rows not matched to the scoreset")
    info.update(n_seeds=len(rows), unmatched=int(miss))
    if spec["pool"]:
        return rows, None, info
    names_a = [str(n) for n in getattr(ms_a, "_sample_names", ms_a.sample_names)]
    names_s = [str(n) for n in getattr(ms_s, "_sample_names", ms_s.sample_names)]
    S_a, S_s = np.asarray(ms_a.sample_assignments).shape[1], np.asarray(ms_s.sample_assignments).shape[1]
    assert names_a[:len(names_s)] == names_s and S_a >= S_s, f"{spec['gene']}: samples {names_s} vs {names_a}"
    pos = {str(v): i for i, v in enumerate(ms_a.kept_variants)}
    take = np.array([pos[str(v)] for v in ms_s.kept_variants])
    rows_a = {seed: {**{s: take[v] for s, v in r.items()}, **{s: np.zeros(0, int) for s in range(S_s, S_a)}}
              for seed, r in rows.items()}
    return rows_a, rows, info


# ---------------------------------------------------------------- data release on the picks (labelseq_paper.py)
#
# The archived-fit stages above (attribution, table, sankeys, figures, bundle) read
# the conference fits through the P-KNN prep at q = 5. The paper-* stages below do
# the same on the paper picks (labelseq_paper: one picked fit per gene, scored by
# paper-model at the pick's q / q_ben), into MV_LABELSEQ_OUTPUT_DIR (the paper
# pipeline points it at <paper work dir>/release), reusing the same table layout,
# Brnich, sankey and figure code.

ARCHIVE_WIDE = Path("/data/ross/assay_calibration/labelseq/mv_outputs/labelseq_variant_table.tsv.gz")
PAPER_SAMPLES = {"PLP": "Pathogenic/Likely Pathogenic", "BLB": "Benign/Likely Benign", "gnomAD": "population",
                 "synonymous": "Synonymous"}


def stage_paper_attribution(gene, spec, models_dir, workers=8):
    """Readout attribution and the per-readout univariate comparator for one
    picked model (labelseq_paper stage attribution_<gene>), from its stored
    fits only.

    Every readout subset S is scored on every assayed variant (the
    paper-model rows) with the readouts outside S marginalized out (set
    missing; review_assay_contribution._MaskedMS, as the archived attribution
    stage), the pick's pattern-weight mode and phenotype groups as
    paper-model. v(S) = the combined log LR+ at the pick's percentiles: the
    q-th percentile of log LR+ if above 0, the q_ben-th if below 0, else 0;
    v({}) = 0. Exact Shapley terms (sum to v(all)) and leave-one-out changes
    v(all) - v(all but r). The full set is rescored and checked against the
    paper-model's stored log LR+.

    Also, on the same rows: each readout's own univariate ExCALIBR points and
    their nonconflicting aggregate (checked against paper-model's comparator
    on the standard rows), and each control's number of out-of-bag fits
    (bootscheme_oob.csv). -> <MV_LABELSEQ_OUTPUT_DIR>/attribution/<gene>.npz
    and .json."""
    from analysis.all_variant_evidence import _combine_directional_log_lr
    from mv_analysis import brnich_regions as B
    from mv_analysis import review_decomposition as D
    from mv_analysis import uv_agg, uv_sources
    from mv_analysis.phenotype_samples import phenotype_roles
    from mv_analysis.report import _uv_nonconflicting_points
    from mv_analysis.review_assay_contribution import _MaskedMS
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rj, _ = _paper_checks(gene, spec)
    stem = spec.get("name", gene)
    mz = np.load(Path(models_dir) / f"{stem}.npz")
    cfg, dsn, meta = spec["config"], spec["dataset"], {"cluster_idx": 0}
    roles = phenotype_roles("labelseq", gene)
    ms_a = _run_ms(gene, meta, rj, True)
    ms_s = _run_ms(gene, meta, rj, False)
    ids = [str(v) for v in ms_a.kept_variants]
    assert ids == [str(v) for v in mz["ids"]], f"{gene}: scoreset rows differ from the paper-model rows"
    train = _pattern_train_rows(spec, ms_a, ms_s)[0] if spec.get("pattern_weight_mode", "global") != "global" else None
    names = [str(n) for n in ms_a.dataset_names]
    n, full = len(names), (1 << len(names)) - 1
    q, qb = float(spec["q"]), float(spec["q_ben"])

    def comb(L):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return _combine_directional_log_lr(np.nanpercentile(L, q, axis=0), np.nanpercentile(L, qb, axis=0))
    v = np.zeros((1 << n, len(ids)))
    for S in sorted(range(1, 1 << n), key=lambda x: -bin(x).count("1")):  # full set first: its check fails fast
        masked = tuple(nm for i, nm in enumerate(names) if not S >> i & 1)
        r = _paper_score(gene, _MaskedMS(ms_a, masked), rj, dsn, cfg, roles, bool(roles), train, workers)
        L = np.asarray(r["lr_matrix"], float)
        if S == full:
            ref = np.asarray(mz["L"], float)
            assert L.shape == ref.shape and np.allclose(L, ref, rtol=1e-5, atol=1e-4, equal_nan=True), \
                f"{gene}: rescored full model differs from the paper-model log LR+"
        v[S] = np.nan_to_num(comb(L))  # no readout of S measured: no evidence
        print(f"  [paper-attribution] {gene} subset {S:>2d}/{full} (masked {list(masked)}) "
              f"[{time.time() - t0:.0f}s]", flush=True)
    phi = D.shapley(v, n)
    assert np.allclose(phi.sum(0), v[full]), f"{gene}: Shapley terms do not sum to the combined log LR+"
    loo = np.stack([v[full] - v[full & ~(1 << i)] for i in range(n)])
    # the comparator per readout on every row, and its aggregate (paper-model: standard rows only)
    with contextlib.redirect_stdout(io.StringIO()):
        uv = uv_sources.load_uv_points(gene, ms_a, "labelseq")
        uv_s = _uv_nonconflicting_points(gene, "labelseq", ms_s)
    uv_names = [B.readout_name(x) for x in uv[0]] if uv is not None else []
    uv_mat = np.asarray(uv[1], float) if uv is not None else np.zeros((0, len(ids)))
    uv_nc = np.asarray(uv_agg.aggregate_nonconflicting(uv_mat), float) if uv is not None else np.full(len(ids), np.nan)
    pos = {x: i for i, x in enumerate(ids)}
    take = np.array([pos[str(x)] for x in ms_s.kept_variants])
    uv_check = dict(n=len(take), mismatch=int((np.nan_to_num(uv_nc[take]) != np.nan_to_num(
        np.asarray(uv_s, float) if uv_s is not None else np.full(len(take), np.nan))).sum()))
    # out-of-bag fits per control (bootscheme_oob.csv, rows of the fit's own scoreset)
    n_oob = np.full(len(ids), np.nan)
    f = Path(spec["condition"]) / "bootscheme_oob.csv"
    if f.exists():
        o = pd.read_csv(f).query("dataset == @dsn and config == @cfg")
        nat = [str(x) for x in (ms_a if spec["pool"] else ms_s).kept_variants]
        n_oob[[pos[nat[i]] for i in o.row.to_numpy(int)]] = o.n_oob.to_numpy(float)
    ATTR_DIR.mkdir(parents=True, exist_ok=True)
    out = dict(readouts=np.asarray([B.readout_name(x) for x in names]), variants=np.asarray(ids), v=v, v_full=v[full],
               phi=phi, loo=loo, uv_names=np.asarray(uv_names), uv_mat=uv_mat, uv_nonconflicting=uv_nc,
               n_oob=n_oob, q=q, q_ben=qb)
    tmp = ATTR_DIR / f"{stem}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, ATTR_DIR / f"{stem}.npz")
    info = dict(gene=gene, spec=spec, n_rows=len(ids), readouts=out["readouts"].tolist(), n_subsets=full,
                uv_readouts=uv_names, uv_check_standard_rows=uv_check, seconds=round(time.time() - t0, 1))
    (ATTR_DIR / f"{stem}.json").write_text(json.dumps(info, indent=1))
    print(f"[paper-attribution] {gene}: {n} readouts, {full} subsets, {len(ids)} rows; univariate vs paper-model "
          f"on standard rows: {uv_check['mismatch']} / {uv_check['n']} differ [{info['seconds']}s]", flush=True)
    if uv_check["mismatch"]:
        raise AssertionError(f"{gene}: univariate comparator differs from paper-model's on the standard rows")
    return info


def _thr_points(lo, hi, tau_p, tau_b):
    """Points from a pathogenic bound lo and a benign bound hi against the
    model's log thresholds (NaN where either bound is missing)."""
    pts = np.zeros(len(lo))
    for pv in range(1, len(tau_p) + 1):
        pts[lo >= tau_p[pv - 1]] = pv
    for pv in range(1, len(tau_b) + 1):
        pts[hi <= tau_b[pv - 1]] = -pv
    return np.where(np.isfinite(lo) & np.isfinite(hi), pts, np.nan)


def paper_gene_rows(gene, spec, models_dir):
    """The release table's rows for one picked model (one row per assayed
    protein variant), in the archived table's layout (gene_rows), plus the
    pick (mv_model, mv_q, mv_q_ben, in_standard_rows) and mv_points_p5."""
    from analysis.all_variant_evidence import (POINTS_TO_EVIDENCE_CODE, _combine_directional_log_lr,
                                               _posterior_from_log_lr, _reconcile_log_lr_with_points)
    from mv_analysis import brnich_regions as B
    from mv_analysis.variant_tables import EXTRA_PERCENTILES, labelseq_protein_key
    m = np.load(Path(models_dir) / f"{gene}.npz")
    a = np.load(ATTR_DIR / f"{gene}.npz")
    ids = [str(v) for v in m["ids"]]
    assert list(a["variants"]) == ids, f"{gene}: attribution rows differ from the model's"
    names = [str(x) for x in m["dims"]]
    assert list(a["readouts"]) == names, f"{gene}: attribution readouts differ"
    q, qb = float(spec["q"]), float(spec["q_ben"])
    assert np.isclose(float(a["q"]), q) and np.isclose(float(a["q_ben"]), qb), f"{gene}: attribution at another q"
    X, L = np.asarray(m["X"], float), np.asarray(m["L"], float)
    tp, tb = np.asarray(m["tau_p_log"], float), np.asarray(m["tau_b_log"], float)
    sn = [str(x) for x in m["sample_names"]]
    sa = np.asarray(m["sa"], bool)

    def sample(k):
        return sa[:, sn.index(PAPER_SAMPLES[k])] if PAPER_SAMPLES[k] in sn else np.zeros(len(ids), bool)
    syn, plp, blb = sample("synonymous"), sample("PLP"), sample("BLB")

    def pct(x):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            return np.nanpercentile(L, x, axis=0)
    points = np.asarray(m["points_q"], float)
    assert np.array_equal(np.nan_to_num(_thr_points(pct(q), pct(qb), tp, tb)), np.nan_to_num(points)), \
        f"{gene}: thresholds do not reproduce the model's points at q"
    pk = [labelseq_protein_key(v) for v in ids]
    out = pd.DataFrame({"gene": gene.upper(), "is_nu": False, "protein_variant": pk})
    out["consequence"] = [_consequence(p) for p in pk]
    out["mv_model"] = f"{'staged' if spec['pool'] else 'standard'} K{spec['K']}"
    out["mv_q"], out["mv_q_ben"] = q, qb
    out["in_standard_rows"] = np.asarray(m["std_row"], bool)
    out["fit_clinvar_release"] = LABELSEQ_CLINVAR_RELEASE
    out["fit_control_label"] = np.where(plp, "P/LP", np.where(blb, "B/LB", None))
    for k in PAPER_SAMPLES:
        out[f"sample_{k}"] = sample(k)
    out["mv_fitted"] = np.column_stack([sample(k) for k in PAPER_SAMPLES]).any(1)
    out["scores"] = _dicts(names, X)
    out["syn_z"] = _dicts(names, B.synonymous_z(X, syn))
    uv_names = [str(x) for x in a["uv_names"]]
    out["excalibr_points"] = _dicts(uv_names, np.asarray(a["uv_mat"], float).T if len(uv_names)
                                    else np.empty((len(ids), 0)), 0)
    out["excalibr_combined_points"] = np.asarray(a["uv_nonconflicting"], float)
    out["mv_points"] = points
    out["mv_points_p5"] = np.asarray(m["points_p5"], float)
    for x in EXTRA_PERCENTILES:
        out[f"mv_points_p{x}"] = _thr_points(pct(x), pct(100 - x), tp, tb)
    med = pct(50)
    out["mv_points_median_lr"] = _thr_points(med, med, tp, tb)
    out["mv_points_oob"] = np.asarray(m["oob_points_p5"], float)
    out["mv_n_oob_fits"] = np.asarray(a["n_oob"], float)
    out["mv_evidence_code"] = [POINTS_TO_EVIDENCE_CODE.get(int(p)) if np.isfinite(p) else None for p in points]
    for x in LOG_LR_PERCENTILES:
        out[f"mv_log_lr_p{x}"] = pct(x)
    comb = _combine_directional_log_lr(pct(q), pct(qb))
    assert np.allclose(np.nan_to_num(comb), np.asarray(a["v_full"], float), atol=1e-3), \
        f"{gene}: attribution's full-model log LR+ differs from the table's"
    out["mv_log_lr_combined"] = comb
    ok = np.isfinite(points)
    rec = np.full(len(ids), np.nan)
    rec[ok] = _reconcile_log_lr_with_points(comb[ok], points[ok], tp, tb)
    prior = float(m["median_prior"])
    out["mv_lr_plus"] = np.exp(rec)
    out["mv_prior_median"] = prior
    out["mv_posterior"] = _posterior_from_log_lr(rec, prior)
    phi, loo = np.asarray(a["phi"], float).T, np.asarray(a["loo"], float).T
    tot = np.abs(phi).sum(1, keepdims=True)
    share = np.where(tot > 0, np.abs(phi) / np.where(tot > 0, tot, 1), np.nan)
    measured = ~np.isnan(X)
    out["mv_shapley"] = _dicts(names, np.where(measured, phi, np.nan))
    out["mv_shapley_share"] = _dicts(names, np.where(measured, share, np.nan))
    out["mv_loo"] = _dicts(names, np.where(measured, loo, np.nan))
    mis = np.array([c == "missense" for c in out["consequence"]])
    pats = []
    for ctrl, pre in BRNICH_SETTINGS:
        keep = mis if ctrl == "missense" else True
        ev, pt = B.per_readout_brnich(X, names, syn, plp & keep, blb & keep, pseudocount="if_zero")
        for c in ("points", "code", "readout", "bin", "oddspath", "readout_points"):
            out[f"{pre}_{c}"] = ev[c].to_numpy()
        pats.append(pt.assign(gene=gene.upper(), controls=ctrl))
    return out, pd.concat(pats, ignore_index=True)


def _paper_check_archive(r, arch):
    """Columns that don't depend on the MV model (Brnich, ExCALIBR, scores)
    against the archived table on the protein variants both have: their
    mismatch counts (the MV columns differ by design: other fits)."""
    a = arch[arch["gene"] == r["gene"].iloc[0]].drop_duplicates("protein_variant").set_index("protein_variant")
    t = r.drop_duplicates("protein_variant").set_index("protein_variant")
    both = t.index.intersection(a.index)
    out = dict(n_rows=len(r), n_archive=len(a), n_both=len(both))
    for c in ("brnich_points", "brnich_missensecontrols_points", "excalibr_combined_points"):
        x, y = pd.to_numeric(t.loc[both, c], errors="coerce"), pd.to_numeric(a.loc[both, c], errors="coerce")
        out[c] = int(((x.fillna(-99) != y.fillna(-99))).sum())
    for c in ("excalibr_points", "scores", "fit_control_label"):
        x, y = t.loc[both, c], a.loc[both, c]
        out[c] = int((x.fillna("") .astype(str) != y.fillna("").astype(str)).sum())
    return out


def stage_paper_table(picks_file, models_dir):
    """The release table on the picks: labelseq_variant_table.tsv.gz (one row
    per gene and assayed protein variant, the archived layout + the pick's
    columns), brnich_readouts.csv, checks.json and README.md in
    MV_LABELSEQ_OUTPUT_DIR. checks.json: per gene, the attribution and
    univariate checks and the model-independent columns against the archived
    table (_paper_check_archive)."""
    from mv_analysis import variant_tables as V
    warnings.filterwarnings("ignore")
    V._labelseq_input = functools.lru_cache(maxsize=1)(_labelseq_input_cached)
    picks = json.loads(Path(picks_file).read_text())
    if picks["clinvar_release"] != LABELSEQ_CLINVAR_RELEASE:
        raise RuntimeError(f"picks ClinVar {picks['clinvar_release']} vs process {LABELSEQ_CLINVAR_RELEASE}")
    arch = pd.read_csv(ARCHIVE_WIDE, sep="\t", low_memory=False) if ARCHIVE_WIDE.exists() else None
    LABELSEQ_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, pats, checks = [], [], {}
    for gene, spec in picks["genes"].items():
        r, p = paper_gene_rows(gene, spec, models_dir)
        df_in, _, _ = V.input_table(gene, {"labelseq"})
        r = r.join(_labels(df_in), on="protein_variant")
        for rel in ("2025", "2026"):
            r[f"is_vus_{rel}"] = r[f"is_vus_{rel}"].fillna(False).astype(bool)
        a = json.loads((ATTR_DIR / f"{gene}.json").read_text())
        checks[gene] = dict(duplicate_protein_variants=int(r["protein_variant"].duplicated().sum()),
                            univariate_vs_paper_model_standard_rows=a["uv_check_standard_rows"],
                            archive=_paper_check_archive(r, arch) if arch is not None else None)
        rows.append(r[column_order(r.columns)])
        pats.append(p)
        print(f"[paper-table] {gene}: {len(r):,} variants; {checks[gene]}", flush=True)
    wide = pd.concat(rows, ignore_index=True)
    wide = wide[column_order(wide.columns)]
    wide.to_csv(WIDE, sep="\t", index=False, compression=GZIP)
    WIDE_PKL.parent.mkdir(parents=True, exist_ok=True)
    wide.to_pickle(WIDE_PKL)
    pats = pd.concat(pats, ignore_index=True)
    pats[["gene", "controls"] + [c for c in pats.columns if c not in ("gene", "controls")]] \
        .to_csv(LABELSEQ_OUTPUT_DIR / "brnich_readouts.csv", index=False)
    (LABELSEQ_OUTPUT_DIR / "checks.json").write_text(json.dumps(checks, indent=1))
    (LABELSEQ_OUTPUT_DIR / "README.md").write_text(_readme(picks=picks))
    print(f"[paper-table] {len(wide):,} variants -> {WIDE}", flush=True)
    return wide


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["oob", "attribution", "table", "sankeys", "figures", "bundle", "all",
                                      "evidence3d", "kscreen", "review", "reviewfigs", "reviewkdiag", "reviewsupport", "reviewunsup",
                                      "bootsel", "paper-model", "paper-attribution", "paper-table", "paper-figures",
                                      "paper-bundle"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--genes", nargs="*", default=None, help="kscreen / review: genes (default: the 11 with P/LP)")
    ap.add_argument("--sources", nargs="*", choices=list(SOURCES) + ["attribution"],
                    help="sankeys: only these sankey sources (and/or the attribution figures)")
    ap.add_argument("--spec", help="paper-model: the gene's resolved pick (JSON file from labelseq_paper)")
    ap.add_argument("--out", help="paper-model: output directory")
    ap.add_argument("--models", help="paper-attribution / paper-table: the paper-model output directory")
    ap.add_argument("--picks", help="paper-table / paper-figures / paper-bundle: picks_resolved.json of labelseq_paper")
    a = ap.parse_args()
    if a.stage == "paper-model":  # one gene, run by mv_analysis/labelseq_paper.py
        spec = json.loads(Path(a.spec).read_text())
        stage_paper_model(spec["gene"], spec, a.out, workers=a.workers)
        return
    if a.stage == "paper-attribution":  # one gene, run by labelseq_paper.py
        spec = json.loads(Path(a.spec).read_text())
        stage_paper_attribution(spec["gene"], spec, a.models, workers=a.workers)
        return
    if a.stage in ("paper-table", "paper-figures", "paper-bundle"):  # the release on the picks, labelseq_paper.py
        picks = json.loads(Path(a.picks).read_text())
        if a.stage == "paper-table":
            stage_paper_table(a.picks, a.models)
        elif a.stage == "paper-figures":
            qs = {(float(s["q"]), float(s["q_ben"])) for s in picks["genes"].values()}
            stage_sankeys(scopes=("non_nu",),
                          oob_label=" (out-of-bag)" if qs == {(5.0, 95.0)} else " (out-of-bag, p5/p95)")
            stage_figures()
        else:
            stage_bundle(genes=list(picks["genes"]), picks=picks)
        return
    LABELSEQ_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.stage in ("oob", "all"):
        stage_oob(a.workers)
    if a.stage in ("attribution", "all"):
        stage_attribution(a.workers)
    if a.stage in ("table", "all"):
        stage_table(max(1, a.workers // 2))
    if a.stage in ("sankeys", "all"):
        stage_sankeys(a.sources)
    if a.stage in ("figures", "all"):
        stage_figures()
    if a.stage in ("bundle", "all"):
        stage_bundle()
    if a.stage == "evidence3d":
        stage_evidence_3d(a.workers)
    if a.stage == "kscreen":
        stage_kscreen(a.genes or None, workers=a.workers)
    if a.stage == "review":
        stage_review(a.genes or None, workers=a.workers)
    if a.stage == "reviewunsup":
        stage_review_unsup(a.genes or None)
    if a.stage == "reviewsupport":
        stage_review_support(a.genes or None)
    if a.stage == "reviewkdiag":
        stage_review_kdiag(a.genes or None)
    if a.stage == "reviewfigs":
        stage_review_figs(a.genes or None, workers=a.workers)
    if a.stage == "bootsel":
        stage_bootsel(a.genes or None, workers=a.workers)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""LABEL-seq paper pipeline: every number, table and figure Ross contributes to
the LABEL-seq paper (ExCALIBR-MV evidence on the LABEL-seq genes and the
phenotype-specific calibration), built from the picked fits only.

One picks file drives everything (`MV_LABELSEQ_PICKS`, default
mv_analysis/data/labelseq_picks.json): per gene the fit run, arm (standard or
staged all-assayed), K, and the evidence percentiles q (pathogenic bound),
q_ben (benign bound, default 100 - q) and q_phenotype. Its clinvar_release is
checked against every picked condition's clinvar_release.txt (LABEL-seq:
ClinVar 2026 now, Dec 2026 final).

Stages (analysis/paper_pipeline.py; a stage reruns when its inputs, code,
params or upstream change, or an output is missing or older than an input):
  picks          resolve the picks, check each condition's files and ClinVar
                 marker -> <work>/picks_resolved.json
  model_<gene>   score the gene's picked fit at its q (labelseq_report
                 paper-model, its own process): every assayed variant, the
                 controls, out-of-bag points, the univariate comparator and
                 each phenotype group of PHENOTYPE_SAMPLE_GROUPS -> <work>/models/
                 A pick change reruns only that gene's stage and the aggregates.
  evidence       per-gene control metrics (in-sample at q, in-sample p5/p95,
                 out-of-bag p5/p95; MV vs univariate MCC) and the per-variant table
  phenotype      per gene with phenotype groups: per-phenotype recall,
                 precision and strength, and the phenotype evidence figure
                 (3-D for 3+ readouts, 2-D for 2)
  figures        per-gene evidence overview (MV vs univariate MCC; control
                 points), per-gene 3-D evidence by sample class
  pw_model_<gene>  the same fit scored with the other pattern-weight mode
                 (picks "pattern_weight_mode", default global = production;
                 the comparison mode is PW_COMPARE_MODE, the MV paper's
                 support0.1_loo_train) -> <work>/models/pattern_weights/
  pattern_weights  with vs without pattern-weight re-estimation: control
                 metrics (all controls and partially measured ones),
                 phenotype metrics, changed variants -> results/pattern_weights_*.csv
  manuscript     macros.tex (registered numbers, \\Name{} in the .tex files of
                 the paper folder), tables/, figures (real files), manifest.json
                 (git, stage keys, picks hash, fit roots), build_report.md ->
                 four_paper_planning/04_LABEL-seq_ExCALIBR-MV/Figures/generated/

    python -m mv_analysis.labelseq_paper --status
    python -m mv_analysis.labelseq_paper --build [STAGE ...]
    python -m mv_analysis.labelseq_paper --force model_ret

Heavy intermediates go to `MV_LABELSEQ_PAPER_DIR` (default
/data/ross/assay_calibration/labelseq/paper); nothing is written into fit roots.
Out-of-bag points are those of bootscheme_compare score (p5/p95 only) until
out-of-bag scoring at other percentiles exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The environment before anything here imports mv_analysis.config: config
# exports run settings it derives from its own fits directory (MV_ROW_BUILDER,
# MV_CLINVAR_DEFAULT_RELEASE, MV_STRATA, ...) into os.environ, and stages run
# in this process (phenotype, ...) import it. Model subprocesses must start
# from this clean copy, or they inherit e.g. rows=legacy and rebuild the
# LABEL-seq rows differently from the fit (2026-12-08 bug: single-readout and
# restart-family scorings after the phenotype stage ran with legacy rows).
_CLEAN_ENV = dict(os.environ)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.paper_pipeline import PAPER_HUB, REPO_ROOT, Pipeline, Stage, cli, copy_figure, run_module  # noqa: E402

PICKS_FILE = Path(os.environ.get("MV_LABELSEQ_PICKS", REPO_ROOT / "mv_analysis" / "data" / "labelseq_picks.json"))
WORK = Path(os.environ.get("MV_LABELSEQ_PAPER_DIR", "/data/ross/assay_calibration/labelseq/paper"))
PAPER_DIR = PAPER_HUB / "04_LABEL-seq_ExCALIBR-MV"
GEN = PAPER_DIR / "Figures" / "generated"
META = WORK / "manuscript_meta"  # manifest.json, build_report.md: provenance next to the fits, not in the paper folder
MODELS, SPECS, RESULTS, FIGS, LOGS = (WORK / d for d in ("models", "specs", "results", "figures", "logs"))
MODEL_WORKERS = int(os.environ.get("MV_LABELSEQ_PAPER_WORKERS", "8"))
LABELSEQ_INPUT = Path("/data/ross/assay_calibration/labelseq/labelseq-annotated-20260529.flat.tsv.gz")
UV_CALIB_DIR = Path(os.environ.get("MV_LABELSEQ_UV_CALIB", "/data/ross/assay_calibration/labelseq_uv_calib"))
MV = REPO_ROOT / "mv_analysis"
SRC = REPO_ROOT / "src" / "assay_calibration"
MODEL_CODE = [MV / "labelseq_report.py", MV / "phenotype_samples.py", MV / "report.py", MV / "uv_sources.py",
              MV / "pattern_weights.py",
              MV / "uv_agg.py", SRC / "multivariate_data" / "labelseq.py",
              SRC / "multivariate_analysis" / "mv_calibration.py"]
STRONG = 4  # "strong" evidence: >= +4 for P/LP, <= -4 for B/LB


# ---------------------------------------------------------------- picks

def load_picks():
    return json.loads(PICKS_FILE.read_text())


def picks_sha():
    return hashlib.sha256(PICKS_FILE.read_bytes()).hexdigest()


def resolve_pick(gene, picks=None):
    """The gene's pick as the model stage needs it (condition directory,
    config, dataset, pool, percentiles, expected ClinVar release)."""
    picks = picks or load_picks()
    p = picks["genes"][gene]
    arm, k = p["arm"], int(p["K"])
    q = float(p.get("q", picks.get("default_q", 5)))
    cond = p.get("condition") or f"{picks['runs'][p['run']]}/{arm}/labelseq/tau_0.1"
    spec = dict(gene=gene, run=p.get("run"), arm=arm, K=k, condition=str(cond),
                config=p.get("config", f"{k}c_unc"), dataset=p.get("dataset", f"{gene}_labelseq_mv"),
                pool=bool(p.get("pool", arm.startswith("staged"))), q=q, q_ben=float(p.get("q_ben", 100 - q)),
                q_phenotype=float(p.get("q_phenotype", q)), clinvar_release=str(picks["clinvar_release"]),
                axes=p.get("axes"))
    # pattern-weight re-estimation (MV paper rule since 2026-12-08); global =
    # production, and then left out of the spec so existing stages keep their keys
    pw = p.get("pattern_weight_mode", picks.get("pattern_weight_mode", "global"))
    if pw != "global":
        spec["pattern_weight_mode"] = pw
    return spec


def pw_mode(spec):
    return spec.get("pattern_weight_mode", "global")


def run_model(args, spec, log, cmd="paper-model", env=None):
    """labelseq_report `cmd` (default paper-model) in its own process, from
    the environment this module started with (_CLEAN_ENV) plus
    model_env(spec) and `env`."""
    saved = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(_CLEAN_ENV)
        run_module("mv_analysis.labelseq_report", [cmd, *args], env={**model_env(spec), **(env or {})}, log=log)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def model_env(spec):
    """Environment of a labelseq_report paper-model process for this spec."""
    return {"MV_LABELSEQ_FITS_DIR": str(spec["condition"]), "MV_LABELSEQ_CLINVAR_RELEASE": spec["clinvar_release"],
            "MV_LABELSEQ_OUTPUT_DIR": str(WORK / "report_env"), "MV_PATTERN_WEIGHT_MODE": pw_mode(spec)}


def model_label(spec):
    return f"{'staged' if spec['pool'] else 'standard'} K{spec['K']}"


def genes():
    return list(load_picks()["genes"])


def phenotype_genes():
    """Picked genes with phenotype groups in PHENOTYPE_SAMPLE_GROUPS (generic: add
    a gene there and it is analysed here)."""
    from mv_analysis.phenotype_samples import phenotype_roles
    return [g for g in genes() if phenotype_roles("labelseq", g)]


def stage_picks():
    """Resolve every pick; check its condition holds the results file and that
    the ClinVar marker matches the picks' release."""
    picks = load_picks()
    out, bad = {}, []
    for g in picks["genes"]:
        s = resolve_pick(g, picks)
        cond = Path(s["condition"])
        marker = cond.parent / "clinvar_release.txt"
        got = marker.read_text().strip() if marker.exists() else None
        rb = cond.parent / "row_builder.txt"
        s.update(clinvar_marker=got, row_builder=rb.read_text().strip() if rb.exists() else None,
                 results_exists=(cond / "bootstrap_results.json.gz").exists(),
                 oob_exists=(cond / "bootscheme_oob.csv").exists())
        if got != s["clinvar_release"]:
            bad.append(f"{g}: ClinVar marker {marker} = {got!r}, picks expect {s['clinvar_release']!r}")
        if not s["results_exists"]:
            bad.append(f"{g}: no bootstrap_results.json.gz in {cond}")
        out[g] = s
        print(f"  {g:5s} {model_label(s):12s} q {s['q']:g}/{s['q_ben']:g} (phenotype {s['q_phenotype']:g})  "
              f"ClinVar {got}  {cond}")
    if bad:
        raise RuntimeError("picks do not resolve:\n  " + "\n  ".join(bad))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "picks_resolved.json").write_text(json.dumps(
        dict(picks_file=str(PICKS_FILE), sha256=picks_sha(), status=picks.get("status"),
             clinvar_release=picks["clinvar_release"], genes=out), indent=1))


def _model_stage(gene):
    spec = resolve_pick(gene)
    cond = Path(spec["condition"])

    def run():
        SPECS.mkdir(parents=True, exist_ok=True)
        f = SPECS / f"{gene}.json"
        f.write_text(json.dumps(spec, indent=1))
        run_model(["--spec", f, "--out", MODELS,
                                                   "--workers", MODEL_WORKERS], spec, LOGS / f"model_{gene}.log")
    return Stage(f"model_{gene}", run=run, params=spec, code=MODEL_CODE,
                 inputs=[cond / "bootstrap_results.json.gz", cond / "bootscheme_oob.csv",
                         cond.parent / "clinvar_release.txt", LABELSEQ_INPUT,
                         (UV_CALIB_DIR, f"{gene}_*/*")],
                 outputs=[MODELS / f"{gene}.npz", MODELS / f"{gene}.json"],
                 doc=f"{gene}: picked model scored at its q")


def load_model(gene, d=None):
    d = Path(d or MODELS)
    z = np.load(d / f"{gene}.npz", allow_pickle=False)
    m = {k: z[k] for k in z.files}
    m["info"] = json.loads((d / f"{gene}.json").read_text())
    return m


# ---------------------------------------------------------------- evidence

def _mcc(pts, lab):
    """MCC over the determinate calls at the evidence-direction operating point
    (>= +1 pathogenic, <= -1 benign), as plot_utils.compute_classification_metrics
    (the MV paper's results tables) computes it."""
    v = np.nan_to_num(np.asarray(pts, float))
    lab = np.asarray(lab, int)
    tp, fn = int(((v >= 1) & (lab == 1)).sum()), int(((v <= -1) & (lab == 1)).sum())
    tn, fp = int(((v <= -1) & (lab == 0)).sum()), int(((v >= 1) & (lab == 0)).sum())
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def control_metrics(pts, lab):
    """Counts and rates over the controls (lab 1 P/LP, 0 B/LB), as the review
    pages count them: recall = correct-direction share, MES = mean points in
    the correct direction (wrong-direction points negative), strong = |points| >= 4."""
    v = np.nan_to_num(np.asarray(pts, float))
    P, B = lab == 1, lab == 0
    nP, nB = int(P.sum()), int(B.sum())
    tp, fn, tn, fp = int((v[P] > 0).sum()), int((v[P] < 0).sum()), int((v[B] < 0).sum()), int((v[B] > 0).sum())
    mp, mb = float(v[P].mean()) if nP else np.nan, float(-v[B].mean()) if nB else np.nan
    keep = P | B
    return dict(n_plp=nP, n_blb=nB, tp=tp, fn=fn, fp=fp, tn=tn,
                recall_plp=tp / nP if nP else np.nan, recall_blb=tn / nB if nB else np.nan,
                determinate=(tp + fn + tn + fp) / max(nP + nB, 1), mes_plp=mp, mes_blb=mb,
                mes_21=(2 * mp + mb) / 3 if nP and nB else np.nan,
                strong_plp=int((v[P] >= STRONG).sum()), strong_blb=int((v[B] <= -STRONG).sum()),
                mcc=_mcc(v[keep], lab[keep].astype(int)) if nP and nB else np.nan)


def protein_key(i):
    s = str(i).strip("()',\" ")
    return s.split(":", 1)[1] if ":" in s else s


def consequence(pk):
    return "synonymous" if pk.endswith("=") else "nonsense" if ("Ter" in pk or pk.endswith("*")) else "missense"


def _median(L):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return np.nanmedian(np.asarray(L, float), axis=0)


def _pct(L, q):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return np.nanpercentile(np.asarray(L, float), q, axis=0)


def stage_evidence():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, rows_multi, tables = [], [], []
    for g in genes():
        m = load_model(g)
        s, lab = m["info"]["spec"], m["eval_label"]
        # non-default metrics (Ross 2026-12-01): controls measured in >= 2 readouts only
        lab_multi = np.where((~np.isnan(m["X"])).sum(1) >= 2, lab, -1)
        base = dict(gene=g.upper(), model=model_label(s), arm=s["arm"], K=s["K"], q=s["q"], q_ben=s["q_ben"],
                    n_readouts=len(m["dims"]), n_boots=m["info"]["n_boots"], prior=m["median_prior"])
        for src, pts in (("insample_q", m["points_q"]), ("insample_p5", m["points_p5"]),
                         ("oob_p5", m["oob_points_p5"]), ("univariate", m["uv_points"])):
            rows.append({**base, "source": src, **control_metrics(pts, lab)})
            rows_multi.append({**base, "source": src, "subset": "multi_readout", **control_metrics(pts, lab_multi)})
        # per-variant table: every assayed variant of the gene
        X, dims = m["X"], [str(d) for d in m["dims"]]
        sa, names = m["sa"], [str(n) for n in m["sample_names"]]
        pk = [protein_key(i) for i in m["ids"]]
        t = pd.DataFrame({"gene": g.upper(), "protein_variant": pk, "consequence": [consequence(p) for p in pk]})
        for j, d in enumerate(dims):
            t[f"score__{d}"] = X[:, j]
        t["n_readouts"] = (~np.isnan(X)).sum(1)
        t["in_standard_rows"] = m["std_row"]
        for j, lab_name in enumerate(["PLP", "BLB", "population", "synonymous"]):
            t[f"sample_{lab_name}"] = sa[:, j] if j < sa.shape[1] else False
        t["control_label"] = np.where(lab == 1, "P/LP", np.where(lab == 0, "B/LB", ""))
        t["model"] = model_label(s)
        t["q"], t["q_ben"] = s["q"], s["q_ben"]
        t["points"] = m["points_q"]
        t["log_lr_plus_q"] = _pct(m["L"], s["q"])
        t["log_lr_plus_q_ben"] = _pct(m["L"], s["q_ben"])
        t["log_lr_plus_median"] = _median(m["L"])
        t["points_p5_p95"] = m["points_p5"]
        t["points_out_of_bag_p5_p95"] = m["oob_points_p5"]
        t["prior"] = m["median_prior"]
        t["univariate_nonconflicting_points"] = m["uv_points"]
        for grp in [str(x) for x in m["groups"]]:
            t[f"phenotype_{grp}_member"] = m[f"members__{grp}"]
            t[f"phenotype_{grp}_points"] = m[f"aux_points__{grp}"]
            t[f"phenotype_{grp}_log_lr_median"] = _median(m[f"aux_L__{grp}"])
        tables.append(t)
    pd.DataFrame(rows).to_csv(RESULTS / "gene_evidence.csv", index=False)
    pd.DataFrame(rows_multi).to_csv(RESULTS / "gene_evidence_multi_readout.csv", index=False)
    v = pd.concat(tables, ignore_index=True)
    lead = [c for c in v.columns if not c.startswith(("score__", "phenotype_"))]
    v = v[lead[:3] + sorted(c for c in v.columns if c.startswith("score__")) + lead[3:]
          + [c for c in v.columns if c.startswith("phenotype_")]]
    v.to_csv(RESULTS / "labelseq_variant_evidence.tsv.gz", sep="\t", index=False,
             compression={"method": "gzip", "compresslevel": 6})
    print(f"  {len(rows)} metric rows, {len(v)} variants -> {RESULTS}")


# ---------------------------------------------------------------- phenotype

def readout_label(d):
    d = str(d)
    fam, _, cond = d.partition("_")
    cond = cond.replace("No_treatment", "").replace("_", " ").strip()
    return fam.capitalize() + (f" ({cond})" if cond else "")


def phenotype_axes(m, spec):
    """Indices of the readouts to draw: the pick's "axes" (readout names) if
    given, else the first three (or two)."""
    dims = [str(d) for d in m["dims"]]
    if spec.get("axes"):
        return [dims.index(a) for a in spec["axes"]]
    return list(range(min(3, len(dims))))


def phenotype_metrics(m):
    """Per phenotype group: recall, precision and strength (memory: judge
    phenotype evidence by these, not P/LP MCC). Each variant gets one class
    (phenotype_evidence.phenotype_classes): benign if its P/LP-vs-B/LB points
    are negative, else the group giving it the most phenotype points if > 0.
      called      members with positive points for their own phenotype
      assigned    members whose class is their own phenotype (recall = assigned / n)
      other       members of the other groups classed as this phenotype
      blb         B/LB controls classed as this phenotype
      precision   assigned / (assigned + other + blb), over the labelled variants
                  (group members and B/LB)
      strength    mean / median own-phenotype points of the assigned members
      population  population (gnomAD) variants classed as this phenotype (context)."""
    from mv_analysis.phenotype_evidence import phenotype_classes
    groups = [str(x) for x in m["groups"]]
    aux = {g: m[f"aux_points__{g}"] for g in groups}
    med = {g: _median(m[f"aux_L__{g}"]) for g in groups}
    cls = phenotype_classes(m["points_q"], aux, med)
    mem = {g: m[f"members__{g}"].astype(bool) for g in groups}
    blb = m["eval_label"] == 0
    pop = m["sa"][:, 2].astype(bool)
    out = []
    for g in groups:
        own = mem[g]
        other = np.zeros_like(own)
        for h in groups:
            if h != g:
                other |= mem[h] & ~own
        a = own & (cls == g)
        n_other, n_blb = int((other & (cls == g)).sum()), int((blb & ~own & (cls == g)).sum())
        p = np.nan_to_num(aux[g])
        out.append(dict(group=g, n_listed=None, n=int(own.sum()), called=int((p[own] > 0).sum()),
                        assigned=int(a.sum()), recall=a.sum() / own.sum() if own.any() else np.nan,
                        other_called=n_other, n_other=int(other.sum()), blb_called=n_blb, n_blb=int(blb.sum()),
                        precision=a.sum() / (a.sum() + n_other + n_blb) if a.sum() + n_other + n_blb else np.nan,
                        mean_points=float(p[a].mean()) if a.any() else np.nan,
                        median_points=float(np.median(p[a])) if a.any() else np.nan,
                        population_called=int((pop & (cls == g)).sum()), n_population=int(pop.sum()),
                        prior=float(m[f"aux_prior__{g}"]),
                        members_general_pathogenic=int((np.nan_to_num(m["points_q"])[own] > 0).sum())))
    return out, cls


def stage_phenotype():
    from mv_analysis.phenotype_evidence import plot_phenotype_evidence_static
    from mv_analysis.phenotype_samples import phenotype_sample_groups
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in phenotype_genes():
        m = load_model(g)
        s = m["info"]["spec"]
        listed = phenotype_sample_groups("labelseq", g)
        mets, _ = phenotype_metrics(m)
        for r in mets:
            r.update(gene=g.upper(), model=model_label(s), q_phenotype=s["q_phenotype"], q=s["q"],
                     n_listed=len(listed[r["group"]][1]), variants=";".join(listed[r["group"]][1]))
            rows.append(r)
        ax = phenotype_axes(m, s)
        groups = [str(x) for x in m["groups"]]
        counts = plot_phenotype_evidence_static(
            m["X"][:, ax], [readout_label(m["dims"][i]) for i in ax], m["points_q"],
            {h: m[f"aux_points__{h}"] for h in groups}, {h: _median(m[f"aux_L__{h}"]) for h in groups},
            {h: m[f"members__{h}"] for h in groups}, FIGS / f"phenotype_{g}.png")
        print(f"  {g}: classes {counts}")
    cols = ["gene", "model", "q", "q_phenotype", "group", "n_listed", "n", "called", "assigned", "recall",
            "other_called", "n_other", "blb_called", "n_blb", "precision", "mean_points", "median_points",
            "population_called", "n_population", "prior", "members_general_pathogenic", "variants"]
    pd.DataFrame(rows, columns=cols).to_csv(RESULTS / "phenotype_evidence.csv", index=False)


# ---------------------------------------------------------------- single readout

SINGLE = WORK / "single_readout"
SINGLE_WORKERS = int(os.environ.get("MV_LABELSEQ_SINGLE_WORKERS", "16"))
# Restart rule of the single-readout refits (stage params: a change refits). The
# pick's own restarts (Gaussian, one skew direction, two skew directions) at their
# own seeds, except that two skew directions become one: on one readout a second
# direction only adds a second half-normal term along the same axis. On RET
# activity (bootstrap 0) it reached the Gaussian restart's held-out likelihood
# (-1.0649) after 80 min against 16 s for the Gaussian and 50 s for one direction.
SINGLE_RULE = dict(restarts="pick's restarts and seeds; latent_q 2 -> 1 unless Gaussian", version=2,
                   stored="every restart's fit (boots/<seed>.json 'fits'), for the restart_family check")
RESTART_FAMILY = WORK / "restart_family"
# Restart families compared by stage restart_family_<gene> against the per-bootstrap best of
# all three (fit_idx 0 = Gaussian, 1 and 2 = one skew direction at two seeds).
FAMILIES = {"gaussian": (0,), "skew": (1, 2), "skew_seed1": (1,)}


def _pick_jobs(spec):
    """The picked fit's stored bootstrap jobs, one per bootstrap (shared_data =
    the bootstrap resample and its held-out rows; jobs_<config> = the restarts),
    from <run>/jobs/array_*.pkl."""
    import pickle
    cond = Path(spec["condition"])
    run_dir = cond.parents[2]
    label = str(cond.relative_to(run_dir))
    out = []
    for f in sorted((run_dir / "jobs").glob("array_*.pkl")):
        with open(f, "rb") as fh:
            out += [j for j in pickle.load(fh) if j["dataset_name"] == spec["dataset"]
                    and j.get("condition") == label and f"jobs_{spec['config']}" in j]
    if not out:
        raise RuntimeError(f"{spec['gene']}: no stored jobs for {label} {spec['config']} in {run_dir / 'jobs'}")
    return sorted(out, key=lambda j: j["bootstrap_seed"])


def single_condition(spec, readout):
    """Fit directory of one readout's refits, laid out as a run condition
    (<gene>/<readout>/<arm>/labelseq/tau_0.1) so labelseq_report scores it
    unchanged."""
    return SINGLE / spec["gene"] / readout / spec["arm"] / "labelseq" / "tau_0.1"


def single_readout_job(job, d, config):
    """One stored bootstrap job restricted to readout d: the same resampled and
    held-out rows where d is observed, the same samples and pool, each restart
    with calibrated_dims [0], the readout's own scaling and SINGLE_RULE."""
    import copy
    sh = dict(job["shared_data"])
    for part in ("train", "val"):
        obs = sh.get(f"{part}_observations")
        if obs is None:
            continue
        keep = ~np.isnan(obs[:, d])
        for k, v in list(sh.items()):
            if k.startswith(part + "_") and isinstance(v, np.ndarray) and len(v) == len(keep):
                sh[k] = v[keep][:, [d]] if k.endswith("_observations") else v[keep]
    restarts = []
    for mj in job[f"jobs_{config}"]:
        mj = copy.deepcopy(mj)
        kw = mj["kwargs"]
        kw.update(calibrated_dims=[0], verbose_overlap=False,
                  _scale_mean=np.asarray(kw["_scale_mean"])[[d]], _scale_std=np.asarray(kw["_scale_std"])[[d]])
        if not kw.get("force_gaussian") and int(kw.get("latent_q", 1)) > 1:
            kw["latent_q"] = 1
        if "calibrated_dims" in mj:
            mj["calibrated_dims"] = [0]
        restarts.append(mj)
    return sh, restarts


def _fit_single_boot(job, d, readout, config, out_file):
    """Fit one bootstrap's restarts on one readout; keep the best by held-out
    log-likelihood (ties: lower fit_idx), as hpc/run_array_task does. Writes
    {"entry": best fit or None, "restarts": per-restart stats} to out_file."""
    import time
    import warnings as _w
    from hpc.aggregate_results import _NumpyEncoder
    from src.assay_calibration.fit_utils.fit import Fit
    _w.filterwarnings("ignore")
    out_file = Path(out_file)
    if _boot_done(out_file):
        return
    sh, restarts = single_readout_job(job, d, config)
    best, stats, fits = None, [], []
    for mj in restarts:
        t = time.time()
        r = Fit.execute_fit_job({**mj, **sh, "dataset_name": job["dataset_name"], "save_dir": str(out_file.parent),
                                 "multivariate": True})
        v = float(r.get("val_ll", -np.inf)) if r else -np.inf
        stats.append(dict(fit_idx=mj["fit_idx"], latent_q=mj["kwargs"]["latent_q"],
                          gaussian=bool(mj["kwargs"].get("force_gaussian")), val_ll=v if np.isfinite(v) else None,
                          seconds=round(time.time() - t, 1), hit_cap=bool(r and r.get("hit_cap"))))
        fits.append({**r, "assay_datasets": [readout], "n_cap_hits": int(bool(r.get("hit_cap")))}
                    if r and np.isfinite(v) else None)
        if np.isfinite(v) and (best is None or (v, -mj["fit_idx"]) > (best["val_ll"], -best["fit_idx"])):
            best = r
    entry = None if best is None else {**best, "assay_datasets": [readout],
                                       "n_cap_hits": int(sum(x["hit_cap"] for x in stats))}
    tmp = out_file.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(entry=entry, restarts=stats, fits=fits, n_train=int(len(sh["train_observations"]))),
                              cls=_NumpyEncoder))
    os.replace(tmp, out_file)


def _boot_done(f):
    """A bootstrap's refits are complete when its file holds every restart's fit
    (files from SINGLE_RULE version 1 kept only the best and are refit)."""
    if not Path(f).exists():
        return False
    try:
        return "fits" in json.loads(Path(f).read_text())
    except ValueError:
        return False


def _write_results(cond, dataset, config, boots):
    import gzip
    from hpc.aggregate_results import _NumpyEncoder
    cond.mkdir(parents=True, exist_ok=True)
    tmp = cond / f"bootstrap_results.json.gz.tmp{os.getpid()}"
    with gzip.open(tmp, "wt") as fh:
        json.dump({dataset: boots}, fh, cls=_NumpyEncoder)
    os.replace(tmp, cond / "bootstrap_results.json.gz")


def family_condition(spec, readout, family):
    """Fit directory of one restart family's fits of one readout (a run
    condition layout, as single_condition)."""
    return RESTART_FAMILY / spec["gene"] / readout / family / spec["arm"] / "labelseq" / "tau_0.1"


def stage_single_fits(gene):
    """Refit the gene's picked model on each readout alone: every stored
    bootstrap job of the pick (same resamples, held-out rows, samples, arm, K
    and restart seeds) restricted to that readout, then aggregated into
    <single_condition>/bootstrap_results.json.gz. Finished bootstraps are kept
    (boots/<seed>.json), so an interrupted stage resumes."""
    import gzip
    from joblib import Parallel, delayed
    from hpc.aggregate_results import _NumpyEncoder
    from mv_analysis import labelseq_paper as LP  # not __main__: workers must import it
    spec = resolve_pick(gene)
    jobs = _pick_jobs(spec)
    readouts = [str(r) for r in jobs[0]["assay_datasets"]]
    src = Path(spec["condition"]).parent
    tasks = []
    for d, ro in enumerate(readouts):
        cond = single_condition(spec, ro)
        (cond / "boots").mkdir(parents=True, exist_ok=True)
        for f in ("clinvar_release.txt", "row_builder.txt", "datasets.txt"):
            if (src / f).exists():
                shutil.copyfile(src / f, cond.parent / f)
        tasks += [(j, d, ro, cond / "boots" / f"{j['bootstrap_seed']}.json") for j in jobs]
    todo = [t for t in tasks if not _boot_done(t[3])]
    print(f"  {gene}: {len(readouts)} readouts x {len(jobs)} bootstraps; {len(todo)} to fit, {SINGLE_WORKERS} workers")
    Parallel(n_jobs=SINGLE_WORKERS, verbose=5)(delayed(LP._fit_single_boot)(j, d, ro, spec["config"], f)
                                              for j, d, ro, f in todo)
    for ro in readouts:
        cond = single_condition(spec, ro)
        boots, restarts, fam = {}, {}, {f: {} for f in FAMILIES}
        for j in jobs:
            seed = str(j["bootstrap_seed"])
            b = json.loads((cond / "boots" / f"{seed}.json").read_text())
            if b["entry"] is not None:
                boots[seed] = {spec["config"]: b["entry"]}
            restarts[seed] = b["restarts"]
            for f, idx in FAMILIES.items():  # each family's best restart (lower fit_idx on ties)
                c = [x for x in b["fits"] if x is not None and x["fit_idx"] in idx]
                if c:
                    fam[f][seed] = {spec["config"]: max(c, key=lambda x: (x["val_ll"], -x["fit_idx"]))}
        _write_results(cond, spec["dataset"], spec["config"], boots)
        (cond / "restart_stats.json").write_text(json.dumps(restarts))
        for f, fb in fam.items():
            fc = family_condition(spec, ro, f)
            _write_results(fc, spec["dataset"], spec["config"], fb)
            for name in ("clinvar_release.txt", "row_builder.txt", "datasets.txt"):
                if (cond.parent / name).exists():
                    shutil.copyfile(cond.parent / name, fc.parent / name)
        sec = [sum(x["seconds"] for x in r) for r in restarts.values()]
        best = pd.Series([max(r, key=lambda x: x["val_ll"] if x["val_ll"] is not None else -np.inf)["fit_idx"]
                          for r in restarts.values()]).value_counts().to_dict()
        print(f"  {ro}: {len(boots)}/{len(jobs)} bootstraps with a fit; median {np.median(sec):.0f} s per bootstrap; "
              f"best restart (fit_idx: count) {best}")


def _single_fit_stage(gene):
    spec = resolve_pick(gene)
    run_dir = Path(spec["condition"]).parents[2]
    fit_keys = {k: spec[k] for k in ("condition", "dataset", "config", "arm", "K", "clinvar_release")}
    return Stage(f"single_fit_{gene}", run=lambda: stage_single_fits(gene), deps=["picks"],
                 params=dict(spec=fit_keys, rule=SINGLE_RULE),
                 code=[stage_single_fits, single_readout_job, _fit_single_boot, _pick_jobs,
                       SRC / "fit_utils" / "fit.py"],
                 inputs=[(run_dir / "jobs", "array_*.pkl")], outputs=[SINGLE / gene, RESTART_FAMILY / gene],
                 doc=f"{gene}: picked model refit on each readout alone")


def _single_specs(gene):
    spec = resolve_pick(gene)
    out = []
    for f in sorted((SINGLE / gene).glob(f"*/{spec['arm']}/labelseq/tau_0.1/bootstrap_results.json.gz")):
        ro = f.parents[3].name
        out.append({**spec, "condition": str(f.parent), "readouts": [ro], "name": ro})
    return out


def _single_model_stage(gene):
    def run():
        SPECS.mkdir(parents=True, exist_ok=True)
        for s in _single_specs(gene):
            f = SPECS / f"single__{s['name']}.json"
            f.write_text(json.dumps(s, indent=1))
            run_model(["--spec", f, "--out", MODELS / "single" / gene,
                                                       "--workers", MODEL_WORKERS], s, LOGS / f"model_single__{s['name']}.log")
    return Stage(f"single_model_{gene}", run=run, deps=[f"single_fit_{gene}"], params=resolve_pick(gene),
                 code=MODEL_CODE, inputs=lambda: [Path(s["condition"]) / "bootstrap_results.json.gz"
                                                  for s in _single_specs(gene)],
                 outputs=[MODELS / "single" / gene],
                 doc=f"{gene}: single-readout refits scored at the pick's q")


def _family_specs(gene):
    spec = resolve_pick(gene)
    out = []
    for f in sorted((RESTART_FAMILY / gene).glob(f"*/*/{spec['arm']}/labelseq/tau_0.1/bootstrap_results.json.gz")):
        ro, fam = f.parents[4].name, f.parents[3].name
        out.append({**spec, "condition": str(f.parent), "readouts": [ro], "name": f"{ro}__{fam}"})
    return out


def _band(L, lo, hi):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanpercentile(L, hi, axis=0) - np.nanpercentile(L, lo, axis=0)


def restart_family_compare(gene):
    """Does choosing the restart family per bootstrap (best held-out
    likelihood among Gaussian and skew restarts, as production) widen the
    bootstrap distribution of log LR+ against a fixed family? Per readout and
    family (selected = per-bootstrap best of all three; gaussian; skew = best
    of the two one-direction restarts; skew_seed1 = one restart), on the
    family model's own rows: the median per-variant width p50 - p5 and
    p95 - p50 of log LR+ (classes: P/LP and B/LB controls, phenotype members,
    all rows); the share of rows whose selected p5 lies below both fixed
    families' p5 (selection widening the lower tail beyond either family);
    mean points of the P/LP and B/LB controls at the pick's q; and the
    phenotype metrics. Writes results/restart_family_<gene>.csv."""
    spec = resolve_pick(gene)
    rows = []
    for ro in sorted({s["readouts"][0] for s in _family_specs(gene)}):
        models = {"selected": MODELS / "single" / gene / f"{ro}.npz"}
        models.update({f: MODELS / "restart_family" / gene / f"{ro}__{f}.npz" for f in FAMILIES})
        Z = {f: {k: v for k, v in np.load(p, allow_pickle=False).items()} for f, p in models.items() if p.exists()}
        if "selected" not in Z:
            continue
        ids = [str(v) for v in Z["selected"]["ids"]]
        p5 = {}
        for f, z in Z.items():
            assert [str(v) for v in z["ids"]] == ids, f"{ro} {f}: rows differ from the selected model"
            L = np.asarray(z["L"], float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p5[f] = np.nanpercentile(L, 5, axis=0)
            lab = z["eval_label"]
            groups = [str(x) for x in z["groups"]]
            masks = {"P/LP": lab == 1, "B/LB": lab == 0, "all": np.ones(len(ids), bool)}
            masks.update({g: z[f"members__{g}"].astype(bool) for g in groups})
            lo, hi = _band(L, 5, 50), _band(L, 50, 95)
            pts = np.nan_to_num(z["points_q"])
            r = dict(gene=gene.upper(), readout=ro, family=f, n_boot=int(L.shape[0]),
                     median_prior=float(np.median(z["priors"])),
                     plp_mean_points=float(pts[lab == 1].mean()), blb_mean_points=float(pts[lab == 0].mean()),
                     plp_called=int((pts[lab == 1] > 0).sum()), blb_called=int((pts[lab == 0] < 0).sum()),
                     plp_wrong=int((pts[lab == 1] < 0).sum()), blb_wrong=int((pts[lab == 0] > 0).sum()))
            for nm, m in masks.items():
                r[f"lower_width__{nm}"] = float(np.nanmedian(lo[m])) if m.any() else np.nan
                r[f"upper_width__{nm}"] = float(np.nanmedian(hi[m])) if m.any() else np.nan
            z["info"] = {"spec": spec}
            mets, _ = phenotype_metrics(z)
            for x in mets:
                for k in ("assigned", "recall", "precision", "mean_points"):
                    r[f"{x['group']}_{k}"] = x[k]
            rows.append(r)
        if {"gaussian", "skew"} <= set(p5):
            below = p5["selected"] < np.minimum(p5["gaussian"], p5["skew"]) - 1e-9
            for r in rows:
                if r["readout"] == ro and r["family"] == "selected":
                    r["share_p5_below_both"] = float(np.nanmean(below))
        st = json.loads((single_condition(spec, ro) / "restart_stats.json").read_text())
        vl = {i: np.array([next((x["val_ll"] for x in v if x["fit_idx"] == i and x["val_ll"] is not None), np.nan)
                           for v in st.values()]) for i in (0, 1, 2)}
        for r in rows:
            if r["readout"] == ro:
                r["val_ll_gaussian_minus_skew_median"] = float(np.nanmedian(vl[0] - np.fmax(vl[1], vl[2])))
                r["gaussian_selected_share"] = float(np.mean(vl[0] >= np.fmax(vl[1], vl[2])))
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"restart_family_{gene}.csv", index=False)
    print(df.drop(columns=[c for c in df.columns if c.startswith("upper_width")]).to_string(index=False))


def _restart_family_stage(gene):
    def run():
        SPECS.mkdir(parents=True, exist_ok=True)
        for s in _family_specs(gene):
            f = SPECS / f"family__{s['name']}.json"
            f.write_text(json.dumps(s, indent=1))
            run_model(["--spec", f, "--out",
                                                       MODELS / "restart_family" / gene, "--workers", MODEL_WORKERS], s, LOGS / f"model_family__{s['name']}.log")
        restart_family_compare(gene)
    return Stage(f"restart_family_{gene}", run=run, deps=[f"single_fit_{gene}", f"single_model_{gene}"],
                 params=dict(spec=resolve_pick(gene), families=FAMILIES),
                 code=MODEL_CODE + [restart_family_compare, _band, phenotype_metrics],
                 inputs=lambda: [Path(s["condition"]) / "bootstrap_results.json.gz" for s in _family_specs(gene)],
                 outputs=[MODELS / "restart_family" / gene, RESULTS / f"restart_family_{gene}.csv"],
                 doc=f"{gene}: restart family chosen per bootstrap vs fixed (methods check, not in the paper)")


# ---------------------------------------------------------------- pattern weights
# Pattern-weight re-estimation (MV paper rule, Ross 2026-12-08;
# mv_analysis/pattern_weights.py): for an observation pattern measured in
# < 10% of a sample's training rows, the sample's weights are re-estimated from
# those rows (components fixed), each row scored leaving itself out. Compared
# here on the same stored fits, with the pick's mode against the other one.

PW_COMPARE_MODE = "support0.1_loo_train"  # = mv_analysis.config.PAPER_PATTERN_WEIGHT_MODE
PW_MODELS = MODELS / "pattern_weights"


def pw_alt_spec(gene):
    """The pick with the other pattern-weight mode: PW_COMPARE_MODE when the
    pick is global, else global."""
    spec = resolve_pick(gene)
    alt = PW_COMPARE_MODE if pw_mode(spec) == "global" else "global"
    spec = {k: v for k, v in spec.items() if k != "pattern_weight_mode"}
    if alt != "global":
        spec["pattern_weight_mode"] = alt
    return spec


def _pw_model_stage(gene):
    spec = pw_alt_spec(gene)
    cond = Path(spec["condition"])

    def run():
        SPECS.mkdir(parents=True, exist_ok=True)
        f = SPECS / f"pw__{gene}.json"
        f.write_text(json.dumps(spec, indent=1))
        run_model(["--spec", f, "--out", PW_MODELS,
                                                   "--workers", MODEL_WORKERS], spec, LOGS / f"model_pw__{gene}.log")
    jobs = cond.parents[2] / "jobs" / "job_index.json"
    return Stage(f"pw_model_{gene}", run=run, params=spec, code=MODEL_CODE, deps=["picks"],
                 inputs=[cond / "bootstrap_results.json.gz", cond.parent / "clinvar_release.txt"]
                 + ([jobs] if jobs.exists() else []),
                 outputs=[PW_MODELS / f"{gene}.npz", PW_MODELS / f"{gene}.json"],
                 doc=f"{gene}: picked fit scored with the other pattern-weight mode")


def _pattern(x, dims):
    return "+".join(d for d, o in zip(dims, ~np.isnan(x)) if o)


def stage_pattern_weights():
    """With vs without pattern-weight re-estimation, per gene on the pick's
    fits at its q: control metrics over all controls and over the partially
    measured ones, phenotype metrics, and every variant whose points change."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, ph_rows, changes = [], [], []
    for g in genes():
        by = {}
        for d in (MODELS, PW_MODELS):
            m = load_model(g, d)
            by[pw_mode(m["info"]["spec"])] = m
        a, b = by["global"], by[PW_COMPARE_MODE]
        assert np.array_equal(a["ids"], b["ids"]) and np.array_equal(a["eval_label"], b["eval_label"]), g
        X, lab, dims = a["X"], a["eval_label"], [readout_label(d) for d in a["dims"]]
        obs = ~np.isnan(X)
        partial = obs.any(axis=1) & ~obs.all(axis=1)
        pa, pb = np.nan_to_num(a["points_q"]), np.nan_to_num(b["points_q"])
        changed = pa != pb
        # re-estimation only touches partially measured rows
        assert not (changed & ~partial).any(), f"{g}: points changed on fully measured rows"
        pop = a["sa"][:, 2].astype(bool)
        info = b["info"].get("pattern_weights") or {}
        for mode, m in (("global", a), (PW_COMPARE_MODE, b)):
            base = dict(gene=g.upper(), model=model_label(a["info"]["spec"]), mode=mode, n_rows=len(lab),
                        n_partial_rows=int(partial.sum()), n_changed=int(changed.sum()),
                        n_changed_controls=int((changed & (lab >= 0)).sum()),
                        n_changed_population=int((changed & pop).sum()), train_seeds=info.get("n_seeds"))
            pts = np.nan_to_num(m["points_q"])
            rows.append({**base, "controls": "all", **control_metrics(pts, lab),
                         "population_pathogenic": int((pts[pop] > 0).sum()),
                         "population_benign": int((pts[pop] < 0).sum())})
            rows.append({**base, "controls": "partially_measured", **control_metrics(pts, np.where(partial, lab, -1)),
                         "population_pathogenic": int((pts[pop & partial] > 0).sum()),
                         "population_benign": int((pts[pop & partial] < 0).sum())})
            if len(m["groups"]):
                ph, _ = phenotype_metrics(m)
                ph_rows += [{"gene": g.upper(), "mode": mode, **r} for r in ph]
        pk = [protein_key(i) for i in a["ids"]]
        for i in np.flatnonzero(changed):
            changes.append(dict(gene=g.upper(), protein_variant=pk[i], readouts=_pattern(X[i], dims),
                                control_label={1: "P/LP", 0: "B/LB"}.get(int(lab[i]), ""),
                                population=bool(pop[i]), in_standard_rows=bool(a["std_row"][i]),
                                points_global=pa[i], points_pattern_weights=pb[i]))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "pattern_weights_compare.csv", index=False)
    pd.DataFrame(ph_rows).to_csv(RESULTS / "pattern_weights_phenotype.csv", index=False)
    pd.DataFrame(changes, columns=["gene", "protein_variant", "readouts", "control_label", "population",
                                   "in_standard_rows", "points_global", "points_pattern_weights"]
                 ).to_csv(RESULTS / "pattern_weights_changes.csv", index=False)
    cols = ["gene", "model", "mode", "n_partial_rows", "n_changed", "n_changed_controls", "n_changed_population",
            "tp", "fn", "tn", "fp", "mes_plp", "mes_blb", "mes_21"]
    print(df.query("controls == 'all'")[cols].to_string(index=False))


def _on_rows(m1, m):
    """A single-readout model's per-variant arrays carried onto the joint
    model's rows (m), for phenotype_metrics: variants it did not score
    (unmeasured on its readout) get no evidence (NaN points). Labels, sample
    membership and phenotype members are the joint model's, so both are judged
    on the same variants and controls."""
    pos = {str(v): i for i, v in enumerate(m1["ids"])}
    idx = np.array([pos.get(str(v), -1) for v in m["ids"]])
    have = idx >= 0

    def take(a):
        a = np.asarray(a, float)
        out = np.full(a.shape[:-1] + (len(idx),), np.nan)
        out[..., have] = a[..., idx[have]]
        return out

    groups = [str(x) for x in m["groups"]]
    assert [str(x) for x in m1["groups"]] == groups
    out = dict(ids=m["ids"], groups=m["groups"], points_q=take(m1["points_q"]), eval_label=m["eval_label"], sa=m["sa"])
    for g in groups:
        out[f"aux_points__{g}"] = take(m1[f"aux_points__{g}"])
        out[f"aux_L__{g}"] = take(m1[f"aux_L__{g}"])
        out[f"aux_prior__{g}"] = m1[f"aux_prior__{g}"]
        out[f"members__{g}"] = m[f"members__{g}"]
    return out, have


def _rows(m, keep):
    """m restricted to the rows in keep (per-variant arrays only)."""
    out = dict(m)
    for k, v in m.items():
        if k in ("ids", "points_q", "eval_label", "sa") or k.startswith(("aux_points__", "members__")):
            out[k] = np.asarray(v)[keep]
        elif k.startswith("aux_L__"):
            out[k] = np.asarray(v)[:, keep]
    return out


def stage_phenotype_single():
    """Phenotype evidence of each readout alone (single_model_<gene>) against
    the joint pick, with the joint pick's rules and measures (phenotype_metrics:
    group samples, the percentile at the gene's q_phenotype, one class per
    variant; recall, precision over both groups' members and the B/LB controls,
    mean points of the assigned members). Two variant sets: all variants the
    joint model scores (variants a readout did not measure get no evidence
    from it), and only the variants measured on that readout (the joint model
    restricted to the same variants)."""
    rows = []
    for g in phenotype_genes():
        m = load_model(g)
        for f in sorted((MODELS / "single" / g).glob("*.npz")):
            ro = f.stem
            z = np.load(f, allow_pickle=False)
            m1, have = _on_rows({k: z[k] for k in z.files}, m)
            for vset, keep in (("all", np.ones(len(have), bool)), ("measured", have)):
                for src, mm in (("joint", m), ("single", m1)):
                    mets, _ = phenotype_metrics(_rows(mm, keep))
                    for r in mets:
                        r.update(gene=g.upper(), readout=ro, readout_label=readout_label(ro.split("_", 1)[1]),
                                 variants=vset, source=src, q_phenotype=m["info"]["spec"]["q_phenotype"])
                        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "phenotype_single_readout.csv", index=False)
    phenotype_single_summary(df).to_csv(RESULTS / "phenotype_single_summary.csv", index=False)
    for gene in df.gene.unique():
        _plot_phenotype_single(df[(df.gene == gene) & (df.variants == "all")], FIGS / f"phenotype_single_{gene.lower()}")
    for (gene, vset), d in df.groupby(["gene", "variants"]):
        print(f"  {gene} ({vset} variants)")
        print(d[["readout_label", "source", "group", "n", "assigned", "recall", "other_called", "blb_called",
                 "precision", "mean_points"]].to_string(index=False))


def _plot_phenotype_single(d, stem):
    """Per phenotype group: recall of the joint pick and of each readout alone
    (bars, assigned / members), with precision and mean points of the assigned
    members written above each bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mv_analysis.phenotype_evidence import PHENOTYPE_LABELS
    groups = list(dict.fromkeys(d.group))
    readouts = list(dict.fromkeys(d.readout))
    labels = ["All readouts\n(joint)"] + [d[d.readout == r].readout_label.iloc[0].replace(" (", "\n(") for r in readouts]
    with plt.rc_context({"font.size": 7, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 2.8), sharey=True)
        for k, (ax, grp) in enumerate(zip(np.atleast_1d(axes), groups)):
            x = d[d.group == grp]
            bars = [x[x.source == "joint"].iloc[0]] + [x[(x.source == "single") & (x.readout == r)].iloc[0]
                                                       for r in readouts]
            for i, b in enumerate(bars):
                ax.bar(i, b.recall, color="#1f6fb2" if i == 0 else "#9ecae1", edgecolor="white", width=0.7)
                prec = "--" if not np.isfinite(b.precision) else f"{100 * b.precision:.0f}%"
                pts = "" if not np.isfinite(b.mean_points) else f"\n{b.mean_points:.1f} pts"
                ax.text(i, b.recall + 0.02, f"{b.assigned}/{b.n}\nprec {prec}{pts}", ha="center", va="bottom",
                        fontsize=5.5)
            ax.set_xticks(range(len(bars)))
            ax.set_xticklabels(labels, fontsize=6)
            ax.set_ylim(0, 1.35)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_title(PHENOTYPE_LABELS.get(grp, grp), fontsize=7)
            ax.set_title("abcdefgh"[k], loc="left", fontweight="bold")
            if k == 0:
                ax.set_ylabel("Recall (members assigned their phenotype)")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{stem}.png", dpi=300)
        fig.savefig(f"{stem}.pdf")
        plt.close(fig)


def phenotype_single_summary(df):
    """Per gene and group, joint vs each readout on all variants: the joint
    pick separates the phenotype better than a readout when its recall and
    precision are both at least the readout's and one is higher, or both equal
    and its mean points of assigned members are higher; worse when the
    reverse holds; otherwise mixed (or equal)."""
    out = []
    d = df[df.variants == "all"]
    for (gene, group, ro), x in d.groupby(["gene", "group", "readout"]):
        j = x[x.source == "joint"].iloc[0]
        s = x[x.source == "single"].iloc[0]
        jr, sr = j.recall, s.recall
        jp, sp = np.nan_to_num(j.precision), np.nan_to_num(s.precision)
        jm, sm = np.nan_to_num(j.mean_points), np.nan_to_num(s.mean_points)
        if (jr, jp) == (sr, sp):
            verdict = "better" if jm > sm else "worse" if jm < sm else "equal"
        elif jr >= sr and jp >= sp:
            verdict = "better"
        elif jr <= sr and jp <= sp:
            verdict = "worse"
        else:
            verdict = "mixed"
        out.append(dict(gene=gene, group=group, readout=ro, readout_label=s.readout_label, verdict=verdict,
                        n=int(j.n), joint_assigned=int(j.assigned), single_assigned=int(s.assigned),
                        joint_precision=j.precision, single_precision=s.precision,
                        joint_mean_points=j.mean_points, single_mean_points=s.mean_points,
                        single_other_called=int(s.other_called), single_blb_called=int(s.blb_called)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures

def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from mv_analysis.gene_3d_evidence import SAMPLE_ROLE_NAMES, _render_3d_evidence_row
    from src.assay_calibration.multivariate_analysis.visualize_fit import POINT_CMAP
    FIGS.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(RESULTS / "gene_evidence.csv")
    # overview: MV vs univariate MCC; control points by gene
    mv = ev[ev.source == "insample_q"].set_index("gene")
    uv = ev[ev.source == "univariate"].set_index("gene")
    with plt.rc_context({"font.size": 7, "pdf.fonttype": 42}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
        a.plot([0, 1], [0, 1], color="#999999", lw=0.6, ls="--")
        for gname in mv.index:
            x, y = uv.loc[gname, "mcc"], mv.loc[gname, "mcc"]
            a.scatter(x, y, s=14, color="#1f6fb2", zorder=3)
            a.annotate(gname, (x, y), xytext=(2, 2), textcoords="offset points", fontsize=5.5)
        a.set_xlabel("MCC, univariate (nonconflicting)")
        a.set_ylabel("MCC, ExCALIBR-MV")
        a.set_xlim(-0.05, 1.02)
        a.set_ylim(-0.05, 1.02)
        a.set_aspect("equal")
        a.set_title("a", loc="left", fontweight="bold")
        order = list(mv.index)
        bins = [(-8, -4, "#08306b", "B ≤ −4"), (-3, -1, "#6baed6", "B −1…−3"), (0, 0, "#d9d9d9", "0"),
                (1, 3, "#fc9272", "P +1…+3"), (4, 8, "#99000d", "P ≥ +4")]
        y = np.arange(len(order))
        models = {gname: load_model(gname.lower()) for gname in order}
        for k, (cls, off) in enumerate((("P/LP", -0.2), ("B/LB", 0.2))):
            left = np.zeros(len(order))
            for lo, hi, col, lab in bins:
                frac = []
                for gname in order:
                    mm = models[gname]
                    v = np.nan_to_num(mm["points_q"])[mm["eval_label"] == (1 if cls == "P/LP" else 0)]
                    frac.append(((v >= lo) & (v <= hi)).mean() if len(v) else 0)
                b.barh(y + off, frac, left=left, height=0.38, color=col, edgecolor="white", lw=0.3,
                       label=lab if k == 0 else None)
                left += np.asarray(frac)
        b.set_yticks(y)
        b.set_yticklabels([f"{gname}  (P/LP top, B/LB bottom)" if i == 0 else gname for i, gname in enumerate(order)])
        b.invert_yaxis()
        b.set_xlabel("Share of controls")
        b.legend(fontsize=5.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        b.set_title("b", loc="left", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGS / "gene_evidence.png", dpi=300)
        fig.savefig(FIGS / "gene_evidence.pdf")
        plt.close(fig)
    # per-gene 3-D evidence by sample class (standard rows, complete cases)
    norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
    for g in genes():
        m = load_model(g)
        if len(m["dims"]) < 3:
            continue
        ax = phenotype_axes(m, m["info"]["spec"])
        X = m["X"][:, ax]
        keep = m["std_row"] & ~np.isnan(X).any(1)
        data = dict(x_raw=X[:, 0], y_raw=X[:, 1], z_raw=X[:, 2], pt_norm=norm, max_pt=8,
                    points=np.nan_to_num(m["points_q"]),
                    role_masks=[(nm, m["sa"][:, j].astype(bool) & keep) for j, nm in enumerate(SAMPLE_ROLE_NAMES)
                                if (m["sa"][:, j].astype(bool) & keep).any()],
                    x_lim=(np.nanmin(X[keep, 0]), np.nanmax(X[keep, 0])),
                    y_lim=(np.nanmin(X[keep, 1]), np.nanmax(X[keep, 1])),
                    z_lim=(np.nanmin(X[keep, 2]), np.nanmax(X[keep, 2])),
                    x_label=readout_label(m["dims"][ax[0]]), y_label=readout_label(m["dims"][ax[1]]),
                    z_label=readout_label(m["dims"][ax[2]]))
        n = len(data["role_masks"])
        fig = plt.figure(figsize=(4.2 * n, 4.4))
        gs = fig.add_gridspec(1, n)
        _render_3d_evidence_row(fig, [gs[0, i] for i in range(n)], data, n, 20, -60)
        s = m["info"]["spec"]
        fig.suptitle(f"{g.upper()}: ExCALIBR-MV points ({model_label(s)}, q {s['q']:g}/{s['q_ben']:g})", fontsize=11)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=POINT_CMAP), ax=fig.axes, shrink=0.6, pad=0.02)
        cb.set_label("Evidence points")
        fig.savefig(FIGS / f"evidence_3d_{g}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- data release (part 2)
#
# The data-release outputs of labelseq_report (per-variant release table with
# Brnich and readout attribution, sankeys, attribution figures, downloads) on the
# picks: labelseq_report paper-attribution / paper-table / paper-figures /
# paper-bundle, each in its own process, writing to <work>/release (the same
# layout as the archived-fit report in mv_outputs/).

RELEASE = WORK / "release"
ATTR = RELEASE / "attribution"
ATTR_WORKERS = int(os.environ.get("MV_LABELSEQ_ATTR_WORKERS", "24"))
RELEASE_FIGS = {"figures_non_nu/excalibr_to_mv_panels.png": "release_excalibr_to_mv_panels.png",
                "figures_non_nu/brnich_to_mv_panels.png": "release_brnich_to_mv_panels.png",
                "fig_attribution_non_nu.png": "release_attribution.png",
                "fig_attribution_non_nu.pdf": "release_attribution.pdf"}


def release_env():
    return {"MV_LABELSEQ_OUTPUT_DIR": str(RELEASE)}


def _attribution_stage(gene):
    spec = resolve_pick(gene)
    cond = Path(spec["condition"])

    def run():
        SPECS.mkdir(parents=True, exist_ok=True)
        f = SPECS / f"attr__{gene}.json"
        f.write_text(json.dumps(spec, indent=1))
        run_model(["--spec", f, "--models", MODELS, "--workers", ATTR_WORKERS], spec,
                  LOGS / f"attribution_{gene}.log", cmd="paper-attribution", env=release_env())
    return Stage(f"attribution_{gene}", run=run, params=spec, deps=[f"model_{gene}"],
                 code=MODEL_CODE + [MV / "review_assay_contribution.py", MV / "review_decomposition.py",
                                    MV / "brnich_regions.py"],
                 inputs=[cond / "bootstrap_results.json.gz", cond / "bootscheme_oob.csv", (UV_CALIB_DIR, f"{gene}_*/*")],
                 outputs=[ATTR / f"{gene}.npz", ATTR / f"{gene}.json"],
                 doc=f"{gene}: readout attribution (exact Shapley, leave-one-out) and per-readout univariate points")


def _first_spec():
    return resolve_pick(genes()[0])


def stage_release_table():
    run_model(["--picks", WORK / "picks_resolved.json", "--models", MODELS], _first_spec(),
              LOGS / "release_table.log", cmd="paper-table", env=release_env())


def stage_release_figures():
    run_model(["--picks", WORK / "picks_resolved.json"], _first_spec(), LOGS / "release_figures.log",
              cmd="paper-figures", env=release_env())
    FIGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for src, dst in RELEASE_FIGS.items():
        shutil.copyfile(RELEASE / src, FIGS / dst)
    shutil.copyfile(RELEASE / "sankeys" / "summary.csv", RESULTS / "release_sankey_summary.csv")


def stage_release_bundle():
    run_model(["--picks", WORK / "picks_resolved.json"], _first_spec(), LOGS / "release_bundle.log",
              cmd="paper-bundle", env=release_env())


# ---------------------------------------------------------------- manuscript

SOURCE_TEX = {"IGVF2_grant_proposal_details.tex"}  # source material in the paper folder, not paper text


def paper_tex():
    """The paper folder's .tex files whose macros this pipeline fills."""
    return sorted(p for p in PAPER_DIR.glob("*.tex") if p.name not in SOURCE_TEX)

_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def tok(s):
    """Macro-safe token (letters only): MEK1 -> MEKOne, MEN2 -> MENTwo."""
    return "".join(_DIGITS[int(c)] if c.isdigit() else c for c in str(s) if c.isalnum())


def single_token(readout):
    """Macro token of a readout without its gene: ret_activity_No_treatment ->
    Activity, ret_abundance_HSP90i -> AbundanceHSPNineZeroi."""
    r = str(readout).split("_", 1)[1].replace("No_treatment", "")
    return "".join(tok(w).capitalize() if i == 0 else tok(w) for i, w in enumerate(r.split("_")) if w)


def _fmt(x, f=".2f"):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)


def stage_manuscript():
    from analysis.manuscript_numbers import ManuscriptRegistry
    from mv_analysis.phenotype_evidence import PHENOTYPE_LABELS
    GEN.mkdir(parents=True, exist_ok=True)
    tex = paper_tex()
    reg = ManuscriptRegistry(tex, GEN, REPO_ROOT, meta_dir=META)  # provenance stays out of the paper folder
    picks = json.loads((WORK / "picks_resolved.json").read_text())
    ev = pd.read_csv(RESULTS / "gene_evidence.csv")
    ph = pd.read_csv(RESULTS / "phenotype_evidence.csv")
    src_ev, src_ph = [RESULTS / "gene_evidence.csv"], [RESULTS / "phenotype_evidence.csv"]
    q = ev[ev.source == "insample_q"].set_index("gene")
    uv = ev[ev.source == "univariate"].set_index("gene")
    oob = ev[ev.source == "oob_p5"].set_index("gene")
    # data and methods
    reg.text("DataLsClinvarRelease", picks["clinvar_release"], source="picks clinvar_release")
    reg.num("DataLsNGenes", len(q), source="picked genes", inputs=src_ev, words=True)
    reg.num("DataLsNPLP", q.n_plp.sum(), source="P/LP controls, all picked genes", inputs=src_ev)
    reg.num("DataLsNBLB", q.n_blb.sum(), source="B/LB controls, all picked genes", inputs=src_ev)
    reg.num("MethLsNStaged", int((q.arm != "kmeans_standard").sum()), source="genes with a staged pick", words=True)
    reg.num("MethLsNStandard", int((q.arm == "kmeans_standard").sum()), source="genes with a standard pick", words=True)
    qs = sorted(set(q.q))
    reg.text("MethLsQ", "/".join(f"{x:g}" for x in qs), source="pathogenic percentile(s) of the picks")
    # pooled and per-gene evidence
    for name, col in (("RecallPLP", ("tp", "n_plp")), ("RecallBLB", ("tn", "n_blb"))):
        reg.pct(f"ResLs{name}", int(q[col[0]].sum()), int(q[col[1]].sum()), digits=0,
                source=f"pooled in-sample {name} at the picked q", inputs=src_ev)
    reg.num("ResLsNMCCBetter", int((q.mcc > uv.mcc.reindex(q.index)).sum()),
            source="genes where MV MCC > univariate MCC", inputs=src_ev, words=True)
    reg.num("ResLsMeanMCC", q.mcc.mean(), fmt=".2f", source="mean MV MCC", inputs=src_ev)
    reg.num("ResLsMeanMCCUV", uv.mcc.mean(), fmt=".2f", source="mean univariate MCC", inputs=src_ev)
    for gname, r in q.iterrows():
        G = f"ResLs{tok(gname)}"
        reg.text(f"{G}Model", r.model, source=f"{gname} pick")
        for k, nm in (("n_plp", "NPLP"), ("n_blb", "NBLB"), ("tp", "TP"), ("fn", "FN"), ("fp", "FP"), ("tn", "TN"),
                      ("strong_plp", "StrongPLP"), ("strong_blb", "StrongBLB")):
            reg.num(G + nm, r[k], source=f"{gname} {k}", inputs=src_ev)
        reg.pct(f"{G}RecallPLP", int(r.tp), int(r.n_plp), digits=0, source=f"{gname} P/LP recall", inputs=src_ev)
        reg.pct(f"{G}RecallBLB", int(r.tn), int(r.n_blb), digits=0, source=f"{gname} B/LB recall", inputs=src_ev)
        reg.num(f"{G}MESPLP", r.mes_plp, fmt=".2f", source=f"{gname} MES P/LP", inputs=src_ev)
        reg.num(f"{G}MESBLB", r.mes_blb, fmt=".2f", source=f"{gname} MES B/LB", inputs=src_ev)
        reg.num(f"{G}MCC", r.mcc, fmt=".2f", source=f"{gname} MV MCC", inputs=src_ev)
        reg.num(f"{G}MCCUV", uv.loc[gname, "mcc"], fmt=".2f", source=f"{gname} univariate MCC", inputs=src_ev)
    # phenotype
    reg.num("ResPhenoNGenes", ph.gene.nunique(), source="genes with phenotype groups", inputs=src_ph, words=True)
    for _, r in ph.iterrows():
        P = f"ResPheno{tok(r.gene)}{tok(r.group)}"
        reg.num(f"{P}NListed", r.n_listed, source="curated variants listed", inputs=src_ph, words=True)
        reg.num(f"{P}N", r.n, source="curated variants measured", inputs=src_ph, words=True)
        reg.num(f"{P}Called", r.called, source="members with own-phenotype points > 0", inputs=src_ph, words=True)
        reg.num(f"{P}Assigned", r.assigned, source="members classed as own phenotype", inputs=src_ph, words=True)
        reg.pct(f"{P}Recall", int(r.assigned), int(r.n), digits=0, source="recall", inputs=src_ph)
        reg.num(f"{P}OtherCalled", r.other_called, source="other-phenotype members classed here", inputs=src_ph,
                words=True)
        reg.num(f"{P}BLBCalled", r.blb_called, source="B/LB classed here", inputs=src_ph, words=True)
        reg.num(f"{P}NBLB", r.n_blb, source="B/LB controls", inputs=src_ph)
        if np.isfinite(r.precision):
            reg.pct(f"{P}Precision", int(r.assigned), int(r.assigned + r.other_called + r.blb_called), digits=0,
                    source="precision over members and B/LB", inputs=src_ph)
        reg.num(f"{P}MeanPts", r.mean_points if np.isfinite(r.mean_points) else None, fmt=".1f",
                source="mean own-phenotype points, assigned members", inputs=src_ph)
        reg.num(f"{P}Prior", r.prior, fmt=".3f", source="phenotype prior (median over fits)", inputs=src_ph)
        reg.num(f"{P}PopCalled", r.population_called, source="population variants classed here", inputs=src_ph)
        reg.num(f"ResPheno{tok(r.gene)}Q", r.q_phenotype, fmt="g", source="phenotype percentile", inputs=src_ph)
    # tables (tabular bodies; captions stay in the .tex)
    lines = [r"\begin{tabular}{llrrrrrrrrrr}", r"\hline",
             r"Gene & Model & $q$ & P/LP & B/LB & Recall P/LP & Recall B/LB & FN & FP & MES P/LP & MES B/LB & MCC (UV) \\",
             r"\hline"]
    for gname, r in q.iterrows():
        lines.append(f"{gname} & {r.model} & {r.q:g} & {r.n_plp} & {r.n_blb} & {100 * r.recall_plp:.0f}\\% & "
                     f"{100 * r.recall_blb:.0f}\\% & {r.fn} & {r.fp} & {_fmt(r.mes_plp)} & {_fmt(r.mes_blb)} & "
                     f"{_fmt(r.mcc)} ({_fmt(uv.loc[gname, 'mcc'])}) \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    reg.table("tab:labelseq_gene_evidence", "\n".join(lines), inputs=src_ev)
    lines = [r"\begin{tabular}{llrrrrrr}", r"\hline",
             r"Gene & Phenotype & Variants & Recall & Other-phenotype calls & B/LB calls & Precision & Mean points \\",
             r"\hline"]
    for _, r in ph.iterrows():
        lines.append(f"{r.gene} & {PHENOTYPE_LABELS.get(r.group, r.group)} & {r.n} & {r.assigned}/{r.n} & {r.other_called}/{r.n_other} & "
                     f"{r.blb_called}/{r.n_blb} & {_fmt(100 * r.precision, '.0f')}\\% & {_fmt(r.mean_points, '.1f')} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    reg.table("tab:labelseq_phenotype_evidence", "\n".join(lines), inputs=src_ph)
    # phenotype evidence of each readout alone vs the joint pick (all variants the joint model scores)
    src_ps = [RESULTS / "phenotype_single_readout.csv", RESULTS / "phenotype_single_summary.csv"]
    ps = pd.read_csv(src_ps[0])
    ps = ps[ps.variants == "all"]
    sm = pd.read_csv(src_ps[1])
    for gname, x in sm.groupby("gene"):
        G = f"ResPhenoSingle{tok(gname)}"
        reg.num(f"{G}NReadouts", x.readout.nunique(), source="readouts refit alone", inputs=src_ps, words=True)
        reg.num(f"{G}NComparisons", len(x), source="phenotype x readout comparisons", inputs=src_ps, words=True)
        # readouts that alone separate every phenotype at least as well as the joint pick
        # (recall and precision >= the joint's for every group; no precision counts as 0)
        match = x.assign(ok=(x.single_assigned >= x.joint_assigned)
                         & (x.single_precision.fillna(0) >= x.joint_precision.fillna(0))).groupby("readout").ok.all()
        reg.num(f"{G}NReadoutsMatch", int(match.sum()), inputs=src_ps, words=True,
                source="readouts whose recall and precision alone are >= the joint pick's for every phenotype")
        for v in ("better", "worse", "mixed", "equal"):
            reg.num(f"{G}N{v.capitalize()}", int((x.verdict == v).sum()), inputs=src_ps, words=True,
                    source=f"comparisons where the joint pick separates the phenotype {v} than the readout alone "
                           "(recall and precision both >= with one >, ties broken by mean points)")
    for _, r in ps[ps.source == "single"].iterrows():
        S = f"ResPhenoSingle{tok(r.gene)}{tok(r.group)}{single_token(r.readout)}"
        reg.num(f"{S}Assigned", r.assigned, source="members classed as own phenotype, readout alone", inputs=src_ps,
                words=True)
        reg.pct(f"{S}Recall", int(r.assigned), int(r.n), digits=0, source="recall, readout alone", inputs=src_ps)
        reg.num(f"{S}OtherCalled", r.other_called, source="other-phenotype members classed here, readout alone",
                inputs=src_ps, words=True)
        reg.num(f"{S}BLBCalled", r.blb_called, source="B/LB classed here, readout alone", inputs=src_ps, words=True)
        if np.isfinite(r.precision):
            reg.pct(f"{S}Precision", int(r.assigned), int(r.assigned + r.other_called + r.blb_called), digits=0,
                    source="precision over members and B/LB, readout alone", inputs=src_ps)
        reg.num(f"{S}MeanPts", r.mean_points if np.isfinite(r.mean_points) else None, fmt=".1f",
                source="mean own-phenotype points of assigned members, readout alone", inputs=src_ps)
    lines = [r"\begin{tabular}{lllrrrrr}", r"\hline",
             r"Gene & Phenotype & Readouts & Recall & Other-phenotype calls & B/LB calls & Precision & Mean points \\",
             r"\hline"]
    for (gname, grp), x in ps.groupby(["gene", "group"], sort=False):
        j = x[x.source == "joint"].iloc[0]
        for i, r in enumerate([j] + [r for _, r in x[x.source == "single"].iterrows()]):
            lab = "All (joint)" if i == 0 else r.readout_label
            lines.append(f"{gname if i == 0 else ''} & {PHENOTYPE_LABELS.get(grp, grp) if i == 0 else ''} & {lab} & "
                         f"{r.assigned}/{r.n} & {r.other_called}/{r.n_other} & {r.blb_called}/{r.n_blb} & "
                         f"{_fmt(100 * r.precision, '.0f')}\\% & {_fmt(r.mean_points, '.1f')} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    reg.table("tab:labelseq_phenotype_single", "\n".join(lines), inputs=src_ps)
    # data tables and figures as real files
    (GEN / "tables").mkdir(parents=True, exist_ok=True)
    for f in ("gene_evidence.csv", "gene_evidence_multi_readout.csv", "phenotype_evidence.csv", "phenotype_single_readout.csv",
              "labelseq_variant_evidence.tsv.gz"):
        shutil.copyfile(RESULTS / f, GEN / "tables" / f)
        reg.output(GEN / "tables" / f, "A", f)
    (GEN / "figures").mkdir(parents=True, exist_ok=True)
    for src in sorted(FIGS.glob("*.p*")):
        dest = copy_figure(src, GEN / "figures" / src.name)
        os.utime(dest)  # written by this build
        reg.figure(f"fig:{src.stem}", dest, inputs=[src])
    reg.write(GEN, highlight_changed=False, placeholder_unregistered=True, generator="mv_analysis/labelseq_paper.py")
    man = json.loads((META / "manifest.json").read_text())
    man["pipeline"] = dict(name=PIPE.name, stages=PIPE.provenance(), picks=picks,
                           fit_roots={g: s["condition"] for g, s in picks["genes"].items()},
                           models={g: json.loads((MODELS / f"{g}.json").read_text()) for g in genes()})
    (META / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


# ---------------------------------------------------------------- pipeline

def build_pipeline():
    me = Path(__file__)
    model_stages = [_model_stage(g) for g in genes()]
    ph_genes = phenotype_genes()
    ph = [f"model_{g}" for g in ph_genes]
    all_models = [s.name for s in model_stages]
    single = ([_single_fit_stage(g) for g in ph_genes] + [_single_model_stage(g) for g in ph_genes]
              + [_restart_family_stage(g) for g in ph_genes])
    stages = [
        Stage("picks", run=stage_picks, inputs=lambda: [PICKS_FILE] + [
            Path(resolve_pick(g)["condition"]).parent / "clinvar_release.txt" for g in genes()],
              code=[me], params=picks_sha(), outputs=[WORK / "picks_resolved.json"],
              doc="resolve picks; ClinVar marker per condition"),
        *model_stages,
        Stage("evidence", run=stage_evidence, deps=all_models, code=[stage_evidence, control_metrics, _mcc],
              outputs=[RESULTS / "gene_evidence.csv", RESULTS / "gene_evidence_multi_readout.csv",
                       RESULTS / "labelseq_variant_evidence.tsv.gz"]),
        Stage("phenotype", run=stage_phenotype, deps=ph,
              code=[stage_phenotype, phenotype_metrics, MV / "phenotype_evidence.py", MV / "phenotype_samples.py"],
              outputs=[RESULTS / "phenotype_evidence.csv"] + [FIGS / f"phenotype_{g}.png" for g in phenotype_genes()]),
        *single,
        Stage("phenotype_single", run=stage_phenotype_single, deps=ph + [f"single_model_{g}" for g in ph_genes],
              code=[stage_phenotype_single, phenotype_single_summary, _plot_phenotype_single, _on_rows, _rows,
                    phenotype_metrics, MV / "phenotype_evidence.py"],
              outputs=[RESULTS / "phenotype_single_readout.csv", RESULTS / "phenotype_single_summary.csv"]
              + [FIGS / f"phenotype_single_{g}.png" for g in ph_genes],
              doc="phenotype evidence of each readout alone vs the joint pick"),
        *[_pw_model_stage(g) for g in genes()],
        Stage("pattern_weights", run=stage_pattern_weights, deps=all_models + [f"pw_model_{g}" for g in genes()],
              code=[stage_pattern_weights, control_metrics, phenotype_metrics, _pattern, MV / "phenotype_evidence.py"],
              outputs=[RESULTS / "pattern_weights_compare.csv", RESULTS / "pattern_weights_phenotype.csv",
                       RESULTS / "pattern_weights_changes.csv"],
              doc="evidence with vs without pattern-weight re-estimation (MV paper rule)"),
        Stage("figures", run=stage_figures, deps=["evidence"] + all_models,
              code=[stage_figures, MV / "gene_3d_evidence.py"], outputs=[FIGS / "gene_evidence.png"]),
        *[_attribution_stage(g) for g in genes()],
        Stage("release_table", run=stage_release_table, deps=["picks"] + all_models + [f"attribution_{g}" for g in genes()],
              code=[stage_release_table, run_model, MV / "labelseq_report.py", MV / "brnich_regions.py",
                    MV / "variant_tables.py", REPO_ROOT / "analysis" / "oddspath_computation" / "compute_oddspath.py"],
              inputs=[LABELSEQ_INPUT],
              outputs=[RELEASE / "labelseq_variant_table.tsv.gz", RELEASE / "brnich_readouts.csv",
                       RELEASE / "checks.json", RELEASE / "README.md"],
              doc="release table on the picks: evidence, Brnich, attribution, univariate, ClinVar labels"),
        Stage("release_figures", run=stage_release_figures, deps=["release_table"],
              code=[stage_release_figures, MV / "labelseq_report.py", MV / "sankey_plot_flat.py"],
              outputs=[RELEASE / "sankeys", RELEASE / "figures_non_nu", RESULTS / "release_sankey_summary.csv"]
              + [FIGS / d for d in RELEASE_FIGS.values()],
              doc="sankeys (ExCALIBR / Brnich -> MV), panels, attribution figure"),
        Stage("release_bundle", run=stage_release_bundle, deps=["release_table", "release_figures"],
              code=[stage_release_bundle, MV / "labelseq_report.py"],
              outputs=[RELEASE / "labelseq_input_with_evidence.tsv.gz"],
              doc="input-joined table and the main / full downloads (tar.gz beside release/)"),
        Stage("manuscript", run=stage_manuscript, deps=["picks", "evidence", "phenotype", "phenotype_single", "figures",
                                                        "release_table", "release_figures"],
              inputs=paper_tex, code=[stage_manuscript, tok, paper_tex],
              outputs=[GEN / "macros.tex", META / "manifest.json"]),
    ]
    return Pipeline("labelseq", stages, state_path=WORK / "pipeline_state.json")


PIPE = None


def main(argv=None):
    global PIPE
    PIPE = build_pipeline()
    cli(PIPE, argv)


if __name__ == "__main__":
    main()

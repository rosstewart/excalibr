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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.paper_pipeline import PAPER_HUB, REPO_ROOT, Pipeline, Stage, cli, copy_figure, run_module  # noqa: E402

PICKS_FILE = Path(os.environ.get("MV_LABELSEQ_PICKS", REPO_ROOT / "mv_analysis" / "data" / "labelseq_picks.json"))
WORK = Path(os.environ.get("MV_LABELSEQ_PAPER_DIR", "/data/ross/assay_calibration/labelseq/paper"))
PAPER_DIR = PAPER_HUB / "04_LABEL-seq_ExCALIBR-MV"
GEN = PAPER_DIR / "Figures" / "generated"
MODELS, SPECS, RESULTS, FIGS, LOGS = (WORK / d for d in ("models", "specs", "results", "figures", "logs"))
MODEL_WORKERS = int(os.environ.get("MV_LABELSEQ_PAPER_WORKERS", "8"))
LABELSEQ_INPUT = Path("/data/ross/assay_calibration/labelseq/labelseq-annotated-20260529.flat.tsv.gz")
UV_CALIB_DIR = Path(os.environ.get("MV_LABELSEQ_UV_CALIB", "/data/ross/assay_calibration/labelseq_uv_calib"))
MV = REPO_ROOT / "mv_analysis"
SRC = REPO_ROOT / "src" / "assay_calibration"
MODEL_CODE = [MV / "labelseq_report.py", MV / "phenotype_samples.py", MV / "report.py", MV / "uv_sources.py",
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
    return dict(gene=gene, run=p.get("run"), arm=arm, K=k, condition=str(cond),
                config=p.get("config", f"{k}c_unc"), dataset=p.get("dataset", f"{gene}_labelseq_mv"),
                pool=bool(p.get("pool", arm.startswith("staged"))), q=q, q_ben=float(p.get("q_ben", 100 - q)),
                q_phenotype=float(p.get("q_phenotype", q)), clinvar_release=str(picks["clinvar_release"]),
                axes=p.get("axes"))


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
        run_module("mv_analysis.labelseq_report", ["paper-model", "--spec", f, "--out", MODELS,
                                                   "--workers", MODEL_WORKERS],
                   env={"MV_LABELSEQ_FITS_DIR": str(cond), "MV_LABELSEQ_CLINVAR_RELEASE": spec["clinvar_release"],
                        "MV_LABELSEQ_OUTPUT_DIR": str(WORK / "report_env")},
                   log=LOGS / f"model_{gene}.log")
    return Stage(f"model_{gene}", run=run, params=spec, code=MODEL_CODE,
                 inputs=[cond / "bootstrap_results.json.gz", cond / "bootscheme_oob.csv",
                         cond.parent / "clinvar_release.txt", LABELSEQ_INPUT,
                         (UV_CALIB_DIR, f"{gene}_*/*")],
                 outputs=[MODELS / f"{gene}.npz", MODELS / f"{gene}.json"],
                 doc=f"{gene}: picked model scored at its q")


def load_model(gene):
    z = np.load(MODELS / f"{gene}.npz", allow_pickle=False)
    m = {k: z[k] for k in z.files}
    m["info"] = json.loads((MODELS / f"{gene}.json").read_text())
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
    rows, tables = [], []
    for g in genes():
        m = load_model(g)
        s, lab = m["info"]["spec"], m["eval_label"]
        base = dict(gene=g.upper(), model=model_label(s), arm=s["arm"], K=s["K"], q=s["q"], q_ben=s["q_ben"],
                    n_readouts=len(m["dims"]), n_boots=m["info"]["n_boots"], prior=m["median_prior"])
        for src, pts in (("insample_q", m["points_q"]), ("insample_p5", m["points_p5"]),
                         ("oob_p5", m["oob_points_p5"]), ("univariate", m["uv_points"])):
            rows.append({**base, "source": src, **control_metrics(pts, lab)})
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


# ---------------------------------------------------------------- manuscript

SOURCE_TEX = {"IGVF2_grant_proposal_details.tex"}  # source material in the paper folder, not paper text


def paper_tex():
    """The paper folder's .tex files whose macros this pipeline fills."""
    return sorted(p for p in PAPER_DIR.glob("*.tex") if p.name not in SOURCE_TEX)

_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def tok(s):
    """Macro-safe token (letters only): MEK1 -> MEKOne, MEN2 -> MENTwo."""
    return "".join(_DIGITS[int(c)] if c.isdigit() else c for c in str(s) if c.isalnum())


def _fmt(x, f=".2f"):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)


def stage_manuscript():
    from analysis.manuscript_numbers import ManuscriptRegistry
    from mv_analysis.phenotype_evidence import PHENOTYPE_LABELS
    GEN.mkdir(parents=True, exist_ok=True)
    tex = paper_tex()
    reg = ManuscriptRegistry(tex, GEN, REPO_ROOT)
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
    # data tables and figures as real files
    (GEN / "tables").mkdir(parents=True, exist_ok=True)
    for f in ("gene_evidence.csv", "phenotype_evidence.csv", "labelseq_variant_evidence.tsv.gz"):
        shutil.copyfile(RESULTS / f, GEN / "tables" / f)
        reg.output(GEN / "tables" / f, "A", f)
    (GEN / "figures").mkdir(parents=True, exist_ok=True)
    for src in sorted(FIGS.glob("*.p*")):
        dest = copy_figure(src, GEN / "figures" / src.name)
        os.utime(dest)  # written by this build
        reg.figure(f"fig:{src.stem}", dest, inputs=[src])
    reg.write(GEN, highlight_changed=False, placeholder_unregistered=True, generator="mv_analysis/labelseq_paper.py")
    man = json.loads((GEN / "manifest.json").read_text())
    man["pipeline"] = dict(name=PIPE.name, stages=PIPE.provenance(), picks=picks,
                           fit_roots={g: s["condition"] for g, s in picks["genes"].items()},
                           models={g: json.loads((MODELS / f"{g}.json").read_text()) for g in genes()})
    (GEN / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


# ---------------------------------------------------------------- pipeline

def build_pipeline():
    me = Path(__file__)
    model_stages = [_model_stage(g) for g in genes()]
    ph = [f"model_{g}" for g in phenotype_genes()]
    all_models = [s.name for s in model_stages]
    stages = [
        Stage("picks", run=stage_picks, inputs=lambda: [PICKS_FILE] + [
            Path(resolve_pick(g)["condition"]).parent / "clinvar_release.txt" for g in genes()],
              code=[me], params=picks_sha(), outputs=[WORK / "picks_resolved.json"],
              doc="resolve picks; ClinVar marker per condition"),
        *model_stages,
        Stage("evidence", run=stage_evidence, deps=all_models, code=[stage_evidence, control_metrics, _mcc],
              outputs=[RESULTS / "gene_evidence.csv", RESULTS / "labelseq_variant_evidence.tsv.gz"]),
        Stage("phenotype", run=stage_phenotype, deps=ph,
              code=[stage_phenotype, phenotype_metrics, MV / "phenotype_evidence.py", MV / "phenotype_samples.py"],
              outputs=[RESULTS / "phenotype_evidence.csv"] + [FIGS / f"phenotype_{g}.png" for g in phenotype_genes()]),
        Stage("figures", run=stage_figures, deps=["evidence"] + all_models,
              code=[stage_figures, MV / "gene_3d_evidence.py"], outputs=[FIGS / "gene_evidence.png"]),
        Stage("manuscript", run=stage_manuscript, deps=["picks", "evidence", "phenotype", "figures"],
              inputs=paper_tex, code=[stage_manuscript, tok, paper_tex],
              outputs=[GEN / "macros.tex", GEN / "manifest.json"]),
    ]
    return Pipeline("labelseq", stages, state_path=WORK / "pipeline_state.json")


PIPE = None


def main(argv=None):
    global PIPE
    PIPE = build_pipeline()
    cli(PIPE, argv)


if __name__ == "__main__":
    main()

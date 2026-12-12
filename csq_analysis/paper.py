"""Consequence paper pipeline driver ("Variant consequence in truth sets for functional assay calibration with ExCALIBR").

One driver for the paper (hub "Paper pipeline standard", docs/progress/README.md), built on analysis/paper_pipeline.py:
every stage declares its inputs, code, params and outputs, so `--status` lists what is stale and why. Stages wrap the
existing csq_analysis entry points (module CLIs run in a fresh process); no analysis logic lives here.

    python -m csq_analysis.paper                     # status (same as --status)
    python -m csq_analysis.paper --build metrics_tavtigian compare_tavtigian
    python -m csq_analysis.paper --build             # every stale stage (includes the heavy ones: see HEAVY)
    python -m csq_analysis.paper --adopt sim_all ... # record existing outputs as built (no run; see adopt())

Outputs: tables stay where the modules write them (final/strata/metrics[/recommend], the simulation analysis dirs);
pipeline state, logs and manuscript provenance under consequence_paper/paper/; paper files (macros.tex, tables/, figures
as real files) under four_paper_planning/02_consequence_calibration/Figures/generated/.

HEAVY stages recompute calibrations or fit-level summaries for every dataset; run them deliberately (detached), not as a
side effect of building a cheap stage: their outputs should be adopted (or built) before cheap stages downstream of them.
REDO lists datasets whose strata fits changed after the all-dataset tables were built (RHO_Wan_2019: K 2 -> 3 in the
strata model, 2026-12-12, csq_analysis.config.STRATA_K_OVERRIDE); the criteria and paired_shift stages recompute only
these and replace their rows / files, instead of rerunning all 87 datasets.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from analysis.paper_pipeline import PAPER_HUB, REPO_ROOT, Pipeline, Stage, cli, copy_figure

CP = Path("/data/ross/assay_calibration/consequence_paper")
F = CP / "final" / "strata"                     # final strata fits + calibrations (fit_dir of the modules)
MET = F / "metrics"
REC = MET / "recommend"
CAL = F / "calib" / "S1_m5_R20"
CAL100 = F / "calib" / "S1_m5_R100"
CAL_STD = CP / "final" / "calib_std"
ROWS = F / "rows.pkl"
BUNDLE = F / "bundle.json"
COMPLETE = F / "complete_20261202.txt"          # the 73 datasets of the oob_complete metrics / compare tables
CRIT = F / "criteria"
CRIT_TABLES = (CRIT / "S1_m5_R20.csv", CRIT / "S1_m5_R20_full_20261204.csv")
BACKUP = F / "backup_rho2c_20261212"
TEMP = CP / "final" / "temp_figures_20261207"
PFIGS = CP / "final" / "paper_figs_20261207"
SIM_ALL = CP / "sim_all_20261207"
SIM_SV = CP / "sim_sv_20261207"
SIM_CROSSED = CP / "sim_crossed"
SIM_MISSPEC = CP / "sim_misspec"
SIM_SY = CP / "sim_sy_20261209"
SIM_SEL = CP / "sim_sel_20261211"
CSQ_COMP = CP / "csq_components_20261210"
PRELIM = CP / "prelim"
# scripts not yet moved into csq_analysis (session scratchpad; declared so their tables are tracked)
SCRATCH = Path("/tmp/claude-9996/-home-rcstewart-exCALIBR/32036f78-48fd-4171-a682-ba397e58233c/scratchpad")

WORK = CP / "paper"                             # pipeline_state.json, logs/, manuscript_meta/
LOGS = WORK / "logs"
PAPER_DIR = PAPER_HUB / "02_consequence_calibration"
GEN = PAPER_DIR / "Figures" / "generated"
META = WORK / "manuscript_meta"

MAPPINGS = ("tavtigian", "lp_anchored")
METRIC_MAPPINGS = ("tavtigian", "lp_anchored", "lp_anchored_lb50")
METRIC_TAG = "oob_complete_20261202"
REDO = ("RHO_Wan_2019",)
HEAVY = ("direction_strata", "csq_priors", "csq_points", "bref_framework", "hypomorph", "real_lr_grid", "m3_dual",
         "m3_std", "csq_routing_calib", "sim_lr_score_minn", "sim_lr_score_bref", "sim_lr_score_crossed",
         "sim_lr_score_misspec", "sim_lr_score_sel", "csq_components_score", "std_points_tavtigian",
         "std_points_lp_anchored", "std_points_lp_anchored_lb50")

# paper_pipeline.run_module sets PYTHONPATH to the repo root only; the csq_analysis modules also import from src/ and
# analysis/ (plot_common), so stages run through _py with the project path. One BLAS thread per process: the modules
# parallelise with joblib / process pools (workers x inner stays within the process + thread cap).
PYPATH = f"{REPO_ROOT}:{REPO_ROOT / 'src'}:{REPO_ROOT / 'analysis'}"
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}


def _py(args, log_name):
    env = {**os.environ, **THREADS, "PYTHONPATH": PYPATH}
    cmd = ["nice", "-n", "19", sys.executable, *map(str, args)]
    log = LOGS / f"{log_name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print("  $", " ".join(cmd[3:]), f"> {log}")
    with open(log, "w") as fh:
        subprocess.run(cmd, env=env, cwd=REPO_ROOT, check=True, stdout=fh, stderr=subprocess.STDOUT)


def _mod(module, *args, log):
    return lambda: _py(["-m", module, *args], log)


def _calib(*arms, mappings=MAPPINGS, r100=False):
    """Inputs: the saved calibrations of these arms (both fit configs if r100)."""
    out = []
    for root in (CAL, CAL100) if r100 else (CAL,):
        out += [(root / a / m, "*.json") for a in arms for m in mappings]
    return out


def _as_path(c):
    """Stage code item: a dotted module name -> its source file (step_cache hashes paths, objects or packages)."""
    if isinstance(c, str) and "/" not in c and c.count(".") >= 1:
        return REPO_ROOT / (c.replace(".", "/") + ".py")
    return c


def _fits(datasets):
    return [(F / "fits" / "S1_m5_R20", f"{d}__*.json.gz") for d in datasets]


# -- incremental stages (REDO datasets only) ---------------------------------------------------------------------------
def criteria_redo():
    """Recompute the pooling criteria of the REDO datasets and replace their rows in both criteria tables (the
    originals are kept once in BACKUP/criteria/)."""
    import pandas as pd
    _py(["-m", "csq_analysis.criteria", "run", F, "--labels", "S1_m5_R20", "--workers", "1",
         "--datasets", ",".join(REDO), "--suffix", "_redo"], "criteria_redo")
    new = pd.read_csv(CRIT / "S1_m5_R20_redo.csv")
    bad = new[new.status.ne("ok")]
    if len(bad):
        raise RuntimeError(f"criteria failed for {bad[['dataset', 'status']].to_dict('records')}")
    (BACKUP / "criteria").mkdir(parents=True, exist_ok=True)
    for f in CRIT_TABLES:
        keep = BACKUP / "criteria" / f.name
        if not keep.exists():
            shutil.copy2(f, keep)
        old = pd.read_csv(f)
        cols = list(old.columns) + [c for c in new.columns if c not in old.columns]
        t = pd.concat([old[~old.dataset.isin(new.dataset)], new], ignore_index=True).reindex(columns=cols)
        order = {d: i for i, d in enumerate(old.dataset)}
        t = t.sort_values("dataset", key=lambda s: s.map(order).fillna(len(order))).reset_index(drop=True)
        t.to_csv(f, index=False)
        print(f"  {f.name}: replaced {len(new)} row(s) ({', '.join(new.dataset)}; K={new.K.tolist()})")


def paired_shift_redo():
    """paired_shift skips datasets with an existing file: move the REDO datasets' files to BACKUP first."""
    for d in REDO:
        f = F / "paired_shift" / f"{d}.pkl.gz"
        if f.exists():
            keep = BACKUP / "paired_shift" / f.name
            keep.parent.mkdir(parents=True, exist_ok=True)
            if not keep.exists():
                shutil.copy2(f, keep)
            f.unlink()
    _py(["-m", "csq_analysis.paired_shift", "run", "--datasets", ",".join(REDO), "--workers", "1", "--inner", "4"],
        "paired_shift_redo")


# -- manuscript --------------------------------------------------------------------------------------------------------
# label -> (source figure, file name in Figures/generated/); outline.md figure plan. Figures from scratchpad page code
# (Fig 3, Fig 5, S1/S2, S11, S14) join once that code is in csq_analysis.
FIGURES = {
    "fig2_composition": (PRELIM / "P2_composition.png", "fig2_composition.png"),
    "fig4_route_story": (SIM_CROSSED / "analysis_lr" / "route_story_n.png", "fig4_route_story_n.png"),
    "fig6_two_sided_error_lp_anchored": (TEMP / "lp_anchored" / "fig_two_sided_error.png",
                                         "fig6_two_sided_error_lp_anchored.png"),
    "fig6_two_sided_error_tavtigian": (TEMP / "tavtigian" / "fig_two_sided_error.png",
                                       "fig6_two_sided_error_tavtigian.png"),
    "fig6_confusion_lp_anchored": (TEMP / "lp_anchored" / "fig_confusion.png", "fig6_confusion_lp_anchored.png"),
    "fig6_confusion_tavtigian": (TEMP / "tavtigian" / "fig_confusion.png", "fig6_confusion_tavtigian.png"),
    "supp_evidence_distribution_tavtigian": (TEMP / "tavtigian" / "fig_evidence_distribution.png",
                                             "supp_evidence_distribution_tavtigian.png"),
    "supp_per_dataset_violins_tavtigian": (TEMP / "tavtigian" / "fig_per_dataset_violins.png",
                                           "supp_per_dataset_violins_tavtigian.png"),
}


def stage_manuscript():
    from analysis.manuscript_numbers import ManuscriptRegistry
    tex = sorted(PAPER_DIR.glob("*.tex"))       # no manuscript yet: figures + provenance only
    reg = ManuscriptRegistry(tex, GEN, REPO_ROOT, meta_dir=META)
    for label, (src, name) in FIGURES.items():
        if src.exists():
            dest = copy_figure(src, GEN / name)
            os.utime(dest)                      # copy_figure keeps the source mtime; the registry wants this run's
            reg.figure(label, dest, inputs=[src])
        else:
            print(f"  {label}: source missing ({src})")
    for f in [MET / f"compare_S1_m5_R20_{m}_{METRIC_TAG}_summary.csv" for m in METRIC_MAPPINGS] + [
            REC / "csq_routing_summary_20261210.csv", REC / "mech_real_summary_20261210.csv",
            REC / "bref_weights_summary_20261210.csv", SIM_ALL / "analysis" / "minn_by_n.csv",
            SIM_SV / "analysis" / "sv_long_tavtigian.csv.gz"]:
        if f.exists():
            reg.output(f, part="B", what="cross-dataset summary table")
    reg.write(GEN, highlight_changed=False, placeholder_unregistered=True, generator="csq_analysis/paper.py")
    man = json.loads((META / "manifest.json").read_text())
    man["pipeline"] = dict(name=PIPE.name, stages=PIPE.provenance())
    (META / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


# -- stages ------------------------------------------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    S = []
    base = [ROWS, BUNDLE, REPO_ROOT / "csq_analysis" / "config.py"]

    # pooling criteria (d_gamma, TV_D, KS) per dataset; full rerun = all datasets x 1000 fits (HEAVY), here REDO only
    S.append(Stage("criteria", criteria_redo, inputs=base + _fits(REDO), code=["csq_analysis.criteria"],
                   params=dict(redo=REDO, tables=[f.name for f in CRIT_TABLES]), outputs=list(CRIT_TABLES),
                   doc="criteria rows of the REDO datasets recomputed and replaced in both criteria tables"))

    # strata control / VUS points per strategy (OOB controls) and strata vs standard comparison (S6)
    for m in METRIC_MAPPINGS:
        S.append(Stage(f"std_points_{m}",
                       _mod("csq_analysis.metrics", F, "--std", CAL_STD, "--mapping", m, "--min", 3, "--oob",
                            "--datasets-file", COMPLETE, log=f"std_points_{m}"),
                       inputs=[ROWS, BUNDLE, COMPLETE, (CAL_STD, f"std_*_{m}/**/*_variants.csv")],
                       code=["csq_analysis.metrics"], params=dict(mapping=m, tag=METRIC_TAG),
                       outputs=[MET / f"points_std_{m}_min3_{METRIC_TAG}.pkl",
                                MET / f"summary_std_{m}_min3_{METRIC_TAG}.csv"],
                       doc="standard separate-sample refits scored on the same rows (production; no strata input)"))
        S.append(Stage(f"metrics_{m}",
                       _mod("csq_analysis.metrics", F, "--config", "S1_m5_R20", "--mapping", m, "--min", 3, "--oob",
                            "--datasets-file", COMPLETE, log=f"metrics_{m}"),
                       inputs=base + [COMPLETE, CRIT_TABLES[0], (CAL, f"*/{m}/*.json")],
                       code=["csq_analysis.metrics", "csq_analysis.strata_uni"], params=dict(mapping=m, tag=METRIC_TAG),
                       outputs=[MET / f"points_S1_m5_R20_{m}_min3_{METRIC_TAG}.pkl",
                                MET / f"summary_S1_m5_R20_{m}_min3_{METRIC_TAG}.csv"],
                       deps=["criteria"], doc="strata strategies' points (pool, routed, mis:*, |flag), OOB controls"))
        S.append(Stage(f"compare_{m}",
                       _mod("csq_analysis.compare", F, "--config", "S1_m5_R20", "--mapping", m, "--tag", METRIC_TAG,
                            log=f"compare_{m}"),
                       code=["csq_analysis.compare", "mv_analysis.strata_vs_standard", "mv_analysis.mes_selection"],
                       params=dict(mapping=m, tag=METRIC_TAG),
                       outputs=[MET / f"compare_S1_m5_R20_{m}_{METRIC_TAG}.csv",
                                MET / f"compare_S1_m5_R20_{m}_{METRIC_TAG}_summary.csv"],
                       deps=[f"metrics_{m}", f"std_points_{m}"], doc="Supp S6: strata vs standard refits"))

    # consequence routing: decide + calibrate rt_* arms (HEAVY), score from the saved rt_* calibrations (cheap)
    S.append(Stage("csq_routing_calib", _mod("csq_analysis.csq_routing", "--steps", "decide", "calibrate",
                                              "--workers", 10, "--inner", 4, log="csq_routing_calib"),
                   inputs=base + [CRIT_TABLES[1], (F / "fits" / "S1_m5_R20", "*.json.gz")],
                   code=["csq_analysis.csq_routing", "csq_analysis.calibrate"],
                   outputs=[REC / "csq_routing_decisions_20261210.csv"],
                   doc="HEAVY: routing decisions and rt_* calibrations for every dataset"))
    S.append(Stage("csq_routing_score", _mod("csq_analysis.csq_routing", "--steps", "score", "--workers", 10,
                                              log="csq_routing_score"),
                   inputs=base + [REC / "csq_routing_decisions_20261210.csv"]
                   + [(CAL, f"rt_*/{m}/*.json") for m in MAPPINGS],
                   code=["csq_analysis.csq_routing"],
                   outputs=[REC / "csq_routing_by_dataset_20261210.csv", REC / "csq_routing_summary_20261210.csv",
                            REC / "csq_routing_rows_20261210.pkl"],
                   deps=["csq_routing_calib"], doc="routed vs pooled scoring per dataset (saved calibrations)"))

    # mechanism unmixing (M3 vs M0) and benign-reference weights: tables from saved calibrations
    S.append(Stage("mech_real", _mod("csq_analysis.mech_real", log="mech_real"),
                   inputs=base + [CP / "annotations" / "plp_mechanism_labels_20261210.csv"]
                   + _calib("mis_Ball", "mis_Ball_pm", r100=True),
                   code=["csq_analysis.mech_real", "csq_analysis.csq_routing"],
                   outputs=[REC / "mech_real_by_dataset_20261210.csv", REC / "mech_real_summary_20261210.csv"]))
    S.append(Stage("m3_dual", lambda: _py([SCRATCH / "m3_dual.py", "--workers", 8], "m3_dual"),
                   inputs=base + _calib("mis_Ball", "mis_Ball_pm", r100=True), code=[SCRATCH / "m3_dual.py"],
                   outputs=[REC / "m3_dual_by_dataset_20261210.csv", REC / "m3_dual_variants_20261210.pkl"],
                   doc="HEAVY (recalibrates mis_Ball_pm OOB per dataset); script still in the session scratchpad"))
    S.append(Stage("m3_std", lambda: _py([SCRATCH / "m3_std.py", "--workers", 8], "m3_std"),
                   inputs=base + _calib("mis_Ball", "mis_Ball_pm", r100=True), code=[SCRATCH / "m3_std.py"],
                   outputs=[REC / "m3_std_by_dataset_20261211.csv", REC / "m3_std_variants_20261211.pkl"],
                   doc="HEAVY (process_component_fits per dataset); script still in the session scratchpad"))
    bref_arms = [p.name for p in sorted(CAL.glob("bref_*_pp"))]
    S.append(Stage("bref_weights_eval", _mod("csq_analysis.bref_weights_eval", "--workers", 8,
                                              log="bref_weights_eval"),
                   inputs=base + _calib(*bref_arms), code=["csq_analysis.bref_weights_eval"],
                   outputs=[REC / "bref_weights_by_dataset_20261210.csv", REC / "bref_weights_summary_20261210.csv"]))
    S.append(Stage("bref_framework", _mod("csq_analysis.bref_framework", "--parts", "points", "stars", "syn",
                                           log="bref_framework"),
                   inputs=base + [(F / "fits" / "S1_m5_R20", "*.json.gz")], code=["csq_analysis.bref_framework"],
                   outputs=[REC / f"bref_framework_{p}_20261210.csv" for p in ("component", "moi", "stars", "syn")],
                   doc="HEAVY: benign-reference framework from fits + production points"))

    # priors, direction, hypomorph, LR grid: fit-level summaries over all datasets (HEAVY)
    S.append(Stage("csq_priors", _mod("csq_analysis.csq_priors", "--n-jobs", 16, log="csq_priors"),
                   inputs=base + [(F / "fits" / "S1_m5_R20", "*.json.gz")], code=["csq_analysis.csq_priors"],
                   outputs=[REC / "csq_priors_20261210.csv"], doc="HEAVY: per-consequence priors from 200 fits"))
    S.append(Stage("csq_points", _mod("csq_analysis.csq_priors", "--points", "--n-jobs", 16, log="csq_points"),
                   inputs=base + [REC / "csq_priors_20261210.csv"], code=["csq_analysis.csq_priors"],
                   outputs=[REC / "csq_points_by_dataset_20261210.csv", REC / "csq_points_summary_20261210.csv"],
                   deps=["csq_priors"], doc="HEAVY: points per scenario prior (recalibrates)"))
    S.append(Stage("direction_strata", _mod("csq_analysis.direction", "strata", "--workers", 12,
                                             log="direction_strata"),
                   inputs=base + [(F / "fits" / "S1_m5_R20", "*.json.gz")], code=["csq_analysis.direction"],
                   outputs=[MET / "direction" / "strata_direction.csv"],
                   doc="HEAVY: in-bag pool_mp / mis_mp / ptv_mp calibrations per dataset"))
    S.append(Stage("hypomorph", _mod("csq_analysis.hypomorph", log="hypomorph"),
                   inputs=base + [(F / "fits" / "S1_m5_R20", "*.json.gz")], code=["csq_analysis.hypomorph"],
                   outputs=[REC / "hypomorph_20261209.csv", REC / "hypomorph_20261209_by_dataset.csv"],
                   doc="HEAVY: hypomorph component analysis (dataset K from config)"))
    S.append(Stage("real_lr_grid", _mod("csq_analysis.real_lr_grid", F, log="real_lr_grid"),
                   inputs=base + [CRIT_TABLES[1], (F / "llr", "*")], code=["csq_analysis.real_lr_grid"],
                   outputs=[REC / "lr_grid_mis_Ball_oob_full_20261204.csv.gz",
                            REC / "lr_grid_mis_Ball_oob_full_20261204_summary.csv"],
                   deps=["criteria"], doc="HEAVY (Supp S8): routing option grid in LR space (real_llr per dataset)"))
    S.append(Stage("paired_shift", paired_shift_redo,
                   inputs=base + [CRIT_TABLES[1]] + _fits(REDO), code=["csq_analysis.paired_shift"],
                   params=dict(redo=REDO), outputs=[F / "paired_shift" / f"{d}.pkl.gz" for d in REDO],
                   deps=["criteria"], doc="Supp S3: paired pooled vs consequence-arm shift, REDO datasets"))

    # figure drafts from saved calibrations (Fig 6, S7 / S10; paper_figs: Fig 3-5 adaptations)
    for m in MAPPINGS:
        for prior, sub in (("review", m), ("production", f"{m}_prodprior")):
            arms = ("pool_mp", "mis_mp", "ptv_mp") if prior == "review" else ("pool_pp", "mis_pp", "ptv_pp")
            S.append(Stage(f"temp_figures_{sub}",
                           _mod("csq_analysis.temp_figures", "--mapping", m, "--prior", prior,
                                log=f"temp_figures_{sub}"),
                           inputs=base + _calib(*arms, "pool_gmis", mappings=(m,), r100=True)
                           + [MET / "direction" / "wgate_variants_20261207.csv"]
                           + [(CAL_STD, f"std_pool_{m}/**/*_variants.csv")],
                           code=["csq_analysis.temp_figures"], params=dict(mapping=m, prior=prior),
                           outputs=[TEMP / sub / f for f in ("summary.csv", "per_dataset.csv", "variants.csv.gz",
                                                             "fig_two_sided_error.png", "fig_confusion.png")],
                           doc="Fig 6 / S7 / S10: ExCALIBR vs strata pooled vs routed"))
        S.append(Stage(f"paper_figs_{m}", _mod("csq_analysis.paper_figs", "--mapping", m, log=f"paper_figs_{m}"),
                       inputs=base + _calib("pool_pp", "mis_pp", "ptv_pp", mappings=(m,), r100=True)
                       + list(CRIT_TABLES[1:]) + [CRIT / "S1_m5_R100_full_20261204.csv"],
                       code=["csq_analysis.paper_figs", "csq_analysis.temp_figures"], params=dict(mapping=m),
                       outputs=[PFIGS / m / f for f in ("fig3_evidence_by_sample.png", "fig5a_gene_accuracy.csv",
                                                        "sweep_shift_criteria.csv")],
                       deps=["criteria"], doc="figure drafts: evidence by sample, confusion, gene accuracy, sweep"))
    S.append(Stage("prelim_p2", _mod("csq_analysis.prelim", "p2", log="prelim_p2"),
                   inputs=[REPO_ROOT / "csq_analysis" / "config.py"], code=["csq_analysis.prelim"],
                   outputs=[PRELIM / "P2_composition.csv", PRELIM / "P2_composition.png"],
                   doc="Fig 2: truth-set composition by consequence (production calibrations)"))

    # simulations (no dependence on the real-data strata calibrations)
    for name, d, extra in (("minn", SIM_ALL / "sim_minn", ()), ("bref", SIM_ALL / "sim_bref", ()),
                           ("crossed", SIM_CROSSED, ()), ("misspec", SIM_MISSPEC, ()), ("sel", SIM_SEL, ())):
        S.append(Stage(f"sim_lr_score_{name}", _mod("csq_analysis.sim_lr_score", d, "--workers", 16, *extra,
                                                     log=f"sim_lr_score_{name}"),
                       inputs=[d / "results.csv.gz", d / "bundle.json"], code=["csq_analysis.sim_lr_score"],
                       outputs=[d / "analysis_lr" / "per_run.pkl.gz", d / "analysis_lr" / "by_condition.csv"],
                       doc="HEAVY: LR-space scores per simulated run" + (" (selection-noise SL; results pending)"
                                                                         if name == "sel" else "")))
    S.append(Stage("sim_route_story", _mod("csq_analysis.sim_route_map", SIM_CROSSED, "--story",
                                            log="sim_route_story"),
                   code=["csq_analysis.sim_route_map"], outputs=[SIM_CROSSED / "analysis_lr" / "route_story_n.png",
                                                                 SIM_CROSSED / "analysis_lr" / "route_story_n.csv"],
                   deps=["sim_lr_score_crossed"], doc="Fig 4: routing story by n"))
    S.append(Stage("sim_all", _mod("csq_analysis.sim_all_analysis", "all", "--dir", SIM_ALL, log="sim_all"),
                   inputs=[SIM_ALL / "sim_real" / "results.csv.gz"], code=["csq_analysis.sim_all_analysis"],
                   outputs=[SIM_ALL / "analysis" / f for f in ("minn_by_n.csv", "bref_options.csv",
                                                               "bref_rules.csv", "real_by_n.csv")],
                   deps=["sim_lr_score_minn", "sim_lr_score_bref"], doc="min-n, benign-reference and real-shape sims"))
    for m in ("tavtigian",):                    # results.csv.gz holds Tavtigian metrics only
        S.append(Stage(f"sv_{m}", _mod("csq_analysis.sv_analysis", "--mapping", m, log=f"sv_{m}"),
                       inputs=[SIM_SV / "results.csv.gz"], code=["csq_analysis.sv_analysis"], params=dict(mapping=m),
                       outputs=[SIM_SV / "analysis" / f"sv_long_{m}.csv.gz"], doc="SV simulation, paired arms"))
    S.append(Stage("sy_analysis", _mod("csq_analysis.sy_analysis", SIM_SY / "results.csv.gz", log="sy_analysis"),
                   inputs=[SIM_SY / "results.csv.gz"], code=["csq_analysis.sy_analysis"],
                   outputs=[SIM_SY / "analysis" / "weight_cells.csv"],
                   doc="SY simulation (results being aggregated / copied)"))
    S.append(Stage("csq_components_score", _mod("csq_analysis.csq_components", "score", CSQ_COMP, "--tag",
                                                 "20261210", log="csq_components_score"),
                   inputs=[CSQ_COMP / "bundle.json", (CSQ_COMP / "calib_1j", "*")],
                   code=["csq_analysis.csq_components"],
                   outputs=[REC / "csq_components_by_dataset_20261210.csv"],
                   doc="HEAVY: per-consequence component fits (fits on the cluster; calib step first)"))

    S.append(Stage("manuscript", stage_manuscript,
                   code=[stage_manuscript, "analysis.manuscript_numbers"],
                   params=dict(figures=sorted(FIGURES)),
                   deps=["prelim_p2", "sim_route_story", "temp_figures_lp_anchored", "temp_figures_tavtigian",
                         "compare_tavtigian", "compare_lp_anchored", "compare_lp_anchored_lb50", "csq_routing_score",
                         "mech_real", "bref_weights_eval", "sim_all", "sv_tavtigian"],
                   outputs=[GEN / "macros.tex", META / "manifest.json"]))
    for s in S:
        s.code = [_as_path(c) for c in s.code]
    return Pipeline("consequence", S, WORK / "pipeline_state.json")


def adopt(pipe: Pipeline, names):
    """Record existing outputs as built at the current inputs / code without running the stage. For stages whose
    outputs are known to be current (e.g. simulations finished earlier, heavy tables already rebuilt by hand), so a
    cheap downstream build does not rerun them. Not for stages whose inputs changed since their outputs were made."""
    import datetime as dt
    from analysis.paper_pipeline import outputs_digest
    for n in names:
        s = pipe.stages[n]
        missing = [str(o) for o in s.outputs if not Path(o).exists()]
        if missing:
            print(f"  {n}: not adopted, missing {missing}")
            continue
        comp = pipe.components(s)
        pipe.state[n] = {"key": pipe.key_of(comp), "components": comp, "outputs_digest": outputs_digest(s.outputs),
                         "built": dt.datetime.now().isoformat(timespec="seconds"), "adopted": True,
                         "outputs": [str(o) for o in s.outputs]}
        print(f"  {n}: adopted")
    pipe._save()


PIPE = None


def main(argv=None):
    global PIPE
    PIPE = build_pipeline()
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--adopt" in argv:
        i = argv.index("--adopt")
        names = [a for a in argv[i + 1:] if not a.startswith("--")]
        adopt(PIPE, names)
        argv = argv[:i] + argv[i + 1 + len(names):]
        if not argv:
            PIPE.print_status()
            return
    cli(PIPE, argv)


if __name__ == "__main__":
    main()

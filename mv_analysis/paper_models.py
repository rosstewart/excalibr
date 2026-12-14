"""
The models behind the ExCALIBR-MV paper: Ross's per-dataset picks, resolved
to the fit conditions that hold them, and merged into one paper fit root that
the analysis pipeline (mv_analysis/analyze_mv_pipeline_output.py) reads.

Picks (`MV_PAPER_PICKS`, default Ross's model-review re-pick of 2026-12-14,
picks_ross_121426.json; the 2026-12-03 decisions are picks_ross_120226.json)
map a dataset to "standard K5", "staged K3", "standard Gauss K8" or
"grid <arm> K3":
  standard  components fitted to the labeled samples (k-means start);
  staged    components fitted to all assayed variants (the all_assayed extra
            sample) from a staged start, each sample's weights refit with the
            components fixed (hpc/prepare.py --component-pool all_assayed
            --init staged); scored with MV_EXTRA_SAMPLE=all_assayed;
  Gauss     Gaussian components only (screen arm gauss<K>).
  grid      a start-grid arm (jobs_v2_startgrid_6staged_50b_3f_121026, the 6
            staged data sets at their 12-03 K, 20 bootstraps; GRID_ARMS):
            all-assayed arms add the all_assayed sample beside the labelled
            ones in the ordinary EM (--extra-sample all_assayed --component-pool
            all_assayed --pool-fit standard), scored with
            MV_EXTRA_SAMPLE=all_assayed; one-hot arms fit the labelled samples.

Each pick resolves to the first condition directory that holds the dataset at
the picked config in nearly every bootstrap: the final roots
(`MV_PAPER_FINAL_ROOTS`, 100 bootstraps; add a new root there when a refit
lands) first, then the 50-bootstrap stage-1 / staged / screen runs, which are
marked provisional. Because the pipeline keys every stage on the resolved
models, a pick change or a new final root marks the dependent stages stale.

    python -m mv_analysis.paper_models resolve          # table of picks -> sources
    python -m mv_analysis.paper_models merge [--out D]  # write the paper fit root

The merged root (`MV_PAPER_MODELS_ROOT`, default multivariate/paper_v2_models)
holds final/bootstrap_results.json.gz (only the picked config per dataset),
final/conditions.json (dataset_source: the condition whose job pickles give
the exact out-of-bag splits), final/paper_models.json and the run markers
(row_builder v2, ClinVar 2025). Point the analysis at it with
MV_PAPER_FITS_DIR=<root>/final (the pipeline driver does this).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

M = Path("/data/ross/assay_calibration/multivariate")
PICKS = Path(os.environ.get("MV_PAPER_PICKS", M / "model_review_v2_120226" / "picks_ross_121426.json"))
FINAL_ROOTS = [Path(p) for p in os.environ.get(
    "MV_PAPER_FINAL_ROOTS", str(M / "jobs_v2_final_picked_100b_3f_120226")).split(":") if p]
PROVISIONAL_ROOTS = {
    "standard": M / "jobs_v2_production_3to5c_50b_3f_112726",
    "staged": M / "jobs_v2_staged_3to6c_50b_3f_120126" / "staged_allassayed",
    "screen": M / "jobs_v2_kscreen_50b_3f_120126",   # <arm>/ below: k6, gauss8, ...
    "grid": M / "jobs_v2_startgrid_6staged_50b_3f_121026",  # <arm>/<gene set>/tau_0.1
}
# Start-grid arms (review-page names): (description, all-assayed sample)
GRID_ARMS = {
    "kmeans_standard": ("k-means start, one-hot", False),
    "staged_standard_e": ("staged start, one-hot", False),
    "kmeans_standard_allassayed": ("all-assayed, k-means start", True),
    "standard_allassayed_e": ("all-assayed, staged start", True),
    "standard_allassayed_tail": ("all-assayed, tail start", True),
}
MODELS_ROOT = Path(os.environ.get("MV_PAPER_MODELS_ROOT", M / "paper_v2_models"))
# Component grids fitted for every data set (the paper's Methods): standard
# K 3-5 (stage 1), staged K 3-6; larger K and Gaussian-only fits were screened
# for flagged data sets only.
GRID = {"standard": (3, 5), "staged": (3, 6)}
# Ross 2026-12-02: SCN5A_combined and BRCA2_combined_cluster2 are not paper data sets.
DROPPED = {"SCN5A_combined_mv", "BRCA2_combined_cluster2_mv"}
# Fitted and picked, but held back from this paper (2026-10-27: CARD11 goes to
# a later paper; gene_performance_scatter.PLAIN_INTEGRATED_GENES leaves it out
# of every paper table), so not listed in the paper's models table either.
HELD_BACK = {"CARD11_mv"}
TAU = "tau_0.1"
MIN_SEED_SHARE = 0.9


def parse_pick(pick: str) -> Dict:
    """"standard K5" / "staged K3" / "standard Gauss K8" -> family, K, config,
    screen arm (None for the stage-1 grid) and extra sample."""
    fam, rest = pick.split(" ", 1)
    if fam == "grid":
        arm, kk = rest.split(" ")
        if arm not in GRID_ARMS:
            raise ValueError(f"unknown start-grid arm in pick {pick!r}")
        k = int(kk.lstrip("K"))
        aa = GRID_ARMS[arm][1]
        return dict(family="grid", K=k, gauss=False, config=f"{k}c_unc", screen_arm=None, grid_arm=arm,
                    extra_sample="all_assayed" if aa else None, label=GRID_ARMS[arm][0])
    k = int(rest.split("K")[1])
    gauss = rest.startswith("Gauss")
    if fam not in ("standard", "staged"):
        raise ValueError(f"unknown model family in pick {pick!r}")
    arm = (f"gauss{k}" if gauss else None if fam == "staged" or k <= GRID["standard"][1] else f"k{k}")
    return dict(family=fam, K=k, gauss=gauss, config=f"{k}c_unc", screen_arm=arm,
                extra_sample="all_assayed" if fam == "staged" else None,
                label=("Gaussian" if gauss else "staged" if fam == "staged" else "standard"))


def ds_parse(ds: str):
    from mv_analysis.bootscheme_compare import _ds_parse
    return _ds_parse(ds)


@lru_cache(maxsize=None)
def _load(cond: str) -> Dict:
    f = Path(cond) / "bootstrap_results.json.gz"
    if not f.exists():
        return {}
    with gzip.open(f, "rt") as fh:
        return json.load(fh)


def _internal_key(data: Dict, ds: str) -> Optional[str]:
    """The results-JSON key of a picked data set (internal names may carry a
    ClinVar-release suffix that the picks, like every output, omit)."""
    for k in data:
        if k == ds or k.replace("_clinvar_2018", "") == ds:
            return k
    return None


def candidates(ds: str, pick: Dict) -> List[tuple]:
    """(condition dir, provisional) in priority order."""
    gs = ds_parse(ds)[1]
    fam_dir = {"standard": "standard", "staged": "staged_allassayed/standard"}.get(pick["family"])
    if pick["family"] == "grid":
        fam_dir = f"startgrid/{pick['grid_arm']}"
    out = [(root / fam_dir / gs / TAU, False) for root in FINAL_ROOTS]
    if pick["family"] == "grid":
        out.append((PROVISIONAL_ROOTS["grid"] / pick["grid_arm"] / gs / TAU, True))
    elif pick["family"] == "staged":
        out.append((PROVISIONAL_ROOTS["staged"] / "standard" / gs / TAU, True))
    elif pick["screen_arm"]:
        out.append((PROVISIONAL_ROOTS["screen"] / pick["screen_arm"] / "standard" / gs / TAU, True))
    else:
        out.append((PROVISIONAL_ROOTS["standard"] / "standard" / gs / TAU, True))
    return out


def load_picks(path: Path = PICKS) -> Dict[str, str]:
    return {ds: p for ds, p in json.loads(Path(path).read_text()).items() if ds not in DROPPED}


def resolve(path: Path = PICKS) -> Dict[str, Dict]:
    """{data set: model record} for every pick; raises if a pick has no fits."""
    models = {}
    for ds, pick_s in sorted(load_picks(path).items()):
        pick = parse_pick(pick_s)
        gene, gs, cl = ds_parse(ds)
        for cond, prov in candidates(ds, pick):
            data = _load(str(cond))
            key = _internal_key(data, ds)
            if key is None:
                continue
            seeds = [s for s, cfgs in data[key].items() if cfgs.get(pick["config"]) is not None]
            if seeds and len(seeds) >= MIN_SEED_SHARE * len(data[key]):
                models[ds] = dict(pick=pick_s, **pick, dataset_key=key, gene=gene, gene_set=gs,
                                  cluster_idx=cl, source=str(cond), n_boot=len(seeds), provisional=prov)
                break
        else:
            raise FileNotFoundError(f"{ds}: no fits for pick {pick_s!r} in {[str(c) for c, _ in candidates(ds, pick)]}")
    return models


def picks_hash(path: Path = PICKS) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def source_files(models: Dict[str, Dict]) -> List[str]:
    """Results files the merged root is built from (stage inputs)."""
    return sorted({str(Path(m["source"]) / "bootstrap_results.json.gz") for m in models.values()})


def _markers(models: Dict[str, Dict]) -> Dict[str, str]:
    """Run markers shared by every source (one level above tau_0.1); a
    disagreement between sources is an error."""
    out: Dict[str, str] = {}
    for m in models.values():
        gs_dir = Path(m["source"]).parent
        for name in ("row_builder.txt", "clinvar_release.txt", "combined_population.txt",
                     "predictor_label_copies.txt", "predictor_transform.txt"):
            for d in (gs_dir, gs_dir.parent, gs_dir.parent.parent):
                f = d / name
                if f.exists():
                    v = f.read_text().strip()
                    if out.setdefault(name, v) != v:
                        raise ValueError(f"marker {name} differs between sources: {out[name]!r} vs {v!r} ({f})")
                    break
    if out.get("row_builder.txt") != "v2" or out.get("clinvar_release.txt") != "2025":
        raise ValueError(f"paper sources must be v2 rows / ClinVar 2025, got {out}")
    return out


def merge(out_root: Path = MODELS_ROOT, path: Path = PICKS) -> Path:
    """Write <out_root>/final: the picked config of every data set, its source
    condition and the run markers. Returns the final directory."""
    models = resolve(path)
    final = Path(out_root) / "final"
    final.mkdir(parents=True, exist_ok=True)
    merged = {}
    for ds, m in models.items():
        data = _load(m["source"])[m["dataset_key"]]
        merged[m["dataset_key"]] = {s: {m["config"]: cfgs[m["config"]]} for s, cfgs in data.items()
                                    if cfgs.get(m["config"]) is not None}
    tmp = final / "bootstrap_results.json.gz.tmp"
    # mtime=0: identical models give byte-identical files (pipeline staleness is content-based)
    with gzip.GzipFile(tmp, "wb", mtime=0) as raw:
        raw.write(json.dumps(merged, sort_keys=True).encode())
    tmp.replace(final / "bootstrap_results.json.gz")
    for name, v in _markers(models).items():
        (final / name).write_text(v + "\n")
    conds = {"picks_file": str(path), "picks_sha": picks_hash(path),
             "dataset_source": {m["dataset_key"]: m["source"] for m in models.values()},
             "provisional": sorted(ds for ds, m in models.items() if m["provisional"])}
    (final / "conditions.json").write_text(json.dumps(conds, indent=1, sort_keys=True))
    (final / "paper_models.json").write_text(json.dumps(models, indent=1, sort_keys=True))
    return final


# -- lookups used while scoring (mv_analysis.config) -------------------------
def load_merged_models(fits_dir) -> Dict[str, Dict]:
    f = Path(fits_dir) / "paper_models.json"
    return json.loads(f.read_text()) if f.exists() else {}


def extra_sample_for(models: Dict[str, Dict], gene: str, gene_set: str, cluster_idx: int = 0) -> Optional[str]:
    for m in models.values():
        if m["gene"].upper() == str(gene).upper() and m["gene_set"] == gene_set and m["cluster_idx"] == cluster_idx:
            return m["extra_sample"]
    return None


def config_for(models: Dict[str, Dict], gene: str, gene_set: str, cluster_idx: Optional[int] = None) -> Optional[str]:
    for m in models.values():
        if (m["gene"].upper() == str(gene).upper() and m["gene_set"] == gene_set
                and (cluster_idx is None or m["cluster_idx"] == cluster_idx)):
            return m["config"]
    return None


# -- paper outputs ------------------------------------------------------------
def register(REG, tdir: Path, models: Dict[str, Dict]):
    """Extended Data table of the chosen models (tables/mv_models.tex) and the
    macros the Methods use."""
    from analysis.plot_common import display_name
    from mv_analysis.merge_condition_results import panel_of
    models = {ds: m for ds, m in models.items() if ds not in HELD_BACK}
    panels = {"functional": "Functional assays", "predictor": "Predictors", "combined": "Combined"}
    rows = []
    for ds, m in sorted(models.items(), key=lambda kv: (list(panels).index(panel_of(kv[0]))
                                                       if panel_of(kv[0]) in panels else 9, kv[0])):
        name = display_name(ds).replace("_mv", "").replace("_", " ")
        pool = "All assayed" if m["family"] == "staged" or m.get("extra_sample") else "Labeled samples"
        fam = "Gaussian" if m["gauss"] else "Skew normal"
        boots = f"{m['n_boot']}" + ("$^\\dagger$" if m["provisional"] else "")
        rows.append((panels.get(panel_of(ds), "Other"), name, pool, fam, str(m["K"]), boots))
    lines = ["\\begin{tabular}{llllrr}", "\\toprule",
             "Category & Data set & Component pool & Components & $K$ & Bootstraps \\\\", "\\midrule"]
    last = None
    for cat, *rest in rows:
        lines.append(f"{cat if cat != last else ''} & " + " & ".join(rest) + " \\\\")
        last = cat
    lines += ["\\bottomrule", "\\end{tabular}"]
    if any(m["provisional"] for m in models.values()):
        lines.append("\\\\[2pt]{\\footnotesize $^\\dagger$Provisional: the chosen model's final "
                     "100-bootstrap fit is pending.}")
    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "mv_models.tex").write_text("\n".join(lines) + "\n")
    src = f"paper_models ({PICKS.name})"
    REG.num("NumModelDatasets", len(models), kind="data", source=src)
    REG.num("NumModelStagedDatasets", sum(m["family"] == "staged" for m in models.values()), kind="data", source=src)
    REG.num("NumModelStandardDatasets", sum(m["family"] == "standard" for m in models.values()), kind="data", source=src)
    REG.num("NumModelAllAssayedDatasets", sum(bool(m.get("extra_sample")) for m in models.values()), kind="data",
            source=src)
    REG.num("NumModelProvisional", sum(m["provisional"] for m in models.values()), kind="data", source=src)
    REG.num("MethComponentsHighStaged", GRID["staged"][1], kind="method", source="paper_models.GRID")


def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["resolve", "merge"])
    ap.add_argument("--picks", default=str(PICKS))
    ap.add_argument("--out", default=str(MODELS_ROOT))
    a = ap.parse_args()
    if a.cmd == "resolve":
        for ds, m in resolve(Path(a.picks)).items():
            print(f"{ds:30s} {m['pick']:20s} {m['n_boot']:4d}b {'PROVISIONAL' if m['provisional'] else 'final      '} "
                  f"{m['source'].replace(str(M) + '/', '')}")
    else:
        print(merge(Path(a.out), Path(a.picks)))


if __name__ == "__main__":
    _cli()

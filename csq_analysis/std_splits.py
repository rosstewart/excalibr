"""Out-of-bag splits for the standard refits, remapped to the calibration scoreset.

The standard refits (hpc/prepare.py pillar_project --missense-plp-only / --missense-controls-only) were fitted with
the default population sample (all gnomAD), but they are calibrated with --population-type gnomAD_missense_nsSNV
(gnomAD missense prior). That drops non-missense gnomAD rows from the scoreset, so the fits' val_variant_indices
(positions in the fit scoreset) no longer index the calibration scoreset. This rebuilds both scoresets per dataset,
maps each OOB index through the variant id, and drops OOB rows absent from the calibration scoreset.

    python -m csq_analysis.std_splits <splits.pkl> <out.pkl> --mode missense_plp_only|missense_controls_only
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

TSV = "/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz"


def scoreset(df_ds, release, pop, mode):
    from src.assay_calibration.data_utils.dataset import Scoreset
    return Scoreset(df_ds, clinvar_release=release, min_clinvar_star=1, population_type=pop,
                    missense_plp_only=mode == "missense_plp_only", missense_controls_only=mode == "missense_controls_only",
                    spliceai_threshold=0.2, vep_splice_filter=True)


def remap_one(ds, split_map, df_ds, mode, cal_pop="gnomAD_missense_nsSNV", fit_pop="gnomAD"):
    release = "2018" if ds.endswith("_clinvar_2018") else "2025"
    fit, cal = scoreset(df_ds, release, fit_pop, mode), scoreset(df_ds, release, cal_pop, mode)
    from src.assay_calibration.pipeline.variant_evidence import _get_variant_ids
    fit_ids, cal_ids = list(_get_variant_ids(fit)), list(_get_variant_ids(cal))
    assert len(set(fit_ids)) == len(fit_ids) and len(set(cal_ids)) == len(cal_ids), f"{ds}: duplicate variant ids"
    assert len(fit_ids) == len(fit.scores) and len(cal_ids) == len(cal.scores)
    mx = max(int(np.max(s["val_variant_indices"])) for s in split_map.values() if s.get("val_variant_indices") is not None)
    if mx + 1 != len(fit_ids):
        raise ValueError(f"{ds}: splits max index {mx} does not match the fit scoreset ({len(fit_ids)} variants)")
    # the fit's validation observations must be the fit scoreset's scores at those indices (alignment check)
    fsc = np.asarray(fit.scores, float)
    for s in list(split_map.values())[:20]:
        if s.get("val_observations") is not None and s.get("val_variant_indices") is not None:
            assert np.allclose(np.asarray(s["val_observations"], float), fsc[np.asarray(s["val_variant_indices"], int)],
                               equal_nan=True), f"{ds}: val_observations do not match the fit scoreset"
    pos = {v: i for i, v in enumerate(cal_ids)}
    f2c = np.array([pos.get(v, -1) for v in fit_ids])
    # every calibration variant must exist in the fit scoreset with the same score
    assert set(cal_ids) <= set(fit_ids), f"{ds}: calibration scoreset has variants the fit never saw"
    fs = dict(zip(fit_ids, fit.scores))
    assert np.allclose([fs[v] for v in cal_ids], cal.scores, equal_nan=True), f"{ds}: scores differ"
    out = {}
    for seed, s in split_map.items():
        vi = s.get("val_variant_indices")
        if vi is None:
            out[seed] = s
            continue
        m = f2c[np.asarray(vi, int)]
        keep = m >= 0
        out[seed] = dict(val_variant_indices=m[keep])
    return out, dict(dataset=ds, n_fit=len(fit_ids), n_cal=len(cal_ids), dropped=len(fit_ids) - len(cal_ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits")
    ap.add_argument("out")
    ap.add_argument("--mode", required=True, choices=("missense_plp_only", "missense_controls_only"))
    ap.add_argument("--datasets", nargs="*", default=None)
    a = ap.parse_args()
    splits = pickle.load(open(a.splits, "rb"))
    dss = a.datasets or sorted(splits)
    df = pd.read_csv(TSV, sep="\t", low_memory=False)
    out, log = {}, []
    for ds in dss:
        base = ds.replace("_clinvar_2018", "")
        try:
            out[ds], info = remap_one(ds, splits[ds], df[df["Dataset"] == base].copy(), a.mode)
        except Exception as e:
            info = dict(dataset=ds, error=repr(e)[:300])
        log.append(info)
        print(info, flush=True)
    pickle.dump(out, open(a.out, "wb"))
    pd.DataFrame(log).to_csv(a.out.replace(".pkl", "_log.csv"), index=False)
    print(f"{len(out)}/{len(dss)} datasets -> {a.out}")


if __name__ == "__main__":
    main()

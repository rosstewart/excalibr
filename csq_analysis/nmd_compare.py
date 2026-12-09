"""predNMD vs the 50-nt rule against the assay itself (R-9; 2026-12-09).

In assays that can see NMD (endogenous editing: assay_context detects_nmd, plus the IGVF SGE blanks, which Ross counts
as endogenous), a PTV that escapes NMD can keep function and score more normally. Per dataset, over assayed
stop-gained / frameshift rows predicted by both: score oriented so higher = more abnormal (sign from P/LP vs
synonymous medians), then
    50-nt      escape share; median oriented score escape vs triggering; Mann-Whitney p
    predNMD    the same with escape = trigger probability < 0.5; Spearman of trigger probability with the oriented
               score (positive = predicted NMD goes with abnormal scores)
    AUC        how well each separates normal-scoring PTVs (oriented score below the midpoint of the synonymous and
               P/LP medians) from the rest: 50-nt (binary escape call) and predNMD (1 - trigger probability)
All assayed PTVs and the P/LP subset.

    python -m csq_analysis.nmd_compare
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

A = __import__("pathlib").Path("/data/ross/assay_calibration/consequence_paper/annotations")
OUT = A / "nmd_compare_20261209"
IGVF_BLANK = {"BRCA2_IGVF", "CTCF_IGVF", "PALB2_IGVF", "RAD51D_IGVF", "XRCC2_IGVF"}


def orient(rows, ds):
    x = rows[rows.dataset == ds]
    syn = x.score[x.syn & ~x.plp].median()
    plp = x.score[x.plp].median()
    return 1.0 if plp > syn else -1.0, syn, plp


def block(y, esc50, escp, prob):
    out = dict(n=len(y), n_esc50=int(esc50.sum()), n_escp=int(escp.sum()))
    for nm, e in (("50nt", esc50), ("prednmd", escp)):
        a, b = y[e], y[~e]
        out[f"med_esc_{nm}"] = float(np.median(a)) if len(a) else np.nan
        out[f"med_trig_{nm}"] = float(np.median(b)) if len(b) else np.nan
        out[f"p_{nm}"] = float(mannwhitneyu(a, b).pvalue) if len(a) >= 3 and len(b) >= 3 else np.nan
    out["spearman_prob"] = float(spearmanr(prob, y)[0]) if len(y) >= 5 else np.nan
    return out


def main():
    p = pd.read_csv(A / "prednmd_20261209.csv", low_memory=False)
    n50 = pd.read_csv(A / "nmd_50nt_20261208.csv", low_memory=False)
    from csq_analysis import config as C
    rows = pd.read_pickle(C.ANNOT / "rows.pkl")
    ctx = n50.groupby("dataset").detects_nmd.first()
    keep = set(ctx[ctx.astype(str).str.lower().isin(["true", "1", "yes"])].index) | IGVF_BLANK
    m = n50.merge(p[["dataset", "variant_id", "nmd_trigger_probability"]], on=["dataset", "variant_id"], how="inner")
    m = m[m.dataset.isin(keep) & m.nmd_trigger_probability.notna() & m.escape_50.notna() & m.score.notna()]
    res = []
    for ds, x in m.groupby("dataset"):
        sg, syn, plp = orient(rows, ds)
        y = sg * x.score.to_numpy(float)
        cut = sg * (syn + plp) / 2                       # midpoint of synonymous and P/LP medians, oriented
        normal = y < cut
        esc50 = x.escape_50.astype(bool).to_numpy()
        prob = x.nmd_trigger_probability.to_numpy(float)
        escp = prob < 0.5
        for sub, s in (("all", np.ones(len(x), bool)), ("plp", x.plp.astype(bool).to_numpy())):
            if s.sum() < 5:
                continue
            r = dict(dataset=ds, set=sub, igvf_blank=ds in IGVF_BLANK, **block(y[s], esc50[s], escp[s], prob[s]),
                     n_normal=int(normal[s].sum()))
            if 0 < normal[s].sum() < s.sum():
                r["auc_50nt"] = float(roc_auc_score(normal[s], esc50[s]))
                r["auc_prednmd"] = float(roc_auc_score(normal[s], 1 - prob[s]))
            res.append(r)
    out = pd.DataFrame(res)
    out.to_csv(f"{OUT}.csv", index=False)
    a = out[out.set == "all"]
    print(a[["dataset", "n", "n_esc50", "n_escp", "n_normal", "med_esc_50nt", "med_trig_50nt", "p_50nt",
             "med_esc_prednmd", "med_trig_prednmd", "p_prednmd", "spearman_prob", "auc_50nt", "auc_prednmd"]]
          .round(3).to_string())
    w = a.dropna(subset=["auc_50nt", "auc_prednmd"])
    print(f"\nall assayed PTVs, {len(w)} datasets: median AUC 50-nt {w.auc_50nt.median():.3f}, predNMD "
          f"{w.auc_prednmd.median():.3f}; predNMD higher in {(w.auc_prednmd > w.auc_50nt).sum()}; "
          f"n-weighted AUC 50-nt {np.average(w.auc_50nt, weights=w.n):.3f}, predNMD {np.average(w.auc_prednmd, weights=w.n):.3f}")
    b = out[out.set == "plp"]
    print(b[["dataset", "n", "n_esc50", "n_escp", "n_normal", "p_50nt", "p_prednmd", "spearman_prob", "auc_50nt",
             "auc_prednmd"]].round(3).to_string())


if __name__ == "__main__":
    main()

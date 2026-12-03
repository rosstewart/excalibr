"""Part 1 of the v2 evaluation: strata vs standard model, paired, each at its
picked K, scored out of bag (bootscheme_oob.csv per condition, from
`python -m mv_analysis.bootscheme_compare all <root>`).

    python -m mv_analysis.strata_vs_standard <root> [n_boot=10000]

<root> holds <model>/<subrun>/tau_0.1/bootscheme_oob.csv with one config per
dataset (e.g. jobs_v2_final_picked_100b_3f_120226). Only datasets fitted by
both models are compared, on the controls both evaluate with the same label
(strata runs drop rows labelled both P/LP and B/LB).

Metrics on controls (points = out-of-bag evidence points, signed toward
pathogenic):
  MES P/LP  mean points over P/LP controls (benign calls count negative)
  MES B/LB  mean of -points over B/LB controls (pathogenic calls negative)
  MES 2:1   (2 * MES P/LP + MES B/LB) / 3 (Ross, 2026-12-01); "x2" doubles
            the wrong-direction points before averaging
  MCC, errors (wrong-direction calls), determinate share.
Pooled = over all common controls; dataset mean = each dataset weighted
equally. CIs: percentile bootstrap over genes (datasets of one gene move
together), on each model and on the strata - standard difference.

Writes <root>/part1_per_dataset.csv, part1_pooled.csv, part1_by_gene.csv,
part1_by_consequence.csv (suffix _<tag> with --tag=<model>/<subrun>=<tag>).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("strata", "standard")


def load(root, tags=None):
    """tags: {"<model>/<subrun>": tag} reads bootscheme_oob_<tag>.csv there
    instead (e.g. {"strata/combined": "pooledarm"}: strata combined scored
    with pooled P/LP, MV_STRATA_ARM=pooled MV_STRATA_EVAL_ARM=missense)."""
    frames = []
    for f in sorted(Path(root).glob("*/*/tau_0.1/bootscheme_oob.csv")):
        cond = "/".join(f.parent.relative_to(root).parts[:2])
        if tags and cond in tags:
            f = f.with_name(f"bootscheme_oob_{tags[cond]}.csv")
        d = pd.read_csv(f)
        d["model"] = f.parent.relative_to(root).parts[0]
        frames.append(d)
    D = pd.concat(frames, ignore_index=True)
    D = D[D.model.isin(MODELS)]
    D["gene"] = D.dataset.str.split("_").str[0]
    return D


def paired(D):
    """Common datasets and controls (same label in both models)."""
    both = D.groupby("dataset").model.nunique()
    D = D[D.dataset.isin(both[both == 2].index)]
    g = D.groupby(["dataset", "row"]).agg(n=("model", "nunique"), nl=("label", "nunique"))
    ok = g[(g.n == 2) & (g.nl == 1)].index
    idx = D.set_index(["dataset", "row"]).index
    return D[idx.isin(ok)].copy()


def _metrics(pts, lab):
    """pts, lab: arrays over controls (label 1 = P/LP, 0 = B/LB)."""
    P, B = pts[lab == 1], pts[lab == 0]
    tp, fn = (P > 0).sum(), (P < 0).sum()
    tn, fp = (B < 0).sum(), (B > 0).sum()
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mp = P.mean() if len(P) else np.nan
    mb = (-B).mean() if len(B) else np.nan
    P2 = np.where(P < 0, 2 * P, P)
    B2 = np.where(B > 0, 2 * B, B)
    mp2 = P2.mean() if len(P) else np.nan
    mb2 = (-B2).mean() if len(B) else np.nan

    def _21(a, b):
        if np.isnan(a):
            return b
        if np.isnan(b):
            return a
        return (2 * a + b) / 3
    return dict(n_plp=len(P), n_blb=len(B), mes_plp=mp, mes_blb=mb, mes21=_21(mp, mb), mes21_x2=_21(mp2, mb2),
                mcc=(tp * tn - fp * fn) / den if den else np.nan, errors=int(fp + fn),
                fp=int(fp), fn=int(fn), determinate=float((pts != 0).mean()) if len(pts) else np.nan,
                plp_path=int(tp), plp_none=int((P == 0).sum()), plp_ben=int(fn),
                blb_path=int(fp), blb_none=int((B == 0).sum()), blb_ben=int(tn))


KEYS = ["mes21", "mes21_x2", "mes_plp", "mes_blb", "mcc", "errors", "determinate"]


def _summaries(D):
    """{model: {pooled metrics + dataset-mean metrics}} for D."""
    out = {}
    for m in MODELS:
        Dm = D[D.model == m]
        pooled = _metrics(Dm.points.to_numpy(), Dm.label.to_numpy())
        per = pd.DataFrame([_metrics(x.points.to_numpy(), x.label.to_numpy())
                            for _, x in Dm.groupby(["gene", "dataset"], sort=False)])
        out[m] = {**{f"pooled_{k}": pooled[k] for k in KEYS},
                  **{f"dsmean_{k}": per[k].mean() for k in KEYS if k != "errors"}}
    return out


def gene_bootstrap(D, n_boot=10000, seed=0):
    genes = np.array(sorted(D.gene.unique()))
    rng = np.random.default_rng(seed)
    # precompute per (model, gene) arrays; pooled metrics on concatenations
    arr = {(m, g): (x.points.to_numpy(), x.label.to_numpy(), [(y.points.to_numpy(), y.label.to_numpy())
                                                              for _, y in x.groupby("dataset")])
           for (m, g), x in D.groupby(["model", "gene"])}
    rows = []
    for _ in range(n_boot):
        draw = rng.choice(genes, len(genes), replace=True)
        rec = {}
        for m in MODELS:
            pts = np.concatenate([arr[(m, g)][0] for g in draw])
            lab = np.concatenate([arr[(m, g)][1] for g in draw])
            pooled = _metrics(pts, lab)
            per = pd.DataFrame([_metrics(p, l) for g in draw for p, l in arr[(m, g)][2]])
            for k in KEYS:
                rec[(m, f"pooled_{k}")] = pooled[k]
                if k != "errors":
                    rec[(m, f"dsmean_{k}")] = per[k].mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def by_gene(D):
    """Per gene (its datasets' common controls pooled): each model's metrics,
    the strata - standard difference, and the gene's leave-one-out effect on
    the overall pooled difference (overall diff - diff without the gene;
    positive = the gene pulls the pooled result toward strata)."""
    def _d(x, k):
        a = _metrics(x[x.model == "strata"].points.to_numpy(), x[x.model == "strata"].label.to_numpy())[k]
        b = _metrics(x[x.model == "standard"].points.to_numpy(), x[x.model == "standard"].label.to_numpy())[k]
        return a, b
    all21 = _d(D, "mes21")
    allerr = _d(D, "errors")
    rows = []
    for g, x in D.groupby("gene"):
        s21, t21 = _d(x, "mes21")
        sp, tp = _d(x, "mes_plp")
        sb, tb = _d(x, "mes_blb")
        se, te = _d(x, "errors")
        rest = D[D.gene != g]
        r21 = _d(rest, "mes21")
        rows.append(dict(gene=g, datasets=", ".join(sorted(x.dataset.unique())),
                         n_plp=int((x.label == 1).sum() // 2), n_blb=int((x.label == 0).sum() // 2),
                         strata_mes21=s21, standard_mes21=t21, d_mes21=s21 - t21,
                         d_mes_plp=sp - tp, d_mes_blb=sb - tb, strata_errors=se, standard_errors=te,
                         d_errors=se - te,
                         loo_effect_mes21=(all21[0] - all21[1]) - (r21[0] - r21[1])))
    return pd.DataFrame(rows).sort_values("loo_effect_mes21", ascending=False)


def main(root, n_boot=10000, tags=None, out_suffix=""):
    root = Path(root)
    D0 = load(root, tags)
    D = paired(D0)
    dropped = (D0[D0.dataset.isin(D.dataset.unique())].groupby(["dataset", "model"]).row.nunique()
               - D.groupby(["dataset", "model"]).row.nunique()).fillna(0)
    print(f"{D.dataset.nunique()} datasets ({D.gene.nunique()} genes) fitted by both models; "
          f"{len(D) // 2} common controls; controls dropped as not common: {int(dropped.sum())}")
    only = sorted(set(D0.dataset) - set(D.dataset))
    print("one model only (not compared):", ", ".join(f"{d} ({D0[D0.dataset == d].model.iat[0]})" for d in only))

    per = pd.DataFrame([dict(dataset=ds, model=m, config=x.config.iat[0], **_metrics(x.points.to_numpy(), x.label.to_numpy()))
                        for (ds, m), x in D.groupby(["dataset", "model"])])
    per.to_csv(root / f"part1_per_dataset{out_suffix}.csv", index=False)
    wide = per.pivot(index="dataset", columns="model", values=["config", "mes21", "errors", "mcc"])
    wide[("d", "mes21")] = wide[("mes21", "strata")] - wide[("mes21", "standard")]
    pd.set_option("display.width", 220)
    print(wide.round(3).sort_values(("d", "mes21")).to_string())

    bg = by_gene(D)
    bg.to_csv(root / f"part1_by_gene{out_suffix}.csv", index=False)
    print()
    print(bg.drop(columns="datasets").round(3).to_string(index=False))

    est = _summaries(D)
    B = gene_bootstrap(D, n_boot)
    rows = []
    for key in [f"pooled_{k}" for k in KEYS] + [f"dsmean_{k}" for k in KEYS if k != "errors"]:
        r = dict(metric=key)
        for m in MODELS:
            lo, hi = np.nanpercentile(B[(m, key)], [2.5, 97.5])
            r.update({m: est[m][key], f"{m}_lo": lo, f"{m}_hi": hi})
        dd = B[("strata", key)] - B[("standard", key)]
        r.update(diff=est["strata"][key] - est["standard"][key], diff_lo=np.nanpercentile(dd, 2.5),
                 diff_hi=np.nanpercentile(dd, 97.5), p_strata_better=float(np.nanmean(
                     dd < 0 if key.endswith("errors") else dd > 0)))
        rows.append(r)
    pooled = pd.DataFrame(rows)
    pooled.to_csv(root / f"part1_pooled{out_suffix}.csv", index=False)
    print()
    print(pooled.round(3).to_string(index=False))

    if "consequence" in D.columns and D.consequence.notna().all():
        D = D.assign(cclass=D.consequence.astype(str) + np.where(D.splice.astype(bool), " (splice)", ""))
        byc = pd.DataFrame([dict(cclass=c, model=m, **_metrics(x.points.to_numpy(), x.label.to_numpy()))
                            for (c, m), x in D.groupby(["cclass", "model"])])
        byc.to_csv(root / f"part1_by_consequence{out_suffix}.csv", index=False)
        print()
        print(byc[["cclass", "model", "n_plp", "n_blb", "mes21", "mes_plp", "mes_blb", "errors", "mcc",
                   "determinate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    # python -m mv_analysis.strata_vs_standard <root> [n_boot] [--tag <model>/<subrun>=<tag> ...]
    # a tag reads bootscheme_oob_<tag>.csv there; outputs get the suffix _<tags>
    a = [x for x in sys.argv[1:] if not x.startswith("--tag")]
    tags = dict(x.split("=", 1)[1].split("=", 1) for x in sys.argv[1:] if x.startswith("--tag="))
    main(a[0], int(a[1]) if len(a) > 1 else 10000, tags or None,
         "".join(f"_{t}" for t in sorted(set(tags.values()))))

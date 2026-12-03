"""Ross's K picks vs K chosen by MES rules, per dataset x model, on the
stage-1 grid (K 3-5, 50 bootstraps, out-of-bag bootscheme_oob.csv).

    python -m mv_analysis.mes_selection <stage-1 root> [picks suffix=ross]

Rules (all on controls, out of bag; metrics as in mv_analysis.strata_vs_standard):
  mes21       highest 2:1 MES (2 P/LP : 1 B/LB, wrong-direction points negative)
  mes21_x2    same with wrong-direction points doubled
  mes21_1se   LABEL-seq's rule: smallest K whose 2:1 MES is within one paired
              SE of the best K's (SE^2 = (4/9) var(dP)/nP + (1/9) var(dB)/nB,
              d = per-control points difference to the best K)
  mes21_x2_1se  the same on the x2 score
  mesavg      highest mean of P/LP and B/LB MES (k_choice's pick_mes_avg)
Ties go to the smaller K. Writes <root>/mes_selection.csv (one row per
dataset x model x K, with the picks) and mes_selection_summary.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mv_analysis.strata_vs_standard import _metrics

RULES = ["mes21", "mes21_x2", "mes21_1se", "mes21_x2_1se", "mesavg"]


def _points_x2(pts, lab):
    pts = pts.astype(float).copy()
    wrong = ((lab == 1) & (pts < 0)) | ((lab == 0) & (pts > 0))
    pts[wrong] *= 2
    return pts


def _paired_se(a, b, lab):
    """SE of the 2:1 MES difference between two configs scored on the same
    controls (a, b: points per control)."""
    d = a - b
    dP, dB = d[lab == 1], -d[lab == 0]
    v = 0.0
    if len(dP) > 1 and len(dB) > 1:
        v = (4 / 9) * dP.var(ddof=1) / len(dP) + (1 / 9) * dB.var(ddof=1) / len(dB)
    elif len(dP) > 1:
        v = dP.var(ddof=1) / len(dP)
    elif len(dB) > 1:
        v = dB.var(ddof=1) / len(dB)
    return float(np.sqrt(v))


def _best(t, col):
    t = t.sort_values([col, "K"], ascending=[False, True], key=lambda s: s.round(6) if s.name == col else s)
    return int(t.K.iloc[0])


def _one_se(t, X, lab, col, x2):
    kb = _best(t, col)
    best = t.set_index("K")[col]
    ok = []
    for k in sorted(t.K):
        a, b = X[k], X[kb]
        if x2:
            a, b = _points_x2(a, lab), _points_x2(b, lab)
        if best[k] >= best[kb] - _paired_se(a, b, lab) - 1e-9:
            ok.append(k)
    return min(ok)


def main(root, suffix="ross"):
    root = Path(root)
    picks = {m: json.load(open(root / f"k_choice_{m}_{suffix}.json")) for m in ("strata", "standard")}
    kt = pd.read_csv(root / "k_choice_table.csv")
    kt["K"] = kt.config.str.extract(r"(\d+)c", expand=False).astype(int)
    coll = kt.set_index(["model", "dataset", "K"])
    rows, picks_rows = [], []
    for f in sorted(root.glob("*/*/tau_0.1/bootscheme_oob.csv")):
        model, sub = f.parent.relative_to(root).parts[:2]
        if model not in picks:
            continue
        D = pd.read_csv(f)
        for ds, x in D.groupby("dataset"):
            # controls scored at every K, same label
            g = x.groupby("row").agg(n=("config", "nunique"), nl=("label", "nunique"))
            keep = g[(g.n == x.config.nunique()) & (g.nl == 1)].index
            x = x[x.row.isin(keep)]
            piv = x.pivot(index="row", columns="config", values="points")
            lab = x.drop_duplicates("row").set_index("row").label.reindex(piv.index).to_numpy()
            X = {int(c.split("c")[0]): piv[c].to_numpy() for c in piv.columns}
            t = []
            for k, pts in sorted(X.items()):
                m = _metrics(pts, lab)
                m2 = _metrics(_points_x2(pts, lab), lab)
                mavg = np.nanmean([m["mes_plp"], m["mes_blb"]])
                c = coll.loc[(model, ds, k)] if (model, ds, k) in coll.index else None
                t.append(dict(model=model, subrun=sub, dataset=ds, K=k, n_controls=len(pts),
                              mes21=m["mes21"], mes21_x2=m2["mes21"], mes_plp=m["mes_plp"], mes_blb=m["mes_blb"],
                              mesavg=mavg, errors=m["errors"], fp=m["fp"], fn=m["fn"], mcc=m["mcc"],
                              determinate=m["determinate"],
                              collapse=None if c is None else float(c["collapse"]),
                              eligible=None if c is None else bool(c["eligible"])))
            t = pd.DataFrame(t)
            pk = dict(model=model, subrun=sub, dataset=ds,
                      ross=(picks[model].get(ds) or [None])[0],
                      mes21=_best(t, "mes21"), mes21_x2=_best(t, "mes21_x2"),
                      mes21_1se=_one_se(t, X, lab, "mes21", False),
                      mes21_x2_1se=_one_se(t, X, lab, "mes21_x2", True),
                      mesavg=_best(t, "mesavg"))
            for r in ["ross"] + RULES:
                t[f"pick_{r}"] = t.K == pk[r]
            rows.append(t)
            picks_rows.append(pk)
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(root / "mes_selection.csv", index=False)
    Pk = pd.DataFrame(picks_rows)
    # value of each rule's pick vs Ross's, on the same controls
    val = T.set_index(["model", "dataset", "K"])
    for r in RULES:
        for col in ("mes21", "errors"):
            Pk[f"{r}_d_{col}"] = [val.loc[(p["model"], p["dataset"], p[r]), col]
                                  - val.loc[(p["model"], p["dataset"], int(p["ross"])), col]
                                  if pd.notna(p["ross"]) else np.nan for _, p in Pk.iterrows()]
    Pk.to_csv(root / "mes_selection_picks.csv", index=False)
    has = Pk[Pk.ross.notna()]
    summ = pd.DataFrame([dict(rule=r, n=len(has), agree=int((has[r] == has.ross).sum()),
                              rule_smaller=int((has[r] < has.ross).sum()), rule_larger=int((has[r] > has.ross).sum()),
                              mean_d_mes21=has[f"{r}_d_mes21"].mean(), sum_d_errors=int(has[f"{r}_d_errors"].sum()))
                         for r in RULES])
    summ.to_csv(root / "mes_selection_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print()
    print(Pk[["model", "dataset", "ross"] + RULES].to_string(index=False))


def _points_xw(pts, lab, w):
    pts = pts.astype(float).copy()
    wrong = ((lab == 1) & (pts < 0)) | ((lab == 0) & (pts > 0))
    pts[wrong] *= w
    return pts


def sweep(root, weights=(1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 50), suffix="ross"):
    """Error weight w: wrong-direction points multiplied by w before the 2:1
    MES. For each w, the highest-score K and the 1-SE K per dataset x model,
    and their agreement with Ross's picks, total errors and 2:1 MES (w = 1)
    against his. -> <root>/mes_selection_sweep.csv (+ _picks.csv)."""
    root = Path(root)
    picks = {m: json.load(open(root / f"k_choice_{m}_{suffix}.json")) for m in ("strata", "standard")}
    data = []  # (model, dataset, {K: points}, labels)
    for f in sorted(root.glob("*/*/tau_0.1/bootscheme_oob.csv")):
        model = f.parent.relative_to(root).parts[0]
        if model not in picks:
            continue
        D = pd.read_csv(f)
        for ds, x in D.groupby("dataset"):
            g = x.groupby("row").agg(n=("config", "nunique"), nl=("label", "nunique"))
            x = x[x.row.isin(g[(g.n == x.config.nunique()) & (g.nl == 1)].index)]
            piv = x.pivot(index="row", columns="config", values="points")
            lab = x.drop_duplicates("row").set_index("row").label.reindex(piv.index).to_numpy()
            data.append((model, ds, {int(c.split("c")[0]): piv[c].to_numpy() for c in piv.columns}, lab))
    rows, prow = [], []
    for w in weights:
        agg = {r: dict(agree=0, smaller=0, larger=0, d_err=0, d_mes=[]) for r in ("best", "1se")}
        for model, ds, X, lab in data:
            kr = (picks[model].get(ds) or [None])[0]
            sc = {k: _metrics(_points_xw(p, lab, w), lab)["mes21"] for k, p in X.items()}
            raw = {k: _metrics(p, lab) for k, p in X.items()}
            kb = sorted(sc, key=lambda k: (-round(sc[k], 6), k))[0]
            ok = [k for k in sorted(X) if sc[k] >= sc[kb] - _paired_se(_points_xw(X[k], lab, w), _points_xw(X[kb], lab, w), lab) - 1e-9]
            ch = {"best": kb, "1se": min(ok)}
            prow.append(dict(w=w, model=model, dataset=ds, ross=kr, best=kb, one_se=min(ok)))
            if kr is None:
                continue
            for r, k in ch.items():
                a = agg[r]
                a["agree"] += k == kr
                a["smaller"] += k < kr
                a["larger"] += k > kr
                a["d_err"] += raw[k]["errors"] - raw[kr]["errors"]
                a["d_mes"].append(raw[k]["mes21"] - raw[kr]["mes21"])
        for r, a in agg.items():
            rows.append(dict(w=w, rule=r, agree=a["agree"], smaller=a["smaller"], larger=a["larger"],
                             d_errors=a["d_err"], mean_d_mes21=float(np.mean(a["d_mes"]))))
    S = pd.DataFrame(rows)
    S.to_csv(root / "mes_selection_sweep.csv", index=False)
    pd.DataFrame(prow).to_csv(root / "mes_selection_sweep_picks.csv", index=False)
    print(S.round(3).to_string(index=False))
    return S


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        sweep(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ross")

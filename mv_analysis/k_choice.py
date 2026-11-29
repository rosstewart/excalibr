"""Stage-1 K choice for the v2 production runs (both models), with a check that
leaves out a K whose components collapsed.

Input: a production bundle root (hpc/build_v2_bundles.py production) with
<root>/<model>/<gene set>/tau_0.1/ aggregated (bootstrap_results.json.gz) and
scored out of bag at every K (python -m mv_analysis.bootscheme_compare all <root>).

    python -m mv_analysis.k_choice <root> [--max-collapse 0.25]

A fit is "collapsed" when one of its components is
  * empty: under 1% weight in every one of the P/LP, B/LB and population
    composites (for strata: the pooled composition of the stratum weights), or
  * a spike: on some readout its SD (skew part included) is under 1% of the
    median SD of the other components on that readout -- a component sitting on
    tied values (e.g. KCNH2 surface expression at 0). A 5% cutoff also caught
    legitimately tight components: on the stage-1 SQUAREM run it moved 12
    choices and added 20 errors (standard) without removing degenerate fits.
A K is eligible when at most --max-collapse of its bootstraps are collapsed.
If no K is eligible, the K(s) within 0.10 of the dataset's lowest collapse
share stay eligible and the dataset is flagged (all_k_collapse). Among eligible
K: highest out-of-bag MCC, then more determinate, then fewer errors, then
smaller K (the production rule of config.select_canonical_mv_rows, applied out
of bag); where MCC is undefined at some K, highest accuracy of the determinate calls, then more determinate. FIXED_MV_CONFIGS (TP53 functional = 4c) overrides.

Writes to <root>:
  k_choice_collapse.csv   one row per fit (model, dataset, seed, K): signals
  k_choice_table.csv      one row per model x dataset x K: OOB metrics,
                          collapse shares, eligible, chosen, mcc_only (the
                          choice without the collapse check)
  k_choice_<model>.json   components file for stage 2 ({dataset: [K]}), for
                          hpc/prepare.py --components-file
This is a suggestion for the user's per-dataset review, not applied automatically.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

EMPTY_W = 0.01
SPIKE_REL_SD = 0.01
ALL_COLLAPSE_SLACK = 0.10


def _component_sds(params):
    """K x D marginal SDs of the fitted components (Sigma diagonal + Delta^2)."""
    out = []
    for p in params:
        mu = np.asarray(p[0], float)
        de = np.asarray(p[1], float).reshape(len(mu), -1)
        S = np.asarray(p[2], float)
        out.append(np.sqrt(np.maximum(np.diag(S) + (de ** 2).sum(1), 0)))
    return np.array(out)


def collapse_signals(fit, M=None):
    """(n empty, n spike, smallest role weight, smallest relative SD) of one fit.
    M: strata composition (roles x strata counts), None for the standard model
    (rows are already the P/LP, B/LB, population, synonymous samples)."""
    W = np.asarray(fit["weights"], float)
    if M is not None:
        W = (M @ W) / M.sum(1, keepdims=True)
    role_w = W[:3].max(0)
    sd = _component_sds(fit["component_params"])
    rel = np.empty(len(sd))
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(len(sd)):
            rel[k] = np.nanmin(sd[k] / np.median(np.delete(sd, k, 0), 0))
    return int((role_w < EMPTY_W).sum()), int((rel < SPIKE_REL_SD).sum()), float(role_w.min()), float(np.nanmin(rel))


def _conditions(root):
    return sorted(p.parent for p in Path(root).glob("*/*/tau_0.1/bootstrap_results.json.gz"))


def collapse_table(root):
    rows = []
    for cond in _conditions(root):
        model, gs = cond.parent.parent.name, cond.parent.name
        with gzip.open(cond / "bootstrap_results.json.gz", "rt") as f:
            res = json.load(f)
        for ds, boots in res.items():
            lay = cond / "strata" / f"{ds}.json"
            M = np.array(json.load(open(lay))["compositions"]["pooled"], float) if lay.exists() else None
            for seed, cfgs in boots.items():
                for cfg, r in cfgs.items():
                    ne, ns, w, rel = collapse_signals(r["fit"], M)
                    rows.append(dict(model=model, gene_set=gs, dataset=ds, seed=int(seed), config=cfg,
                                     n_empty=ne, n_spike=ns, min_role_weight=w, min_rel_sd=rel))
    return pd.DataFrame(rows)


def _mcc(d):
    tp = ((d.points > 0) & (d.label == 1)).sum(); tn = ((d.points < 0) & (d.label == 0)).sum()
    fp = ((d.points > 0) & (d.label == 0)).sum(); fn = ((d.points < 0) & (d.label == 1)).sum()
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return pd.Series(dict(n_controls=len(d), mcc=(tp * tn - fp * fn) / den if den else np.nan,
                          determinate=(d.points != 0).mean(), errors=int(fp + fn),
                          accuracy=(tp + tn) / max(tp + tn + fp + fn, 1)))


def oob_table(root):
    frames = []
    for cond in _conditions(root):
        f = cond / "bootscheme_oob.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing: run python -m mv_analysis.bootscheme_compare all {root}")
        d = pd.read_csv(f)
        d["model"] = cond.parent.parent.name
        frames.append(d)
    D = pd.concat(frames, ignore_index=True)
    return D.groupby(["model", "gene_set", "dataset", "config"]).apply(_mcc).reset_index()


def _pick(t):
    t = t.assign(_k=t.config.str.extract(r"(\d+)c", expand=False).astype(int))
    if t.mcc.isna().any():
        # MCC undefined at some K (an empty confusion row/column, e.g. ASPA:
        # 6 B/LB controls, none called benign): rank by accuracy of the
        # determinate calls ((TP+TN)/(TP+TN+FP+FN)), then determinate.
        t = t.sort_values(["accuracy", "determinate", "_k"], ascending=[False, False, True])
        return t.config.iloc[0]
    t = t.sort_values(["mcc", "determinate", "errors", "_k"], ascending=[False, False, True, True])
    return t.config.iloc[0]


def choose(root, max_collapse=0.25):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mv_analysis.bootscheme_compare import _ds_parse
    from mv_analysis.config import fixed_mv_config
    root = Path(root)
    C = collapse_table(root)
    C.to_csv(root / "k_choice_collapse.csv", index=False)
    C["collapsed"] = (C.n_empty > 0) | (C.n_spike > 0)
    S = C.groupby(["model", "gene_set", "dataset", "config"]).agg(
        n_boot=("seed", "nunique"), collapse=("collapsed", "mean"),
        empty=("n_empty", lambda x: (x > 0).mean()), spike=("n_spike", lambda x: (x > 0).mean())).reset_index()
    T = oob_table(root).merge(S, on=["model", "gene_set", "dataset", "config"], how="outer")
    out = []
    for (model, ds), t in T.groupby(["model", "dataset"]):
        t = t.copy()
        gene, gs, _ = _ds_parse(ds)
        el = t.collapse <= max_collapse
        flag = not el.any()
        if flag:
            el = t.collapse <= t.collapse.min() + ALL_COLLAPSE_SLACK
        t["eligible"], t["all_k_collapse"] = el.to_numpy(), flag
        fixed = fixed_mv_config(gene, gs)
        chosen = fixed if fixed in set(t.config) else _pick(t[el & t.errors.notna()] if (el & t.errors.notna()).any() else t)
        t["chosen"] = t.config == chosen
        t["mcc_only"] = t.config == (fixed if fixed in set(t.config) else _pick(t[t.errors.notna()] if t.errors.notna().any() else t))
        t["fixed"] = fixed is not None
        out.append(t)
    T = pd.concat(out, ignore_index=True).sort_values(["model", "gene_set", "dataset", "config"])
    T.to_csv(root / "k_choice_table.csv", index=False)
    for model, t in T[T.chosen].groupby("model"):
        comp = {ds: [int(c.split("c")[0])] for ds, c in zip(t.dataset, t.config)}
        with open(root / f"k_choice_{model}.json", "w") as f:
            json.dump(comp, f, indent=1, sort_keys=True)
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--max-collapse", type=float, default=0.25)
    a = ap.parse_args()
    T = choose(a.root, a.max_collapse)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["model", "dataset", "config", "n_controls", "mcc", "determinate", "errors", "collapse", "eligible",
            "chosen", "mcc_only", "all_k_collapse"]
    print(T[cols].round(3).to_string(index=False))
    ch = T[T.chosen]
    print("\nchosen K per model:\n", ch.groupby("model").config.value_counts().unstack(fill_value=0).to_string())
    print("\nchanged by the collapse check:", int((T.chosen != T.mcc_only).sum() // 2))
    print("flagged (every K collapses):", sorted(set(T.loc[T.all_k_collapse, "model"] + ":" + T.loc[T.all_k_collapse, "dataset"])))

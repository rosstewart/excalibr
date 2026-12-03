"""Strata vs standard separate-sample refits, per dataset, on out-of-bag controls.

Joins the metrics.py points tables of the strata fits (<fit_dir>/metrics/points_<config>_...pkl) and of the standard
refits (points_std_...pkl, metrics.py --std) on the same rows, and scores each strategy per dataset and control set
with mv_analysis.strata_vs_standard._metrics (MES 2:1 = (2 MES_P/LP + MES_B/LB) / 3, wrong-direction points
negative; MCC at the strategy's own operating point; errors; determinate rate). Each strategy is compared with the
reference (default std:pool = production ExCALIBR) by the paired SE of the MES 2:1 difference
(mv_analysis.mes_selection._paired_se).

    python -m csq_analysis.compare <fit_dir> --config S1_m5_R20 --mapping tavtigian --tag oob_complete_20261202

Writes <fit_dir>/metrics/compare_<config>_<mapping>_<tag>.csv (dataset x controls x strategy) and
compare_<config>_<mapping>_<tag>_summary.csv (pooled over datasets and dataset means, per controls x strategy).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mv_analysis.mes_selection import _paired_se
from mv_analysis.strata_vs_standard import _metrics

KEY = ["dataset", "variant_id", "csq", "plp", "blb", "vus"]
STRATA = ("pool", "routed", "mis:mis_Ball", "mis:mis", "routed|flag")
STD = ("pool", "mis:std_mis", "mis:std_misctl", "mis:std_misctl_bref")
SETS = {"all": lambda t: t.plp | t.blb, "missense": lambda t: (t.plp | t.blb) & t.csq.eq("missense"),
        "non-missense": lambda t: (t.plp | t.blb) & t.csq.ne("missense")}


def load(fit_dir, config, mapping, tag, min_n=3):
    m = Path(fit_dir) / "metrics"
    s = pd.read_pickle(m / f"points_{config}_{mapping}_min{min_n}_{tag}.pkl")
    d = pd.read_pickle(m / f"points_std_{mapping}_min{min_n}_{tag}.pkl")
    s = s[KEY + [c for c in STRATA if c in s]].rename(columns={c: f"strata:{c}" for c in STRATA})
    d = d[KEY + [c for c in STD if c in d]].rename(columns={c: f"std:{c}" for c in STD})
    t = s.merge(d, on=KEY, how="inner", validate="one_to_one")
    lost = sorted(set(s.dataset) ^ set(d.dataset))
    return t, lost


def per_dataset(t, ref="std:pool"):
    strats = [c for c in t.columns if c.startswith(("strata:", "std:"))]
    rows = []
    for ds, g in t.groupby("dataset", sort=True):
        for sname, f in SETS.items():
            sub = g[f(g)]
            if sub.empty:
                continue
            lab = sub.plp.to_numpy().astype(int)
            r = sub[ref].to_numpy(float)
            mr = _metrics(r, lab)
            for s in strats:
                x = sub[s].to_numpy(float)
                m = _metrics(x, lab)
                rows.append(dict(dataset=ds, controls=sname, strategy=s, **m,
                                 d_mes21=m["mes21"] - mr["mes21"], se_d_mes21=_paired_se(x, r, lab),
                                 d_errors=m["errors"] - mr["errors"], n_changed=int((x != r).sum())))
    return pd.DataFrame(rows)


def summary(t, per, ref="std:pool"):
    out = []
    for sname, f in SETS.items():
        sub = t[f(t)]
        lab = sub.plp.to_numpy().astype(int)
        mr = _metrics(sub[ref].to_numpy(float), lab)
        for s in per.strategy.unique():
            m = _metrics(sub[s].to_numpy(float), lab)
            p = per[(per.controls == sname) & (per.strategy == s)]
            z = p.d_mes21 / p.se_d_mes21.replace(0, np.nan)
            out.append(dict(controls=sname, strategy=s, n_datasets=len(p), **{f"pooled_{k}": v for k, v in m.items()},
                            pooled_d_mes21=m["mes21"] - mr["mes21"],
                            mean_mes21=p.mes21.mean(), mean_d_mes21=p.d_mes21.mean(), median_d_mes21=p.d_mes21.median(),
                            n_better=int((p.d_mes21 > 1e-9).sum()), n_worse=int((p.d_mes21 < -1e-9).sum()),
                            n_better_1se=int((z > 1).sum()), n_worse_1se=int((z < -1).sum()),
                            sum_d_errors=int(p.d_errors.sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--config", default="S1_m5_R20")
    ap.add_argument("--mapping", default="tavtigian")
    ap.add_argument("--tag", default="oob_complete_20261202")
    ap.add_argument("--min", type=int, default=3)
    ap.add_argument("--ref", default="std:pool")
    a = ap.parse_args()
    t, lost = load(a.fit_dir, a.config, a.mapping, a.tag, a.min)
    if lost:
        print(f"datasets in only one of the two tables (dropped): {lost}")
    per = per_dataset(t, a.ref)
    summ = summary(t, per, a.ref)
    base = Path(a.fit_dir) / "metrics" / f"compare_{a.config}_{a.mapping}_{a.tag}"
    per.to_csv(f"{base}.csv", index=False)
    summ.to_csv(f"{base}_summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["controls", "strategy", "n_datasets", "pooled_mes21", "pooled_d_mes21", "pooled_mcc", "pooled_errors",
            "pooled_determinate", "mean_d_mes21", "n_better", "n_worse", "n_better_1se", "n_worse_1se"]
    print(summ[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Analysis of simulation SL (selection noise in B/LB missense labels vs a real population shift; bundle
sim_sel_20261211). Same arms and comparisons as the SR part of csq_analysis.sim_all_analysis: A = B/LB missense
(mis@pool), B = all B/LB, C = average of all B/LB and synonymous (default), D = synonymous, Call / Dall = synonymous of
any label, pooled; every option paired within replicate against C. Rules: A when n B/LB missense >= t and the tilt
share >= s, else C.

sl_mech "sel": only the labelled B/LB missense are shifted (by -shift; > 0 more abnormal), so the true LR is the
unshifted one; "pop": the whole benign missense population is shifted, truth included (as SR). Shift 0 is one shared
cell and is reported under both mechanisms.

Per-variant LR metrics (analysis_lr/per_run.pkl.gz, from csq_analysis.sim_lr_score on the variants tar) are used when
present; otherwise results-level metrics only.

    python -m csq_analysis.sl_analysis [--dir DIR]      -> <DIR>/analysis/sl_options.csv, sl_rules.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from csq_analysis import sim_all_analysis as SA

D = Path("/data/ross/assay_calibration/consequence_paper/sim_sel_20261211")


def _both(r):
    """Shift-0 runs duplicated under both mechanisms."""
    z = r[r.sl_shift.eq(0)]
    return pd.concat([r[r.sl_shift.ne(0)], z.assign(sl_mech="sel"), z.assign(sl_mech="pop")], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(D))
    a = ap.parse_args()
    d = Path(a.dir)
    r, lr = SA.load(".", d)
    r = _both(r)
    opts = [v for k, v in SA.BREF.items() if k != "C"]
    t = SA.paired(r, lr, ["sl_mech", "assay", "sl_shift", "sl_nblb"], opts, SA.BREF["C"])
    t["option_code"] = t.option.map({v: k for k, v in SA.BREF.items()})
    t2 = SA.paired(r, lr, ["sl_mech", "sl_shift", "sl_nblb"], opts, SA.BREF["C"])
    t2["option_code"] = t2.option.map({v: k for k, v in SA.BREF.items()})
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    pd.concat([t.assign(by="mech x assay x shift x n"), t2.assign(by="mech x shift x n", assay="all")],
              ignore_index=True).to_csv(out / "sl_options.csv", index=False)
    rules = pd.concat([SA.bref_rules(r, lr, ["sl_mech", "sl_shift"]).assign(by="mech x shift"),
                       SA.bref_rules(r, lr, ["sl_mech", "assay", "sl_shift"]).assign(by="mech x assay x shift"),
                       SA.bref_rules(r, lr, ["sl_mech"]).assign(by="mech")], ignore_index=True)
    rules.to_csv(out / "sl_rules.csv", index=False)
    print(f"{len(r)} runs (shift 0 counted under both mechanisms); per-variant LR {'yes' if lr is not None else 'no'}")
    return t, t2, rules


if __name__ == "__main__":
    main()

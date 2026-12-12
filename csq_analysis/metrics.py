"""Control and VUS metrics for consequence-routed scoring of the paper arms (pilot: in-bag points).

A strategy maps each consequence class to an arm, with a default arm for every other class:
    pool          every variant from the pooled arm (strata ExCALIBR-equivalent)
    routed        missense -> mis_Ball, PTV -> ptv_fix10, synonymous/splice/intronic -> their arms, else pool
    mis:<arm>     missense -> <arm>, else pool        (one per missense benign-reference / prior variant)
    ptv:<arm>     PTV -> <arm>, else pool              (one per PTV prior variant)
    <name>|flag   the same, but only in datasets flagged by csq_analysis.criteria (pooled elsewhere). --gate any
                  (default): flag = |d_gamma| > --dg or tv_D > --tv, for every consequence; --gate signed: missense is
                  routed only when d_gamma < -dg (missense detected less often), PTV only when d_gamma > dg (PTVs
                  detected less often), other consequences by the --gate any flag (simulation, 2026-11-28)
A consequence arm is used only where its calibration succeeded and the dataset has >= min_n P/LP of that
consequence; otherwise the strategy's default arm scores the variant. Counts are per measurement. Flag-gated
strategies need <fit_dir>/criteria/<criteria label>.csv (--criteria, default the --config label).

    python -m csq_analysis.metrics <fit_dir> --config S1_m5_R20 --mapping lp_anchored [--min 3] [--oob]

--std <calib_dir> scores the separate-sample standard refits instead (--oob: run_igvf_batch --oob points by variant_id), on the same rows: calib_dir holds
run_igvf_batch outputs <arm>_<mapping>/<dataset>/ for arm in std_pool / std_mis / std_misctl, and the strategies are
pool (std_pool everywhere), mis:std_mis and mis:std_misctl (missense -> that refit, else std_pool).
    python -m csq_analysis.metrics <fit_dir> --std <calib_dir> --mapping lp_anchored
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from csq_analysis import strata_uni as U

# paper decisions (2026-11-27): main missense arm = mis_Ball (production benign reference, gnomAD missense prior),
# PTV prior fixed at 0.1 (ptv_fix10)
ROUTED = {"missense": "mis_Ball", "PTV": "ptv_fix10", "synonymous": "syn", "splice": "splice",
          "intronic": "intronic"}


GATED = ("routed", "mis:mis", "mis:mis_Ball", "mis:mis_Bmis_syn", "ptv:ptv_fix10")
DG_FLAG, TV_FLAG = 0.1, 0.2   # csq_analysis.criteria defaults


def strategies(gated=True):
    s = {"pool": {}, "routed": dict(ROUTED)}
    for a in U.ARMS:
        if a.startswith("mis"):
            s[f"mis:{a}"] = {"missense": a}
        if a.startswith("ptv"):
            s[f"ptv:{a}"] = {"PTV": a}
    if gated:
        s.update({f"{k}|flag": s[k] for k in GATED})
    return s


def load_flags(fit_dir, label, rule="any", dg=DG_FLAG, tv=TV_FLAG):
    """{dataset: {consequence: routed?, "any": flag}} from csq_analysis.criteria output, or None if it has not been
    run. Untestable criteria (NaN) never flag."""
    from pathlib import Path
    f = Path(fit_dir) / "criteria" / f"{label}.csv"
    if not f.exists():
        return None
    c = pd.read_csv(f)
    c = c[c.status.eq("ok")]
    d, t = c.d_gamma_med, c.tv_D_med
    flag = (d.abs() > dg).fillna(False) | ((t > tv).fillna(False) if np.isfinite(tv) else False)
    out = {}
    for ds, f_any, di in zip(c.dataset, flag, d):
        g = {"any": bool(f_any)}
        if rule == "signed":
            g.update(missense=bool(np.isfinite(di) and di < -dg), PTV=bool(np.isfinite(di) and di > dg))
        out[ds] = g
    return out


def _gated(gate, ds, csq):
    g = (gate or {}).get(ds)
    if g is None:
        return False
    if isinstance(g, (bool, np.bool_)):
        return bool(g)
    return g.get(csq, g["any"])


STD_STRATS = {"pool": {}, "mis:std_mis": {"missense": "std_mis"}, "mis:std_misctl": {"missense": "std_misctl"},
              "mis:std_misctl_bref": {"missense": "std_misctl_bref"}}   # bref: --force-benign-reference (B/LB missense only)


def std_loader(calib_dir, mapping, oob=False):
    """loader(arm, ds) for points() on run_igvf_batch outputs; arm "pool" is std_pool (the final run: production
    ExCALIBR fits recalibrated, = the ExCALIBR paper). Picks the dataset's configured K / benign method file (not the
    first glob match). oob: adds "oob_by_id" {variant_id: oob_points} from the run's *_variants.csv (run_igvf_batch
    --oob)."""
    import json
    from pathlib import Path
    from csq_analysis import config as C

    def load(arm, ds):
        d = Path(calib_dir) / f"{'std_pool' if arm == 'pool' else arm}_{mapping}" / ds
        if not d.exists():
            return None
        f = sorted(d.glob("*_calibration.json"))
        K, bm = C.dataset_k(ds, production=True)      # production / standard-refit files keep production K
        pref = [x for x in f if x.name == f"{ds}_{K}c_{bm}_calibration.json"]
        f = pref or f
        if not f:
            return None
        c = json.loads(f[0].read_text())
        ok = any(c.get("point_ranges", {}).values())
        c = dict(c, status="ok" if ok else "empty")   # empty: calibrated, but no score earns evidence
        if oob:
            v = Path(str(f[0]).replace("_calibration.json", "_variants.csv"))
            if v.exists():
                t = pd.read_csv(v, usecols=["variant_id", "oob_points"]).dropna()
                c["oob_by_id"] = dict(zip(t.variant_id, t.oob_points.astype(int)))
        return c
    return load


def _ranges(cal):
    if not cal or cal.get("status") != "ok":
        return None
    return {int(k): [(float(a), float(b)) for a, b in v] for k, v in cal["point_ranges"].items() if v}


def points(fit_dir, cfgname, mapping, rows, min_n=3, strats=None, oob=False, loader=None, gate=None):
    """Long table, one row per scored variant (controls and VUS) of every dataset in rows, with one points column
    per strategy, plus csq / plp / blb / vus / dataset. rows must be the fit dir's rows.pkl (row order within a
    dataset = strata row positions). oob: controls take their out-of-bag points where the arm's calibration has
    them (calibrate --oob), else in-bag; VUS are never fitted, so they always take the full calibration's points.
    loader(arm, ds) -> calibration dict replaces the strata calibration lookup (std_loader).
    gate: {dataset: flagged} for the "<name>|flag" strategies (unflagged or untested datasets stay pooled)."""
    from src.assay_calibration.fit_utils.fit import assign_points
    from csq_analysis.calibrate import load
    strats = strats or strategies()
    arms = sorted({a for m in strats.values() for a in m.values()} | {"pool"})
    out = []
    n_missing_oob = 0
    for ds, r in rows.groupby("dataset", sort=False):
        cals = {a: (loader(a, ds) if loader else load(fit_dir, cfgname, a, mapping, ds)) for a in arms}
        rng = {a: _ranges(c) for a, c in cals.items()}
        if rng["pool"] is None:
            if (cals["pool"] or {}).get("status") != "empty":
                continue
            rng["pool"] = {}   # uncalibratable dataset: every control counted with 0 points
        x = r.score.to_numpy(float)
        pts = {}
        for a, v in rng.items():
            if v is None:
                pts[a] = None
                continue
            p = np.asarray(assign_points(x, v), int)
            if oob:
                o = cals[a].get("oob")
                by_id = cals[a].get("oob_by_id")
                if o is not None:
                    p[np.asarray(o["rows"], int)] = np.asarray(o["points"], int)
                elif by_id is not None:     # standard refits: OOB points keyed by variant_id
                    q = r.variant_id.map(by_id).to_numpy(float)
                    has = np.isfinite(q) & (r.plp | r.blb).to_numpy()
                    p[has] = q[has].astype(int)
                else:
                    n_missing_oob += 1
            pts[a] = p
        keep = ((r.plp ^ r.blb) | r.vus).to_numpy()
        r = r[keep]
        pts = {a: (p[keep] if p is not None else None) for a, p in pts.items()}
        n_plp = r[r.plp].csq.value_counts()
        cols = {}
        for name, route in strats.items():
            p = pts["pool"].copy()
            for csq, a in route.items():
                if name.endswith("|flag") and not _gated(gate, ds, csq):
                    continue
                if pts.get(a) is not None and n_plp.get(csq, 0) >= min_n:
                    sel = (r.csq == csq).to_numpy()
                    p[sel] = pts[a][sel]
            cols[name] = p
        out.append(pd.DataFrame(dict(dataset=ds, variant_id=r.variant_id.to_numpy(), csq=r.csq.to_numpy(), plp=r.plp.to_numpy(), blb=r.blb.to_numpy(),
                                     vus=r.vus.to_numpy(), flagged=_gated(gate, ds, "any"), **cols)))
    if oob and n_missing_oob:
        print(f"warning: {n_missing_oob} (dataset, arm) calibrations without OOB points scored in-bag")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def summarise(t, strats):
    from src.assay_calibration.plot_utils.utils import compute_classification_metrics as M
    rows = []
    sets = {"all": t.plp | t.blb, "missense": (t.plp | t.blb) & t.csq.eq("missense"),
            "PTV": t.plp & t.csq.eq("PTV"), "non-missense": (t.plp | t.blb) & t.csq.ne("missense")}
    vsets = {"all": t.vus, "missense": t.csq.eq("missense"), "PTV": t.csq.eq("PTV"), "non-missense": t.csq.ne("missense")}
    for sname, sel in sets.items():
        sub = t[sel]
        for s in strats:
            v_p, v_b = sub[sub.plp][s], sub[sub.blb][s]
            mat = pd.DataFrame([[int((v_b < 0).sum()), int((v_b == 0).sum()), int((v_b > 0).sum())],
                                [int((v_p < 0).sum()), int((v_p == 0).sum()), int((v_p > 0).sum())]],
                               index=["BLB", "PLP"], columns=["Normal", "IR", "Abnormal"])
            m = M(mat) if mat.values.sum() else {}
            rows.append(dict(controls=sname, strategy=s, n_plp=len(v_p), n_blb=len(v_b), TP=int((v_p > 0).sum()),
                             FN=int((v_p < 0).sum()), FP=int((v_b > 0).sum()), TN=int((v_b < 0).sum()),
                             mcc=m.get("mcc"), dor=m.get("dor_standard"), determinate=m.get("coverage")))
        vus = t[t.vus & vsets[sname]]
        for s in strats:
            rows.append(dict(controls=f"VUS ({sname})", strategy=s, n_vus=len(vus),
                             vus_benign=int((vus[s] < 0).sum()), vus_pathogenic=int((vus[s] > 0).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir")
    ap.add_argument("--config", default="S1_m5")
    ap.add_argument("--mapping", default="lp_anchored")
    ap.add_argument("--min", type=int, default=3)
    ap.add_argument("--oob", action="store_true")
    ap.add_argument("--std", default=None, help="run_igvf_batch output root of the standard refits")
    ap.add_argument("--criteria", default=None, help="criteria label for |flag strategies (default --config)")
    ap.add_argument("--gate", choices=("any", "signed"), default="any", help="flag rule of the |flag strategies")
    ap.add_argument("--dg", type=float, default=DG_FLAG, help="|d_gamma| flag threshold")
    ap.add_argument("--tv", type=float, default=TV_FLAG, help="tv_D flag threshold (inf: d_gamma only)")
    ap.add_argument("--datasets-file", default=None, help="score only these datasets (one per line); adds a "
                    "_<file stem> tag to the outputs")
    a = ap.parse_args()
    from pathlib import Path
    import json
    from csq_analysis.fits import ROWS_FILE
    dss = json.loads((Path(a.fit_dir) / "bundle.json").read_text())["datasets"]
    rows = pd.read_pickle(Path(a.fit_dir) / ROWS_FILE)
    rows = rows[rows.dataset.isin(dss)]
    if a.datasets_file:
        keep = [l.strip() for l in Path(a.datasets_file).read_text().splitlines() if l.strip()]
        rows = rows[rows.dataset.isin(keep)]
    gate = load_flags(a.fit_dir, a.criteria or a.config, a.gate, a.dg, a.tv)
    if a.std:
        st, a.config = dict(STD_STRATS), "std"
        if gate is not None:
            st.update({f"{k}|flag": v for k, v in STD_STRATS.items() if k != "pool"})
        t = points(None, None, a.mapping, rows, a.min, st, oob=a.oob, loader=std_loader(a.std, a.mapping, a.oob),
                   gate=gate)
    else:
        st = strategies(gated=gate is not None)
        if gate is None:
            print(f"no criteria/{a.criteria or a.config}.csv: flag-gated strategies skipped")
        t = points(a.fit_dir, a.config, a.mapping, rows, a.min, st, oob=a.oob, gate=gate)
    s = summarise(t, st)
    out = Path(a.fit_dir) / "metrics"
    out.mkdir(exist_ok=True)
    tag = "oob" if a.oob else "inbag"
    if a.datasets_file:
        tag += "_" + Path(a.datasets_file).stem
    if (a.gate, a.dg, a.tv) != ("any", DG_FLAG, TV_FLAG):
        tag += f"_gate-{a.gate}_dg{a.dg:g}_tv{a.tv:g}"
    s.to_csv(out / f"summary_{a.config}_{a.mapping}_min{a.min}_{tag}.csv", index=False)
    t.to_pickle(out / f"points_{a.config}_{a.mapping}_min{a.min}_{tag}.pkl")
    pd.set_option("display.width", 220)
    print(s[s.controls.isin(["all", "missense"])].to_string(index=False))


if __name__ == "__main__":
    main()

"""All-assayed pilot (strata_assayed_pilot_20261209, 15 datasets x 20 fit configs, B 100 x R 20): does adding the
unlabelled assayed variants to the fit, capping their pull, or adding components change the evidence?

Configs (csq_analysis.fits FIT_CONFIGS): S1_m5_Kp1 / _Kp2 (current fit set, K + 1 / + 2); S1_m5_U (+ unlabelled
assayed rows, uncapped); S1_m5_U<full><lam> (unlabelled capped: their total M-step pull = lam x the full-weight rows'
count; full = c clinical, cg clinical + gnomAD, cgs + synonymous); each also at K + 1 and K + 2.
Baseline: final S1_m5 fits restricted to seeds 0-99 (same budget), calibrations reused from
csq_components_20261210/calib_1j/S1_m5__<arm>.

    noise floor: S1_m5_seeds100 = the final S1_m5 fits on bootstrap seeds 100-199 (scratch noise.py), scored like a
             config, so every change vs the baseline can be read against reseeding alone
    calib    every config x arm (mis, mis_Ball, pool, ptv_fix10) x mapping -> <pilot>/calib/<label>/<arm>/<m>/<ds>.json,
             with the prior and the bootstrap spread of log LR+ over the controls' score range (lr_band)
    score    per dataset x mapping x config x arm: P/LP and B/LB of the arm's consequence with pathogenic / benign
             points, MCC per side at the calibration's own operating point, VUS evidence, changes vs the baseline
    heldout  paired held-out log-likelihood (the same variants, out of bag in every compared fit):
             (a) routing test: unlabelled missense / PTV under the per-consequence fit (Mmis, Mmis_Kp1, Mptv of
                 csq_components_20261210) vs the all-assayed strata fit (S1_m5_U, _Kp1, _Kp2), 'assayed|<c>' stratum;
             (b) K within one layout: val_ll of S1_m5 vs _Kp1 vs _Kp2, and S1_m5_U vs _U_Kp1 vs _U_Kp2 (same rows,
                 same seeds -> same out-of-bag split, checked). Descriptive only.

    python -m csq_analysis.assayed_pilot calib [--datasets a,b] [--workers 4] [--inner 4]
    python -m csq_analysis.assayed_pilot score --tag 20261214
    python -m csq_analysis.assayed_pilot heldout --tag 20261214
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis.csq_components import (FINAL, ASSAYED, MAPPINGS, SEEDS, _final_label, _sub, _load, _compact,
                                         _points, _mcc, _dir)

CC = Path("/data/ross/assay_calibration/consequence_paper/csq_components_20261210")
ARMS = ("mis", "mis_Ball", "pool", "ptv_fix10")
ARM_CSQ = {"mis": "missense", "mis_Ball": "missense", "pool": "missense", "ptv_fix10": "PTV"}
OUT = FINAL / "metrics/recommend"


def labels():
    return json.loads((ASSAYED / "bundle.json").read_text())["groups"][0]["labels"]


def datasets():
    return json.loads((ASSAYED / "bundle.json").read_text())["datasets"]


def _lr_band(res, us):
    """Median over the controls' 5-95% score range of the 5-95% bootstrap width of log LR+."""
    try:
        sr = np.asarray(res["score_range"], float)
        llr = np.asarray(res["log_lr_plus"], float)
        r = us.rows
        x = r.score.to_numpy(float)[(r.plp | r.blb).to_numpy(bool) & np.isfinite(r.score.to_numpy(float))]
        lo, hi = np.percentile(x, [5, 95])
        keep = (sr >= lo) & (sr <= hi)
        q = np.nanpercentile(llr[:, keep], [5, 95], axis=0)
        return float(np.nanmedian(q[1] - q[0]))
    except Exception:
        return None


def calib_one(ds, inner=4):
    from csq_analysis.calibrate import calibrate_arm, production_settings
    from csq_analysis import strata_uni as U
    st = production_settings(ds)
    us_s, _, _, _ = _load(FINAL, _final_label(ds), ds)
    for lab in labels():
        out = ASSAYED / "calib" / lab
        todo = [(a, m) for a in ARMS for m in MAPPINGS if not (out / a / m / f"{ds}.json").exists()]
        if not todo:
            continue
        us, rec, K, _ = _load(ASSAYED, lab, ds)
        lab_rows = us.rows[us.rows.plp | us.rows.blb].variant_id.to_numpy()
        base_rows = us_s.rows[us_s.rows.plp | us_s.rows.blb].variant_id.to_numpy()
        assert set(lab_rows) == set(base_rows), f"{ds}/{lab}: labelled rows differ from the final fit's"
        for arm, m in todo:
            f = out / arm / m / f"{ds}.json"
            try:
                cal, res = calibrate_arm(us, rec, arm, m, dict(_dir(st, ds, arm), K=K), manual_prior=U.arm_options(arm).get("manual_prior"),
                                         n_jobs=inner, return_res=True)
                cal = _compact(cal, res, dict(source=lab, n_seeds=len(rec), K=K, lr_band=_lr_band(res, us)))
            except Exception as e:
                cal = dict(status=f"error: {repr(e)[:300]}")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(cal))
    return ds


def _cal_path(lab, arm, m, ds):
    if lab == "S1_m5":
        return CC / "calib_1j" / f"S1_m5__{arm}" / m / f"{ds}.json"
    return ASSAYED / "calib" / lab / arm / m / f"{ds}.json"


def score(tag):
    from csq_analysis.fits import ROWS_FILE
    rows = pd.read_pickle(ASSAYED / ROWS_FILE)
    recs, var = [], []
    for ds in datasets():
        r = rows[rows.dataset == ds].reset_index(drop=True)
        x = r.score.to_numpy(float)
        for m in MAPPINGS:
            for arm in ARMS:
                csq = ARM_CSQ[arm]
                c = r.csq.eq(csq).to_numpy(bool)
                plp = (r.plp & ~r.blb).to_numpy(bool) & c
                blb = (r.blb & ~r.plp).to_numpy(bool) & c
                vus = (~r.plp & ~r.blb).to_numpy(bool) & c
                base = None
                for lab in ["S1_m5"] + labels() + ["S1_m5_seeds100"]:      # seeds100: the noise floor (reseed only)
                    f = _cal_path(lab, arm, m, ds)
                    if not f.exists():
                        continue
                    cal = json.loads(f.read_text())
                    p = _points(cal, x)
                    if p is None:
                        recs.append(dict(dataset=ds, mapping=m, arm=arm, config=lab, status=cal.get("status")))
                        continue
                    if lab == "S1_m5":
                        base = p
                    tp, fn = int((p[plp] >= 1).sum()), int((p[plp] < 1).sum())
                    fp, tn = int((p[blb] >= 1).sum()), int((p[blb] < 1).sum())
                    btp, bfn = int((p[blb] <= -1).sum()), int((p[blb] > -1).sum())
                    bfp, btn = int((p[plp] <= -1).sum()), int((p[plp] > -1).sum())
                    row = dict(dataset=ds, mapping=m, arm=arm, config=lab, status="ok", csq=csq, prior=cal.get("prior"),
                               K=cal.get("K"), lr_band=cal.get("lr_band"), n_plp=int(plp.sum()), n_blb=int(blb.sum()),
                               n_vus=int(vus.sum()), plp_path=tp, plp_benign=bfp, blb_path=fp, blb_benign=btp,
                               mcc_path=_mcc(tp, fn, fp, tn), mcc_benign=_mcc(btp, bfn, bfp, btn),
                               vus_path=int((p[vus] >= 1).sum()), vus_benign=int((p[vus] <= -1).sum()),
                               pts_plp=float(np.nansum(p[plp])), pts_vus_path=float(np.nansum(np.clip(p[vus], 0, None))),
                               pts_vus_benign=float(np.nansum(np.clip(p[vus], None, 0))))
                    if base is not None and lab != "S1_m5":
                        d = p - base
                        row.update(vus_changed=int((d[vus] != 0).sum()), vus_up=int((d[vus] > 0).sum()),
                                   vus_down=int((d[vus] < 0).sum()), ctl_changed=int((d[plp | blb] != 0).sum()))
                    recs.append(row)
                    v = pd.DataFrame(dict(dataset=ds, mapping=m, arm=arm, config=lab,
                                          variant_id=r.variant_id[plp | blb | vus].to_numpy(),
                                          points=p[plp | blb | vus].astype(np.float32)))
                    var.append(v)
    by = pd.DataFrame(recs)
    by.to_csv(OUT / f"assayed_pilot_by_dataset_{tag}.csv", index=False)
    pd.concat(var, ignore_index=True).to_pickle(OUT / f"assayed_pilot_variants_{tag}.pkl")
    return by


def _oob(fit_dir, lab, ds, stratum):
    """{seed: (variant ids out of bag in `stratum`, scores)}, plus the per-seed mixture of that stratum."""
    from csq_analysis.fits import load_fits, layout, FIT_CONFIGS, config_of, fit_k
    records, _ = load_fits(fit_dir, lab, ds)
    us, _ = layout(fit_dir, ds, FIT_CONFIGS[config_of(lab)])
    names = list(us.names)
    if stratum not in names:
        return None
    j = names.index(stratum)
    fit_rows = np.flatnonzero(us.fitted)
    vid = us.rows.variant_id.to_numpy()[fit_rows]
    x = us.rows.score.to_numpy(float)[fit_rows]
    in_st = np.asarray(us.onehot)[:, j].astype(bool)
    K = fit_k(ds, config_of(lab))
    out = {}
    for s, rec in _sub(records).items():
        rr = (rec or {}).get(f"{K}c") or {}
        if "fit" not in rr:
            continue
        val = np.asarray(rr.get("val_variant_indices") or [], int)
        val = val[in_st[val]]
        out[int(s)] = dict(ids=dict(zip(vid[val], x[val])), params=rr["fit"]["component_params"],
                           w=np.asarray(rr["fit"]["weights"], float)[j])
    return out


def _mix_ll(x, params, w):
    import scipy.stats as sps
    d = np.zeros(len(x))
    for k, p in enumerate(params):
        a, loc, scale = (p if len(p) == 3 else (0.0, p[0], p[1]))
        d += w[k] * sps.skewnorm.pdf(x, a, loc, scale)
    return np.log(np.clip(d, 1e-300, None))


ROUTE = {"missense": ([(CC, "Mmis_R20"), (CC, "Mmis_Kp1_R20")],
                      [(ASSAYED, "S1_m5_U_R20"), (ASSAYED, "S1_m5_U_Kp1_R20"), (ASSAYED, "S1_m5_U_Kp2_R20")]),
         "PTV": ([(CC, "Mptv_R20")],
                 [(ASSAYED, "S1_m5_U_R20"), (ASSAYED, "S1_m5_U_Kp1_R20"), (ASSAYED, "S1_m5_U_Kp2_R20")])}
KSETS = {"labelled only": [(FINAL, None), (ASSAYED, "S1_m5_Kp1_R20"), (ASSAYED, "S1_m5_Kp2_R20")],
         "with unlabelled": [(ASSAYED, "S1_m5_U_R20"), (ASSAYED, "S1_m5_U_Kp1_R20"), (ASSAYED, "S1_m5_U_Kp2_R20")]}


def heldout_one(ds):
    from csq_analysis.fits import load_fits, config_of, fit_k
    route, kll = [], []
    for csq, (own, pooled) in ROUTE.items():
        fits = {}
        for d, lab in own + pooled:
            try:
                o = _oob(d, lab, ds, f"assayed|{csq}")
            except FileNotFoundError:
                o = None
            if o:
                fits[lab] = o
        if not any(l for _, l in own if l in fits) or not any(l for _, l in pooled if l in fits):
            continue
        seeds = sorted(set.intersection(*[set(v) for v in fits.values()]))
        for s in seeds:
            common = set.intersection(*[set(fits[l][s]["ids"]) for l in fits])
            if len(common) < 5:
                continue
            ids = sorted(common)
            x = np.array([fits[next(iter(fits))][s]["ids"][i] for i in ids])
            row = dict(dataset=ds, csq=csq, seed=s, n_rows=len(ids))
            for l, f in fits.items():
                row[l] = float(np.mean(_mix_ll(x, f[s]["params"], f[s]["w"])))
            route.append(row)
    for name, members in KSETS.items():
        vals = {}
        for d, lab in members:
            lab = lab or _final_label(ds)
            try:
                rec, _ = load_fits(d, lab, ds)
            except FileNotFoundError:
                continue
            K = fit_k(ds, config_of(lab))
            vals[lab] = {int(s): (r[f"{K}c"]["val_ll"], tuple(r[f"{K}c"].get("val_variant_indices") or []), K)
                         for s, r in _sub(rec).items() if r and f"{K}c" in r and "val_ll" in r[f"{K}c"]}
        if len(vals) < 2:
            continue
        for s in sorted(set.intersection(*[set(v) for v in vals.values()])):
            vi = {v[s][1] for v in vals.values()}
            row = dict(dataset=ds, layout=name, seed=s, same_split=len(vi) == 1)
            for lab, v in vals.items():
                kp = "Kp2" if "_Kp2" in lab else ("Kp1" if "_Kp1" in lab else "K")
                row[f"ll_{kp}"] = v[s][0]
                row[f"nK_{kp}"] = v[s][2]
            kll.append(row)
    return route, kll


def heldout(tag, workers=4):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=workers, verbose=5)(delayed(heldout_one)(ds) for ds in datasets())
    route = pd.DataFrame([r for a, _ in res for r in a])
    kll = pd.DataFrame([r for _, b in res for r in b])
    route.to_csv(OUT / f"assayed_pilot_route_ll_{tag}.csv", index=False)
    kll.to_csv(OUT / f"assayed_pilot_k_ll_{tag}.csv", index=False)
    return route, kll


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib")
    c.add_argument("--datasets", default=None)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--inner", type=int, default=4)
    for n in ("score", "heldout"):
        s = sub.add_parser(n)
        s.add_argument("--tag", default="pilot")
        s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "calib":
        from joblib import Parallel, delayed
        dss = a.datasets.split(",") if a.datasets else datasets()
        Parallel(n_jobs=a.workers, verbose=5)(delayed(calib_one)(ds, a.inner) for ds in dss)
    elif a.cmd == "score":
        score(a.tag)
    else:
        heldout(a.tag, a.workers)


if __name__ == "__main__":
    main()

"""Assemble the MV model-review page data from mv_analysis.model_review job
outputs (see that module).

    python -m mv_analysis.model_review build <out dir> <stage-1 root>

Reads <out>/jobs/<label>/<dataset>.json for the labels
  s1/<model>/<gene set>                 stage 1, K 3-5
  screen/<arm>/<model>/<gene set>       K-screen arms on the flagged datasets
  staged/integrated                     staged all-assayed, K 3-6
maps every model onto the stage-1 standard rows (sorted-SNV-atom key), adds
out-of-bag points from each condition's bootscheme_oob.csv (production
scoring arm), collapse / held-out from k_choice_table.csv and
screen_compare.csv, and writes <out>/page/data/<dataset>.json,
<out>/page/data/summary.json and copies the fit figures to
<out>/page/fig/<dataset>/<model slug>.webp.
"""
import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

M = Path("/data/ross/assay_calibration/multivariate")
SCREEN = M / "jobs_v2_kscreen_50b_3f_120126"
STAGED = M / "jobs_v2_staged_3to6c_50b_3f_120126"
ARM_NAME = {"k6": "K6", "k7": "K7", "gauss8": "Gauss K8", "gauss16": "Gauss K16"}


def _clean(o):
    """NaN -> None, recursively (the page parses strict JSON)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


WEIGHTS = (1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 50)
FAM_RANK = {"standard": 0, "strata": 1, "staged": 2}
# Combined datasets dropped by Ross (2026-12-02): a joint model needs >= 100 rows
# measured on both modalities (BRCA2_combined_cluster2: 36; SCN5A_combined: 58,
# and its two functional assays share only 2 variants).
DROPPED = {"BRCA2_combined_cluster2_mv", "SCN5A_combined_mv"}


def _is_arm(name):
    return any(t in name for t in ("bal", "Gauss", "K6", "K7")) and not name.startswith("staged")


def one_se_picks(models, lab, common, weights=WEIGHTS):
    """{w: {standard, staged, all: [best, simplest within 1 SE]}} by 2:1 MES
    with errors x w on the common controls. Candidates: standard K 3-5,
    staged K 3-6, and both ("all"); strata and the screen arms are left out.
    One SE as in mes_selection (paired, (4/9) var dP/nP + (1/9) var dB/nB);
    simplest = smallest K, standard before staged at equal K."""
    y = lab[common]
    out = {}
    for w in weights:
        P = {}
        for m in models:
            if m["family"] == "strata" or _is_arm(m["name"]):
                continue
            o = np.array([0 if v is None else v for v in m["points"]], float)[common]
            o = np.where(((y == 1) & (o < 0)) | ((y == 0) & (o > 0)), w * o, o)
            P[m["name"]] = (o[y == 1], -o[y == 0], m["K"], FAM_RANK[m["family"]], m["family"])

        def sc(a):
            parts = [(2, a[0].mean())] if len(a[0]) else []
            parts += [(1, a[1].mean())] if len(a[1]) else []
            return sum(x * v for x, v in parts) / sum(x for x, _ in parts) if parts else np.nan

        def se(a, b):
            dP, dB = a[0] - b[0], a[1] - b[1]
            if len(dP) > 1 and len(dB) > 1:
                return float(np.sqrt(4 / 9 * dP.var(ddof=1) / len(dP) + 1 / 9 * dB.var(ddof=1) / len(dB)))
            x = dP if len(dP) > 1 else dB
            return float(np.sqrt(x.var(ddof=1) / len(x))) if len(x) > 1 else 0.0
        rec = {}
        for key, fams in (("standard", ("standard",)), ("staged", ("staged",)), ("all", ("standard", "staged"))):
            names = sorted([n for n in P if P[n][4] in fams], key=lambda n: (P[n][2], P[n][3]))
            if not names or not len(y):
                continue
            v = {n: sc(P[n]) for n in names}
            best = max(names, key=lambda n: (v[n], -P[n][2], -P[n][3]))
            one = next(n for n in names if v[n] >= v[best] - se(P[n], P[best]) - 1e-9)
            rec[key] = [best, one]
        out[str(w)] = rec
    return out


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def display(ds):
    return ds.replace("_clinvar_2018", "")


def _k(cfg):
    return int(cfg.split("c_")[0])


def model_name(label, cfg):
    """(name, family, K) of one config of a job label."""
    p = label.split("/")
    k = _k(cfg)
    if p[0] == "s1":
        return f"{p[1]} K{k}", p[1], k
    if p[0] == "staged":
        return f"staged K{k}", "staged", k
    arm, model = p[1], p[2]
    if arm in ARM_NAME:
        return f"{model} {ARM_NAME[arm]}", model, k
    beta = "0.5" if arm == "bal05" else "1"
    return f"{model} K{k} bal {beta}", model, k


def _cond(label, s1):
    p = label.split("/")
    if p[0] == "s1":
        return s1 / p[1] / p[2] / "tau_0.1"
    if p[0] == "staged":
        return STAGED / "staged_allassayed" / "standard" / "integrated" / "tau_0.1"
    return SCREEN / p[1] / p[2] / p[3] / "tau_0.1"


def _fig_src(label, ds, cfg, s1, out):
    p = label.split("/")
    if p[0] == "s1":
        f = s1 / "k_review" / p[1] / ds / f"{cfg}.webp"
    else:
        f = out / "fig" / label / ds / f"{cfg}.webp"
    return f if f.exists() else None


def _fit_summary(F, cfg):
    """Median over bootstraps per readout x role, and the summaries."""
    if F.empty:
        return None
    f = F[F.config == cfg]
    if f.empty:
        return None
    g = f.groupby(["readout", "role"]).agg(predictor=("predictor", "first"), n=("n", "median"),
                                           yang_w=("yang_w", "median"), yang_meas=("yang_meas", "median"),
                                           yang_oob=("yang_oob", "median")).reset_index()
    cells = [dict(readout=r.readout, role=r.role, predictor=bool(r.predictor), n=int(r.n),
                  w=None if pd.isna(r.yang_w) else round(float(r.yang_w), 3),
                  meas=None if pd.isna(r.yang_meas) else round(float(r.yang_meas), 3),
                  oob=None if pd.isna(r.yang_oob) else round(float(r.yang_oob), 3)) for r in g.itertuples()]
    summ = {}
    for kind, sub in (("functional", g[~g.predictor]), ("predictor", g[g.predictor])):
        if sub.empty:
            continue
        for col in ("yang_w", "yang_meas", "yang_oob"):
            mx = sub.groupby("readout")[col].max()  # largest over samples, per readout
            summ[f"{kind}_{col}_mean_max"] = round(float(mx.mean()), 3)
            summ[f"{kind}_{col}_n_bad"] = int((sub[col] > 0.2).sum())
        summ[f"{kind}_cells"] = int(len(sub))
    return dict(cells=cells, summary=summ)


def _oob_table(cond, ds):
    f = cond / "bootscheme_oob.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d[d.dataset == ds]


def _sweep(summary):
    """Error-weight sweep of the standard K choice (K 3-5, in sample, common
    controls): per w, the highest-score K and the 1-SE K vs Ross's standard K."""
    rows = []
    for w in WEIGHTS:
        for rule, j in (("best", 0), ("1se", 1)):
            a = dict(w=w, rule=rule, agree=0, smaller=0, larger=0, d_errors=0, d=[], n=0)
            for d in summary:
                kr, S = d["ross"].get("standard"), d["sums"]
                pk = (d["onese"].get(str(w)) or {}).get("standard")
                if kr is None or not pk or f"standard K{kr}" not in S:
                    continue
                k = S[pk[j]]["K"]
                a["n"] += 1
                a["agree"] += k == kr
                a["smaller"] += k < kr
                a["larger"] += k > kr
                e = lambda n: S[n]["fn"] + S[n]["fp"]
                a["d_errors"] += e(pk[j]) - e(f"standard K{kr}")
                m = lambda n: _m21(S[n], 1)
                a["d"].append(m(pk[j]) - m(f"standard K{kr}"))
            a["mean_d_mes21"] = float(np.nanmean(a.pop("d"))) if a["n"] else np.nan
            rows.append(a)
    return pd.DataFrame(rows)


def _m21(s, w):
    P = (s["sPpos"] - w * s["sPneg"]) / s["nP"] if s["nP"] else np.nan
    B = (s["sBpos"] - w * s["sBneg"]) / s["nB"] if s["nB"] else np.nan
    return B if np.isnan(P) else P if np.isnan(B) else (2 * P + B) / 3


def build(out, s1):
    out, s1 = Path(out), Path(s1)
    page = out / "page"
    (page / "data").mkdir(parents=True, exist_ok=True)
    jobs = {}
    for f in sorted((out / "jobs").rglob("*.json")):
        label = str(f.parent.relative_to(out / "jobs"))
        jobs.setdefault(f.stem, []).append((label, f))
    ross = {m: {k: (v or [None])[0] for k, v in json.load(open(s1 / f"k_choice_{m}_ross.json")).items()}
            for m in ("strata", "standard")}
    kt = pd.read_csv(s1 / "k_choice_table.csv")
    sc = pd.read_csv(SCREEN / "screen_compare.csv") if (SCREEN / "screen_compare.csv").exists() else None
    oob_cache = {}
    summary = []
    for ds, items in sorted(jobs.items()):
        base = next((f for l, f in items if l.startswith("s1/standard/")), None)
        if base is None or ds in DROPPED:
            continue
        B = json.load(open(base))
        keys = B["rows"]["key"]
        pos = {k: i for i, k in enumerate(keys)}
        N = len(keys)
        models = []
        for label, f in items:
            J = B if f == base else json.load(open(f))
            take = np.array([pos.get(k, -1) for k in J["rows"]["key"]])
            cond = _cond(label, s1)
            if (cond, ds) not in oob_cache:
                oob_cache[(cond, ds)] = _oob_table(cond, ds)
            O = oob_cache[(cond, ds)]
            F = pd.DataFrame(J.get("fit") or {})
            for cfg, m in J["models"].items():
                name, fam, k = model_name(label, cfg)
                if fam == "strata":  # on hold (Ross 2026-12-02) until the UV routing rule is settled
                    continue
                if label.startswith("screen") and "bal" not in label and name.split()[-1] in ("K3", "K4", "K5"):
                    continue
                pts = np.full(N, np.nan)
                v = np.array([np.nan if x is None else x for x in m["points"]["5"]], float)
                ok = take >= 0
                pts[take[ok]] = v[ok]
                oob = np.full(N, np.nan)
                if O is not None:
                    o = O[O.config == cfg]
                    rr = take[o.row.to_numpy(int)]
                    good = rr >= 0
                    oob[rr[good]] = o.points.to_numpy(float)[good]
                rec = dict(name=name, family=fam, K=k, cfg=cfg, source=label, n_boot=m["n_boot"],
                           median_prior=m["median_prior"],
                           points=[None if np.isnan(x) else int(x) for x in pts],
                           components=m["components"], fit=_fit_summary(F, cfg))
                p = label.split("/")
                if p[0] == "s1":
                    t = kt[(kt.model == p[1]) & (kt.dataset == ds) & (kt.config == cfg)]
                    if len(t):
                        t = t.iloc[0]
                        rec.update(collapse=float(t.collapse), heldout_diff=None if pd.isna(t.heldout_diff) else float(t.heldout_diff),
                                   heldout_se=None if pd.isna(t.heldout_diff_se) else float(t.heldout_diff_se),
                                   heldout_ref="best stage-1 K")
                elif p[0] == "screen" and sc is not None:
                    lab = name.split(" ", 1)[1]
                    t = sc[(sc.model == p[2]) & (sc.dataset == ds) & (sc.config == lab)]
                    if len(t):
                        t = t.iloc[0]
                        rec.update(collapse=float(t.collapse), heldout_diff=float(t.heldout_vs_ross),
                                   heldout_se=float(t.heldout_se), heldout_ref="your K")
                fsrc = _fig_src(label, ds, cfg, s1, out)
                if fsrc is not None:
                    dest = page / "fig" / slug(display(ds)) / f"{slug(name)}.webp"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copy(fsrc, dest)
                    rec["fig"] = f"fig/{slug(display(ds))}/{slug(name)}.webp"
                models.append(rec)
        order = {"standard": 0, "strata": 1, "staged": 2}
        models.sort(key=lambda r: (order.get(r["family"], 3), "bal" in r["name"], "Gauss" in r["name"], r["K"], r["name"]))
        R = B["rows"]
        lab = np.array(R["label"])
        # in sample (Ross 2026-12-02: 50 bootstraps leave too few out-of-bag controls per model)
        O = np.array([[np.nan if x is None else x for x in m["points"]] for m in models], float)
        scored = ~np.isnan(O).all(1) if len(models) else np.zeros(0, bool)  # models with any scored rows
        common = (lab >= 0) & ~np.isnan(O[scored]).any(0) if scored.any() else np.zeros(N, bool)
        sums = {}
        for m, o in zip(models, O):
            x, y = o[common], lab[common]
            P, Bn = x[y == 1], x[y == 0]
            sums[m["name"]] = dict(nP=int(len(P)), nB=int(len(Bn)), sPpos=float(P[P > 0].sum()), sPneg=float(-P[P < 0].sum()),
                                   sBpos=float(-Bn[Bn < 0].sum()), sBneg=float(Bn[Bn > 0].sum()),
                                   tp=int((P > 0).sum()), fn=int((P < 0).sum()), tn=int((Bn < 0).sum()), fp=int((Bn > 0).sum()),
                                   fitf=(m["fit"] or {}).get("summary", {}).get("functional_yang_meas_mean_max"),
                                   fitp=(m["fit"] or {}).get("summary", {}).get("predictor_yang_meas_mean_max"),
                                   fitbad=(m["fit"] or {}).get("summary", {}).get("functional_yang_meas_n_bad"),
                                   family=m["family"], K=m["K"])
        data = dict(dataset=display(ds), gene_set=B["gene_set"], readouts=B["readouts"],
                    ross={m: ross[m].get(ds) for m in ross},
                    rows=dict(X=R["X"], samples=R["samples"], label=R["label"], consequence=R["consequence"],
                              id=[k.split("|")[0] for k in keys]),
                    models=models)
        (page / "data" / f"{slug(display(ds))}.json").write_text(json.dumps(_clean(data), separators=(",", ":")))
        summary.append(dict(dataset=display(ds), slug=slug(display(ds)), gene_set=B["gene_set"], n_dims=len(B["readouts"]),
                            n_rows=N, n_common=int(common.sum()), ross=data["ross"], models=[m["name"] for m in models],
                            sums=sums, onese=one_se_picks(models, lab, common)))
        print(f"{ds}: {len(models)} models", flush=True)
    sw = _sweep(summary)
    swp = pd.DataFrame()
    (page / "data" / "summary.json").write_text(json.dumps(_clean(dict(datasets=summary, sweep=sw.to_dict("records"),
                                                                       sweep_picks=swp.to_dict("records"))), separators=(",", ":")))
    print(f"{len(summary)} datasets -> {page}")

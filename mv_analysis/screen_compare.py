"""K screen and staged all-assayed arm vs stage 1, per dataset x model, out of bag.

    python -m mv_analysis.screen_compare screen <screen root> <stage-1 root>
    python -m mv_analysis.screen_compare keys <condition dir>        (one process per condition;
        set MV_EXTRA_SAMPLE=all_assayed for an all-assayed condition)
    python -m mv_analysis.screen_compare staged <staged root> <stage-1 root>

screen: the 8 flagged datasets (build_v2_bundles.SCREEN_FLAGGED), both models.
  Candidates: stage-1 K 3-5, then the screen arms (<root>/<arm>/<model>/<subrun>/tau_0.1):
  k6 / k7 (K 6 / 7), gauss8 / gauss16 (all three restarts Gaussian, K 8 / 16;
  TP53 only), bal05 / bal10 (row balance beta 0.5 / 1 at Ross's K). Scored on
  the controls every candidate evaluates with the same label. Also: bootstraps
  scored, share of bootstraps with a collapsed component (k_choice rule), and
  mean held-out log-likelihood per row relative to Ross's K (same seeds hold
  out the same rows in stage 1 and every arm; paired over common seeds).
  -> <screen root>/screen_compare.csv

staged: the 17 integrated datasets, standard model. Candidates: stage-1 standard
  K 3-5 and staged all-assayed K 3-6. The all-assayed build has more rows, so
  controls are matched by variant (row atoms) via each condition's row_keys.json
  (the keys command). -> <staged root>/staged_compare.csv, staged_pooled.csv
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mv_analysis.strata_vs_standard import _metrics

ARMS = {"k6": lambda k: "K6", "k7": lambda k: "K7", "gauss8": lambda k: "Gauss K8", "gauss16": lambda k: "Gauss K16",
        "bal05": lambda k: f"K{k} bal 0.5", "bal10": lambda k: f"K{k} bal 1"}
ORDER = ["K3", "K4", "K5", "K6", "K7", "Gauss K8", "Gauss K16"]


def _k(cfg):
    return int(str(cfg).split("c")[0])


def _x2(pts, lab):
    pts = pts.astype(float).copy()
    pts[((lab == 1) & (pts < 0)) | ((lab == 0) & (pts > 0))] *= 2
    return pts


def _score_table(frames, key="row"):
    """frames: {label: OOB dataframe for one dataset}. Metrics per label on the
    controls (by `key`) every label evaluates with the same label."""
    common = None
    for d in frames.values():
        s = set(zip(d[key], d.label))
        common = s if common is None else common & s
    keys = {k for k, _ in common}
    bad = {k for k, n in pd.Series([k for k, _ in common]).value_counts().items() if n > 1}
    keys -= bad
    out = {}
    for lab_, d in frames.items():
        d = d[d[key].isin(keys)].drop_duplicates(key).sort_values(key)
        pts, lab = d.points.to_numpy(), d.label.to_numpy()
        m = _metrics(pts, lab)
        m["mes21_x2"] = _metrics(_x2(pts, lab), lab)["mes21"]
        out[lab_] = m
    return out, len(keys)


def _collapse(cond_dir, ds):
    """Share of bootstraps with an empty or spiked component, per config."""
    from mv_analysis.k_choice import collapse_signals
    res = json.load(gzip.open(cond_dir / "bootstrap_results.json.gz", "rt")).get(ds, {})
    lay = cond_dir / "strata" / f"{ds}.json"
    arm = "missense" if cond_dir.parent.name == "combined" else "pooled"
    M = np.array(json.load(open(lay))["compositions"][arm], float) if lay.exists() else None
    out, ll = {}, {}
    for seed, cfgs in res.items():
        for cfg, r in cfgs.items():
            ne, ns, _, _ = collapse_signals(r["fit"], M)
            out.setdefault(cfg, []).append(ne + ns > 0)
            ll.setdefault(cfg, {})[int(seed)] = r.get("val_ll", np.nan)
    return {c: float(np.mean(v)) for c, v in out.items()}, {c: len(v) for c, v in out.items()}, ll


def screen(root, s1):
    from hpc.build_v2_bundles import SCREEN_FLAGGED
    root, s1 = Path(root), Path(s1)
    picks = {m: json.load(open(s1 / f"k_choice_{m}_screen.json")) for m in ("strata", "standard")}
    ross = {m: json.load(open(s1 / f"k_choice_{m}_ross.json")) for m in ("strata", "standard")}
    rows = []
    for sub, dss in SCREEN_FLAGGED.items():
        for model in ("strata", "standard"):
            for ds in dss:
                kp = picks[model][ds][0]
                frames, meta = {}, {}
                c1 = s1 / model / sub / "tau_0.1"
                o1 = pd.read_csv(c1 / "bootscheme_oob.csv")
                col, nb, ll = _collapse(c1, ds)
                for cfg, d in o1[o1.dataset == ds].groupby("config"):
                    lab = f"K{_k(cfg)}"
                    frames[lab] = d
                    meta[lab] = (col.get(cfg), nb.get(cfg), ll.get(cfg, {}), "stage 1")
                for arm, name in ARMS.items():
                    c = root / arm / model / sub / "tau_0.1"
                    f = c / "bootscheme_oob.csv"
                    if not f.exists():
                        continue
                    o = pd.read_csv(f)
                    o = o[o.dataset == ds]
                    if o.empty:
                        continue
                    colA, nbA, llA = _collapse(c, ds)
                    for cfg, d in o.groupby("config"):
                        lab = name(_k(cfg))
                        frames[lab] = d
                        meta[lab] = (colA.get(cfg), nbA.get(cfg), llA.get(cfg, {}), arm)
                sc, n = _score_table(frames)
                ref = meta.get(f"K{kp}", (None, None, {}, None))[2]
                for lab, m in sc.items():
                    llv = meta[lab][2]
                    common = sorted(set(ref) & set(llv))
                    dif = np.array([llv[s] - ref[s] for s in common], float)
                    dif = dif[np.isfinite(dif)]
                    rows.append(dict(subrun=sub, model=model, dataset=ds, ross_k=(ross[model].get(ds) or [None])[0],
                                     config=lab, source=meta[lab][3], n_controls=n, n_boot=meta[lab][1],
                                     collapse=meta[lab][0], heldout_vs_ross=dif.mean() if len(dif) else np.nan,
                                     heldout_se=dif.std(ddof=1) / np.sqrt(len(dif)) if len(dif) > 1 else np.nan,
                                     **{k: m[k] for k in ("mes21", "mes21_x2", "mes_plp", "mes_blb", "errors", "fp", "fn",
                                                          "mcc", "determinate", "n_plp", "n_blb")}))
    T = pd.DataFrame(rows)
    T["_o"] = T.config.map(lambda c: (ORDER.index(c.split(" bal")[0]) if c.split(" bal")[0] in ORDER else 9,
                                      0 if "bal" not in c else float(c.split("bal ")[1])))
    T = T.sort_values(["dataset", "model", "_o"]).drop(columns="_o")
    T.to_csv(root / "screen_compare.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.drop(columns=["subrun"]).round(3).to_string(index=False))


def keys(cond):
    """row_keys.json: {dataset: [row key]} for the condition's scored datasets
    (key = sorted SNV atoms of the row), built exactly as the scorer builds them."""
    import contextlib
    import io
    import os
    cond = Path(cond)
    os.environ["MV_PAPER_FITS_DIR"] = str(cond)
    from mv_analysis import config
    from mv_analysis.bootscheme_compare import _ds_parse
    ds_list = sorted(pd.read_csv(cond / "bootscheme_oob.csv").dataset.unique())
    out = {}
    for ds in ds_list:
        gene, gs, cl = _ds_parse(ds)
        with contextlib.redirect_stdout(io.StringIO()):
            ms = config.build_ms_for_gene_cluster(gs, gene, cluster_idx=cl, results_json=config.PAPER_RESULTS_JSON)
        atoms = ms._row_atoms if getattr(ms, "_row_atoms", None) is not None else [[v] for v in ms.variants]
        out[ds] = ["|".join(sorted(":".join(map(str, a)) for a in r)) for r in atoms]
    (cond / "row_keys.json").write_text(json.dumps(out))
    print(cond, {k: len(v) for k, v in out.items()})


def staged(root, s1, n_boot=10000, seed=0):
    root, s1 = Path(root), Path(s1)
    ross = json.load(open(s1 / "k_choice_standard_ross.json"))
    cS, c1 = root / "staged_allassayed" / "standard" / "integrated" / "tau_0.1", s1 / "standard" / "integrated" / "tau_0.1"
    kS, k1 = json.load(open(cS / "row_keys.json")), json.load(open(c1 / "row_keys.json"))
    oS, o1 = pd.read_csv(cS / "bootscheme_oob.csv"), pd.read_csv(c1 / "bootscheme_oob.csv")
    nbS = {ds: {c: len(v) for c, v in
                pd.DataFrame([(s, c) for s, b in boots.items() for c in b], columns=["s", "c"]).groupby("c").s}
           for ds, boots in json.load(gzip.open(cS / "bootstrap_results.json.gz", "rt")).items()}
    rows, ctl = [], []
    for ds in sorted(oS.dataset.unique()):
        frames, src = {}, {}
        for o, kk, tag in ((o1, k1, "standard"), (oS, kS, "staged")):
            d = o[o.dataset == ds].copy()
            d["key"] = [kk[ds][r] for r in d.row]
            for cfg, x in d.groupby("config"):
                lab = f"{'std' if tag == 'standard' else 'staged'} K{_k(cfg)}"
                frames[lab], src[lab] = x, (tag, _k(cfg))
        sc, n = _score_table(frames, key="key")
        kp = (ross.get(ds) or [None])[0]
        for lab, m in sc.items():
            rows.append(dict(dataset=ds, config=lab, family=src[lab][0], K=src[lab][1], ross_k=kp,
                             is_ross=(src[lab] == ("standard", kp)), n_controls=n,
                             n_boot=50 if src[lab][0] == "standard" else nbS.get(ds, {}).get(f"{src[lab][1]}c_unc"),
                             **{k: m[k] for k in ("mes21", "mes21_x2", "mes_plp", "mes_blb", "errors", "fp", "fn", "mcc",
                                                  "determinate", "n_plp", "n_blb")}))
        # per-control points for the pooled comparison
        common = None
        for x in frames.values():
            s = set(zip(x.key, x.label))
            common = s if common is None else common & s
        kc = {k for k, _ in common}
        for lab, x in frames.items():
            x = x[x.key.isin(kc)].drop_duplicates("key")
            ctl.append(x.assign(config=lab, gene=ds.split("_")[0])[["dataset", "gene", "config", "key", "label", "points"]])
    T = pd.DataFrame(rows)
    T.to_csv(root / "staged_compare.csv", index=False)
    C = pd.concat(ctl, ignore_index=True)
    # pooled: your standard pick vs staged at a fixed K, and vs staged at the per-dataset best 2:1 MES K
    best = T[T.family == "staged"].sort_values(["dataset", "mes21", "K"], ascending=[True, False, True]).groupby("dataset").head(1)
    sel = {"yours": {ds: f"std K{k}" for ds, k in T.drop_duplicates("dataset").set_index("dataset").ross_k.items()},
           **{f"staged K{k}": {ds: f"staged K{k}" for ds in T.dataset.unique()} for k in (3, 4, 5, 6)},
           "staged best": dict(zip(best.dataset, best.config))}
    genes = np.array(sorted(C.gene.unique()))
    by = {(g, ds, cfg): (x.points.to_numpy(), x.label.to_numpy()) for (g, ds, cfg), x in C.groupby(["gene", "dataset", "config"])}
    ds_of = C.groupby("gene").dataset.unique().to_dict()

    def pooled(choice, draw):
        P = [by[(g, ds, choice[ds])] for g in draw for ds in ds_of[g] if (g, ds, choice[ds]) in by]
        return _metrics(np.concatenate([p for p, _ in P]), np.concatenate([l for _, l in P]))
    rng = np.random.default_rng(seed)
    draws = [rng.choice(genes, len(genes), replace=True) for _ in range(n_boot)]
    base = [pooled(sel["yours"], d) for d in draws]
    out = []
    for name, ch in sel.items():
        est, ref = pooled(ch, genes), pooled(sel["yours"], genes)
        bs = [pooled(ch, d) for d in draws] if name != "yours" else base
        r = dict(choice=name)
        for k in ("mes21", "mes_plp", "mes_blb", "errors", "mcc", "determinate"):
            dd = np.array([b[k] - a[k] for a, b in zip(base, bs)])
            r.update({k: est[k], f"d_{k}": est[k] - ref[k], f"d_{k}_lo": np.nanpercentile(dd, 2.5),
                      f"d_{k}_hi": np.nanpercentile(dd, 97.5)})
        out.append(r)
    Pd = pd.DataFrame(out)
    Pd.to_csv(root / "staged_pooled.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print()
    print(Pd.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "screen":
        screen(sys.argv[2], sys.argv[3])
    elif cmd == "keys":
        keys(sys.argv[2])
    elif cmd == "staged":
        staged(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10000)

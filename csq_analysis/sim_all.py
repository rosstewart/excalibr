"""One SLURM bundle for several simulation bundles (Ross 2026-12-07: submit every pending simulation as one array).

The combined bundle holds a copy of each part bundle (its own tasks.json / bundle.json / data, results written into
the part's own runs/ and variants/, exactly as when run alone) and one tasks.json of pointers
{part, module, i, bin}. Tasks are spread over the array indices by estimated cost (longest first, greedy), and each
index runs its own bin with the most expensive tasks first, so indices finish at similar times.

    python -m csq_analysis.sim_all make <out_dir> <part_dir>:<module> ... [--n-index 200]
    MODULE=csq_analysis.sim_all N_ARRAYS=<printed> bash hpc/submit_csq.sh <out_dir>   (50 concurrent by default)
    python -m csq_analysis.sim_all collect <out_dir>
`run` ignores --per-index: it runs the tasks whose bin is --index (the bins match submit_csq.sh's index range for the
printed N_ARRAYS).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import time
from pathlib import Path

# rough cost per task, seconds (median local / cluster timings): csq_analysis.sim mid ~450-1800 s, large ~4x;
# csq_analysis.sim_real from each dataset's EM time per restart x R x B (final strata fits)
SIM_SIZE = {"small": 1500, "mid": 900, "large": 4000}
REAL_EM = {"G6PD_IGVF": 2.4, "LDLR_Tabet_2025_abundance": 12.2, "PTEN_Matreyek_2018_clinvar_2018": 14.7,
           "GCK_Gersing_2024_abundance": 19.7, "FKRP_Ma_2024": 34.8, "VHL_Buckley_2024": 13.3,
           "BRCA1_Findlay_2018_clinvar_2018": 21.2, "BRCA2_Sahu_2025_SGE": 28.7, "TP53_Funk_2025_clinvar_2018": 13.3,
           "TP53_Boettcher_2019_clinvar_2018": 8.8, "RHO_Wan_2019": 4.3,
           "TP53_Giacomelli_2018_p53WT_Nutlin3_clinvar_2018": 33.2, "PTEN_Mighell_2018_clinvar_2018": 27.5,
           "BAP1_Waters_2024": 4.2, "RAD51C_Olvera-León_2024": 31.1, "CHEK2_McCarthy-Leo_2024": 30.3,
           "PALB2_IGVF": 8.4}


def cost(module, t):
    if module == "csq_analysis.sim_real":
        return REAL_EM.get(t["dataset"], 20.0) * t["R"] * t["B"]
    return SIM_SIZE.get(t["cell"].get("size", "mid"), 900)


def make(out_dir, parts, n_index=200):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks, info = [], {}
    for spec in parts:
        src, module = spec.split(":")
        src = Path(src)
        name = src.name
        dst = out / name
        dst.mkdir(exist_ok=True)
        for f in ("tasks.json", "bundle.json"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        if (src / "data").exists():
            shutil.copytree(src / "data", dst / "data", dirs_exist_ok=True)
        (dst / "runs").mkdir(exist_ok=True)
        pt = json.loads((src / "tasks.json").read_text())
        tasks += [dict(part=name, module=module, i=i, cost=cost(module, t)) for i, t in enumerate(pt)]
        info[name] = dict(module=module, n_tasks=len(pt), source=str(src))
    n = len(tasks)
    per = math.ceil(n / n_index)
    n_bins = math.ceil(n / per)              # = the index range submit_csq.sh makes for N_ARRAYS = n_index
    load = [0.0] * n_bins
    size = [0] * n_bins
    for t in sorted(tasks, key=lambda t: -t["cost"]):
        b = min((k for k in range(n_bins) if size[k] < per), key=lambda k: load[k])
        t["bin"] = b
        load[b] += t["cost"]
        size[b] += 1
    tasks.sort(key=lambda t: (t["bin"], -t["cost"]))
    (out / "tasks.json").write_text(json.dumps(tasks))
    (out / "bundle.json").write_text(json.dumps(dict(module="csq_analysis.sim_all", parts=info, n_tasks=n,
                                                     n_index=n_index, n_bins=n_bins,
                                                     est_hours_per_index_16w=round(max(load) / 3600 / 16, 1),
                                                     made=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"{n} tasks in {n_bins} indices ({info}); est. CPU-h {sum(load) / 3600:.0f}, "
          f"max per index {max(load) / 3600:.1f} CPU-h (~{max(load) / 3600 / 16:.1f} h at 16 workers)")
    print(f"submit: MODULE=csq_analysis.sim_all N_ARRAYS={n_index} bash hpc/submit_csq.sh {out}")


def _one(out_dir, t, part_tasks):
    m = importlib.import_module(t["module"])
    m._run_one(str(Path(out_dir) / t["part"]), part_tasks[t["part"]][t["i"]])


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    out = Path(out_dir)
    tasks = [t for t in json.loads((out / "tasks.json").read_text()) if t["bin"] == index]
    parts = {p: json.loads((out / p / "tasks.json").read_text()) for p in {t["part"] for t in tasks}}
    Parallel(n_jobs=workers or 1, verbose=5)(delayed(_one)(out, t, parts) for t in tasks)


def collect(out_dir):
    out = Path(out_dir)
    for name, v in json.loads((out / "bundle.json").read_text())["parts"].items():
        print(name)
        importlib.import_module(v["module"]).collect(str(out / name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out_dir")
    m.add_argument("parts", nargs="+", help="<part_dir>:<module>")
    m.add_argument("--n-index", type=int, default=200)
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, default=0)
    r.add_argument("--workers", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("out_dir")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.out_dir, a.parts, a.n_index)
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    else:
        collect(a.out_dir)


if __name__ == "__main__":
    main()

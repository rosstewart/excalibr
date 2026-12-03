#!/usr/bin/env python3
"""
ExCALIBR bootstrap fit worker — runs one SLURM array task.

Usage:
    python hpc/run_array_task.py <output_dir> <array_idx> [--device {cpu,gpu}]

Loads <output_dir>/jobs/array_<NNNN>.pkl, runs the fits it describes,
and writes per-bootstrap results to <output_dir>/<dataset_name>/.

--device gpu batches jobs sharing (dataset, num_components, multivariate)
through src/assay_calibration/fit_utils/jax_batch (see its module docstring)
instead of the default per-job ProcessPoolExecutor path. Untested on GPU as
of authoring — validate with tests/test_batch_em_parity.py first.

Resume safety
-------------
Before running fits for a bootstrap, the worker checks whether a result
file already exists and which component keys (e.g. '2c', '3c') are already
present.  Only missing components are fitted; completed ones are left intact
and merged back into the saved file on write.

Kill safety (fit journal): every finished restart is recorded at once in
<save_dir>/bootstrap_<seed>_journal.pkl (its held-out log-likelihood and
sign pattern, the best fit so far per component count, the run statistics),
written atomically, so a task killed at any point (SLURM time limit,
preemption, node failure) loses only the fits that were still running. A
rerun of the task skips journaled restarts and replays each greedy
sign-pattern search from its journaled results up to the first candidate
that hadn't finished, so the resumed run picks exactly the fits an
uninterrupted run would have (every fit is seeded by its own job, and the
best fit is chosen by (held-out log-likelihood, -fit_idx), independent of
order). A journal is only replayed for the same jobs (a fingerprint of each
component count's restarts) and is removed once its bootstrap is saved. Result
files (best fits, restart statistics) are written atomically too.
EXCALIBR_FIT_JOURNAL=0 turns the journal off (resume per component count only,
as before).

Skip list
---------
If <output_dir>/skip_datasets.txt exists, datasets listed there (one per
line, # comments allowed) are silently skipped.
"""
import sys
import os

# Must happen BEFORE numpy (or anything importing it) is loaded -- these are
# read once at BLAS-library init time, not per-call. Without this, each of
# the n_cpus ProcessPoolExecutor workers below can independently spawn its
# own multi-threaded BLAS trying to use every visible core, oversubscribing
# by up to n_cpus^2 threads on an n_cpus-core node (e.g. 16 workers x up to
# 16 BLAS threads each = up to 256 threads contending for 16 cores) --
# confirmed this guard was already present in run_local_array.sh (with the
# same rationale in its own comment) but absent from submit_array.sh's
# SLURM path and from this file itself, so any SLURM-submitted run had no
# protection against it regardless of how --cpus-per-task/SLURM_CPUS was
# tuned.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import pickle
import argparse
import concurrent.futures
from collections import defaultdict
from pathlib import Path

import numpy as np

# Force line-buffered stdout/stderr so progress messages show up promptly in
# SLURM's array_<JOB>_<TASK>.out logs instead of sitting in Python's default
# block-buffer (used whenever stdout isn't a TTY) until the process exits.
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Allow running from any directory as long as the repo root is on the path.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.assay_calibration.fit_utils.fit import Fit, next_greedy_lambda


# ---------------------------------------------------------------------------
# Module-level worker — must be importable by ProcessPoolExecutor
# ---------------------------------------------------------------------------

def _run_one_fit(fit_spec):
    """Execute a single fit job and return (bootstrap_seed, label, save_dir, fit_idx, result).

    Signature and return shape are unchanged by the greedy-restart search
    below (see GreedyUnit) -- a dynamically-generated candidate job is a
    plain dict indistinguishable in shape from a job Fit.generate_fit_jobs
    emitted directly, so this function, the GPU path (run_gpu(fit_specs)),
    and fit_specs' tuple shape all stay exactly as they were.
    """
    full_job, bootstrap_seed, label, save_dir = fit_spec
    fit_idx = full_job.get("fit_idx")
    try:
        result = Fit.execute_fit_job(full_job)
    except Exception as e:
        print(f"  ✗ fit failed (bootstrap={bootstrap_seed}, label={label}): {e}")
        result = None
    return bootstrap_seed, label, save_dir, fit_idx, result


def _restart_stat(label, fit_idx, result):
    """JSON-safe per-restart run statistics (absent fields -> None)."""
    def _f(x):
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        return x if np.isfinite(x) else None
    res = result or {}
    fit = res.get("fit") or {}
    ck = fit.get("objective_checkpoints") or {}
    return dict(
        label=label, fit_idx=fit_idx,
        val_ll=_f(res.get("val_ll")),
        n_em_iters=res.get("n_em_iters"),
        stop_reason=res.get("stop_reason") if result else "worker_failed",
        fit_seconds=_f(res.get("fit_seconds")),
        latent_q=fit.get("latent_q"),
        final_objective=_f(fit.get("final_objective")),
        objective_checkpoints={str(k): _f(v) for k, v in ck.items()},
    )


def _atomic_write(path, data: bytes):
    """Write `data` to `path` so that a kill at any moment leaves either the
    old file or the new one, never a partly written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_restart_stats(path, rows):
    """Add this run's restart rows to any earlier ones (resumed tasks). A row
    with the same (label, fit_idx) as an earlier one replaces it, so a restart
    is listed once even if a task was killed after writing this file but
    before saving the best fits."""
    old = []
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except Exception:
            old = []
    new_keys = {(r.get("label"), r.get("fit_idx")) for r in rows}
    merged = [r for r in old if (r.get("label"), r.get("fit_idx")) not in new_keys] + list(rows)
    _atomic_write(path, json.dumps(merged).encode())


# ---------------------------------------------------------------------------
# Fit journal (kill safety; see the module docstring)
# ---------------------------------------------------------------------------

JOURNAL_VERSION = 1
USE_JOURNAL = os.environ.get("EXCALIBR_FIT_JOURNAL", "1") != "0"


def _journal_path(save_dir, bs_seed):
    return Path(save_dir) / f"bootstrap_{bs_seed}_journal.pkl"


def _label_fingerprint(minimal_jobs):
    """The restarts of one component count, as the job pickles define them: a
    journal written for other jobs (e.g. a rebuilt bundle) is never replayed."""
    fp = []
    for j in minimal_jobs:
        kw = j.get("kwargs") or {}
        gm = j.get("greedy_meta") or {}
        fp.append((j.get("fit_idx"), kw.get("lambdaIndex"), kw.get("fit_seed"), kw.get("latent_q"),
                   bool(kw.get("force_gaussian")), gm.get("mode"), gm.get("n_slots"), gm.get("n_patterns")))
    return tuple(fp)


def _load_journal(path):
    """The journal at `path`, or None when absent or unreadable."""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            j = pickle.load(f)
    except Exception:
        print(f"  ⚠ unreadable fit journal {path}: ignored")
        return None
    return j if isinstance(j, dict) and j.get("version") == JOURNAL_VERSION else None


def _journal_val(entry):
    v = entry.get("val_ll")
    return -np.inf if v is None else v


# ---------------------------------------------------------------------------
# Greedy adaptive sign-pattern search state
# ---------------------------------------------------------------------------

class GreedyUnit:
    """One (bootstrap, component-count label, save_dir, mode) sign-pattern
    search, for mode in {"q1", "q2"} (Gaussian restarts have no sign to
    search, so they're never a unit -- see the fits_per_bootstrap comment
    below).

    Mirrors the validated reference implementation's inner loop (run_greedy
    in tests/cfusn_simulations/sim_init_enumeration_vs_datadriven.py:153-188):
    starting from the seed job's own lambdaIndex (already run, not
    regenerated here), each call to next_spec() flips one more
    (component, skewness-direction) sign relative to the best pattern found
    so far; record_result() keeps that flip only if it improved the held-out
    log-likelihood. Cost is exactly `n_slots` further fits (one pass, no
    early stopping -- matches the decided restart budget of 1 + K*q total
    per mode).

    Lives only in this process for the lifetime of one array task -- no
    cross-array-task persistence is needed, since hpc/prepare.py's manifest
    slicing already puts one bootstrap's entire multi-K job set in exactly
    one array file.
    """

    __slots__ = ("key", "base_job", "n_patterns", "n_slots", "cur_lambda",
                "best_val_ll", "slot_ptr", "next_fit_idx", "done",
                "pending_lambda", "n_skipped")

    def __init__(self, key, base_job, n_patterns, n_slots, fit_idx_start):
        self.key = key
        self.base_job = base_job
        self.n_patterns = n_patterns
        self.n_slots = n_slots
        self.cur_lambda = 0            # the seed's own pattern: all-(+1), no flips
        self.best_val_ll = -np.inf
        self.slot_ptr = 0
        self.next_fit_idx = fit_idx_start
        self.done = False
        self.pending_lambda = 0        # lambdaIndex of the seed job, already run
        self.n_skipped = 0             # slots skipped (pattern out of range), not yet accounted

    def take_skipped(self):
        """Slots skipped since the last call. Each was counted up front as a
        fit of this bootstrap but never runs, so the caller must deduct them
        from its pending count."""
        n, self.n_skipped = self.n_skipped, 0
        return n

    def record_result(self, val_ll):
        """Keep the just-completed candidate's pattern iff it improved on
        every previous candidate seen by this unit (including the seed)."""
        if val_ll > self.best_val_ll:
            self.best_val_ll = val_ll
            self.cur_lambda = self.pending_lambda

    def next_spec(self):
        """Return (job_dict, fit_idx) for the next sign-flip candidate, or
        None once every slot has been tried."""
        if self.done:
            return None
        while self.slot_ptr < self.n_slots:
            slot = self.slot_ptr
            self.slot_ptr += 1
            cand = next_greedy_lambda(self.cur_lambda, slot, self.n_patterns)
            if cand is None:
                # e.g. K=4, q=2: n_patterns is capped at 100 < 2**8, so slot 7
                # (and slot 6 once cur >= 36) has no in-range pattern.
                self.n_skipped += 1
                continue
            job = dict(self.base_job)
            job["kwargs"] = dict(self.base_job["kwargs"])
            job["kwargs"]["lambdaIndex"] = cand
            fit_idx = self.next_fit_idx
            self.next_fit_idx += 1
            job["fit_idx"] = fit_idx
            # Deterministic per-candidate seed derived from the seed job's own
            # fit_seed -- no need for master_seed here (sign-pattern search is
            # already fully determined by lambdaIndex; this only seeds
            # whatever incidental randomness a single EM run itself uses).
            base_seed = self.base_job["kwargs"].get("fit_seed") or 0
            job["kwargs"]["fit_seed"] = (base_seed + fit_idx * 2654435761) % (2**31 - 1)
            self.pending_lambda = cand
            return job, fit_idx
        self.done = True
        return None


# ---------------------------------------------------------------------------
# Main task function
# ---------------------------------------------------------------------------

def _load_skip_datasets(output_dir: Path) -> set:
    skip_file = output_dir / "skip_datasets.txt"
    if not skip_file.exists():
        return set()
    skip = set()
    for line in skip_file.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            skip.add(line)
    if skip:
        print(f"Skip list loaded ({len(skip)} datasets): {', '.join(sorted(skip))}")
    return skip


def _load_layout_task(jobs_dir: Path, layout_path: str, task_idx: int) -> list:
    """Compact jobs of task `task_idx` of a hpc/make_layout.py layout, read
    from their storage array files (each file opened once)."""
    with open(layout_path) as f:
        layout = json.load(f)
    if not 0 <= task_idx < len(layout["tasks"]):
        print(f"Error: task {task_idx} not in layout {layout_path} ({len(layout['tasks'])} tasks)")
        sys.exit(1)
    cache: dict = {}
    jobs = []
    for a, local in layout["tasks"][task_idx]:
        if a not in cache:
            with open(jobs_dir / f"array_{a:04d}.pkl", "rb") as f:
                cache[a] = pickle.load(f)
        jobs.append(cache[a][local])
    return jobs


def run_array_task(output_dir: str, array_idx: int, device: str = "cpu",
                   gpu_init: str = "cpu", layout: str | None = None) -> None:
    output_dir = Path(output_dir).resolve()
    jobs_dir = output_dir / "jobs"

    if layout is not None:
        # Submission-time layout (hpc/make_layout.py): array_idx indexes its
        # tasks; the compact jobs are read from the storage array files.
        jobs = _load_layout_task(jobs_dir, layout, array_idx)
    else:
        array_file = jobs_dir / f"array_{array_idx:04d}.pkl"
        if not array_file.exists():
            print(f"Error: {array_file} not found")
            sys.exit(1)
        with open(array_file, "rb") as f:
            jobs = pickle.load(f)

    skip_datasets = _load_skip_datasets(output_dir)
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

    # ── Build flat list of fit specs, skipping already-completed components ──
    # Every job Fit.generate_fit_jobs emits is still a fully self-contained,
    # ready-to-execute dict (unchanged contract). The only new wrinkle: under
    # greedy restarts, a q1/q2 job's "jobs_{K}c" entry is a SEED (lambdaIndex=0)
    # rather than the only restart of that mode -- it still runs exactly like
    # any other job here, but also gets a GreedyUnit that drives further
    # candidate rounds once its result comes back (see below).
    fit_specs = []
    fits_per_bootstrap: dict = defaultdict(int)   # (bs_seed, save_dir) → pending count
    units: dict = {}                              # (bs_seed, label, save_dir, mode) → GreedyUnit
    seed_unit_key: dict = {}                       # (bs_seed, label, save_dir, fit_idx) → unit key, seeds only
    _next_dynamic_fit_idx: dict = defaultdict(lambda: 3)  # (bs_seed, label, save_dir) → next free fit_idx
    label_fp: dict = {}                            # (bs_seed, label, save_dir) → restart fingerprint
    spec_lambda: dict = {}                         # (bs_seed, label, save_dir, fit_idx) → lambdaIndex
    resumed: dict = {}                             # (bs_seed, label, save_dir) → journal entry being resumed
    resumed_extra: dict = {}                       # (bs_seed, save_dir) → (stats rows, all_ll rows) of resumed labels
    n_replayed: dict = defaultdict(int)            # (bs_seed, save_dir) → fits done before (journal) or skipped

    for cjob in jobs:
        dataset_name = cjob["dataset_name"]
        if dataset_name in skip_datasets:
            continue

        # Derive save_dir from output_dir + dataset_name — ignores the baked-in
        # path so that jobs are portable across filesystem mounts. A "condition"
        # tag (set when multiple sweep conditions share one merged job array,
        # e.g. analysis/build_splice_ablation_jobs.py --merge-jobs) routes
        # results to <output_dir>/<condition>/<dataset_name> instead, matching
        # the per-condition tree hpc/aggregate_results.py expects.
        condition = cjob.get("condition")
        save_dir = output_dir / condition / dataset_name if condition else output_dir / dataset_name
        bs_seed = cjob["bootstrap_seed"]
        # Rounding for any Tavtigian c computed in this task (fitting itself
        # does not use c); recorded by hpc/prepare.py (pillar_project: "3").
        if cjob.get("tavtigian_posterior_decimals") is not None:
            os.environ["EXCALIBR_TAVTIGIAN_POSTERIOR_DECIMALS"] = str(cjob["tavtigian_posterior_decimals"])
        shared = cjob["shared_data"]
        is_mv = cjob.get("multivariate", False)

        # Load any existing results for this bootstrap
        save_file = save_dir / f"bootstrap_{bs_seed}_best_fits.pkl"
        existing: dict = {}
        if save_file.exists():
            try:
                with open(save_file, "rb") as f:
                    existing = pickle.load(f)
            except Exception:
                existing = {}

        journal = _load_journal(_journal_path(save_dir, bs_seed)) if USE_JOURNAL else None
        nc_keys = sorted(k for k in cjob if k.startswith("jobs_") and isinstance(cjob[k], list))
        for nc_key in nc_keys:
            label = nc_key[len("jobs_"):]               # e.g. "2c", "3c"
            if label in existing and existing[label] is not None:
                continue                                  # already complete

            sd_str = str(save_dir)
            fp = _label_fingerprint(cjob[nc_key])
            label_fp[(bs_seed, label, sd_str)] = fp
            # A journal entry is replayed only for a component count the saved
            # best fits don't hold yet (a label saved after the journal was
            # written, e.g. as a failed None, is retried from scratch).
            jl = None
            if journal is not None and label not in existing:
                e = journal["labels"].get(label)
                if e is not None and e["fp"] == fp:
                    jl = e
                elif e is not None:
                    print(f"  ⚠ journal of bootstrap {bs_seed} {label} ({save_dir.name}) "
                          f"doesn't match these jobs: refitting it")
            done = jl["fits"] if jl is not None else {}
            if jl is not None:
                resumed[(bs_seed, label, sd_str)] = jl
                st, al = resumed_extra.setdefault((bs_seed, sd_str), ([], []))
                st.extend(r for r in journal.get("stats", []) if r.get("label") == label)
                al.extend(r for r in journal.get("all_ll", []) if r.get("label") == label)
            for minimal_job in cjob[nc_key]:
                full_job = {**minimal_job, **shared,
                            "dataset_name": dataset_name,
                            "save_dir": sd_str}
                if is_mv:
                    full_job["multivariate"] = True
                # Remove stale multivariate kwarg if present
                if "kwargs" in full_job:
                    full_job["kwargs"].pop("multivariate", None)

                fit_idx = full_job.get("fit_idx")
                spec_lambda[(bs_seed, label, sd_str, fit_idx)] = (full_job.get("kwargs") or {}).get("lambdaIndex")

                gm = minimal_job.get("greedy_meta")
                if gm is not None and gm["mode"] != "gaussian" and gm.get("n_slots", 0) > 0:
                    # A q1/q2 seed job: 1 (this seed) + n_slots further
                    # candidates will eventually run for this unit, all
                    # counted up front so `remaining` reflects the true total
                    # before any of them have actually been generated.
                    ukey = (bs_seed, label, sd_str, gm["mode"])
                    fi_key = (bs_seed, label, sd_str)
                    unit = units[ukey] = GreedyUnit(
                        key=ukey, base_job=full_job,
                        n_patterns=gm["n_patterns"], n_slots=gm["n_slots"],
                        fit_idx_start=_next_dynamic_fit_idx[fi_key],
                    )
                    _next_dynamic_fit_idx[fi_key] += gm["n_slots"]
                    fits_per_bootstrap[(bs_seed, sd_str)] += 1 + gm["n_slots"]
                    if fit_idx not in done:
                        fit_specs.append((full_job, bs_seed, label, sd_str))
                        seed_unit_key[(bs_seed, label, sd_str, fit_idx)] = ukey
                        continue
                    # Resume: replay the search from its journaled results (the
                    # same accept/reject decisions, hence the same candidates)
                    # up to the first candidate that hadn't finished.
                    unit.record_result(_journal_val(done[fit_idx]))
                    n_replayed[(bs_seed, sd_str)] += 1
                    while True:
                        nxt = unit.next_spec()
                        n_replayed[(bs_seed, sd_str)] += unit.take_skipped()
                        if nxt is None:
                            break
                        job, fi = nxt
                        lam = job["kwargs"]["lambdaIndex"]
                        spec_lambda[(bs_seed, label, sd_str, fi)] = lam
                        if fi in done:
                            if done[fi].get("lambda") != lam:
                                raise RuntimeError(f"journal replay diverged: bootstrap {bs_seed} {label} "
                                                   f"fit {fi} journaled lambdaIndex {done[fi].get('lambda')} != {lam}")
                            unit.record_result(_journal_val(done[fi]))
                            n_replayed[(bs_seed, sd_str)] += 1
                            continue
                        fit_specs.append((job, bs_seed, label, sd_str))
                        seed_unit_key[(bs_seed, label, sd_str, fi)] = ukey
                        break
                else:
                    fits_per_bootstrap[(bs_seed, sd_str)] += 1
                    if fit_idx in done:
                        n_replayed[(bs_seed, sd_str)] += 1
                    else:
                        fit_specs.append((full_job, bs_seed, label, sd_str))

    if not fit_specs and not n_replayed:
        print("All fits already completed — nothing to do.")
        return

    if device == "cpu":
        # Longest-first submission (LPT): the pool starts the slowest fits
        # (q2 restarts, large K, big datasets; a greedy seed counts as its
        # whole candidate chain) first, so short fits fill in around them
        # instead of a long fit starting last and setting the task's wall
        # time. Scheduling only: each fit is seeded by its own job kwargs and
        # best-fit selection breaks val_ll ties on fit_idx, so results are
        # bitwise unchanged. Stable sort: equal estimates keep job order.
        from hpc.packing import fit_cost

        def _est(spec):
            job = spec[0]
            x = job.get("train_observations")
            shp = np.shape(x) if x is not None else (1, 1)
            return fit_cost(job, shp[0] if len(shp) else 1, shp[1] if len(shp) > 1 else 1,
                            bool(job.get("multivariate", False)))

        fit_specs.sort(key=_est, reverse=True)

    is_greedy_run = len(units) > 0
    total_fits = sum(fits_per_bootstrap.values())
    print(f"Array task {array_idx}: {len(jobs)} bootstraps, {total_fits} fits "
          f"({len(fit_specs)} seeds{', greedy adaptive search' if is_greedy_run else ''}), "
          f"{n_cpus} CPUs")
    if n_replayed:
        print(f"Resuming from fit journals: {sum(n_replayed.values())} fits already done "
              f"in {len(n_replayed)} bootstrap(s)")
    if is_greedy_run and device == "gpu" and gpu_init == "gpu":
        # jax_batch's batched init ignores lambdaIndex (it draws its own sign
        # pattern), so every candidate of the search would start alike.
        raise ValueError("greedy restarts on --device gpu need --gpu-init cpu")

    print(f"Submitting {len(fit_specs)} seed fits across {len(fits_per_bootstrap)} "
          f"bootstrap(s) (device={device})")

    # ── Run fits, track best per (bootstrap, label, save_dir) ──
    # Result order isn't guaranteed (ProcessPoolExecutor.as_completed() is
    # OS-scheduling order; the GPU path batches/reorders by group), so the
    # tie-break key below includes fit_idx (smaller wins on an exact val_ll
    # tie) — keeps best-fit selection deterministic regardless of order,
    # matching the joblib.Parallel-based pipeline path (which preserves
    # submission order).
    best: dict = {}                              # key → (val_ll, -fit_idx, result)
    cap_hits: dict = defaultdict(int)            # (bs_seed, label, save_dir) → cap hit count
    remaining = dict(fits_per_bootstrap)

    # Opt-in (EXCALIBR_SAVE_RESTART_LL=1): also keep every restart's held-out
    # log-likelihood, written next to the best fits as
    # bootstrap_<seed>_restart_val_ll.json, for restart-saturation studies.
    save_all_ll = os.environ.get("EXCALIBR_SAVE_RESTART_LL") == "1"
    all_ll: dict = defaultdict(list)             # (bs_seed, save_dir) -> [{label, fit_idx, val_ll}]
    # Always on: every restart's run statistics (EM iterations, stop reason,
    # wall time, objective checkpoints), written as
    # bootstrap_<seed>_restart_stats.json. Small; used for the iteration
    # distribution / cap-rate / scheduling analyses (docs/fit_speed_report.md).
    restart_stats: dict = defaultdict(list)      # (bs_seed, save_dir) -> [dict]
    # Fit journals (kill safety), seeded with what earlier runs journaled for
    # the component counts being resumed.
    journals: dict = {}                          # (bs_seed, save_dir) -> journal dict
    for (b, lbl, sd), jl in resumed.items():
        if jl.get("best") is not None:
            best[(b, lbl, sd)] = jl["best"]
        if jl.get("cap"):
            cap_hits[(b, lbl, sd)] = jl["cap"]
        journals.setdefault((b, sd), {"version": JOURNAL_VERSION, "labels": {}})["labels"][lbl] = jl
    for bs_key, (st, al) in resumed_extra.items():
        restart_stats[bs_key].extend(st)
        all_ll[bs_key].extend(al)

    def _journal(bs_seed, label, save_dir, fit_idx, val_ll):
        """Record a finished restart in its bootstrap's journal (atomic write)."""
        if not USE_JOURNAL:
            return
        bs_key = (bs_seed, save_dir)
        key = (bs_seed, label, save_dir)
        j = journals.setdefault(bs_key, {"version": JOURNAL_VERSION, "labels": {}})
        e = j["labels"].setdefault(label, {"fp": label_fp.get(key), "fits": {}, "best": None, "cap": 0})
        e["fits"][fit_idx] = {"val_ll": float(val_ll) if np.isfinite(val_ll) else None,
                              "lambda": spec_lambda.get((bs_seed, label, save_dir, fit_idx))}
        e["best"] = best.get(key)
        e["cap"] = cap_hits.get(key, 0)
        j["stats"] = restart_stats[bs_key]
        j["all_ll"] = all_ll[bs_key]
        _atomic_write(_journal_path(save_dir, bs_seed), pickle.dumps(j, protocol=pickle.HIGHEST_PROTOCOL))

    def _finalize(bs_seed, label, save_dir, fit_idx, result):
        val_ll = (result.get("val_ll", -np.inf) if result else -np.inf)
        restart_stats[(bs_seed, save_dir)].append(_restart_stat(label, fit_idx, result))
        if save_all_ll:
            all_ll[(bs_seed, save_dir)].append(dict(label=label, fit_idx=fit_idx,
                                                    val_ll=float(val_ll) if np.isfinite(val_ll) else None))
        sort_key = (val_ll, -(fit_idx if fit_idx is not None else 0))
        key = (bs_seed, label, save_dir)
        if sort_key > best.get(key, (-np.inf, -np.inf, None))[:2]:
            best[key] = (val_ll, -(fit_idx if fit_idx is not None else 0), result)

        if result and result.get("hit_cap", False):
            cap_hits[key] += 1

        _journal(bs_seed, label, save_dir, fit_idx, val_ll)
        _count_done(bs_seed, save_dir, 1)
        return val_ll

    def _count_done(bs_seed, save_dir, n):
        """Deduct n finished (or never-to-run) fits from the bootstrap's
        pending count, and save its best fits once none remain."""
        bs_key = (bs_seed, save_dir)
        remaining[bs_key] -= n

        # ── Save as soon as all fits for this bootstrap are done ──
        if remaining[bs_key] == 0:
            save_path = Path(save_dir) / f"bootstrap_{bs_seed}_best_fits.pkl"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            if save_all_ll:
                _atomic_write(Path(save_dir) / f"bootstrap_{bs_seed}_restart_val_ll.json",
                              json.dumps(all_ll.pop(bs_key, [])).encode())
            _write_restart_stats(Path(save_dir) / f"bootstrap_{bs_seed}_restart_stats.json",
                                 restart_stats.pop(bs_key, []))
            new_results = {}
            for (b, lbl, sd), (vl, _, res) in best.items():
                if b == bs_seed and sd == save_dir:
                    n_cap = cap_hits.get((b, lbl, sd), 0)
                    if not np.isfinite(vl):
                        # Every restart failed or was excluded (val_ll -inf):
                        # store no fit, so it is not mistaken for a real one
                        # downstream and a rerun of this task retries it.
                        res = None
                    if res is not None:
                        res = {**res, "n_cap_hits": n_cap}
                    new_results[lbl] = res
            # Merge with pre-existing (preserves already-complete components)
            existing = {}
            if save_path.exists():
                try:
                    with open(save_path, "rb") as f:
                        existing = pickle.load(f)
                except Exception:
                    existing = {}
            existing.update(new_results)
            _atomic_write(save_path, pickle.dumps(existing))
            # saved: the journal is no longer needed (and must not be replayed
            # for a component count saved as failed, which a rerun retries)
            journals.pop(bs_key, None)
            _journal_path(save_dir, bs_seed).unlink(missing_ok=True)
            components = sorted(existing.keys())
            total_cap = sum(cap_hits.get((bs_seed, lbl, save_dir), 0) for lbl in new_results)
            cap_str = f"  ⚠ {total_cap} cap hits" if total_cap > 0 else ""
            print(f"  ✓ bootstrap {bs_seed} → {save_path.parent.name}  [{', '.join(components)}]{cap_str}")

    def _advance(ukey, bs_seed, label, save_dir, val_ll):
        """Feed a greedy candidate's held-out val_ll to its unit and return
        the unit's next fit spec (None when its search is done). Slots the
        unit skipped are deducted here, since they were counted up front."""
        unit = units[ukey]
        unit.record_result(val_ll)
        nxt = unit.next_spec()
        skipped = unit.take_skipped()
        if skipped:
            _count_done(bs_seed, save_dir, skipped)
        if nxt is None:
            return None
        job, next_fit_idx = nxt
        unit_of[(bs_seed, label, save_dir, next_fit_idx)] = ukey
        spec_lambda[(bs_seed, label, save_dir, next_fit_idx)] = job["kwargs"]["lambdaIndex"]
        return (job, bs_seed, label, save_dir)

    unit_of = dict(seed_unit_key)   # (bs_seed, label, save_dir, fit_idx) → unit key, all candidates

    # Fits done before a kill (journal) or skipped while replaying a search:
    # deduct them now -- a bootstrap they complete is saved here.
    for (b, sd), n in n_replayed.items():
        if n:
            _count_done(b, sd, n)
    if not fit_specs:
        print("All remaining fits were already journaled — results saved.")
        return

    if device == "gpu" and is_greedy_run:
        # ── GPU + greedy: one batched run_gpu call per round ──
        # Each unit's next candidate depends only on its own previous
        # candidate's held-out val_ll, so running every unit's k-th candidate
        # together gives the same candidates and accept/reject decisions as
        # the CPU path's rolling frontier below (at most 1 + max n_slots
        # rounds; later rounds shrink to the q2 searches).
        from src.assay_calibration.fit_utils.jax_batch.interop import run_gpu
        frontier = fit_specs
        n_round = 0
        while frontier:
            n_round += 1
            print(f"  greedy round {n_round}: {len(frontier)} fits", flush=True)
            next_frontier = []
            for bs_seed, label, save_dir, fit_idx, result in run_gpu(frontier, use_gpu_init=False):
                val_ll = _finalize(bs_seed, label, save_dir, fit_idx, result)
                ukey = unit_of.get((bs_seed, label, save_dir, fit_idx))
                if ukey is not None:
                    nxt = _advance(ukey, bs_seed, label, save_dir, val_ll)
                    if nxt is not None:
                        next_frontier.append(nxt)
            frontier = next_frontier
        return

    if device == "gpu" or not is_greedy_run:
        # Original flat submit-all-then-collect path, byte-for-byte
        # unchanged (including for greedy=False mv/univariate jobs, which
        # never populate `units`).
        if device == "gpu":
            from src.assay_calibration.fit_utils.jax_batch.interop import run_gpu
            # gpu_init="cpu" (default): each fit starts from exactly the
            # initialization the CPU path uses (interop._init_cfusn ->
            # kmeans_init_mv), so the GPU path reproduces the CPU path up to
            # floating-point order. "gpu": jax_batch's batched init -- a
            # different, deterministic k-means that gives every restart of a
            # bootstrap the same clustering and can fail on a singular cluster.
            results_iter = run_gpu(fit_specs, use_gpu_init=(gpu_init == "gpu"))
        else:
            def _cpu_results():
                with concurrent.futures.ProcessPoolExecutor(max_workers=n_cpus) as ex:
                    futures = [ex.submit(_run_one_fit, spec) for spec in fit_specs]
                    for fut in concurrent.futures.as_completed(futures):
                        try:
                            yield fut.result()
                        except Exception as e:
                            print(f"  Future raised: {e}")
            results_iter = _cpu_results()

        for bs_seed, label, save_dir, fit_idx, result in results_iter:
            _finalize(bs_seed, label, save_dir, fit_idx, result)
        return

    # ── CPU + greedy: event-driven rolling frontier over one persistent pool ──
    # Not a hard round barrier: each unit advances independently as its own
    # jobs complete, so a short search (small K) doesn't stall behind a long
    # one (large K) and CPU utilization stays high across the whole task,
    # while every candidate still only depends on that SAME unit's own prior
    # result, never on any other unit's.
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_cpus) as ex:
        pending: dict = {}   # future → its fit spec
        for spec in fit_specs:
            pending[ex.submit(_run_one_fit, spec)] = spec

        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                spec = pending.pop(fut)
                try:
                    bs_seed, label, save_dir, fit_idx, result = fut.result()
                except Exception as e:
                    # the pool itself failed (fit errors are caught in
                    # _run_one_fit): count it as a failed fit, so the
                    # bootstrap's pending count still reaches zero
                    print(f"  Future raised: {e}")
                    full_job, bs_seed, label, save_dir = spec
                    fit_idx, result = full_job.get("fit_idx"), None
                val_ll = _finalize(bs_seed, label, save_dir, fit_idx, result)
                ukey = unit_of.get((bs_seed, label, save_dir, fit_idx))
                if ukey is None:
                    continue
                nxt = _advance(ukey, bs_seed, label, save_dir, val_ll)
                if nxt is not None:
                    pending[ex.submit(_run_one_fit, nxt)] = nxt


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir")
    parser.add_argument("array_idx", type=int,
                        help="Array task index, or start index when --end is given.")
    parser.add_argument("--end", type=int, default=None,
                        help="If given, run array indices array_idx..end inclusive "
                             "in a single process (keeps JAX JIT cache alive across "
                             "tasks — critical for GPU runs to avoid per-task recompilation).")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                        help="cpu (default): existing per-job ProcessPoolExecutor path. "
                             "gpu: batch jobs through jax_batch and run on GPU "
                             "(see hpc/submit_array_gpu.sh).")
    parser.add_argument("--gpu-init", choices=["cpu", "gpu"], default="cpu",
                        help="Initialization for --device gpu. cpu (default): the CPU "
                             "path's own kmeans init per fit, so results match the CPU "
                             "path. gpu: jax_batch's batched init (faster, but a different "
                             "algorithm with different, sometimes failing, starts).")
    parser.add_argument("--layout", default=None,
                        help="Task layout JSON from hpc/make_layout.py (submit_array.sh passes "
                             "it when TASKS is set): array_idx then indexes the layout's tasks. "
                             "Default: the array files' own layout.")
    args = parser.parse_args()
    if args.end is not None:
        for idx in range(args.array_idx, args.end + 1):
            run_array_task(args.output_dir, idx, device=args.device, gpu_init=args.gpu_init,
                           layout=args.layout)
    else:
        run_array_task(args.output_dir, args.array_idx, device=args.device, gpu_init=args.gpu_init,
                       layout=args.layout)

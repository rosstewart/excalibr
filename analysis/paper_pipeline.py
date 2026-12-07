"""
Shared layer for the paper-reproduction pipelines (ExCALIBR-MV, consequence
paper, LABEL-seq). A paper driver declares its analysis as Stages; this
module decides which are stale, reruns only those (and what depends on
them), records what each build used, and exports the paper's generated
files into its four_paper_planning/<paper>/ folder.

A stage is stale when, since its last successful run:
  - its inputs changed (size + mtime of each path, or of every file matching
    (directory, glob)); `inputs` may be a callable, resolved just before the
    stage's key is computed, so a picks file can decide which fit roots count;
  - its code changed (module objects, functions or file paths, hashed as in
    analysis.step_cache);
  - its params changed (any repr-able value: picks, percentiles, flags);
  - an upstream stage's outputs changed (content hash; a stage rerun with
    identical outputs leaves its downstream fresh);
  - one of its outputs is missing or was changed since the build.
Inputs up to 64 MB are hashed by content, larger ones by size + mtime.

State lives in <state_path> (JSON). Each record holds the key components, so
--status can say *why* a stage is stale.

    from analysis.paper_pipeline import Stage, Pipeline, cli
    stages = [
        Stage("merge", run=merge, inputs=lambda: picked_roots(), code=[paper_models],
              params=picks, outputs=[FINAL / "conditions.json"]),
        Stage("tables", run=tables, deps=["merge"], code=[report], outputs=[GEN / "tables"]),
    ]
    cli(Pipeline("mv", stages, state_path=GEN / "pipeline_state.json"))

CLI (cli()): --status, --build [STAGE ...], --force STAGE ..., --dry-run,
--strict (sets EXCALIBR_STRICT=1 so ManuscriptRegistry fails on stale or
missing inputs and unregistered macros).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from analysis.step_cache import _code_hash, fingerprint

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_HUB = REPO_ROOT / "four_paper_planning"


@dataclass
class Stage:
    name: str
    run: Callable[[], Any]
    inputs: Any = ()            # paths / (dir, glob) tuples, or a callable returning them
    code: Sequence = ()         # modules, functions or file paths
    params: Any = None          # anything with a stable repr
    outputs: Sequence = ()      # files or directories the stage writes
    deps: Sequence[str] = ()    # upstream stage names
    doc: str = ""
    always: bool = False        # rerun on every build (e.g. a compile check)
    # run may take one argument: the list of reasons the stage is rerun

    def resolved_inputs(self) -> List:
        items = self.inputs() if callable(self.inputs) else self.inputs
        return list(items or ())


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _newest_mtime(items: Iterable) -> Optional[float]:
    """Newest mtime over paths and (dir, glob) items; None if none exist."""
    best = None
    for item in items:
        if isinstance(item, tuple):
            root, pattern = Path(item[0]), item[1]
            files = [p for p in root.glob(pattern) if p.is_file()] if root.exists() else []
        else:
            files = [Path(item)] if Path(item).exists() else []
        for p in files:
            m = p.stat().st_mtime
            best = m if best is None or m > best else best
    return best


CONTENT_HASH_MAX = 64 << 20  # inputs up to 64 MB are hashed by content, larger ones by size + mtime


def inputs_digest(items: Iterable) -> str:
    """Hash of the inputs: content for files up to CONTENT_HASH_MAX (a
    rewritten but identical file is unchanged), size + mtime for larger ones;
    (dir, glob) items expand to their files."""
    h = hashlib.sha256()
    for item in items:
        if isinstance(item, tuple):
            root, pattern = Path(item[0]), item[1]
            files = sorted(p for p in root.glob(pattern) if p.is_file()) if root.exists() else []
            h.update(f"{root}|{pattern}|{len(files)}".encode())
        else:
            files = [Path(item)]
        for p in files:
            if not p.exists():
                h.update(f"missing:{p}".encode())
            elif p.stat().st_size <= CONTENT_HASH_MAX:
                h.update(str(p).encode())
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            else:
                h.update(fingerprint([p]).encode())
    return h.hexdigest()[:20]


def outputs_digest(paths: Iterable) -> str:
    """Content hash of output files (so a stage that rewrites identical files
    does not make its downstream stale); directories by the stat of their
    files, recursively."""
    h = hashlib.sha256()
    for p in map(Path, paths):
        if p.is_dir():
            h.update(fingerprint([(p, "**/*")]).encode())
        elif p.exists():
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(f"missing:{p}".encode())
    return h.hexdigest()[:20]


def _output_mtime(path: Path) -> Optional[float]:
    """mtime of a file; for a directory, the oldest of its direct files (the
    stage rewrote the whole directory), or the directory itself if empty."""
    if not path.exists():
        return None
    if path.is_dir():
        files = [p.stat().st_mtime for p in path.iterdir() if p.is_file()]
        return min(files) if files else path.stat().st_mtime
    return path.stat().st_mtime


class Pipeline:
    def __init__(self, name: str, stages: Sequence[Stage], state_path: Path):
        self.name = name
        self.stages: Dict[str, Stage] = {}
        for s in stages:
            if s.name in self.stages:
                raise ValueError(f"duplicate stage {s.name}")
            for d in s.deps:
                if d not in self.stages:
                    raise ValueError(f"stage {s.name}: dependency {d} must be declared before it")
            self.stages[s.name] = s
        self.state_path = Path(state_path)
        self.state: Dict[str, Dict[str, Any]] = (
            json.loads(self.state_path.read_text()) if self.state_path.exists() else {})

    # -- keys -------------------------------------------------------------------
    def components(self, stage: Stage) -> Dict[str, str]:
        return {
            "inputs": inputs_digest(stage.resolved_inputs()),
            "code": _code_hash(stage.code),
            "params": _hash(repr(stage.params)),
            # upstream outputs' content (or the upstream key when it declares none)
            "upstream": _hash([self.state.get(d, {}).get("outputs_digest") or self.state.get(d, {}).get("key")
                               for d in stage.deps]),
        }

    @staticmethod
    def key_of(comp: Dict[str, str]) -> str:
        return _hash([comp[k] for k in ("inputs", "code", "params", "upstream")])

    # -- staleness --------------------------------------------------------------
    def reasons(self, stage: Stage, stale_upstream: Iterable[str] = ()) -> List[str]:
        why = [f"upstream {d} stale" for d in stage.deps if d in set(stale_upstream)]
        rec = self.state.get(stage.name)
        if stage.always:
            why.append("always rerun")
        if rec is None:
            return why + ["never built"]
        comp = self.components(stage)
        why += [f"{k} changed" for k in ("inputs", "code", "params", "upstream")
                if rec.get("components", {}).get(k) != comp[k]]
        missing = [str(o) for o in stage.outputs if not Path(o).exists()]
        why += [f"missing output {o}" for o in missing]
        if not missing and rec.get("outputs_digest") and outputs_digest(stage.outputs) != rec["outputs_digest"]:
            why.append("outputs changed since the build")
        return why

    def order(self, targets: Optional[Sequence[str]] = None) -> List[str]:
        """Stage names in declaration (topological) order; with targets, only
        those and their upstream closure."""
        if not targets:
            return list(self.stages)
        need, todo = set(), list(targets)
        while todo:
            n = todo.pop()
            if n not in self.stages:
                raise SystemExit(f"unknown stage {n}; choices: {', '.join(self.stages)}")
            if n not in need:
                need.add(n)
                todo.extend(self.stages[n].deps)
        return [n for n in self.stages if n in need]

    def status(self, targets=None) -> List[tuple]:
        rows, stale = [], set()
        for n in self.order(targets):
            why = self.reasons(self.stages[n], stale)
            if why:
                stale.add(n)
            rec = self.state.get(n, {})
            rows.append((n, "STALE" if why else "fresh", rec.get("built", "-"), "; ".join(why)))
        return rows

    def print_status(self, targets=None):
        rows = self.status(targets)
        w = max(len(r[0]) for r in rows)
        print(f"{self.name} pipeline  (state: {self.state_path})")
        for n, st, built, why in rows:
            print(f"  {n:<{w}}  {st:<5}  {built:<19}  {why}")
        return rows

    # -- build ------------------------------------------------------------------
    def _save(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        tmp.replace(self.state_path)

    def build(self, targets=None, force: Sequence[str] = (), dry_run=False, keep_going=False) -> bool:
        stale, ok = set(), True
        for n in self.order(targets):
            s = self.stages[n]
            # a rerun upstream stage matters only if its outputs changed, which
            # the "upstream" component sees; dry runs predict from the stale set
            why = self.reasons(s, stale if dry_run else ())
            if n in force:
                why = why + ["forced"]
            if not why:
                print(f"[{self.name}] {n}: fresh")
                continue
            stale.add(n)
            print(f"[{self.name}] {n}: {'would run' if dry_run else 'running'} ({'; '.join(why)})")
            if dry_run:
                continue
            t0 = time.time()
            try:
                # a run function with a parameter receives the reasons, e.g. to
                # drop its own skip-if-exists caches when its code changed
                s.run(why) if inspect.signature(s.run).parameters else s.run()
            except Exception:  # record the failure, stop (or continue with independent stages)
                traceback.print_exc()
                self.state.setdefault(n, {})["failed"] = _dt.datetime.now().isoformat(timespec="seconds")
                self.state[n].pop("key", None)
                self._save()
                ok = False
                if not keep_going:
                    return False
                continue
            missing = [str(o) for o in s.outputs if not Path(o).exists()]
            if missing:
                print(f"[{self.name}] {n}: FAILED, outputs not written: {missing}")
                ok = False
                if not keep_going:
                    return False
                continue
            comp = self.components(s)
            self.state[n] = {"key": self.key_of(comp), "components": comp,
                             "outputs_digest": outputs_digest(s.outputs) if s.outputs else None,
                             "built": _dt.datetime.now().isoformat(timespec="seconds"),
                             "seconds": round(time.time() - t0, 1),
                             "outputs": [str(o) for o in s.outputs]}
            self._save()
            print(f"[{self.name}] {n}: done ({time.time() - t0:.0f}s)")
        return ok

    def provenance(self) -> Dict[str, Any]:
        """Stage keys and build times, for a build manifest."""
        return {n: {k: self.state.get(n, {}).get(k) for k in ("key", "built")} for n in self.stages}


# -- helpers for drivers ------------------------------------------------------
def run_module(module: str, args: Sequence[str] = (), env: Optional[Dict[str, str]] = None,
               cwd: Path = REPO_ROOT, log: Optional[Path] = None):
    """`nice -n 19 python -m module args` in a fresh process (for stages whose
    settings are read at import time, e.g. MV_EXTRA_SAMPLE). Raises on failure."""
    full_env = {**os.environ, **(env or {}), "PYTHONPATH": str(REPO_ROOT)}
    cmd = ["nice", "-n", "19", sys.executable, "-m", module, *map(str, args)]
    print("  $", " ".join(f"{k}={v}" for k, v in (env or {}).items()), " ".join(cmd[3:]))
    if log is None:
        subprocess.run(cmd, env=full_env, cwd=cwd, check=True)
    else:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as fh:
            subprocess.run(cmd, env=full_env, cwd=cwd, check=True, stdout=fh, stderr=subprocess.STDOUT)


def copy_figure(src: Path, dest: Path) -> Path:
    """Copy a figure as a real file (resolving symlinks), so the paper folder
    can be uploaded to Overleaf as is."""
    src, dest = Path(src).resolve(), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        dest.unlink()
    shutil.copy2(src, dest)
    return dest


def compile_check(tex_dir: Path, docs: Sequence[str], out_dir: Path) -> Dict[str, Dict[str, int]]:
    """Compile documents (e.g. ["ExCALIBR_MV", "ExCALIBR_MV_supp", "ExCALIBR_MV"])
    in a scratch copy of tex_dir with Tectonic (conda env `latex`), so nothing
    is written next to the sources except each document's .aux (needed by
    xr's \\externaldocument). Returns per-document counts of errors, undefined
    references/citations and multiply defined labels."""
    tex_dir, out_dir = Path(tex_dir), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    skip = shutil.ignore_patterns("*.pdf", "*.zip", "*.log", "*.bbl", "*.bcf")
    top = str(tex_dir.resolve())
    # leave out top-level build products (and PDFs of documents), keep figure PDFs
    shutil.copytree(tex_dir, out_dir, symlinks=False,
                    ignore=lambda d, names: skip(d, names) if str(Path(d).resolve()) == top else set())
    env_path = f"{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}"
    result = {}
    for doc in docs:
        cmd = (f"source activate latex >/dev/null 2>&1; nice -n 19 tectonic -X compile --keep-logs "
               f"--keep-intermediates {doc}.tex > {doc}.tectonic.txt 2>&1")
        subprocess.run(["bash", "-c", cmd], cwd=out_dir, env={**os.environ, "PATH": env_path})
    for doc in dict.fromkeys(docs):
        txt = (out_dir / f"{doc}.tectonic.txt").read_text(errors="replace") \
            if (out_dir / f"{doc}.tectonic.txt").exists() else ""
        log = (out_dir / f"{doc}.log").read_text(errors="replace") if (out_dir / f"{doc}.log").exists() else ""
        result[doc] = {"errors": sum(l.startswith("error") for l in txt.splitlines()),
                       "undefined": sum("undefined" in l for l in log.splitlines()),
                       "multiply_defined": sum("multiply defined" in l for l in log.splitlines()),
                       "pdf": int((out_dir / f"{doc}.pdf").exists())}
        aux = out_dir / f"{doc}.aux"
        if aux.exists():
            shutil.copy2(aux, tex_dir / aux.name)
    return result


def cli(pipeline: Pipeline, argv: Optional[Sequence[str]] = None,
        extra: Optional[Callable[[argparse.ArgumentParser], None]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=f"{pipeline.name} paper pipeline")
    ap.add_argument("--status", action="store_true", help="list stages, stale ones with the reason")
    ap.add_argument("--build", nargs="*", metavar="STAGE",
                    help="rebuild stale stages (all, or these and their upstream)")
    ap.add_argument("--force", nargs="+", default=[], metavar="STAGE", help="rerun these even if fresh")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue past a failed stage")
    ap.add_argument("--strict", action="store_true",
                    help="fail on stale/missing inputs and unregistered macros (EXCALIBR_STRICT=1)")
    if extra:
        extra(ap)
    args = ap.parse_args(argv)
    if args.strict:
        os.environ["EXCALIBR_STRICT"] = "1"
    if args.build is None and not args.force:
        pipeline.print_status()
        return args
    ok = pipeline.build(args.build or None, force=args.force, dry_run=args.dry_run,
                        keep_going=args.keep_going)
    pipeline.print_status(args.build or None)
    if not ok:
        raise SystemExit(1)
    return args

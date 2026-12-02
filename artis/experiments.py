"""Experiment grid and runner. Finished runs are skipped, so it can be re-run across Kaggle sessions.

Groups:
  phase1    PointNet++ and DGCNN, T1 and T2, patient-level split        (12 runs)
  phase2    GNN on mesh edges vs the same GNN on a kNN graph, T1 and T2 (12 runs)
  leakage   DGCNN, leak_clean vs leak_sibling arms                      (6 runs per task)
  scansplit DGCNN on a naive scan-level random split                    (3 runs per task)

    python -m artis.experiments --processed data/processed --runs runs --group phase1 --max-hours 11

With two GPUs, start one process per GPU with --shard 0 2 and --shard 1 2
(CUDA_VISIBLE_DEVICES=0 / 1); each takes every second unfinished run.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from .logutil import log_to, save_environment
from .train import RunConfig, run

SEEDS = (0, 1, 2)
GROUPS = ("phase1", "phase2", "leakage", "scansplit")


def grid(group: str, seeds=SEEDS, leak_tasks=("t2",), leak_model: str = "dgcnn") -> list[dict]:
    """Run specs (model, task, split, seed) for a group."""
    if group == "all":
        return [r for g in GROUPS for r in grid(g, seeds, leak_tasks, leak_model)]
    specs = []
    for seed in seeds:
        if group == "phase1":
            specs += [dict(model=m, task=t, split="patient", seed=seed)
                      for m in ("pointnet2", "dgcnn") for t in ("t1", "t2")]
        elif group == "phase2":
            specs += [dict(model=m, task=t, split="patient", seed=seed)
                      for m in ("gnn_mesh", "gnn_knn") for t in ("t1", "t2")]
        elif group == "leakage":
            specs += [dict(model=leak_model, task=t, split=s, seed=seed)
                      for t in leak_tasks for s in ("leak_clean", "leak_sibling")]
        elif group == "scansplit":
            specs += [dict(model=leak_model, task=t, split="scan", seed=seed) for t in leak_tasks]
        else:
            raise ValueError(f"unknown group {group!r}")
    return specs


def import_runs(src: Path, runs_dir: Path) -> int:
    """Copy finished runs (those with result.json) from an earlier session's output."""
    n = 0
    for res in Path(src).glob("*/result.json"):
        dst = Path(runs_dir) / res.parent.name
        if not (dst / "result.json").exists():
            shutil.copytree(res.parent, dst, dirs_exist_ok=True)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--group", nargs="+", default=["phase1"], choices=[*GROUPS, "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--leak-tasks", nargs="+", default=["t2"], choices=["t1", "t2"])
    ap.add_argument("--leak-model", default="dgcnn")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-scans", type=int, default=0, help="smoke tests only")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="do not start a run that would likely end after this many hours (0 = no limit)")
    ap.add_argument("--import-runs", type=Path, nargs="*", default=[],
                    help="folders with finished runs from earlier sessions to copy in first")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"),
                    help="run only every COUNT-th unfinished run, starting at INDEX (one process per GPU)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.runs.mkdir(parents=True, exist_ok=True)
    save_environment(a.runs / f"environment_shard{a.shard[0]}.json")
    with log_to(a.runs / f"runner_shard{a.shard[0]}.log", "experiment runner"):
        _main(a)


def _main(a: argparse.Namespace) -> None:
    for src in a.import_runs:
        print(f"imported {import_runs(src, a.runs)} finished runs from {src}")
    specs = [s for g in a.group for s in grid(g, tuple(a.seeds), tuple(a.leak_tasks), a.leak_model)]
    cfgs = [RunConfig(**s, epochs=a.epochs, batch_size=a.batch_size, num_workers=a.num_workers,
                      max_scans=a.max_scans) for s in specs]
    todo = [c for c in cfgs if not (a.runs / c.name / "result.json").exists()]
    index, count = a.shard
    todo = todo[index::count]
    print(f"{len(cfgs)} runs in grid, {len(cfgs) - len(todo)} finished or in another shard, {len(todo)} to do here")
    for c in todo:
        print("  ", c.name)
    if a.dry_run:
        return
    t_start, durations = time.time(), []
    for c in todo:
        elapsed = (time.time() - t_start) / 3600
        expected = max(durations) / 3600 if durations else 0
        if a.max_hours and elapsed + expected > a.max_hours:
            print(f"Stopping: {elapsed:.2f} h used, next run would need ~{expected:.2f} h. Re-run to continue.")
            break
        t0 = time.time()
        run(c, a.processed, a.runs)
        durations.append(time.time() - t0)
    print(f"Runner finished after {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()

"""Phase 3 on finished patient-split runs: robustness, explainability, calibration, source proxy.

Each (analysis, run) result is saved as JSON under <out>/<analysis>/ and skipped when it
already exists, so the script can be re-run across Kaggle sessions. Tables (CSV) are
rebuilt from those files at the end. Everything printed goes to <out>/phase3.log.

    python -m artis.phase3 --runs runs --processed data/processed --out results/phase3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kruskal

from .config import NUM_CLASSES
from .corrupt import LEVELS, corrupt
from .data import coord_scale, load_scans
from .explain import channel_importance, explain_scans, scan_score
from .logutil import log_to, save_environment
from .calibrate import calibrate_run
from .predict import predict_scan
from .train import load_trained

PARTS = ("robustness", "explain", "calibration", "source")


def _runs(runs_dir: Path, seeds, tasks) -> list[Path]:
    out = []
    for f in sorted(Path(runs_dir).glob("patient__*/result.json")):
        c = json.loads(f.read_text())["config"]
        if c["seed"] in seeds and c["task"] in tasks:
            out.append(f.parent)
    return out


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.rename(path)


def robustness(run_dir: Path, processed: Path, device, max_scans: int) -> dict:
    cfg, model, split = load_trained(run_dir, device)
    scale = coord_scale(processed)
    scans = load_scans(processed, split["test"][:max_scans] if max_scans else split["test"])
    C = NUM_CLASSES[cfg.task]
    rows = []
    for kind, levels in LEVELS.items():
        for level in levels:
            vals = []
            for i, s in enumerate(scans):
                cs = corrupt(s, kind, level, seed=1000 * i + 7)
                torch.manual_seed(i)
                prob = predict_scan(model, cfg.model, cs, scale, C, device, 1, cfg.npoints)
                vals.append(scan_score(prob, cs, cfg.task))
            rows.append({"kind": kind, "level": level, "score": float(np.nanmean(vals)),
                         "score_sd": float(np.nanstd(vals)), "n_scans": len(scans)})
            print(f"  robustness {run_dir.name} {kind}={level}: {rows[-1]['score']:.4f}", flush=True)
    return {"config": cfg.__dict__, "rows": rows}


def explain(run_dir: Path, processed: Path, device, max_scans: int, explain_scans_n: int, ig_steps: int,
            gnnexplainer_epochs: int, maps_dir: Path) -> dict:
    cfg, model, split = load_trained(run_dir, device)
    scale = coord_scale(processed)
    test = split["test"]
    ci = channel_importance(model, cfg, load_scans(processed, test[:max_scans] if max_scans else test), scale, device)
    out = {"config": cfg.__dict__, "channels": ci, "attribution": [], "maps": None}
    if cfg.task == "t1":  # attribution maps explain the tooth/gingiva decision at the margin
        rows, maps = explain_scans(model, cfg, load_scans(processed, test[:explain_scans_n]), scale, device,
                                   ig_steps, gnnexplainer_epochs)
        out["attribution"] = rows
        if maps:
            out["maps"] = f"{run_dir.name}_maps.npz"
            np.savez_compressed(maps_dir / out["maps"], **{k: np.asarray(v) for k, v in maps.items()})
    return out


def calibration(run_dir: Path, processed: Path, device, passes: int) -> dict:
    cfg, model, split = load_trained(run_dir, device)
    scale = coord_scale(processed)
    res = calibrate_run(model, cfg.model, cfg.task, load_scans(processed, split["val"]),
                        load_scans(processed, split["test"]), scale, device, passes, cfg.npoints)
    return {"config": cfg.__dict__, **res}


def _kruskal(groups: list[np.ndarray]) -> float | None:
    groups = [g for g in groups if len(g)]
    try:
        return float(kruskal(*groups).pvalue) if len(groups) > 1 else None
    except ValueError:  # e.g. all values identical
        return None


def source_proxy(processed: Path, runs_dir: Path) -> dict:
    """Do scan properties (and test scores) differ between the seven zip parts?"""
    m = pd.read_csv(Path(processed) / "manifest.csv", dtype={"patient_id": str, "scan_id": str})
    if "zip_part" not in m:
        return {"available": False, "reason": "manifest has no zip_part column (re-run preprocessing)"}
    props = [p for p in ("n_vertices_raw", "density_raw", "mean_edge_len", "area_raw", "max_radius") if p in m]
    per_part = m.groupby("zip_part")[props].median()
    per_part["n_scans"] = m.groupby("zip_part").size()
    tests = {p: _kruskal([g[p].dropna().to_numpy() for _, g in m.groupby("zip_part")]) for p in props}
    scans = []
    for f in sorted(Path(runs_dir).glob("patient__*/test_scans.csv")):
        c = json.loads((f.parent / "config.json").read_text())
        d = pd.read_csv(f, dtype={"patient_id": str}).merge(m[["scan_id", "zip_part"]], on="scan_id")
        d["model"], d["task"], d["seed"] = c["model"], c["task"], c["seed"]
        d["score"] = d["miou"] if c["task"] == "t2" else d["tooth_iou"]
        scans.append(d)
    perf, perf_tests = [], {}
    if scans:
        d = pd.concat(scans, ignore_index=True)
        perf = (d.groupby(["model", "task", "seed", "zip_part"]).score.agg(["mean", "size"]).reset_index()
                .rename(columns={"mean": "score", "size": "n"}).to_dict("records"))
        perf_tests = {f"{mdl}/{task}": _kruskal([x.score.dropna().to_numpy() for _, x in g.groupby("zip_part")])
                      for (mdl, task), g in d.groupby(["model", "task"])}
    return {"available": True, "per_part": per_part.reset_index().to_dict("records"), "kruskal_p": tests,
            "performance": perf, "performance_kruskal_p": perf_tests,
            "note": "p-values are uncorrected for multiple comparisons; zip parts are only a possible proxy "
                    "for acquisition source, nothing in the data says how parts were formed."}


# --- tables -------------------------------------------------------------------------

def build_tables(out: Path) -> dict[str, pd.DataFrame]:
    tables = {}
    rows = []
    for f in sorted((out / "robustness").glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        rows += [{"model": c["model"], "task": c["task"], "seed": c["seed"], **x} for x in r["rows"]]
    if rows:
        tables["robustness"] = pd.DataFrame(rows)
    ch, at = [], []
    for f in sorted((out / "explain").glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        ch += [{"model": c["model"], "task": c["task"], "seed": c["seed"], **x} for x in r["channels"]]
        at += [{"model": c["model"], "task": c["task"], "seed": c["seed"], **x} for x in r["attribution"]]
    if ch:
        tables["channels"] = pd.DataFrame(ch)
    if at:
        tables["attribution"] = pd.DataFrame(at)
    cal, grp, dist = [], [], []
    for f in sorted((out / "calibration").glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        key = {"model": c["model"], "task": c["task"], "seed": c["seed"]}
        cal.append({**key, "ece": r["ece"], "accuracy": r["accuracy"], "coverage_0.05": r["coverage_0.05"],
                    "set_size_0.05": r["set_size_0.05"], "coverage_0.1": r["coverage_0.1"],
                    "set_size_0.1": r["set_size_0.1"]})
        grp += [{**key, **{k: v for k, v in g.items() if k != "reliability"}} for g in r["groups"]]
        dist += [{**key, **d} for d in r["distance"]]
    if cal:
        tables["calibration"] = pd.DataFrame(cal)
        tables["calibration_groups"] = pd.DataFrame(grp)
        tables["calibration_distance"] = pd.DataFrame(dist)
    for name, t in tables.items():
        t.to_csv(out / f"table_{name}.csv", index=False)
    return tables


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    ap.add_argument("--tasks", nargs="+", default=["t1", "t2"], choices=["t1", "t2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="seeds for robustness and explainability")
    ap.add_argument("--calib-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-scans", type=int, default=100, help="test scans for robustness / channel ablation")
    ap.add_argument("--explain-scans", type=int, default=4, help="test scans for attribution maps")
    ap.add_argument("--ig-steps", type=int, default=24)
    ap.add_argument("--gnnexplainer-epochs", type=int, default=100)
    ap.add_argument("--calib-passes", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=0, help="stop starting new jobs after this (0 = no limit)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    maps_dir = a.out / "explain"
    maps_dir.mkdir(parents=True, exist_ok=True)
    save_environment(a.out / "environment.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with log_to(a.out / "phase3.log", "phase 3"):
        t0 = time.time()
        jobs = []
        if "robustness" in a.parts:
            jobs += [("robustness", r, lambda r=r: robustness(r, a.processed, device, a.max_scans))
                     for r in _runs(a.runs, a.seeds, a.tasks)]
        if "explain" in a.parts:
            jobs += [("explain", r, lambda r=r: explain(r, a.processed, device, a.max_scans, a.explain_scans,
                                                         a.ig_steps, a.gnnexplainer_epochs, maps_dir))
                     for r in _runs(a.runs, a.seeds, a.tasks)]
        if "calibration" in a.parts:
            jobs += [("calibration", r, lambda r=r: calibration(r, a.processed, device, a.calib_passes))
                     for r in _runs(a.runs, a.calib_seeds, a.tasks)]
        print(f"{len(jobs)} phase-3 jobs on {device}")
        for part, run_dir, job in jobs:
            dest = a.out / part / f"{run_dir.name}.json"
            if dest.exists():
                continue
            if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
                print("time budget used; re-run to continue")
                break
            t1 = time.time()
            print(f"[{part}] {run_dir.name} ...", flush=True)
            _save(dest, job())
            print(f"[{part}] {run_dir.name} done in {time.time() - t1:.0f}s", flush=True)
        if "source" in a.parts:
            _save(a.out / "source_proxy.json", source_proxy(a.processed, a.runs))
        tables = build_tables(a.out)
        print("tables:", {k: len(v) for k, v in tables.items()})
        from .plots_phase3 import make_all

        make_all(a.out, a.processed)


if __name__ == "__main__":
    main()

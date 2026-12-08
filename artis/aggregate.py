"""Collect finished runs into tables and a markdown report.

    python -m artis.aggregate --runs runs --out results [--processed data/processed --splits data/splits]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import TOOTH_TYPES
from .logutil import log_to, save_environment

METRICS = ["tooth_iou", "tooth_dice", "miou", "margin_assd", "margin_hd95"]
MODEL_ORDER = ["pointnet2", "dgcnn", "gnn_mesh", "gnn_knn"]
MODEL_LABEL = {"pointnet2": "PointNet++", "dgcnn": "DGCNN", "gnn_mesh": "GNN (mesh edges)",
               "gnn_knn": "GNN (kNN graph)"}


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(runs_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        row = {"run": r["name"], "model": c["model"], "task": c["task"], "split": c["split"], "seed": c["seed"],
               "epochs": c["epochs"], "n_train": r["n_train"], "n_test": r["n_test"], "best_epoch": r["best_epoch"],
               "seconds_per_epoch": r["seconds_per_epoch"], "pooled_miou": r["pooled"].get("miou")}
        for k, v in r["test"].items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v["mean"], v["ci_low"], v["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_scan(runs_dir: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(Path(runs_dir).glob("*/test_scans.csv")):
        if not (f.parent / "result.json").exists():
            continue
        c = json.loads((f.parent / "config.json").read_text())
        d = pd.read_csv(f, dtype={"patient_id": str})
        d["model"], d["task"], d["split"], d["seed"] = c["model"], c["task"], c["split"], c["seed"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _pm(s: pd.Series) -> str:
    s = s.dropna()
    if s.empty:
        return "–"
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def _main_metric(task: str) -> str:
    return "tooth_iou" if task == "t1" else "miou"


def table_models(df: pd.DataFrame) -> pd.DataFrame:
    """Patient-level split: mean ± sd over seeds."""
    d = df[df.split == "patient"]
    rows = []
    for (task, model), g in d.groupby(["task", "model"]):
        row = {"task": task.upper(), "model": MODEL_LABEL.get(model, model), "seeds": len(g)}
        for m in METRICS:
            if m in g:
                row[m] = _pm(g[m])
        rows.append((MODEL_ORDER.index(model) if model in MODEL_ORDER else 99, row))
    rows.sort(key=lambda t: (t[1]["task"], t[0]))
    return pd.DataFrame([r for _, r in rows])


def paired_diff(df: pd.DataFrame, split_a: str, split_b: str, model_a: str | None = None,
                model_b: str | None = None) -> pd.DataFrame:
    """Per (task, seed): metric(b) - metric(a), with a/b defined by split and/or model."""
    rows = []
    for task in sorted(df.task.unique()):
        m = _main_metric(task)
        a = df[(df.task == task) & (df.split == split_a) & ((df.model == model_a) if model_a else True)]
        b = df[(df.task == task) & (df.split == split_b) & ((df.model == model_b) if model_b else True)]
        j = a[["seed", m]].merge(b[["seed", m]], on="seed", suffixes=("_a", "_b"))
        for _, r in j.iterrows():
            rows.append({"task": task, "seed": int(r.seed), "metric": m, "a": r[f"{m}_a"], "b": r[f"{m}_b"],
                         "diff": r[f"{m}_b"] - r[f"{m}_a"]})
    return pd.DataFrame(rows)


def summarize_diff(d: pd.DataFrame, label_a: str, label_b: str) -> pd.DataFrame:
    rows = []
    for task, g in d.groupby("task"):
        rows.append({"task": task.upper(), "metric": g.metric.iloc[0], "seeds": len(g),
                     label_a: _pm(g.a), label_b: _pm(g.b), f"{label_b} − {label_a}": _pm(g["diff"]),
                     "seeds with diff > 0": f"{int((g['diff'] > 0).sum())}/{len(g)}"})
    return pd.DataFrame(rows)


def table_tooth_types(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(runs_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if c["task"] != "t2" or c["split"] != "patient" or not r.get("tooth_types"):
            continue
        for tt in TOOTH_TYPES:
            rows.append({"model": c["model"], "seed": c["seed"], "type": tt, **r["tooth_types"][tt]})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    out = []
    for model in [m for m in MODEL_ORDER if m in set(d.model)]:
        g = d[d.model == model]
        out.append({"model": MODEL_LABEL[model],
                    **{f"{tt} IoU": _pm(g[g.type == tt].iou) for tt in TOOTH_TYPES},
                    **{f"{tt} recall": _pm(g[g.type == tt].recall) for tt in TOOTH_TYPES}})
    return pd.DataFrame(out)


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_No finished runs for this table yet._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_report(runs_dir: Path, out: Path, figures: list[str] | None = None, leak_model: str = "dgcnn") -> str:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(runs_dir)
    if df.empty:
        text = "# Results\n\nNo finished runs found.\n"
        (out / "REPORT.md").write_text(text)
        return text
    df.to_csv(out / "runs.csv", index=False)
    tm = table_models(df)
    leak = paired_diff(df, "leak_clean", "leak_sibling", leak_model, leak_model)
    scan = paired_diff(df, "patient", "scan", leak_model, leak_model)
    mk = paired_diff(df[df.split == "patient"], "patient", "patient", "gnn_knn", "gnn_mesh")
    tt = table_tooth_types(runs_dir)
    for name, t in [("table_models", tm), ("table_leakage", leak), ("table_scan_vs_patient", scan),
                    ("table_mesh_vs_knn", mk), ("table_tooth_types", tt)]:
        if not t.empty:
            t.to_csv(out / f"{name}.csv", index=False)

    audit = out / "audit.json"
    parts = ["# ARTIS results\n",
             "All numbers are on held-out test scans, evaluated on every vertex of the simplified mesh. "
             "`mean ± sd` is over seeds (each seed = a different split and initialisation). "
             "Hyper-parameters were not tuned. Margin errors are in the scan's units (mm) and are a "
             "segmentation-boundary proxy, not a gingival recession measurement.\n"]
    if audit.exists():
        a = json.loads(audit.read_text())
        parts.append("## Data audit (phase 0)\n")
        parts.append(f"- {a['scans']} scans from {a['patients']} patients "
                     f"({a['patients_with_both_jaws']} with both jaws); preprocessing errors: "
                     f"{a['errors_in_preprocessing']}.\n"
                     f"- Raw vertices per scan: median {a['raw_vertices']['50%']:.0f}; simplified: median "
                     f"{a['simplified_vertices']['50%']:.0f} (voxel ≈ {a['voxel_size']['50%']:.2f}).\n"
                     f"- Largest extent: median {a['largest_extent']['50%']:.1f} → {a['units_note']}.\n"
                     f"- Orientation consistency (1 = identical axes): "
                     + ", ".join(f"{j}: {v['resultant_length']}" for j, v in a["orientation"].items()) + "\n")
        if "official_split" in a:
            o = a["official_split"]
            parts.append(f"- **Teeth3DS split:** {o['patients_in_both']} patients have one jaw in train and the "
                         f"other in test ({o['test_scans_with_sibling_in_train']} of {o['test_scans']} test scans). "
                         f"Patient-level: **{o['patient_level']}**.\n")
    parts += ["\n## Models (patient-level split)\n", _md(tm),
              "\n## Mesh edges vs kNN graph (same GNN)\n",
              _md(summarize_diff(mk, "kNN", "mesh") if not mk.empty else mk),
              f"\n## Leakage experiment ({leak_model}; identical test set and train size)\n",
              _md(summarize_diff(leak, "clean", "sibling") if not leak.empty else leak),
              f"\n## Naive scan-level split vs patient-level split ({leak_model}; different test sets)\n",
              _md(summarize_diff(scan, "patient", "scan") if not scan.empty else scan),
              "\n## Tooth types (T2, pooled per-class IoU and vertex recall)\n", _md(tt)]
    if figures:
        parts.append("\n## Figures\n")
        parts += [f"![{Path(f).stem}]({Path(f).name})\n" for f in figures]
    text = "\n".join(parts)
    (out / "REPORT.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processed", type=Path, help="needed for the example and dataset figures")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--leak-model", default="dgcnn")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    save_environment(a.out / "environment.json")
    with log_to(a.out / "aggregate.log", "aggregate"):
        figs = []
        if not a.no_figures:
            from .plots import make_all
            figs = make_all(a.runs, a.out, a.processed, leak_model=a.leak_model)
        print(write_report(a.runs, a.out, figs, a.leak_model))


if __name__ == "__main__":
    main()

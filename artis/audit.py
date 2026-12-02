"""Phase 0 audit: units, orientation, vertex counts, labels, and the official split.

    python -m artis.audit --processed data/processed --splits data/splits --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .splits import audit_official_split, read_official_split


def orientation_consistency(df: pd.DataFrame) -> dict:
    """Mean resultant length of the per-scan occlusal axes (1 = all identical, ~0 = random), per jaw."""
    out = {}
    for jaw, g in df.groupby("jaw"):
        v = g[["occl_x", "occl_y", "occl_z"]].to_numpy()
        m = v.mean(0)
        out[jaw] = {"mean_axis": np.round(m / np.linalg.norm(m), 3).tolist() if np.linalg.norm(m) else None,
                    "resultant_length": round(float(np.linalg.norm(m)), 3)}
    return out


def run(processed: Path, splits: Path | None, out: Path) -> dict:
    df = pd.read_csv(Path(processed) / "manifest.csv", dtype={"patient_id": str, "scan_id": str, "json_patient": str})
    stats = json.loads((Path(processed) / "dataset_stats.json").read_text())
    jaws = df.groupby("patient_id").jaw.nunique()
    ext = df[["extent_x", "extent_y", "extent_z"]].max(axis=1)

    def q(s: pd.Series) -> dict:
        return {k: round(float(v), 2) for k, v in s.describe(percentiles=[0.05, 0.5, 0.95]).items() if k != "count"}

    audit = {
        "scans": int(len(df)), "patients": int(df.patient_id.nunique()),
        "patients_with_both_jaws": int((jaws == 2).sum()), "errors_in_preprocessing": stats["n_errors"],
        "incomplete_scans_in_zips": len(stats["incomplete_scans"]),
        "id_mismatch_filename_vs_json": int(((df.json_patient != df.patient_id)
                                             | (df.json_jaw != df.jaw)).sum()),
        "raw_vertices": q(df.n_vertices_raw), "simplified_vertices": q(df.n_vertices),
        "voxel_size": q(df.voxel_size), "mean_edge_length": q(df.mean_edge_len),
        "mean_mesh_degree": q(df.mean_degree), "isolated_vertices": q(df.isolated_vertices),
        "largest_extent": q(ext),
        "units_note": ("largest extents of 40-120 are consistent with millimetres"
                       if 40 <= ext.median() <= 120 else "CHECK UNITS: median largest extent outside 40-120"),
        "teeth_per_scan": q(df.n_teeth), "tooth_vertex_fraction_raw": q(df.tooth_vertex_frac),
        # absent in data preprocessed by older versions of this code
        **({"tooth_vertex_fraction_simplified": q(df.tooth_vertex_frac_simplified)}
           if "tooth_vertex_frac_simplified" in df else {}),
        "scans_with_invalid_labels": int((df.invalid_label_vertices > 0).sum()),
        "orientation": orientation_consistency(df), "coord_scale": stats["coord_scale"],
    }
    if splits and Path(splits).exists():
        audit["official_split"] = audit_official_split(splits)
        off = read_official_split(splits)
        listed = set(off["train"]) | set(off["test"])
        audit["official_split"]["listed_but_not_processed"] = len(listed - set(df.scan_id))
        audit["official_split"]["processed_but_not_listed"] = len(set(df.scan_id) - listed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    (out / "audit.log").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--splits", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a.processed, a.splits, a.out)


if __name__ == "__main__":
    main()

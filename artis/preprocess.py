"""Turn Teeth3DS+ zips into one compact .npz per scan, reading straight from the zips.

Each scan is simplified to ~`--target` vertices by voxel clustering (labels by
majority vote). Per scan we store:
  pos (N,3) float32, original units      normal (N,3) float32     curv (N,) float32
  y (N,) int8 class ids (0 gingiva, 1..32 FDI, -1 ignore)
  faces (M,3) int32, edges (E,2) int32 (undirected, i<j), knn (N,k) int32
plus `manifest.csv` (one row per scan) and `dataset_stats.json`.

    python -m artis.preprocess --zips-dir /tmp/teeth3ds_zips --out-dir data/processed
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import IGNORE_INDEX, fdi_to_class
from .logutil import log_to
from .mesh import curvature_proxy, knn_neighbors, mesh_edges, parse_obj, simplify

SCAN_RE = re.compile(r"^([A-Za-z0-9]+)_(upper|lower)\.(obj|json)$")


def index_zips(zip_paths: list[Path]) -> tuple[dict, list[str]]:
    """Map scan id -> {'obj': (zip, member), 'json': (zip, member)}, whatever the folder layout."""
    index: dict[str, dict] = {}
    dups: list[str] = []
    for zp in sorted(zip_paths):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                m = SCAN_RE.match(name.rsplit("/", 1)[-1])
                if not m:
                    continue
                scan_id, ext = f"{m.group(1)}_{m.group(2)}", m.group(3)
                entry = index.setdefault(scan_id, {})
                if ext in entry:
                    dups.append(f"{scan_id}.{ext}: {zp.name}:{name}")
                    continue
                entry[ext] = (str(zp), name)
    return index, dups


_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _read(loc: tuple[str, str]) -> bytes:
    zp, member = loc
    if zp not in _ZIP_CACHE:
        _ZIP_CACHE[zp] = zipfile.ZipFile(zp)
    return _ZIP_CACHE[zp].read(member)


def _orientation(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Unit 'occlusal' axis: smallest PCA axis of the vertices, signed by the mean face normal."""
    sub = V[:: max(1, len(V) // 20000)]
    _, _, vt = np.linalg.svd(sub - sub.mean(0), full_matrices=False)
    axis = vt[2]
    mean_n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]).sum(0)
    return axis if axis @ mean_n >= 0 else -axis


def process_scan(job: tuple) -> dict:
    scan_id, obj_loc, json_loc, out_dir, target = job
    out = Path(out_dir) / f"{scan_id}.npz"
    if out.exists():
        try:
            with np.load(out) as d:
                return json.loads(str(d["meta"]))
        except Exception:
            out.unlink()  # corrupt / partial file from an interrupted run
    patient_id, jaw = scan_id.rsplit("_", 1)
    row = {"scan_id": scan_id, "patient_id": patient_id, "jaw": jaw, "status": "ok", "error": ""}
    try:
        V, F = parse_obj(_read(obj_loc))
        meta = json.loads(_read(json_loc))
        raw = np.asarray(meta["labels"], dtype=np.int64)
        if len(raw) != len(V):
            raise ValueError(f"{len(raw)} labels for {len(V)} vertices")
        if len(F) == 0:
            raise ValueError("mesh has no faces")
        cls = fdi_to_class(raw)
        pos, nrm, lab, Fc, voxel = simplify(V, F, cls, target)
        edges = mesh_edges(Fc, len(pos))
        curv = curvature_proxy(nrm, edges)
        mean_deg = 2.0 * len(edges) / len(pos)
        k = max(1, int(round(mean_deg)))
        knn = knn_neighbors(pos, k)
        occl = _orientation(V, F)
        ext = V.max(0) - V.min(0)
        area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
        teeth = np.unique(raw[(raw > 0) & (cls != IGNORE_INDEX)])
        el = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1) if len(edges) else np.zeros(1)
        row.update(
            json_patient=str(meta.get("id_patient", "")), json_jaw=str(meta.get("jaw", "")),
            zip_part=Path(obj_loc[0]).name, area_raw=float(area), density_raw=float(len(V) / area),
            n_vertices_raw=len(V), n_faces_raw=len(F), n_vertices=len(pos), n_faces=len(Fc),
            n_edges=len(edges), mean_degree=round(mean_deg, 3), knn_k=k, voxel_size=voxel,
            mean_edge_len=float(el.mean()), n_teeth=len(teeth), teeth=" ".join(map(str, teeth)),
            invalid_label_vertices=int((cls == IGNORE_INDEX).sum()),
            tooth_vertex_frac=float((cls > 0).mean()),
            tooth_vertex_frac_simplified=float((lab > 0).mean()),
            extent_x=float(ext[0]), extent_y=float(ext[1]), extent_z=float(ext[2]),
            max_radius=float(np.linalg.norm(V - V.mean(0), axis=1).max()),
            occl_x=float(occl[0]), occl_y=float(occl[1]), occl_z=float(occl[2]),
            isolated_vertices=int((np.bincount(edges.ravel(), minlength=len(pos)) == 0).sum()),
        )
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, pos=pos.astype(np.float32), normal=nrm.astype(np.float32), curv=curv.astype(np.float32),
            y=lab.astype(np.int8), faces=Fc.astype(np.int32), edges=edges.astype(np.int32),
            knn=knn.astype(np.int32), meta=np.array(json.dumps(row)),
        )
        tmp.rename(out)
    except Exception as e:
        row.update(status="error", error=f"{type(e).__name__}: {e}")
    return row


def run(zips_dir: Path, out_dir: Path, target: int = 10000, workers: int = 4, limit: int | None = None) -> pd.DataFrame:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with log_to(Path(out_dir) / "preprocess.log", "preprocess"):
        return _run(zips_dir, out_dir, target, workers, limit)


def _run(zips_dir: Path, out_dir: Path, target: int, workers: int, limit: int | None) -> pd.DataFrame:
    zips = sorted(Path(zips_dir).glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no .zip files in {zips_dir}")
    out_dir = Path(out_dir)
    scans_dir = out_dir / "scans"
    scans_dir.mkdir(parents=True, exist_ok=True)
    index, dups = index_zips(zips)
    complete = sorted(s for s, e in index.items() if "obj" in e and "json" in e)
    incomplete = sorted(set(index) - set(complete))
    print(f"{len(zips)} zips, {len(complete)} complete scans, {len(incomplete)} incomplete, "
          f"{len(dups)} duplicate files")
    if limit:
        complete = complete[:limit]
    jobs = [(s, index[s]["obj"], index[s]["json"], str(scans_dir), target) for s in complete]
    rows, t0 = [], time.time()
    # spawn, not fork: the parent may already have threads (torch, BLAS).
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, row in enumerate(pool.imap_unordered(process_scan, jobs, chunksize=2), 1):
            rows.append(row)
            if row["status"] != "ok":
                print(f"  ERROR {row['scan_id']}: {row['error']}", flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} scans, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("scan_id").reset_index(drop=True)
    df.to_csv(out_dir / "manifest_all.csv", index=False)
    ok = df[df.status == "ok"].reset_index(drop=True)
    ok.to_csv(out_dir / "manifest.csv", index=False)
    stats = {
        "n_scans": int(len(ok)), "n_errors": int((df.status != "ok").sum()),
        "n_patients": int(ok.patient_id.nunique()), "target_vertices": target,
        # Label-free global scale used to normalise coordinates for every model.
        "coord_scale": float(ok.max_radius.median()),
        "incomplete_scans": incomplete, "duplicate_files": dups,
        "zips": [z.name for z in zips], "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Done: {stats['n_scans']} scans ok, {stats['n_errors']} errors, coord_scale={stats['coord_scale']:.2f}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target", type=int, default=10000, help="vertices per simplified scan")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--limit", type=int, help="only process the first N scans (for trial runs)")
    a = ap.parse_args()
    run(a.zips_dir, a.out_dir, a.target, a.workers, a.limit)


if __name__ == "__main__":
    main()

"""Simulated test-time shifts on a processed scan (phase 3, robustness).

Each corruption takes a severity level; the first level of every list is "no change".
Metrics on corrupted scans are computed on the vertices that remain.

  density  fraction of vertices kept, by re-meshing more coarsely with the same voxel
           clustering (labels by majority vote), i.e. a lower-resolution scan with a valid mesh
  holes    fraction of vertices removed in 4 mm-radius patches around random vertices
  noise    std of Gaussian position noise in mm; normals and curvature are updated by
           the change the noise causes in the face normals
  scale    isotropic scale factor about the centroid

Holes keep the surviving vertices' normals and curvature (properties of the surface)
and rebuild the graphs: the mesh keeps edges between surviving vertices, the kNN graph
is recomputed with the same k. Real scanner shift cannot be tested: the data
has no scanner metadata.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data import Scan
from .mesh import curvature_proxy, knn_neighbors, mesh_edges, simplify, vertex_normals

LEVELS = {
    "density": [1.0, 0.75, 0.5, 0.3, 0.15],
    "holes": [0.0, 0.05, 0.1, 0.2, 0.3],
    "noise": [0.0, 0.1, 0.25, 0.5, 1.0],
    "scale": [1.0, 0.8, 0.9, 1.1, 1.2],
}
AXIS_LABEL = {"density": "fraction of vertices kept (coarser mesh)", "holes": "fraction of vertices removed in holes",
              "noise": "position noise σ (mm)", "scale": "scale factor"}


def subset(scan: Scan, keep: np.ndarray) -> Scan:
    """Scan restricted to vertices where keep is True (faces/edges re-indexed, kNN rebuilt)."""
    idx = np.full(scan.n, -1, dtype=np.int64)
    idx[keep] = np.arange(int(keep.sum()))
    f = idx[scan.faces]
    e = idx[scan.edges]
    pos = scan.pos[keep]
    return replace(scan, pos=pos, normal=scan.normal[keep], curv=scan.curv[keep], y=scan.y[keep],
                   faces=f[(f >= 0).all(1)], edges=e[(e >= 0).all(1)],
                   knn=knn_neighbors(pos.astype(np.float64), scan.knn.shape[1]))


def coarsen(scan: Scan, target: int) -> Scan:
    """Re-mesh to ~target vertices by voxel clustering (as in preprocessing)."""
    # Average the stored normals, as preprocessing averages the raw ones; recomputing them from the
    # simplified faces would add a feature-pipeline shift on top of the resolution change.
    pos, nrm, lab, faces, _ = simplify(scan.pos.astype(np.float64), scan.faces, scan.y, target,
                                       normals=scan.normal.astype(np.float64))
    edges = mesh_edges(faces, len(pos))
    return Scan(scan.scan_id, scan.patient_id, pos.astype(np.float32), nrm.astype(np.float32),
                curvature_proxy(nrm, edges).astype(np.float32), lab.astype(np.int64), faces, edges,
                knn_neighbors(pos, scan.knn.shape[1]))


def holes_mask(scan: Scan, frac: float, rng: np.random.Generator, radius: float = 4.0) -> np.ndarray:
    keep = np.ones(scan.n, dtype=bool)
    target = int(frac * scan.n)
    while (~keep).sum() < target:
        c = scan.pos[rng.integers(scan.n)]
        keep &= np.linalg.norm(scan.pos - c, axis=1) > radius
    return keep


def corrupt(scan: Scan, kind: str, level: float, seed: int = 0) -> Scan:
    rng = np.random.default_rng(seed)
    if kind == "density":
        return scan if level >= 1 else coarsen(scan, max(8, int(round(level * scan.n))))
    if kind == "holes":
        return scan if level <= 0 else subset(scan, holes_mask(scan, level, rng))
    if kind == "noise":
        if level <= 0:
            return scan
        P = scan.pos.astype(np.float64)
        Pn = P + rng.normal(0, level, P.shape)
        nrm = scan.normal + vertex_normals(Pn, scan.faces) - vertex_normals(P, scan.faces)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        return replace(scan, pos=Pn.astype(np.float32), normal=nrm.astype(np.float32),
                       curv=curvature_proxy(nrm, scan.edges).astype(np.float32),
                       knn=knn_neighbors(Pn, scan.knn.shape[1]))
    if kind == "scale":
        if level == 1:
            return scan
        c = scan.pos.mean(0)
        return replace(scan, pos=((scan.pos - c) * level + c).astype(np.float32))
    raise ValueError(f"unknown corruption {kind!r}")

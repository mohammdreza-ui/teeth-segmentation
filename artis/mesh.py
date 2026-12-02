"""Mesh utilities: OBJ parsing, vertex-clustering simplification, normals, curvature, graphs."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .config import IGNORE_INDEX


def parse_obj(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Parse vertices and faces from OBJ bytes.

    Handles `v x y z [r g b]`, faces written as `a`, `a/b`, `a//c` or `a/b/c`,
    negative (relative) indices and polygons (fan-triangulated).
    Returns V (N, 3) float64 and F (M, 3) int64 with 0-based indices.
    """
    verts, faces = [], []
    for line in data.splitlines():
        if line.startswith(b"v "):
            verts.append(line.split()[1:4])
        elif line.startswith(b"f "):
            faces.append([int(tok.split(b"/")[0]) for tok in line.split()[1:]])
    V = np.array(verts, dtype=np.float64).reshape(-1, 3) if verts else np.zeros((0, 3))
    n = len(V)
    tris = []
    for f in faces:
        idx = [i - 1 if i > 0 else n + i for i in f]
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    F = np.array(tris, dtype=np.int64).reshape(-1, 3)
    if len(F) and (F.min() < 0 or F.max() >= n):
        raise ValueError("face index out of range")
    return V, F


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit length; zero for unreferenced vertices)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # length = 2 * area
    N = np.zeros_like(V)
    for k in range(3):
        for c in range(3):
            N[:, c] += np.bincount(F[:, k], weights=fn[:, c], minlength=len(V))
    norm = np.linalg.norm(N, axis=1, keepdims=True)
    return np.divide(N, norm, out=np.zeros_like(N), where=norm > 0)


def _cluster_ids(V: np.ndarray, voxel: float) -> tuple[np.ndarray, int]:
    g = np.floor((V - V.min(0)) / voxel).astype(np.int64)
    dims = g.max(0) + 1
    key = g[:, 0] + dims[0] * (g[:, 1] + dims[1] * g[:, 2])
    _, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    return inv, int(inv.max()) + 1


def find_voxel_size(V: np.ndarray, target: int, iters: int = 30) -> float:
    """Bisect (in log space) for the voxel size giving about `target` clusters."""
    ext = float(np.max(V.max(0) - V.min(0)))
    lo, hi = ext * 1e-5, ext  # many clusters .. one cluster
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        n = _cluster_ids(V, mid)[1]
        if abs(n - target) <= 0.01 * target:
            return mid
        if n > target:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def majority_vote(inv: np.ndarray, n_clusters: int, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Most frequent label per cluster; IGNORE_INDEX only if all members are ignored."""
    lab = labels.astype(np.int64)
    valid = lab != IGNORE_INDEX
    counts = np.bincount(inv[valid] * n_classes + lab[valid], minlength=n_clusters * n_classes)
    counts = counts.reshape(n_clusters, n_classes)
    out = counts.argmax(1).astype(np.int16)
    out[counts.sum(1) == 0] = IGNORE_INDEX
    return out


def simplify(V: np.ndarray, F: np.ndarray, labels: np.ndarray, target: int, n_classes: int = 33,
             normals: np.ndarray | None = None):
    """Vertex clustering on a voxel grid sized to give ~`target` vertices.

    Cluster position = mean of members, normal = normalised sum of members'
    normals (area-weighted face normals, or `normals` when given), label = majority
    vote. Faces are re-indexed and degenerate/duplicate faces are dropped.
    """
    Vn = vertex_normals(V, F) if normals is None else normals
    if len(V) <= target:
        inv, n = np.arange(len(V)), len(V)
        voxel = 0.0
    else:
        voxel = find_voxel_size(V, target)
        inv, n = _cluster_ids(V, voxel)
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    pos = np.stack([np.bincount(inv, weights=V[:, c], minlength=n) for c in range(3)], 1) / cnt[:, None]
    nrm = np.stack([np.bincount(inv, weights=Vn[:, c], minlength=n) for c in range(3)], 1)
    norm = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, norm, out=np.zeros_like(nrm), where=norm > 0)
    lab = majority_vote(inv, n, labels, n_classes)
    Fc = inv[F]
    keep = (Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])
    Fc = Fc[keep]
    if len(Fc):
        # Drop duplicates regardless of winding, keep the first occurrence's orientation.
        _, first = np.unique(np.sort(Fc, axis=1), axis=0, return_index=True)
        Fc = Fc[np.sort(first)]
    return pos, nrm, lab, Fc, voxel


def mesh_edges(F: np.ndarray, n: int) -> np.ndarray:
    """Unique undirected edges (E, 2) with i < j."""
    if len(F) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    key = np.unique(e[:, 0] * n + e[:, 1])
    return np.stack([key // n, key % n], 1)


def curvature_proxy(normals: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of (1 - n_i . n_j) over mesh neighbours, in [0, 2]; 0 for isolated vertices."""
    n = len(normals)
    if len(edges) == 0:
        return np.zeros(n)
    d = 1.0 - np.einsum("ij,ij->i", normals[edges[:, 0]], normals[edges[:, 1]])
    s = np.bincount(edges[:, 0], weights=d, minlength=n) + np.bincount(edges[:, 1], weights=d, minlength=n)
    deg = np.bincount(edges[:, 0], minlength=n) + np.bincount(edges[:, 1], minlength=n)
    return np.divide(s, deg, out=np.zeros(n), where=deg > 0)


def knn_neighbors(pos: np.ndarray, k: int) -> np.ndarray:
    """Indices (N, k) of the k nearest other vertices (Euclidean)."""
    k = max(1, min(k, len(pos) - 1))
    _, idx = cKDTree(pos).query(pos, k=k + 1)
    # Drop self. It is usually, but not always (duplicate points), in column 0.
    is_self = idx == np.arange(len(pos))[:, None]
    order = np.argsort(is_self, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1)[:, :k].astype(np.int64)


def boundary_vertices(lab_bin: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Tooth vertices (label 1) that share a mesh edge with a gingiva vertex (label 0).

    Vertices labelled IGNORE_INDEX never count on either side.
    """
    a, b = lab_bin[edges[:, 0]], lab_bin[edges[:, 1]]
    out = np.zeros(len(lab_bin), dtype=bool)
    m = (a == 1) & (b == 0)
    out[edges[m, 0]] = True
    m = (b == 1) & (a == 0)
    out[edges[m, 1]] = True
    return out

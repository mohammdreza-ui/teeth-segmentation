"""Loading processed scans and turning them into model inputs.

Input features (7 channels): xyz centred per scan and divided by the global
`coord_scale`, unit vertex normal, curvature proxy.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import IGNORE_INDEX


@dataclass
class Scan:
    scan_id: str
    patient_id: str
    pos: np.ndarray      # (N, 3) float32, original units (mm)
    normal: np.ndarray   # (N, 3) float32
    curv: np.ndarray     # (N,) float32
    y: np.ndarray        # (N,) int64 class ids, -1 = ignore
    faces: np.ndarray    # (M, 3) int64
    edges: np.ndarray    # (E, 2) int64 undirected
    knn: np.ndarray      # (N, k) int64

    @property
    def n(self) -> int:
        return len(self.pos)


_CACHE: dict[tuple[str, str], Scan] = {}


def load_scan(processed_dir: Path, scan_id: str) -> Scan:
    key = (str(processed_dir), scan_id)
    if key not in _CACHE:
        with np.load(Path(processed_dir) / "scans" / f"{scan_id}.npz") as d:
            _CACHE[key] = Scan(
                scan_id=scan_id, patient_id=scan_id.rsplit("_", 1)[0],
                pos=d["pos"], normal=d["normal"], curv=d["curv"], y=d["y"].astype(np.int64),
                faces=d["faces"].astype(np.int64), edges=d["edges"].astype(np.int64), knn=d["knn"].astype(np.int64),
            )
    return _CACHE[key]


def load_scans(processed_dir: Path, scan_ids: list[str]) -> list[Scan]:
    return [load_scan(processed_dir, s) for s in scan_ids]


def coord_scale(processed_dir: Path) -> float:
    return float(json.loads((Path(processed_dir) / "dataset_stats.json").read_text())["coord_scale"])


def task_labels(y: np.ndarray, task: str) -> np.ndarray:
    """T1: 0 gingiva / 1 tooth; T2: class ids unchanged. Ignore stays ignore."""
    if task == "t2":
        return y
    out = (y > 0).astype(np.int64)
    out[y == IGNORE_INDEX] = IGNORE_INDEX
    return out


def scan_features(scan: Scan, scale: float) -> np.ndarray:
    xyz = (scan.pos - scan.pos.mean(0)) / scale
    return np.concatenate([xyz, scan.normal, scan.curv[:, None]], 1).astype(np.float32)


def random_rotation(max_deg: float) -> torch.Tensor:
    """Product of three small rotations about x, y and z (uniform in +-max_deg)."""
    a = (torch.rand(3) * 2 - 1) * math.radians(max_deg)
    c, s = torch.cos(a), torch.sin(a)
    rx = torch.tensor([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
    ry = torch.tensor([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
    rz = torch.tensor([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
    return rz @ ry @ rx


def augment(x: torch.Tensor, max_deg: float = 10.0, scale=(0.9, 1.1), jitter: float = 0.002) -> torch.Tensor:
    """Mild rotation, isotropic scaling and jitter. No mirroring: it would swap FDI sides."""
    R = random_rotation(max_deg).to(x.dtype)
    s = scale[0] + torch.rand(1).item() * (scale[1] - scale[0])
    xyz = x[:, :3] @ R.T * s
    xyz = xyz + (torch.randn_like(xyz) * jitter).clamp(-5 * jitter, 5 * jitter)
    nrm = x[:, 3:6] @ R.T
    return torch.cat([xyz, nrm, x[:, 6:]], 1)


class PointDataset(Dataset):
    """Random subsets of `npoints` vertices per scan, for PointNet++ and DGCNN training."""

    def __init__(self, scans: list[Scan], task: str, scale: float, npoints: int = 4096, train: bool = True):
        self.scans, self.task, self.npoints, self.train = scans, task, npoints, train
        self.feats = [torch.from_numpy(scan_features(s, scale)) for s in scans]
        self.labels = [torch.from_numpy(task_labels(s.y, task)) for s in scans]

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, i):
        n = len(self.feats[i])
        if n >= self.npoints:
            idx = torch.randperm(n)[: self.npoints]
        else:
            idx = torch.cat([torch.randperm(n), torch.randint(n, (self.npoints - n,))])
        x = self.feats[i][idx]
        if self.train:
            x = augment(x)
        return x, self.labels[i][idx]


def graph_edge_index(scan: Scan, graph: str) -> torch.Tensor:
    """(2, E) edges as (source, target). Mesh: both directions. kNN: each vertex receives k."""
    if graph == "mesh":
        e = torch.from_numpy(scan.edges).T
        return torch.cat([e, e.flip(0)], 1)
    if graph == "knn":
        n, k = scan.knn.shape
        src = torch.from_numpy(scan.knn).reshape(-1)
        dst = torch.arange(n).repeat_interleave(k)
        return torch.stack([src, dst])
    raise ValueError(graph)


class GraphDataset(Dataset):
    """Whole simplified scans as graphs (mesh edges or spatial kNN), for the GNN."""

    def __init__(self, scans: list[Scan], task: str, scale: float, graph: str, train: bool = True):
        from torch_geometric.data import Data  # imported lazily so point models work without PyG

        self.Data, self.train = Data, train
        self.items = [
            (torch.from_numpy(scan_features(s, scale)), torch.from_numpy(task_labels(s.y, task)),
             graph_edge_index(s, graph))
            for s in scans
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        x, y, ei = self.items[i]
        if self.train:
            x = augment(x)
        return self.Data(x=x, y=y, edge_index=ei, num_nodes=len(x))

"""Model factory."""
from __future__ import annotations

import torch.nn as nn


def build_model(name: str, num_classes: int, in_channels: int = 7) -> nn.Module:
    if name == "pointnet2":
        from .pointnet2 import PointNet2Seg
        return PointNet2Seg(in_channels, num_classes)
    if name == "dgcnn":
        from .dgcnn import DGCNNSeg
        return DGCNNSeg(in_channels, num_classes)
    if name in ("gnn_mesh", "gnn_knn"):
        from .gnn import GraphSeg
        return GraphSeg(in_channels, num_classes)
    raise ValueError(f"unknown model {name!r}")


def is_graph_model(name: str) -> bool:
    return name.startswith("gnn_")

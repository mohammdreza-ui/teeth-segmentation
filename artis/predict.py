"""Per-vertex class probabilities for one scan, for any of the four models.

`transform` (optional) edits the (N, 7) feature tensor before the model sees it;
phase 3 uses it for channel ablations.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from .data import Scan, graph_edge_index, scan_features
from .models import is_graph_model


@torch.no_grad()
def predict_points(model, feats: torch.Tensor, npoints: int, passes: int, device, amp: bool, C: int) -> np.ndarray:
    """Average class probabilities over `passes` random partitions of all vertices into
    chunks of npoints (the last chunk padded with repeats, which are not counted)."""
    N = len(feats)
    acc = torch.zeros(N, C)
    for _ in range(passes):
        perm = torch.randperm(N)
        chunks = math.ceil(N / npoints)
        pad = chunks * npoints - N
        idx = torch.cat([perm, perm[torch.randint(N, (pad,))]]) if pad else perm
        x = feats[idx.view(chunks, npoints)].to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            prob = model(x).float().softmax(-1).reshape(-1, C).cpu()
        acc.index_add_(0, perm, prob[:N])
    return (acc / passes).numpy()


@torch.no_grad()
def predict_graph(model, x: torch.Tensor, edge_index: torch.Tensor, device, amp: bool) -> np.ndarray:
    x, edge_index = x.to(device), edge_index.to(device)
    batch = torch.zeros(len(x), dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, enabled=amp):
        return model(x, edge_index, batch).float().softmax(-1).cpu().numpy()


def predict_scan(model, model_name: str, scan: Scan, scale: float, C: int, device, passes: int = 1,
                 npoints: int = 4096, amp: bool = False,
                 transform: Callable[[torch.Tensor], torch.Tensor] | None = None) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(scan_features(scan, scale))
    if transform is not None:
        x = transform(x)
    if is_graph_model(model_name):
        return predict_graph(model, x, graph_edge_index(scan, model_name.split("_")[1]), device, amp)
    return predict_points(model, x, npoints, passes, device, amp, C)

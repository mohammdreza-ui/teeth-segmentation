"""Graph network for the mesh-vs-kNN comparison (PyTorch Geometric).

The same network runs on two graphs over the same simplified vertices:
mesh edges, or a spatial kNN graph with k = round(mean mesh degree) so both
graphs have about the same number of edges. Only the edge set differs.

Each layer is an EdgeConv-style message MLP([x_i, x_j - x_i, p_j - p_i]) with
max aggregation and a residual connection; layer outputs are concatenated and a
per-scan global max-pooled feature is appended before the classifier (as in DGCNN).
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_max_pool

# PyG falls back to torch's native scatter_reduce without torch-scatter; that is fine.
warnings.filterwarnings("ignore", message=".*can be accelerated via the 'torch-scatter' package.*")


def _mlp(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))


class EdgeLayer(MessagePassing):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(aggr="max")
        self.msg = nn.Sequential(_mlp(2 * in_ch + 3, out_ch), nn.Linear(out_ch, out_ch))
        self.norm = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.2)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Linear(in_ch, out_ch, bias=False)

    def forward(self, x, pos, edge_index):
        h = self.propagate(edge_index, x=x, pos=pos)
        return self.act(self.norm(h) + self.skip(x))

    def message(self, x_i, x_j, pos_i, pos_j):
        return self.msg(torch.cat([x_i, x_j - x_i, pos_j - pos_i], -1))


class GraphSeg(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, widths=(64, 64, 128, 128, 256), emb: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        self.inp = _mlp(in_ch, widths[0])
        chans = [widths[0], *widths]
        self.layers = nn.ModuleList(EdgeLayer(chans[i], chans[i + 1]) for i in range(len(widths)))
        cat = sum(widths)
        self.glob = _mlp(cat, emb)
        self.head = nn.Sequential(_mlp(cat + emb, 256), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x, edge_index, batch):
        """x (N, C) with xyz in the first 3 channels -> logits (N, classes)."""
        pos = x[:, :3]
        h = self.inp(x)
        outs = []
        for layer in self.layers:
            h = layer(h, pos, edge_index)
            outs.append(h)
        local = torch.cat(outs, -1)
        g = global_max_pool(self.glob(local), batch)[batch]
        return self.head(torch.cat([local, g], -1))

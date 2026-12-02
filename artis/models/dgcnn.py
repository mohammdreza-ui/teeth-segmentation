"""DGCNN (Wang et al. 2019) segmentation network, in plain PyTorch.

The first kNN graph is built on xyz; later ones in feature space (dynamic graph).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """x (B, C, N) -> indices (B, N, k) of nearest neighbours (self included), computed in fp32."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        inner = -2 * torch.matmul(x.transpose(2, 1), x)
        xx = (x ** 2).sum(1, keepdim=True)
        neg_dist = -xx - inner - xx.transpose(2, 1)
        return neg_dist.topk(k=min(k, x.shape[-1]), dim=-1)[1]


def graph_feature(x: torch.Tensor, k: int, idx: torch.Tensor | None = None) -> torch.Tensor:
    """x (B, C, N) -> edge features (B, 2C, N, k): [x_j - x_i, x_i]."""
    B, C, N = x.shape
    if idx is None:
        idx = knn(x, k)
    k = idx.shape[-1]
    base = torch.arange(B, device=x.device).view(-1, 1, 1) * N
    flat = (idx + base).reshape(-1)
    xt = x.transpose(2, 1).contiguous()  # (B, N, C)
    nb = xt.reshape(B * N, C)[flat].view(B, N, k, C)
    xt = xt.view(B, N, 1, C).expand(-1, -1, k, -1)
    return torch.cat([nb - xt, xt], 3).permute(0, 3, 1, 2).contiguous()


def _conv2d(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def _conv1d(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))


class DGCNNSeg(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, k: int = 20, emb: int = 1024, dropout: float = 0.5):
        super().__init__()
        self.k = k
        self.conv1, self.conv2 = _conv2d(2 * in_ch, 64), _conv2d(64, 64)
        self.conv3, self.conv4 = _conv2d(128, 64), _conv2d(64, 64)
        self.conv5 = _conv2d(128, 64)
        self.conv6 = _conv1d(192, emb)
        self.head = nn.Sequential(
            _conv1d(emb + 192, 512), _conv1d(512, 256), nn.Dropout(dropout), nn.Conv1d(256, num_classes, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, C) with xyz in the first 3 channels -> logits (B, N, classes)."""
        x = x.transpose(1, 2)  # (B, C, N)
        N = x.shape[-1]
        h = graph_feature(x, self.k, knn(x[:, :3], self.k))
        x1 = self.conv2(self.conv1(h)).max(-1)[0]
        x2 = self.conv4(self.conv3(graph_feature(x1, self.k))).max(-1)[0]
        x3 = self.conv5(graph_feature(x2, self.k)).max(-1)[0]
        local = torch.cat([x1, x2, x3], 1)
        g = self.conv6(local).max(-1, keepdim=True)[0].expand(-1, -1, N)
        return self.head(torch.cat([g, local], 1)).transpose(1, 2)

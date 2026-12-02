"""PointNet++ (single-scale grouping) for per-point segmentation, in plain PyTorch.

Farthest point sampling, ball query (k nearest within radius) and 3-NN
interpolation are written with dense batched tensors, so no compiled extensions
(torch-cluster etc.) are needed. Coordinates are expected in normalised units
(a scan spans roughly [-1, 1]).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """points (B, N, C), idx (B, ...) -> (B, ..., C)."""
    B = points.shape[0]
    flat = idx.reshape(B, -1)
    out = torch.gather(points, 1, flat.unsqueeze(-1).expand(-1, -1, points.shape[-1]))
    return out.reshape(*idx.shape, points.shape[-1])


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """xyz (B, N, 3) -> indices (B, npoint)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.randint(N, (B,), device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


@torch.no_grad()
def ball_query(radius: float, nsample: int, xyz: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """For each center, the nsample nearest points within radius (padded with the nearest one)."""
    d = torch.cdist(centers, xyz) ** 2  # (B, S, N)
    k = min(nsample, xyz.shape[1])
    dist, idx = d.topk(k, dim=-1, largest=False)
    first = idx[..., :1].expand_as(idx)
    return torch.where(dist > radius ** 2, first, idx)


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int, in_ch: int, mlp: list[int]):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        layers, c = [], in_ch + 3
        for out in mlp:
            layers += [nn.Conv2d(c, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            c = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor | None):
        # xyz (B, N, 3), feats (B, N, C) -> new_xyz (B, S, 3), new_feats (B, S, C')
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            xyz32 = xyz.float()
            fps = farthest_point_sample(xyz32, self.npoint)
            new_xyz = index_points(xyz32, fps)
            group = ball_query(self.radius, self.nsample, xyz32, new_xyz)
        g_xyz = index_points(xyz, group) - new_xyz.unsqueeze(2)
        g = g_xyz if feats is None else torch.cat([g_xyz, index_points(feats, group)], -1)
        g = self.mlp(g.permute(0, 3, 1, 2))  # (B, C, S, K)
        return new_xyz, g.max(-1)[0].transpose(1, 2)


class FeaturePropagation(nn.Module):
    def __init__(self, in_ch: int, mlp: list[int]):
        super().__init__()
        layers, c = [], in_ch
        for out in mlp:
            layers += [nn.Conv1d(c, out, 1, bias=False), nn.BatchNorm1d(out), nn.ReLU(inplace=True)]
            c = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1, xyz2, feats1, feats2):
        # Interpolate feats2 (at xyz2, coarse) onto xyz1 (fine), concat with feats1.
        with torch.autocast(device_type=xyz1.device.type, enabled=False):
            d = torch.cdist(xyz1.float(), xyz2.float()) ** 2
            dist, idx = d.topk(min(3, xyz2.shape[1]), dim=-1, largest=False)
            w = 1.0 / (dist + 1e-8)
            w = w / w.sum(-1, keepdim=True)
        interp = (index_points(feats2, idx) * w.unsqueeze(-1).to(feats2.dtype)).sum(2)
        x = interp if feats1 is None else torch.cat([feats1, interp], -1)
        return self.mlp(x.transpose(1, 2)).transpose(1, 2)


class PointNet2Seg(nn.Module):
    def __init__(self, in_ch: int, num_classes: int, radii=(0.05, 0.1, 0.2, 0.4)):
        super().__init__()
        self.sa1 = SetAbstraction(1024, radii[0], 32, in_ch, [32, 32, 64])
        self.sa2 = SetAbstraction(256, radii[1], 32, 64, [64, 64, 128])
        self.sa3 = SetAbstraction(64, radii[2], 32, 128, [128, 128, 256])
        self.sa4 = SetAbstraction(16, radii[3], 32, 256, [256, 256, 512])
        self.fp4 = FeaturePropagation(512 + 256, [256, 256])
        self.fp3 = FeaturePropagation(256 + 128, [256, 256])
        self.fp2 = FeaturePropagation(256 + 64, [256, 128])
        self.fp1 = FeaturePropagation(128 + in_ch, [128, 128, 128])
        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, C) with xyz in the first 3 channels -> logits (B, N, classes)."""
        xyz0 = x[..., :3]
        xyz1, f1 = self.sa1(xyz0, x)
        xyz2, f2 = self.sa2(xyz1, f1)
        xyz3, f3 = self.sa3(xyz2, f2)
        xyz4, f4 = self.sa4(xyz3, f3)
        f3 = self.fp4(xyz3, xyz4, f3, f4)
        f2 = self.fp3(xyz2, xyz3, f2, f3)
        f1 = self.fp2(xyz1, xyz2, f1, f2)
        f0 = self.fp1(xyz0, xyz1, x, f1)
        return self.head(f0.transpose(1, 2)).transpose(1, 2)


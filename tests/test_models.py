import pytest
import torch

from artis.models import build_model
from artis.models.pointnet2 import ball_query, farthest_point_sample


def test_fps_returns_distinct_spread_points():
    torch.manual_seed(0)
    xyz = torch.rand(2, 500, 3)
    idx = farthest_point_sample(xyz, 64)
    assert idx.shape == (2, 64)
    assert all(len(set(r.tolist())) == 64 for r in idx)


def test_ball_query_stays_within_radius():
    xyz = torch.rand(1, 300, 3)
    centers = xyz[:, :10]
    idx = ball_query(0.2, 16, xyz, centers)
    pts = xyz[0][idx[0]]
    assert ((pts - centers[0][:, None]).norm(dim=-1) <= 0.2 + 1e-6).all()


@pytest.mark.parametrize("name", ["pointnet2", "dgcnn"])
def test_point_models_forward_backward(name):
    model = build_model(name, 33)
    x = torch.randn(2, 1100, 7) * 0.5
    out = model(x)
    assert out.shape == (2, 1100, 33)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_graph_model_forward_backward():
    model = build_model("gnn_mesh", 2)
    x = torch.randn(50, 7)
    ei = torch.randint(50, (2, 200))
    batch = torch.cat([torch.zeros(20, dtype=torch.long), torch.ones(30, dtype=torch.long)])
    out = model(x, ei, batch)
    assert out.shape == (50, 2)
    out.sum().backward()

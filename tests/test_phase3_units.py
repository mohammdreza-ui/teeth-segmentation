import numpy as np
import torch

from artis.calibrate import conformal_threshold, ece
from artis.corrupt import corrupt, subset
from artis.data import Scan
from artis.explain import ablation, group_shares, margin_targets, randomized, rank_similarity
from artis.mesh import curvature_proxy, knn_neighbors, mesh_edges, vertex_normals
from artis.models import build_model
from tests.test_mesh import grid_mesh


def toy_scan(n=20):
    V, F = grid_mesh(n, 1.0)
    V[:, 2] = np.sin(V[:, 0] / 3)
    e = mesh_edges(F, len(V))
    nrm = vertex_normals(V, F)
    y = np.where(V[:, 0] > n / 2, 5, 0).astype(np.int64)
    return Scan("P1_lower", "P1", V.astype(np.float32), nrm.astype(np.float32),
                curvature_proxy(nrm, e).astype(np.float32), y, F, e, knn_neighbors(V, 6))


def test_corruptions_keep_scan_consistent():
    s = toy_scan()
    for kind, level in (("density", 0.5), ("holes", 0.2), ("noise", 0.3), ("scale", 1.2)):
        c = corrupt(s, kind, level, seed=1)
        assert len(c.pos) == len(c.normal) == len(c.curv) == len(c.y) == len(c.knn)
        assert c.edges.max() < len(c.pos) and c.faces.max() < len(c.pos)
        assert np.allclose(np.linalg.norm(c.normal, axis=1), 1, atol=1e-5)
    assert abs(len(corrupt(s, "density", 0.5).pos) - s.n / 2) <= 0.1 * s.n
    coarse = corrupt(s, "density", 0.3)
    assert len(coarse.edges) >= len(coarse.pos)  # still a connected-ish mesh, not isolated points
    assert len(corrupt(s, "holes", 0.2, seed=3).pos) <= 0.8 * s.n
    assert np.allclose(corrupt(s, "scale", 2.0).pos.mean(0), s.pos.mean(0), atol=1e-4)
    for kind, clean in (("density", 1.0), ("holes", 0.0), ("noise", 0.0), ("scale", 1.0)):
        assert corrupt(s, kind, clean) is s


def test_subset_reindexes_edges():
    s = toy_scan(6)
    keep = np.arange(s.n) % 2 == 0
    c = subset(s, keep)
    old = np.nonzero(keep)[0]
    for a, b in c.edges:  # every surviving edge existed before
        assert {old[a], old[b]} in [set(e) for e in s.edges.tolist()]


def test_ece_and_conformal():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1, 200000)
    correct = rng.uniform(size=conf.size) < conf  # perfectly calibrated
    assert ece(conf, correct)[0] < 0.01
    assert ece(np.full(1000, 0.9), np.zeros(1000, bool))[0] > 0.89
    cal, test = rng.uniform(size=5000), rng.uniform(size=5000)
    q = conformal_threshold(cal, 0.05)
    assert 0.94 <= (test <= q).mean() <= 0.97


def test_ablation_and_shares():
    x = torch.arange(70, dtype=torch.float32).view(10, 7)
    z = ablation("zero", "normal")(x)
    assert (z[:, 3:6] == 0).all() and torch.equal(z[:, :3], x[:, :3])
    p = ablation("permute", "xyz", seed=1)(x)
    assert torch.equal(p[:, 3:], x[:, 3:]) and sorted(p[:, 0].tolist()) == sorted(x[:, 0].tolist())
    sh = group_shares(np.ones((5, 7)))
    assert np.isclose(sum(sh.values()), 1) and np.isclose(sh["curvature"], 1 / 7)


def test_margin_targets_and_sanity_helpers():
    s = toy_scan()
    t = margin_targets(s)
    xs = s.pos[t, 0]
    assert len(t) > 0 and xs.min() >= 9 and xs.max() <= 11  # boundary at x = 10
    m = build_model("dgcnn", 2)
    r = randomized(m, "all")
    assert not torch.equal(next(m.parameters()), next(r.parameters()))
    h = randomized(m, "head")
    assert torch.equal(m.conv1[0].weight, h.conv1[0].weight)
    a = np.random.default_rng(0).normal(size=(100, 7))
    assert np.isclose(rank_similarity(a, a), 1.0)

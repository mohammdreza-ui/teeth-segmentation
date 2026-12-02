import numpy as np
import pytest

from artis.config import IGNORE_INDEX, fdi_to_class
from artis.mesh import (boundary_vertices, curvature_proxy, knn_neighbors, mesh_edges, parse_obj, simplify,
                        vertex_normals)


def grid_mesh(n=30, spacing=1.0):
    xs = np.arange(n) * spacing
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    V = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(n * n)])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a, b, c, d = (i * n + j).ravel(), ((i + 1) * n + j).ravel(), ((i + 1) * n + j + 1).ravel(), (i * n + j + 1).ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return V, F


def test_parse_obj_variants():
    text = b"""# comment
v 0 0 0
v 1 0 0 0.5 0.5 0.5
v 1 1 0
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1
f -4 -2 -1
f 1/1/1 2/2/1 3/3/1 4/4/1
"""
    V, F = parse_obj(text)
    assert V.shape == (4, 3)
    assert F.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2], [0, 2, 3]]


def test_parse_obj_rejects_bad_index():
    with pytest.raises(ValueError):
        parse_obj(b"v 0 0 0\nv 1 0 0\nf 1 2 5\n")


def test_fdi_to_class():
    out = fdi_to_class(np.array([0, 11, 18, 21, 38, 41, 48, 19, 50, 99, -3]))
    assert out.tolist() == [0, 1, 8, 9, 24, 25, 32] + [IGNORE_INDEX] * 4


def test_vertex_normals_flat():
    V, F = grid_mesh(5)
    n = vertex_normals(V, F)
    assert np.allclose(n, [0, 0, 1])


def test_simplify_hits_target_and_votes_labels():
    V, F = grid_mesh(60, 0.5)
    labels = np.where(V[:, 0] < 15, 0, 5).astype(np.int16)
    labels[:7] = IGNORE_INDEX
    pos, nrm, lab, Fc, voxel = simplify(V, F, labels, target=900)
    assert abs(len(pos) - 900) / 900 < 0.15
    assert voxel > 0
    # Clusters away from the x = 15 boundary keep their label.
    assert (lab[pos[:, 0] < 13] == 0).all() and (lab[pos[:, 0] > 17] == 5).all()
    assert Fc.min() >= 0 and Fc.max() < len(pos)
    assert (Fc[:, 0] != Fc[:, 1]).all() and (Fc[:, 1] != Fc[:, 2]).all() and (Fc[:, 0] != Fc[:, 2]).all()
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1)


def test_simplify_small_mesh_is_identity():
    V, F = grid_mesh(10)
    labels = np.arange(len(V)) % 3
    pos, _, lab, Fc, voxel = simplify(V, F, labels, target=1000)
    assert voxel == 0 and np.allclose(pos, V) and (lab == labels).all() and len(Fc) == len(F)


def test_edges_curvature_knn():
    V, F = grid_mesh(6)
    e = mesh_edges(F, len(V))
    assert (e[:, 0] < e[:, 1]).all()
    assert len(e) == len({tuple(x) for x in e})
    # 6x6 grid: 2*6*5 axis edges + 25 diagonals
    assert len(e) == 85
    curv = curvature_proxy(vertex_normals(V, F), e)
    assert np.allclose(curv, 0)
    k = knn_neighbors(V, 4)
    assert k.shape == (36, 4) and not (k == np.arange(36)[:, None]).any()


def test_knn_with_duplicate_points():
    P = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    k = knn_neighbors(P, 2)
    assert not (k == np.arange(4)[:, None]).any()


def test_boundary_vertices():
    lab = np.array([0, 1, 1, 0, IGNORE_INDEX])
    edges = np.array([[0, 1], [1, 2], [2, 4], [3, 4]])
    assert boundary_vertices(lab, edges).tolist() == [False, True, False, False, False]

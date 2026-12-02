"""Calibration and conformal coverage on vertices (phase 3).

- ECE (15 equal-width bins) of the top-class probability, overall and on vertices
  grouped by the true tooth type (gingiva, incisor, canine, premolar, molar).
- Split conformal prediction with the LAC score s = 1 - p(true class): the threshold
  is calibrated on the validation vertices of the same run (patients disjoint from
  test), then coverage and set size are measured on test vertices overall, per
  tooth type and per distance to the true tooth-gingiva boundary.

Vertices of one scan are not independent, so the coverage guarantee is only
approximate here; what matters is whether coverage holds in every subgroup or only
on average.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .config import IGNORE_INDEX, NUM_CLASSES, TOOTH_TYPES, tooth_type, CLASS_TO_FDI
from .data import Scan, task_labels
from .explain import margin_targets
from .predict import predict_scan

GROUP_NAMES = ["gingiva", *TOOTH_TYPES]
DIST_BINS = [0.0, 0.5, 1.0, 2.0, 4.0, np.inf]
DIST_LABELS = ["<0.5", "0.5–1", "1–2", "2–4", "≥4"]
ALPHAS = (0.05, 0.10)
N_BINS = 15

# T2 class id -> group index (0 gingiva, 1.. tooth types)
_CLASS_GROUP = np.array([0] + [1 + TOOTH_TYPES.index(tooth_type(f)) for f in CLASS_TO_FDI[1:]])


def vertex_groups(scan: Scan) -> np.ndarray:
    g = _CLASS_GROUP[np.clip(scan.y, 0, 32)]
    return np.where(scan.y == IGNORE_INDEX, -1, g)


def margin_distance(scan: Scan) -> np.ndarray:
    """Euclidean distance (mm) from each vertex to the nearest true boundary vertex."""
    t = margin_targets(scan)
    if len(t) == 0:
        return np.full(scan.n, np.inf)
    return cKDTree(scan.pos[t]).query(scan.pos)[0]


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = N_BINS) -> tuple[float, list[dict]]:
    if len(conf) == 0:
        return float("nan"), []
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total, table = 0.0, []
    for b in range(bins):
        m = which == b
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            total += m.mean() * abs(acc - c)
            table.append({"bin": b, "lo": edges[b], "hi": edges[b + 1], "accuracy": float(acc),
                          "confidence": float(c), "count": int(m.sum())})
    return float(total), table


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def _probs(model, model_name, task, scans, scale, device, passes, npoints):
    C = NUM_CLASSES[task]
    for s in scans:
        yield s, predict_scan(model, model_name, s, scale, C, device, passes, npoints)


def calibrate_run(model, model_name: str, task: str, val_scans: list[Scan], test_scans: list[Scan], scale: float,
                  device, passes: int = 3, npoints: int = 4096) -> dict:
    # 1) conformal thresholds from validation vertices
    scores = []
    for s, p in _probs(model, model_name, task, val_scans, scale, device, passes, npoints):
        y = task_labels(s.y, task)
        v = y != IGNORE_INDEX
        scores.append(1.0 - p[v, y[v]])
    scores = np.concatenate(scores)
    qhat = {a: conformal_threshold(scores, a) for a in ALPHAS}

    # 2) test vertices
    conf, correct, group, dist = [], [], [], []
    covered = {a: [] for a in ALPHAS}
    size = {a: [] for a in ALPHAS}
    for s, p in _probs(model, model_name, task, test_scans, scale, device, passes, npoints):
        y = task_labels(s.y, task)
        v = y != IGNORE_INDEX
        pv, yv = p[v], y[v]
        conf.append(pv.max(1))
        correct.append(pv.argmax(1) == yv)
        group.append(vertex_groups(s)[v])
        dist.append(margin_distance(s)[v])
        p_true = pv[np.arange(len(yv)), yv]
        for a in ALPHAS:
            covered[a].append(p_true >= 1 - qhat[a])
            size[a].append((pv >= 1 - qhat[a]).sum(1))
    conf, correct, group, dist = map(np.concatenate, (conf, correct, group, dist))
    covered = {a: np.concatenate(v) for a, v in covered.items()}
    size = {a: np.concatenate(v) for a, v in size.items()}
    dbin = np.clip(np.digitize(dist, DIST_BINS[1:-1]), 0, len(DIST_LABELS) - 1)

    overall_ece, reliability = ece(conf, correct)
    out = {"task": task, "n_val_vertices": int(len(scores)), "n_test_vertices": int(len(conf)),
           "qhat": {str(a): q for a, q in qhat.items()}, "ece": overall_ece, "accuracy": float(correct.mean()),
           "reliability": reliability, "groups": [], "distance": []}
    for gi, gname in enumerate(GROUP_NAMES):
        m = group == gi
        e, rel = ece(conf[m], correct[m])
        row = {"group": gname, "n": int(m.sum()), "ece": e, "accuracy": float(correct[m].mean()) if m.any() else None,
               "reliability": rel}
        for a in ALPHAS:
            row[f"coverage_{a}"] = float(covered[a][m].mean()) if m.any() else None
            row[f"set_size_{a}"] = float(size[a][m].mean()) if m.any() else None
        out["groups"].append(row)
    for bi, bname in enumerate(DIST_LABELS):
        m = dbin == bi
        row = {"distance_mm": bname, "n": int(m.sum())}
        for a in ALPHAS:
            row[f"coverage_{a}"] = float(covered[a][m].mean()) if m.any() else None
            row[f"set_size_{a}"] = float(size[a][m].mean()) if m.any() else None
        out["distance"].append(row)
    for a in ALPHAS:
        out[f"coverage_{a}"] = float(covered[a].mean())
        out[f"set_size_{a}"] = float(size[a].mean())
    return out

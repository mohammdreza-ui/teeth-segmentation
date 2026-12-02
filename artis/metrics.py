"""Evaluation metrics: confusion matrices, IoU/Dice, margin-proxy distances, patient bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .config import IGNORE_INDEX, TOOTH_TYPES, TYPE_TO_CLASSES
from .mesh import boundary_vertices


def confusion(pred: np.ndarray, gt: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = ground truth, columns = prediction. Ignored vertices are skipped."""
    m = gt != IGNORE_INDEX
    return np.bincount(gt[m] * n_classes + pred[m], minlength=n_classes ** 2).reshape(n_classes, n_classes)


def binarize_confusion(conf: np.ndarray) -> np.ndarray:
    """Collapse a K-class confusion (0 = gingiva) to gingiva/tooth."""
    return np.array([[conf[0, 0], conf[0, 1:].sum()], [conf[1:, 0].sum(), conf[1:, 1:].sum()]])


def binary_scores(conf2: np.ndarray) -> dict:
    tn, fp, fn, tp = conf2[0, 0], conf2[0, 1], conf2[1, 0], conf2[1, 1]
    nan = float("nan")
    return {
        "tooth_iou": tp / (tp + fp + fn) if tp + fp + fn else nan,
        "tooth_dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan,
        "accuracy": (tp + tn) / conf2.sum() if conf2.sum() else nan,
    }


def per_class_iou(conf: np.ndarray) -> np.ndarray:
    """IoU per class; NaN where the class is absent from both ground truth and prediction."""
    tp = np.diag(conf).astype(np.float64)
    denom = conf.sum(0) + conf.sum(1) - tp
    return np.divide(tp, denom, out=np.full(len(tp), np.nan), where=denom > 0)


def scan_miou(conf: np.ndarray) -> float:
    """Mean IoU over classes present in this scan's ground truth or prediction."""
    iou = per_class_iou(conf)
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def tooth_type_scores(conf: np.ndarray) -> dict:
    """Pooled 33-class confusion -> mean IoU and vertex recall per tooth type."""
    iou = per_class_iou(conf)
    gt_tot = conf.sum(1)
    out = {}
    for tt in TOOTH_TYPES:
        cls = TYPE_TO_CLASSES[tt]
        vals = iou[cls]
        hits = sum(conf[c, c] for c in cls)
        tot = gt_tot[cls].sum()
        out[tt] = {
            "iou": float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan"),
            "recall": float(hits / tot) if tot else float("nan"),
            "gt_vertices": int(tot),
        }
    return out


def margin_error(pos: np.ndarray, edges: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> dict:
    """Distance between predicted and true tooth-gingiva boundary vertices (in the units of pos).

    Boundary = tooth vertices with a mesh neighbour labelled gingiva. Returns the
    average symmetric distance (ASSD) and the 95th-percentile symmetric Hausdorff.
    This is a proxy for segmentation quality at the margin, not a recession measure.
    """
    P = pos[boundary_vertices(pred_bin, edges)]
    G = pos[boundary_vertices(gt_bin, edges)]
    out = {"margin_n_pred": len(P), "margin_n_gt": len(G)}
    if len(P) == 0 or len(G) == 0:
        return {**out, "margin_assd": float("nan"), "margin_hd95": float("nan")}
    d_pg = cKDTree(G).query(P)[0]
    d_gp = cKDTree(P).query(G)[0]
    return {
        **out,
        "margin_assd": float((d_pg.mean() + d_gp.mean()) / 2),
        "margin_hd95": float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))),
    }


def patient_bootstrap(values, patients, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean over scans with a percentile CI from resampling patients (all their scans go together).

    NaN values are dropped first.
    """
    v = np.asarray(values, dtype=np.float64)
    p = np.asarray(patients)
    keep = np.isfinite(v)
    v, p = v[keep], p[keep]
    if len(v) == 0:
        nan = float("nan")
        return {"mean": nan, "ci_low": nan, "ci_high": nan, "n_scans": 0, "n_patients": 0}
    uniq, inv = np.unique(p, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / cnts[draws].sum(1)
    return {
        "mean": float(v.mean()),
        "ci_low": float(np.percentile(boot, 100 * alpha / 2)),
        "ci_high": float(np.percentile(boot, 100 * (1 - alpha / 2))),
        "n_scans": int(len(v)), "n_patients": int(len(uniq)),
    }

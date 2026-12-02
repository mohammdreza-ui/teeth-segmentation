"""Which input features drive the predictions? (phase 3, explainability)

1. Channel importance: zero out, or permute across vertices, one channel group
   (xyz / normal / curvature) at test time and measure the score drop. For the point
   models xyz also defines the neighbourhoods, so ablating it breaks the geometry
   itself; the GNNs keep their graph (mesh or kNN) when xyz is ablated.
2. Attribution maps for the decision at tooth–gingiva margin vertices:
   plain gradient, gradient × input and Integrated Gradients (zero baseline) for every model,
   GNNExplainer feature masks for the GNNs.
3. Sanity check (Adebayo et al., 2018): recompute the maps after re-initialising the
   classifier head, or all weights. A method whose map barely changes (high rank
   correlation) is not explaining the trained model.

Claims are about which inputs the model relies on, never about clinical causes.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from .config import IGNORE_INDEX, NUM_CLASSES
from .data import Scan, graph_edge_index, scan_features, task_labels
from .mesh import boundary_vertices
from .metrics import binary_scores, confusion, scan_miou
from .models import is_graph_model
from .predict import predict_scan
from .train import RunConfig, selection_metric

GROUPS = {"xyz": [0, 1, 2], "normal": [3, 4, 5], "curvature": [6]}


# --- 1. channel importance ---------------------------------------------------------

def ablation(mode: str, group: str, seed: int = 0):
    cols = GROUPS[group]

    def transform(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        if mode == "zero":
            x[:, cols] = 0
        elif mode == "permute":
            g = torch.Generator().manual_seed(seed)
            x[:, cols] = x[torch.randperm(len(x), generator=g)][:, cols]
        else:
            raise ValueError(mode)
        return x

    return transform


def scan_score(prob: np.ndarray, scan: Scan, task: str) -> float:
    C = NUM_CLASSES[task]
    conf = confusion(prob.argmax(1), task_labels(scan.y, task), C)
    if task == "t2":
        return scan_miou(conf)
    return binary_scores(conf)["tooth_iou"]


def channel_importance(model, cfg: RunConfig, scans: list[Scan], scale: float, device,
                       modes=("zero", "permute")) -> list[dict]:
    C = NUM_CLASSES[cfg.task]

    def mean_score(transform=None) -> float:
        torch.manual_seed(0)  # same vertex partitions in every condition
        vals = [scan_score(predict_scan(model, cfg.model, s, scale, C, device, 1, cfg.npoints, transform=transform),
                           s, cfg.task) for s in scans]
        return float(np.nanmean(vals))

    base = mean_score()
    rows = []
    for mode in modes:
        for group in GROUPS:
            score = mean_score(ablation(mode, group))
            rows.append({"mode": mode, "group": group, "metric": selection_metric(cfg.task),
                         "base": base, "score": score, "drop": base - score, "n_scans": len(scans)})
    return rows


# --- 2. attribution maps -------------------------------------------------------------

def margin_targets(scan: Scan) -> np.ndarray:
    """Ground-truth boundary vertices on both sides (tooth next to gingiva, and gingiva next to tooth)."""
    lab = task_labels(scan.y, "t1")
    tooth_side = boundary_vertices(lab, scan.edges)
    flipped = np.where(lab == IGNORE_INDEX, IGNORE_INDEX, 1 - lab)
    gum_side = boundary_vertices(flipped, scan.edges)
    return np.nonzero(tooth_side | gum_side)[0]


def _objective_grad(model, model_name: str, x: torch.Tensor, edge_index, target_mask: torch.Tensor,
                    pred: torch.Tensor) -> torch.Tensor:
    """d/dx of sum over target vertices of log p(predicted class)."""
    x = x.detach().requires_grad_(True)
    if is_graph_model(model_name):
        logits = model(x, edge_index, torch.zeros(len(x), dtype=torch.long, device=x.device))
    else:
        logits = model(x)
    logp = logits.float().log_softmax(-1)
    obj = (logp.gather(-1, pred.unsqueeze(-1)).squeeze(-1) * target_mask).sum()
    (grad,) = torch.autograd.grad(obj, x)
    return grad


def attribution(model, model_name: str, scan: Scan, scale: float, device, targets: np.ndarray,
                method: str = "gxi", steps: int = 24, npoints: int = 4096) -> np.ndarray:
    """Attributions (N, 7) of the predicted-class log-probability at `targets` w.r.t. the input features."""
    model.eval()
    feats = torch.from_numpy(scan_features(scan, scale))
    N = len(feats)
    tmask_full = torch.zeros(N)
    tmask_full[torch.as_tensor(targets, dtype=torch.long)] = 1.0
    if is_graph_model(model_name):
        x = feats.to(device)
        ei = graph_edge_index(scan, model_name.split("_")[1]).to(device)
        tmask = tmask_full.to(device)
        index = None
    else:  # fixed partition into chunks of npoints; padded repeats get no target weight
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(N, generator=g)
        chunks = math.ceil(N / npoints)
        pad = chunks * npoints - N
        index = torch.cat([perm, perm[torch.randint(N, (pad,), generator=g)]]) if pad else perm
        x = feats[index].view(chunks, npoints, -1).to(device)
        real = torch.zeros(chunks * npoints)
        real[:N] = 1
        tmask = (tmask_full[index] * real).view(chunks, npoints).to(device)
        ei = None
    with torch.no_grad():
        if ei is not None:
            pred = model(x, ei, torch.zeros(N, dtype=torch.long, device=device)).argmax(-1)
        else:
            pred = model(x).argmax(-1)
    if method == "grad":
        attr = _objective_grad(model, model_name, x, ei, tmask, pred)
    elif method == "gxi":
        attr = _objective_grad(model, model_name, x, ei, tmask, pred) * x
    elif method == "ig":
        total = torch.zeros_like(x)
        for a in (torch.arange(steps, dtype=torch.float32) + 0.5) / steps:  # midpoint rule, zero baseline
            total += _objective_grad(model, model_name, x * a, ei, tmask, pred)
        attr = x * total / steps
    else:
        raise ValueError(method)
    attr = attr.detach().cpu()
    if index is None:
        return attr.numpy()
    out = torch.zeros(N, attr.shape[-1])
    out[perm] = attr.reshape(-1, attr.shape[-1])[:N]
    return out.numpy()


def gnnexplainer_mask(model, model_name: str, scan: Scan, scale: float, device, targets: np.ndarray,
                      epochs: int = 100) -> np.ndarray:
    """GNNExplainer node-feature mask (N, 7) for the GNN's predictions at `targets`."""
    from torch_geometric.explain import Explainer, GNNExplainer

    class Wrapped(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, edge_index):
            return self.m(x, edge_index, torch.zeros(len(x), dtype=torch.long, device=x.device))

    explainer = Explainer(
        model=Wrapped(model).eval(), algorithm=GNNExplainer(epochs=epochs), explanation_type="model",
        node_mask_type="attributes", edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )
    x = torch.from_numpy(scan_features(scan, scale)).to(device)
    ei = graph_edge_index(scan, model_name.split("_")[1]).to(device)
    expl = explainer(x, ei, index=torch.as_tensor(targets, dtype=torch.long, device=device))
    return expl.node_mask.detach().cpu().numpy()


def group_shares(attr: np.ndarray) -> dict:
    a = np.abs(attr)
    total = a.sum()
    return {g: float(a[:, cols].sum() / total) if total > 0 else float("nan") for g, cols in GROUPS.items()}


# --- 3. sanity check -------------------------------------------------------------------

def randomized(model: nn.Module, part: str) -> nn.Module:
    """Copy of the model with re-initialised weights: 'head' (classifier only) or 'all'."""
    m = copy.deepcopy(model)
    with torch.random.fork_rng(devices=[]):  # fixed re-initialisation without touching the global RNG
        torch.manual_seed(1234)
        for mod in (m.head if part == "head" else m).modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
    return m.eval()


def rank_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of per-vertex attribution magnitudes."""
    ra, rb = np.abs(a).sum(1), np.abs(b).sum(1)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(spearmanr(ra, rb).statistic)


def explain_scans(model, cfg: RunConfig, scans: list[Scan], scale: float, device, ig_steps: int = 24,
                  gnnexplainer_epochs: int = 100, gnnexplainer_targets: int = 64):
    """Attribution shares and sanity-check correlations per scan and method.

    Returns (rows, maps); maps holds per-vertex magnitudes for the first scan (for figures).
    """
    methods = ["grad", "gxi", "ig"] + (["gnnexplainer"] if is_graph_model(cfg.model) else [])
    rows, maps = [], {}
    rand = {part: randomized(model, part) for part in ("head", "all")}
    for k, s in enumerate(scans):
        targets = margin_targets(s)
        if len(targets) == 0:
            continue
        rng = np.random.default_rng(k)
        for method in methods:
            if method == "gnnexplainer":
                tg = np.sort(rng.choice(targets, size=min(gnnexplainer_targets, len(targets)), replace=False))

                def f(m, scan=s, tg=tg):
                    torch.manual_seed(0)
                    return gnnexplainer_mask(m, cfg.model, scan, scale, device, tg, gnnexplainer_epochs)
            else:
                def f(m, scan=s, method=method, targets=targets):
                    return attribution(m, cfg.model, scan, scale, device, targets, method, ig_steps, cfg.npoints)
            orig = f(model)
            row = {"scan_id": s.scan_id, "method": method, "n_targets": len(targets), **group_shares(orig)}
            for part, m in rand.items():
                r = f(m)
                row[f"spearman_{part}"] = rank_similarity(orig, r)
                if k == 0 and part == "all":
                    maps[f"{method}_random"] = np.abs(r).sum(1)
            if k == 0:
                maps[method] = np.abs(orig).sum(1)
                maps["scan_id"] = s.scan_id
                maps["targets"] = targets
            rows.append(row)
    return rows, maps

"""Train and evaluate one run (model x task x split x seed).

Outputs in <runs>/<run name>/: config.json, split.json, history.csv (per epoch:
train loss, validation loss / IoU / mIoU, lr, time, GPU memory), train.log (full
console log with timestamps), best.pt, test_scans.csv (per-scan metrics),
confusion.npy (pooled test confusion), preds.npz (test predictions per scan) and
result.json (written last; its presence marks the run as finished). An
interrupted run resumes from last.pt.

    python -m artis.train --processed data/processed --runs runs --model dgcnn --task t2 --split patient --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import IGNORE_INDEX, NUM_CLASSES
from .data import GraphDataset, PointDataset, Scan, coord_scale, load_scans, task_labels
from .logutil import log_to
from .metrics import (binarize_confusion, binary_scores, confusion, margin_error, patient_bootstrap,
                      per_class_iou, scan_miou, tooth_type_scores)
from .models import build_model, is_graph_model
from .predict import predict_scan
from .splits import make_split, patient_overlap


@dataclass
class RunConfig:
    model: str
    task: str
    split: str
    seed: int
    epochs: int = 40
    batch_size: int = 0          # 0 = model default (8 point clouds / 4 graphs)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    npoints: int = 4096
    eval_every: int = 2          # validation every n epochs (and always at the last one)
    test_passes: int = 3         # random vertex partitions averaged at test time (point models)
    num_workers: int = 2
    amp: bool = True
    max_scans: int = 0           # cap per set, for smoke tests only (0 = no cap)

    @property
    def name(self) -> str:
        return f"{self.split}__{self.model}__{self.task}__s{self.seed}"

    @property
    def bs(self) -> int:
        return self.batch_size or (4 if is_graph_model(self.model) else 8)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(scans: list[Scan], task: str) -> torch.Tensor | None:
    """T2 only: 1/sqrt(frequency), normalised to mean 1 over classes seen in training."""
    if task != "t2":
        return None
    C = NUM_CLASSES[task]
    counts = np.zeros(C)
    for s in scans:
        y = s.y[s.y != IGNORE_INDEX]
        counts += np.bincount(y, minlength=C)
    w = np.zeros(C)
    seen = counts > 0
    w[seen] = 1.0 / np.sqrt(counts[seen] / counts.sum())
    w[seen] /= w[seen].mean()
    return torch.tensor(w, dtype=torch.float32)


def evaluate(model, scans: list[Scan], cfg: RunConfig, scale: float, device, passes: int, full: bool):
    """Per-scan metrics (+ pooled confusion and predictions when full=True)."""
    C = NUM_CLASSES[cfg.task]
    amp = cfg.amp and device.type == "cuda"
    rows, pooled, preds = [], np.zeros((C, C), dtype=np.int64), {}
    for s in scans:
        prob = predict_scan(model, cfg.model, s, scale, C, device, passes, cfg.npoints, amp)
        pred = prob.argmax(1)
        gt = task_labels(s.y, cfg.task)
        conf = confusion(pred, gt, C)
        conf2 = conf if C == 2 else binarize_confusion(conf)
        valid = gt != IGNORE_INDEX
        nll = -np.log(np.clip(prob[valid, gt[valid]], 1e-8, None)).mean() if valid.any() else float("nan")
        row = {"scan_id": s.scan_id, "patient_id": s.patient_id, "jaw": s.scan_id.rsplit("_", 1)[1],
               "nll": float(nll), **binary_scores(conf2)}
        if C > 2:
            row["miou"] = scan_miou(conf)
        if full:
            pred_bin = (pred > 0).astype(np.int64)
            gt_bin = task_labels(s.y, "t1")
            row.update(margin_error(s.pos, s.edges, pred_bin, gt_bin))
            pooled += conf
            preds[s.scan_id] = pred.astype(np.int8)
        rows.append(row)
    return pd.DataFrame(rows), pooled, preds


def selection_metric(task: str) -> str:
    return "tooth_iou" if task == "t1" else "miou"


# --- training --------------------------------------------------------------------

def _loader(scans, cfg: RunConfig, scale: float):
    if is_graph_model(cfg.model):
        from torch_geometric.loader import DataLoader as GeoLoader

        ds = GraphDataset(scans, cfg.task, scale, cfg.model.split("_")[1], train=True)
        return GeoLoader(ds, batch_size=cfg.bs, shuffle=True, drop_last=len(ds) > cfg.bs,
                         num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    ds = PointDataset(scans, cfg.task, scale, cfg.npoints, train=True)
    return DataLoader(ds, batch_size=cfg.bs, shuffle=True, drop_last=len(ds) > cfg.bs,
                      num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0,
                      pin_memory=torch.cuda.is_available())


def _forward(model, batch, cfg: RunConfig, device):
    if is_graph_model(cfg.model):
        batch = batch.to(device)
        return model(batch.x, batch.edge_index, batch.batch), batch.y
    x, y = batch
    return model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)


def run(cfg: RunConfig, processed_dir: Path, runs_dir: Path, device: str | None = None) -> dict:
    out = Path(runs_dir) / cfg.name
    if (out / "result.json").exists():
        print(f"[{cfg.name}] already finished, skipping")
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    with log_to(out / "train.log", cfg.name):
        return _run(cfg, Path(processed_dir), out, device)


def _run(cfg: RunConfig, processed_dir: Path, out: Path, device: str | None) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = cfg.amp and device.type == "cuda"
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True

    manifest = pd.read_csv(Path(processed_dir) / "manifest.csv", dtype={"patient_id": str, "scan_id": str})
    split = make_split(manifest, cfg.split, cfg.seed)
    if cfg.max_scans:
        split = {k: v[: cfg.max_scans] for k, v in split.items()}
    overlap = patient_overlap(manifest, split)
    if cfg.split in ("patient", "leak_clean") and any(overlap.values()):
        raise RuntimeError(f"patient leakage in a split that must be clean: {overlap}")
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "name": cfg.name}, indent=2))
    (out / "split.json").write_text(json.dumps({**split, "patient_overlap": overlap}, indent=1))

    scale = coord_scale(processed_dir)
    train_scans = load_scans(processed_dir, split["train"])
    val_scans = load_scans(processed_dir, split["val"])
    test_scans = load_scans(processed_dir, split["test"])
    C = NUM_CLASSES[cfg.task]
    weight = class_weights(train_scans, cfg.task)
    weight = weight.to(device) if weight is not None else None

    model = build_model(cfg.model, C).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loader = _loader(train_scans, cfg, scale)
    metric = selection_metric(cfg.task)

    start, best, best_epoch, history = 1, -math.inf, 0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, best_epoch, history = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["history"]
        print(f"[{cfg.name}] resuming at epoch {start}")
    else:
        (out / "best.pt").unlink(missing_ok=True)  # stale checkpoint from an earlier, abandoned attempt

    print(f"[{cfg.name}] train/val/test scans = {len(train_scans)}/{len(val_scans)}/{len(test_scans)}, "
          f"params = {n_params / 1e6:.2f}M, device = {device}, config = {json.dumps(asdict(cfg))}")
    t_train = time.time()
    for epoch in range(start, cfg.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for batch in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, y = _forward(model, batch, cfg, device)
            loss = F.cross_entropy(logits.reshape(-1, C).float(), y.reshape(-1), weight=weight,
                                   ignore_index=IGNORE_INDEX)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
               "lr": opt.param_groups[0]["lr"], "train_seconds": time.time() - t0, "val": float("nan")}
        sched.step()
        if device.type == "cuda":
            rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        if val_scans and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs):
            t1 = time.time()
            vdf, _, _ = evaluate(model, val_scans, cfg, scale, device, passes=1, full=False)
            rec["val"] = float(vdf[metric].mean())
            rec["val_loss"] = float(vdf.nll.mean())
            rec["val_tooth_iou"] = float(vdf.tooth_iou.mean())
            if "miou" in vdf:
                rec["val_miou"] = float(vdf.miou.mean())
            rec["val_seconds"] = time.time() - t1
            if rec["val"] > best:
                best, best_epoch = rec["val"], epoch
                torch.save(model.state_dict(), out / "best.pt")
        history.append(rec)
        print(f"[{cfg.name}] epoch {epoch}/{cfg.epochs} loss {rec['train_loss']:.4f} "
              f"val_loss {rec.get('val_loss', float('nan')):.4f} val {metric} {rec['val']:.4f} "
              f"lr {rec['lr']:.2e} ({rec['train_seconds']:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "history": history}, out / "last.pt")
    train_seconds = time.time() - t_train
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if not (out / "best.pt").exists():  # no validation set, or no finite validation score: keep the last epoch
        best_epoch = cfg.epochs
        torch.save(model.state_dict(), out / "best.pt")

    # --- test with the best checkpoint ---
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    set_seed(cfg.seed)
    t0 = time.time()
    tdf, pooled, preds = evaluate(model, test_scans, cfg, scale, device, passes=cfg.test_passes, full=True)
    tdf.to_csv(out / "test_scans.csv", index=False)
    np.save(out / "confusion.npy", pooled)
    np.savez_compressed(out / "preds.npz", **preds)

    keys = ["tooth_iou", "tooth_dice", "accuracy", "nll", "margin_assd", "margin_hd95"] + (["miou"] if C > 2 else [])
    test = {k: patient_bootstrap(tdf[k], tdf.patient_id, seed=cfg.seed) for k in keys}
    pooled_bin = pooled if C == 2 else binarize_confusion(pooled)
    gt_present = pooled.sum(1) > 0
    iou = per_class_iou(pooled)
    iou[~gt_present] = np.nan
    result = {
        "name": cfg.name, "config": asdict(cfg),
        "n_train": len(train_scans), "n_val": len(val_scans), "n_test": len(test_scans),
        "n_siblings": len(split.get("siblings", [])), "patient_overlap": overlap,
        "n_params": n_params, "best_epoch": best_epoch, "best_val": best if best > -math.inf else None,
        "selection_metric": metric, "train_seconds": train_seconds,
        "seconds_per_epoch": float(np.mean([h["train_seconds"] for h in history])) if history else None,
        "test_seconds": time.time() - t0, "test": test,
        "pooled": {**{k: float(v) for k, v in binary_scores(pooled_bin).items()},
                   **({"miou": float(np.nanmean(iou))} if C > 2 else {})},
        "per_class_iou": [None if np.isnan(v) else float(v) for v in iou] if C > 2 else None,
        "tooth_types": tooth_type_scores(pooled) if C > 2 else None,
        "margin_missing": int(tdf.margin_assd.isna().sum()),
        "env": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "python": platform.python_version(), "argv": " ".join(sys.argv)},
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    (out / "last.pt").unlink(missing_ok=True)
    print(f"[{cfg.name}] test " + ", ".join(f"{k} {v['mean']:.4f}" for k, v in test.items()))
    return result


def load_trained(run_dir: Path, device: str | torch.device = "cpu"):
    """(config, model in eval mode, split dict) of a finished run."""
    run_dir = Path(run_dir)
    c = json.loads((run_dir / "config.json").read_text())
    cfg = RunConfig(**{f.name: c[f.name] for f in fields(RunConfig) if f.name in c})
    model = build_model(cfg.model, NUM_CLASSES[cfg.task]).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    return cfg, model, json.loads((run_dir / "split.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--device")
    parse = {"int": int, "float": float, "str": str, "bool": lambda v: v.lower() in ("1", "true", "yes")}
    for f in fields(RunConfig):  # one flag per RunConfig field; annotations are strings here
        kw = {"required": True} if f.default is MISSING else {"default": f.default}
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=parse[f.type], **kw)
    a = vars(ap.parse_args())
    processed, runs, device = a.pop("processed"), a.pop("runs"), a.pop("device")
    run(RunConfig(**a), processed, runs, device)


if __name__ == "__main__":
    main()

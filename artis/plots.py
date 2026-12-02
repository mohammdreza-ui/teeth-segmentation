"""Figures for the report (matplotlib, PNG).

Colours: fixed categorical slots per model (same model = same colour in every
figure), one-hue blue ramp for magnitudes, red only for errors/leakage.
Every figure function returns its path, or None when its runs are not finished yet.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .aggregate import MODEL_LABEL, MODEL_ORDER, collect, paired_diff, per_scan  # noqa: E402
from .config import CLASS_TO_FDI, TOOTH_TYPES, tooth_type  # noqa: E402

# Reference palette (dataviz skill, light mode).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOR = dict(zip(MODEL_ORDER, SERIES))
TYPE_COLOR = {"incisor": SERIES[0], "canine": SERIES[1], "premolar": SERIES[2], "molar": SERIES[6]}
CRITICAL = "#d03b3b"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
        "savefig.dpi": 170, "savefig.bbox": "tight",
    })


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def _metric_name(m: str) -> str:
    return {"tooth_iou": "Tooth IoU (T1)", "miou": "mIoU, 33 classes (T2)", "margin_assd": "Margin ASSD (mm, T1)",
            "tooth_dice": "Tooth Dice"}.get(m, m)


def _models_in(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df.model)]


# --- model comparison -------------------------------------------------------------

def fig_models(df: pd.DataFrame, out: Path):
    d = df[df.split == "patient"]
    panels = [(t, m) for t, m in (("t1", "tooth_iou"), ("t2", "miou"), ("t1", "margin_assd"))
              if not d[d.task == t].empty and m in d]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.0), squeeze=False)
    for ax, (task, m) in zip(axes[0], panels):
        g = d[d.task == task]
        models = _models_in(g)
        for y, model in enumerate(models):
            v = g[g.model == model][m].dropna()
            if v.empty:
                continue
            c = MODEL_COLOR[model]
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.12, 0.12, len(v)), s=18, color=c, alpha=0.45,
                       linewidths=0, zorder=2)
            if len(v) > 1:
                ax.plot([v.mean() - v.std(), v.mean() + v.std()], [y, y], color=c, lw=2, zorder=3)
            ax.scatter([v.mean()], [y], s=70, color=c, edgecolors=SURFACE, linewidths=2, zorder=4)
            ax.annotate(f"{v.mean():.3f}", (v.mean(), y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK2)
        ax.set_yticks(range(len(models)), [MODEL_LABEL[x] for x in models])
        ax.set_ylim(-0.7, len(models) - 0.4)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(_metric_name(m) + ("  ↓ better" if m.startswith("margin") else "  ↑ better"))
        pad = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.08
        ax.set_xlim(ax.get_xlim()[0] - pad, ax.get_xlim()[1] + pad)
    fig.suptitle("Test performance per model (dots = seeds, line = ±1 sd, big dot = mean)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_models.png")


def _slope(ax, a: pd.Series, b: pd.Series, labels: tuple[str, str], colors: tuple[str, str], title: str):
    for va, vb in zip(a, b):
        ax.plot([0, 1], [va, vb], color=AXIS, lw=1.5, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=45, color=colors[0], edgecolors=SURFACE, linewidths=1.5, zorder=2)
    ax.scatter(np.ones(len(b)), b, s=45, color=colors[1], edgecolors=SURFACE, linewidths=1.5, zorder=2)
    diff = np.asarray(b) - np.asarray(a)
    sd = f" ± {diff.std(ddof=1):.3f}" if len(diff) > 1 else ""
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.35, 1.35)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.set_xlabel(f"mean Δ = {diff.mean():+.3f}{sd}  (n = {len(diff)} seeds)", fontsize=8.5)


def fig_paired(comparisons: list[tuple[pd.DataFrame, str, tuple[str, str], tuple[str, str]]], out: Path,
               name: str, title: str):
    """One slope panel per (comparison, task). Each comparison: (paired_diff table, title, labels, colours)."""
    panels = [(d[d.task == task], t, labels, cols) for d, t, labels, cols in comparisons if not d.empty
              for task in sorted(d.task.unique())]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2), squeeze=False)
    for ax, (g, t, labels, cols) in zip(axes[0], panels):
        _slope(ax, g.a, g.b, labels, cols, f"{t} · {g.task.iloc[0].upper()}")
        ax.set_ylabel(_metric_name(g.metric.iloc[0]))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / name)


# --- per-tooth views ----------------------------------------------------------------

def _t2_results(runs_dir: Path) -> list[dict]:
    out = []
    for f in sorted(Path(runs_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        if r["config"]["task"] == "t2" and r["config"]["split"] == "patient":
            r["_dir"] = f.parent
            out.append(r)
    return out


def _arch_positions() -> dict[int, tuple[float, float]]:
    """Schematic chart, viewed facing the patient: upper arch on top with incisors highest,
    lower arch mirrored below, patient right (quadrants 1 and 4) on the viewer's left."""
    pos = {}
    last = np.cos(np.radians(6 + 7 * 12))
    for q, side, up in ((1, -1, 1), (2, 1, 1), (4, -1, -1), (3, 1, -1)):
        for t in range(1, 9):
            phi = np.radians(6 + (t - 1) * 12)
            pos[q * 10 + t] = (side * 9.0 * np.sin(phi), up * (1.2 + 7.0 * (np.cos(phi) - last)))
    return pos


def fig_fdi_chart(runs_dir: Path, out: Path):
    res = _t2_results(runs_dir)
    if not res:
        return None
    by_model: dict[str, list[np.ndarray]] = {}
    for r in res:
        by_model.setdefault(r["config"]["model"], []).append(
            np.array([np.nan if v is None else v for v in r["per_class_iou"]], dtype=float))
    models = [m for m in MODEL_ORDER if m in by_model]
    with np.errstate(all="ignore"):
        means = {m: np.nanmean(np.stack(by_model[m]), 0) for m in models}
    allv = np.concatenate([v[1:] for v in means.values()])
    allv = allv[np.isfinite(allv)]
    if allv.size == 0:
        return None
    norm = Normalize(vmin=max(0.0, np.floor(allv.min() * 10) / 10), vmax=1.0)
    pos = _arch_positions()
    ncol = min(2, len(models))
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow + 0.6), squeeze=False,
                             layout="constrained")
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, m in zip(axes.ravel(), models):
        iou = means[m]
        for c in range(1, 33):
            fdi = CLASS_TO_FDI[c]
            x, y = pos[fdi]
            v = iou[c]
            face = SEQ(norm(v)) if np.isfinite(v) else GRID
            ax.scatter([x], [y], s=300, color=face, edgecolors=SURFACE, linewidths=1.5, zorder=2)
            lum = np.dot(to_rgb(face), [0.299, 0.587, 0.114])
            ax.text(x, y, str(fdi), ha="center", va="center", fontsize=6.5, color="white" if lum < 0.55 else INK,
                    zorder=3)
        ax.set_title(f"{MODEL_LABEL[m]} · {len(by_model[m])} seeds", fontsize=10)
        ax.text(0, 3.4, "upper", ha="center", fontsize=8, color=MUTED)
        ax.text(0, -3.4, "lower", ha="center", fontsize=8, color=MUTED)
        ax.text(-10.6, 0, "patient\nright", ha="center", va="center", fontsize=7.5, color=MUTED)
        ax.text(10.6, 0, "patient\nleft", ha="center", va="center", fontsize=7.5, color=MUTED)
        ax.set_xlim(-12, 12)
        ax.set_ylim(-9.2, 9.2)
        ax.set_aspect("equal")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), location="bottom", shrink=0.5, aspect=30)
    cb.set_label("test IoU per FDI position (pooled)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Per-tooth test IoU on a dental chart (T2; gray = no test vertices)", fontsize=10, color=INK2)
    return _save(fig, out / "fig_fdi_chart.png")


def _best_t2(runs_dir: Path):
    res = _t2_results(runs_dir)
    if not res:
        return None, []
    score: dict[str, list[float]] = {}
    for r in res:
        score.setdefault(r["config"]["model"], []).append(r["test"]["miou"]["mean"])
    best = max(score, key=lambda m: np.nanmean(score[m]))
    return best, [r for r in res if r["config"]["model"] == best]


def fig_confusion(runs_dir: Path, out: Path):
    best, runs = _best_t2(runs_dir)
    if not best:
        return None
    conf = sum(np.load(r["_dir"] / "confusion.npy") for r in runs).astype(float)
    rows = conf.sum(1, keepdims=True)
    norm_conf = np.divide(conf, rows, out=np.zeros_like(conf), where=rows > 0)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(np.where(norm_conf > 0, norm_conf, np.nan), cmap=SEQ, norm=LogNorm(vmin=1e-4, vmax=1))
    labels = ["G"] + [str(f) for f in CLASS_TO_FDI[1:]]
    ax.set_xticks(range(33), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(33), labels, fontsize=7)
    for b in (0.5, 8.5, 16.5, 24.5):
        ax.axhline(b, color=AXIS, lw=0.8)
        ax.axvline(b, color=AXIS, lw=0.8)
    ax.grid(False)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(f"Row-normalised confusion, {MODEL_LABEL[best]} (T2, {len(runs)} seeds pooled)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("share of the true class's vertices (log scale)", color=INK2)
    cb.outline.set_visible(False)
    return _save(fig, out / "fig_confusion.png")


def fig_tooth_types(runs_dir: Path, out: Path):
    rows = []
    for r in _t2_results(runs_dir):
        for tt in TOOTH_TYPES:
            rows.append({"model": r["config"]["model"], "type": tt, "iou": r["tooth_types"][tt]["iou"]})
    if not rows:
        return None
    d = pd.DataFrame(rows)
    models = _models_in(d)
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, m in enumerate(models):
        g = d[d.model == m].groupby("type").iou
        mean, sd = g.mean().reindex(TOOTH_TYPES), g.std().reindex(TOOTH_TYPES)
        x = np.arange(len(TOOTH_TYPES)) + (i - (len(models) - 1) / 2) * w
        ax.bar(x, mean, width=w, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=2, label=MODEL_LABEL[m])
        ax.errorbar(x, mean, yerr=sd.fillna(0), fmt="none", ecolor=INK2, elinewidth=1, capsize=0)
    ax.set_xticks(range(len(TOOTH_TYPES)), [t.capitalize() + "s" for t in TOOTH_TYPES])
    ax.set_ylabel("mean IoU of the type's FDI classes")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    ax.set_title("Where the labelling errors are: IoU by tooth type (T2, mean ± sd over seeds)", pad=26)
    return _save(fig, out / "fig_tooth_types.png")


# --- distributions and curves ---------------------------------------------------------

def fig_margin(scans: pd.DataFrame, out: Path):
    d = scans[(scans.split == "patient") & (scans.task == "t1")] if not scans.empty else scans
    if d.empty or d.margin_assd.dropna().empty:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    hi = np.nanpercentile(d.margin_assd, 99)
    for m in _models_in(d):
        v = np.sort(d[d.model == m].margin_assd.dropna().to_numpy())
        y = np.arange(1, len(v) + 1) / len(v)
        ax.plot(v, y, color=MODEL_COLOR[m], label=f"{MODEL_LABEL[m]} (median {np.median(v):.2f} mm)")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("margin ASSD per test scan (mm)")
    ax.set_ylabel("share of scans ≤ x")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Tooth–gingiva boundary error (T1, all seeds pooled; left = better)")
    return _save(fig, out / "fig_margin.png")


def fig_curves(runs_dir: Path, out: Path):
    """Training loss, validation loss and validation score per epoch (thin = seeds, thick = mean)."""
    rows = []
    for f in sorted(Path(runs_dir).glob("*/history.csv")):
        c = json.loads((f.parent / "config.json").read_text())
        if c["split"] != "patient":
            continue
        h = pd.read_csv(f)
        h["model"], h["task"], h["seed"] = c["model"], c["task"], c["seed"]
        rows.append(h)
    if not rows:
        return None
    d = pd.concat(rows)
    tasks = sorted(d.task.unique())
    panels = [("train_loss", "training loss"), ("val_loss", "validation loss (NLL)"), ("val", None)]
    panels = [p for p in panels if p[0] in d]
    fig, axes = plt.subplots(len(panels), len(tasks), figsize=(4.8 * len(tasks), 2.7 * len(panels)), squeeze=False,
                             sharex="col")
    for j, task in enumerate(tasks):
        g = d[d.task == task]
        for i, (col, title) in enumerate(panels):
            ax = axes[i, j]
            for m in _models_in(g):
                gm = g[g.model == m].dropna(subset=[col])
                for _, gs in gm.groupby("seed"):
                    ax.plot(gs.epoch, gs[col], color=MODEL_COLOR[m], lw=0.8, alpha=0.3)
                mean = gm.groupby("epoch")[col].mean()
                ax.plot(mean.index, mean, color=MODEL_COLOR[m], label=MODEL_LABEL[m],
                        marker="o" if col != "train_loss" else None, ms=3)
            ax.set_title(f"{task.upper()} · " + (title or f"validation {'tooth IoU' if task == 't1' else 'mIoU'}"))
        axes[-1, j].set_xlabel("epoch")
        axes[0, j].legend(fontsize=8)
    fig.suptitle("Training → validation per epoch (thin = seeds, thick = mean; model kept at best validation)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_curves.png")


def fig_test_distributions(scans: pd.DataFrame, out: Path):
    """Per-scan test scores per model, split by jaw: is the mean hiding bad scans?"""
    d = scans[scans.split == "patient"] if not scans.empty else scans
    if d.empty:
        return None
    tasks = [(t, m) for t, m in (("t1", "tooth_iou"), ("t2", "miou")) if not d[d.task == t].empty and m in d]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 3.4), squeeze=False)
    jaw_color = {"lower": SERIES[6], "upper": SERIES[4]}  # slots no model uses
    for ax, (task, m) in zip(axes[0], tasks):
        g = d[d.task == task]
        models = _models_in(g)
        for i, model in enumerate(models):
            for k, jaw in enumerate(("lower", "upper")):
                v = g[(g.model == model) & (g.jaw == jaw)][m].dropna().to_numpy()
                if not len(v):
                    continue
                x = i + (k - 0.5) * 0.34
                ax.boxplot([v], positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=SURFACE, edgecolor=AXIS), medianprops=dict(color=INK, lw=1.5),
                           whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
                jit = np.random.default_rng(i * 2 + k).uniform(-0.1, 0.1, len(v))
                ax.scatter(x + jit, v, s=6, color=jaw_color[jaw], alpha=0.55, linewidths=0, zorder=3)
        ax.set_xticks(range(len(models)), [MODEL_LABEL[x] for x in models], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{_metric_name(m)} per test scan (all seeds)")
    handles = [Patch(color=jaw_color[j], label=f"{j} jaw") for j in ("lower", "upper")]
    axes[0, -1].legend(handles=handles, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out / "fig_test_distributions.png")


def fig_missing_teeth(scans: pd.DataFrame, processed: Path | None, out: Path):
    """T2 score against the number of teeth in the scan: are gaps (missing teeth) harder to label?"""
    if scans.empty or processed is None or not (Path(processed) / "manifest.csv").exists():
        return None
    d = scans[(scans.split == "patient") & (scans.task == "t2")]
    if d.empty or "miou" not in d:
        return None
    man = pd.read_csv(Path(processed) / "manifest.csv", usecols=["scan_id", "n_teeth"])
    d = d.merge(man, on="scan_id")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for m in _models_in(d):
        g = d[d.model == m].groupby("n_teeth").miou.agg(["mean", "count"])
        g = g[g["count"] >= 3]
        ax.plot(g.index, g["mean"], color=MODEL_COLOR[m], marker="o", ms=4, label=MODEL_LABEL[m])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("teeth in the scan (fewer = more missing teeth)")
    ax.set_ylabel("mean test mIoU")
    ax.legend(fontsize=8.5)
    ax.set_title("FDI labelling vs number of teeth (T2; points with ≥3 scans)")
    return _save(fig, out / "fig_missing_teeth.png")


# --- example segmentations -------------------------------------------------------------

def _shade(hex_color: str, amount: float) -> tuple:
    r = np.array(to_rgb(hex_color))
    return tuple(r + (1 - r) * amount)


def _class_colors() -> np.ndarray:
    cols = [to_rgb(GRID)]
    for c in range(1, 33):
        fdi = CLASS_TO_FDI[c]
        cols.append(_shade(TYPE_COLOR[tooth_type(fdi)], 0.45 if fdi % 2 else 0.0))  # alternate neighbours
    return np.array(cols)


def _occlusal_view(pos: np.ndarray, normal: np.ndarray):
    c = pos - pos.mean(0)
    _, _, vt = np.linalg.svd(c[:: max(1, len(c) // 5000)], full_matrices=False)
    axis = vt[2] if vt[2] @ normal.sum(0) >= 0 else -vt[2]
    xy = np.stack([c @ vt[0], c @ np.cross(axis, vt[0])], 1)
    return xy, np.argsort(c @ axis)  # draw the highest (crown) points last


def fig_examples(runs_dir: Path, processed: Path | None, out: Path):
    if processed is None:
        return None
    best, runs = _best_t2(runs_dir)
    if not best:
        return None
    r = sorted(runs, key=lambda x: x["config"]["seed"])[0]
    scans = pd.read_csv(r["_dir"] / "test_scans.csv").sort_values("miou").reset_index(drop=True)
    picks = [("typical (median mIoU)", scans.iloc[len(scans) // 2]), ("hard (10th percentile)",
                                                                       scans.iloc[int(len(scans) * 0.1)])]
    preds = np.load(r["_dir"] / "preds.npz")
    colors = _class_colors()
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.3 * len(picks)), squeeze=False)
    for row, (label, s) in zip(axes, picks):
        with np.load(Path(processed) / "scans" / f"{s.scan_id}.npz") as d:
            pos, nrm, y = d["pos"], d["normal"], d["y"].astype(int)
        pred = preds[s.scan_id].astype(int)
        xy, order = _occlusal_view(pos, nrm)
        wrong = (pred != y) & (y >= 0)
        for ax, lab, title in ((row[0], y, "ground truth"), (row[1], pred, "prediction")):
            ax.scatter(xy[order, 0], xy[order, 1], c=colors[np.clip(lab[order], 0, 32)], s=1.2, linewidths=0)
            for c in np.unique(lab[lab > 0]):
                cx, cy = np.median(xy[lab == c], 0)
                ax.text(cx, cy, str(CLASS_TO_FDI[c]), fontsize=7, ha="center", va="center", color=INK,
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.8))
            ax.set_title(f"{title}" + (f" · {label}" if ax is row[0] else ""))
        err_col = np.where(wrong[order, None], to_rgb(CRITICAL), to_rgb(GRID))
        row[2].scatter(xy[order, 0], xy[order, 1], c=err_col, s=1.2, linewidths=0)
        row[2].set_title(f"errors: {wrong.mean():.1%} of vertices · mIoU {s.miou:.3f}")
        for ax in row:
            ax.set_aspect("equal")
            ax.set_axis_off()
    handles = [Patch(color=TYPE_COLOR[t], label=t) for t in TOOTH_TYPES] + \
              [Patch(color=GRID, label="gingiva"), Patch(color=CRITICAL, label="wrong label")]
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=8.5)
    fig.suptitle(f"{MODEL_LABEL[best]} on held-out scans (occlusal view, seed {r['config']['seed']}). "
                 "Adjacent teeth of one type alternate light/dark.", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return _save(fig, out / "fig_examples.png")


# --- data -----------------------------------------------------------------------------

def fig_dataset(processed: Path | None, out: Path):
    if processed is None or not (Path(processed) / "manifest.csv").exists():
        return None
    df = pd.read_csv(Path(processed) / "manifest.csv", dtype={"teeth": str})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    axes[0].hist(df.n_vertices_raw / 1000, bins=30, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    axes[0].set_xlabel("vertices per raw scan (thousands)")
    axes[0].set_ylabel("scans")
    axes[0].set_title("Scan resolution")
    counts = df.n_teeth.value_counts().sort_index()
    axes[1].bar(counts.index, counts.values, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
    axes[1].set_xlabel("teeth per scan")
    axes[1].set_title("Teeth per scan")
    present = pd.Series(0, index=CLASS_TO_FDI[1:])
    for t in df.teeth.fillna(""):
        for f in str(t).split():
            if int(f) in present.index:
                present[int(f)] += 1
    jaw_n = df.jaw.value_counts()
    frac = [present[f] / max(1, jaw_n.get("upper" if f // 10 in (1, 2) else "lower", 1)) for f in present.index]
    axes[2].bar(range(32), frac, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
    axes[2].set_xticks(range(32), present.index, rotation=90, fontsize=7.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("share of that jaw's scans")
    axes[2].set_title("How often each FDI tooth is present (wisdom teeth 18/28/38/48 are rare)")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, out / "fig_dataset.png")


def fig_official_split(audit_path: Path, out: Path):
    if not audit_path.exists():
        return None
    a = json.loads(audit_path.read_text()).get("official_split")
    if not a:
        return None
    parts = [("train only", a["patients_only_train"], SERIES[0]),
             ("both train and test", a["patients_in_both"], CRITICAL),
             ("test only", a["patients_only_test"], SERIES[2])]
    total = sum(p[1] for p in parts)
    fig, ax = plt.subplots(figsize=(8, 1.7))
    left = 0
    for name, n, c in parts:
        ax.barh([0], [n], left=left, color=c, edgecolor=SURFACE, linewidth=2, height=0.55)
        if n:
            ax.text(left + n / 2, 0, f"{name}\n{n} ({n / total:.0%})", ha="center", va="center", fontsize=8.5,
                    color="white")
        left += n
    ax.set_xlim(0, total)
    ax.set_axis_off()
    ax.set_title(f"Official Teeth3DS split, by patient: {a['patients_in_both']} patients have\n"
                 "one jaw in train and the other jaw in test", fontsize=10)
    return _save(fig, out / "fig_official_split.png")


def make_all(runs_dir: Path, out: Path, processed: Path | None = None, leak_model: str = "dgcnn") -> list[str]:
    _style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(runs_dir)
    scans = per_scan(runs_dir)

    jobs = [("dataset", lambda: fig_dataset(processed, out)),
            ("official split", lambda: fig_official_split(out / "audit.json", out))]
    if not df.empty:
        mk = paired_diff(df[df.split == "patient"], "patient", "patient", "gnn_knn", "gnn_mesh")
        leak = paired_diff(df, "leak_clean", "leak_sibling", leak_model, leak_model)
        scan = paired_diff(df, "patient", "scan", leak_model, leak_model)
        lm = MODEL_LABEL.get(leak_model, leak_model)
        jobs += [
            ("models", lambda: fig_models(df, out)),
            ("mesh vs knn", lambda: fig_paired(
                [(mk, "GNN graph", ("kNN", "mesh"), (MODEL_COLOR["gnn_knn"], MODEL_COLOR["gnn_mesh"]))],
                out, "fig_mesh_vs_knn.png", "Same GNN, only the graph differs (lines = seeds)")),
            ("leakage", lambda: fig_paired(
                [(leak, "Leakage", ("clean", "sibling in train"), (SERIES[0], CRITICAL)),
                 (scan, "Split level", ("patient", "scan"), (SERIES[0], CRITICAL))], out, "fig_leakage.png",
                f"{lm}. Leakage: same test set, the other jaw of each test patient in training or not. "
                "Split level: scan- vs patient-level split (different test sets). Lines = seeds.")),
            ("fdi chart", lambda: fig_fdi_chart(runs_dir, out)),
            ("confusion", lambda: fig_confusion(runs_dir, out)),
            ("tooth types", lambda: fig_tooth_types(runs_dir, out)),
            ("margin", lambda: fig_margin(scans, out)),
            ("curves", lambda: fig_curves(runs_dir, out)),
            ("test distributions", lambda: fig_test_distributions(scans, out)),
            ("missing teeth", lambda: fig_missing_teeth(scans, processed, out)),
            ("examples", lambda: fig_examples(runs_dir, processed, out)),
        ]
    made = []
    for name, job in jobs:
        try:
            p = job()
            if p:
                made.append(str(p))
                print(f"figure: {p}")
        except Exception:  # one broken figure must not lose the rest of the report
            print(f"figure '{name}' failed:\n{traceback.format_exc()}")
    return made


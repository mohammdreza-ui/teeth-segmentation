"""Phase 3 figures (robustness, explainability, calibration, source proxy). Same palette as plots.py."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .aggregate import MODEL_LABEL, MODEL_ORDER
from .calibrate import DIST_LABELS, GROUP_NAMES
from .corrupt import AXIS_LABEL, LEVELS
from .plots import (AXIS, CRITICAL, INK, INK2, MODEL_COLOR, SEQ, SERIES, SURFACE, _models_in, _occlusal_view, _save,
                    _style)

DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#86b6ef", "#f0efec", "#ef9a9a", "#e34948"])
GROUP_COLOR = {"xyz": SERIES[0], "normal": SERIES[1], "curvature": SERIES[2]}
METHOD_LABEL = {"grad": "gradient", "gxi": "gradient × input", "ig": "Integrated Gradients",
                "gnnexplainer": "GNNExplainer"}
TASK_METRIC = {"t1": "tooth IoU", "t2": "mIoU"}


def _read(out: Path, name: str) -> pd.DataFrame:
    f = out / f"table_{name}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def fig_robustness(out: Path):
    d = _read(out, "robustness")
    if d.empty:
        return None
    tasks = sorted(d.task.unique())
    kinds = list(LEVELS)
    fig, axes = plt.subplots(len(tasks), len(kinds), figsize=(3.3 * len(kinds), 2.9 * len(tasks)), squeeze=False)
    for i, task in enumerate(tasks):
        for j, kind in enumerate(kinds):
            ax = axes[i, j]
            g = d[(d.task == task) & (d.kind == kind)]
            for m in _models_in(g):
                s = g[g.model == m].groupby("level").score
                mean, sd = s.mean().sort_index(), s.std().sort_index().fillna(0)
                ax.plot(mean.index, mean, color=MODEL_COLOR[m], marker="o", ms=4, label=MODEL_LABEL[m])
                ax.fill_between(mean.index, mean - sd, mean + sd, color=MODEL_COLOR[m], alpha=0.12, linewidth=0)
            if kind == "density":
                ax.invert_xaxis()
            clean = {"density": 1.0, "holes": 0.0, "noise": 0.0, "scale": 1.0}[kind]
            ax.axvline(clean, color=AXIS, lw=1, ls=":")
            ax.set_xlabel(AXIS_LABEL[kind], fontsize=8.5)
            ax.set_title(f"{task.upper()} · {kind}")
            if j == 0:
                ax.set_ylabel(f"test {TASK_METRIC[task]}")
        axes[i, 0].legend(fontsize=7.5)
    fig.suptitle("Robustness to simulated shift at test time (dotted line = clean data; worse to the right, "
                 "except scale)", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_robustness.png")


def fig_channels(out: Path):
    d = _read(out, "channels")
    if d.empty:
        return None
    tasks = sorted(d.task.unique())
    cols = [(mode, g) for mode in ("zero", "permute") for g in ("xyz", "normal", "curvature")]
    vmax = max(0.05, float(np.nanmax(np.abs(d["drop"]))))
    fig, axes = plt.subplots(len(tasks), 1, figsize=(8.2, 2.9 * len(tasks)), squeeze=False)
    for ax, task in zip(axes[:, 0], tasks):
        g = d[d.task == task]
        models = _models_in(g)
        mat = np.array([[g[(g.model == m) & (g["mode"] == mo) & (g.group == gr)]["drop"].mean() for mo, gr in cols]
                        for m in models])
        im = ax.imshow(mat, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                ax.text(c, r, f"{mat[r, c]:+.2f}", ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(cols)), [f"{mo}\n{gr}" for mo, gr in cols], fontsize=8)
        ax.set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models], fontsize=8.5)
        ax.grid(False)
        ax.axvline(2.5, color=SURFACE, lw=3)
        base = g.groupby("model").base.mean()
        ax.set_title(f"{task.upper()}: drop in test {TASK_METRIC[task]} when a channel group is ablated", fontsize=10)
        ax.set_xlabel("unablated: " + ", ".join(f"{MODEL_LABEL[m]} {base[m]:.2f}" for m in models), fontsize=7.5)
    fig.tight_layout()
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.02)
    cb.set_label("score drop (red = worse)", color=INK2)
    cb.outline.set_visible(False)
    return _save(fig, out / "fig_channel_importance.png")


def fig_attribution_share(out: Path):
    d = _read(out, "attribution")
    if d.empty:
        return None
    keys = [(m, me) for m in _models_in(d) for me in METHOD_LABEL if not d[(d.model == m) & (d.method == me)].empty]
    fig, ax = plt.subplots(figsize=(7.6, 0.34 * len(keys) + 1.3))
    for y, (m, me) in enumerate(keys):
        g = d[(d.model == m) & (d.method == me)][["xyz", "normal", "curvature"]].mean()
        left = 0
        for grp in ("xyz", "normal", "curvature"):
            ax.barh(y, g[grp], left=left, color=GROUP_COLOR[grp], edgecolor=SURFACE, linewidth=2, height=0.7,
                    label=grp if y == 0 else None)
            if g[grp] > 0.08:
                ax.text(left + g[grp] / 2, y, f"{g[grp]:.0%}", ha="center", va="center", fontsize=7.5, color="white")
            left += g[grp]
    ax.set_yticks(range(len(keys)), [f"{MODEL_LABEL[m]} · {METHOD_LABEL[me]}" for m, me in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    ax.set_xlabel("share of total |attribution| at tooth–gingiva margin vertices (T1)")
    return _save(fig, out / "fig_attribution_share.png")


def fig_sanity(out: Path):
    d = _read(out, "attribution")
    if d.empty:
        return None
    methods = [m for m in METHOD_LABEL if m in set(d.method)]
    models = _models_in(d)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    w = 0.8 / len(models)
    for ax, part, title in ((axes[0], "head", "classifier head re-initialised"),
                            (axes[1], "all", "all weights re-initialised")):
        for i, m in enumerate(models):
            vals = [d[(d.model == m) & (d.method == me)][f"spearman_{part}"].mean() for me in methods]
            x = np.arange(len(methods)) + (i - (len(models) - 1) / 2) * w
            ax.bar(x, vals, width=w, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1.5, label=MODEL_LABEL[m])
        ax.set_xticks(range(len(methods)), [METHOD_LABEL[me].replace(" ", "\n", 1) for me in methods], fontsize=8.5)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_ylim(-0.2, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Spearman ρ, original vs randomised map")
    axes[1].legend(fontsize=8)
    fig.suptitle("Sanity check: a faithful map should change when the model is randomised (low ρ is good)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_sanity.png")


def fig_saliency(out: Path, processed: Path | None):
    if processed is None:
        return None
    files = sorted((out / "explain").glob("*_maps.npz"))
    if not files:
        return None
    att = _read(out, "attribution")
    items = sorted(((f.name.split("__")[1], f) for f in files), key=lambda t: MODEL_ORDER.index(t[0]))
    methods = ["grad", "gxi", "ig", "gnnexplainer"]
    cols = methods + ["ig_random"]
    fig, axes = plt.subplots(len(items), len(cols), figsize=(3.0 * len(cols), 2.5 * len(items)), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for r, (model, f) in enumerate(items):
        mp = np.load(f)
        scan_id = str(mp["scan_id"])
        with np.load(Path(processed) / "scans" / f"{scan_id}.npz") as d:
            pos, nrm = d["pos"], d["normal"]
        xy, order = _occlusal_view(pos, nrm)
        tg = mp["targets"]
        for c, key in enumerate(cols):
            ax = axes[r, c]
            if key not in mp.files:
                ax.text(0.5, 0.5, f"{METHOD_LABEL[key]}:\nGNN models only", ha="center", va="center",
                        fontsize=8.5, color=INK2, transform=ax.transAxes)
                continue
            v = mp[key]
            lo, hi = np.percentile(v, [1, 99])  # GNNExplainer masks are not near zero, so stretch both ends
            v = (v - lo) / (hi - lo + 1e-12)
            ax.scatter(xy[order, 0], xy[order, 1], c=np.clip(v[order], 0, 1), cmap=SEQ, s=0.8, linewidths=0)
            ax.scatter(xy[tg, 0], xy[tg, 1], s=0.3, color=CRITICAL, linewidths=0, alpha=0.5)
            ax.set_aspect("equal")
            base = key.replace("_random", "")
            rho = att[(att.model == model) & (att.method == base)]["spearman_all"].mean() if not att.empty else np.nan
            label = METHOD_LABEL[base] + (" — random weights" if key.endswith("_random") else "")
            ax.set_title(f"{label}\nρ vs random = {rho:.2f}" if not key.endswith("_random") else label, fontsize=8.5)
        axes[r, 0].text(-0.08, 0.5, MODEL_LABEL[model], transform=axes[r, 0].transAxes, rotation=90, va="center",
                        ha="right", fontsize=9.5, fontweight="bold")
    fig.suptitle("Attribution for the tooth/gingiva decision at margin vertices (red dots), T1, held-out scan; "
                 "darker = larger |attribution|", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_saliency.png")


def _calib_files(out: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((out / "calibration").glob("*.json"))]


def fig_reliability(out: Path):
    res = _calib_files(out)
    if not res:
        return None
    tasks = sorted({r["task"] for r in res})
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 4.0), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
        rs = [r for r in res if r["task"] == task]
        for m in _models_in(pd.DataFrame({"model": [r["config"]["model"] for r in rs]})):
            mine = [r for r in rs if r["config"]["model"] == m]
            rel = pd.concat([pd.DataFrame(r["reliability"]) for r in mine])
            g = rel.groupby("bin").agg(conf=("confidence", "mean"), acc=("accuracy", "mean"), n=("count", "sum"))
            g = g[g.n > 50]
            e = np.mean([r["ece"] for r in mine])
            ax.plot(g.conf, g.acc, color=MODEL_COLOR[m], marker="o", ms=3, label=f"{MODEL_LABEL[m]} (ECE {e:.3f})")
        ax.set_xlabel("confidence (top-class probability)")
        ax.set_ylabel("accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.set_title(f"{task.upper()} · reliability (test vertices)")
    fig.tight_layout()
    return _save(fig, out / "fig_reliability.png")


def fig_ece_groups(out: Path):
    d = _read(out, "calibration_groups")
    if d.empty:
        return None
    tasks = sorted(d.task.unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 3.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        g = d[d.task == task]
        models = _models_in(g)
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            s = g[g.model == m].groupby("group").ece
            mean, sd = s.mean().reindex(GROUP_NAMES), s.std().reindex(GROUP_NAMES).fillna(0)
            x = np.arange(len(GROUP_NAMES)) + (i - (len(models) - 1) / 2) * w
            ax.bar(x, mean, width=w, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1.5, label=MODEL_LABEL[m])
            ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK2, elinewidth=1)
        ax.set_xticks(range(len(GROUP_NAMES)), GROUP_NAMES)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("ECE (lower = better calibrated)")
        ax.set_title(f"{task.upper()} · calibration error by true tooth type")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out / "fig_ece_groups.png")


def fig_coverage(out: Path, alpha: float = 0.05):
    grp, dist = _read(out, "calibration_groups"), _read(out, "calibration_distance")
    if grp.empty:
        return None
    tasks = sorted(grp.task.unique())
    col = f"coverage_{alpha}"
    fig, axes = plt.subplots(len(tasks), 2, figsize=(11, 3.0 * len(tasks)), squeeze=False)
    for i, task in enumerate(tasks):
        for j, (d, key, cats, title) in enumerate(
                ((grp, "group", GROUP_NAMES, "by true tooth type"),
                 (dist, "distance_mm", DIST_LABELS, "by distance to the tooth–gingiva boundary (mm)"))):
            ax = axes[i, j]
            g = d[d.task == task]
            models = _models_in(g)
            for k, m in enumerate(models):
                s = g[g.model == m].groupby(key)[col]
                mean, sd = s.mean().reindex(cats), s.std().reindex(cats).fillna(0)
                x = np.arange(len(cats)) + (k - (len(models) - 1) / 2) * 0.16
                ax.errorbar(x, mean, yerr=sd, fmt="o", color=MODEL_COLOR[m], ms=5, elinewidth=1.2,
                            label=MODEL_LABEL[m])
            ax.axhline(1 - alpha, color=CRITICAL, lw=1.2, ls="--")
            ax.text(len(cats) - 0.5, 1 - alpha, f" nominal {1 - alpha:.0%}", color=CRITICAL, fontsize=8, va="bottom",
                    ha="right")
            ax.set_xticks(range(len(cats)), cats)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel("empirical coverage")
            ax.set_title(f"{task.upper()} · conformal coverage {title}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper center", bbox_to_anchor=(0.5, 0.955), fontsize=8.5)
    fig.suptitle(f"Split-conformal sets (LAC, α = {alpha}, calibrated on validation patients): does the 95 % "
                 "guarantee hold in every subgroup?", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, out / "fig_coverage.png")


def fig_source_proxy(out: Path, processed: Path | None):
    f = out / "source_proxy.json"
    if not f.exists() or processed is None:
        return None
    sp = json.loads(f.read_text())
    if not sp.get("available"):
        return None
    m = pd.read_csv(Path(processed) / "manifest.csv")
    parts = sorted(m.zip_part.unique())
    short = [p.replace("data_part_", "part ").replace(".zip", "") for p in parts]
    panels = [("n_vertices_raw", "raw vertices per scan"), ("density_raw", "raw vertices per mm²")]
    perf = pd.DataFrame(sp.get("performance", []))
    fig, axes = plt.subplots(1, len(panels) + (1 if not perf.empty else 0), figsize=(13, 3.2), squeeze=False)
    for ax, (col, title) in zip(axes[0], panels):
        data = [m[m.zip_part == p][col].dropna() for p in parts]
        ax.boxplot(data, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cde2fb", edgecolor=AXIS),
                   medianprops=dict(color=INK), whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
        ax.set_xticks(range(1, len(parts) + 1), short, fontsize=8)
        p = sp["kruskal_p"].get(col)
        ax.set_title(f"{title}\nKruskal–Wallis p = {p:.2g}" if p is not None else title, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    if not perf.empty:
        ax = axes[0, -1]
        g = perf[perf.task == "t2"] if (perf.task == "t2").any() else perf
        for mdl in _models_in(g):
            s = g[g.model == mdl].groupby("zip_part").score.mean().reindex(parts)
            ax.plot(range(1, len(parts) + 1), s.values, color=MODEL_COLOR[mdl], marker="o", ms=4,
                    label=MODEL_LABEL[mdl])
        ax.set_xticks(range(1, len(parts) + 1), short, fontsize=8)
        task = g.task.iloc[0]
        ps = [v for k, v in sp.get("performance_kruskal_p", {}).items() if k.endswith(f"/{task}") and v is not None]
        sub = f"\nKruskal–Wallis p = {min(ps):.2g} … {max(ps):.2g} across models" if ps else ""
        ax.set_title(f"test {TASK_METRIC[task]} by zip part (all seeds){sub}", fontsize=9.5)
        ax.legend(fontsize=7)
    fig.suptitle("Do scans differ between the seven OSF zip parts? (a possible, unconfirmed proxy for source)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig_source_proxy.png")


def make_all(out: Path, processed: Path | None = None) -> list[str]:
    _style()
    out = Path(out)
    jobs = [("robustness", lambda: fig_robustness(out)), ("channels", lambda: fig_channels(out)),
            ("attribution share", lambda: fig_attribution_share(out)), ("sanity", lambda: fig_sanity(out)),
            ("saliency", lambda: fig_saliency(out, processed)), ("reliability", lambda: fig_reliability(out)),
            ("ece groups", lambda: fig_ece_groups(out)), ("coverage", lambda: fig_coverage(out)),
            ("source proxy", lambda: fig_source_proxy(out, processed))]
    made = []
    for name, job in jobs:
        try:
            p = job()
            if p:
                made.append(str(p))
                print(f"figure: {p}")
        except Exception:
            print(f"figure '{name}' failed:\n{traceback.format_exc()}")
    return made


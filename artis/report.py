"""Technical report (PDF + Markdown) assembled from the results; every number is read from files.

The PDF is laid out with matplotlib only (no LaTeX needed on Kaggle). The Markdown copy
has the same content, for editing or converting before uploading to Zenodo.

    python -m artis.report --runs runs --results results --out results/report --author "Your Name"
"""
from __future__ import annotations

import argparse
import json
import os
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .aggregate import MODEL_LABEL, MODEL_ORDER, collect, paired_diff  # noqa: E402
from .calibrate import GROUP_NAMES  # noqa: E402
from .logutil import log_to  # noqa: E402

TITLE = ("Patient-level evaluation of point-cloud and mesh-graph networks for tooth segmentation "
         "and FDI labelling on Teeth3DS+")


@dataclass
class Block:
    kind: str                 # h1 | p | bullets | table | fig
    text: str = ""
    items: list = field(default_factory=list)
    table: pd.DataFrame | None = None
    path: Path | None = None
    width: float = 1.0


def _pm(s: pd.Series, digits: int = 3) -> str:
    s = s.dropna()
    if s.empty:
        return "–"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}" if len(s) > 1 else f"{s.mean():.{digits}f}"


NICE = {"tooth_iou": "tooth IoU", "miou": "mIoU"}


def _diff_sentence(d: pd.DataFrame, what: str, a: str, b: str) -> str:
    if d.empty:
        return ""
    out = []
    for task, g in d.groupby("task"):
        sd = f" ± {g['diff'].std(ddof=1):.3f}" if len(g) > 1 else ""
        out.append(f"{task.upper()} {NICE.get(g.metric.iloc[0], g.metric.iloc[0])}: {b} − {a} = {g['diff'].mean():+.3f}{sd} "
                   f"(positive in {int((g['diff'] > 0).sum())} of {len(g)} seeds)")
    return f"{what}: " + "; ".join(out) + "."


def _table(folder: Path, name: str) -> pd.DataFrame:
    f = folder / f"table_{name}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def build(runs: Path, results: Path, phase3: Path, leak_model: str = "dgcnn") -> list[Block]:
    B: list[Block] = []
    df = collect(runs)
    audit = json.loads((results / "audit.json").read_text()) if (results / "audit.json").exists() else None
    pat = df[df.split == "patient"] if not df.empty else df
    n_seeds = int(pat.seed.nunique()) if not pat.empty else 0
    seeds_txt = "one seed" if n_seeds == 1 else f"{n_seeds} seeds"

    # --- abstract
    abstract = ["We compare PointNet++, DGCNN and a graph neural network on mesh edges for per-vertex "
                "tooth/gingiva segmentation (T1) and FDI tooth labelling (T2, 33 classes) on Teeth3DS+ "
                "(1,800 intra-oral scans of 900 patients), with patient-level splits."]
    for task, metric in (("t1", "tooth_iou"), ("t2", "miou")):
        g = pat[pat.task == task] if not pat.empty else pat
        if not g.empty and metric in g:
            best = g.groupby("model")[metric].mean().idxmax()
            abstract.append(f"Best {task.upper()} model: {MODEL_LABEL[best]} ({NICE[metric]} "
                            f"{_pm(g[g.model == best][metric])}"
                            + (f", mean ± sd over {len(g[g.model == best])} seeds)." if n_seeds > 1 else ", one seed)."))
    if audit and "official_split" in audit:
        o = audit["official_split"]
        abstract.append(f"The Teeth3DS split is not patient-level: {o['patients_in_both']} patients have one jaw "
                        "in train and the other in test.")
    mk = paired_diff(pat, "patient", "patient", "gnn_knn", "gnn_mesh") if not pat.empty else pd.DataFrame()
    leak = paired_diff(df, "leak_clean", "leak_sibling", leak_model, leak_model) if not df.empty else pd.DataFrame()
    abstract += [s for s in (_diff_sentence(mk, "Mesh edges vs kNN graph (same GNN)", "kNN", "mesh"),
                             _diff_sentence(leak, "Adding the test patient's other jaw to training", "clean",
                                            "sibling")) if s]
    abstract.append("We also report channel ablations and attribution maps with a randomisation sanity check, "
                    "robustness curves under simulated shift, and calibration with conformal coverage by tooth "
                    "type and distance to the tooth–gingiva boundary. Nothing here is a clinical measurement.")
    B.append(Block("h1", "Abstract"))
    B.append(Block("p", " ".join(abstract)))

    B.append(Block("h1", "1  Data and split audit"))
    if audit:
        B.append(Block("p", (
            f"Teeth3DS+ (CC BY-NC-ND 4.0) provides one OBJ mesh per jaw with per-vertex FDI labels. We processed "
            f"{audit['scans']} scans of {audit['patients']} patients ({audit['patients_with_both_jaws']} with both "
            f"jaws). Raw scans have a median of {audit['raw_vertices']['50%']:.0f} vertices; voxel clustering "
            f"reduces them to about {audit['simplified_vertices']['50%']:.0f} "
            f"(voxel ≈ {audit['voxel_size']['50%']:.2f} mm). The median largest extent is {audit['largest_extent']['50%']:.1f} mm. Teeth carry "
            f"{audit.get('tooth_vertex_fraction_raw', {}).get('50%', float('nan')):.0%} of raw but "
            f"{audit.get('tooth_vertex_fraction_simplified', {}).get('50%', float('nan')):.0%} of simplified "
            "vertices, so scores here weight surface area more evenly than raw-vertex scores.")))
        if "official_split" in audit:
            o = audit["official_split"]
            B.append(Block("p", f"Teeth3DS split: {o['train_scans']} train and {o['test_scans']} test scans; "
                                f"{o['patients_in_both']} patients appear on both sides "
                                f"({o['test_scans_with_sibling_in_train']} test scans have their sibling jaw in "
                                "training). All main results therefore use our own 70/10/20 split by patient."))
    B.append(Block("h1", "2  Methods"))
    B.append(Block("bullets", items=[
        "Input per vertex (7 channels): xyz (centred, one global label-free scale), unit normal, curvature proxy "
        "(mean 1 − nᵢ·nⱼ over mesh neighbours).",
        "PointNet++ (SSG) and DGCNN see random subsets of 4,096 vertices; at test time three random partitions "
        "cover every vertex. The GNN (EdgeConv-style layers, global max-pooled context) sees the whole mesh, "
        "either with mesh edges or with a kNN graph of equal degree; only the edge set differs.",
        "AdamW, cosine schedule, 40 epochs, cross-entropy (T2 weighted 1/√frequency), model selection on validation; "
        f"no hyper-parameter tuning. {seeds_txt.capitalize()} (each seed sets both the split and the initialisation).",
        "Leakage experiment: test = one random jaw per test patient; the 'sibling' arm adds the other jaw to "
        "training and removes as many random training scans, so training size and test set are identical.",
        "Metrics on every vertex of the simplified mesh; 95 % CIs by bootstrap over patients. Margin error = "
        "distance between predicted and true tooth–gingiva boundary vertices (mm), a segmentation proxy.",
    ]))

    B.append(Block("h1", "3  Segmentation and labelling"))
    if not pat.empty:
        rows = []
        for m in [m for m in MODEL_ORDER if m in set(pat.model)]:
            g1, g2 = pat[(pat.model == m) & (pat.task == "t1")], pat[(pat.model == m) & (pat.task == "t2")]
            rows.append({"model": MODEL_LABEL[m], "T1 tooth IoU": _pm(g1.get("tooth_iou", pd.Series(dtype=float))),
                         "T1 margin ASSD (mm)": _pm(g1.get("margin_assd", pd.Series(dtype=float)), 2),
                         "T2 mIoU": _pm(g2.get("miou", pd.Series(dtype=float))),
                         "T2 tooth IoU": _pm(g2.get("tooth_iou", pd.Series(dtype=float)))})
        B.append(Block("table", "Table 1. Test results, patient-level split" +
                       (", mean ± sd over seeds." if n_seeds > 1 else ", one seed."),
                       table=pd.DataFrame(rows)))
    for name, cap in (("fig_models.png", "Figure 1. Per-model test scores (dots = seeds)."),
                      ("fig_fdi_chart.png", "Figure 2. Test IoU per FDI position (T2).")):
        if (results / name).exists():
            B.append(Block("fig", cap, path=results / name, width=0.95 if "models" in name else 0.62))
    for s in (_diff_sentence(mk, "Mesh vs kNN graph", "kNN", "mesh"),
              _diff_sentence(leak, "Leakage experiment", "clean", "sibling")):
        if s:
            B.append(Block("p", s))
    if (results / "fig_leakage.png").exists():
        B.append(Block("fig", "Figure 3. Leakage (identical test sets) and scan- vs patient-level splits; "
                              "lines = seeds.", path=results / "fig_leakage.png", width=0.95))

    ch, at = _table(phase3, "channels"), _table(phase3, "attribution")
    if not ch.empty or not at.empty:
        B.append(Block("h1", "4  Which geometric features drive the predictions?"))
        B.append(Block("p", "We ablate one channel group at test time (set to zero, or permuted across vertices) "
                            "and measure the score drop. For the point models xyz also defines neighbourhoods, so "
                            "ablating it destroys the geometry; the GNNs keep their graph. Attribution maps "
                            "(gradient, gradient × input, Integrated Gradients, and GNNExplainer for the GNNs) "
                            "explain the T1 decision at true margin vertices. A sanity check re-initialises the "
                            "weights: maps that stay similar (high Spearman ρ) do not reflect the trained model. "
                            "These are statements about model inputs, not clinical causes."))
    if not ch.empty:
        t = ch.groupby(["task", "model", "mode", "group"])["drop"].mean()
        short = {"xyz": "xyz", "normal": "normal", "curvature": "curv."}
        rows = []
        for task in sorted(ch.task.unique()):
            for m in [m for m in MODEL_ORDER if (task, m) in t.index.droplevel([2, 3])]:
                rows.append({"task": task.upper(), "model": MODEL_LABEL[m],
                             **{f"{short[g]} {'zero' if mo == 'zero' else 'perm.'}": f"{t[(task, m, mo, g)]:+.3f}"
                                for mo in ("zero", "permute") for g in ("xyz", "normal", "curvature")
                                if (task, m, mo, g) in t.index}})
        B.append(Block("table", "Table 2. Score drop when a channel group is zeroed or permuted (positive = worse).",
                       table=pd.DataFrame(rows)))
        perm = ch[ch["mode"] == "permute"].groupby(["task", "model", "group"])["drop"].mean()
        top = [f"{MODEL_LABEL[m]} {task.upper()}: {g.droplevel([0, 1]).idxmax()}"
               for (task, m), g in perm.groupby(level=[0, 1])]
        B.append(Block("p", "Channel group whose permutation hurts most: " + "; ".join(top) + "."))
    for name, cap, w in (("fig_saliency.png", "Figure 4. Attribution maps for margin decisions (T1).", 0.98),
                         ("fig_sanity.png", "Figure 5. Randomisation sanity check (low ρ = faithful).", 0.85)):
        if (phase3 / name).exists():
            B.append(Block("fig", cap, path=phase3 / name, width=w))
    if not at.empty:
        s = at.groupby("method")[["spearman_all"]].mean()["spearman_all"]
        B.append(Block("p", "Mean Spearman ρ between original and fully randomised maps: " +
                       ", ".join(f"{k} {v:.2f}" for k, v in s.items()) + "."))

    rb = _table(phase3, "robustness")
    if not rb.empty:
        B.append(Block("h1", "5  Robustness to simulated shift"))
        worst = []
        for (task, m, kind), g in rb.groupby(["task", "model", "kind"]):
            clean = g[g.level == {"density": 1.0, "holes": 0.0, "noise": 0.0, "scale": 1.0}[kind]].score.mean()
            worst.append({"task": task, "model": m, "kind": kind, "drop": clean - g.score.min()})
        w = pd.DataFrame(worst).sort_values("drop", ascending=False).head(3)
        B.append(Block("p", "Density, random holes, position noise and scale are made worse step by step at test "
                            "time. Real scanner shift cannot be tested: the data has no scanner metadata. Largest "
                            "drops: " + "; ".join(f"{MODEL_LABEL[r.model]} {r.task.upper()} under {r.kind} "
                                                  f"(−{r.drop:.3f})" for r in w.itertuples()) + "."))
        if (phase3 / "fig_robustness.png").exists():
            B.append(Block("fig", "Figure 6. Score vs corruption severity.", path=phase3 / "fig_robustness.png"))

    cg = _table(phase3, "calibration_groups")
    if not cg.empty:
        B.append(Block("h1", "6  Calibration and conformal coverage"))
        B.append(Block("p", "Split conformal sets (LAC score, α = 0.05) are calibrated on validation patients and "
                            "evaluated on test vertices. Vertices within a scan are not independent, so the "
                            "guarantee is approximate; the question is whether nominal 95 % coverage holds in every "
                            "subgroup or only on average."))
        rows = []
        for task in sorted(cg.task.unique()):
            for m in [m for m in MODEL_ORDER if m in set(cg[cg.task == task].model)]:
                g = cg[(cg.task == task) & (cg.model == m)].groupby("group")
                cov, e = g["coverage_0.05"].mean(), g["ece"].mean()
                rows.append({"task": task.upper(), "model": MODEL_LABEL[m],
                             **{gr: f"{cov.get(gr, float('nan')):.3f} / {e.get(gr, float('nan')):.3f}"
                                for gr in GROUP_NAMES}})
        B.append(Block("table", "Table 3. Coverage (target 0.95) / ECE by true tooth type.", table=pd.DataFrame(rows)))
        cd = _table(phase3, "calibration_distance")
        lows = []
        for name, d, key in (("tooth type", cg, "group"), ("distance to boundary (mm)", cd, "distance_mm")):
            if d.empty:
                continue
            g = d.groupby(["task", "model", key])["coverage_0.05"].mean()
            for (task, m), x in g.groupby(level=[0, 1]):
                k = x.droplevel([0, 1]).idxmin()
                lows.append(f"{MODEL_LABEL[m]} {task.upper()} by {name}: {x.min():.3f} at {k}")
        if lows:
            B.append(Block("p", "Lowest subgroup coverage (nominal 0.95): " + "; ".join(lows) + "."))
        if (phase3 / "fig_coverage.png").exists():
            B.append(Block("fig", "Figure 7. Coverage by tooth type and by distance to the boundary.",
                           path=phase3 / "fig_coverage.png"))

    B.append(Block("h1", "7  Limitations"))
    B.append(Block("bullets", items=[
        "One public dataset, no external validation and no scanner metadata; robustness is tested only on simulated "
        "shifts.",
        "Simplification to about 10k vertices limits boundary precision; margin errors below the voxel size are not "
        "meaningful. The margin metric is not a gingival recession measurement.",
        "No hyper-parameter tuning. " + (
            "A single seed: there is no estimate of how much results vary with the split and initialisation; the "
            "patient-bootstrap intervals only cover test-set sampling, so small differences between models are "
            "not conclusive." if n_seeds == 1 else
            f"Only {n_seeds} seeds, so differences of the size of the seed spread are not conclusive."),
        "Attribution methods can be unfaithful; the randomisation check is necessary, not sufficient.",
    ]))
    B.append(Block("h1", "References"))
    B.append(Block("bullets", items=[
        "Ben-Hamadou et al. Teeth3DS+: an extended benchmark for intra-oral 3D scans analysis. arXiv:2210.06094.",
        "Qi et al. PointNet++. NeurIPS 2017. Wang et al. Dynamic graph CNN. ACM TOG 2019.",
        "Fey & Lenssen. PyTorch Geometric. 2019. Ying et al. GNNExplainer. NeurIPS 2019.",
        "Sundararajan et al. Integrated Gradients. ICML 2017. Adebayo et al. Sanity checks for saliency maps. "
        "NeurIPS 2018.",
        "Angelopoulos & Bates. A gentle introduction to conformal prediction. arXiv:2107.07511.",
    ]))
    return B


# --- PDF layout ----------------------------------------------------------------------

PAGE_W, PAGE_H, MARGIN = 8.27, 11.69, 0.75
TEXT_W = PAGE_W - 2 * MARGIN


class _Pdf:
    def __init__(self, path: Path, short_title: str):
        self.pdf = PdfPages(path)
        self.short = short_title
        self.page = 0
        self.fig = None
        self.y = 0.0
        self._new()

    def _new(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.page += 1
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.fig.text(MARGIN / PAGE_W, 0.4 / PAGE_H, self.short, fontsize=7, color="#898781")
        self.fig.text(1 - MARGIN / PAGE_W, 0.4 / PAGE_H, str(self.page), fontsize=7, color="#898781", ha="right")
        self.y = PAGE_H - MARGIN

    def need(self, h: float):
        if self.y - h < MARGIN:
            self._new()

    def text(self, s: str, size: float = 9.0, weight: str = "normal", indent: float = 0.0, gap: float = 0.08,
             color: str = "#0b0b0b"):
        chars = int((TEXT_W - indent) * 72 / (size * (0.6 if weight == "bold" else 0.53)))
        lines = textwrap.wrap(s, chars) or [""]
        lh = size * 1.38 / 72
        for line in lines:
            self.need(lh)
            self.fig.text((MARGIN + indent) / PAGE_W, self.y / PAGE_H, line, fontsize=size, weight=weight,
                          va="top", color=color)
            self.y -= lh
        self.y -= gap

    def table(self, df: pd.DataFrame, caption: str):
        cols = list(df.columns)
        cells = [[str(c) for c in cols]] + [[str(v) for v in r] for r in df.itertuples(index=False)]
        widths = [max(len(row[i]) * (1.12 if r == 0 else 1.0) for r, row in enumerate(cells)) + 2
                  for i in range(len(cols))]
        size = min(8.0, TEXT_W * 72 / (sum(widths) * 0.52))
        scale = TEXT_W / sum(widths)
        lh = size * 1.5 / 72
        self.need(lh * (len(cells) + 2))
        self.text(caption, size=8.5, weight="bold", gap=0.03)
        top = self.y
        for r, row in enumerate(cells):
            x = MARGIN
            for i, v in enumerate(row):
                self.fig.text(x / PAGE_W, self.y / PAGE_H, v, fontsize=size, va="top",
                              weight="bold" if r == 0 else "normal", color="#0b0b0b")
                x += widths[i] * scale
            self.y -= lh
            if r == 0:
                self.fig.add_artist(plt.Line2D([MARGIN / PAGE_W, (PAGE_W - MARGIN) / PAGE_W],
                                               [(self.y + 0.03) / PAGE_H] * 2, color="#c3c2b7", lw=0.6))
        for yy in (top + 0.03, self.y + 0.03):
            self.fig.add_artist(plt.Line2D([MARGIN / PAGE_W, (PAGE_W - MARGIN) / PAGE_W], [yy / PAGE_H] * 2,
                                           color="#52514e", lw=0.8))
        self.y -= 0.12

    def image(self, path: Path, caption: str, width: float):
        img = mpimg.imread(path)
        w = TEXT_W * width
        h = w * img.shape[0] / img.shape[1]
        max_h = PAGE_H - 2 * MARGIN - 0.5
        if h > max_h:
            w, h = w * max_h / h, max_h
        self.need(h + 0.3)
        left = MARGIN + (TEXT_W - w) / 2
        ax = self.fig.add_axes([left / PAGE_W, (self.y - h) / PAGE_H, w / PAGE_W, h / PAGE_H])
        ax.imshow(img)
        ax.set_axis_off()
        self.y -= h + 0.05
        self.text(caption, size=8, color="#52514e", gap=0.15)

    def close(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.pdf.close()


def render_pdf(blocks: list[Block], path: Path, author: str, affiliation: str) -> int:
    doc = _Pdf(path, "Teeth3DS+ patient-level evaluation report")
    doc.text(TITLE, size=15, weight="bold", gap=0.12)
    doc.text(author + (f" · {affiliation}" if affiliation else ""), size=10, gap=0.02)
    doc.text(f"Technical report · {time.strftime('%B %Y')} · code: GitHub repository", size=8.5, color="#52514e",
             gap=0.2)
    for b in blocks:
        if b.kind == "h1":
            doc.need(0.6)
            doc.y -= 0.06
            doc.text(b.text, size=11.5, weight="bold", gap=0.06)
        elif b.kind == "p":
            doc.text(b.text)
        elif b.kind == "bullets":
            for it in b.items:
                doc.text("•  " + it, indent=0.1, gap=0.03)
            doc.y -= 0.06
        elif b.kind == "table":
            doc.table(b.table, b.text)
        elif b.kind == "fig":
            doc.image(b.path, b.text, b.width)
    doc.close()
    return doc.page


def render_md(blocks: list[Block], path: Path, author: str, affiliation: str) -> None:
    lines = [f"# {TITLE}", "", f"{author}" + (f", {affiliation}" if affiliation else ""), ""]
    for b in blocks:
        if b.kind == "h1":
            lines += [f"## {b.text}", ""]
        elif b.kind == "p":
            lines += [b.text, ""]
        elif b.kind == "bullets":
            lines += [f"- {it}" for it in b.items] + [""]
        elif b.kind == "table":
            cols = list(b.table.columns)
            lines += [f"**{b.text}**", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in b.table.itertuples(index=False)] + [""]
        elif b.kind == "fig":
            lines += [f"![{b.text}]({os.path.relpath(b.path, path.parent)})", f"*{b.text}*", ""]
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--phase3", type=Path, help="default: <results>/phase3")
    ap.add_argument("--out", type=Path, help="default: <results>/report")
    ap.add_argument("--author", default="AUTHOR NAME")
    ap.add_argument("--affiliation", default="")
    ap.add_argument("--leak-model", default="dgcnn")
    a = ap.parse_args()
    phase3 = a.phase3 or a.results / "phase3"
    out = a.out or a.results / "report"
    out.mkdir(parents=True, exist_ok=True)
    with log_to(out / "report.log", "report"):
        blocks = build(a.runs, a.results, phase3, a.leak_model)
        pages = render_pdf(blocks, out / "Teeth3DS_technical_report.pdf", a.author, a.affiliation)
        render_md(blocks, out / "Teeth3DS_technical_report.md", a.author, a.affiliation)
        print(f"report: {pages} pages -> {out}")


if __name__ == "__main__":
    main()

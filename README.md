<div align="center">

# 🦷 ARTIS

### Tooth segmentation & FDI labelling on real intra-oral 3D scans — evaluated *without* patient leakage, and stress-tested where averages hide failures

**PointNet++ · DGCNN · Graph Neural Networks on the mesh · Explainability · Robustness · Conformal prediction**

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.8-3C2179)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/mohmdrezasalehi/artis)
![Tests](https://img.shields.io/badge/tests-42%20passing-2ea44f)
![Data](https://img.shields.io/badge/data-Teeth3DS%2B%20(CC%20BY--NC--ND)-lightgrey)

*1,800 real intra-oral scans · 900 patients · 4 models · 2 tasks · 11 training runs · 24 phase-3 analyses · one command*

</div>

---

## ✨ Highlights

| | Finding |
|---|---|
| 🎯 **Accurate** | Tooth vs gingiva: **IoU 0.962–0.967**. FDI labelling of 33 classes: **mIoU 0.82–0.85** — on held-out *patients*, every vertex counted, 95 % bootstrap CIs over patients. |
| 🔍 **Leak found in the official benchmark split** | **382 of 900 patients** have one jaw in the official train set and the other jaw in the test set. All results here use a strict patient-level split instead. |
| ⚠️ **The average hides the margin** | Conformal prediction sets hit their **95 %** target overall — but only **73 %** (tooth/gingiva) and **83 %** (FDI) within **0.5 mm of the tooth–gingiva boundary**, and 92–94 % on molars. |
| 🕸️ **Mesh connectivity pays off under noise** | On clean scans, mesh-edge and kNN graphs tie. With 0.25 mm position noise the mesh GNN keeps **IoU 0.75** vs **0.56** for the identical kNN GNN (0.47 vs 0.06 at 0.5 mm). It also wins on molars (IoU 0.63 vs 0.59). |
| 🧭 **What the models look at** | Shuffling xyz or normals destroys performance (−0.76 to −0.86 mIoU); the curvature channel barely matters (≤ −0.04). Attribution maps were *sanity-checked* by weight randomisation — only some methods pass. |
| 🔁 **Reproducible on free hardware** | The full pipeline — download, preprocessing, training, phase 3 and a PDF report — runs unattended on Kaggle in **≈ 5.5 h** (2 × T4), resumes across sessions and logs everything. |

<p align="center">
  <img src="docs/figures/fig_models.png" width="100%" alt="Test scores per model">
</p>

> **Scope.** This is a methods study, not a clinical tool. Nothing here measures restorations, gingival recession,
> calculus or hygiene. The "margin" metric is the distance between predicted and true tooth–gingiva *boundaries*
> on the mesh — a segmentation proxy, not a recession measurement. Hyper-parameters were not tuned.

---

## 📋 Table of contents

1. [Why this project](#-why-this-project)
2. [Research questions — and the answers](#-research-questions--and-the-answers)
3. [Pipeline](#-pipeline)
4. [Data & split audit](#-data--split-audit)
5. [Results](#-results)
6. [Phase 3 — explainability, robustness, calibration](#-phase-3--explainability-robustness-calibration)
7. [Reproduce it](#-reproduce-it)
8. [Repository layout](#-repository-layout)
9. [Limitations & next steps](#-limitations--next-steps)
10. [Citation, references, license](#-citation-references-license)

---

## 💡 Why this project

Deep learning on intra-oral scans is usually reported as one number on one split. Two things can make that number
misleading:

1. **Leakage.** Every patient contributes an upper *and* a lower jaw. If they end up on different sides of the split,
   the test set is not made of unseen people.
2. **Averages.** A model can be excellent on average and unreliable exactly where it matters — at the
   tooth–gingiva boundary, or on molars.

ARTIS measures both: a strict **patient-level** evaluation with a controlled leakage experiment, and a **phase 3**
that looks at which inputs drive the models, how they break under simulated shift, and whether their uncertainty
holds up in every subgroup.

---

## ❓ Research questions — and the answers

| # | Question | Answer (seed 0) | Confidence |
|---|---|---|---|
| **RQ1** | How well do point-cloud networks segment teeth (**T1**) and label them by FDI position (**T2**, 33 classes)? | **Very well**: T1 IoU 0.962–0.965, T2 mIoU 0.845–0.847 for PointNet++ / DGCNN. Molars are the hardest teeth (IoU 0.69–0.71). | ✅ answered |
| **RQ2** | Does using the **mesh connectivity** help, versus a spatial kNN graph with the same number of edges? | **Not on clean scans** (Δ +0.001 IoU, +0.007 mIoU). **Yes on molars** (+0.045 IoU) and **clearly under noise** (T1 IoU 0.75 vs 0.56 at σ = 0.25 mm). | ✅ direction clear; small clean-data gap needs more seeds |
| **RQ3** | Does a scan-level split (the other jaw in training) **inflate** the score? | **No measurable inflation**: identical test set, identical train size, sibling jaw in or out → mIoU 0.849 vs 0.847 (Δ −0.002). | ✅ no effect found; seeds 1–2 will bound it |
| **P3-a** | Which geometric features drive the predictions? | **Position and normals**; the curvature proxy contributes almost nothing. | ✅ answered |
| **P3-b** | How robust are the models to simulated shift? | Robust to **holes, scale and resolution down to 30 %**; **fragile to position noise** (≥ 0.25 mm). | ✅ answered (scanner shift not testable: no metadata) |
| **P3-c** | Does 95 % conformal coverage hold in **every subgroup**? | **No** — it holds on average but drops to **73 % / 83 %** within 0.5 mm of the margin and to **92–94 %** on molars. | ✅ the strongest finding |

---

## 🔧 Pipeline

```mermaid
flowchart LR
    A["OSF<br/>7 zips · 8.9 GB<br/>md5-verified"] --> B["Preprocess<br/>read straight from zips<br/>~115k → 10k vertices"]
    B --> C["Phase 0 audit<br/>units · orientation<br/>official-split leak"]
    B --> D["Patient-level splits<br/>70/10/20 + leakage arms"]
    D --> E["Train<br/>PointNet++ · DGCNN<br/>GNN-mesh · GNN-kNN"]
    E --> F["Evaluate every vertex<br/>patient bootstrap CIs"]
    F --> G["Phase 3<br/>explain · robustness<br/>calibration · conformal"]
    G --> H["Figures · tables<br/>PDF technical report"]
```

| Stage | What happens |
|---|---|
| **Download** (`artis.download`) | Streams the 7 OSF zips with md5 verification and three fallback routes (OSF's direct links were unreliable during development). |
| **Preprocess** (`artis.preprocess`) | Reads meshes directly from the zips; voxel-clusters each scan to ~10k vertices (labels by majority vote); stores normals, a curvature proxy, mesh edges and a kNN graph. |
| **Features** | 7 channels per vertex: xyz (centred, one global label-free scale), unit normal, curvature proxy. |
| **Models** (`artis/models`) | PointNet++ (SSG) and DGCNN in plain PyTorch — no compiled extensions; an EdgeConv-style GNN in PyTorch Geometric that runs on **either** mesh edges **or** a kNN graph with k = round(mean mesh degree), so only the edge set differs. |
| **Training** | AdamW, cosine schedule, 40 epochs, cross-entropy (T2 weighted 1/√freq.), mild rotation/scale/jitter augmentation (no mirroring — it would swap FDI sides), mixed precision, model selection on validation. |
| **Evaluation** | Every vertex of the simplified mesh; point models cover all vertices with 3 random partitions of 4,096 points; 95 % CIs by bootstrap over **patients**. |

---

## 🔎 Data & split audit

[Teeth3DS+](https://crns-smartvision.github.io/teeth3ds/) (Ben-Hamadou et al.) — one OBJ mesh per jaw with per-vertex
FDI labels. The phase-0 audit (`artis.audit`, full output in [`docs/audit.json`](docs/audit.json)) checked:

| Check | Result |
|---|---|
| Scans / patients | **1,800 / 900**, every patient with both jaws, **0** preprocessing errors |
| Mesh size | median **114,560** raw vertices → **9,996** after simplification (voxel ≈ 0.70 mm) |
| Units | median largest extent **80.6 mm** → millimetres |
| Orientation | occlusal axes almost identical across scans (resultant length 0.996 lower / 0.997 upper) |
| Labels | 0 invalid FDI codes; median 14 teeth per scan (8–16) |
| **Official split** | **not patient-level: 382 patients appear on both sides** (382 of 600 test scans have their sibling jaw in training) |

<p align="center"><img src="docs/figures/fig_official_split.png" width="75%" alt="Official split audit"></p>

<details>
<summary>Dataset overview (scan resolution, teeth per scan, FDI frequency)</summary>
<p align="center"><img src="docs/figures/fig_dataset.png" width="100%" alt="Dataset overview"></p>
</details>

---

## 📊 Results

All numbers: held-out **patients**, every vertex of the simplified mesh, seed 0, 95 % bootstrap CI over patients
(360 test scans, 180 patients).

### Segmentation (T1) and FDI labelling (T2)

| Model | T1 tooth IoU | T1 margin ASSD (mm) | T1 margin HD95 (mm) | T2 mIoU (33 classes) | T2 tooth IoU |
|---|---|---|---|---|---|
| PointNet++ | 0.965 [0.961, 0.967] | **0.17** [0.16, 0.18] | **1.02** | 0.845 [0.829, 0.861] | 0.930 |
| DGCNN | 0.962 [0.959, 0.965] | 0.19 [0.18, 0.21] | 1.17 | **0.847** [0.830, 0.863] | 0.927 |
| GNN · mesh edges | **0.967** [0.964, 0.969] | **0.17** [0.16, 0.19] | 1.19 | 0.831 [0.812, 0.849] | **0.933** |
| GNN · kNN graph | 0.966 [0.963, 0.968] | 0.18 [0.17, 0.19] | 1.26 | 0.824 [0.806, 0.842] | 0.928 |

The models are within each other's confidence intervals; with one seed no model is declared "the best".

### Where the errors are

| Model | Incisor IoU | Canine IoU | Premolar IoU | **Molar IoU** |
|---|---|---|---|---|
| PointNet++ | 0.882 | 0.896 | 0.870 | **0.709** |
| DGCNN | 0.885 | 0.893 | 0.857 | **0.690** |
| GNN · mesh edges | 0.883 | 0.881 | 0.843 | **0.633** |
| GNN · kNN graph | 0.877 | 0.876 | 0.841 | **0.588** |

Molars are hardest everywhere: missing teeth shift the labels by one position along the arch (e.g. 27 predicted as 26).

<table>
<tr>
<td width="50%"><img src="docs/figures/fig_fdi_chart.png" alt="IoU per FDI position"></td>
<td width="50%"><img src="docs/figures/fig_confusion.png" alt="Confusion matrix"></td>
</tr>
<tr>
<td align="center"><sub>IoU per FDI position on a dental chart</sub></td>
<td align="center"><sub>Row-normalised 33 × 33 confusion (log scale): errors sit next to the diagonal</sub></td>
</tr>
</table>

### RQ2 — mesh edges vs kNN graph (same GNN, only the graph differs)

| | Mesh | kNN | Δ |
|---|---|---|---|
| T1 tooth IoU (clean) | 0.967 | 0.966 | +0.001 |
| T2 mIoU (clean) | 0.831 | 0.824 | +0.007 |
| T2 molar IoU | 0.633 | 0.588 | **+0.045** |
| T1 IoU, noise σ = 0.25 mm | 0.754 | 0.562 | **+0.192** |
| T1 IoU, noise σ = 0.50 mm | 0.471 | 0.056 | **+0.415** |

Mesh connectivity does not change when vertices are jittered; a kNN graph rebuilt from noisy positions does.

### RQ3 — does seeing the patient's other jaw inflate the score?

| Arm (DGCNN, T2, identical 180-scan test set, identical train size) | mIoU |
|---|---|
| clean — the other jaw is never used | 0.849 [0.831, 0.865] |
| sibling — the other jaw is in the training set | 0.847 [0.827, 0.865] |
| **difference** | **−0.002** |

The upper and lower jaw are different surfaces; for this task, training on one does not leak the other.

<details>
<summary>Training curves, per-scan distributions, margin error, missing teeth</summary>

<p align="center"><img src="docs/figures/fig_curves.png" width="90%" alt="Training curves"></p>
<p align="center"><img src="docs/figures/fig_test_distributions.png" width="100%" alt="Per-scan test scores"></p>
<p align="center"><img src="docs/figures/fig_margin.png" width="70%" alt="Margin error distribution"></p>
<p align="center"><img src="docs/figures/fig_missing_teeth.png" width="65%" alt="Score vs number of teeth"></p>
<p align="center"><img src="docs/figures/fig_tooth_types.png" width="80%" alt="IoU by tooth type"></p>
</details>

---

## 🧪 Phase 3 — explainability, robustness, calibration

### Which geometric features drive the predictions?

Each channel group is **permuted across vertices** at test time (score drop, T2 mIoU; higher = more important):

| Model | xyz | normal | curvature |
|---|---|---|---|
| PointNet++ | −0.834 | −0.823 | −0.040 |
| DGCNN | −0.847 | −0.762 | −0.021 |
| GNN · mesh | −0.837 | −0.803 | −0.021 |
| GNN · kNN | −0.855 | −0.778 | −0.016 |

**Attribution maps** (gradient, gradient × input, Integrated Gradients, GNNExplainer) explain the decision at true
margin vertices. Because attribution methods can look plausible while ignoring the model, every map was
**sanity-checked** (Adebayo et al., 2018): re-initialise the weights and measure how similar the map stays.

| Spearman ρ, original vs randomised map (lower = more faithful) | gradient | gradient × input | Integrated Gradients | GNNExplainer |
|---|---|---|---|---|
| PointNet++ | 0.51 | 0.50 | 0.38 | – |
| DGCNN | **0.11** | **0.20** | 0.40 | – |
| GNN · mesh | 0.48 | 0.50 | 0.56 | **0.30** |
| GNN · kNN | 0.46 | 0.47 | 0.56 | 0.38 |

Only some maps pass cleanly, so the channel ablations — a direct test of model behaviour — carry the main claim.
Claims are about model *inputs*, never about clinical causes.

<table>
<tr>
<td width="50%"><img src="docs/figures/fig_channel_importance.png" alt="Channel importance"></td>
<td width="50%"><img src="docs/figures/fig_sanity.png" alt="Sanity check"></td>
</tr>
</table>

### How robust are the models to simulated shift?

Resolution, random holes, position noise and scale are made worse step by step at test time (T2 mIoU, 100 test scans):

| Model | clean | resolution 30 % | holes 30 % | noise 0.25 mm | scale × 1.2 |
|---|---|---|---|---|---|
| PointNet++ | 0.854 | 0.810 | 0.783 | 0.287 | 0.788 |
| DGCNN | 0.859 | 0.810 | 0.796 | **0.504** | 0.855 |
| GNN · mesh | 0.869 | 0.731 | 0.805 | 0.407 | 0.865 |
| GNN · kNN | 0.872 | 0.756 | **0.827** | 0.326 | 0.867 |

<p align="center"><img src="docs/figures/fig_robustness.png" width="100%" alt="Robustness curves"></p>

Real scanner shift cannot be tested — Teeth3DS+ has no scanner metadata. As a weak proxy, the seven OSF zip parts were
compared: parts 1–2 have clearly denser meshes than parts 3–6 (≈ 15 vs ≈ 12–13 vertices/mm², Kruskal–Wallis
p ≈ 2 × 10⁻¹⁵) and T2 scores differ between parts for three of four models (p = 0.005–0.03, uncorrected). This hints
at more than one acquisition batch; it is not proof.

### Is the uncertainty trustworthy everywhere?

Calibration is excellent on average (ECE 0.001–0.003 for T1, 0.007–0.019 for T2). Split-conformal prediction sets
(LAC, α = 0.05, calibrated on validation patients) reach their **95 %** target overall — **but not where it matters**:

| Subgroup | T1 coverage | T2 coverage |
|---|---|---|
| All vertices | 0.948–0.949 | 0.945–0.950 |
| Incisors | 0.949–0.954 | 0.968–0.974 |
| **Molars** | **0.930–0.937** | **0.921–0.939** |
| **< 0.5 mm from the tooth–gingiva boundary** | **0.724–0.733** | **0.831–0.839** |
| ≥ 4 mm from the boundary | 0.995–0.998 | 0.978–0.988 |

<p align="center"><img src="docs/figures/fig_coverage.png" width="100%" alt="Conformal coverage by subgroup"></p>

The marginal guarantee is honest *on average*, and a quarter of the hardest vertices still fall outside their sets.
Group-conditional (Mondrian) calibration is the natural fix and the next step.

<details>
<summary>Reliability diagrams, ECE by tooth type, attribution shares, zip-part comparison</summary>

<p align="center"><img src="docs/figures/fig_reliability.png" width="75%" alt="Reliability diagrams"></p>
<p align="center"><img src="docs/figures/fig_ece_groups.png" width="100%" alt="ECE by tooth type"></p>
<p align="center"><img src="docs/figures/fig_attribution_share.png" width="75%" alt="Attribution shares"></p>
<p align="center"><img src="docs/figures/fig_source_proxy.png" width="100%" alt="Zip-part comparison"></p>
</details>

---

## 🚀 Reproduce it

### On Kaggle (recommended — free GPUs)

📓 **Kaggle notebook:** [kaggle.com/code/mohmdrezasalehi/artis](https://www.kaggle.com/code/mohmdrezasalehi/artis)

1. Upload this repository as a **private** Kaggle Dataset (or set `REPO_URL` to a clone URL).
2. Import [`notebooks/artis_kaggle.ipynb`](notebooks/artis_kaggle.ipynb); Settings → **GPU T4 × 2**, **Internet on**;
   keep the notebook private (the data licence forbids redistribution).
3. Set `SEEDS` and `AUTHOR` in the config cell → **Save Version → Save & Run All**. You can close the browser.
4. Everything lands in the version's *Output*: runs, figures, tables, phase-3 results, the PDF report and all logs.
   To continue in a new session, turn the output into a dataset and attach it — finished runs are skipped.

| Measured on Kaggle (2 × T4) | Time |
|---|---|
| Download 8.9 GB + preprocessing of 1,800 scans | ≈ 30 min |
| Training, 11 runs × 40 epochs (one seed, 2 GPUs in parallel) | ≈ 4 h |
| Phase 3 (24 analyses) + report | ≈ 1 h |
| Per epoch: PointNet++ / DGCNN / GNN | 30 s / 48 s / 70 s |

### Locally

```bash
pip install -r requirements.txt        # torch from pytorch.org for your CUDA; no torch-scatter/cluster needed
python -m artis.download   --zips-dir /data/teeth3ds_zips --splits-dir data/splits
python -m artis.preprocess --zips-dir /data/teeth3ds_zips --out-dir data/processed
python -m artis.audit      --processed data/processed --splits data/splits --out results
python -m artis.experiments --processed data/processed --runs runs --group phase1 phase2 leakage scansplit --seeds 0
python -m artis.aggregate  --runs runs --out results --processed data/processed
python -m artis.phase3     --runs runs --processed data/processed --out results/phase3
python -m artis.report     --runs runs --results results --author "Your Name"
```

### Tests — no download needed

```bash
pytest -q tests        # 42 tests: mesh ops, splits, metrics, models, corruptions, conformal, end-to-end pipeline
```

`artis.synthetic` writes a synthetic dataset **in the exact Teeth3DS+ file format**, so the whole pipeline — preprocessing,
all four models, phase 3 and the PDF report — is exercised end to end in CI-sized runs.

---

## 📁 Repository layout

```
artis/
├── download.py        OSF download with md5 checks and fallback routes
├── preprocess.py      zips → one .npz per scan (simplified mesh, features, graphs)
├── mesh.py            OBJ parsing, voxel clustering, normals, curvature, graphs
├── audit.py           phase 0: units, orientation, labels, official-split leak
├── splits.py          patient / scan / leakage-arm splits
├── models/            PointNet++, DGCNN (plain PyTorch), mesh/kNN GNN (PyG)
├── train.py           one run: training, resume, evaluation, bootstrap CIs
├── experiments.py     the experiment grid, multi-GPU sharding, time budget
├── corrupt.py         simulated shifts: resolution, holes, noise, scale
├── explain.py         channel ablation, gradient/IG/GNNExplainer, sanity checks
├── calibrate.py       ECE, split-conformal coverage by tooth type and margin distance
├── phase3.py          runs all phase-3 analyses (resumable)
├── aggregate.py · plots.py · plots_phase3.py · report.py   tables, figures, PDF
└── synthetic.py       Teeth3DS+-format synthetic data for tests
notebooks/artis_kaggle.ipynb   one-click Kaggle run
docs/                          result figures and tables shown above
tests/                         42 tests
```

Every run keeps `train.log` (timestamped, per epoch), `history.csv`, `result.json` (means + CIs), per-scan test
metrics and predictions; runners, preprocessing, phase 3 and the report write their own logs and an
`environment.json` with library versions and GPU.

---

## 🧭 Limitations & next steps

**Limitations**
- **One seed** so far: split and initialisation variance is not yet measured; small differences between models are
  not conclusive. Bootstrap CIs cover test-set sampling only.
- One public dataset; no external validation, no scanner metadata, robustness tested on *simulated* shifts.
- Simplification to ~10k vertices (≈ 0.7 mm) limits boundary precision; teeth hold 55 % of raw but 48 % of simplified
  vertices, so scores are not directly comparable to raw-vertex challenge metrics.
- No hyper-parameter search. Attribution methods can be unfaithful; the randomisation check is necessary, not
  sufficient.
- LAC conformal sets can be empty for binary T1 (mean set size 0.95).

**Next steps**
- [ ] Seeds 1–2 for mean ± sd and paired per-seed differences
- [ ] Paired per-scan bootstrap for mesh-vs-kNN and leakage arms
- [ ] Mondrian (group-conditional) conformal prediction near the margin and on molars
- [ ] Noise augmentation during training, given the noise sensitivity found here

---

## 📚 Citation, references, license

If this repository helps your work, please cite it:

```bibtex
@misc{salehi2026artis,
  author       = {Salehi, Nate},
  title        = {{ARTIS}: Patient-level evaluation of point-cloud and mesh-graph networks
                  for tooth segmentation and FDI labelling on Teeth3DS+},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Technical report}
}
```

**References**
- Ben-Hamadou et al. *Teeth3DS+: An Extended Benchmark for Intra-oral 3D Scans Analysis.* arXiv:2210.06094.
- Ben-Hamadou et al. *3DTeethSeg'22: 3D Teeth Scan Segmentation and Labeling Challenge.* arXiv:2305.18277.
- Qi et al. *PointNet++.* NeurIPS 2017 · Wang et al. *Dynamic Graph CNN for Learning on Point Clouds.* ACM TOG 2019.
- Fey & Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* 2019 · Ying et al. *GNNExplainer.* NeurIPS 2019.
- Sundararajan et al. *Axiomatic Attribution for Deep Networks.* ICML 2017 · Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
- Angelopoulos & Bates. *A Gentle Introduction to Conformal Prediction.* arXiv:2107.07511.

**License.** Code: [MIT](LICENSE). Data: Teeth3DS+ is released under **CC BY-NC-ND 4.0** by its authors — it is *not*
included here; this repository contains no scans, processed meshes or trained weights, and no figures rendering
individual scans. Download the data from [OSF](https://osf.io/xctdy/) under its own terms.

<div align="center"><sub>Built with PyTorch, PyTorch Geometric and free Kaggle GPUs.</sub></div>

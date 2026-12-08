"""Build notebooks/artis_kaggle.ipynb from the cells below (keeps the notebook diff-able)."""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# ARTIS on Kaggle: Teeth3DS+ segmentation (phase 0-2)

**Before running:** Settings → Accelerator **GPU (P100 or T4)**, Internet **on**. Keep this notebook **private**:
Teeth3DS+ is CC BY-NC-ND 4.0, so the processed data saved in the output must not be shared.

**Typical workflow** (each session is limited to 12 h, the weekly GPU quota is ~30 h):
1. *Session 1*: edit the config cell, then **Save Version → Save & Run All**. It downloads ~8.9 GB, preprocesses
   (~20-40 min), runs the audit and as many runs as fit in `MAX_HOURS`.
2. Open the finished version → Output → **New Dataset** (private), e.g. `artis-session1`. That saves `processed/` and `runs/`.
3. *Next sessions*: **Add Input** → that dataset. The notebook finds the processed data and the finished runs,
   skips them and continues with the rest. Repeat until all groups are done.
"""),
    ("code", """# ---- configuration -------------------------------------------------------------
REPO_URL = ""             # e.g. "https://github.com/<you>/artis.git"; leave "" if the code is attached as a dataset
GROUPS = ["phase1", "phase2", "leakage", "scansplit"]   # or a subset, e.g. ["phase1"]
SEEDS = [0, 1, 2]
EPOCHS = 40
LEAK_TASKS = ["t2"]       # add "t1" for the leakage / scan-split experiments on T1 too (+9 runs)
MAX_HOURS = 10.5          # stop starting new runs after this (Kaggle kills the session at 12 h)
TARGET_VERTICES = 10000
RUN_PHASE3 = True         # explainability, robustness, calibration on the finished runs (after training)
PHASE3_HOURS = 3.0        # time budget for phase 3 in this session
AUTHOR, AFFILIATION = "AUTHOR NAME", ""   # for the technical report PDF
"""),
    ("code", """import glob, os, shutil, subprocess, sys
from pathlib import Path

WORK = Path(os.environ.get("ARTIS_WORK", "/kaggle/working"))     # overridable for local testing
INPUT = os.environ.get("ARTIS_INPUT", "/kaggle/input")
code_dir = WORK / "ARTIS"
if not (code_dir / "artis" / "__init__.py").exists():
    found = [Path(p).parent.parent for p in glob.glob(f"{INPUT}/**/artis/__init__.py", recursive=True)]
    if found:
        shutil.copytree(found[0], code_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("runs", "processed"))
    elif REPO_URL:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(code_dir)], check=True)
    else:
        raise SystemExit("Code not found: attach the ARTIS folder as a dataset or set REPO_URL")
os.chdir(code_dir)
sys.path.insert(0, str(code_dir))
print("code:", code_dir, sorted(os.listdir(code_dir)))
"""),
    ("code", """!pip install -q "torch_geometric>=2.5"
import torch, torch_geometric
print("torch", torch.__version__, "| PyG", torch_geometric.__version__, "| CUDA", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
!nproc; free -g | head -2; df -h {WORK} /tmp | cat
"""),
    ("markdown", "## Phase 0: data (download + preprocess, or reuse an attached processed copy)"),
    ("code", """PROCESSED = WORK / "processed"
SPLITS = WORK / "splits"
attached = [Path(p).parent for p in glob.glob(f"{INPUT}/**/processed/manifest.csv", recursive=True)]
if attached and not (PROCESSED / "manifest.csv").exists():
    print("using attached processed data:", attached[0])
    shutil.copytree(attached[0], PROCESSED, dirs_exist_ok=True)
attached_splits = [Path(p).parent for p in glob.glob(f"{INPUT}/**/splits/license.txt", recursive=True)]
if attached_splits and not (SPLITS / "license.txt").exists():
    shutil.copytree(attached_splits[0], SPLITS, dirs_exist_ok=True)

from artis import download, preprocess
download.download_splits(SPLITS)
if not (PROCESSED / "manifest.csv").exists():
    zips = Path("/tmp/teeth3ds_zips")
    if shutil.disk_usage("/tmp").free < 10e9:
        zips = WORK / "_zips"
    download.download_data_parts(zips)
    preprocess.run(zips, PROCESSED, target=TARGET_VERTICES, workers=os.cpu_count())
    shutil.rmtree(zips)   # free the ~9 GB
print(open(PROCESSED / "dataset_stats.json").read()[:600])
"""),
    ("code", """from artis import audit
a = audit.run(PROCESSED, SPLITS, WORK / "results")
"""),
    ("markdown", "## Phase 1-2: experiments (finished runs are skipped; attached earlier runs are imported)"),
    ("code", """import threading
from artis.experiments import import_runs

RUNS = WORK / "runs"
RUNS.mkdir(exist_ok=True)
for src in sorted({str(Path(p).parent.parent) for p in glob.glob(f"{INPUT}/**/runs/*/result.json", recursive=True)}):
    print(f"imported {import_runs(Path(src), RUNS)} finished runs from {src}")

# One process per GPU ("GPU T4 x2" gives two); each takes every n-th unfinished run.
n_gpu = max(1, torch.cuda.device_count())
procs = []
for i in range(n_gpu):
    cmd = [sys.executable, "-u", "-m", "artis.experiments", "--processed", str(PROCESSED), "--runs", str(RUNS),
           "--group", *GROUPS, "--seeds", *map(str, SEEDS), "--epochs", str(EPOCHS), "--leak-tasks", *LEAK_TASKS,
           "--max-hours", str(MAX_HOURS), "--num-workers", "2" if n_gpu == 1 else "1", "--shard", str(i), str(n_gpu)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)} if n_gpu > 1 else dict(os.environ)
    procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))

def relay(i, p):
    for line in p.stdout:
        print(f"[gpu{i}] {line}", end="", flush=True)

threads = [threading.Thread(target=relay, args=(i, p)) for i, p in enumerate(procs)]
for t in threads:
    t.start()
for t in threads:
    t.join()
codes = [p.wait() for p in procs]
print("exit codes:", codes)
assert all(c == 0 for c in codes), "a runner failed; see the log above"
"""),
    ("markdown", "## Results: tables, figures and REPORT.md"),
    ("code", """subprocess.run([sys.executable, "-m", "artis.aggregate", "--runs", str(RUNS),
                "--out", str(WORK / "results"), "--processed", str(PROCESSED)], check=True)
from IPython.display import Image, Markdown, display
display(Markdown((WORK / "results" / "REPORT.md").read_text().split("## Figures")[0]))
for f in sorted((WORK / "results").glob("fig_*.png")):
    print(f.name); display(Image(filename=str(f)))
"""),
    ("markdown", "## Phase 3: explainability, robustness, calibration + technical report (PDF)"),
    ("code", """if RUN_PHASE3:
    subprocess.run([sys.executable, "-u", "-m", "artis.phase3", "--runs", str(RUNS), "--processed", str(PROCESSED),
                    "--out", str(WORK / "results" / "phase3"), "--max-hours", str(PHASE3_HOURS)], check=True)
subprocess.run([sys.executable, "-m", "artis.report", "--runs", str(RUNS), "--results", str(WORK / "results"),
                "--author", AUTHOR, "--affiliation", AFFILIATION], check=True)
for f in sorted((WORK / "results" / "phase3").glob("fig_*.png")):
    print(f.name); display(Image(filename=str(f)))
print("report:", WORK / "results" / "report" / "Teeth3DS_technical_report.pdf")
"""),
    ("code", """# Logs for later: every run has runs/<run>/train.log; the runners, preprocessing, phase 3 and report
# write runner_shard*.log, processed/preprocess.log, results/phase3/phase3.log, results/report/report.log.
for f in sorted(WORK.rglob("*.log")):
    print(f.relative_to(WORK), f"{f.stat().st_size / 1e3:.0f} KB")
"""),
    ("code", """# Keep the output small: the checkpoints are kept (a few MB each), the code copy is removed.
shutil.rmtree(code_dir, ignore_errors=True)
!du -sh {WORK}/* | cat
"""),
]


def build(path: Path) -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{i}", "metadata": {}, "source": src.strip("\n").splitlines(True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build(Path(__file__).with_name("artis_kaggle.ipynb"))

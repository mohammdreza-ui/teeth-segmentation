"""End-to-end on a tiny synthetic dataset: zips -> preprocess -> audit -> train all models -> report."""
import json

import numpy as np
import pandas as pd
import pytest

from artis import aggregate, audit, plots, preprocess, synthetic
from artis.data import GraphDataset, PointDataset, load_scans
from artis.train import RunConfig, run


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    synthetic.generate(root, n_patients=10, n_zips=2, seed=1, spacing=0.5)
    preprocess.run(root / "zips", root / "processed", target=1500, workers=2)
    return root


def test_preprocess_outputs(processed):
    df = pd.read_csv(processed / "processed" / "manifest.csv")
    assert len(df) == 20 and (df.status == "ok").all()
    assert (abs(df.n_vertices - 1500) < 100).all()
    assert (df.json_patient == df.patient_id).all()
    with np.load(processed / "processed" / "scans" / f"{df.scan_id[0]}.npz") as d:
        assert d["y"].min() >= -1 and d["y"].max() <= 32
        assert d["knn"].shape == (len(d["pos"]), df.knn_k[0])
        assert d["edges"].max() < len(d["pos"])


def test_preprocess_is_resumable(processed):
    df = preprocess.run(processed / "zips", processed / "processed", target=1500, workers=1)
    assert len(df) == 20


def test_audit_flags_official_split(processed):
    a = audit.run(processed / "processed", processed / "splits", processed / "results")
    assert a["official_split"]["patient_level"] is False
    assert a["orientation"]["lower"]["resultant_length"] > 0.9
    assert a["official_split"]["listed_but_not_processed"] == 0


def test_datasets(processed):
    p = processed / "processed"
    ids = pd.read_csv(p / "manifest.csv").scan_id[:2].tolist()
    scans = load_scans(p, ids)
    x, y = PointDataset(scans, "t1", 30.0, npoints=2048)[0]
    assert x.shape == (2048, 7) and set(y.unique().tolist()) <= {0, 1}
    g = GraphDataset(scans, "t2", 30.0, "knn", train=False)[1]
    assert g.edge_index.shape[1] == scans[1].knn.size
    g = GraphDataset(scans, "t2", 30.0, "mesh", train=False)[1]
    assert g.edge_index.shape[1] == 2 * len(scans[1].edges)


@pytest.mark.parametrize("model,task,split", [
    ("pointnet2", "t1", "patient"), ("dgcnn", "t2", "leak_sibling"),
    ("gnn_mesh", "t2", "patient"), ("gnn_knn", "t1", "scan"),
])
def test_train_run(processed, model, task, split):
    runs = processed / "runs"
    cfg = RunConfig(model=model, task=task, split=split, seed=0, epochs=2, eval_every=1, num_workers=0,
                    npoints=1024, batch_size=2, test_passes=2, amp=False)
    r = run(cfg, processed / "processed", runs, device="cpu")
    out = runs / cfg.name
    for f in ("result.json", "best.pt", "history.csv", "test_scans.csv", "confusion.npy", "preds.npz", "split.json"):
        assert (out / f).exists(), f
    assert not (out / "last.pt").exists()
    assert 0 <= r["test"]["tooth_iou"]["mean"] <= 1
    preds = np.load(out / "preds.npz")
    assert len(preds.files) == r["n_test"]
    split_info = json.loads((out / "split.json").read_text())
    if split == "patient":
        assert split_info["patient_overlap"]["train&test"] == 0
    # Re-running a finished run is a no-op.
    assert run(cfg, processed / "processed", runs, device="cpu")["name"] == cfg.name


def test_resume_from_last_checkpoint(processed):
    runs = processed / "runs_resume"
    cfg = RunConfig(model="dgcnn", task="t1", split="patient", seed=1, epochs=1, num_workers=0, npoints=512,
                    batch_size=2, test_passes=1, amp=False)
    run(cfg, processed / "processed", runs, device="cpu")
    # Pretend the run was interrupted after epoch 1 of 2: rebuild last.pt and extend.
    import torch
    out = runs / cfg.name
    hist = pd.read_csv(out / "history.csv").to_dict("records")
    from artis.models import build_model
    m = build_model("dgcnn", 2)
    m.load_state_dict(torch.load(out / "best.pt"))
    opt = torch.optim.AdamW(m.parameters())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": torch.amp.GradScaler("cpu", enabled=False).state_dict(), "epoch": 1, "best": 0.0,
                "best_epoch": 1, "history": hist}, out / "last.pt")
    (out / "result.json").unlink()
    cfg2 = RunConfig(**{**cfg.__dict__, "epochs": 2})
    r = run(cfg2, processed / "processed", runs, device="cpu")
    assert len(pd.read_csv(out / "history.csv")) == 2 and r["config"]["epochs"] == 2


def test_report_and_figures(processed):
    figs = plots.make_all(
        processed / "runs", processed / "results", processed / "processed")
    names = {f.rsplit("/", 1)[-1] for f in figs}
    for expected in ("fig_dataset.png", "fig_teeth3ds_split.png", "fig_models.png", "fig_fdi_chart.png",
                     "fig_confusion.png", "fig_tooth_types.png", "fig_curves.png", "fig_examples.png"):
        assert expected in names, expected
    # A 2-epoch CPU model can predict no tooth vertices at all, leaving no margin; test that figure directly.
    rng = np.random.default_rng(0)
    scans = pd.DataFrame({"split": "patient", "task": "t1", "model": np.repeat(["pointnet2", "gnn_mesh"], 20),
                          "margin_assd": rng.gamma(2, 0.4, 40)})
    assert plots.fig_margin(scans, processed / "results").exists()
    text = aggregate.write_report(processed / "runs", processed / "results", figs)
    assert "## Models" in text and "Teeth3DS split" in text


def test_phase3_and_report(processed, monkeypatch):
    """Phase 3 CLI on the runs above (robustness, explainability, calibration, source proxy) and the PDF report."""
    import sys

    from artis import phase3, report

    out = processed / "results" / "phase3"
    monkeypatch.setattr(sys, "argv", ["phase3", "--runs", str(processed / "runs"), "--processed",
                                      str(processed / "processed"), "--out", str(out), "--max-scans", "2",
                                      "--explain-scans", "1", "--ig-steps", "2", "--gnnexplainer-epochs", "3",
                                      "--calib-passes", "1", "--calib-seeds", "0"])
    phase3.main()
    for f in ("table_robustness.csv", "table_channels.csv", "table_attribution.csv", "table_calibration.csv",
              "table_calibration_groups.csv", "source_proxy.json", "phase3.log", "fig_robustness.png",
              "fig_channel_importance.png", "fig_reliability.png", "fig_coverage.png", "fig_saliency.png"):
        assert (out / f).exists(), f
    rob = pd.read_csv(out / "table_robustness.csv")
    assert set(rob.kind) == {"density", "holes", "noise", "scale"}
    cal = pd.read_csv(out / "table_calibration.csv")
    assert ((cal["coverage_0.05"] >= 0) & (cal["coverage_0.05"] <= 1)).all()
    assert json.loads((out / "source_proxy.json").read_text())["available"]
    phase3.main()  # second call: every job already done, only tables and figures are rebuilt

    monkeypatch.setattr(sys, "argv", ["report", "--runs", str(processed / "runs"), "--results",
                                      str(processed / "results"), "--author", "Test Author"])
    report.main()
    pdf = processed / "results" / "report" / "Teeth3DS_technical_report.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    md = (processed / "results" / "report" / "Teeth3DS_technical_report.md").read_text()
    assert "Test Author" in md and "Calibration" in md


def test_logs_written(processed):
    run_logs = list((processed / "runs").glob("*/train.log"))
    assert run_logs and "epoch" in run_logs[0].read_text()
    assert (processed / "processed" / "preprocess.log").exists()
    hist = pd.read_csv(next((processed / "runs").glob("patient__*/history.csv")))
    assert {"train_loss", "val_loss", "val", "lr"} <= set(hist.columns)

import numpy as np
import pandas as pd

from artis.metrics import (binarize_confusion, binary_scores, confusion, margin_error, patient_bootstrap,
                           per_class_iou, scan_miou, tooth_type_scores)
from artis.splits import leakage_split, make_split, patient_overlap, patient_split, scan_split


def manifest(n_patients=50, single_jaw=3):
    rows = []
    for i in range(n_patients):
        jaws = ("lower",) if i < single_jaw else ("lower", "upper")
        rows += [{"scan_id": f"P{i:03d}_{j}", "patient_id": f"P{i:03d}", "jaw": j} for j in jaws]
    return pd.DataFrame(rows)


def test_patient_split_has_no_overlap_and_covers_all():
    df = manifest()
    for seed in range(3):
        s = patient_split(df, seed)
        assert all(v == 0 for v in patient_overlap(df, s).values())
        assert sorted(s["train"] + s["val"] + s["test"]) == sorted(df.scan_id)
    assert patient_split(df, 0) == patient_split(df, 0)
    assert patient_split(df, 0) != patient_split(df, 1)


def test_scan_split_leaks_patients():
    df = manifest(200, 0)
    s = scan_split(df, 0)
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(df.scan_id)
    assert patient_overlap(df, s)["train&test"] > 0


def test_leakage_arms():
    df = manifest()
    for seed in range(3):
        clean = leakage_split(df, seed, "clean")
        sib = leakage_split(df, seed, "sibling")
        assert clean["test"] == sib["test"] and clean["val"] == sib["val"]
        assert len(clean["train"]) == len(sib["train"])
        assert clean["siblings"] == sib["siblings"] and len(sib["siblings"]) > 0
        assert set(sib["siblings"]) <= set(sib["train"])
        assert not set(clean["siblings"]) & set(clean["train"] + clean["val"] + clean["test"])
        assert all(v == 0 for v in patient_overlap(df, clean).values())
        pid = df.set_index("scan_id").patient_id
        test_pat = list(pid[clean["test"]])
        assert len(test_pat) == len(set(test_pat))  # one jaw per test patient
        assert patient_overlap(df, sib)["train&test"] == len(sib["siblings"])
    assert make_split(df, "leak_sibling", 1) == leakage_split(df, 1, "sibling")


def test_confusion_and_scores():
    gt = np.array([0, 0, 1, 1, 2, -1])
    pr = np.array([0, 1, 1, 1, 0, 2])
    c = confusion(pr, gt, 3)
    assert c.sum() == 5 and c[0, 1] == 1 and c[2, 0] == 1
    iou = per_class_iou(c)
    assert np.allclose(iou, [1 / 3, 2 / 3, 0])
    assert np.isclose(scan_miou(c), (1 / 3 + 2 / 3 + 0) / 3)
    b = binary_scores(binarize_confusion(c))
    # binary: gt tooth = {1,1,2}, pred tooth = {1,1,1}: tp 2, fp 1, fn 1
    assert np.isclose(b["tooth_iou"], 0.5) and np.isclose(b["tooth_dice"], 2 / 3)


def test_scan_miou_ignores_absent_classes():
    c = confusion(np.array([0, 0, 5]), np.array([0, 0, 5]), 33)
    assert scan_miou(c) == 1.0


def test_tooth_type_scores():
    c = np.zeros((33, 33), dtype=int)
    c[1, 1] = 8
    c[1, 2] = 2  # incisor 11 confused with 12
    c[3, 3] = 5  # canine 13
    out = tooth_type_scores(c)
    assert np.isclose(out["incisor"]["recall"], 0.8)
    assert np.isclose(out["canine"]["iou"], 1.0)
    assert np.isnan(out["molar"]["iou"])


def test_margin_error_zero_when_identical_and_shifted():
    pos = np.column_stack([np.arange(10.0), np.zeros(10), np.zeros(10)])
    edges = np.column_stack([np.arange(9), np.arange(1, 10)])
    gt = (np.arange(10) >= 5).astype(int)
    assert margin_error(pos, edges, gt, gt)["margin_assd"] == 0
    pred = (np.arange(10) >= 7).astype(int)
    assert np.isclose(margin_error(pos, edges, pred, gt)["margin_assd"], 2.0)
    assert np.isnan(margin_error(pos, edges, np.zeros(10, int), gt)["margin_assd"])


def test_patient_bootstrap():
    vals = [1.0, 1.0, 0.0, 0.0, np.nan]
    pats = ["a", "a", "b", "b", "c"]
    r = patient_bootstrap(vals, pats, n_boot=500)
    assert r["mean"] == 0.5 and r["n_patients"] == 2 and r["n_scans"] == 4
    assert r["ci_low"] == 0.0 and r["ci_high"] == 1.0
    assert np.isnan(patient_bootstrap([np.nan], ["a"])["mean"])

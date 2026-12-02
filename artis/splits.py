"""Train/val/test splits: patient-level (main), scan-level (naive) and the leakage arms.

All functions take the manifest (columns scan_id, patient_id, jaw) and return
{"train": [...], "val": [...], "test": [...]} lists of scan ids, sorted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import OFFICIAL_SPLIT_DIR

FRACTIONS = (0.7, 0.1, 0.2)


def _cut(items: list, rng: np.random.Generator, fractions=FRACTIONS) -> tuple[list, list, list]:
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    n_tr = int(round(fractions[0] * n))
    n_va = int(round(fractions[1] * n))
    return items[:n_tr], items[n_tr:n_tr + n_va], items[n_tr + n_va:]


def _scans_of(df: pd.DataFrame, patients) -> list[str]:
    return sorted(df[df.patient_id.isin(set(patients))].scan_id)


def patient_split(df: pd.DataFrame, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    tr, va, te = _cut(sorted(df.patient_id.unique()), rng)
    return {"train": _scans_of(df, tr), "val": _scans_of(df, va), "test": _scans_of(df, te)}


def scan_split(df: pd.DataFrame, seed: int) -> dict:
    """Naive random split over scans: the two jaws of a patient can land in different sets."""
    rng = np.random.default_rng(seed)
    tr, va, te = _cut(sorted(df.scan_id), rng)
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}


def leakage_split(df: pd.DataFrame, seed: int, arm: str) -> dict:
    """Controlled leakage experiment on top of patient_split(seed).

    Test = one randomly chosen jaw of every test patient. "clean": the other jaw is
    not used anywhere. "sibling": the other jaw goes into train and the same number
    of random train scans is removed, so train size and test set are identical
    across the two arms.
    """
    if arm not in ("clean", "sibling"):
        raise ValueError(arm)
    base = patient_split(df, seed)
    rng = np.random.default_rng(10_000 + seed)
    by_patient = df.set_index("scan_id").patient_id
    test_patients = sorted(set(by_patient[base["test"]]))
    test, siblings = [], []
    for p in test_patients:
        scans = sorted(df[df.patient_id == p].scan_id)
        pick = scans[rng.integers(len(scans))]
        test.append(pick)
        siblings += [s for s in scans if s != pick]
    train = list(base["train"])
    if arm == "sibling":
        drop = set(rng.choice(sorted(train), size=len(siblings), replace=False)) if siblings else set()
        train = [s for s in train if s not in drop] + siblings
    return {"train": sorted(train), "val": base["val"], "test": sorted(test), "siblings": sorted(siblings)}


def make_split(df: pd.DataFrame, kind: str, seed: int) -> dict:
    if kind == "patient":
        return patient_split(df, seed)
    if kind == "scan":
        return scan_split(df, seed)
    if kind in ("leak_clean", "leak_sibling"):
        return leakage_split(df, seed, kind.split("_", 1)[1])
    raise ValueError(f"unknown split {kind!r}")


def patient_overlap(df: pd.DataFrame, split: dict) -> dict:
    """Number of patients shared between each pair of sets."""
    pid = df.set_index("scan_id").patient_id
    sets = {k: set(pid[v]) for k, v in split.items() if k in ("train", "val", "test")}
    return {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}


def read_official_split(splits_dir: Path) -> dict:
    """Official Teeth3DS split: {'train': [...], 'test': [...]} of scan ids."""
    d = Path(splits_dir) / OFFICIAL_SPLIT_DIR
    out = {"train": [], "test": []}
    for f in sorted(d.glob("*.txt")):
        key = "train" if f.name.startswith("training") else "test" if f.name.startswith("testing") else None
        if key:
            out[key] += [line.strip() for line in f.read_text().splitlines() if line.strip()]
    if not out["train"] or not out["test"]:
        raise FileNotFoundError(f"official split files not found in {d}")
    return out


def audit_official_split(splits_dir: Path) -> dict:
    """Does the official split keep each patient on one side?"""
    off = read_official_split(splits_dir)
    pid = lambda s: s.rsplit("_", 1)[0]  # noqa: E731
    tr, te = {pid(s) for s in off["train"]}, {pid(s) for s in off["test"]}
    both = tr & te
    return {
        "train_scans": len(off["train"]), "test_scans": len(off["test"]),
        "train_patients": len(tr), "test_patients": len(te),
        "patients_in_both": len(both), "patients_only_train": len(tr - te), "patients_only_test": len(te - tr),
        "test_scans_with_sibling_in_train": sum(pid(s) in tr for s in off["test"]),
        "patient_level": len(both) == 0,
    }

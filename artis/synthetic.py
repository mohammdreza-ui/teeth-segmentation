"""Synthetic stand-in for Teeth3DS+, in the same file format, for testing the pipeline.

Each jaw is a height-field mesh: a horseshoe gingiva ridge with flat-topped tooth
bumps along the arch, labelled with FDI codes. Patient-level shape parameters
are shared between the upper and lower jaw (so sibling leakage is possible).
Writes zips containing <ID>_<jaw>.obj / .json and official-style split files.

    python -m artis.synthetic --out /tmp/synth --patients 40
"""
from __future__ import annotations

import argparse
import json
import string
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

TOOTH_RADIUS = {1: 3.2, 2: 2.8, 3: 3.3, 4: 3.4, 5: 3.4, 6: 4.8, 7: 4.5, 8: 4.3}


def _patient(rng: np.random.Generator) -> dict:
    present = {t: rng.random() < (0.5 if t == 8 else 0.95) for t in range(1, 9)}
    return {
        "R": rng.uniform(22, 28), "depth": rng.uniform(0.9, 1.1), "size": rng.uniform(0.9, 1.1),
        "present_r": {t: present[t] and rng.random() > 0.03 for t in range(1, 9)},
        "present_l": {t: present[t] and rng.random() > 0.03 for t in range(1, 9)},
        "tilt": rng.normal(0, 3, size=3),
    }


def _rotation(deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    rx = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]])
    ry = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
    rz = np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
    return rz @ ry @ rx


def make_jaw(p: dict, jaw: str, rng: np.random.Generator, spacing: float = 0.35):
    """Return V (N,3), F (M,3) 0-based, FDI labels (N,)."""
    theta_max = 1.35
    u = np.linspace(-1, 1, 600)
    curve = np.stack([p["R"] * np.sin(u * theta_max), p["R"] * p["depth"] * np.cos(u * theta_max)], 1)
    lo, hi = curve.min(0) - 9, curve.max(0) + 9
    xs, ys = np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    d, _ = cKDTree(curve).query(pts)
    keep = d < 9.0
    z = 4.0 * np.exp(-(d / 5.0) ** 2)
    best = np.zeros(len(pts))
    label = np.zeros(len(pts), dtype=np.int64)
    quads = {"lower": (4, 3), "upper": (1, 2)}[jaw]  # (patient right, patient left)
    for side, q, present in ((-1, quads[0], p["present_r"]), (1, quads[1], p["present_l"])):
        for t in range(1, 9):
            if not present[t]:
                continue
            ut = side * (t - 0.5) / 8 * 0.97
            c = np.array([p["R"] * np.sin(ut * theta_max), p["R"] * p["depth"] * np.cos(ut * theta_max)])
            r = TOOTH_RADIUS[t] * p["size"]
            bump = 6.0 * np.exp(-((np.linalg.norm(pts - c, axis=1) / r) ** 4))
            win = (bump > best) & (bump > 1.8)
            label[win] = q * 10 + t
            best = np.maximum(best, bump)
    z = z + best + rng.normal(0, 0.03, len(pts))
    ni, nj = len(xs), len(ys)
    kept = keep.reshape(ni, nj)
    # Two triangles per grid cell whose four corners are kept.
    i, j = np.nonzero(kept[:-1, :-1] & kept[1:, :-1] & kept[:-1, 1:] & kept[1:, 1:])
    a, b, c_, d_ = i * nj + j, (i + 1) * nj + j, (i + 1) * nj + j + 1, i * nj + j + 1
    F = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d_], 1)])
    used = np.unique(F)
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    V = np.column_stack([pts[used], z[used]])
    F, label = remap[F], label[used]
    if jaw == "upper":  # teeth point down; flip winding to keep normals towards the crowns
        V[:, 2] *= -1
        F = F[:, ::-1]
    V = V @ _rotation(p["tilt"]).T + rng.normal(0, 2, 3)
    return V, F, label


def write_obj(V: np.ndarray, F: np.ndarray, style: int) -> bytes:
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in V]
    if style == 1:
        lines += ["vn 0 0 1"] * len(V)
        lines += [f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}" for a, b, c in F]
    elif style == 2:
        n = len(V)
        lines += [f"f {a - n} {b - n} {c - n}" for a, b, c in F]  # negative (relative) indices
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F]
    return ("# synthetic\n" + "\n".join(lines) + "\n").encode()


def generate(out: Path, n_patients: int = 40, n_zips: int = 3, seed: int = 0, spacing: float = 0.35) -> dict:
    out = Path(out)
    (out / "zips").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = sorted({"".join(rng.choice(list(string.ascii_uppercase + string.digits), 8)) for _ in range(n_patients)})
    zips = [zipfile.ZipFile(out / "zips" / f"data_part_{k + 1}.zip", "w", zipfile.ZIP_DEFLATED) for k in range(n_zips)]
    scans = []
    for n, pid in enumerate(ids):
        p = _patient(rng)
        for jaw in ("lower", "upper"):
            V, F, lab = make_jaw(p, jaw, rng, spacing)
            inst = np.zeros(len(lab), dtype=np.int64)
            for k, code in enumerate(np.unique(lab[lab > 0]), start=1):
                inst[lab == code] = k
            sid = f"{pid}_{jaw}"
            folder = f"{jaw}/{pid}" if n % 2 else f"data_part/{jaw}/{pid}"  # two layouts on purpose
            z = zips[n % n_zips]
            z.writestr(f"{folder}/{sid}.obj", write_obj(V, F, style=n % 3))
            z.writestr(f"{folder}/{sid}.json", json.dumps(
                {"id_patient": pid, "jaw": jaw, "labels": lab.tolist(), "instances": inst.tolist()}))
            scans.append(sid)
    for z in zips:
        z.close()
    # Official-style split that is NOT patient-level: jaws assigned independently.
    sd = out / "splits" / "Teeth3DS_train_test_split"
    sd.mkdir(parents=True, exist_ok=True)
    (out / "splits" / "license.txt").write_text("synthetic data, no license\n")
    for jaw in ("upper", "lower"):
        js = [s for s in scans if s.endswith(jaw)]
        te = set(rng.choice(js, size=len(js) // 3, replace=False))
        (sd / f"training_{jaw}.txt").write_text("\n".join(s for s in js if s not in te) + "\n")
        (sd / f"testing_{jaw}.txt").write_text("\n".join(sorted(te)) + "\n")
    return {"patients": len(ids), "scans": len(scans), "zips": n_zips}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patients", type=int, default=40)
    ap.add_argument("--zips", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spacing", type=float, default=0.35, help="grid spacing in mm (smaller = more vertices)")
    a = ap.parse_args()
    print(generate(a.out, a.patients, a.zips, a.seed, a.spacing))


if __name__ == "__main__":
    main()

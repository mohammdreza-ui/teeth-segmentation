"""Constants shared across the pipeline: data sources, label mapping, tooth types."""
from __future__ import annotations

import numpy as np

# --- Teeth3DS+ on OSF (project xctdy) ---------------------------------------
# One OSF component per zip. Ids, sizes and md5 hashes were read from the OSF API
# (https://api.osf.io/v2/nodes/<node>/files/osfstorage/) on 2026-12-02.
OSF_DATA_PARTS = [
    # (component node, file id, short guid, name, size in bytes, md5)
    ("5cmg3", "64897495dc523b021fdb5046", "qhprs", "data_part_1.zip", 1517213360, "77c924235c4f1ca05a4727633c590801"),
    ("xfcn9", "648975aba3109101acd10fec", "4pwnr", "data_part_2.zip", 1490597289, "b5783e0dfa14aa9c923811c19b6cd5b7"),
    ("hw7bj", "64897866bee36d01e70e5997", "frwdp", "data_part_3.zip", 1304892240, "0bdd7bd030bf0e8a2537c4bed2fa243a"),
    ("n9bd7", "648978a1dc523b0223db530a", "2arn4", "data_part_4.zip", 1285490895, "5f8c19de7033378ac2fd1bf2523ae8af"),
    ("7az58", "648978ddbee36d01e80e5c30", "xrz5f", "data_part_5.zip", 1340868934, "795277e0c3ec8a67774e4992c048d366"),
    ("2ybr4", "648978f5a3109101b4d11148", "23hgq", "data_part_6.zip", 1379614841, "9fbb29b1818925f7c1f33bdd9b859e27"),
    ("gvjah", "67516409269d86b9849256fd", "u83ad", "data_part_7.zip", 577966827, "624d48f21e03fc983098430b0f0ac2a5"),
]
# Direct file server URL and the short link: the usual routes (both returned HTTP 500 on GET on 2026-12-02).
WATERBUTLER_URL = "https://files.de-1.osf.io/v1/resources/{node}/providers/osfstorage/{file_id}"
GUID_URL = "https://osf.io/download/{guid}/"
# Fallback: a component's whole storage folder as one zip, which wraps the data zip (stored, not recompressed).
# On 2026-12-02 this was the only route that worked; the two above returned HTTP 500 on GET.
FOLDER_ZIP_URL = "https://files.de-1.osf.io/v1/resources/{node}/providers/osfstorage/?zip="
# The root osfstorage folder of xctdy as one zip: split .txt files + license.txt (~40 KB).
SPLITS_ZIP_URL = "https://files.de-1.osf.io/v1/resources/xctdy/providers/osfstorage/?zip="
OFFICIAL_SPLIT_DIR = "Teeth3DS_train_test_split"

# --- Labels -------------------------------------------------------------------
# Raw labels are FDI codes per vertex (0 = gingiva). T2 classes: 0 = gingiva,
# 1 + 8 * (quadrant - 1) + (tooth - 1) for FDI 11..48, i.e. 33 classes.
IGNORE_INDEX = -1
NUM_CLASSES = {"t1": 2, "t2": 33}
FDI_CODES = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)]
CLASS_TO_FDI = [0] + FDI_CODES

_LUT = np.full(100, IGNORE_INDEX, dtype=np.int16)
_LUT[0] = 0
for _c, _fdi in enumerate(FDI_CODES, start=1):
    _LUT[_fdi] = _c


def fdi_to_class(labels: np.ndarray) -> np.ndarray:
    """Map raw FDI labels to class ids 0..32; anything unexpected becomes IGNORE_INDEX."""
    labels = np.asarray(labels, dtype=np.int64)
    out = np.full(labels.shape, IGNORE_INDEX, dtype=np.int16)
    ok = (labels >= 0) & (labels < 100)
    out[ok] = _LUT[labels[ok]]
    return out


TOOTH_TYPES = ["incisor", "canine", "premolar", "molar"]


def tooth_type(fdi: int) -> str:
    t = fdi % 10
    if t in (1, 2):
        return "incisor"
    if t == 3:
        return "canine"
    if t in (4, 5):
        return "premolar"
    return "molar"


# Class ids belonging to each tooth type (T2 classes, gingiva excluded).
TYPE_TO_CLASSES = {
    tt: [c for c in range(1, 33) if tooth_type(CLASS_TO_FDI[c]) == tt] for tt in TOOTH_TYPES
}

MODELS = ("pointnet2", "dgcnn", "gnn_mesh", "gnn_knn")
SPLITS = ("patient", "scan", "leak_clean", "leak_sibling")

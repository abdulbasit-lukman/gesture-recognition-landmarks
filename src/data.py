"""Dataset loading for the Zenodo static + dynamic hand-gesture landmarks.

Source: Vera Morales & Perafan Ledezma (2026), *Hand Gesture Recognition
Dataset: Static & Dynamic Landmarks*, Zenodo, CC BY 4.0.
DOI: 10.5281/zenodo.20032888

The archive holds two headerless CSVs. Column 0 is the class index; the
remaining columns are normalised (x, y) landmark coordinates:

- static:  21 hand landmarks from one frame  -> 42 values, 5 postures
- dynamic: 16 (x, y) fingertip positions over time -> 32 values, 5 motions

There are no subject or session IDs in the release, so a person-disjoint
split is impossible; see the README limitations section.
"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_ZIP = ROOT / "data" / "data.zip"
DOWNLOAD_URL = "https://zenodo.org/api/records/20032888/files/data.zip/content"
EXPECTED_MD5 = "8e7c0377d5843a6d80d55268e30b7998"

TASKS = {
    "static": {
        "csv": "data/static_gestures/static_gestures_v3.csv",
        "labels": "data/static_gestures/static_gestures_label.csv",
        "n_values": 42,
    },
    "dynamic": {
        "csv": "data/dynamic_gestures/dynamic_gesturesV3.csv",
        "labels": "data/dynamic_gestures/dynamic_gestures_label.csv",
        "n_values": 32,
    },
}


def ensure_downloaded() -> Path:
    """Download data.zip from Zenodo if it is not already present."""
    if DATA_ZIP.exists():
        return DATA_ZIP
    DATA_ZIP.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DOWNLOAD_URL} ...")
    urllib.request.urlretrieve(DOWNLOAD_URL, DATA_ZIP)
    md5 = hashlib.md5(DATA_ZIP.read_bytes()).hexdigest()
    if md5 != EXPECTED_MD5:
        raise RuntimeError(f"md5 mismatch: got {md5}, expected {EXPECTED_MD5}")
    return DATA_ZIP


def load_task(task: str):
    """Return (X, y, label_names) for 'static' or 'dynamic'."""
    spec = TASKS[task]
    with zipfile.ZipFile(ensure_downloaded()) as z:
        labels = [line.strip() for line in
                  z.read(spec["labels"]).decode("utf-8-sig").splitlines()
                  if line.strip()]
        arr = np.loadtxt(z.open(spec["csv"]), delimiter=",")
    if arr.shape[1] != spec["n_values"] + 1:
        raise ValueError(f"{task}: expected {spec['n_values'] + 1} columns, "
                         f"got {arr.shape[1]}")
    X, y = arr[:, 1:], arr[:, 0].astype(int)
    if y.min() < 0 or y.max() >= len(labels):
        raise ValueError(f"{task}: label index out of range")
    return X, y, labels


def random_split(y, seed=42):
    """Stratified 70/15/15 train/val/test indices."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=y[tr],
                              random_state=seed)
    return tr, va, te


def ordered_block_split(y):
    """70/15/15 split on contiguous blocks within each class, in file order.

    Rows are sorted by class in the release and look like consecutive
    captured frames, so neighbouring rows are near-duplicates. Holding out
    the *last* block of each class (instead of random rows) is a stricter
    check: the test rows are at least not interleaved with training rows.
    It is not a substitute for a subject-disjoint split, which the missing
    subject IDs make impossible.
    """
    tr, va, te = [], [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        n = len(idx)
        tr += list(idx[:int(0.70 * n)])
        va += list(idx[int(0.70 * n):int(0.85 * n)])
        te += list(idx[int(0.85 * n):])
    return np.array(tr), np.array(va), np.array(te)

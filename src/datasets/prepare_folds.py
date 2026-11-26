#!/usr/bin/env python3
"""
prepare_folds.py - extract the Figshare 1512427 .mat files and build the official 5-fold split.

1. Extract every .mat from the 4 original zips (zips and cvind.mat are left untouched)
   into data/raw/mat_files/ and check that exactly 3,064 files (1.mat ... 3064.mat) exist.
2. Read cvind.mat and, in integer order of the file names, PID and label of each slice (h5py),
   then write data/processed/folds_5cv.csv with columns
   slice_id, file_path, pid, label, class_name, fold.
3. Print per-fold statistics and assert that no PID appears in more than one fold.

Usage: python -m src.datasets.prepare_folds        (from the project root)
"""
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "figshare_1512427"
MAT_DIR = ROOT / "data" / "raw" / "mat_files"
OUT = ROOT / "data" / "processed" / "folds_5cv.csv"
N_SLICES = 3064
CLASS_NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}


def extract() -> list[Path]:
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    for z in sorted(RAW.glob("brainTumorDataPublic_*.zip")):
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".mat"):
                    continue
                dest = MAT_DIR / Path(info.filename).name
                if dest.exists() and dest.stat().st_size == info.file_size:
                    continue  # already extracted
                dest.write_bytes(zf.read(info))
    files = sorted(MAT_DIR.glob("*.mat"), key=lambda p: int(p.stem))
    ids = [int(p.stem) for p in files]
    assert ids == list(range(1, N_SLICES + 1)), \
        f"expected 1.mat..{N_SLICES}.mat, found {len(files)} files"
    return files


def read_cvind() -> np.ndarray:
    with h5py.File(RAW / "cvind.mat", "r") as f:
        cv = np.array(f["cvind"]).ravel().astype(int)
    assert len(cv) == N_SLICES and set(cv) == {1, 2, 3, 4, 5}, "unexpected cvind.mat content"
    return cv


def build_table(files: list[Path], cv: np.ndarray) -> pd.DataFrame:
    rows = []
    for k, path in enumerate(files):  # files are in integer order: index k <-> cvind[k]
        with h5py.File(path, "r") as f:
            cj = f["cjdata"]
            label = int(np.array(cj["label"]).ravel()[0])
            pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).ravel())
        rows.append({
            "slice_id": int(path.stem),
            "file_path": path.relative_to(ROOT).as_posix(),
            "pid": pid,
            "label": label,
            "class_name": CLASS_NAMES[label],
            "fold": int(cv[k]),
        })
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    stats = df.groupby("fold").agg(slices=("slice_id", "size"), patients=("pid", "nunique"))
    per_class = df.pivot_table(index="fold", columns="class_name", values="slice_id",
                               aggfunc="count")[list(CLASS_NAMES.values())]
    table = stats.join(per_class)
    table.loc["Total"] = [len(df), df.pid.nunique(), *per_class.sum().tolist()]
    print(table.to_string())

    folds_per_pid = df.groupby("pid")["fold"].nunique()
    shared = folds_per_pid[folds_per_pid > 1]
    print(f"\nPIDs in more than one fold: {len(shared)}")
    assert len(shared) == 0, f"patient leakage across folds: {list(shared.index)}"
    labels_per_pid = df.groupby("pid")["label"].nunique()
    assert (labels_per_pid == 1).all(), "a PID has more than one label"
    print("OK: no patient (PID) appears in two folds; every PID has a single label.")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    files = extract()
    print(f"Extracted / checked {len(files)} .mat files in {MAT_DIR.relative_to(ROOT)}")
    cv = read_cvind()
    df = build_table(files, cv)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(df)} rows)\n")
    report(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())

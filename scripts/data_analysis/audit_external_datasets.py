#!/usr/bin/env python3
"""
audit_external_datasets.py - index the two Kaggle datasets for the external test of Phase 3b and check them
for duplicates of the Figshare slices (amendment 02b, section 5.4). Read-only on data/raw/.

  data/raw/kaggle_nickparvar/{Training,Testing}/<class>/*.jpg                    (masoudnickparvar/brain-tumor-mri-dataset)
  data/raw/kaggle_sorour_bbox/{Train,Val}/<Class>/{images,labels}/*             (ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes)
     labels: YOLO txt, one box per line "cls cx cy w h" (normalised); cls 0 glioma, 1 meningioma, 2 no tumour, 3 pituitary

Duplicate check: 64-bit DCT perceptual hash (grayscale, 0.5-99.5 percentile normalisation, 32 x 32 area resize,
8 x 8 low-frequency block vs its median) of every image and of every Figshare slice (data/raw/mat_files).
An external image is a near-duplicate of Figshare when its nearest Figshare hash is within HAMMING_DUP bits;
the distance distribution is saved so the threshold can be inspected. The same test is run between the two
Kaggle datasets. Also: exact duplicates (MD5) inside and across datasets.

Output: data/processed/external/{nickparvar,sorour_bbox}_index.csv
        outputs/logs/eda/external_audit.json (+ external_hamming_hist.csv)
Usage:  python -u scripts/data_analysis/audit_external_datasets.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.preprocess_h2 import read_mat  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT_IDX = ROOT / "data" / "processed" / "external"
OUT_LOG = ROOT / "outputs" / "logs" / "eda"
HAMMING_DUP = 6
LABELS = {"meningioma": 0, "glioma": 1, "pituitary": 2}          # same ids as data/processed/*.csv (0 Meningioma, 1 Glioma, 2 Pituitary)
YOLO_CLS = {0: "glioma", 1: "meningioma", 2: "notumor", 3: "pituitary"}


def phash(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    small = np.asarray(Image.fromarray(a).resize((32, 32), Image.BOX), dtype=np.float32)
    d = dctn(small, norm="ortho")[:8, :8].ravel()
    return d[1:] > np.median(d[1:])                                # 63 bits (DC dropped)


def gray(path: Path) -> np.ndarray:
    im = Image.open(path)
    return np.asarray(im.convert("L"), dtype=np.float32)


def norm_class(s: str) -> str:
    s = s.lower().replace(" ", "")
    return {"notumor": "notumor"}.get(s, s)


def index_nickparvar():
    rows = []
    for p in sorted((RAW / "kaggle_nickparvar").glob("*/*/*.jpg")):
        cls = norm_class(p.parent.name)
        rows.append({"rel_path": p.relative_to(ROOT).as_posix(), "split": p.parent.parent.name, "class_name": cls,
                     "label": LABELS.get(cls, -1), "file": p.name})
    return pd.DataFrame(rows)


def index_sorour():
    rows = []
    for p in sorted((RAW / "kaggle_sorour_bbox").glob("*/*/images/*")):
        cls = norm_class(p.parent.parent.name)
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                v = line.split()
                if len(v) == 5:
                    boxes.append([int(v[0])] + [float(x) for x in v[1:]])
        rows.append({"rel_path": p.relative_to(ROOT).as_posix(), "split": p.parent.parent.parent.name,
                     "class_name": cls, "label": LABELS.get(cls, -1), "file": p.name, "has_label_file": lab.exists(),
                     "n_boxes": len(boxes), "box_classes": ",".join(YOLO_CLS[b[0]] for b in boxes),
                     "boxes_yolo": json.dumps(boxes)})
    return pd.DataFrame(rows)


def add_image_info(df, name):
    bar = Progress(len(df), unit="image")
    info, hashes = [], []
    for i, r in enumerate(df.itertuples(), 1):
        p = ROOT / r.rel_path
        im = Image.open(p)
        info.append({"width": im.size[0], "height": im.size[1], "mode": im.mode,
                     "md5": hashlib.md5(p.read_bytes()).hexdigest()})
        hashes.append(phash(gray(p)))
        if i % 1000 == 0 or i == len(df):
            bar.done = i - 1
            bar.n_new = i - 1 or 1
            bar.step(f"hash {name}", n=1)
    return pd.concat([df, pd.DataFrame(info)], axis=1), np.array(hashes)


def figshare_hashes():
    folds = pd.read_csv(ROOT / "data" / "processed" / "folds_5cv.csv")
    files = sorted((RAW / "mat_files").glob("*.mat"), key=lambda q: int(q.stem))
    bar = Progress(len(files), unit="lát")
    hs = []
    for i, f in enumerate(files, 1):
        img, _ = read_mat(f)
        hs.append(phash(img))
        if i % 500 == 0 or i == len(files):
            bar.done, bar.n_new = i - 1, i - 1 or 1
            bar.step("hash Figshare")
    return np.array(hs), [int(f.stem) for f in files], len(folds)


def nearest(a: np.ndarray, b: np.ndarray):
    """Hamming distance of every row of a to its nearest row of b -> (dist, index)."""
    a8, b8 = a.astype(np.uint8), b.astype(np.uint8)
    d = (a8[:, None, :] != b8[None, :, :]).sum(2) if len(a) * len(b) < 2e7 else None
    if d is None:
        dist, idx = np.empty(len(a), int), np.empty(len(a), int)
        for s in range(0, len(a), 500):
            dd = (a8[s:s + 500, None, :] != b8[None, :, :]).sum(2)
            dist[s:s + 500], idx[s:s + 500] = dd.min(1), dd.argmin(1)
        return dist, idx
    return d.min(1), d.argmin(1)


def main():
    OUT_IDX.mkdir(parents=True, exist_ok=True)
    OUT_LOG.mkdir(parents=True, exist_ok=True)
    fh, fids, n_folds = figshare_hashes()
    audit = {"hamming_dup_threshold": HAMMING_DUP, "figshare_slices": len(fids)}
    sets = {}
    for name, fn in (("nickparvar", index_nickparvar), ("sorour_bbox", index_sorour)):
        df, h = add_image_info(fn(), name)
        dist, idx = nearest(h, fh)
        df["figshare_nearest_id"] = [fids[i] for i in idx]
        df["figshare_hamming"] = dist
        df["dup_figshare"] = dist <= HAMMING_DUP
        df["dup_md5_within"] = df.duplicated("md5", keep=False)
        sets[name] = (df, h)
        a = {"n_images": len(df), "by_split_class": {f"{s}/{c}": int(n) for (s, c), n in df.groupby(["split", "class_name"]).size().items()},
             "size_512": int(((df.width == 512) & (df.height == 512)).sum()),
             "mode": df["mode"].value_counts().to_dict(),
             "dup_figshare": int(df.dup_figshare.sum()),
             "dup_figshare_by_class": df[df.dup_figshare].class_name.value_counts().to_dict(),
             "exact_md5_dup_within": int(df.dup_md5_within.sum()),
             "hamming_quantiles": {q: float(np.quantile(dist, q)) for q in (0.01, 0.05, 0.25, 0.5)}}
        if name == "sorour_bbox":
            a["n_boxes"] = df.n_boxes.value_counts().sort_index().to_dict()
            a["missing_label_file"] = int((~df.has_label_file).sum())
        audit[name] = {str(k): v for k, v in a.items()}
        print(f"{name}: {len(df)} images, near-duplicates of Figshare (Hamming <= {HAMMING_DUP}): {int(df.dup_figshare.sum())}",
              flush=True)
    (dn, hn), (ds, hs_) = sets["nickparvar"], sets["sorour_bbox"]
    dist, idx = nearest(hs_, hn)
    ds["nickparvar_hamming"] = dist
    ds["nickparvar_nearest"] = dn.rel_path.values[idx]
    ds["dup_nickparvar"] = dist <= HAMMING_DUP
    ds["dup_md5_nickparvar"] = ds.md5.isin(set(dn.md5))
    audit["sorour_vs_nickparvar"] = {"near_dup": int(ds.dup_nickparvar.sum()),
                                     "exact_md5": int(ds.dup_md5_nickparvar.sum())}
    # clean external test pool: tumour classes, not near-duplicate of Figshare, not an exact duplicate inside
    for name, df in (("nickparvar", dn), ("sorour_bbox", ds)):
        df["eligible_external_test"] = (df.label >= 0) & ~df.dup_figshare & ~df.duplicated("md5", keep="first")
        audit[name]["eligible_external_test"] = int(df.eligible_external_test.sum())
        df.to_csv(OUT_IDX / f"{name}_index.csv", index=False)
    hist = pd.DataFrame({"hamming": range(64)})
    for name, df in (("nickparvar", dn), ("sorour_bbox", ds)):
        hist[name] = [int((df.figshare_hamming == k).sum()) for k in range(64)]
    hist.to_csv(OUT_LOG / "external_hamming_hist.csv", index=False)
    (OUT_LOG / "external_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf-8")
    print(json.dumps(audit, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()

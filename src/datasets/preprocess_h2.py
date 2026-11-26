"""
preprocess_h2.py - preprocessing chain of the H2 plan (reports/02_H2_research_master_plan.docx, section 5.1).

For every slice listed in data/processed/folds_5cv.csv:
  1. intensity normalisation of the slice itself: clip to [P0.5, P99.5], rescale to [0, 1]
     (removes the raw-intensity shortcut: 5 raw statistics alone reach 71.3 % accuracy);
  2. head mask from the IMAGE ONLY: threshold 0.08 on the normalised slice, binary closing,
     keep every connected component >= 0.5 % of the slice (so the skull base / sella, where
     pituitary tumours lie, is never dropped), fill holes. tumorMask is never used for the crop;
  3. crop the head bounding box (+8 px margin), zero-pad to a square, resize to 256 x 256
     (image: bilinear, masks: nearest neighbour).

Mandatory audit: the number of tumour pixels removed by the crop must be 0 for all 3,064 slices.
The audit is printed and written to sheet Data_Audit of outputs/H2_master_results.xlsx.

Output: data/processed/h2_256.npz
  image    uint8 [N,256,256]  normalised slice x 255
  tumor    bool  [N,256,256]  tumorMask after the same geometry
  head     bool  [N,256,256]  head mask (for "CAM energy outside the head")
  slice_id int32 [N]          row order = folds_5cv.csv
  label    int8  [N]          0 = meningioma, 1 = glioma, 2 = pituitary  (csv label - 1)
  bbox     int32 [N,4]        y0, y1, x0, x1 of the crop in the original slice
  orig_hw  int32 [N,2]

Run:  python -m src.datasets.preprocess_h2
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ROOT / "data" / "processed" / "folds_5cv.csv"
SIZE = int(__import__("os").environ.get("H2_SIZE", "256"))   # 512 only for amendment 02e (E9); default unchanged
OUT = ROOT / "data" / "processed" / f"h2_{SIZE}.npz"
MARGIN, HEAD_THR, MIN_COMPONENT = 8, 0.08, 0.005


def read_mat(path: Path):
    """Return (image float32 [H,W], tumour mask bool [H,W]) from a MATLAB v7.3 file."""
    with h5py.File(path, "r") as f:
        cj = f["cjdata"]
        img = np.array(cj["image"]).T.astype(np.float32)   # MATLAB column-major -> row-major
        mask = np.array(cj["tumorMask"]).T.astype(bool)
    return img, mask


def normalise(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def head_mask(norm: np.ndarray) -> np.ndarray:
    fg = ndimage.binary_closing(norm > HEAD_THR, iterations=3)
    lab, n = ndimage.label(fg)
    if n == 0:
        return np.ones_like(fg)
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= MIN_COMPONENT * fg.size))
    if not keep.any():
        keep = lab == 1 + int(np.argmax(sizes))
    return ndimage.binary_fill_holes(keep)


def pad_square_resize(a: np.ndarray, resample) -> np.ndarray:
    s = max(a.shape)
    sq = np.zeros((s, s), a.dtype)
    oy, ox = (s - a.shape[0]) // 2, (s - a.shape[1]) // 2
    sq[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    if a.dtype == bool:
        return np.asarray(Image.fromarray(sq.astype(np.uint8) * 255).resize((SIZE, SIZE), resample)) > 127
    return np.asarray(Image.fromarray(sq).resize((SIZE, SIZE), resample), dtype=np.float32)


def process_slice(img: np.ndarray, mask: np.ndarray) -> dict:
    norm = normalise(img)
    head = head_mask(norm)
    ys, xs = np.nonzero(head)
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + 1 + MARGIN, img.shape[0])
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + 1 + MARGIN, img.shape[1])
    im = pad_square_resize(norm[y0:y1, x0:x1], Image.BILINEAR)
    return {
        "image": np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8),
        "tumor": pad_square_resize(mask[y0:y1, x0:x1], Image.NEAREST),
        "head": pad_square_resize(head[y0:y1, x0:x1], Image.NEAREST),
        "bbox": (y0, y1, x0, x1),
        "lost_px": int(mask.sum() - mask[y0:y1, x0:x1].sum()),
    }


def audit_rows(df, bbox, orig, tumor, lost, out_size_mb):
    n = len(df)
    crop_frac = ((bbox[:, 1] - bbox[:, 0]) * (bbox[:, 3] - bbox[:, 2])) / (orig[:, 0] * orig[:, 1])
    area = tumor.reshape(n, -1).mean(1)
    lost_slices = df.slice_id.values[lost > 0].tolist()
    rows = [
        ("n_slices", n, "3064", n == 3064, ""),
        ("n_patients", df.pid.nunique(), "233", df.pid.nunique() == 233, ""),
        ("class_counts_M_G_P", "/".join(map(str, np.bincount(df.label.values - 1, minlength=3))), "708/1426/930",
         "/".join(map(str, np.bincount(df.label.values - 1, minlength=3))) == "708/1426/930", ""),
        ("orig_256x256_slices", int((orig[:, 0] == 256).sum()), "15", int((orig[:, 0] == 256).sum()) == 15,
         "all others 512x512"),
        ("tumour_px_lost_by_crop", int(lost.sum()), "0", int(lost.sum()) == 0,
         f"slices with loss: {lost_slices[:20]}"),
        ("empty_tumour_masks_after_resize", int((area == 0).sum()), "0", int((area == 0).sum()) == 0, ""),
        ("crop_area_frac_mean", round(float(crop_frac.mean()), 4), "info", True,
         f"min {crop_frac.min():.4f}, max {crop_frac.max():.4f}"),
        ("tumour_area_frac_median_256", round(float(np.median(area)), 5), "info", True,
         "per class median: " + ", ".join(f"{c}={np.median(area[df.label.values - 1 == i]):.5f}"
                                          for i, c in enumerate(("M", "G", "P")))),
        ("cache_file_mb", round(out_size_mb, 1), "info", True, str(OUT.relative_to(ROOT))),
    ]
    return [{"stage": "preprocess_h2", "check": c, "value": v, "expected": e, "passed": bool(p), "note": note}
            for c, v, e, p, note in rows]


def run() -> list[dict]:
    df = pd.read_csv(FOLDS, dtype={"pid": str})
    n = len(df)
    image = np.zeros((n, SIZE, SIZE), np.uint8)
    tumor = np.zeros((n, SIZE, SIZE), bool)
    head = np.zeros((n, SIZE, SIZE), bool)
    bbox = np.zeros((n, 4), np.int32)
    orig = np.zeros((n, 2), np.int32)
    lost = np.zeros(n, np.int64)
    for i, r in enumerate(df.itertuples()):
        img, mask = read_mat(ROOT / r.file_path)
        p = process_slice(img, mask)
        image[i], tumor[i], head[i], bbox[i], lost[i] = p["image"], p["tumor"], p["head"], p["bbox"], p["lost_px"]
        orig[i] = img.shape
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"  processed {i + 1}/{n}", flush=True)
    np.savez_compressed(OUT, image=image, tumor=tumor, head=head, slice_id=df.slice_id.values.astype(np.int32),
                        label=(df.label.values - 1).astype(np.int8), bbox=bbox, orig_hw=orig)
    return audit_rows(df, bbox, orig, tumor, lost, OUT.stat().st_size / 2 ** 20)


def main():
    from src.utils.excel_logger import MasterExcelLogger

    rows = run()
    for r in rows:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['check']}: {r['value']} (expected {r['expected']}) {r['note']}")
    if SIZE == 256:                                   # the 512 cache (E9) does not overwrite the Data_Audit rows
        MasterExcelLogger().log_audit(rows)
    if not all(r["passed"] for r in rows):
        raise SystemExit("preprocess_h2: audit FAILED (see Data_Audit)")
    print(f"wrote {OUT.relative_to(ROOT)}; audit written to Data_Audit")


if __name__ == "__main__":
    main()

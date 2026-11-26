#!/usr/bin/env python3
"""
audit_external_strict.py - strict, flip-aware overlap audit of the Phase 3b external images against Figshare
(final audit, 20/11/2026).

Why: the first audit (audit_external_datasets.py) used a DCT perceptual hash (Hamming <= 6). A perceptual hash is
not invariant to a horizontal flip, and the Kaggle sets contain many FLIPPED (and, for `Tr-aug-*`, rotated /
rescaled) copies of Figshare slices, which the hash missed. Visual inspection confirmed the copies.

Method (on the preprocessed 256 x 256 images, i.e. after the same head crop / pad / resize as Figshare, which
removes framing differences):
  * each image -> 64 x 64 average pooling, zero mean, unit norm; normalised cross-correlation (NCC) with every
    Figshare slice, as is and horizontally flipped; ncc_max = best match over both orientations;
  * threshold = 99th percentile of ncc_max over the Nickparvar "no tumour" images. Figshare contains no
    no-tumour slices, so these images cannot be Figshare copies: their ncc_max is the null distribution of
    "a different brain MRI that merely looks alike";
  * leak = ncc_max > threshold OR file name contains "aug" (augmented copies are never independent samples);
  * eligible_strict = tumour image of the old eligible set and not leak (all no-tumour images stay eligible).
  * reference: Figshare -> nearest Figshare slice of ANOTHER patient (same metric).
Output: data/processed/external/ext_strict.csv (row-aligned with ext_256.npz)
        outputs/logs/eda/external_strict_audit.json ; rows in sheet Data_Audit (stage phase3b_strict_dedup)
Usage:  python scripts/data_analysis/audit_external_strict.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

EXT = ROOT / "data" / "processed" / "external"
OUT_CSV = EXT / "ext_strict.csv"
OUT_JSON = ROOT / "outputs" / "logs" / "eda" / "external_strict_audit.json"
POOL = 64
NULL_Q = 0.99
CLASSES = ["meningioma", "glioma", "pituitary"]


def feats(img: np.ndarray) -> torch.Tensor:
    t = F.adaptive_avg_pool2d(torch.from_numpy(img).float()[:, None] / 255.0, POOL).flatten(1)
    t = t - t.mean(1, keepdim=True)
    return t / t.norm(dim=1, keepdim=True).clamp_min(1e-8)


def best_match(q: torch.Tensor, ref: torch.Tensor, ref_flip: torch.Tensor, chunk: int = 1024):
    mx, arg, flip = [], [], []
    for s in range(0, len(q), chunk):
        a, b = q[s:s + chunk] @ ref.T, q[s:s + chunk] @ ref_flip.T
        ma, ia = a.max(1)
        mb, ib = b.max(1)
        mx.append(torch.maximum(ma, mb))
        arg.append(torch.where(mb > ma, ib, ia))
        flip.append(mb > ma)
    return torch.cat(mx).numpy(), torch.cat(arg).numpy(), torch.cat(flip).numpy()


def q(v):
    return {str(k): round(float(x), 4) for k, x in zip((0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
                                                        np.quantile(v, (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)))}


def main():
    fz = np.load(ROOT / "data" / "processed" / "h2_256.npz")
    ez = np.load(EXT / "ext_256.npz")
    folds = pd.read_csv(ROOT / "data" / "processed" / "folds_5cv.csv").set_index("slice_id")
    fig = feats(fz["image"])
    fig_flip = feats(np.ascontiguousarray(fz["image"][:, :, ::-1]))
    ext = feats(ez["image"])
    print(f"Figshare {len(fig)} slices, external {len(ext)} images; NCC on {POOL}x{POOL}, flip-aware", flush=True)
    mx, arg, flipped = best_match(ext, fig, fig_flip)

    # reference: Figshare -> nearest slice of another patient
    pid = folds.loc[fz["slice_id"], "pid"].astype(str).values
    ff = fig @ fig.T
    ff[torch.from_numpy(pid[:, None] == pid[None, :])] = -1
    ff_ref = ff.max(1).values.numpy()

    sub, lab, rel = ez["subset"], ez["label"].astype(int), ez["rel_path"]
    aug = np.array(["aug" in Path(r).name.lower() for r in rel])
    null = mx[sub == "nick_notumour"]
    thr = float(np.quantile(null, NULL_Q))
    tumour = sub != "nick_notumour"
    leak = tumour & ((mx > thr) | aug)
    fid = fz["slice_id"][arg]
    df = pd.DataFrame({"idx": np.arange(len(sub)), "rel_path": rel, "subset": sub, "split": ez["split"],
                       "label": lab, "ncc_max": mx, "match_flipped": flipped, "figshare_slice_id": fid,
                       "figshare_label": fz["label"][arg].astype(int),
                       "figshare_fold": folds.loc[fid, "fold"].values, "aug_file": aug, "leak": leak,
                       "eligible_strict": ~leak})
    df.to_csv(OUT_CSV, index=False)

    audit = {"method": f"NCC on {POOL}x{POOL} preprocessed images, best of original / horizontally flipped Figshare",
             "threshold": thr, "threshold_rule": f"p{int(NULL_Q * 100)} of ncc_max of Nickparvar no-tumour images",
             "ncc_quantiles": {"figshare_vs_other_patient": q(ff_ref),
                               **{s: q(mx[sub == s]) for s in ("nick_tumour", "bbox_tumour", "nick_notumour")}}}
    for s in ("nick_tumour", "bbox_tumour"):
        m = sub == s
        lk = m & leak
        cl = m & ~leak
        audit[s] = {"n_old_eligible": int(m.sum()), "n_leak": int(lk.sum()),
                    "n_leak_ncc": int((m & (mx > thr)).sum()), "n_aug_file": int((m & aug).sum()),
                    "n_aug_not_caught_by_ncc": int((m & aug & (mx <= thr)).sum()),
                    "frac_leak": float(lk.mean() / m.mean()),
                    "leak_matched_flipped": int((lk & flipped & ~aug).sum()),
                    "leak_label_agreement": float((df.figshare_label[lk & ~aug] == df.label[lk & ~aug]).mean()),
                    "distinct_figshare_slices_matched": int(len(np.unique(fid[lk & ~aug]))),
                    "n_strict": int(cl.sum()),
                    "strict_by_class": {CLASSES[c]: int((cl & (lab == c)).sum()) for c in range(3)},
                    "leak_by_class": {CLASSES[c]: int((lk & (lab == c)).sum()) for c in range(3)},
                    "n_leak_at_ncc_0.90": int((m & (mx > 0.90)).sum()),
                    "n_leak_at_ncc_0.95": int((m & (mx > 0.95)).sum())}
    nk = pd.read_csv(EXT / "nickparvar_index.csv").set_index("rel_path")
    m = sub == "nick_tumour"
    ham = nk.loc[rel[m], "figshare_hamming"].values
    audit["nick_tumour_leak_by_hamming"] = {
        b: {"n": int(s.sum()), "frac_leak": round(float(leak[m][s].mean()), 4)}
        for b, s in (("7-10", ham <= 10), ("11-14", (ham >= 11) & (ham <= 14)), (">=15", ham >= 15))}
    sb = sub == "bbox_tumour"
    sbi = pd.read_csv(EXT / "sorour_bbox_index.csv").set_index("rel_path")
    far = sbi.loc[rel[sb], "figshare_hamming"].values >= 16
    audit["bbox_far_subset_hamming_ge16"] = {"n": int(far.sum()), "frac_leak": float(leak[sb][far].mean())}
    nt = sub == "nick_notumour"
    audit["nick_notumour"] = {"n": int(nt.sum()), "n_above_threshold": int((mx[nt] > thr).sum()),
                              "note": "kept (Figshare has no no-tumour slices)"}
    OUT_JSON.write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=1, ensure_ascii=False), flush=True)

    rows = [{"stage": "phase3b_strict_dedup", "check": "ncc_threshold", "value": round(thr, 4), "expected": "info",
             "passed": True, "note": audit["threshold_rule"]}]
    for s in ("nick_tumour", "bbox_tumour"):
        a = audit[s]
        rows += [{"stage": "phase3b_strict_dedup", "check": f"{s}_leak", "value": f"{a['n_leak']}/{a['n_old_eligible']}",
                  "expected": "0", "passed": False,
                  "note": f"flipped / augmented Figshare copies missed by the pHash audit; label agreement "
                          f"{a['leak_label_agreement']:.3f}; excluded from the strict subset"},
                 {"stage": "phase3b_strict_dedup", "check": f"{s}_strict", "value": a["n_strict"], "expected": "info",
                  "passed": True, "note": json.dumps(a["strict_by_class"])}]
    MasterExcelLogger().upsert("Data_Audit", rows)
    print(f"wrote {OUT_CSV.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()

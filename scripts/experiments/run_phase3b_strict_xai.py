#!/usr/bin/env python3
"""
run_phase3b_strict_xai.py - Grad-CAM++ on the STRICT (leak-free) external images (final audit, 20/11/2026).
Inference only, RTX 4090 checkpoints, runs on the laptop GPU. Nothing is fitted on external images.

  1. Grad-CAM++ [REF-40] at the stride-16 stage, true class, for every one of the 75 Phase-2 runs on the
     bounding-box images with eligible_strict (data/processed/external/ext_strict.csv): box Pointing Game,
     energy in box, IoU@k (same box_metrics as Phase 3b) -> outputs/logs/phase3b/strict_xai/gradcampp_runs.csv
  2. Example maps for the figure: 6 strict box images drawn at RANDOM (numpy seed 0; 3 meningioma, 2 pituitary,
     1 glioma, never hand-picked), Baseline and MA-CAM (proposed) MobileNetV3-Large, fold 1 seed 0: CAM, Grad-CAM and
     Grad-CAM++ of the true class, prediction and probability -> outputs/logs/phase3b/strict_xai/examples.npz
Usage:  python -u scripts/experiments/run_phase3b_strict_xai.py
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.run_phase2b_xai import RUNS, load  # noqa: E402
from scripts.experiments.run_phase3b_external import box_metrics  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.xai.methods.attributions import cam, gradcam, gradcampp  # noqa: E402

EXT = ROOT / "data" / "processed" / "external"
OUT = ROOT / "outputs" / "logs" / "phase3b" / "strict_xai"
BS = 32
N_EXAMPLES = {0: 3, 2: 2, 1: 1}            # class -> number of random examples (meningioma, pituitary, glioma)


def main():
    dev = torch.device("cuda")
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}", flush=True)
    z = np.load(EXT / "ext_256.npz")
    A = pd.read_csv(EXT / "ext_strict.csv")
    assert (A.rel_path.values == z["rel_path"]).all()
    idx = np.flatnonzero((z["subset"] == "bbox_tumour") & A.eligible_strict.values)
    x_all = torch.from_numpy(z["image"][idx]).float().div_(255.0).unsqueeze(1).to(dev)
    b_all = torch.from_numpy(z["box"][idx]).to(dev)
    y_all = torch.from_numpy(z["label"][idx].astype(np.int64)).to(dev)
    print(f"strict box images: {len(idx)} (classes M/G/P = {np.bincount(z['label'][idx], minlength=3).tolist()})",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    todo = [(g, bb, k, s) for g, bb in RUNS for k in range(1, 6) for s in range(3)]
    pr = Progress(len(todo))
    rows = []
    for g, bb, k, s in todo:
        model = load(g, bb, k, s, dev)
        res = {q: [] for q in ("pg", "energy", "iou")}
        for st in range(0, len(idx), BS):
            sl = slice(st, st + BS)
            for q, v in box_metrics(gradcampp(model, x_all[sl], y_all[sl]), b_all[sl]).items():
                res[q].append(v)
        rows.append({"group": g, "backbone": bb, "fold": k, "seed": s, "n_images": len(idx),
                     **{f"box_gradcampp_{q}_strict": float(np.concatenate(v).mean()) for q, v in res.items()}})
        del model
        gc.collect()
        torch.cuda.empty_cache()
        pr.step(f"{g}/{bb}/f{k}_s{s}")
    pd.DataFrame(rows).to_csv(OUT / "gradcampp_runs.csv", index=False)

    rng = np.random.default_rng(0)
    lab = z["label"][idx]
    pick = np.concatenate([rng.choice(np.flatnonzero(lab == c), n, replace=False) for c, n in N_EXAMPLES.items()])
    xe, ye = x_all[pick], y_all[pick]
    out = {"rel_path": z["rel_path"][idx[pick]], "image": z["image"][idx[pick]], "box": z["box"][idx[pick]],
           "label": lab[pick]}
    for g, tag in (("baselines_4090", "baseline"), ("h2", "h2")):
        model = load(g, "mobilenetv3_large", 1, 0, dev)
        with torch.no_grad():
            p = softmax(model(xe).float().cpu().numpy())
        out[f"{tag}_pred"], out[f"{tag}_prob"] = p.argmax(1), p.max(1)
        for nm, fn in (("cam", cam), ("gradcam", gradcam), ("gradcampp", gradcampp)):
            out[f"{tag}_{nm}"] = fn(model, xe, ye).cpu().numpy().astype(np.float32)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(OUT / "examples.npz", **out)
    R = pd.DataFrame(rows)
    print(R.groupby(["group", "backbone"])[[c for c in R.columns if c.startswith("box_")]].mean().round(3), flush=True)
    print(f"wrote {OUT.relative_to(ROOT)}/{{gradcampp_runs.csv, examples.npz}}", flush=True)
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

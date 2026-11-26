#!/usr/bin/env python3
"""
run_phase2b_xai.py - Phase 2B (RQ2): independent explanation methods, causal faithfulness and the parameter
randomisation sanity check, on the TEST slices of every main run (5 folds x seeds 0-2) of
  Baseline / H2 MobileNetV3-Large, Baseline / H2 EfficientNet-B0, RRR MobileNetV3-Large  (75 models).

Uses the RTX 4090 checkpoints (outputs/checkpoints/<group>/<backbone>/main_f<k>_s<s>/best_model.pt); inference
runs on the local GPU. tumorMask is used ONLY to score explanations and to build the interventions.

Per run, per test slice (true class y):
  for each method in {cam, gradcam, gradcampp, ig} (src/xai/methods/attributions.py):
    IoU@k, Dice@k, Pointing Game, EBPG (localization.slice_metrics) and IoU / Dice at threshold 0.5 x max
    deletion AUC (lower = more faithful), insertion AUC (higher = more faithful)
  interventions: p_y original, p_y after inpainting the tumour, p_y after inpainting a same-shape background
                 region inside the head (faithfulness.background_region; seeded by slice_id), prediction after
                 tumour removal
  sanity (first 64 test slices of the run): Spearman and SSIM between the map of the trained model and of the
         model with cascading randomised parameters (head, top 25 %, top 50 %, all)
Output: outputs/logs/xai/<group>/<backbone>/main_f<k>_s<s>/xai.npz (per slice) + summary.json (means).
A run whose summary.json exists is skipped, so the script resumes after a crash.

Usage:  python scripts/experiments/run_phase2b_xai.py [--only h2] [--ig-steps 32]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.h2_data import H2Data  # noqa: E402
from src.models.baselines.backbones import build_model  # noqa: E402
from src.models.h2.h2_model import H2Model  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai.methods.attributions import METHODS  # noqa: E402
from src.xai.metrics.faithfulness import (background_region, deletion_insertion, harmonic_inpaint,  # noqa: E402
                                          p_true, randomize_top, spearman, ssim)
from src.xai.metrics.localization import slice_metrics  # noqa: E402

CKPT, OUT = ROOT / "outputs" / "checkpoints", ROOT / "outputs" / "logs" / "xai"
RUNS = [("baselines_4090", "mobilenetv3_large"), ("h2", "mobilenetv3_large"), ("rrr", "mobilenetv3_large"),
        ("baselines_4090", "efficientnet_b0"), ("h2", "efficientnet_b0")]
LEVELS = ["head", "top25", "top50", "all"]
BS = 32


def load(group, bb, k, s, dev):
    m = H2Model(bb, pretrained=False) if group == "h2" else build_model(bb, pretrained=False)
    sd = torch.load(CKPT / group / bb / f"main_f{k}_s{s}" / "best_model.pt", map_location="cpu",
                    weights_only=False)["model_state"]
    m.load_state_dict(sd)
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def thr_metrics(sal, tumor):
    b = sal.shape[0]
    s = sal.reshape(b, -1)
    hot = (s >= 0.5 * s.amax(1, keepdim=True)) & (s.amax(1, keepdim=True) > 0)
    t = tumor.reshape(b, -1)
    inter = (hot & t).sum(1).float()
    iou = inter / (hot | t).sum(1).clamp_min(1).float()
    dice = 2 * inter / (hot.sum(1) + t.sum(1)).clamp_min(1).float()
    return iou.cpu().numpy(), dice.cpu().numpy()


def interventions(data, idx):
    """Tumour-inpainted and background-inpainted copies of the slices idx (deterministic)."""
    x, _, t, h = data.batch(idx)
    bg = np.zeros(t.shape, dtype=bool)
    tn, hn = t[:, 0].cpu().numpy(), h[:, 0].cpu().numpy()
    for i, sid in enumerate(data.slice_id[idx]):
        bg[i, 0] = background_region(tn[i], hn[i], np.random.default_rng(int(sid)))
    bg = torch.from_numpy(bg).to(x.device)
    xt, xb = [], []
    for s in range(0, len(idx), 64):
        xt.append(harmonic_inpaint(x[s:s + 64], t[s:s + 64]))
        xb.append(harmonic_inpaint(x[s:s + 64], bg[s:s + 64]))
    return torch.cat(xt), torch.cat(xb), bg


def run_one(data, group, bb, k, s, ig_steps, dev):
    out = OUT / group / bb / f"main_f{k}_s{s}"
    if (out / "summary.json").exists():
        return None
    set_seed(0, deterministic=False)
    t0 = time.time()
    model = load(group, bb, k, s, dev)
    idx = data.indices(k, "test")
    res = {f"{m}_{q}": [] for m in METHODS for q in ("iou", "dice", "pg", "ebpg", "iou05", "dice05", "del", "ins")}
    res.update({"p_orig": [], "p_tumor_removed": [], "p_bg_removed": [], "pred_tumor_removed": [],
                "bg_area_ratio": []})
    xt_all, xb_all, bg_all = interventions(data, idx)
    for b0 in range(0, len(idx), BS):
        bi = idx[b0:b0 + BS]
        x, y, t, _ = data.batch(bi)
        for name, fn in METHODS.items():
            sal = fn(model, x, y, steps=ig_steps) if name == "ig" else fn(model, x, y)
            m = slice_metrics(sal, t)
            for q in ("iou", "dice", "pg", "ebpg"):
                res[f"{name}_{q}"].append(m[q])
            i05, d05 = thr_metrics(sal, t)
            res[f"{name}_iou05"].append(i05)
            res[f"{name}_dice05"].append(d05)
            d, ins, _, _ = deletion_insertion(model, x, y, sal)
            res[f"{name}_del"].append(d.cpu().numpy())
            res[f"{name}_ins"].append(ins.cpu().numpy())
        sl = slice(b0, b0 + BS)
        res["p_orig"].append(p_true(model, x, y).cpu().numpy())
        res["p_tumor_removed"].append(p_true(model, xt_all[sl], y).cpu().numpy())
        res["p_bg_removed"].append(p_true(model, xb_all[sl], y).cpu().numpy())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            res["pred_tumor_removed"].append(model(xt_all[sl]).float().argmax(1).cpu().numpy())
        res["bg_area_ratio"].append((bg_all[sl].flatten(1).sum(1) / t.flatten(1).sum(1).clamp_min(1)).cpu().numpy())
    arr = {q: np.concatenate(v).astype(np.float32) for q, v in res.items()}
    arr["slice_id"] = data.slice_id[idx].astype(np.int32)
    arr["y"] = data.labels_np[idx].astype(np.int8)

    # ---- sanity check: cascading randomisation on 64 slices
    sub = idx[np.linspace(0, len(idx) - 1, 64).astype(int)]
    x, y, _, _ = data.batch(sub)
    ref = {name: (fn(model, x, y, steps=ig_steps) if name == "ig" else fn(model, x, y)) for name, fn in METHODS.items()}
    for lv in LEVELS:
        rm = randomize_top(model, lv)
        for name, fn in METHODS.items():
            sal = fn(rm, x, y, steps=ig_steps) if name == "ig" else fn(rm, x, y)
            arr[f"sanity_{name}_{lv}_spearman"] = spearman(ref[name], sal).cpu().numpy()
            arr[f"sanity_{name}_{lv}_ssim"] = ssim(ref[name], sal).cpu().numpy()
        del rm
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "xai.npz", **arr)
    summ = {"run_id": f"{group}/{bb}/main_f{k}_s{s}", "group": group, "backbone": bb, "fold": k, "seed": s,
            "n_test": int(len(idx)), "ig_steps": ig_steps, "seconds": round(time.time() - t0, 1),
            **{q: float(np.nanmean(v)) for q, v in arr.items() if q not in ("slice_id", "y")},
            "acc_after_tumor_removal": float((arr["pred_tumor_removed"] == arr["y"]).mean())}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="restrict to groups, e.g. h2 rrr")
    ap.add_argument("--folds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--ig-steps", type=int, default=32)
    a = ap.parse_args()
    dev = torch.device("cuda")
    data = H2Data("main")
    todo = [(g, bb, k, s) for g, bb in RUNS for k in a.folds for s in a.seeds if not a.only or g in a.only]
    for n, (g, bb, k, s) in enumerate(todo, 1):
        r = run_one(data, g, bb, k, s, a.ig_steps, dev)
        if r:
            print(f"[{n}/{len(todo)}] {r['run_id']}  {r['seconds']:.0f}s  CAM IoU {r['cam_iou']:.3f}  "
                  f"GradCAM IoU {r['gradcam_iou']:.3f}  IG IoU {r['ig_iou']:.3f}  "
                  f"dP tumour {np.mean(r['p_orig']) - r['p_tumor_removed']:+.3f}  "
                  f"dP bg {r['p_orig'] - r['p_bg_removed']:+.3f}", flush=True)
        else:
            print(f"[{n}/{len(todo)}] {g}/{bb}/main_f{k}_s{s} done before, skipped", flush=True)
        torch.cuda.empty_cache()
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

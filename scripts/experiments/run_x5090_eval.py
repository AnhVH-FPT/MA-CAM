#!/usr/bin/env python3
"""
run_x5090_eval.py - experiment E5 of amendment 02c (inference only, on the RTX 5090 that trained the models):
for the x5090 runs of E1 (seeds 0-4), E3 and E4 (and the E2 mask-budget runs, CAM-free metrics only cost little,
so they are included):
  * Figshare test slices: Pointing Game / IoU@k / EBPG of CAM, Grad-CAM (stride 16), Grad-CAM++ and Integrated
    Gradients (32 steps) against tumorMask (src/xai/methods/attributions.py, src/xai/metrics/localization.py);
  * external, leak-free images only (data/processed/external/ext_strict.csv, eligible_strict): accuracy, Macro-F1
    and ECE on the Nickparvar tumour images with the temperature T fitted on the Figshare CALIBRATION slices of the
    run (nothing fitted on external data); box Pointing Game / energy of CAM and Grad-CAM++ on the bounding-box set.
Output: outputs/logs/x5090_eval/<group>/<backbone>/<tag>/summary.json (resumable) and x5090_eval_runs.csv
Usage:  python -u scripts/experiments/run_x5090_eval.py [--shard=i/n]   (no shard: also writes the CSV)
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.run_phase3b_external import Ext, box_metrics, class_metrics, logits_of  # noqa: E402
from scripts.experiments.run_x5090 import cfg_of, jobs, select_seg  # noqa: E402
from src.datasets.h2_data import H2Data  # noqa: E402
from src.models.baselines.backbones import build_model  # noqa: E402
from src.models.baselines.seg_multitask import SegMultiTask  # noqa: E402
from src.models.h2.h2_model import H2Model  # noqa: E402
from src.uncertainty.calibration import ece, fit_temperature  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai.methods.attributions import METHODS  # noqa: E402
from src.xai.metrics.localization import slice_metrics  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "x5090_eval"
STRICT = ROOT / "data" / "processed" / "external" / "ext_strict.csv"
BS = 32


def load(cfg, dev):
    c = json.loads(cfg.log_path.read_text(encoding="utf-8"))["config"]
    m = {"h2": H2Model, "seg": SegMultiTask}.get(c["method"])
    model = m(c["backbone"], pretrained=False) if m else build_model(c["backbone"], pretrained=False, head=c["head"])
    model.load_state_dict(torch.load(cfg.run_dir / "best_model.pt", map_location="cpu", weights_only=False)["model_state"])
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_one(cfg, data, ext, strict, dev):
    out = OUT / cfg.group / cfg.backbone / cfg.tag
    if (out / "summary.json").exists():
        return None
    set_seed(0, deterministic=False)
    model = load(cfg, dev)
    res = {"run_id": cfg.run_id, "group": cfg.group, "backbone": cfg.backbone, "fold": cfg.fold, "seed": cfg.seed,
           "variant": cfg.variant}
    # --- Figshare test: four explanation methods
    idx = data.indices(cfg.fold, "test")
    acc = {f"{n}_{q}": [] for n in METHODS for q in ("iou", "pg", "ebpg")}
    for b0 in range(0, len(idx), BS):
        x, y, t, _ = data.batch(idx[b0:b0 + BS])
        for n, fn in METHODS.items():
            m = slice_metrics(fn(model, x, y), t)
            for q in ("iou", "pg", "ebpg"):
                acc[f"{n}_{q}"].append(m[q])
    res.update({f"test_{k}": float(np.concatenate(v).mean()) for k, v in acc.items()})
    # --- external, leak-free images; T from the Figshare calibration slices of this run
    z = np.load(cfg.preds_path, allow_pickle=True)
    T = fit_temperature(z["cal_logits"], z["cal_y"].astype(int))
    lg = logits_of(model.to(memory_format=torch.channels_last), lambda i: ext.batch(i)[0], len(ext.label))
    p = softmax(lg / T)
    nick = (ext.subset == "nick_tumour") & strict
    res.update({"temperature": T, "ext_n": int(nick.sum()),
                **{f"ext_{k}": v for k, v in class_metrics(p[nick], ext.label[nick]).items() if k != "confusion"},
                "ext_ece": ece(p[nick], ext.label[nick])})
    bidx = np.flatnonzero((ext.subset == "bbox_tumour") & strict)
    box = {f"{n}_{q}": [] for n in ("cam", "gradcampp") for q in ("pg", "energy")}
    for s in range(0, len(bidx), BS):
        bi = bidx[s:s + BS]
        x, _, b = ext.batch(bi)
        y = torch.as_tensor(ext.label[bi], device=dev)
        for n in ("cam", "gradcampp"):
            m = box_metrics(METHODS[n](model, x, y), b)
            for q in ("pg", "energy"):
                box[f"{n}_{q}"].append(m[q])
    res.update({f"box_{k}": float(np.concatenate(v).mean()) for k, v in box.items()})
    res["box_n"] = int(len(bidx))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    dev = torch.device("cuda")
    data, ext = H2Data("main"), Ext(dev)
    A = pd.read_csv(STRICT)
    assert len(A) == len(ext.label), "ext_strict.csv is not aligned with ext_256.npz"
    strict = A.eligible_strict.values.astype(bool)
    todo = [cfg_of(j) for st in ("e1a", "resnet", "mask", "box", "shift", "lowmask") for j in jobs(st)]
    todo += [cfg_of(j) for j in jobs("seg", select_seg(None, None))]
    todo = [c for c in todo if c.log_path.exists()]
    if len(sys.argv) > 1 and sys.argv[1].startswith("--shard="):   # --shard=i/n: GPU-parallel workers
        i, n = map(int, sys.argv[1].split("=")[1].split("/"))
        todo, write_csv = todo[i::n], False
    else:
        write_csv = True
    done = sum((OUT / c.group / c.backbone / c.tag / "summary.json").exists() for c in todo)
    bar = Progress(len(todo), already_done=done)
    print(f"==== E5: {len(todo)} runs ({done} done); strict external: "
          f"{int(((ext.subset == 'nick_tumour') & strict).sum())} Nickparvar, "
          f"{int(((ext.subset == 'bbox_tumour') & strict).sum())} box images", flush=True)
    for c in todo:
        r = run_one(c, data, ext, strict, dev)
        gc.collect()
        torch.cuda.empty_cache()
        if r:
            print(f"   {r['run_id']}: GradCAM++ PG {r['test_gradcampp_pg']:.3f}  IG PG {r['test_ig_pg']:.3f}  "
                  f"ext acc {r['ext_acc']:.3f}  box CAM PG {r['box_cam_pg']:.3f}", flush=True)
            bar.step(r["run_id"])
    if write_csv:
        rows = [json.loads((OUT / c.group / c.backbone / c.tag / "summary.json").read_text()) for c in todo]
        pd.DataFrame(rows).to_csv(OUT / "x5090_eval_runs.csv", index=False)
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

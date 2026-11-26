#!/usr/bin/env python3
"""
run_x5090.py - extension grid on ONE rented RTX 5090 (amendment 02c, 21/11/2026). The 4090 runs are NOT reused:
the reproducibility gate on the 5090 gave different logits (max |diff| ~4, test Macro-F1 +0.75 / +4.73 pp on fold 1
seed 0), so every comparison below is paired within this machine and reported in separate tables.
Every run goes through src/engine/trainer.py (same recipe, deterministic=True), is crash-safe and is skipped when
COMPLETED: the same command resumes the grid. Groups x5090_* ; MA-CAM = published configuration A3
(lambda* = 0.3, r* = 30 px from outputs/logs/h2_grid/selection.json, lambda warm-up 5 epochs, CAM 8x8 + 16x16).

Stages (default order = priority)
  e1a       Baseline vs MA-CAM, MobileNetV3-Large, folds 1-5 x seeds 0-4                                   50 runs
  seggrid   E3 weight selection, fold 1 seed 0, lambda_seg in {0.1, 0.3, 1, 3} (same rule as the MA-CAM grid:
            max validation CAM IoU@k among weights whose validation Macro-F1 >= Baseline - 1 pp)            4 runs
  seg       E3 multi-task segmentation control with the selected lambda_seg, folds 1-5 x seeds 0-4         25 runs
  mask      E2 mask budget: MA-CAM with tumorMask for 10 / 25 / 50 % of the training patients,
            folds 1-5 x seeds 0-4 (100 % = e1a MA-CAM, 0 % ~ Baseline)                                    75 runs
  resnet    E4 Baseline vs MA-CAM on ResNet-50 (tap layer3, same lambda / r, not re-tuned), seeds 0-4      50 runs
  e1b       E1 seeds 5-9 (Baseline and MA-CAM, MobileNetV3-Large)                                          50 runs
  box       02d E6: MA-CAM aligned on the tumour BOUNDING BOX, 100 % and 25 % of training patients         50 runs
  shift     02d E7: MA-CAM aligned on the tumour mask TRANSLATED away from the tumour (negative control)   25 runs
  lowmask   02d E8: MA-CAM with tumorMask for 1 % / 5 % of training patients                               50 runs
  e9        02e E9: strong recipe (H2_SIZE=512 cache, r = 60 px, 100 epochs, patience 20), Baseline / MA-CAM,
            MobileNetV3-L and ResNet-50, folds 1-5 x seeds 0-2 (run alone; --shard i/n for parallel workers) 60 runs
Output: outputs/{checkpoints,logs}/x5090_<cfg>/<backbone>/main_f<k>_s<s>[_variant]/ ; seg selection in
        outputs/logs/x5090_seg/seg_selection.json ; log outputs/logs/x5090/x5090_run.log (via launcher).
Usage:  python -u scripts/experiments/run_x5090.py [--stages e1a seg ...] [--smoke]
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.h2_data import H2Data  # noqa: E402
from src.engine.trainer import Trainer, TrainConfig  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
MB, RN = "mobilenetv3_large", "resnet50"
FOLDS = [1, 2, 3, 4, 5]
SEL = json.loads((LOGS / "h2_grid" / "selection.json").read_text(encoding="utf-8"))
LAM, R = SEL["lam_star"], SEL["r_star"]
MACAM = dict(method="h2", lam=LAM, radius=R)
SEG_GRID = [0.1, 0.3, 1.0, 3.0]
MASK_FRACS = [0.10, 0.25, 0.50]
SEG_SEL = LOGS / "x5090_seg" / "seg_selection.json"


def jobs(stage, seg_lam=None):
    """-> list of (group, backbone, fold, seed, variant, TrainConfig kwargs)."""
    if stage in ("e1a", "e1b"):
        seeds = range(5) if stage == "e1a" else range(5, 10)
        return [(g, MB, k, s, "", kw) for k in FOLDS for s in seeds
                for g, kw in (("x5090_baseline", dict(method="ce")), ("x5090_macam", MACAM))]
    if stage == "resnet":
        return [(g, RN, k, s, "", kw) for k in FOLDS for s in range(5)
                for g, kw in (("x5090_baseline", dict(method="ce")), ("x5090_macam", MACAM))]
    if stage == "mask":
        return [("x5090_mask", MB, k, s, f"m{int(f * 100):02d}", dict(MACAM, mask_fraction=f))
                for k in FOLDS for s in range(5) for f in MASK_FRACS]
    if stage == "seggrid":
        return [("x5090_seg", MB, 1, 0, f"lam{v:g}", dict(method="seg", lam=v)) for v in SEG_GRID]
    if stage == "seg":
        return [("x5090_seg", MB, k, s, "", dict(method="seg", lam=seg_lam)) for k in FOLDS for s in range(5)]
    if stage == "box":                                       # 02d E6
        return [("x5090_box", MB, k, s, var, dict(MACAM, mask_kind="box", mask_fraction=f))
                for k in FOLDS for s in range(5) for var, f in (("b100", 1.0), ("b25", 0.25))]
    if stage == "shift":                                     # 02d E7
        return [("x5090_shift", MB, k, s, "", dict(MACAM, mask_kind="shift")) for k in FOLDS for s in range(5)]
    if stage == "lowmask":                                   # 02d E8
        return [("x5090_mask", MB, k, s, f"m{int(f * 100):02d}", dict(MACAM, mask_fraction=f))
                for k in FOLDS for s in range(5) for f in (0.01, 0.05)]
    if stage == "e9":                                        # 02e: strong recipe (512 px, 100 epochs, patience 20)
        strong = dict(epochs=100, patience=20)
        return [(g, bb, k, s, "", dict(kw, **strong)) for bb in (MB, RN) for k in FOLDS for s in range(3)
                for g, kw in (("x5090s512_baseline", dict(method="ce")), ("x5090s512_macam", dict(MACAM, radius=2 * R)))]
    raise ValueError(stage)


def cfg_of(job, out_root=None, epochs=None):
    g, bb, k, s, var, kw = job
    kw = {**kw, **({"out_root": str(out_root)} if out_root else {}), **({"epochs": epochs} if epochs else {})}
    return TrainConfig(backbone=bb, fold=k, seed=s, group=g, variant=var, deterministic=True, **kw)


def select_seg(tmp, epochs):
    """Same rule as the MA-CAM grid (selection.json): max val CAM IoU@k among weights with val Macro-F1 >=
    Baseline (x5090_baseline fold 1 seed 0) - 1 pp. Written once; later calls reuse the file."""
    path = SEG_SEL if tmp is None else Path(tmp) / "seg_selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["lam_seg_star"]
    base = json.loads(cfg_of(jobs("e1a")[0], tmp, epochs).log_path.read_text(encoding="utf-8"))
    f0 = base["metrics"]["val"]["slice_macro_f1"]
    rows = []
    for j in jobs("seggrid"):
        r = json.loads(cfg_of(j, tmp, epochs).log_path.read_text(encoding="utf-8"))["metrics"]["val"]
        rows.append({"lam_seg": j[5]["lam"], "val_f1": r["slice_macro_f1"], "val_iou": r["xai_iou"],
                     "val_pg": r["xai_pg"], "val_seg_dice": r.get("seg_dice"),
                     "eligible": r["slice_macro_f1"] >= f0 - 0.01})
    ok = [r for r in rows if r["eligible"]] or rows
    star = max(ok, key=lambda r: r["val_iou"])["lam_seg"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rule": "max val IoU@k among lambda_seg with val Macro-F1 >= baseline - 1.0 pp",
                                "baseline_val_f1": f0, "lam_seg_star": star, "rows": rows}, indent=1), encoding="utf-8")
    print(f"==== E3 selection: lambda_seg* = {star:g} ({rows})", flush=True)
    return star


def main():
    ap = argparse.ArgumentParser()
    order = ["e1a", "seggrid", "seg", "mask", "resnet", "e1b", "box", "shift", "lowmask", "e9"]
    ap.add_argument("--stages", nargs="+", default=order, choices=order)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, fold 1 seed 0 of every config, temp folder")
    ap.add_argument("--shard", default=None, help="i/n: run every n-th job of the stage list (parallel workers)")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="x5090_smoke_")) if a.smoke else None
    epochs = 1 if a.smoke else None
    stages = [s for s in order if s in a.stages]
    if "seg" in stages and "seggrid" not in stages and not SEG_SEL.exists():
        stages.insert(stages.index("seg"), "seggrid")
    if ("seggrid" in stages or ("seg" in stages and not SEG_SEL.exists())) and "e1a" not in stages:
        stages.insert(0, "e1a")                   # the selection needs the fold-1 seed-0 Baseline
    size = int(os.environ.get("H2_SIZE", "256"))
    if ("e9" in stages) != (size == 512) or ("e9" in stages and len(stages) > 1):
        raise SystemExit("stage e9 must run alone with H2_SIZE=512; every other stage with the 256 cache")
    data = H2Data("main")
    try:
        import torch
        print(f"torch {torch.__version__} | cuDNN {torch.backends.cudnn.version()} | {torch.cuda.get_device_name(0)}"
              f" | lambda* {LAM:g}, r* {R}", flush=True)

        def stage_jobs(st):
            if st == "seg":
                return jobs("seg", select_seg(tmp, epochs))
            js = jobs(st)
            return [j for j in js if j[2] == 1 and j[3] == 0] if a.smoke else js
        # total for the progress bar (seg counted as 25 before the selection exists)
        n_total = sum(len(jobs(st, 1.0)) if not a.smoke else (len(jobs(st, 1.0)[:1]) if st == "seg" else
                      len([j for j in jobs(st) if j[2] == 1 and j[3] == 0])) for st in stages)
        n_done = sum(cfg_of(j, tmp, epochs).log_path.exists() for st in stages if st != "seg" for j in jobs(st))
        if SEG_SEL.exists() and "seg" in stages and not a.smoke:
            n_done += sum(cfg_of(j).log_path.exists() for j in jobs("seg", select_seg(None, None)))
        if a.shard:                                          # this worker's share (approximate for the ETA)
            n_sh = int(a.shard.split("/")[1])
            n_total, n_done = -(-n_total // n_sh), n_done // n_sh
        bar = Progress(n_total, already_done=n_done)
        print(f"==== x5090 grid: stages {stages}, {n_total} runs ({n_done} already completed)", flush=True)
        for st in stages:
            js = stage_jobs(st)
            if a.smoke and st == "seg":
                js = js[:1]
            if a.shard:
                i, n = map(int, a.shard.split("/"))
                js = js[i::n]
            for j in js:
                cfg = cfg_of(j, tmp, epochs)
                if cfg.log_path.exists():
                    continue
                res = Trainer(cfg, data).fit(verbose=False)
                m = res["metrics"]["test"]
                extra = f"  segDice {m['seg_dice']:.3f}" if "seg_dice" in m else ""
                print(f"   {cfg.run_id}: test F1 {m['slice_macro_f1']:.4f}  IoU {m.get('xai_iou', np.nan):.3f}  "
                      f"PG {m.get('xai_pg', np.nan):.3f}{extra}  {res['train_minutes']:.1f} min", flush=True)
                bar.step(cfg.run_id)
        print("==== done", flush=True)
        if not a.smoke:
            (LOGS / "x5090").mkdir(parents=True, exist_ok=True)
            tag = "" if set(stages) >= set(order[:6]) else "_" + "_".join(stages)
            tag += f"_shard{a.shard.replace('/', 'of')}" if a.shard else ""
            (LOGS / "x5090" / f"X5090_DONE{tag}").write_text("ok", encoding="utf-8")
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_phase2a.py - Phase 2A of the H2 plan (section 6.2), meant for ONE GPU so that every paired
comparison (baseline vs H2 vs RRR) is made on the same hardware and software.

Stages (run in the order given; every run is crash-safe and skipped when COMPLETED):
  baselines   MobileNetV3-Large + EfficientNet-B0 baselines, 5 folds x seeds 0-2      group baselines_4090 (30)
  ensemble    MobileNetV3-Large baselines, seeds 3-4 (deep-ensemble members 4 and 5)  group baselines_4090 (10)
  phase1_rest ResNet-50, ConvNeXt-Tiny, ShuffleNetV2 baselines, 5 folds x seeds 0-2 (with `baselines`
              this is the full Phase 1 grid on one GPU, same recipe as run_baselines.py) group baselines_4090 (45)
  grid        H2 on MobileNetV3-Large, fold 1, seed 0: lambda {0,0.1,0.3,1,3} x r {0,10,20,30}
              (lambda = 0 does not depend on r: trained once, reported for the four radii)   group h2_grid (17)
  rrr_grid    RRR weight sweep at r* on the same fold / seed / selection rule            group rrr_grid (4)
  main        H2 MobileNetV3-Large and EfficientNet-B0 at (lambda*, r*), RRR MobileNetV3-Large at
              (lambda_rrr*, r*): 5 folds x seeds 0-2                                    groups h2, rrr (45)
The selections are written to outputs/logs/h2_grid/selection.json and outputs/logs/rrr_grid/selection.json.
Two processes may run different stages at the same time (registry and workbook are file-locked).

Usage
  python scripts/experiments/run_phase2a.py --stages baselines ensemble
  python scripts/experiments/run_phase2a.py --stages grid rrr_grid main
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed by deterministic=True runs

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analysis.grid_select import select  # noqa: E402
from src.datasets.h2_data import H2Data  # noqa: E402
from src.engine.trainer import Trainer, TrainConfig  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
FOLDS, SEEDS = [1, 2, 3, 4, 5], [0, 1, 2]
GRID_LAM, GRID_R = [0.0, 0.1, 0.3, 1.0, 3.0], [0, 10, 20, 30]
RRR_LAM = [0.001, 0.01, 0.1, 1.0]   # penalty is ~20-50x the CE at initialisation (measured)
H2_BB = ["mobilenetv3_large", "efficientnet_b0"]
PHASE1_REST = ["resnet50", "convnext_tiny", "shufflenet_v2_x1_0"]   # completes the 5-backbone Phase 1 grid on this GPU


def fmt(v: float) -> str:
    return f"{v:g}"


def train(data, **kw):
    return Trainer(TrainConfig(deterministic=True, **kw), data).fit(verbose=True)


def grid_row(res):
    c, v = res["config"], res["metrics"]["val"]
    return {"run_id": res["run_id"], "lam": c["lam"], "radius": c["radius"], "val_f1": v["slice_macro_f1"],
            "val_iou": v["xai_iou"], "val_dice": v["xai_dice"], "val_pg": v["xai_pg"], "val_ebpg": v["xai_ebpg"],
            "best_epoch": res["best_epoch"]}


def stage_grid(data):
    ref = train(data, backbone="mobilenetv3_large", fold=1, seed=0, group="h2_grid", method="h2", lam=0.0,
                radius=0, variant="lam0")
    rows = []
    for r in GRID_R:
        rows.append({**grid_row(ref), "radius": r, "shared_lambda0_run": True})
        for lam in GRID_LAM[1:]:
            res = train(data, backbone="mobilenetv3_large", fold=1, seed=0, group="h2_grid", method="h2", lam=lam,
                        radius=r, variant=f"lam{fmt(lam)}_r{r}")
            rows.append(grid_row(res))
    best = select(rows, grid_row(ref)["val_f1"])
    out = {"rule": "max val IoU@k among configs with val Macro-F1 >= lambda0 - 1.0 pp", "lambda0_val_f1":
           grid_row(ref)["val_f1"], "lam_star": best["lam"], "r_star": best["radius"], "chosen": best, "rows": rows}
    (LOGS / "h2_grid").mkdir(parents=True, exist_ok=True)
    (LOGS / "h2_grid" / "selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"== H2 selection: lambda* = {best['lam']:g}, r* = {best['radius']} px "
          f"(val F1 {best['val_f1']:.4f}, IoU {best['val_iou']:.4f})", flush=True)


def load_selection(name):
    p = LOGS / name / "selection.json"
    if not p.exists():
        raise SystemExit(f"{p.relative_to(ROOT)} missing: run stage {name.replace('_grid', '')}_grid first"
                         if name == "rrr_grid" else f"{p.relative_to(ROOT)} missing: run stage grid first")
    return json.loads(p.read_text(encoding="utf-8"))


def stage_rrr_grid(data):
    h2 = load_selection("h2_grid")
    r = h2["r_star"]
    ref = train(data, backbone="mobilenetv3_large", fold=1, seed=0, group="h2_grid", method="h2", lam=0.0,
                radius=0, variant="lam0")       # the CE reference of the grid (already trained)
    rows = []
    for lam in RRR_LAM:
        res = train(data, backbone="mobilenetv3_large", fold=1, seed=0, group="rrr_grid", method="rrr", lam=lam,
                    radius=r, variant=f"lam{fmt(lam)}_r{r}")
        rows.append(grid_row(res))
    best = select(rows + [{**grid_row(ref), "radius": r}], grid_row(ref)["val_f1"])
    if best["lam"] == 0:     # RRR must be an actual RRR model: fall back to the best eligible-or-not RRR run
        best = max(rows, key=lambda x: (x["val_f1"] * 100 >= grid_row(ref)["val_f1"] * 100 - 1.0, x["val_iou"]))
    out = {"rule": "same rule as H2 at r*; lambda = 0 excluded", "r": r, "lam_star": best["lam"], "chosen": best,
           "rows": rows}
    (LOGS / "rrr_grid").mkdir(parents=True, exist_ok=True)
    (LOGS / "rrr_grid" / "selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"== RRR selection: lambda = {best['lam']:g} at r = {r} px", flush=True)


def stage_main(data):
    h2, rrr = load_selection("h2_grid"), load_selection("rrr_grid")
    for bb in H2_BB:
        for k in FOLDS:
            for s in SEEDS:
                train(data, backbone=bb, fold=k, seed=s, group="h2", method="h2", lam=h2["lam_star"],
                      radius=h2["r_star"])
    for k in FOLDS:
        for s in SEEDS:
            train(data, backbone="mobilenetv3_large", fold=k, seed=s, group="rrr", method="rrr", lam=rrr["lam_star"],
                  radius=rrr["r"])


def stage_baselines(data, seeds, backbones):
    for bb in backbones:
        for k in FOLDS:
            for s in seeds:
                train(data, backbone=bb, fold=k, seed=s, group="baselines_4090", method="ce")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", required=True,
                    choices=["baselines", "ensemble", "phase1_rest", "grid", "rrr_grid", "main"])
    a = ap.parse_args()
    data = H2Data("main")
    for st in a.stages:
        print(f"==== stage {st}", flush=True)
        if st == "baselines":
            stage_baselines(data, SEEDS, H2_BB)
        elif st == "ensemble":
            stage_baselines(data, [3, 4], ["mobilenetv3_large"])
        elif st == "phase1_rest":
            stage_baselines(data, SEEDS, PHASE1_REST)
        elif st == "grid":
            stage_grid(data)
        elif st == "rrr_grid":
            stage_rrr_grid(data)
        elif st == "main":
            stage_main(data)
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

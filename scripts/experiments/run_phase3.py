#!/usr/bin/env python3
"""
run_phase3.py - Phase 3 training grid (plan 02 section 7 + amendment 02b section 5), meant for the SAME RTX 4090
and software stack as Phases 1-2A so that the existing A1 (baselines_4090) and A3 (h2) runs are reused as the
paired references. Every run goes through src/engine/trainer.py, is crash-safe and is skipped when COMPLETED, so
the same command resumes the whole grid after an interruption. MobileNetV3-Large, folds 1-5 x seeds 0-2.

Stages (default order = priority; one process, e.g. under nohup):
  repro     GATE. Retrains baselines_4090/.../main_f1_s0 (A1) and h2/.../main_f1_s0 (A3) into group phase3_repro and
            compares them with the stored Phase 1-2 results. Any difference in test logits stops the grid
            (outputs/logs/phase3/REPRO_FAILED.json): the reuse of A1/A3 would then be invalid on this machine.
  rootpid   PID-root folds (data/processed/root_pid_5cv.csv), A1 and A3, interleaved per (fold, seed)    30 runs
  a0        A0  original torchvision head, CE                                                              15 runs
  a2        A2  H2 with r = 0 px                                                                           15 runs
  nowarmup  H2 (lambda*, r*) without the lambda warm-up (lam_warmup_epochs = 0)                            15 runs
  cam8      H2 (lambda*, r*) aligned on the main 8 x 8 CAM only (no 16 x 16 term)                          15 runs
Group phase3 (main protocol) / phase3_rootpid; run tag <protocol>_f<k>_s<s>_<config>. Rows go to sheet
Ablation_A0_A9 (config_id A0, A2, A3_nowarmup, A3_cam8, A1_root, A3_root).
Progress: one ASCII line per finished run and per 10 epochs (src/utils/progress.py).

Usage
  python -u scripts/experiments/run_phase3.py                       # repro gate + full grid
  python -u scripts/experiments/run_phase3.py --stages a0 a2        # selected stages (gate still runs first)
  python -u scripts/experiments/run_phase3.py --smoke               # 1 epoch, fold 1 seed 0 of every config, in a temp
                                                                    # folder that is deleted afterwards (laptop check)
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic=True runs

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.h2_data import H2Data  # noqa: E402
from src.engine.trainer import Trainer, TrainConfig  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
BB = "mobilenetv3_large"
FOLDS, SEEDS = [1, 2, 3, 4, 5], [0, 1, 2]
SEL = json.loads((LOGS / "h2_grid" / "selection.json").read_text(encoding="utf-8"))
LAM, R = SEL["lam_star"], SEL["r_star"]

H2 = dict(method="h2", lam=LAM, radius=R)
CONFIGS = {   # config_id: (description, protocol, group, TrainConfig kwargs)
    "A1_root": ("Baseline CE, PID-root folds", "root", "phase3_rootpid", dict(method="ce")),
    "A3_root": (f"H2 lambda={LAM:g}, r={R}, PID-root folds", "root", "phase3_rootpid", H2),
    "A0": ("Original torchvision head, CE", "main", "phase3", dict(method="ce", head="orig")),
    "A2": (f"H2 lambda={LAM:g}, r=0 (mask khít)", "main", "phase3", dict(method="h2", lam=LAM, radius=0)),
    "A3_nowarmup": (f"H2 lambda={LAM:g}, r={R}, no lambda warm-up", "main", "phase3", {**H2, "lam_warmup_epochs": 0}),
    "A3_cam8": (f"H2 lambda={LAM:g}, r={R}, 8x8 CAM only", "main", "phase3", {**H2, "cam_levels": "8"}),
}
STAGES = {"rootpid": ["A1_root", "A3_root"], "a0": ["A0"], "a2": ["A2"], "nowarmup": ["A3_nowarmup"],
          "cam8": ["A3_cam8"]}


def cfg_of(cid, k, s, out_root=None, epochs=None):
    _, proto, group, kw = CONFIGS[cid]
    extra = {"out_root": str(out_root)} if out_root else {}
    if epochs:
        extra["epochs"] = epochs
    return TrainConfig(backbone=BB, fold=k, seed=s, protocol=proto, group=group, variant=cid, deterministic=True,
                       **kw, **extra)


def excel_rows(cid, res):
    m = res["metrics"]["test"]
    return [{"config_id": cid, "description": CONFIGS[cid][0], "run_id": res["run_id"], "fold": res["config"]["fold"],
             "seed": res["config"]["seed"], "test_slice_macro_f1": m["slice_macro_f1"], "test_slice_acc": m["slice_acc"],
             "test_iou": m.get("xai_iou"), "test_pointing_game": m.get("xai_pg"), "test_slice_ece": m["slice_ece"],
             "aurc": None}]


def repro_gate(data, out_root=None, epochs=None):
    """Retrain the two reference runs and compare test logits with the stored Phase 1-2 predictions."""
    refs = [("baselines_4090", dict(method="ce")), ("h2", H2)]
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}
    ok = True
    for group, kw in refs:
        cfg = TrainConfig(backbone=BB, fold=1, seed=0, group="phase3_repro", variant=group, deterministic=True,
                          **kw, **({"out_root": str(out_root)} if out_root else {}),
                          **({"epochs": epochs} if epochs else {}))
        res = Trainer(cfg, data).fit(verbose=False)
        old = np.load(LOGS / group / BB / "main_f1_s0" / "preds.npz")
        new = np.load(cfg.preds_path)
        d = float(np.abs(old["test_logits"] - new["test_logits"]).max())
        old_res = json.loads((LOGS / group / BB / "main_f1_s0" / "result.json").read_text(encoding="utf-8"))
        df1 = 100 * (res["metrics"]["test"]["slice_macro_f1"] - old_res["metrics"]["test"]["slice_macro_f1"])
        run_ok = d == 0.0
        ok &= run_ok
        report["runs"].append({"reference": f"{group}/{BB}/main_f1_s0", "max_abs_logit_diff": d,
                               "test_macro_f1_diff_pp": df1, "identical": run_ok})
        print(f"== repro {group}: max |logit diff| {d:.3g}, test Macro-F1 diff {df1:+.2f} pp -> "
              f"{'IDENTICAL' if run_ok else 'DIFFERENT'}", flush=True)
    import torch
    report.update(torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
                  gpu=torch.cuda.get_device_name(0), passed=ok)
    return ok, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--smoke", action="store_true", help="1 epoch, fold 1 seed 0 per config, temp folder, no Excel")
    ap.add_argument("--skip-repro", action="store_true", help="only with --smoke (the laptop cannot reproduce 4090)")
    a = ap.parse_args()
    if a.skip_repro and not a.smoke:
        raise SystemExit("--skip-repro is only allowed with --smoke")

    tmp = Path(tempfile.mkdtemp(prefix="phase3_smoke_")) if a.smoke else None
    epochs = 1 if a.smoke else None
    folds, seeds = ([1], [0]) if a.smoke else (FOLDS, SEEDS)
    out_log = LOGS / "phase3"
    out_log.mkdir(parents=True, exist_ok=True)
    data = {"main": H2Data("main")}
    try:
        if not a.skip_repro:
            ok, rep = repro_gate(data["main"], tmp, epochs)
            name = "repro_gate.json" if ok else "REPRO_FAILED.json"
            if not a.smoke:
                (out_log / name).write_text(json.dumps(rep, indent=1), encoding="utf-8")
            if not ok and not a.smoke:
                print("==== STOP: the reference runs are not reproduced on this machine; A1/A3 cannot be reused. "
                      "See outputs/logs/phase3/REPRO_FAILED.json", flush=True)
                sys.exit(2)
        todo = [(cid, k, s) for st in a.stages for k in folds for s in seeds for cid in STAGES[st]]
        done = sum(cfg_of(c, k, s, tmp, epochs).log_path.exists() for c, k, s in todo)
        bar = Progress(len(todo), already_done=done)
        excel = None if a.smoke else MasterExcelLogger()
        print(f"==== Phase 3: {len(todo)} runs ({done} already completed), lambda* = {LAM:g}, r* = {R}", flush=True)
        for cid, k, s in todo:
            cfg = cfg_of(cid, k, s, tmp, epochs)
            if cfg.log_path.exists():
                continue
            if cfg.protocol not in data:
                data[cfg.protocol] = H2Data(cfg.protocol)
            res = Trainer(cfg, data[cfg.protocol]).fit(verbose=False)
            if excel:
                excel.upsert("Ablation_A0_A9", excel_rows(cid, res))
            m = res["metrics"]["test"]
            print(f"   {cfg.run_id}: test F1 {m['slice_macro_f1']:.4f}  IoU {m.get('xai_iou', float('nan')):.3f}  "
                  f"{res['train_minutes']:.1f} min", flush=True)
            bar.step(cfg.run_id)
        print("==== done", flush=True)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

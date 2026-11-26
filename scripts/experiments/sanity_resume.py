#!/usr/bin/env python3
"""
sanity_resume.py - integrity test of the crash-safe training loop (fold 1, seed 0, 2 epochs).

Each stage runs in a FRESH Python process, so nothing survives in memory between stages:
  A  reference: uninterrupted 2-epoch run
  B1 same run, killed on purpose right after epoch 1 has been checkpointed (SimulatedCrash)
  B2 same command again: must find status RUNNING, restore last_checkpoint.pt and train epoch 2 only
  B3 same command once more: must see COMPLETED and skip training
Then A and B are compared: per-epoch history, best-model weights and test logits must be identical
(deterministic kernels are enabled for this test). All test checkpoints live in a temporary folder
that is deleted at the end; the verdict is written to sheet Data_Audit of outputs/H2_master_results.xlsx.

Usage:  python scripts/experiments/sanity_resume.py [--backbone mobilenetv3_large]
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch initialises CUDA

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FOLD, SEED, EPOCHS = 1, 0, 2


def config(backbone, out_root, crash=None):
    from src.engine.trainer import TrainConfig
    return TrainConfig(backbone=backbone, fold=FOLD, seed=SEED, epochs=EPOCHS, group="sanity", deterministic=True,
                       out_root=str(out_root), crash_after_epoch=crash)


def worker(args):
    """One training stage (runs in its own process)."""
    from src.engine.trainer import SimulatedCrash, Trainer
    cfg = config(args.backbone, args.out_root, args.crash_after)
    try:
        Trainer(cfg).fit()
    except SimulatedCrash as e:
        print(f"  >>> {e}", flush=True)
        sys.exit(3)


def stage(name, backbone, out_root, crash=None) -> int:
    print(f"\n=== stage {name} ===", flush=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--backbone", backbone,
           "--out-root", str(out_root)] + (["--crash-after", str(crash)] if crash else [])
    return subprocess.run(cmd, cwd=ROOT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mobilenetv3_large")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out-root")
    ap.add_argument("--crash-after", type=int)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    import torch
    from src.utils.checkpoint_manager import RunRegistry
    from src.utils.excel_logger import MasterExcelLogger

    tmp = Path(tempfile.mkdtemp(prefix="h2_sanity_"))
    root_a, root_b = tmp / "A", tmp / "B"
    try:
        rc_a = stage("A  (uninterrupted, 2 epochs)", args.backbone, root_a)
        rc_b1 = stage("B1 (crash after epoch 1)", args.backbone, root_b, crash=1)
        cfg_b = config(args.backbone, root_b)
        reg_b = RunRegistry(cfg_b.registry_path)
        status_after_crash = reg_b.status(cfg_b.run_id)
        last = torch.load(cfg_b.run_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
        ckpt_epoch, ckpt_keys = last["epoch"], sorted(last.keys())
        del last
        rc_b2 = stage("B2 (restart -> resume)", args.backbone, root_b)
        rc_b3 = stage("B3 (restart after completion -> skip)", args.backbone, root_b)

        cfg_a = config(args.backbone, root_a)
        ra = json.loads(cfg_a.log_path.read_text(encoding="utf-8"))
        rb = json.loads(cfg_b.log_path.read_text(encoding="utf-8"))
        hist_keys = ("epoch", "train_loss", "val_loss", "val_macro_f1", "lr")
        hist_equal = [{k: h[k] for k in hist_keys} for h in ra["history"]] == \
                     [{k: h[k] for k in hist_keys} for h in rb["history"]]
        wa = torch.load(cfg_a.run_dir / "best_model.pt", map_location="cpu", weights_only=False)["model_state"]
        wb = torch.load(cfg_b.run_dir / "best_model.pt", map_location="cpu", weights_only=False)["model_state"]
        wdiff = max(float((wa[k].float() - wb[k].float()).abs().max()) for k in wa)
        import numpy as np
        pa, pb = np.load(cfg_a.preds_path), np.load(cfg_b.preds_path)
        ldiff = max(float(np.abs(pa[f"{r}_logits"] - pb[f"{r}_logits"]).max()) for r in ("val", "cal", "test"))
        resumed_from = [e["from_epoch"] for e in rb["resume_events"]]
        final_status = reg_b.status(cfg_b.run_id)
        skip_ok = rc_b3 == 0 and len(rb["history"]) == EPOCHS
        last_removed = not (cfg_b.run_dir / "last_checkpoint.pt").exists()
        need = {"epoch", "model_state", "optimizer_state", "scheduler_state", "scaler_state", "best_metric",
                "patience_counter", "rng_state"}

        checks = [
            ("reference_run_exit_code", rc_a, "0", rc_a == 0, ""),
            ("crash_exit_code", rc_b1, "3 (SimulatedCrash)", rc_b1 == 3, ""),
            ("registry_status_after_crash", status_after_crash, "RUNNING", status_after_crash == "RUNNING", ""),
            ("last_checkpoint_epoch_after_crash", ckpt_epoch, "1", ckpt_epoch == 1,
             "keys: " + ", ".join(ckpt_keys)),
            ("last_checkpoint_has_required_states", need.issubset(ckpt_keys), "True", need.issubset(ckpt_keys), ""),
            ("resume_exit_code", rc_b2, "0", rc_b2 == 0, ""),
            ("resumed_from_epoch", resumed_from, "[1]", resumed_from == [1], "only epoch 2 retrained"),
            ("registry_status_final", final_status, "COMPLETED", final_status == "COMPLETED", ""),
            ("rerun_after_completion_skipped", skip_ok, "True", skip_ok, "B3 exit 0, history unchanged"),
            ("history_identical_A_vs_B", hist_equal, "True", hist_equal, "train/val loss, val F1, lr per epoch"),
            ("best_weights_max_abs_diff", wdiff, "0", wdiff == 0.0, "best_model.pt A vs B"),
            ("val_cal_test_logits_max_abs_diff", ldiff, "0", ldiff == 0.0,
             f"test acc A {ra['metrics']['test']['slice_acc']:.4f} / B {rb['metrics']['test']['slice_acc']:.4f}"),
            ("last_checkpoint_removed_after_completion", last_removed, "True", last_removed, "keep_last=False"),
        ]
        rows = [{"stage": f"resume_test_{args.backbone}", "check": c, "value": v, "expected": e,
                 "passed": bool(p), "note": n} for c, v, e, p, n in checks]
        print("\n=== verdict ===")
        for r in rows:
            print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['check']}: {r['value']}  {r['note']}")
        MasterExcelLogger().log_audit(rows)
        ok = all(r["passed"] for r in rows)
        print(f"\nresume sanity check {'PASSED' if ok else 'FAILED'}; written to Data_Audit")
        if not ok:
            sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

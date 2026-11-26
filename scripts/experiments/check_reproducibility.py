#!/usr/bin/env python3
"""
check_reproducibility.py - gate G1 reproducibility test (plan section 6.1).

Draws N finished baseline runs at random (fixed draw seed, printed), retrains each one from scratch
with the identical configuration into group "repro" (separate checkpoint / log folders, registry rows
"repro/..."), and compares test Accuracy and Macro-F1 with the original run. Requirement: every
deviation < 0.5 percentage points.

Writes outputs/logs/<group>/reproducibility.json (read by summarize_baselines.py).
Usage:  python scripts/experiments/check_reproducibility.py [--group baselines_4090] [--n 2] [--draw-seed 2026]
The reruns go to group "repro_<suffix of --group>" (e.g. repro_4090), only seeds 0-2 of the grid are drawn.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed by deterministic=True runs

import argparse
import json
import random
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.h2_data import H2Data  # noqa: E402
from src.engine.trainer import Trainer, TrainConfig  # noqa: E402

LOGS_ROOT = ROOT / "outputs" / "logs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--draw-seed", type=int, default=2026)
    ap.add_argument("--group", default="baselines_4090")
    a = ap.parse_args()
    LOGS = LOGS_ROOT / a.group
    repro_group = "repro" + a.group[len("baselines"):]

    done = sorted(LOGS.glob("*/main_f[1-5]_s[0-2]/result.json"))
    picks = random.Random(a.draw_seed).sample(done, a.n)
    data = H2Data("main")
    names = {f.name for f in fields(TrainConfig)}
    pairs = []
    for p in picks:
        orig = json.loads(p.read_text(encoding="utf-8"))
        cfg = TrainConfig(**{k: v for k, v in orig["config"].items() if k in names})
        cfg.group, cfg.crash_after_epoch = repro_group, None
        print(f"== re-running {orig['run_id']} as {cfg.run_id}", flush=True)
        new = Trainer(cfg, data).fit(verbose=False)
        mo, mn = orig["metrics"]["test"], new["metrics"]["test"]
        pairs.append({"run_id": orig["run_id"], "repro_run_id": cfg.run_id,
                      "orig_acc": mo["slice_acc"], "repro_acc": mn["slice_acc"],
                      "orig_macro_f1": mo["slice_macro_f1"], "repro_macro_f1": mn["slice_macro_f1"],
                      "delta_acc_pp": (mn["slice_acc"] - mo["slice_acc"]) * 100,
                      "delta_macro_f1_pp": (mn["slice_macro_f1"] - mo["slice_macro_f1"]) * 100,
                      "orig_best_epoch": orig["best_epoch"], "repro_best_epoch": new["best_epoch"]})
        print(f"   acc {mo['slice_acc']:.4f} -> {mn['slice_acc']:.4f}   "
              f"F1 {mo['slice_macro_f1']:.4f} -> {mn['slice_macro_f1']:.4f}", flush=True)
    out = {"draw_seed": a.draw_seed, "n": a.n, "tolerance_pp": 0.5, "pairs": pairs}
    (LOGS / "reproducibility.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {(LOGS / 'reproducibility.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()

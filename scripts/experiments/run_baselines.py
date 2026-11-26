#!/usr/bin/env python3
"""
run_baselines.py - Phase 1 grid of the H2 plan: 5 baselines x 5 outer folds x 3 seeds (75 runs).

Crash-safe: runs marked COMPLETED in outputs/logs/run_registry.csv are skipped, a RUNNING run resumes
from its last_checkpoint.pt. Simply re-run the same command after a crash or reboot.
Each finished run is written to sheet Baselines of outputs/H2_master_results.xlsx.
Deterministic CUDA kernels are on by default, so any run can be re-trained bit-exactly (gate G1).

Examples
  python scripts/experiments/run_baselines.py                                   # full grid
  python scripts/experiments/run_baselines.py --backbones mobilenetv3_large --folds 1 --seeds 0
  python scripts/experiments/run_baselines.py --protocol root                   # PID-root sensitivity folds
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed by deterministic=True runs

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.datasets.h2_data import H2Data  # noqa: E402
from src.engine.trainer import Trainer, TrainConfig, excel_row  # noqa: E402
from src.models.baselines.backbones import BACKBONES  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--protocol", default="main", choices=["main", "root"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--nondeterministic", action="store_true",
                    help="faster cuDNN autotuning; default is deterministic kernels (bit-exact reruns)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    data = H2Data(a.protocol)
    excel = MasterExcelLogger()
    for bb in a.backbones:
        for k in a.folds:
            for s in a.seeds:
                cfg = TrainConfig(backbone=bb, fold=k, seed=s, protocol=a.protocol, group="baselines",
                                  epochs=a.epochs, deterministic=not a.nondeterministic)
                result = Trainer(cfg, data).fit(verbose=not a.quiet)
                excel.upsert("Baselines", [excel_row(result)])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
summarize_baselines.py - aggregate the Phase 1 grid and evaluate gate G1 (plan section 6.1).

Reads   outputs/logs/baselines_4090/<backbone>/main_f<k>_s<seed>/result.json   (75 runs)
        outputs/logs/baselines_4090/reproducibility.json                       (from check_reproducibility.py)
Writes  outputs/logs/baselines_4090/runs_baselines.csv     one row per run (slice + patient metrics)
        outputs/logs/baselines_4090/summary_baselines.csv  per backbone: mean and std over the 5 folds
                                                      (seeds averaged inside each fold first)
        outputs/logs/baselines_4090/g1_gate.json           gate G1 verdict
        outputs/H2_master_results.xlsx                sheet Baselines (75 run rows + 5 summary rows),
                                                      sheet Data_Audit (stage phase1_G1)

Usage:  python scripts/experiments/summarize_baselines.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.baselines.backbones import BACKBONES  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

PHASE1_GROUP = "baselines_4090"     # the whole Phase 1 grid, one GPU (RTX 4090), seeds 0-2
LOGS = ROOT / "outputs" / "logs" / PHASE1_GROUP
LEVEL_METRICS = ["acc", "macro_f1", "bal_acc", "sens_meningioma", "sens_glioma", "sens_pituitary", "auc"]
METRICS = [f"slice_{m}" for m in LEVEL_METRICS] + ["slice_ece", "slice_brier", "slice_aurc"] + \
          [f"patient_{m}" for m in LEVEL_METRICS]
G1_MARGIN_PP = 3.0
REPRO_TOL_PP = 0.5


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(LOGS.glob("*/main_f[1-5]_s[0-2]/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        c = r["config"]
        rows.append({"run_id": r["run_id"], "backbone": c["backbone"], "fold": c["fold"], "seed": c["seed"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "train_minutes": round(r["train_minutes"], 2),
                     "val_slice_macro_f1": r["metrics"]["val"]["slice_macro_f1"],
                     **{f"test_{m}": r["metrics"]["test"][m] for m in METRICS}})
    df = pd.DataFrame(rows)
    df["backbone"] = pd.Categorical(df.backbone, BACKBONES, ordered=True)
    return df.sort_values(["backbone", "fold", "seed"]).reset_index(drop=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = [f"test_{m}" for m in METRICS] + ["best_epoch", "epochs_run", "train_minutes"]
    per_fold = df.groupby(["backbone", "fold"], observed=True)[cols].mean()
    mean = per_fold.groupby("backbone", observed=True).mean()
    std = per_fold.groupby("backbone", observed=True).std(ddof=1)
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[f"{c}_mean"], out[f"{c}_std"] = mean[c], std[c]
    out["n_runs"] = df.groupby("backbone", observed=True).size()
    out["seed_std_slice_macro_f1"] = df.groupby(["backbone", "fold"], observed=True).test_slice_macro_f1.std() \
        .groupby("backbone", observed=True).mean()
    return out.reset_index()


def gate(df: pd.DataFrame, summ: pd.DataFrame) -> dict:
    s = summ.set_index("backbone")
    f1 = {b: float(s.loc[b, "test_slice_macro_f1_mean"]) * 100 for b in s.index}
    gap = f1["resnet50"] - f1["mobilenetv3_large"]
    repro_path = LOGS / "reproducibility.json"
    repro = json.loads(repro_path.read_text(encoding="utf-8")) if repro_path.exists() else None
    max_dev = max(max(abs(x["delta_acc_pp"]), abs(x["delta_macro_f1_pp"])) for x in repro["pairs"]) if repro else None
    g = {
        "n_runs": int(len(df)), "n_runs_ok": bool(len(df) == 75),
        "repro": repro, "repro_max_dev_pp": max_dev,
        "repro_ok": bool(max_dev is not None and max_dev < REPRO_TOL_PP),
        "macro_f1_resnet50_pp": f1["resnet50"], "macro_f1_mobilenetv3_pp": f1["mobilenetv3_large"],
        "gap_resnet_minus_mobilenet_pp": gap, "switch_to_efficientnet_b0": bool(gap > G1_MARGIN_PP),
        "h2_main_backbone": "efficientnet_b0" if gap > G1_MARGIN_PP else "mobilenetv3_large",
    }
    g["passed"] = g["n_runs_ok"] and g["repro_ok"]
    return g


def pm(m, s, digits=4):
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def main():
    df = collect()
    if df.empty:
        raise SystemExit("no finished baseline runs found")
    summ = summarise(df)
    df.to_csv(LOGS / "runs_baselines.csv", index=False)
    summ.to_csv(LOGS / "summary_baselines.csv", index=False)
    g = gate(df, summ)
    (LOGS / "g1_gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")

    xl = MasterExcelLogger()
    run_rows = [{"row_type": "run", "protocol": "main", **{k: (str(v) if k == "backbone" else v)
                                                          for k, v in r.items()}} for r in df.to_dict("records")]
    sum_rows = []
    for r in summ.to_dict("records"):
        row = {"row_type": "summary (mean ± std over 5 folds)", "run_id": f"SUMMARY/{r['backbone']}",
               "backbone": str(r["backbone"]), "protocol": "main", "fold": "1-5", "seed": "0,1,2",
               "best_epoch": pm(r["best_epoch_mean"], r["best_epoch_std"], 1),
               "epochs_run": pm(r["epochs_run_mean"], r["epochs_run_std"], 1),
               "train_minutes": pm(r["train_minutes_mean"], r["train_minutes_std"], 1)}
        row.update({f"test_{m}": pm(r[f"test_{m}_mean"], r[f"test_{m}_std"]) for m in METRICS})
        sum_rows.append(row)
    xl.upsert("Baselines", run_rows + sum_rows, replace=True)
    audit = [
        ("n_runs_completed", g["n_runs"], "75", g["n_runs_ok"], ""),
        ("reproducibility_max_dev_pp", None if g["repro_max_dev_pp"] is None else round(g["repro_max_dev_pp"], 4),
         f"< {REPRO_TOL_PP}", g["repro_ok"],
         "; ".join(f"{x['run_id']}: dAcc {x['delta_acc_pp']:+.3f} pp, dF1 {x['delta_macro_f1_pp']:+.3f} pp"
                   for x in (g["repro"] or {}).get("pairs", []))),
        ("macro_f1_gap_resnet50_minus_mobilenetv3_pp", round(g["gap_resnet_minus_mobilenet_pp"], 3),
         f"<= {G1_MARGIN_PP} keeps MobileNetV3", True,
         f"H2 main backbone: {g['h2_main_backbone']}" + (" (switched)" if g["switch_to_efficientnet_b0"] else "")),
        ("gate_G1", "PASS" if g["passed"] else "FAIL", "PASS", g["passed"], ""),
    ]
    xl.log_audit([{"stage": "phase1_G1", "check": c, "value": v, "expected": e, "passed": bool(p), "note": n}
                  for c, v, e, p, n in audit])

    show = summ.set_index("backbone")
    print("\nTest set, mean ± std over 5 folds (seeds averaged per fold)")
    for b in show.index:
        r = show.loc[b]
        print(f"  {b:20s} slice acc {pm(r.test_slice_acc_mean, r.test_slice_acc_std)}  "
              f"F1 {pm(r.test_slice_macro_f1_mean, r.test_slice_macro_f1_std)}  "
              f"AUC {pm(r.test_slice_auc_mean, r.test_slice_auc_std)}  |  patient acc "
              f"{pm(r.test_patient_acc_mean, r.test_patient_acc_std)}  ({int(r.n_runs)} runs)")
    print(f"\nG1: runs {g['n_runs']}/75, reproducibility max dev {g['repro_max_dev_pp']} pp, "
          f"ResNet-50 minus MobileNetV3 Macro-F1 = {g['gap_resnet_minus_mobilenet_pp']:.2f} pp "
          f"-> H2 backbone {g['h2_main_backbone']}; gate {'PASS' if g['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()

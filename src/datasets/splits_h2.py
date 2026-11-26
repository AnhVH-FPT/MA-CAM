"""
splits_h2.py - inner train / validation / calibration splits (plan section 5.2).

Main protocol (data/processed/inner_splits.csv)
  outer folds = column `fold` of folds_5cv.csv (cvind.mat, patient-wise by PID);
  for every outer test fold k = 1..5 the other 4 folds are split ~70 / 15 / 15 into
  train / val / cal with StratifiedGroupKFold(20 chunks) grouped by PID ROOT
  (PID without its trailing letters, e.g. MR024780B / MR024780E -> MR024780), stratified by class:
  chunks 0-2 -> val, 3-5 -> cal, 6-19 -> train. Fixed seed 0 for every model and training seed.

Sensitivity protocol (data/processed/root_pid_5cv.csv)
  outer folds re-drawn with StratifiedGroupKFold(5) grouped by PID root (no root spans two folds),
  inner split built the same way.

Both files share one schema:
  slice_id, pid, pid_root, label (0..2), class_name, fold, role_f1 .. role_f5  (train / val / cal / test)
root_pid_5cv.csv also keeps the original cvind fold in `fold_cvind`.

Audits (printed + sheet Data_Audit): no PID shared between test and train/val/cal; no PID root
shared between train / val / cal; in the root protocol no root shared with the test fold either.

Run:  python -m src.datasets.splits_h2
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ROOT / "data" / "processed" / "folds_5cv.csv"
INNER = ROOT / "data" / "processed" / "inner_splits.csv"
ROOT_FOLDS = ROOT / "data" / "processed" / "root_pid_5cv.csv"
N_CHUNKS, VAL_CHUNKS, CAL_CHUNKS, SEED = 20, (0, 1, 2), (3, 4, 5), 0
ROLES = ("train", "val", "cal", "test")


def pid_root(pid: pd.Series) -> pd.Series:
    return pid.astype(str).str.replace(r"[A-Za-z]+$", "", regex=True)


def inner_roles(df: pd.DataFrame, outer: pd.Series, k: int) -> np.ndarray:
    role = np.full(len(df), "test", dtype=object)
    pool = np.flatnonzero(outer.values != k)
    sub = df.iloc[pool]
    chunk = np.empty(len(pool), int)
    sgkf = StratifiedGroupKFold(n_splits=N_CHUNKS, shuffle=True, random_state=SEED)
    for c, (_, idx) in enumerate(sgkf.split(sub, sub.label, sub.pid_root)):
        chunk[idx] = c
    role[pool] = np.where(np.isin(chunk, VAL_CHUNKS), "val", np.where(np.isin(chunk, CAL_CHUNKS), "cal", "train"))
    return role


def build(df: pd.DataFrame, outer: pd.Series) -> pd.DataFrame:
    out = df[["slice_id", "pid", "pid_root", "label", "class_name"]].copy()
    out["fold"] = outer.values
    for k in range(1, 6):
        out[f"role_f{k}"] = inner_roles(df, outer, k)
    return out


def audit(sp: pd.DataFrame, name: str, root_disjoint_test: bool) -> list[dict]:
    rows = []
    for k in range(1, 6):
        r = sp[f"role_f{k}"]
        pids = {x: set(sp.pid[r == x]) for x in ROLES}
        roots = {x: set(sp.pid_root[r == x]) for x in ROLES}
        test_pid_leak = sum(len(pids["test"] & pids[x]) for x in ("train", "val", "cal"))
        inner_root_leak = len(roots["train"] & roots["val"]) + len(roots["train"] & roots["cal"]) + \
            len(roots["val"] & roots["cal"])
        test_root_leak = sum(len(roots["test"] & roots[x]) for x in ("train", "val", "cal"))
        counts = {x: int((r == x).sum()) for x in ROLES}
        pool = counts["train"] + counts["val"] + counts["cal"]
        frac = "/".join(f"{counts[x] / pool:.3f}" for x in ("train", "val", "cal"))
        cls = " | ".join(f"{x}:" + "/".join(map(str, np.bincount(sp.label[r == x], minlength=3))) for x in ROLES)
        rows += [
            {"stage": f"splits_{name}", "check": f"f{k}_test_pid_leak", "value": test_pid_leak, "expected": "0",
             "passed": test_pid_leak == 0, "note": ""},
            {"stage": f"splits_{name}", "check": f"f{k}_inner_root_leak", "value": inner_root_leak, "expected": "0",
             "passed": inner_root_leak == 0, "note": "train/val/cal share no PID root"},
            {"stage": f"splits_{name}", "check": f"f{k}_test_root_overlap", "value": test_root_leak,
             "expected": "0" if root_disjoint_test else "info (known cvind leakage)",
             "passed": (test_root_leak == 0) if root_disjoint_test else True, "note": ""},
            {"stage": f"splits_{name}", "check": f"f{k}_sizes_train_val_cal_test",
             "value": "/".join(str(counts[x]) for x in ROLES), "expected": "~70/15/15 of pool",
             "passed": abs(counts["val"] / pool - 0.15) < 0.04 and abs(counts["cal"] / pool - 0.15) < 0.04,
             "note": f"fractions {frac}; classes M/G/P {cls}"},
        ]
    return rows


def main():
    from src.utils.excel_logger import MasterExcelLogger

    df = pd.read_csv(FOLDS, dtype={"pid": str})
    df["label"] = df["label"] - 1
    df["pid_root"] = pid_root(df.pid)
    assert df.groupby("pid_root").label.nunique().max() == 1, "a PID root mixes classes"

    main_sp = build(df, df.fold)
    main_sp.to_csv(INNER, index=False)

    outer = pd.Series(0, index=df.index)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(sgkf.split(df, df.label, df.pid_root), start=1):
        outer.iloc[idx] = k
    root_sp = build(df, outer)
    root_sp.insert(root_sp.columns.get_loc("fold") + 1, "fold_cvind", df.fold.values)
    root_sp.to_csv(ROOT_FOLDS, index=False)

    roots_across = int((df.groupby("pid_root").fold.nunique() > 1).sum())
    rows = [{"stage": "splits_main", "check": "pid_roots_spanning_cvind_folds", "value": roots_across,
             "expected": "info (16 known)", "passed": True,
             "note": f"{df.pid_root.nunique()} roots for {df.pid.nunique()} PIDs"}]
    rows += audit(main_sp, "main", root_disjoint_test=False)
    rows += audit(root_sp, "root", root_disjoint_test=True)
    for r in rows:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['stage']}.{r['check']}: {r['value']}  {r['note']}")
    MasterExcelLogger().log_audit(rows)
    if not all(r["passed"] for r in rows):
        raise SystemExit("splits_h2: audit FAILED (see Data_Audit)")
    print(f"wrote {INNER.relative_to(ROOT)} and {ROOT_FOLDS.relative_to(ROOT)}; audit written to Data_Audit")


if __name__ == "__main__":
    main()

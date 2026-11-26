#!/usr/bin/env python3
"""
summarize_phase2a.py - collect Phase 2A (run_phase2a.py) and write the results workbook and figure.

Reads   outputs/logs/{baselines_4090,h2_grid,rrr_grid,h2,rrr}/<backbone>/<tag>/{result.json,preds.npz}
        outputs/logs/{h2_grid,rrr_grid}/selection.json
Writes  outputs/H2_master_results.xlsx
          Baselines_4090  40 runs (MobileNetV3-Large seeds 0-4, EfficientNet-B0 seeds 0-2) + summary rows
          Grid_Search     20 H2 configurations (lambda = 0 shared by the four radii) + RRR sweep, selection
          H2_Main         45 runs (H2 MobileNetV3-Large, H2 EfficientNet-B0, RRR MobileNetV3-Large),
                          summary rows, and the 5-member deep ensemble of the MobileNetV3-Large baseline
          Stats_Tests     paired comparisons on the same 4090 (15 fold x seed pairs), Wilcoxon signed-rank
        outputs/logs/h2/summary_phase2a.csv   one row per model (mean +- std over 5 folds, seeds averaged)
        outputs/logs/h2/stats_phase2a.csv     the paired tests (same rows as Stats_Tests)
        (the grid figure is drawn by scripts/reporting/make_phase2a_figures.py, fig1_grid_search)
Usage:  python scripts/experiments/summarize_phase2a.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from src.utils.excel_logger import MasterExcelLogger  # noqa: E402
from src.utils.metrics import evaluate, softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
METRICS = ["slice_acc", "slice_macro_f1", "slice_bal_acc", "slice_auc", "slice_ece", "slice_brier", "slice_aurc",
           "slice_sens_meningioma", "slice_sens_glioma", "slice_sens_pituitary", "patient_acc",
           "patient_macro_f1", "patient_bal_acc", "patient_auc", "xai_iou", "xai_dice", "xai_pg", "xai_ebpg"]
MODELS = [("Baseline MobileNetV3-Large", "baselines_4090", "mobilenetv3_large"),
          ("Baseline EfficientNet-B0", "baselines_4090", "efficientnet_b0"),
          ("H2 MobileNetV3-Large", "h2", "mobilenetv3_large"),
          ("H2 EfficientNet-B0", "h2", "efficientnet_b0"),
          ("RRR MobileNetV3-Large", "rrr", "mobilenetv3_large")]


def load_runs(group: str, pattern: str = "main_f[1-5]_s[0-9]") -> pd.DataFrame:
    rows = []
    for p in sorted((LOGS / group).glob(f"*/{pattern}/result.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        c = r["config"]
        rows.append({"run_id": r["run_id"], "group": group, "backbone": c["backbone"], "fold": c["fold"],
                     "seed": c["seed"], "method": c.get("method", "ce"), "lam": c.get("lam", 0.0),
                     "radius": c.get("radius", 0), "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     "train_minutes": r["train_minutes"], "val_slice_macro_f1": r["metrics"]["val"]["slice_macro_f1"],
                     **{f"val_{m}": r["metrics"]["val"].get(m) for m in ("xai_iou", "xai_dice", "xai_pg", "xai_ebpg")},
                     **{f"test_{m}": r["metrics"]["test"].get(m) for m in METRICS}})
    return pd.DataFrame(rows)


def mean_std(df: pd.DataFrame, cols) -> dict:
    pf = df.groupby("fold")[cols].mean()
    return {**{f"{c}_mean": pf[c].mean() for c in cols}, **{f"{c}_std": pf[c].std(ddof=1) for c in cols}}


def pm(m, s, d=4):
    return f"{m:.{d}f} ± {s:.{d}f}"


def ensemble(df: pd.DataFrame) -> dict:
    """Deep ensemble: mean softmax of the 5 seeds per fold, evaluated per fold, mean +- std over folds."""
    per_fold = []
    for k, g in df.groupby("fold"):
        zs = [np.load(LOGS / "baselines_4090" / "mobilenetv3_large" / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
              for s in sorted(g.seed)]
        p = np.mean([softmax(z["test_logits"]) for z in zs], axis=0)
        z0 = zs[0]
        assert all((z["test_slice_id"] == z0["test_slice_id"]).all() for z in zs)
        per_fold.append(evaluate(np.log(np.clip(p, 1e-12, 1)), z0["test_y"], z0["test_pid"]))
    pf = pd.DataFrame(per_fold)
    cols = [m for m in METRICS if m in pf]
    return {"n_members": int(df.groupby("fold").seed.nunique().min()),
            **{f"test_{c}_mean": pf[c].mean() for c in cols}, **{f"test_{c}_std": pf[c].std(ddof=1) for c in cols}}


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
    m = a.merge(b, on=["fold", "seed"], suffixes=("_a", "_b"))
    d = (m[f"{metric}_a"] - m[f"{metric}_b"]).values
    stat, p = wilcoxon(d) if np.any(d != 0) else (np.nan, 1.0)
    return {"n_pairs": len(d), "statistic": float(stat), "p_value": float(p), "effect": float(d.mean())}


def pooled_preds(group: str, bb: str, seed: int) -> pd.DataFrame:
    """Test predictions of one model and seed, pooled over the 5 folds (every slice exactly once)."""
    rows = []
    for k in range(1, 6):
        z = np.load(LOGS / group / bb / f"main_f{k}_s{seed}" / "preds.npz", allow_pickle=True)
        p = softmax(z["test_logits"])
        rows.append(pd.DataFrame({"slice_id": z["test_slice_id"], "pid": z["test_pid"], "y": z["test_y"],
                                  **{f"p{c}": p[:, c] for c in range(p.shape[1])}}))
    return pd.concat(rows).sort_values("slice_id").reset_index(drop=True)


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Exact (binomial) McNemar test on the pooled test slices of two models (same slices, same order)."""
    from scipy.stats import binomtest
    assert (a.slice_id.values == b.slice_id.values).all()
    pc = [f"p{c}" for c in range(3)]
    ca = a[pc].values.argmax(1) == a.y.values
    cb = b[pc].values.argmax(1) == b.y.values
    n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())      # a wrong & b right, a right & b wrong
    p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"n_a_right_b_wrong": n10, "n_a_wrong_b_right": n01, "p_value": float(p),
            "effect": (n10 - n01) / len(a)}


def patient_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                      return_boots: bool = False) -> dict:
    """95 % CI of the difference a - b (slice Macro-F1, patient accuracy, patient Macro-F1) by resampling
    PATIENTS with replacement (plan section 8.5). return_boots=True also returns the bootstrap differences
    (dict name -> array [n_boot]) for one-sided tests such as non-inferiority."""
    from sklearn.metrics import f1_score
    pc = [f"p{c}" for c in range(3)]
    pids = np.array(sorted(a.pid.unique()))
    ia = {p: np.flatnonzero(a.pid.values == p) for p in pids}
    pa, pb = a.groupby("pid")[pc].mean().loc[pids].values, b.groupby("pid")[pc].mean().loc[pids].values
    py = a.groupby("pid").y.first().loc[pids].values
    sa, sb, sy = a[pc].values.argmax(1), b[pc].values.argmax(1), a.y.values
    rng = np.random.default_rng(seed)

    def stats(sel):
        rows = np.concatenate([ia[p] for p in pids[sel]])
        return np.array([f1_score(sy[rows], sa[rows], average="macro") - f1_score(sy[rows], sb[rows], average="macro"),
                         (pa[sel].argmax(1) == py[sel]).mean() - (pb[sel].argmax(1) == py[sel]).mean(),
                         f1_score(py[sel], pa[sel].argmax(1), average="macro")
                         - f1_score(py[sel], pb[sel].argmax(1), average="macro")])
    point = stats(np.arange(len(pids)))
    boots = np.array([stats(rng.integers(0, len(pids), len(pids))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["slice_macro_f1", "patient_acc", "patient_macro_f1"]
    out = {n: (float(point[i]), float(lo[i]), float(hi[i])) for i, n in enumerate(names)}
    return (out, {n: boots[:, i] for i, n in enumerate(names)}) if return_boots else out


def main():
    xl = MasterExcelLogger()
    show = [c for c in METRICS]

    # ---------------- Grid_Search
    sel = json.loads((LOGS / "h2_grid" / "selection.json").read_text(encoding="utf-8"))
    rrr_p = LOGS / "rrr_grid" / "selection.json"
    rrr = json.loads(rrr_p.read_text(encoding="utf-8")) if rrr_p.exists() else None
    ref = sel["lambda0_val_f1"]
    g_rows = []
    for r in sel["rows"]:
        chosen = r["lam"] == sel["lam_star"] and r["radius"] == sel["r_star"]
        g_rows.append({"run_id": f"{r['run_id']}@r{r['radius']}" if r.get("shared_lambda0_run") else r["run_id"],
                       "method": "h2", "backbone": "mobilenetv3_large", "fold": 1, "seed": 0, "lambda": r["lam"],
                       "radius_px": r["radius"], "best_epoch": r["best_epoch"], "val_slice_macro_f1": r["val_f1"],
                       "delta_f1_vs_lambda0_pp": (r["val_f1"] - ref) * 100, "val_iou": r["val_iou"],
                       "val_dice": r["val_dice"], "val_pointing_game": r["val_pg"], "val_ebpg": r["val_ebpg"],
                       "eligible": (r["val_f1"] - ref) * 100 >= -1.0 - 1e-9, "selected": chosen,
                       "note": "lambda = 0: one run, independent of r" if r.get("shared_lambda0_run") else ""})
    for r in (rrr or {}).get("rows", []):
        g_rows.append({"run_id": r["run_id"], "method": "rrr", "backbone": "mobilenetv3_large", "fold": 1, "seed": 0,
                       "lambda": r["lam"], "radius_px": r["radius"], "best_epoch": r["best_epoch"],
                       "val_slice_macro_f1": r["val_f1"], "delta_f1_vs_lambda0_pp": (r["val_f1"] - ref) * 100,
                       "val_iou": r["val_iou"], "val_dice": r["val_dice"], "val_pointing_game": r["val_pg"],
                       "val_ebpg": r["val_ebpg"], "eligible": (r["val_f1"] - ref) * 100 >= -1.0 - 1e-9,
                       "selected": r["lam"] == rrr["lam_star"], "note": "RRR weight sweep at r*"})
    xl.upsert("Grid_Search", g_rows)

    # ---------------- runs
    base = load_runs("baselines_4090")
    h2 = load_runs("h2")
    rr = load_runs("rrr")
    xl.upsert("Baselines_4090", [{**{k: v for k, v in r.items() if k not in ("group", "lam", "radius")},
                                  "protocol": "main"} for r in base.to_dict("records")])
    xl.upsert("H2_Main", [{**{k: v for k, v in r.items() if k not in ("group",)}, "lambda": r["lam"],
                           "radius_px": r["radius"], "protocol": "main"} for r in pd.concat([h2, rr]).to_dict("records")])

    # ---------------- summaries (seeds 0-2 for every model, so all rows are comparable)
    cols = [f"test_{m}" for m in show]
    summary, sum_rows = [], []
    for name, grp, bb in MODELS:
        df = {"baselines_4090": base, "h2": h2, "rrr": rr}[grp]
        df = df[(df.backbone == bb) & (df.seed <= 2)] if len(df) else df
        if df.empty:
            continue
        s = {"model": name, "n_runs": len(df), "train_minutes_mean": df.train_minutes.mean(),
             "best_epoch_mean": df.best_epoch.mean(), **mean_std(df, cols)}
        summary.append(s)
        sum_rows.append({"run_id": f"SUMMARY/{name}", "backbone": bb, "protocol": "main", "fold": "1-5",
                         "seed": "0,1,2", "method": {"baselines_4090": "ce"}.get(grp, grp),
                         **{c: pm(s[f"{c}_mean"], s[f"{c}_std"]) for c in cols}})
    mb = base[base.backbone == "mobilenetv3_large"] if len(base) else base
    if len(mb) and mb.groupby("fold").seed.nunique().min() >= 5:
        e = ensemble(mb)
        summary.append({"model": "Deep ensemble 5 × MobileNetV3-Large", "n_runs": len(mb),
                        **{k: v for k, v in e.items() if k != "n_members"}})
        sum_rows.append({"run_id": "SUMMARY/Deep ensemble 5x MobileNetV3-Large", "backbone": "mobilenetv3_large",
                         "protocol": "main", "fold": "1-5", "seed": "0-4", "method": "ensemble",
                         **{c: pm(e[f"{c}_mean"], e[f"{c}_std"]) for c in cols if f"{c}_mean" in e}})
    xl.upsert("H2_Main", sum_rows)
    out = pd.DataFrame(summary)
    (LOGS / "h2").mkdir(parents=True, exist_ok=True)
    out.to_csv(LOGS / "h2" / "summary_phase2a.csv", index=False)

    # ---------------- paired tests on the same GPU (fold x seed 0-2)
    stats = []
    pairs = [("H2 MobileNetV3-Large vs baseline", h2, "mobilenetv3_large", base, "mobilenetv3_large"),
             ("H2 EfficientNet-B0 vs baseline", h2, "efficientnet_b0", base, "efficientnet_b0"),
             ("H2 MobileNetV3-Large vs RRR", h2, "mobilenetv3_large", rr, "mobilenetv3_large"),
             ("RRR MobileNetV3-Large vs baseline", rr, "mobilenetv3_large", base, "mobilenetv3_large")]
    for label, a, ba, b, bb in pairs:
        if a.empty or b.empty:
            continue
        aa, bb_ = a[(a.backbone == ba) & (a.seed <= 2)], b[(b.backbone == bb) & (b.seed <= 2)]
        for m in ("test_slice_macro_f1", "test_slice_acc", "test_xai_iou", "test_xai_dice", "test_xai_pg",
                  "test_xai_ebpg", "test_slice_ece"):
            r = paired(aa, bb_, m)
            stats.append({"comparison": label, "metric": m, "test": "Wilcoxon signed-rank (paired fold x seed)",
                          **r, "note": "same RTX 4090; effect = mean difference a - b"})
    if stats:
        # Holm-Bonferroni over the whole family of comparisons x metrics
        order = np.argsort([s["p_value"] for s in stats])
        n, run = len(stats), 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (n - rank) * stats[i]["p_value"]))
            stats[i]["p_holm"] = run
        xl.upsert("Stats_Tests", stats)
        pd.DataFrame(stats).to_csv(LOGS / "h2" / "stats_phase2a.csv", index=False)

    # ---------------- McNemar (pooled test slices) and patient bootstrap CI, per seed
    extra = []
    groups = {"baseline": "baselines_4090", "h2": "h2", "rrr": "rrr"}
    for label, ga, ba, gb, bb2 in [("H2 MobileNetV3-Large vs baseline", "h2", "mobilenetv3_large", "baseline",
                                    "mobilenetv3_large"),
                                   ("H2 EfficientNet-B0 vs baseline", "h2", "efficientnet_b0", "baseline",
                                    "efficientnet_b0"),
                                   ("H2 MobileNetV3-Large vs RRR", "h2", "mobilenetv3_large", "rrr", "mobilenetv3_large"),
                                   ("RRR MobileNetV3-Large vs baseline", "rrr", "mobilenetv3_large", "baseline",
                                    "mobilenetv3_large")]:
        for s in (0, 1, 2):
            A, B = pooled_preds(groups[ga], ba, s), pooled_preds(groups[gb], bb2, s)
            mc = mcnemar(A, B)
            extra.append({"comparison": label, "metric": f"slice correctness (seed {s})",
                          "test": "McNemar exact, pooled test slices", "n_pairs": len(A), "statistic": np.nan,
                          "p_value": mc["p_value"], "effect": mc["effect"],
                          "note": f"a right / b wrong = {mc['n_a_right_b_wrong']}, a wrong / b right = "
                                  f"{mc['n_a_wrong_b_right']}"})
            bs = patient_bootstrap(A, B, seed=s)
            for m, (pt, lo, hi) in bs.items():
                extra.append({"comparison": label, "metric": f"{m} (seed {s})",
                              "test": "patient bootstrap 2000x, 95 % CI of a - b", "n_pairs": A.pid.nunique(),
                              "statistic": np.nan, "p_value": np.nan, "effect": pt, "ci_low": lo, "ci_high": hi,
                              "note": "CI excludes 0" if lo > 0 or hi < 0 else "CI includes 0"})
    xl.upsert("Stats_Tests", extra)
    pd.DataFrame(extra).to_csv(LOGS / "h2" / "stats_phase2a_mcnemar_bootstrap.csv", index=False)

    print("\nPhase 2A test results, mean ± std over 5 folds (seeds averaged per fold), %")
    for s in summary:
        print(f"  {s['model']:38s} F1 {s['test_slice_macro_f1_mean']*100:6.2f} ± {s['test_slice_macro_f1_std']*100:4.2f}"
              f"  acc {s['test_slice_acc_mean']*100:6.2f}  IoU {s.get('test_xai_iou_mean', np.nan)*100:6.2f}"
              f"  PG {s.get('test_xai_pg_mean', np.nan)*100:6.2f}  EBPG {s.get('test_xai_ebpg_mean', np.nan)*100:6.2f}")
    for st in stats:
        print(f"  {st['comparison']:36s} {st['metric']:22s} diff {st['effect']*100:+7.2f} pp  p = {st['p_value']:.4g}")


if __name__ == "__main__":
    main()

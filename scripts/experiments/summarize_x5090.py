#!/usr/bin/env python3
"""
summarize_x5090.py - summary and the PRE-DECLARED tests of amendment 02c (reports/02c_extension_5090_amendment.docx)
for the RTX 5090 extension grid (run_x5090.py) and its inference-only evaluation (run_x5090_eval.py).
Every comparison is paired by (fold, seed) inside the RTX 5090 runs; nothing is mixed with RTX 4090 numbers.

  E1  MA-CAM vs Baseline, MobileNetV3-L, seeds 0-9 (50 pairs): Wilcoxon on CAM PG and IoU@k (Holm over 2);
      non-inferiority of slice Macro-F1 (delta 2 pp): one-sided 95 % t lower bound over the 10 seed means of the
      5-fold average difference; McNemar per seed on pooled test slices (Holm over 10); patient accuracy (descr.)
  E2  mask budget 10 / 25 / 50 % (seeds 0-4, 25 pairs): retention of the PG gain
      (mean PG_f - mean PG_0) / (mean PG_100 - mean PG_0), PG_0 = Baseline, PG_100 = MA-CAM (E1 seeds 0-4),
      pair bootstrap 95 % CI; Wilcoxon of each fraction vs Baseline and vs 100 % (Holm over 6)
  E3  multi-task (seg) vs MA-CAM and vs Baseline on CAM PG (Wilcoxon, Holm over 2; primary MA-CAM > seg);
      non-inferiority of MA-CAM vs seg on slice Macro-F1 (delta 2 pp, 5 seed means, t bound)
  E4  ResNet-50 MA-CAM vs Baseline: Wilcoxon on CAM PG (and IoU@k, Holm over 2); non-inferiority as E1
  E5  descriptive means of the inference-only metrics
Output: outputs/logs/x5090/{x5090_runs.csv, x5090_summary.csv, x5090_tests.csv, x5090_mask_curve.csv}
        + rows in sheet Stats_Tests (comparison prefix "RTX 5090").
Usage:  python scripts/experiments/summarize_x5090.py [--no-excel]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.summarize_phase2a import mcnemar  # noqa: E402
from scripts.experiments.summarize_phase3 import holm  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "x5090"
EVAL = LOGS / "x5090_eval"
MB, RN = "mobilenetv3_large", "resnet50"
DELTA = 0.02
CONFIG = {  # label: (group, backbone, variant)
    "Baseline (MobileNetV3-L)": ("x5090_baseline", MB, ""),
    "MA-CAM (MobileNetV3-L)": ("x5090_macam", MB, ""),
    "MA-CAM, 1 % masks": ("x5090_mask", MB, "m01"),
    "MA-CAM, 5 % masks": ("x5090_mask", MB, "m05"),
    "MA-CAM, 10 % masks": ("x5090_mask", MB, "m10"),
    "MA-CAM, 25 % masks": ("x5090_mask", MB, "m25"),
    "MA-CAM, 50 % masks": ("x5090_mask", MB, "m50"),
    "MA-CAM, box masks (100 %)": ("x5090_box", MB, "b100"),
    "MA-CAM, box masks (25 %)": ("x5090_box", MB, "b25"),
    "MA-CAM, shifted masks (control)": ("x5090_shift", MB, ""),
    "Multi-task segmentation (MobileNetV3-L)": ("x5090_seg", MB, ""),
    "Baseline (ResNet-50)": ("x5090_baseline", RN, ""),
    "MA-CAM (ResNet-50)": ("x5090_macam", RN, ""),
    "Baseline (MobileNetV3-L), 512 px": ("x5090s512_baseline", MB, ""),
    "MA-CAM (MobileNetV3-L), 512 px": ("x5090s512_macam", MB, ""),
    "Baseline (ResNet-50), 512 px": ("x5090s512_baseline", RN, ""),
    "MA-CAM (ResNet-50), 512 px": ("x5090s512_macam", RN, ""),
}
TEST_KEYS = ["slice_acc", "slice_macro_f1", "patient_acc", "patient_macro_f1", "slice_ece", "slice_auc",
             "xai_iou", "xai_pg", "xai_ebpg", "seg_dice"]


def load_runs():
    rows = []
    for lab, (g, bb, var) in CONFIG.items():
        for p in sorted((LOGS / g / bb).glob("main_f*_s*/result.json")):
            tag = p.parent.name
            parts = tag.split("_")
            if (parts[3] if len(parts) > 3 else "") != var:
                continue
            r = json.loads(p.read_text(encoding="utf-8"))
            m = r["metrics"]["test"]
            row = {"config": lab, "group": g, "backbone": bb, "variant": var, "tag": tag,
                   "fold": r["config"]["fold"], "seed": r["config"]["seed"], "train_minutes": r["train_minutes"],
                   "best_epoch": r["best_epoch"], **{k: m.get(k, np.nan) for k in TEST_KEYS}}
            ev = EVAL / g / bb / tag / "summary.json"
            if ev.exists():
                e = json.loads(ev.read_text(encoding="utf-8"))
                row.update({k: v for k, v in e.items() if k.startswith(("test_", "ext_", "box_"))})
            rows.append(row)
    return pd.DataFrame(rows)


def pairs(R, a, b, metric, seeds=None):
    A = R[R.config == a].set_index(["fold", "seed"])[metric]
    B = R[R.config == b].set_index(["fold", "seed"])[metric]
    idx = A.index.intersection(B.index)
    if seeds is not None:
        idx = idx[idx.get_level_values("seed").isin(seeds)]
    return A.loc[idx], B.loc[idx]


def holm_nan(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = holm(p[ok])
    return out


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(bs, [2.5, 97.5])


def wil(R, fam, a, b, metric, seeds=None):
    x, y = pairs(R, a, b, metric, seeds)
    d = (x - y).dropna().values
    if len(d) < 2:
        return {"family": fam, "comparison": f"RTX 5090: {a} vs {b}", "metric": f"test {metric}", "n_pairs": len(d),
                "effect": np.nan, "p_value": np.nan, "note": "not available yet"}
    lo, hi = boot_ci(d)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"family": fam, "comparison": f"RTX 5090: {a} vs {b}", "metric": f"test {metric}",
            "test": "Wilcoxon signed-rank (two-sided), pairs (fold, seed)", "n_pairs": len(d),
            "effect": float(d.mean()), "ci_low": lo, "ci_high": hi, "p_value": float(p)}


def noninf(R, fam, a, b, seeds):
    x, y = pairs(R, a, b, "slice_macro_f1", seeds)
    full = (x - y).groupby(level="seed").count() == 5
    d = (x - y).groupby(level="seed").mean()[full].values      # 5-fold average per complete seed
    n = len(d)
    if n < 2:
        return {"family": fam, "comparison": f"RTX 5090 non-inferiority: {a} vs {b}", "n_pairs": n,
                "metric": "slice_macro_f1", "effect": np.nan, "p_value": np.nan, "note": "not available yet"}
    lo = d.mean() - tdist.ppf(0.95, n - 1) * d.std(ddof=1) / np.sqrt(n)
    tstat = (d.mean() + DELTA) / (d.std(ddof=1) / np.sqrt(n))
    return {"family": fam, "comparison": f"RTX 5090 non-inferiority: {a} vs {b}",
            "metric": f"slice_macro_f1 (delta {100 * DELTA:.0f} pp)",
            "test": f"one-sided t over {n} seed means (5-fold average), 95 % lower bound", "n_pairs": n,
            "effect": float(d.mean()), "ci_low": float(lo), "p_value": float(tdist.sf(tstat, n - 1)),
            "decision": "non-inferior" if lo > -DELTA else "not shown"}


def pooled(g, bb, var, s):
    rows = []
    for k in range(1, 6):
        tag = f"main_f{k}_s{s}" + (f"_{var}" if var else "")
        z = np.load(LOGS / g / bb / tag / "preds.npz", allow_pickle=True)
        p = softmax(z["test_logits"])
        rows.append(pd.DataFrame({"slice_id": z["test_slice_id"], "pid": z["test_pid"], "y": z["test_y"],
                                  **{f"p{c}": p[:, c] for c in range(3)}}))
    return pd.concat(rows).sort_values("slice_id").reset_index(drop=True)


def mcnemar_rows(fam, a, b, seeds):
    out = []
    for s in seeds:
        if not all((LOGS / CONFIG[c][0] / CONFIG[c][1] / (f"main_f{k}_s{s}" + (f"_{CONFIG[c][2]}" if CONFIG[c][2] else ""))
                    / "preds.npz").exists() for c in (a, b) for k in range(1, 6)):
            continue                                     # seed not finished (interim summary)
        mc = mcnemar(pooled(*CONFIG[a], s), pooled(*CONFIG[b], s))
        out.append({"family": fam, "comparison": f"RTX 5090: {a} vs {b}", "metric": f"slice correctness (seed {s})",
                    "test": "McNemar exact, pooled test slices", "n_pairs": 3064,
                    "effect": mc["effect"], "p_value": mc["p_value"],
                    "note": f"only a right: {mc['n_a_right_b_wrong']}; only b right: {mc['n_a_wrong_b_right']}"})
    return out


def retention_table(R):
    """Share of the MA-CAM PG / IoU gain kept by every variant: (mean v - mean Baseline) / (mean MA-CAM - mean
    Baseline) over the (fold, seed 0-4) pairs present for all three; pair-bootstrap 95 % CI (10 000)."""
    base = R[(R.config == "Baseline (MobileNetV3-L)") & (R.seed < 5)].set_index(["fold", "seed"])
    full = R[(R.config == "MA-CAM (MobileNetV3-L)") & (R.seed < 5)].set_index(["fold", "seed"])
    rows = []
    for lab in [c for c in CONFIG if c.startswith("MA-CAM,")] + ["Multi-task segmentation (MobileNetV3-L)"]:
        V = R[(R.config == lab) & (R.seed < 5)].set_index(["fold", "seed"])
        ii = base.index.intersection(full.index).intersection(V.index)
        if not len(ii):
            continue
        row = {"config": lab, "n_pairs": len(ii)}
        for m in ("xai_pg", "xai_iou"):
            num, den = V.loc[ii, m].values - base.loc[ii, m].values, full.loc[ii, m].values - base.loc[ii, m].values
            bi = np.random.default_rng(0).integers(0, len(ii), (10000, len(ii)))
            r = num[bi].mean(1) / den[bi].mean(1)
            row.update({f"{m}_retention": num.mean() / den.mean(), f"{m}_ci_low": np.percentile(r, 2.5),
                        f"{m}_ci_high": np.percentile(r, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)


def mask_curve(R):
    seeds = range(5)
    base = R[(R.config == "Baseline (MobileNetV3-L)") & R.seed.isin(seeds)].set_index(["fold", "seed"])
    full = R[(R.config == "MA-CAM (MobileNetV3-L)") & R.seed.isin(seeds)].set_index(["fold", "seed"])
    rows, idx = [], base.index.intersection(full.index)
    for frac, lab in ((0, None), (1, "MA-CAM, 1 % masks"), (5, "MA-CAM, 5 % masks"), (10, "MA-CAM, 10 % masks"), (25, "MA-CAM, 25 % masks"), (50, "MA-CAM, 50 % masks"),
                      (100, None)):
        F = base if frac == 0 else full if frac == 100 else R[R.config == lab].set_index(["fold", "seed"])
        if F.empty:
            continue
        ii = idx.intersection(F.index)
        row = {"mask_fraction_pct": frac, "n_runs": len(ii)}
        for m in ("xai_pg", "xai_iou", "xai_ebpg", "slice_macro_f1", "patient_acc", "slice_ece",
                  "test_gradcampp_pg", "test_ig_pg", "ext_acc", "box_cam_pg"):
            if m in F:
                v = F.loc[ii, m]
                row.update({f"{m}_mean": v.mean(), f"{m}_std": v.std()})
        if len(ii):
            num = F.loc[ii, "xai_pg"].values - base.loc[ii, "xai_pg"].values
            den = full.loc[ii, "xai_pg"].values - base.loc[ii, "xai_pg"].values
            rng = np.random.default_rng(0)
            bi = rng.integers(0, len(ii), (10000, len(ii)))
            ratio = num[bi].mean(1) / den[bi].mean(1)
            row.update({"pg_gain_retention": num.mean() / den.mean(),
                        "retention_ci_low": np.percentile(ratio, 2.5), "retention_ci_high": np.percentile(ratio, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-excel", action="store_true")
    a = ap.parse_args()
    R = load_runs()
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "x5090_runs.csv", index=False)
    num = [c for c in R.columns if c not in ("config", "group", "backbone", "variant", "tag", "fold", "seed")]
    S = R.groupby("config", sort=False)[num].agg(["mean", "std"])
    S.columns = [f"{m}_{s}" for m, s in S.columns]
    S.insert(0, "n_runs", R.groupby("config", sort=False).size())
    S.reset_index().to_csv(OUT / "x5090_summary.csv", index=False)

    B, M = "Baseline (MobileNetV3-L)", "MA-CAM (MobileNetV3-L)"
    T = []
    e1 = [wil(R, "E1", M, B, "xai_pg"), wil(R, "E1", M, B, "xai_iou")]
    for r, p in zip(e1, holm_nan([r["p_value"] for r in e1])):
        r["p_holm"] = p
    T += e1 + [noninf(R, "E1", M, B, range(10))]
    T.append({**wil(R, "E1", M, B, "patient_acc"), "note": "descriptive"})
    T.append({**wil(R, "E1", M, B, "slice_macro_f1"), "note": "descriptive"})
    T.append({**wil(R, "E1", M, B, "slice_ece"), "note": "descriptive"})
    mc = mcnemar_rows("E1", M, B, range(10))
    for r, p in zip(mc, holm_nan([r["p_value"] for r in mc]) if mc else []):
        r["p_holm"] = p
    T += mc
    e2 = []
    for f in (10, 25, 50):
        lab = f"MA-CAM, {f} % masks"
        e2 += [wil(R, "E2", lab, B, "xai_pg", range(5)), wil(R, "E2", lab, M, "xai_pg", range(5))]
    for r, p in zip(e2, holm_nan([r["p_value"] for r in e2])):
        r["p_holm"] = p
    T += e2
    SEG = "Multi-task segmentation (MobileNetV3-L)"
    e3 = [wil(R, "E3", M, SEG, "xai_pg", range(5)), wil(R, "E3", SEG, B, "xai_pg", range(5))]
    for r, p in zip(e3, holm_nan([r["p_value"] for r in e3])):
        r["p_holm"] = p
    T += e3 + [noninf(R, "E3", M, SEG, range(5))]
    T += [{**wil(R, "E3", M, SEG, m, range(5)), "note": "descriptive"} for m in ("slice_macro_f1", "slice_ece", "xai_iou")]
    BR, MR = "Baseline (ResNet-50)", "MA-CAM (ResNet-50)"
    e4 = [wil(R, "E4", MR, BR, "xai_pg"), wil(R, "E4", MR, BR, "xai_iou")]
    for r, p in zip(e4, holm_nan([r["p_value"] for r in e4])):
        r["p_holm"] = p
    T += e4 + [noninf(R, "E4", MR, BR, range(5))]
    T += [{**wil(R, "E4", MR, BR, m), "note": "descriptive"} for m in ("slice_macro_f1", "slice_ece")]
    for x, y in ((M, B), (MR, BR), (M, SEG)):              # E5: descriptive
        for m in ("test_gradcampp_pg", "test_ig_pg", "ext_acc", "ext_macro_f1", "ext_ece", "box_cam_pg",
                  "box_gradcampp_pg"):
            if m in R and R[R.config == x][m].notna().any():
                T.append({**wil(R, "E5", x, y, m, range(5)), "note": "descriptive (E5)"})
    # ---- amendment 02d
    BOX, BOX25, SHIFT = "MA-CAM, box masks (100 %)", "MA-CAM, box masks (25 %)", "MA-CAM, shifted masks (control)"
    e6 = [wil(R, "E6", BOX, M, "xai_pg", range(5)), wil(R, "E6", BOX25, "MA-CAM, 25 % masks", "xai_pg", range(5))]
    for r, p in zip(e6, holm_nan([r["p_value"] for r in e6])):
        r["p_holm"] = p
    T += e6 + [noninf(R, "E6", BOX, B, range(5))]
    T += [{**wil(R, "E6", x, B, "slice_macro_f1", range(5)), "note": "descriptive"} for x in (BOX, BOX25)]
    e7 = [wil(R, "E7", M, SHIFT, "xai_pg", range(5)), wil(R, "E7", SHIFT, B, "xai_pg", range(5))]
    for r, p in zip(e7, holm_nan([r["p_value"] for r in e7])):
        r["p_holm"] = p
    T += e7 + [{**wil(R, "E7", SHIFT, B, m, range(5)), "note": "descriptive"} for m in ("slice_macro_f1", "xai_iou")]
    e8 = [wil(R, "E8", f"MA-CAM, {f} % masks", B, "xai_pg", range(5)) for f in (1, 5)]
    for r, p in zip(e8, holm_nan([r["p_value"] for r in e8])):
        r["p_holm"] = p
    T += e8
    # ---- amendment 02e (E9): strong recipe, seeds 0-2
    e9 = []
    for bb in ("MobileNetV3-L", "ResNet-50"):
        e9.append(wil(R, "E9", f"MA-CAM ({bb}), 512 px", f"Baseline ({bb}), 512 px", "xai_pg", range(3)))
    for r, p in zip(e9, holm_nan([r["p_value"] for r in e9])):
        r["p_holm"] = p
    T += e9
    for bb in ("MobileNetV3-L", "ResNet-50"):
        T.append(noninf(R, "E9", f"MA-CAM ({bb}), 512 px", f"Baseline ({bb}), 512 px", range(3)))
        for m in ("slice_macro_f1", "patient_acc", "xai_iou", "slice_ece"):
            T.append({**wil(R, "E9", f"MA-CAM ({bb}), 512 px", f"Baseline ({bb}), 512 px", m, range(3)),
                      "note": "descriptive"})
        for g in ("Baseline", "MA-CAM"):                       # strong vs standard recipe, same model (descriptive)
            for m in ("slice_macro_f1", "patient_acc", "xai_pg"):
                T.append({**wil(R, "E9", f"{g} ({bb}), 512 px", f"{g} ({bb})", m, range(3)),
                          "note": "descriptive: strong (512 px) vs standard (256 px) recipe"})
    for x in (BOX, SHIFT, M):                                   # E5 metrics for the 02d models too (descriptive)
        if x == M:
            continue
        for m in ("test_gradcampp_pg", "test_ig_pg", "ext_acc", "box_cam_pg"):
            if m in R and R[R.config == x][m].notna().any():
                T.append({**wil(R, "E5", x, B, m, range(5)), "note": "descriptive (E5, 02d models)"})
    T = pd.DataFrame(T)
    T.to_csv(OUT / "x5090_tests.csv", index=False)
    Rt = retention_table(R)
    Rt.to_csv(OUT / "x5090_retention.csv", index=False)
    C = mask_curve(R)
    C.to_csv(OUT / "x5090_mask_curve.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 12, "display.max_colwidth", 60):
        print(S[["n_runs", "slice_macro_f1_mean", "patient_acc_mean", "slice_ece_mean", "xai_iou_mean",
                 "xai_pg_mean"]].round(4).to_string())
        print(T[["family", "comparison", "metric", "n_pairs", "effect", "ci_low", "p_value", "p_holm"]]
              .round(4).to_string(index=False))
        print(C[["mask_fraction_pct", "n_runs", "xai_pg_mean", "slice_macro_f1_mean", "pg_gain_retention",
                 "retention_ci_low", "retention_ci_high"]].round(4).to_string(index=False))
    if not a.no_excel:
        from src.utils.excel_logger import MasterExcelLogger
        keep = ["comparison", "metric", "test", "n_pairs", "effect", "ci_low", "ci_high", "p_value", "p_holm", "note"]
        X = T[[c for c in keep if c in T]].copy()
        X["note"] = ("amendment 02c, family " + T.family + "; " + T.get("note", "").fillna("")).str.rstrip("; ")
        MasterExcelLogger().upsert("Stats_Tests", X.to_dict("records"))
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

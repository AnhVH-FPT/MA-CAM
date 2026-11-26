#!/usr/bin/env python3
"""
summarize_phase2.py - collect Phase 2B (run_phase2b_xai.py) and Phase 2C (run_phase2c_uncertainty.py).

Writes outputs/H2_master_results.xlsx
  XAI          one row per run x method (cam, gradcam, gradcampp, ig) + one 'intervention' row per run
  Uncertainty  one row per run x score (msp, lr_conf, lr_xai) x level (slice, patient); ensemble rows
  Stats_Tests  Wilcoxon signed-rank on the 15 (fold, seed) pairs with Holm correction inside each family
               (Phase 2B family, Phase 2C family) and DeLong tests of failure-prediction AUROC (pooled test
               slices / patients of one seed, same model, two scores)
and CSV copies in outputs/logs/xai/ and outputs/logs/uncertainty/:
  summary_phase2b.csv, stats_phase2b.csv, summary_phase2c.csv, stats_phase2c.csv, delong_phase2c.csv
Every summary is mean +- std over the 5 folds of the per-fold mean of seeds 0-2 (plan section 8).
Usage:  python scripts/experiments/summarize_phase2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.uncertainty.selective import (acc_at_coverage, aurc, delong, eaurc, f1_at_coverage,  # noqa: E402
                                       failure_auroc)
from src.uncertainty.risk_features import FEATURES  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
XAI, UNC = LOGS / "xai", LOGS / "uncertainty"
MODELS = [("Baseline MobileNetV3-Large", "baselines_4090", "mobilenetv3_large"),
          ("H2 MobileNetV3-Large", "h2", "mobilenetv3_large"),
          ("RRR MobileNetV3-Large", "rrr", "mobilenetv3_large"),
          ("Baseline EfficientNet-B0", "baselines_4090", "efficientnet_b0"),
          ("H2 EfficientNet-B0", "h2", "efficientnet_b0")]
METHODS = ["cam", "gradcam", "gradcampp", "ig"]
COMPARE = [("H2 MobileNetV3-Large vs baseline", ("h2", "mobilenetv3_large"), ("baselines_4090", "mobilenetv3_large")),
           ("H2 EfficientNet-B0 vs baseline", ("h2", "efficientnet_b0"), ("baselines_4090", "efficientnet_b0")),
           ("H2 MobileNetV3-Large vs RRR", ("h2", "mobilenetv3_large"), ("rrr", "mobilenetv3_large")),
           ("RRR MobileNetV3-Large vs baseline", ("rrr", "mobilenetv3_large"), ("baselines_4090", "mobilenetv3_large"))]
SCORES = ["msp", "lr_conf", "lr_xai"]
COVS = (0.80, 0.90, 0.95)


def holm(p):
    p = np.asarray(p, float)
    out, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def fold_summary(df, cols, keys=("model",)):
    rows = []
    for k, g in df.groupby(list(keys), sort=False):
        pf = g.groupby("fold")[cols].mean()
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "n_runs": len(g),
                     **{f"{c}_mean": pf[c].mean() for c in cols}, **{f"{c}_std": pf[c].std(ddof=1) for c in cols}})
    return pd.DataFrame(rows)


def paired(df, a, b, col):
    m = df[df.key == a].merge(df[df.key == b], on=["fold", "seed"], suffixes=("_a", "_b"))
    d = (m[f"{col}_a"] - m[f"{col}_b"]).values
    d = d[~np.isnan(d)]
    stat, p = wilcoxon(d) if len(d) and np.any(d != 0) else (np.nan, 1.0)
    return len(d), float(stat), float(p), float(d.mean()) if len(d) else np.nan


# ============================================================== Phase 2B
def phase2b(xl):
    runs = []
    for name, g, bb in MODELS:
        for p in sorted((XAI / g / bb).glob("main_f*_s*/summary.json")):
            s = json.loads(p.read_text(encoding="utf-8"))
            runs.append({"model": name, "key": (g, bb), **s})
    if not runs:
        print("Phase 2B: no results yet")
        return None
    R = pd.DataFrame(runs)
    R["dp_tumor"] = R.p_orig - R.p_tumor_removed
    R["dp_bg"] = R.p_orig - R.p_bg_removed
    R["dp_specific"] = R.dp_tumor - R.dp_bg
    for m in METHODS:
        for lv in ("head", "top25", "top50", "all"):
            R[f"{m}_sanity_{lv}"] = R[f"sanity_{m}_{lv}_spearman"]
            R[f"{m}_ssim_{lv}"] = R[f"sanity_{m}_{lv}_ssim"]
    rows = []
    for _, r in R.iterrows():
        base = {"run_id": r.run_id, "group": r.group, "backbone": r.backbone, "fold": r.fold, "seed": r.seed}
        for m in METHODS:
            rows.append({**base, "method": m, "iou_topk": r[f"{m}_iou"], "dice_topk": r[f"{m}_dice"],
                         "pointing_game": r[f"{m}_pg"], "ebpg": r[f"{m}_ebpg"], "iou_thr05": r[f"{m}_iou05"],
                         "dice_thr05": r[f"{m}_dice05"], "deletion_auc": r[f"{m}_del"],
                         "insertion_auc": r[f"{m}_ins"],
                         **{f"sanity_spearman_{lv}": r[f"sanity_{m}_{lv}_spearman"] for lv in
                            ("head", "top25", "top50", "all")}, "sanity_ssim_all": r[f"sanity_{m}_all_ssim"]})
        rows.append({**base, "method": "intervention", "p_orig": r.p_orig, "dp_tumor": r.dp_tumor,
                     "dp_background": r.dp_bg, "acc_after_tumor_removal": r.acc_after_tumor_removal})
    xl.upsert("XAI", rows)
    cols = [f"{m}_{q}" for m in METHODS for q in ("iou", "dice", "pg", "ebpg", "iou05", "dice05", "del", "ins")] + \
           [f"{m}_{t}_{lv}" for m in METHODS for t in ("sanity", "ssim") for lv in ("head", "top25", "top50", "all")] + \
           ["p_orig", "dp_tumor", "dp_bg", "dp_specific", "acc_after_tumor_removal"]
    S = fold_summary(R, cols)
    S.to_csv(XAI / "summary_phase2b.csv", index=False)
    stats = []
    test_cols = [f"{m}_{q}" for m in METHODS for q in ("iou", "dice", "pg", "ebpg", "del", "ins")] + \
                ["dp_tumor", "dp_bg", "dp_specific"]
    for label, a, b in COMPARE:
        if not ((R.key == a).any() and (R.key == b).any()):
            continue
        for c in test_cols:
            n, st, p, eff = paired(R, a, b, c)
            stats.append({"comparison": label, "metric": f"2B {c}", "test": "Wilcoxon signed-rank (Phase 2B)",
                          "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    for s, ph in zip(stats, holm([s["p_value"] for s in stats])):
        s["p_holm"] = ph
        s["note"] = f"Holm over the {len(stats)} Phase 2B tests; effect = mean difference a - b"
    if stats:
        xl.upsert("Stats_Tests", stats)
        pd.DataFrame(stats).to_csv(XAI / "stats_phase2b.csv", index=False)
    return S


# ============================================================== Phase 2C
def sel_metrics(conf, correct, y, pred):
    return {"aurc": aurc(conf, correct), "eaurc": eaurc(conf, correct), "failure_auroc": failure_auroc(conf, correct),
            **{f"f1_cov{int(c * 100)}": f1_at_coverage(conf, y, pred, c) for c in COVS},
            **{f"acc_cov{int(c * 100)}": acc_at_coverage(conf, correct, c) for c in COVS}}


def patient_view(z, conf):
    df = pd.DataFrame(z["probs_T"], columns=["p0", "p1", "p2"])
    df["y"], df["pid"] = z["y"], z["pid"]
    df["conf"] = np.zeros(len(df)) if conf is None else conf
    g = df.groupby("pid")
    p = g[["p0", "p1", "p2"]].mean().values
    return p, g.y.first().values.astype(int), g.conf.mean().values


def unc_scores(z):
    """Confidence scores (higher = more confident). pf_* are PARAMETER-FREE: risk = (1 - MSP) x one CAM index in
    [0, 1], nothing fitted on cal (separates the 8-weight over-fitting of lr_xai from the CAM signal itself).
      pf_entropy    CAM index = normalised spatial entropy of the 8 x 8 CAM (dispersion; pre-specified primary)
      pf_stability  CAM index = 1 - Pearson stability of the CAM under N(0, 0.01^2) noise (sensitivity analysis)"""
    i_ent, i_stab = FEATURES.index("cam_entropy"), FEATURES.index("stability")
    f = z["feats"].astype(np.float64)
    risk_msp = 1.0 - z["msp"]
    return {"msp": z["msp"], "lr_conf": z["conf_lr"], "lr_xai": z["conf_xai"],
            "pf_entropy": -(risk_msp * np.clip(f[:, i_ent], 0, 1)),
            "pf_stability": -(risk_msp * np.clip(1.0 - f[:, i_stab], 0, 1))}


def phase2c(xl):
    rows, keep = [], []
    entries = [(name, g, bb) for name, g, bb in MODELS] + [("Deep ensemble 5 × MobileNetV3-Large", "ensemble",
                                                            "mobilenetv3_large")]
    for name, g, bb in entries:
        for p in sorted((UNC / g / bb).glob("main_f*/summary.json")):
            s = json.loads(p.read_text(encoding="utf-8"))
            z = np.load(p.parent / "unc.npz", allow_pickle=True)
            y, pred = z["y"].astype(int), z["probs_T"].argmax(1)
            ok = pred == y
            base = {"run_id": s["run_id"], "group": g, "backbone": bb, "fold": s["fold"], "seed": s["seed"]}
            cal = {k: s[k] for k in ("temperature", "ece_before", "ece_after", "nll_before", "nll_after",
                                     "brier_before", "brier_after", "cp05_coverage", "cp05_avg_set_size",
                                     "cp10_coverage", "cp10_avg_set_size")}
            scores = unc_scores(z) if g != "ensemble" else {"msp": z["msp"]}
            # diagnostic (no fitting): AUROC of each raw explanation feature for predicting an error on test;
            # 0.5 = no information, > 0.5 = larger value -> more errors, < 0.5 = smaller value -> more errors
            featauc = {}
            if g != "ensemble" and 0 < (~ok).sum() < len(ok):
                featauc = {f"featauc_{f}": float(roc_auc_score(~ok, z["feats"][:, j])) for j, f in enumerate(FEATURES)}
            for sc, conf in scores.items():
                m = sel_metrics(conf, ok, y, pred)
                m.update({"tau": s.get(f"tau_{sc}", np.nan), "tau_cal_coverage": s.get(f"tau_{sc}_cal_coverage", np.nan),
                          "tau_test_coverage": s.get(f"tau_{sc}_test_coverage", np.nan),
                          "tau_test_risk": s.get(f"tau_{sc}_test_risk", np.nan)})
                pp, py, pc = patient_view(z, conf if sc != "msp" else None)
                pconf = pp.max(1) if sc == "msp" else pc
                pm = sel_metrics(pconf, pp.argmax(1) == py, py, pp.argmax(1))
                # patient-level abstention: reject a patient if any slice is rejected (no tau for pf_* scores)
                if f"tau_{sc}" in s:
                    keep_p = pd.Series(conf >= s[f"tau_{sc}"]).groupby(z["pid"]).all()
                    pm["tau_test_coverage"] = float(keep_p.mean())
                else:
                    pm["tau_test_coverage"] = np.nan
                rows += [{**base, "score": sc, "level": "slice", **cal, **m},
                         {**base, "score": sc, "level": "patient", **cal, **pm}]
                keep.append({"model": name, "score": sc, "key": (g, bb, sc), "fold": s["fold"],
                             "seed": s["seed"], **cal, **featauc, **{f"slice_{k}": v for k, v in m.items()},
                             **{f"patient_{k}": v for k, v in pm.items()},
                             "cp05_patient_cov": s.get("cp05_patient_coverage_all_slices"),
                             "cp10_patient_cov": s.get("cp10_patient_coverage_all_slices")})
    if not rows:
        print("Phase 2C: no results yet")
        return None
    xl.upsert("Uncertainty", rows)
    K = pd.DataFrame(keep)
    cols = [c for c in K.columns if c not in ("model", "score", "key", "fold", "seed")]
    S = fold_summary(K, cols, keys=("model", "score"))
    S.to_csv(UNC / "summary_phase2c.csv", index=False)

    # ---- Wilcoxon over the 15 (fold, seed) pairs
    tests = []
    comps = [("H2-EA vs H2 MSP (MobileNetV3-Large)", ("h2", "mobilenetv3_large", "lr_xai"),
              ("h2", "mobilenetv3_large", "msp")),
             ("H2-EA vs H2 confidence-LR (MobileNetV3-Large)", ("h2", "mobilenetv3_large", "lr_xai"),
              ("h2", "mobilenetv3_large", "lr_conf")),
             ("H2-EA vs baseline MSP (MobileNetV3-Large)", ("h2", "mobilenetv3_large", "lr_xai"),
              ("baselines_4090", "mobilenetv3_large", "msp")),
             ("H2 MSP vs baseline MSP (MobileNetV3-Large)", ("h2", "mobilenetv3_large", "msp"),
              ("baselines_4090", "mobilenetv3_large", "msp")),
             ("H2 MSP vs RRR MSP (MobileNetV3-Large)", ("h2", "mobilenetv3_large", "msp"),
              ("rrr", "mobilenetv3_large", "msp")),
             ("H2-EA vs H2 MSP (EfficientNet-B0)", ("h2", "efficientnet_b0", "lr_xai"),
              ("h2", "efficientnet_b0", "msp")),
             ("Baseline-EA vs baseline MSP (MobileNetV3-Large)", ("baselines_4090", "mobilenetv3_large", "lr_xai"),
              ("baselines_4090", "mobilenetv3_large", "msp"))]
    # parameter-free (1 - MSP) x CAM index vs MSP of the same model
    for g, bb, nm in (("h2", "mobilenetv3_large", "H2"), ("h2", "efficientnet_b0", "H2"),
                      ("baselines_4090", "mobilenetv3_large", "Baseline"), ("baselines_4090", "efficientnet_b0", "Baseline")):
        tag = "MobileNetV3-Large" if bb == "mobilenetv3_large" else "EfficientNet-B0"
        for sc, lbl in (("pf_entropy", "PF-entropy"), ("pf_stability", "PF-stability")):
            comps.append((f"{nm} {lbl} vs {nm} MSP ({tag})", (g, bb, sc), (g, bb, "msp")))
    for label, a, b in comps:
        if not ((K.key == a).any() and (K.key == b).any()):
            continue
        for c in ("slice_aurc", "slice_eaurc", "slice_failure_auroc", "slice_f1_cov90", "patient_aurc",
                  "patient_failure_auroc") + (("ece_after",) if "MSP vs" in label and "PF" not in label and "EA" not in label else ()):
            n, st, p, eff = paired(K, a, b, c)
            tests.append({"comparison": label, "metric": f"2C {c}", "test": "Wilcoxon signed-rank (Phase 2C)",
                          "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    for s, ph in zip(tests, holm([s["p_value"] for s in tests])):
        s["p_holm"] = ph
        s["note"] = f"Holm over the {len(tests)} Phase 2C Wilcoxon tests; effect = mean difference a - b"

    # ---- DeLong on pooled test slices / patients of one seed (same model, two scores)
    dl = []
    for g, bb, s1, s2 in [("h2", "mobilenetv3_large", "lr_xai", "msp"), ("h2", "mobilenetv3_large", "lr_xai", "lr_conf"),
                          ("h2", "efficientnet_b0", "lr_xai", "msp"),
                          ("baselines_4090", "mobilenetv3_large", "lr_xai", "msp"),
                          ("h2", "mobilenetv3_large", "pf_entropy", "msp"), ("h2", "mobilenetv3_large", "pf_stability", "msp"),
                          ("h2", "efficientnet_b0", "pf_entropy", "msp"),
                          ("baselines_4090", "mobilenetv3_large", "pf_entropy", "msp"),
                          ("baselines_4090", "mobilenetv3_large", "pf_stability", "msp")]:
        for seed in (0, 1, 2):
            zs = [np.load(UNC / g / bb / f"main_f{k}_s{seed}" / "unc.npz", allow_pickle=True) for k in range(1, 6)
                  if (UNC / g / bb / f"main_f{k}_s{seed}" / "unc.npz").exists()]
            if len(zs) < 5:
                continue
            err = np.concatenate([z["probs_T"].argmax(1) != z["y"] for z in zs])
            sc = {k: np.concatenate([unc_scores(z)[k] for z in zs]) for k in (s1, s2)}
            r = delong(err, -sc[s1], -sc[s2])
            pe, a1, a2 = [], [], []
            for z in zs:
                for key, arr in ((s1, a1), (s2, a2)):
                    p, py, pc = patient_view(z, unc_scores(z)[key] if key != "msp" else None)
                    arr.append(p.max(1) if key == "msp" else pc)
                pe.append(p.argmax(1) != py)
            pe = np.concatenate(pe)
            rp = delong(pe, -np.concatenate(a1), -np.concatenate(a2)) if 0 < pe.sum() < len(pe) else None
            label = f"{g}/{bb}: {s1} vs {s2}"
            dl.append({"comparison": label, "metric": f"2C failure AUROC slice (seed {seed})",
                       "test": "DeLong (pooled test slices, 5 folds)", "n_pairs": int(len(err)), "statistic": r["z"],
                       "p_value": r["p_value"], "effect": r["auc1"] - r["auc2"],
                       "note": f"AUROC {s1} {r['auc1']:.4f}, {s2} {r['auc2']:.4f}; errors {int(err.sum())}"})
            if rp:
                dl.append({"comparison": label, "metric": f"2C failure AUROC patient (seed {seed})",
                           "test": "DeLong (pooled test patients, 5 folds)", "n_pairs": int(len(pe)),
                           "statistic": rp["z"], "p_value": rp["p_value"], "effect": rp["auc1"] - rp["auc2"],
                           "note": f"AUROC {s1} {rp['auc1']:.4f}, {s2} {rp['auc2']:.4f}; errors {int(pe.sum())}"})
    for s, ph in zip(dl, holm([s["p_value"] for s in dl])):
        s["p_holm"] = ph
    if tests or dl:
        xl.upsert("Stats_Tests", tests + dl)
        pd.DataFrame(tests).to_csv(UNC / "stats_phase2c.csv", index=False)
        pd.DataFrame(dl).to_csv(UNC / "delong_phase2c.csv", index=False)
    return S


def main():
    xl = MasterExcelLogger()
    b = phase2b(xl)
    c = phase2c(xl)
    if b is not None:
        print("\nPhase 2B (mean over folds, %): IoU@k per method | dP tumour | dP background | sanity rho(all)")
        for _, r in b.iterrows():
            print(f"  {r.model:28s} " + " ".join(f"{m} {r[f'{m}_iou_mean'] * 100:5.1f}" for m in METHODS)
                  + f" | {r.dp_tumor_mean * 100:5.1f} | {r.dp_bg_mean * 100:5.1f} | "
                  + " ".join(f"{r[f'{m}_sanity_all_mean']:.2f}" for m in METHODS))
    if c is not None:
        print("\nPhase 2C slice level (mean over folds): ECE after T | AURC % | E-AURC % | failure AUROC | F1@90")
        for _, r in c.iterrows():
            print(f"  {r.model:36s} {r.score:8s} {r.ece_after_mean * 100:5.2f} {r.slice_aurc_mean * 100:6.2f} "
                  f"{r.slice_eaurc_mean * 100:6.2f} {r.slice_failure_auroc_mean:6.3f} {r.slice_f1_cov90_mean * 100:6.2f}")


if __name__ == "__main__":
    main()

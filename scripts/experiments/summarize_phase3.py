#!/usr/bin/env python3
"""
summarize_phase3.py - Phase 3 tables, paired tests and Excel sheets (plan 02 section 7, amendment 02b section 5).

Sources (all RTX 4090 training; inference parts on the laptop with the same checkpoints):
  training   outputs/logs/{baselines_4090,h2,rrr}/mobilenetv3_large/main_f<k>_s<s>/result.json      A1, A3, A4
             outputs/logs/phase3/mobilenetv3_large/main_f<k>_s<s>_<cfg>/result.json                   A0, A2, A3_nowarmup, A3_cam8
             outputs/logs/phase3_rootpid/mobilenetv3_large/root_f<k>_s<s>_<cfg>/result.json          A1_root, A3_root
  2B / 2C    outputs/logs/xai/..., outputs/logs/uncertainty/...                                       A5-A7, tumour deletion
  inference  outputs/logs/phase3_inference/<group>/<bb>/main_f<k>_s<s>/{p3.npz, a8.npz}              rim, sanity residual, A8, A9
Tests: Wilcoxon signed-rank on the 15 (fold, seed) pairs, Holm inside each family (ablation, PID-root, rim,
post-processing). Error analysis pools the 15 test predictions of A1 and A3 (each slice is tested once per seed).
Output: outputs/logs/phase3/{ablation_runs,ablation_summary,rootpid_summary,rim_summary,sanity_residual,
        postproc_summary,error_analysis,stats_phase3}.csv + sheets Ablation_A0_A9, Error_Analysis, Stats_Tests.
Usage:  python scripts/experiments/summarize_phase3.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.uncertainty.selective import aurc, failure_auroc  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "phase3"
INF = LOGS / "phase3_inference"
BB = "mobilenetv3_large"
FOLDS, SEEDS = range(1, 6), range(3)
CLASSES = ["Meningioma", "Glioma", "Pituitary"]
METRICS = ["slice_macro_f1", "slice_acc", "slice_bal_acc", "slice_sens_meningioma", "slice_sens_glioma",
           "slice_sens_pituitary", "slice_ece", "slice_auc", "patient_acc", "patient_macro_f1", "xai_iou", "xai_dice",
           "xai_pg", "xai_ebpg"]
CONFIGS = {   # id: (description, path template)
    "A0": ("Original torchvision head (CE)", "phase3/{bb}/main_f{k}_s{s}_A0"),
    "A1": ("Baseline, CAM head (CE)", "baselines_4090/{bb}/main_f{k}_s{s}"),
    "A2": ("H2 λ=0.3, r=0 px", "phase3/{bb}/main_f{k}_s{s}_A2"),
    "A3": ("H2 λ=0.3, r=30 px (published)", "h2/{bb}/main_f{k}_s{s}"),
    "A3_nowarmup": ("H2 published, no λ warm-up", "phase3/{bb}/main_f{k}_s{s}_A3_nowarmup"),
    "A3_cam8": ("H2 published, 8×8 CAM only", "phase3/{bb}/main_f{k}_s{s}_A3_cam8"),
    "A4": ("RRR, λ from grid, r=30 px", "rrr/{bb}/main_f{k}_s{s}"),
    "A1_root": ("Baseline, PID-root folds", "phase3_rootpid/{bb}/root_f{k}_s{s}_A1_root"),
    "A3_root": ("H2 published, PID-root folds", "phase3_rootpid/{bb}/root_f{k}_s{s}_A3_root"),
}
ABL_TESTS = [("A0", "A1", ["slice_macro_f1", "slice_acc", "slice_ece", "xai_iou", "xai_pg"]),
             ("A2", "A1", ["slice_macro_f1", "xai_iou", "xai_pg", "xai_ebpg"]),
             ("A3", "A2", ["slice_macro_f1", "xai_iou", "xai_pg", "xai_ebpg"]),
             ("A3_nowarmup", "A3", ["slice_macro_f1", "xai_iou", "xai_pg"]),
             ("A3_cam8", "A3", ["slice_macro_f1", "xai_iou", "xai_pg", "xai_ebpg"])]
ROOT_TESTS = [("A3_root", "A1_root", ["slice_macro_f1", "slice_acc", "patient_acc", "slice_ece", "xai_iou", "xai_dice",
                                      "xai_pg", "xai_ebpg"])]
RIM_MODELS = [("Baseline MobileNetV3-Large", "baselines_4090", BB), ("H2 MobileNetV3-Large", "h2", BB),
              ("RRR MobileNetV3-Large", "rrr", BB), ("Baseline EfficientNet-B0", "baselines_4090", "efficientnet_b0"),
              ("H2 EfficientNet-B0", "h2", "efficientnet_b0")]


def holm(p):
    p = np.asarray(p, float)
    out, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def wtest(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    stat, p = wilcoxon(d) if len(d) and np.any(d != 0) else (np.nan, 1.0)
    return len(d), float(stat), float(p), float(d.mean()) if len(d) else np.nan


def finish(tests, family):
    for t, ph in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_holm"] = ph
        t["note"] = f"Phase 3 {family}: Holm over {len(tests)} tests; effect = mean(a - b), 15 (fold, seed) pairs"
    return tests


def fold_mean_std(df, cols, key):
    rows = []
    for k, g in df.groupby(key, sort=False):
        pf = g.groupby("fold")[cols].mean()
        rows.append({key: k, "n_runs": len(g), **{f"{c}_mean": pf[c].mean() for c in cols},
                     **{f"{c}_std": pf[c].std(ddof=1) for c in cols}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- training ablations + PID-root folds
def load_runs():
    rows = []
    for cid, (desc, tpl) in CONFIGS.items():
        for k in FOLDS:
            for s in SEEDS:
                p = LOGS / tpl.format(bb=BB, k=k, s=s) / "result.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text(encoding="utf-8"))
                rows.append({"config_id": cid, "description": desc, "run_id": r["run_id"], "fold": k, "seed": s,
                             "best_epoch": r["best_epoch"], "train_minutes": r["train_minutes"],
                             **{m: r["metrics"]["test"].get(m, np.nan) for m in METRICS}})
    return pd.DataFrame(rows)


def paired_tests(R, spec, family):
    tests = []
    for a, b, cols in spec:
        A, B = R[R.config_id == a], R[R.config_id == b]
        if A.empty or B.empty:
            continue
        m = A.merge(B, on=["fold", "seed"], suffixes=("_a", "_b"))
        for c in cols:
            n, st, p, eff = wtest(m[f"{c}_a"] - m[f"{c}_b"])
            tests.append({"comparison": f"{a} vs {b}", "metric": f"3 {c}", "test": f"Wilcoxon signed-rank (Phase 3 {family})",
                          "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    return finish(tests, family)


# ---------------------------------------------------------------- rim deletion + sanity residual
def rim_tables():
    rows = []
    for name, g, bb in RIM_MODELS:
        for k in FOLDS:
            for s in SEEDS:
                p3 = INF / g / bb / f"main_f{k}_s{s}" / "summary.json"
                xb = LOGS / "xai" / g / bb / f"main_f{k}_s{s}" / "summary.json"
                if not (p3.exists() and xb.exists()):
                    continue
                a, b = json.loads(p3.read_text()), json.loads(xb.read_text())
                rows.append({"model": name, "fold": k, "seed": s,
                             "dp_tumor": b["p_orig"] - b["p_tumor_removed"], "dp_tumor_ctrl": b["p_orig"] - b["p_bg_removed"],
                             **{q: a[q] for q in ("dp_rim", "dp_rim_ctrl", "dp_tr", "dp_tr_ctrl", "san_rho_all",
                                                  "san_rho_inside_head", "san_rho_trained_head", "san_rho_random_head")},
                             "acc_after_tumor_removal": b.get("acc_after_tumor_removal", np.nan)})
    D = pd.DataFrame(rows)
    if D.empty:
        return D, D, []
    for q in ("tumor", "rim", "tr"):
        D[f"dp_{q}_specific"] = D[f"dp_{q}"] - D[f"dp_{q}_ctrl"]
    cols = [c for c in D.columns if c.startswith(("dp_", "san_", "acc_"))]
    S = fold_mean_std(D, cols, "model")
    tests = []
    for name in D.model.unique():          # within model: deleted region vs its same-shape control
        g = D[D.model == name]
        for q in ("rim", "tr"):
            n, st, p, eff = wtest(g[f"dp_{q}"] - g[f"dp_{q}_ctrl"])
            tests.append({"comparison": f"{name}: {q} vs control", "metric": f"3 dp_{q}", "test": "Wilcoxon signed-rank "
                          "(Phase 3 rim)", "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    for h2n, bn in (("H2 MobileNetV3-Large", "Baseline MobileNetV3-Large"), ("H2 EfficientNet-B0", "Baseline EfficientNet-B0")):
        m = D[D.model == h2n].merge(D[D.model == bn], on=["fold", "seed"], suffixes=("_a", "_b"))
        for q in ("dp_rim", "dp_tr", "dp_rim_specific", "dp_tr_specific", "san_rho_inside_head"):
            if m.empty:
                continue
            n, st, p, eff = wtest(m[f"{q}_a"] - m[f"{q}_b"])
            tests.append({"comparison": f"{h2n} vs {bn}", "metric": f"3 {q}", "test": "Wilcoxon signed-rank (Phase 3 rim)",
                          "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    return D, S, finish(tests, "rim")


# ---------------------------------------------------------------- post-processing rows A5-A9 (H2 and baseline)
def top_ece(conf, correct, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def postproc():
    rows = []
    for name, g in (("H2 MobileNetV3-Large", "h2"), ("Baseline MobileNetV3-Large", "baselines_4090")):
        for k in FOLDS:
            for s in SEEDS:
                d = LOGS / "uncertainty" / g / BB / f"main_f{k}_s{s}"
                p3, a8 = INF / g / BB / f"main_f{k}_s{s}" / "p3.npz", INF / g / BB / f"main_f{k}_s{s}" / "a8.npz"
                if not (d / "unc.npz").exists():
                    continue
                z = np.load(d / "unc.npz", allow_pickle=True)
                sm = json.loads((d / "summary.json").read_text())
                y, pred = z["y"].astype(int), z["probs_T"].argmax(1)
                ok = pred == y
                base = {"model": name, "fold": k, "seed": s}
                rows.append({**base, "config_id": "A5", "score": "MSP sau T", "ece": sm["ece_after"],
                             "aurc": aurc(z["msp"], ok), "failure_auroc": failure_auroc(z["msp"], ok)})
                rows.append({**base, "config_id": "A6", "score": "LR + 5 explanation features", "ece": sm["ece_after"],
                             "aurc": aurc(z["conf_xai"], ok), "failure_auroc": failure_auroc(z["conf_xai"], ok)})
                rows.append({**base, "config_id": "A7", "score": "LR, 3 confidence features", "ece": sm["ece_after"],
                             "aurc": aurc(z["conf_lr"], ok), "failure_auroc": failure_auroc(z["conf_lr"], ok)})
                if a8.exists():
                    c8 = np.load(a8)["conf_a8"]
                    rows.append({**base, "config_id": "A8", "score": "LR without CAM stability", "ece": sm["ece_after"],
                                 "aurc": aurc(c8, ok), "failure_auroc": failure_auroc(c8, ok)})
                if p3.exists():
                    q = np.load(p3)
                    okm = q["mc_test_pred"].astype(int) == y
                    for sc, conf in (("MC dropout: MSP trung bình", q["mc_test_msp"]),
                                     ("MC dropout: -mutual information", -q["mc_test_mi"])):
                        rows.append({**base, "config_id": "A9", "score": sc,
                                     "ece": top_ece(q["mc_test_msp"], okm) if "MSP" in sc else np.nan,
                                     "aurc": aurc(conf, okm), "failure_auroc": failure_auroc(conf, okm)})
    P = pd.DataFrame(rows)
    if P.empty:
        return P, P, []
    P["key"] = P.config_id + " | " + P.score
    S = fold_mean_std(P.assign(model_key=P.model + " | " + P.key), ["ece", "aurc", "failure_auroc"], "model_key")
    tests = []
    for name in P.model.unique():
        g = P[P.model == name]
        ref = g[g.config_id == "A5"]
        for key in g.key.unique():
            if key.startswith("A5"):
                continue
            m = g[g.key == key].merge(ref, on=["fold", "seed"], suffixes=("_a", "_b"))
            for c in ("aurc", "failure_auroc"):
                n, st, p, eff = wtest(m[f"{c}_a"] - m[f"{c}_b"])
                tests.append({"comparison": f"{name}: {key} vs A5 MSP", "metric": f"3 {c}",
                              "test": "Wilcoxon signed-rank (Phase 3 post-processing)", "n_pairs": n, "statistic": st,
                              "p_value": p, "effect": eff})
    return P, S, finish(tests, "post-processing")


# ---------------------------------------------------------------- error analysis (A1 vs A3, pooled test slices)
def error_analysis():
    z = np.load(ROOT / "data" / "processed" / "h2_256.npz")
    area = dict(zip(z["slice_id"].tolist(), z["tumor"].reshape(len(z["slice_id"]), -1).sum(1).tolist()))
    rows = []
    for name, g in (("A1 Baseline MobileNetV3-Large", "baselines_4090"), ("A3 H2 MobileNetV3-Large", "h2")):
        for k in FOLDS:
            for s in SEEDS:
                pr = np.load(LOGS / g / BB / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
                xa = np.load(LOGS / "xai" / g / BB / f"main_f{k}_s{s}" / "xai.npz")
                un = np.load(LOGS / "uncertainty" / g / BB / f"main_f{k}_s{s}" / "unc.npz", allow_pickle=True)
                tau = json.loads((LOGS / "uncertainty" / g / BB / f"main_f{k}_s{s}" / "summary.json").read_text())["tau_msp"]
                assert (pr["test_slice_id"] == xa["slice_id"]).all() and (pr["test_slice_id"] == un["slice_id"]).all()
                pred = pr["test_logits"].argmax(1)
                rows.append(pd.DataFrame({"model": name, "fold": k, "seed": s, "slice_id": pr["test_slice_id"],
                                          "pid": pr["test_pid"].astype(str), "y": pr["test_y"].astype(int), "pred": pred,
                                          "iou": xa["cam_iou"], "pg": xa["cam_pg"],
                                          "dp_tumor": xa["p_orig"] - xa["p_tumor_removed"],
                                          "rejected": un["msp"] < tau}))
    E = pd.concat(rows, ignore_index=True)
    E["err"] = (E.pred != E.y).astype(float)
    E["area"] = E.slice_id.map(area)
    E["class"] = E.y.map(dict(enumerate(CLASSES)))
    cuts = np.quantile(E.drop_duplicates("slice_id").area, [1 / 3, 2 / 3])
    E["size"] = pd.cut(E.area, [-1, cuts[0], cuts[1], np.inf], labels=["small", "medium", "large"]).astype(str)
    out = []

    def add(df, gtype, gval, note=""):
        out.append({"group_type": gtype, "group_value": gval, "n": len(df), "error_rate": df.err.mean(),
                    "mean_iou": df.iou.mean(), "pointing_game": df.pg.mean(), "rejected_rate": df.rejected.mean(),
                    "note": note})

    for name, g in E.groupby("model", sort=False):
        add(g, "all", "all")
        for c, gc in g.groupby("class"):
            add(gc, "class", c)
        for sz, gs in g.groupby("size"):
            add(gs, "tumor size (area tertiles)", sz, f"cut-offs {cuts[0]:.0f} / {cuts[1]:.0f} px at 256×256")
        for (c, sz), gcs in g.groupby(["class", "size"]):
            add(gcs, "class × size", f"{c} / {sz}")
        for e, ge in g.groupby("err"):
            add(ge, "correct/wrong", "wrong" if e else "correct", f"mean ΔP after tumor deletion {100 * ge.dp_tumor.mean():.1f} pp")
        pt = g.groupby(["fold", "seed", "pid"]).err.agg(["mean", "size"])
        disc = ((pt["mean"] > 0) & (pt["mean"] < 1)).mean()
        out.append({"group_type": "patient", "group_value": "share of patients with both correct and wrong slices", "n": len(pt),
                    "error_rate": disc, "mean_iou": np.nan, "pointing_game": np.nan, "rejected_rate": np.nan,
                    "note": "over (fold, seed, PID) triples"})
        cm = pd.crosstab(g.y, g.pred, normalize="index")
        for i, ci in enumerate(CLASSES):
            for j, cj in enumerate(CLASSES):
                out.append({"group_type": "confusion matrix (row-normalized)", "group_value": f"{ci} → {cj}",
                            "n": int((g.y == i).sum()), "error_rate": float(cm.loc[i, j]) if (i in cm.index and j in cm.columns) else 0.0,
                            "mean_iou": np.nan, "pointing_game": np.nan, "rejected_rate": np.nan, "note": ""})
        for r in out:
            r.setdefault("model", name)
    A = pd.DataFrame(out)
    # paired slice-level comparison of errors: same slice, same (fold, seed), A3 vs A1
    m = E[E.model.str.startswith("A1")].merge(E[E.model.str.startswith("A3")], on=["fold", "seed", "slice_id"],
                                             suffixes=("_1", "_3"))
    flips = {"only A1 wrong": int(((m.err_1 == 1) & (m.err_3 == 0)).sum()),
             "only A3 wrong": int(((m.err_1 == 0) & (m.err_3 == 1)).sum()), "both wrong": int(((m.err_1 == 1) & (m.err_3 == 1)).sum())}
    return E, A, flips


def tau_bootstrap(n_boot=2000):
    rows = []
    rng = np.random.default_rng(0)
    for name, g, bb in RIM_MODELS:
        risk, cov = [], []
        keep_all, ok_all = [], []
        for k in FOLDS:
            for s in SEEDS:
                d = LOGS / "uncertainty" / g / bb / f"main_f{k}_s{s}"
                z = np.load(d / "unc.npz", allow_pickle=True)
                tau = json.loads((d / "summary.json").read_text())["tau_msp"]
                keep_all.append(z["msp"] >= tau)
                ok_all.append(z["probs_T"].argmax(1) == z["y"])
        keep, ok = np.concatenate(keep_all), np.concatenate(ok_all)
        n = len(keep)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            kk = keep[i]
            cov.append(kk.mean())
            risk.append((~ok[i][kk]).mean() if kk.any() else np.nan)
        rows.append({"model": name, "test_risk_at_tau": (~ok[keep]).mean(), "risk_ci_low": np.nanpercentile(risk, 2.5),
                     "risk_ci_high": np.nanpercentile(risk, 97.5), "coverage": keep.mean(),
                     "coverage_ci_low": np.percentile(cov, 2.5), "coverage_ci_high": np.percentile(cov, 97.5),
                     "target_risk": 0.02, "n_slices_pooled": n})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    xl = MasterExcelLogger()
    R = load_runs()
    R.to_csv(OUT / "ablation_runs.csv", index=False)
    S = fold_mean_std(R, METRICS + ["train_minutes", "best_epoch"], "config_id")
    S.to_csv(OUT / "ablation_summary.csv", index=False)
    print("Phase 3 training configs (mean over folds):")
    for _, r in S.iterrows():
        print(f"  {r.config_id:12s} n={r.n_runs:2d}  F1 {100 * r.slice_macro_f1_mean:6.2f} ± {100 * r.slice_macro_f1_std:4.2f}  "
              f"IoU {100 * r.xai_iou_mean:5.1f}  PG {100 * r.xai_pg_mean:5.1f}  ECE {100 * r.slice_ece_mean:5.2f}")
    T_abl = paired_tests(R, ABL_TESTS, "ablation")
    T_root = paired_tests(R, ROOT_TESTS, "PID-root")
    D, RS, T_rim = rim_tables()
    if not D.empty:
        D.to_csv(OUT / "rim_runs.csv", index=False)
        RS.to_csv(OUT / "rim_summary.csv", index=False)
    P, PS, T_pp = postproc()
    if not P.empty:
        P.to_csv(OUT / "postproc_runs.csv", index=False)
        PS.to_csv(OUT / "postproc_summary.csv", index=False)
    E, A, flips = error_analysis()
    A.to_csv(OUT / "error_analysis.csv", index=False)
    (OUT / "error_flips.json").write_text(json.dumps(flips, indent=1, ensure_ascii=False), encoding="utf-8")
    TB = tau_bootstrap()
    TB.to_csv(OUT / "tau_bootstrap.csv", index=False)
    tests = T_abl + T_root + T_rim + T_pp
    pd.DataFrame(tests).to_csv(OUT / "stats_phase3.csv", index=False)

    # ---- workbook
    abl_rows = [{"config_id": r.config_id, "description": r.description, "run_id": r.run_id, "fold": r.fold,
                 "seed": r.seed, "test_slice_macro_f1": r.slice_macro_f1, "test_slice_acc": r.slice_acc,
                 "test_iou": r.xai_iou, "test_pointing_game": r.xai_pg, "test_slice_ece": r.slice_ece, "aurc": None}
                for r in R.itertuples()]
    if not P.empty:
        h2p = P[P.model.str.startswith("H2")]
        for r in h2p.itertuples():
            abl_rows.append({"config_id": f"{r.config_id} ({r.score})", "description": f"{r.score}; H2 MobileNetV3-Large",
                             "run_id": f"h2/{BB}/main_f{r.fold}_s{r.seed}", "fold": r.fold, "seed": r.seed,
                             "test_slice_ece": r.ece, "aurc": r.aurc})
    xl.upsert("Ablation_A0_A9", abl_rows)
    xl.upsert("Error_Analysis", A.to_dict("records"))
    if tests:
        xl.upsert("Stats_Tests", tests)
    print(f"tests: ablation {len(T_abl)}, PID-root {len(T_root)}, rim {len(T_rim)}, post-processing {len(T_pp)}")
    print("error flips A1 vs A3:", flips)
    print(TB.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
summarize_phase3b.py - tables and pre-registered tests of Phase 3b (amendment 02b section 5.4, external test).
Input : outputs/logs/phase3b/<group>/<bb>/main_f<k>_s<s>/{summary.json, ext.npz} (run_phase3b_external.py --infer)
        outputs/logs/<group>/<bb>/main_f<k>_s<s>/result.json (Figshare test, for the drop)
        outputs/logs/uncertainty/.../summary.json (Figshare test after temperature scaling, Phase 2C)
Tests (Wilcoxon signed-rank over the 15 (fold, seed) pairs, Holm per family):
  RQ1-ext  box Pointing Game / energy in box / IoU@k of the true-class main-head CAM on the bounding-box subset:
           H2 vs Baseline (MobileNetV3-Large), H2 vs Baseline (EfficientNet-B0), H2 vs RRR (MobileNetV3-Large)
           (pre-registered criterion: H2 > Baseline on box Pointing Game, significant after Holm, both backbones)
  RQ1-ext-gradcam  same with Grad-CAM at stride 16 (secondary)
  RQ1-ext far      the RQ1-ext CAM tests on the bounding-box images with Hamming distance >= 16 to the nearest
                   Figshare slice (robustness to the near-distribution overlap; added 20/11/2026, audit group A)
  RQ3-ext  failure AUROC and AURC of LR(conf + explanation) and LR(conf) against MSP, per model, Nickparvar subset
  CLS-ext  Nickparvar Macro-F1 and ECE, H2 vs Baseline per backbone (secondary)
  DeLong   failure AUROC LR(conf + explanation) vs MSP, every run, Nickparvar subset (count of significant runs)
STRICT subset (final audit 20/11/2026): data/processed/external/ext_strict.csv (audit_external_strict.py) flags
  the flipped / augmented Figshare copies the pHash audit missed (89 % of the Nickparvar and 85 % of the box
  images). Every metric above is recomputed on the strict (leak-free) images - columns *_strict - with its own
  Holm families (post-hoc sensitivity analysis, reported next to the pre-registered results):
  RQ1-ext strict (CAM / Grad-CAM / Grad-CAM++ if strict_xai/gradcampp_runs.csv exists), RQ3-ext strict, CLS-ext strict (accuracy, Macro-F1, ECE, OOD AUROC);
  plus the accuracy of the leaked images whose Figshare twin was a TRAINING slice of the run (seen) or a test
  slice of the run (unseen), and the leak fraction per Hamming bin.
Output: outputs/logs/phase3b/{runs.csv, summary.csv, box_hamming_strata.csv, ensemble.csv, stats_phase3b.csv, delong_phase3b.csv}
        + rows in sheet Stats_Tests (and the preprocessing audit in Data_Audit)
Usage:  python scripts/experiments/summarize_phase3b.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.summarize_phase3 import RIM_MODELS as MODELS, fold_mean_std, holm, wtest  # noqa: E402
from src.uncertainty.calibration import ece  # noqa: E402
from src.uncertainty.selective import aurc, delong, failure_auroc  # noqa: E402
from src.utils.excel_logger import MasterExcelLogger  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
P3B = LOGS / "phase3b"
STRICT = ROOT / "data" / "processed" / "external" / "ext_strict.csv"
COLS = ["fig_acc", "fig_macro_f1", "fig_ece_after", "nick_tumour_acc", "nick_tumour_macro_f1", "drop_f1_pp",
        "bbox_tumour_acc", "bbox_tumour_macro_f1", "nick_tumour_ece_after", "nick_tumour_nll_after",
        "nick_tumour_brier_after", "nick_tumour_cp05_coverage", "nick_tumour_cp05_avg_set_size",
        "nick_tumour_cp10_coverage", "nick_tumour_cp10_avg_set_size", "nick_tumour_msp_aurc",
        "nick_tumour_lr_conf_aurc", "nick_tumour_lr_xai_aurc", "nick_tumour_msp_failure_auroc",
        "nick_tumour_lr_conf_failure_auroc", "nick_tumour_lr_xai_failure_auroc", "nick_tumour_tau_msp_ext_coverage",
        "nick_tumour_tau_msp_ext_risk", "nick_tumour_tau_lr_conf_ext_coverage", "nick_tumour_tau_lr_conf_ext_risk",
        "nick_tumour_tau_lr_xai_ext_coverage", "nick_tumour_tau_lr_xai_ext_risk", "ood_auroc_msp",
        "box_cam_pg", "box_cam_energy", "box_cam_iou", "box_gradcam_pg", "box_gradcam_energy", "box_gradcam_iou"]
STRICT_COLS = ["nick_strict_acc", "nick_strict_macro_f1", "nick_strict_ece_after", "nick_strict_msp_failure_auroc",
               "nick_strict_lr_conf_failure_auroc", "nick_strict_lr_xai_failure_auroc", "nick_strict_msp_aurc",
               "nick_strict_lr_conf_aurc", "nick_strict_lr_xai_aurc", "nick_strict_tau_msp_ext_risk",
               "nick_strict_tau_msp_ext_coverage", "ood_auroc_msp_strict", "nick_leak_seen_acc",
               "nick_leak_unseen_acc", "box_cam_pg_strict", "box_cam_energy_strict", "box_cam_iou_strict",
               "box_gradcam_pg_strict", "box_gradcam_energy_strict", "box_gradcam_iou_strict",
               "nick_strict_recall_meningioma", "nick_strict_recall_glioma", "nick_strict_recall_pituitary"]
COLS = COLS + STRICT_COLS
GPP_COLS = ["box_gradcampp_pg_strict", "box_gradcampp_energy_strict", "box_gradcampp_iou_strict"]


def load_runs():
    rows = []
    for name, g, bb in MODELS:
        for k in range(1, 6):
            for s in range(3):
                t = f"main_f{k}_s{s}"
                r = json.loads((P3B / g / bb / t / "summary.json").read_text())
                te = json.loads((LOGS / g / bb / t / "result.json").read_text())["metrics"]["test"]
                u = json.loads((LOGS / "uncertainty" / g / bb / t / "summary.json").read_text())
                r.update({"model": name, "fig_acc": te["slice_acc"], "fig_macro_f1": te["slice_macro_f1"],
                          "fig_ece_after": u["ece_after"]})
                r["drop_f1_pp"] = 100 * (r["fig_macro_f1"] - r["nick_tumour_macro_f1"])
                rows.append(r)
    return pd.DataFrame(rows)


def pair(R, a, b, metric):
    m = R[R.model == a].merge(R[R.model == b], on=["fold", "seed"], suffixes=("_a", "_b"))
    return m[f"{metric}_a"] - m[f"{metric}_b"]


def family(tests, name):
    for t, ph in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_holm"] = ph
        t["note"] = f"Phase 3b {name}: Holm over {len(tests)} tests; effect = mean(a - b), 15 (fold, seed) pairs"
    return tests


def test_rows(R, specs, metrics, name, label=None):
    out = []
    for a, b in specs:
        for mt in metrics:
            n, st, p, eff = wtest(pair(R, a, b, mt))
            out.append({"comparison": f"3b: {a} vs {b}" if label is None else f"3b: {label(a, b)}", "metric": mt,
                        "test": "Wilcoxon signed-rank", "n_pairs": n, "statistic": st, "p_value": p, "effect": eff})
    return family(out, name)


def within_rows(R, scores, metrics, name, prefix="nick_tumour", where="Nickparvar"):
    out = []
    for mname in R.model.unique():
        g = R[R.model == mname]
        for sc in scores:
            for mt in metrics:
                d = g[f"{prefix}_{sc}_{mt}"].values - g[f"{prefix}_msp_{mt}"].values
                n, st, p, eff = wtest(d)
                out.append({"comparison": f"3b: {mname}: {sc} vs msp ({where})", "metric": mt,
                            "test": "Wilcoxon signed-rank", "n_pairs": n, "statistic": st, "p_value": p,
                            "effect": eff})
    return family(out, name)


def delong_runs(R):
    z = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    strict = pd.read_csv(STRICT).eligible_strict.values
    rows = []
    for r in R.itertuples():
        e = np.load(P3B / r.group / r.backbone / f"main_f{r.fold}_s{r.seed}" / "ext.npz")
        for subset, nick in (("all", z["subset"] == "nick_tumour"), ("strict", (z["subset"] == "nick_tumour") & strict)):
            y = z["label"][nick].astype(int)
            err = e["probs_T"][nick].argmax(1) != y
            d = delong(err, -e["conf_xai"][nick], -e["msp"][nick])
            rows.append({"model": r.model, "fold": r.fold, "seed": r.seed, "subset": subset, "n_errors": int(err.sum()),
                         "auc_lr_xai": d["auc1"], "auc_msp": d["auc2"], "z": d["z"], "p_value": d["p_value"]})
    return pd.DataFrame(rows)


def add_strict(R):
    """Run-level metrics on the strict (leak-free) external images, added to R as *_strict / nick_strict_*
    columns; leaked images split by whether their Figshare twin was a training slice of the run (seen)."""
    z = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    A = pd.read_csv(STRICT)
    assert (A.rel_path.values == z["rel_path"]).all(), "ext_strict.csv is not aligned with ext_256.npz"
    sub, y = z["subset"], z["label"].astype(int)
    ok_s, leak = A.eligible_strict.values, A.leak.values
    nick, notum = sub == "nick_tumour", sub == "nick_notumour"
    ns = nick & ok_s
    for i, r in R.iterrows():
        e = np.load(P3B / r.group / r.backbone / f"main_f{r.fold}_s{r.seed}" / "ext.npz")
        p = e["probs_T"]
        pred = p.argmax(1)
        ok = pred == y
        R.loc[i, "nick_strict_n"] = ns.sum()
        R.loc[i, "nick_strict_acc"] = ok[ns].mean()
        R.loc[i, "nick_strict_macro_f1"] = f1_score(y[ns], pred[ns], average="macro", labels=[0, 1, 2])
        R.loc[i, "nick_strict_ece_after"] = ece(p[ns], y[ns])
        for c, cn in enumerate(("meningioma", "glioma", "pituitary")):
            R.loc[i, f"nick_strict_recall_{cn}"] = ok[ns & (y == c)].mean()
        for nm, sc in (("msp", e["msp"]), ("lr_conf", e["conf_lr"]), ("lr_xai", e["conf_xai"])):
            R.loc[i, f"nick_strict_{nm}_failure_auroc"] = failure_auroc(sc[ns], ok[ns])
            R.loc[i, f"nick_strict_{nm}_aurc"] = aurc(sc[ns], ok[ns])
        keep = e["msp"][ns] >= r.tau_msp
        R.loc[i, "nick_strict_tau_msp_ext_coverage"] = keep.mean()
        R.loc[i, "nick_strict_tau_msp_ext_risk"] = (~ok[ns][keep]).mean() if keep.any() else np.nan
        R.loc[i, "ood_auroc_msp_strict"] = roc_auc_score(np.r_[np.ones(ns.sum()), np.zeros(notum.sum())],
                                                         np.r_[e["msp"][ns], e["msp"][notum]])
        twin = nick & leak & ~A.aug_file.values
        seen, unseen = twin & (A.figshare_fold.values != r.fold), twin & (A.figshare_fold.values == r.fold)
        R.loc[i, "nick_leak_seen_n"], R.loc[i, "nick_leak_unseen_n"] = seen.sum(), unseen.sum()
        R.loc[i, "nick_leak_seen_acc"], R.loc[i, "nick_leak_unseen_acc"] = ok[seen].mean(), ok[unseen].mean()
        bs = ok_s[e["box_idx"]]
        R.loc[i, "box_strict_n"] = bs.sum()
        for mp in ("cam", "gradcam"):
            for q in ("pg", "energy", "iou"):
                R.loc[i, f"box_{mp}_{q}_strict"] = float(e[f"box_{mp}_{q}"][bs].mean())
    return R


def ensemble_strict(E):
    z = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    ok_s = pd.read_csv(STRICT).eligible_strict.values
    sub, y = z["subset"], z["label"].astype(int)
    ns, notum = (sub == "nick_tumour") & ok_s, sub == "nick_notumour"
    for i, r in E.iterrows():
        e = np.load(P3B / "ensemble" / "mobilenetv3_large" / f"main_f{r.fold}" / "ext.npz")
        p = e["probs_T"]
        ok = p.argmax(1) == y
        E.loc[i, "nick_strict_acc"] = ok[ns].mean()
        E.loc[i, "nick_strict_macro_f1"] = f1_score(y[ns], p[ns].argmax(1), average="macro", labels=[0, 1, 2])
        E.loc[i, "nick_strict_ece_after"] = ece(p[ns], y[ns])
        E.loc[i, "nick_strict_msp_failure_auroc"] = failure_auroc(e["msp"][ns], ok[ns])
        E.loc[i, "nick_strict_msp_aurc"] = aurc(e["msp"][ns], ok[ns])
        E.loc[i, "ood_auroc_msp_strict"] = roc_auc_score(np.r_[np.ones(ns.sum()), np.zeros(notum.sum())],
                                                         np.r_[e["msp"][ns], e["msp"][notum]])
    return E


def hamming_strata(R):
    """Accuracy on the Nickparvar subset by perceptual-hash distance to the nearest Figshare slice (all images
    used have distance >= 7; a monotone trend means the 'external' images are still close to Figshare)."""
    z = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    nk = pd.read_csv(ROOT / "data" / "processed" / "external" / "nickparvar_index.csv").set_index("rel_path")
    m = z["subset"] == "nick_tumour"
    y = z["label"][m].astype(int)
    ham = nk.loc[z["rel_path"][m], "figshare_hamming"].values
    leak = pd.read_csv(STRICT).leak.values[m]
    bins = pd.cut(ham, [6, 10, 14, 64], labels=["7–10", "11–14", "≥ 15"])
    rows = []
    for mname, g, bb in MODELS:
        ok = np.mean([np.load(P3B / g / bb / f"main_f{k}_s{s}" / "ext.npz")["probs_T"][m].argmax(1) == y
                      for k in range(1, 6) for s in range(3)], 0)
        for b in bins.categories:
            sel = np.asarray(bins == b)
            rows.append({"model": mname, "hamming_bin": b, "n_images": int(sel.sum()), "acc": float(ok[sel].mean()),
                         "frac_leak": float(leak[sel].mean()), "n_strict": int((sel & ~leak).sum()),
                         "acc_strict": float(ok[sel & ~leak].mean()), "acc_leak": float(ok[sel & leak].mean())})
    return pd.DataFrame(rows)


def box_far(R):
    """Box localisation restricted by perceptual-hash distance to Figshare (bounding-box subset): adds run-level
    columns box_<map>_<metric>_far (Hamming >= 16, i.e. the images least similar to any Figshare slice) to R and
    returns the per-bin table (8-10 / 12-14 / >= 16; hashes of this subset only take even values)."""
    z = np.load(ROOT / "data" / "processed" / "external" / "ext_256.npz")
    sb = pd.read_csv(ROOT / "data" / "processed" / "external" / "sorour_bbox_index.csv").set_index("rel_path")
    leak = pd.read_csv(STRICT).leak.values
    rows = []
    for i, r in R.iterrows():
        e = np.load(P3B / r.group / r.backbone / f"main_f{r.fold}_s{r.seed}" / "ext.npz")
        ham = sb.loc[z["rel_path"][e["box_idx"]], "figshare_hamming"].values
        lk = leak[e["box_idx"]]
        bins = pd.cut(ham, [6, 10, 14, 64], labels=["8–10", "12–14", "≥ 16"])
        for mp in ("cam", "gradcam"):
            for q in ("pg", "energy", "iou"):
                v = pd.Series(e[f"box_{mp}_{q}"])
                R.loc[i, f"box_{mp}_{q}_far"] = float(v[ham >= 16].mean())
                for b_, vv in v.groupby(bins, observed=True):
                    rows.append({"model": r.model, "fold": r.fold, "seed": r.seed, "map": mp, "metric": q,
                                 "hamming_bin": b_, "n_images": len(vv), "value": float(vv.mean()),
                                 "frac_leak": float(lk[np.asarray(bins == b_)].mean())})
    B = pd.DataFrame(rows)
    return B.groupby(["model", "map", "metric", "hamming_bin"], observed=True).agg(
        n_images=("n_images", "first"), frac_leak=("frac_leak", "first"), mean=("value", "mean"),
        sd_runs=("value", "std")).reset_index()


def main():
    R = add_strict(load_runs())
    gpp = P3B / "strict_xai" / "gradcampp_runs.csv"           # run_phase3b_strict_xai.py (GPU), optional
    cols = COLS
    if gpp.exists():
        R = R.merge(pd.read_csv(gpp).drop(columns="n_images"), on=["group", "backbone", "fold", "seed"], how="left")
        cols = COLS + GPP_COLS
    BF = box_far(R)
    BF.to_csv(P3B / "box_hamming_strata.csv", index=False)
    print(BF[(BF["map"] == "cam") & (BF.metric == "pg")].pivot(index="model", columns="hamming_bin", values="mean")
          .round(3))
    H = hamming_strata(R)
    H.to_csv(P3B / "hamming_strata.csv", index=False)
    print(H.pivot(index="model", columns="hamming_bin", values="acc").round(3))
    R.to_csv(P3B / "runs.csv", index=False)
    S = fold_mean_std(R, cols, "model")
    S.to_csv(P3B / "summary.csv", index=False)
    E = pd.DataFrame([json.loads((P3B / "ensemble" / "mobilenetv3_large" / f"main_f{k}" / "summary.json").read_text())
                      for k in range(1, 6)])
    E = ensemble_strict(E)
    E.to_csv(P3B / "ensemble.csv", index=False)
    BM, H2M, RM, BE, H2E = (m[0] for m in MODELS)
    rq1 = [(H2M, BM), (H2E, BE), (H2M, RM)]
    tests = test_rows(R, rq1, ["box_cam_pg", "box_cam_energy", "box_cam_iou"], "RQ1-ext (CAM)")
    tests += test_rows(R, rq1, ["box_gradcam_pg", "box_gradcam_energy", "box_gradcam_iou"], "RQ1-ext (Grad-CAM)")
    tests += test_rows(R, rq1, ["box_cam_pg_far", "box_cam_energy_far", "box_cam_iou_far"],
                       "RQ1-ext far subset (Hamming >= 16, CAM)")
    tests += within_rows(R, ["lr_xai", "lr_conf"], ["failure_auroc", "aurc"], "RQ3-ext")
    tests += test_rows(R, [(H2M, BM), (H2E, BE)], ["nick_tumour_macro_f1", "nick_tumour_ece_after", "ood_auroc_msp"],
                       "CLS-ext")
    # strict (leak-free) subset: post-hoc sensitivity analysis after the final audit
    tests += test_rows(R, rq1, ["box_cam_pg_strict", "box_cam_energy_strict", "box_cam_iou_strict"],
                       "RQ1-ext strict (CAM, leak-free)")
    tests += test_rows(R, rq1, ["box_gradcam_pg_strict", "box_gradcam_energy_strict", "box_gradcam_iou_strict"],
                       "RQ1-ext strict (Grad-CAM, leak-free)")
    if gpp.exists():
        tests += test_rows(R, rq1, GPP_COLS, "RQ1-ext strict (Grad-CAM++, leak-free)")
    tests += within_rows(R, ["lr_xai", "lr_conf"], ["failure_auroc", "aurc"], "RQ3-ext strict (leak-free)",
                         prefix="nick_strict", where="Nickparvar strict")
    tests += test_rows(R, [(H2M, BM), (H2E, BE)], ["nick_strict_acc", "nick_strict_macro_f1", "nick_strict_ece_after",
                                                   "ood_auroc_msp_strict"], "CLS-ext strict (leak-free)")
    T = pd.DataFrame(tests)
    T.to_csv(P3B / "stats_phase3b.csv", index=False)
    D = delong_runs(R)
    D.to_csv(P3B / "delong_phase3b.csv", index=False)

    pd.set_option("display.width", 200)
    print("Phase 3b (mean over folds):")
    for r in S.itertuples():
        print(f"  {r.model:28s} Fig F1 {100 * r.fig_macro_f1_mean:5.1f} -> Nick F1 {100 * r.nick_tumour_macro_f1_mean:5.1f}"
              f" (bbox {100 * r.bbox_tumour_macro_f1_mean:5.1f})  ECE {100 * r.nick_tumour_ece_after_mean:4.1f}"
              f"  CP90 cov {100 * r.nick_tumour_cp10_coverage_mean:4.1f}  box PG {100 * r.box_cam_pg_mean:4.1f}"
              f"  AUROC msp/xai {r.nick_tumour_msp_failure_auroc_mean:.3f}/{r.nick_tumour_lr_xai_failure_auroc_mean:.3f}"
              f"  risk@tau {100 * r.nick_tumour_tau_msp_ext_risk_mean:4.1f}%", flush=True)
    print(f"  ensemble: Nick acc {100 * E.nick_tumour_acc.mean():.1f}  F1 {100 * E.nick_tumour_macro_f1.mean():.1f}  "
          f"AUROC {E.nick_tumour_msp_failure_auroc.mean():.3f}  AURC {100 * E.nick_tumour_msp_aurc.mean():.2f}")
    print(T[["comparison", "metric", "effect", "p_value", "p_holm"]].round(4).to_string())
    print(R.groupby("model", sort=False)[["nick_strict_acc", "nick_strict_macro_f1", "nick_leak_seen_acc",
                                          "nick_leak_unseen_acc", "ood_auroc_msp_strict", "box_cam_pg_strict",
                                          "box_gradcam_pg_strict"]].mean().round(3).to_string())
    print(D.groupby(["model", "subset"])[["p_value", "z"]].apply(lambda g: pd.Series({"sig_better": int(((g.p_value < 0.05) & (g.z > 0)).sum()),
                                                        "sig_worse": int(((g.p_value < 0.05) & (g.z < 0)).sum())})))
    xl = MasterExcelLogger()
    xl.upsert("Stats_Tests", T.to_dict("records"))
    aud = json.loads((LOGS / "eda" / "external_preprocess_audit.json").read_text())
    xl.upsert("Data_Audit", [{"stage": "phase3b_preprocess", "check": k, "value": json.dumps(v, ensure_ascii=False),
                              "expected": "0" if "lost" in k or "empty" in k else "info",
                              "passed": (v == 0) if ("lost" in k or "empty" in k) else True, "note": ""}
                             for k, v in aud.items()])
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

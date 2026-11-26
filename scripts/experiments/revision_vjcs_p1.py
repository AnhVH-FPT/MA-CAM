#!/usr/bin/env python3
"""
revision_vjcs_p1.py - second block of analyses for the VJCS pre-submission review (P1, post hoc, 26/11/2026).
Inference only on the stored RTX 4090 checkpoints (local GPU) or CPU re-analysis of stored logs. No training.

  predcam   Which map does a reader see? For every main run (Baseline / MA-CAM MobileNetV3-L and EfficientNet-B0,
            RRR MobileNetV3-L; 5 folds x seeds 0-2; TEST slices) and per slice:
              * CAM of the TRUE class (as in the paper), CAM of the PREDICTED class (what is shown at deployment),
              * contrastive CAM of the true class, ReLU(CAM_y - max_{k != y} CAM_k) on the 8x8 grid,
              * share of slices whose true-class CAM has no positive value / whose contrastive map is empty,
            scored with src/xai/metrics/localization.slice_metrics (PG, IoU@k, EBPG), split by correct / wrong
            prediction. Output: revision_vjcs/p1_predcam/<group>/<bb>/main_f<k>_s<s>.npz and
            revision_vjcs/pred_class_cam.csv (+ pred_class_cam_runs.csv, one row per run).
  rim_a2    Causal deletions for ablation A2 (MA-CAM with r = 0 px, Phase 3 checkpoints, 15 runs): tumour core,
            peri-tumoural rim (8-30 px) and tumour + rim, each with the same matched same-shape background control
            as Phase 2B / Phase 3 (same regions, same seeds, harmonic inpainting). Compared run by run with the
            Baseline and A3 (published MA-CAM) of the same fold and seed, whose values come from the stored logs
            (xai.npz, p3.npz). Output: revision_vjcs/p1_rim_a2/main_f<k>_s<s>.npz, revision_vjcs/rim_a2.csv,
            revision_vjcs/rim_a2_tests.csv
  abstain   Cross-fitted abstention with few features (CPU). For each model and seed, the TEST slices of the five
            outer folds are pooled (all 3,064 slices, ~150-200 errors instead of ~17 per calibration split); a
            logistic risk model is fitted with 5-fold cross-fitting grouped by PID root and scored out of fold.
            Feature sets: MSP alone (no fit), LR(MSP), LR(MSP + one explanation feature) for each feature,
            LR(MSP, entropy, margin + all five explanation features) (the Phase 2C model). AUROC of failure
            detection is computed within each cross-fitting fold and averaged (out-of-fold scores of different fitted
            models are not on one scale); patient-root cluster bootstrap (1,000x) of the AUROC difference to MSP.
            Output: revision_vjcs/abstain_crossfit.csv, revision_vjcs/abstain_crossfit_runs.csv
Usage:  PYTHONIOENCODING=utf-8 python -u scripts/experiments/revision_vjcs_p1.py [predcam rim_a2 abstain]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.progress import Progress  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "revision_vjcs"
RUNS = [("baselines_4090", "mobilenetv3_large"), ("h2", "mobilenetv3_large"), ("rrr", "mobilenetv3_large"),
        ("baselines_4090", "efficientnet_b0"), ("h2", "efficientnet_b0")]
LABEL = {"baselines_4090": "Baseline", "h2": "MA-CAM", "rrr": "RRR"}
BS = 64
TODO = [(k, s) for k in range(1, 6) for s in range(3)]
N_BOOT = 1000


# ----------------------------------------------------------------------------------------------- predcam
@torch.no_grad()
def _all_cams(model, x):
    from src.xai.methods.attributions import core
    c = core(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, f8 = c(x.contiguous(memory_format=torch.channels_last), return_features=True)
    return logits.float(), c.cam(f8.float()).float()           # [B,K], [B,K,8,8] before ReLU


def _up(m, hw):
    return F.interpolate(m.unsqueeze(1), size=hw, mode="bilinear", align_corners=False).squeeze(1)


def predcam():
    from scripts.experiments.run_phase2b_xai import load
    from src.datasets.h2_data import H2Data
    from src.xai.metrics.localization import slice_metrics
    dev = "cuda"
    data = H2Data("main", device=dev)
    base = OUT / "p1_predcam"
    todo = [(g, bb, k, s) for g, bb in RUNS for k, s in TODO]
    done = sum((base / g / bb / f"main_f{k}_s{s}.npz").exists() for g, bb, k, s in todo)
    bar = Progress(len(todo), already_done=done)
    print(f"==== predcam: {len(todo)} runs ({done} done)", flush=True)
    for g, bb, k, s in todo:
        f = base / g / bb / f"main_f{k}_s{s}.npz"
        if f.exists():
            continue
        model = load(g, bb, k, s, dev)
        idx = data.indices(k, "test")
        res = {}
        for b0 in range(0, len(idx), BS):
            x, y, t, _ = data.batch(idx[b0:b0 + BS])
            logits, cams = _all_cams(model, x)
            yh = logits.argmax(1)
            ar = torch.arange(len(y), device=y.device)
            c_true, c_pred = cams[ar, y], cams[ar, yh]
            other = cams.clone()
            other[ar, y] = -torch.inf
            contr = c_true - other.amax(1)
            maps = {"true": F.relu(c_true), "pred": F.relu(c_pred), "contr": F.relu(contr)}
            for name, m in maps.items():
                met = slice_metrics(_up(m, x.shape[-2:]), t)
                for q, v in met.items():
                    res.setdefault(f"{name}_{q}", []).append(v)
                res.setdefault(f"{name}_empty", []).append((m.flatten(1).amax(1) <= 0).cpu().numpy())
            res.setdefault("pred", []).append(yh.cpu().numpy())
        arr = {q: np.concatenate(v).astype(np.float32) for q, v in res.items()}
        arr["y"], arr["slice_id"] = data.labels_np[idx].astype(np.int8), data.slice_id[idx].astype(np.int32)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arr)
        del model
        torch.cuda.empty_cache()
        bar.step(f"{g}/{bb}/main_f{k}_s{s}")
    # ---- summary
    rows = []
    for g, bb in RUNS:
        for k, s in TODO:
            z = np.load(base / g / bb / f"main_f{k}_s{s}.npz")
            ok = z["pred"] == z["y"]
            r = {"group": g, "model": LABEL[g], "backbone": bb, "fold": k, "seed": s, "n": len(ok),
                 "n_wrong": int((~ok).sum())}
            for name in ("true", "pred", "contr"):
                for q in ("pg", "iou", "ebpg", "empty"):
                    v = z[f"{name}_{q}"]
                    r[f"{name}_{q}_all"] = float(v.mean())
                    r[f"{name}_{q}_correct"] = float(v[ok].mean())
                    r[f"{name}_{q}_wrong"] = float(v[~ok].mean()) if (~ok).any() else np.nan
            rows.append(r)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "pred_class_cam_runs.csv", index=False)
    num = [c for c in runs.columns if c.endswith(("_all", "_correct", "_wrong"))]
    agg = runs.groupby(["model", "backbone"], sort=False)[num].mean().reset_index()
    agg.insert(2, "n_runs", runs.groupby(["model", "backbone"], sort=False).size().values)
    agg.insert(3, "n_wrong_total", runs.groupby(["model", "backbone"], sort=False).n_wrong.sum().values)
    # slice-pooled PG of wrong predictions (few per run, so pooling is more stable than the run mean)
    pooled = []
    for (m, bb), grp in runs.groupby(["model", "backbone"], sort=False):
        acc = {f"{n}_pg_wrong_pooled": [] for n in ("true", "pred", "contr")}
        for _, r in grp.iterrows():
            z = np.load(base / r.group / bb / f"main_f{r.fold}_s{r.seed}.npz")
            w = z["pred"] != z["y"]
            for n in ("true", "pred", "contr"):
                acc[f"{n}_pg_wrong_pooled"].append(z[f"{n}_pg"][w])
        pooled.append({q: float(np.concatenate(v).mean()) for q, v in acc.items()})
    agg = pd.concat([agg, pd.DataFrame(pooled)], axis=1)
    agg.to_csv(OUT / "pred_class_cam.csv", index=False)
    print(agg[["model", "backbone", "n_wrong_total", "true_pg_all", "pred_pg_all", "contr_pg_all",
               "true_pg_correct", "pred_pg_wrong_pooled", "true_pg_wrong_pooled", "contr_ebpg_all",
               "true_ebpg_all", "contr_empty_all"]].round(3).to_string(), flush=True)


# ----------------------------------------------------------------------------------------------- rim_a2
def _load_a2(k, s, dev):
    from src.models.h2.h2_model import H2Model
    m = H2Model("mobilenetv3_large", pretrained=False)
    ck = torch.load(ROOT / "outputs" / "checkpoints" / "phase3" / "mobilenetv3_large" / f"main_f{k}_s{s}_A2" /
                    "best_model.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["variant"] == "A2" and ck["config"]["radius"] == 0
    m.load_state_dict(ck["model_state"])
    m = m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def rim_a2():
    import scripts.experiments.run_phase3_inference as p3
    from scripts.experiments.run_phase2b_xai import interventions
    from src.datasets.h2_data import H2Data
    from src.utils.seed import set_seed
    from src.xai.metrics.faithfulness import harmonic_inpaint, p_true
    dev = "cuda"
    data = H2Data("main", device=dev)
    p3.build_regions()
    reg = p3.Regions(data)
    base = OUT / "p1_rim_a2"
    done = sum((base / f"main_f{k}_s{s}.npz").exists() for k, s in TODO)
    bar = Progress(len(TODO), already_done=done)
    print(f"==== rim_a2: {len(TODO)} runs ({done} done)", flush=True)
    for k, s in TODO:
        f = base / f"main_f{k}_s{s}.npz"
        if f.exists():
            continue
        set_seed(0, deterministic=False)
        model = _load_a2(k, s, dev)
        idx = data.indices(k, "test")
        xt_all, xb_all, _ = interventions(data, idx)          # tumour core and its control (Phase 2B regions)
        res = {q: [] for q in ("p_orig", "p_tumor", "p_tumor_ctrl", "p_rim", "p_rim_ctrl", "p_tr", "p_tr_ctrl")}
        for b0 in range(0, len(idx), BS):
            bi = idx[b0:b0 + BS]
            sl = slice(b0, b0 + BS)
            x, y, _, _ = data.batch(bi)
            res["p_orig"].append(p_true(model, x, y).cpu().numpy())
            res["p_tumor"].append(p_true(model, xt_all[sl], y).cpu().numpy())
            res["p_tumor_ctrl"].append(p_true(model, xb_all[sl], y).cpu().numpy())
            for name, key in (("p_rim", "rim"), ("p_rim_ctrl", "rim_ctrl"), ("p_tr", "tr"), ("p_tr_ctrl", "tr_ctrl")):
                res[name].append(p_true(model, harmonic_inpaint(x, reg.get(bi, key, x.device)), y).cpu().numpy())
        arr = {q: np.concatenate(v).astype(np.float32) for q, v in res.items()}
        arr["slice_id"], arr["y"] = data.slice_id[idx].astype(np.int32), data.labels_np[idx].astype(np.int8)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arr)
        del model, xt_all, xb_all
        torch.cuda.empty_cache()
        bar.step(f"A2 main_f{k}_s{s}")
    _rim_summary(base)


def _run_effects(k, s, group):
    """-> dict of mean drops (pp) for one run: core, core control, rim, rim control, tumour+rim, its control."""
    if group == "A2":
        z = np.load(OUT / "p1_rim_a2" / f"main_f{k}_s{s}.npz")
        po, pt, pb = z["p_orig"], z["p_tumor"], z["p_tumor_ctrl"]
        q = z
    else:
        g = {"Baseline": "baselines_4090", "A3": "h2"}[group]
        x = np.load(LOGS / "xai" / g / "mobilenetv3_large" / f"main_f{k}_s{s}" / "xai.npz")
        q = np.load(LOGS / "phase3_inference" / g / "mobilenetv3_large" / f"main_f{k}_s{s}" / "p3.npz")
        assert (x["slice_id"] == q["slice_id"]).all()
        po, pt, pb = x["p_orig"], x["p_tumor_removed"], x["p_bg_removed"]
    d = lambda a, b: 100 * float(np.mean(a - b))     # noqa: E731
    return {"core": d(po, pt), "core_ctrl": d(po, pb), "rim": d(q["p_orig"], q["p_rim"]),
            "rim_ctrl": d(q["p_orig"], q["p_rim_ctrl"]), "tr": d(q["p_orig"], q["p_tr"]),
            "tr_ctrl": d(q["p_orig"], q["p_tr_ctrl"])}


def _rim_summary(base):
    rows = [{"model": g, "fold": k, "seed": s, **_run_effects(k, s, g)} for g in ("Baseline", "A3", "A2")
            for k, s in TODO]
    df = pd.DataFrame(rows)
    for reg in ("core", "rim", "tr"):
        df[f"{reg}_corr"] = df[reg] - df[f"{reg}_ctrl"]
    agg = df.groupby("model", sort=False).mean(numeric_only=True).drop(columns=["fold", "seed"]).reset_index()
    agg.to_csv(OUT / "rim_a2.csv", index=False)
    tests = []
    for a, b in (("A2", "Baseline"), ("A3", "Baseline"), ("A2", "A3")):
        for reg in ("core", "rim", "tr"):
            da = df[df.model == a].sort_values(["fold", "seed"])[f"{reg}_corr"].values
            db = df[df.model == b].sort_values(["fold", "seed"])[f"{reg}_corr"].values
            diff = da - db
            tests.append({"comparison": f"{a} - {b}", "region": reg, "n_pairs": len(diff),
                          "mean_diff_pp": float(diff.mean()), "sd_pp": float(diff.std(ddof=1)),
                          "wilcoxon_p": float(st.wilcoxon(diff).pvalue), "n_positive": int((diff > 0).sum())})
    tests = pd.DataFrame(tests)
    fam = tests.comparison != "A2 - A3"                           # Holm within the four vs-Baseline tests of rim/tr
    for m in (fam,):
        p = tests.loc[m, "wilcoxon_p"].values
        order = np.argsort(p)
        adj = np.empty_like(p)
        run = 0.0
        for rnk, i in enumerate(order):
            run = max(run, min(1.0, (len(p) - rnk) * p[i]))
            adj[i] = run
        tests.loc[m, "holm_p_vs_baseline_family"] = adj
    tests.to_csv(OUT / "rim_a2_tests.csv", index=False)
    print(agg.round(2).to_string(), flush=True)
    print(tests.round(4).to_string(), flush=True)


# ----------------------------------------------------------------------------------------------- abstain
def _auroc(score_ok, ok):
    """AUROC of a confidence score for separating correct (positive) from wrong predictions (rank formula)."""
    n1 = int(ok.sum())
    n0 = len(ok) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = st.rankdata(score_ok)
    return float((r[ok].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _fold_auroc(score_ok, ok, fold, ii=None):
    """Mean of the AUROCs within the cross-fitting folds. Out-of-fold scores of different folds come from
    different fitted models and are not on one scale, so they are not ranked against each other."""
    if ii is None:
        ii = np.arange(len(ok))
    f = fold[ii]
    return float(np.nanmean([_auroc(score_ok[ii][f == j], ok[ii][f == j]) for j in range(5)]))


def abstain():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.uncertainty.risk_features import FEATURES
    meta = pd.read_csv(ROOT / "data" / "processed" / "inner_splits.csv", dtype={"pid": str, "pid_root": str})
    root = dict(zip(meta.slice_id.values, meta.pid_root.values))
    groups = RUNS
    sets = {"MSP": None, "LR(MSP)": ["msp"]}
    sets.update({f"LR(MSP+{f})": ["msp", f] for f in FEATURES})
    sets["LR(all 8, Phase 2C)"] = ["msp", "entropy", "margin"] + list(FEATURES)
    rows, boots = [], []
    rng = np.random.default_rng(0)
    bar = Progress(len(groups) * 3, unit="seed")
    for g, bb in groups:
        for s in range(3):
            parts = []
            for k in range(1, 6):
                z = np.load(LOGS / "uncertainty" / g / bb / f"main_f{k}_s{s}" / "unc.npz", allow_pickle=True)
                p = z["probs_T"].astype(np.float64)
                srt = np.sort(p, 1)
                d = pd.DataFrame(z["feats"], columns=list(FEATURES))
                d["msp"] = srt[:, -1]
                d["entropy"] = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
                d["margin"] = srt[:, -1] - srt[:, -2]
                d["ok"] = p.argmax(1) == z["y"].astype(int)
                d["slice_id"] = z["slice_id"]
                parts.append(d)
            d = pd.concat(parts, ignore_index=True)
            d["root"] = d.slice_id.map(root)
            assert d.root.notna().all() and len(d) == 3064
            ok, grp = d.ok.values, d.root.values
            splits = list(GroupKFold(5).split(d, groups=grp))
            fold = np.zeros(len(d), dtype=int)
            for j, (_, te) in enumerate(splits):
                fold[te] = j
            scores = {}
            for name, cols in sets.items():
                if cols is None:
                    scores[name] = d.msp.values
                    continue
                oof = np.zeros(len(d))
                for tr, te in splits:
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                           max_iter=2000))
                    m.fit(d.loc[tr, cols].values, (~ok[tr]).astype(int))
                    oof[te] = -m.predict_proba(d.loc[te, cols].values)[:, 1]
                scores[name] = oof
            r = {"group": g, "model": LABEL[g], "backbone": bb, "seed": s, "n": len(d), "n_errors": int((~ok).sum())}
            r.update({name: _fold_auroc(sc, ok, fold) for name, sc in scores.items()})
            rows.append(r)
            # cluster bootstrap over PID roots: AUROC(set) - AUROC(MSP)
            uniq = np.unique(grp)
            pos = {u: np.flatnonzero(grp == u) for u in uniq}
            for b in range(N_BOOT):
                ii = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
                a0 = _fold_auroc(scores["MSP"], ok, fold, ii)
                boots.append({"model": LABEL[g], "backbone": bb, "seed": s, "b": b,
                              **{name: _fold_auroc(sc, ok, fold, ii) - a0 for name, sc in scores.items()
                                 if name != "MSP"}})
            bar.step(f"{g}/{bb}/s{s}")
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "abstain_crossfit_runs.csv", index=False)
    bt = pd.DataFrame(boots)
    names = [n for n in sets if n != "MSP"]
    out = []
    for (m, bb), grp_ in runs.groupby(["model", "backbone"], sort=False):
        r = {"model": m, "backbone": bb, "n_seeds": len(grp_), "errors_per_seed": float(grp_.n_errors.mean()),
             "auroc_MSP": float(grp_["MSP"].mean())}
        b = bt[(bt.model == m) & (bt.backbone == bb)].groupby("b")[names].mean()      # seed-averaged difference
        for n in names:
            r[f"auroc_{n}"] = float(grp_[n].mean())
            r[f"diff_{n}"] = float((grp_[n] - grp_["MSP"]).mean())
            r[f"ci_lo_{n}"], r[f"ci_hi_{n}"] = (float(v) for v in np.nanpercentile(b[n].values, [2.5, 97.5]))
        out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(OUT / "abstain_crossfit.csv", index=False)
    show = ["model", "backbone", "errors_per_seed", "auroc_MSP", "auroc_LR(MSP)", "auroc_LR(MSP+cam_entropy)",
            "auroc_LR(all 8, Phase 2C)", "diff_LR(all 8, Phase 2C)", "ci_lo_LR(all 8, Phase 2C)",
            "ci_hi_LR(all 8, Phase 2C)"]
    print(out[[c for c in show if c in out.columns]].round(4).to_string(), flush=True)
    best = {n: out[f"diff_{n}"].round(4).tolist() for n in names}
    print(best, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    which = sys.argv[1:] or ["predcam", "rim_a2", "abstain"]
    for w in which:
        {"predcam": predcam, "rim_a2": rim_a2, "abstain": abstain}[w]()
    print(f"==== done in {time.time() - t0:.0f}s", flush=True)

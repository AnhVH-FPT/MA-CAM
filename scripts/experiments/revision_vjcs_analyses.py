#!/usr/bin/env python3
"""
revision_vjcs_analyses.py - extra analyses requested by the pre-submission review for VJCS (post hoc, 26/11/2026).
No training. Everything is computed from saved data, per-slice logs and stored predictions.

  refs      Reference maps for the localization metrics on all 3,064 Figshare slices (256 x 256, same metric code
            as the paper, src/xai/metrics/localization.slice_metrics):
              * chance (analytic): a random pixel of the head mask; PG = |D_8(M) & H| / |H|, EBPG = |M & H| / |H|,
                IoU@k of k random head pixels (expected value);
              * random 8x8 map: U(0,1) on the 8x8 CAM grid, bilinear upsampling (10 draws per slice);
              * centre map: Gaussian (sigma 32 px) at the image centre;
              * class-location prior: mean tumour mask of the true class over the four training folds of the
                outer fold (no test slice used), at 256 px and pooled to the 8x8 grid;
              * oracle 8x8 / 16x16: the true mask area-pooled to the CAM grid and upsampled like a CAM (ceiling
                for a map of that resolution); oracle 8x8 of the 30-px dilated mask (the training target).
            Model rows (Baseline / MA-CAM / RRR, RTX 4090, seeds 0-2) come from the per-slice logs xai.npz.
            Output: revision_vjcs/localization_references.csv (overall and per class).
  boxmask   How different the alignment targets of a pixel mask and its bounding box are after dilation and
            area pooling: pixel IoU of D_r(M) and D_r(B) (equal to the soft IoU of the pooled grid targets, since
            D_r(M) lies inside D_r(B)), and the alignment loss that a CAM optimal for one target receives under the other target,
            for r = 0 and r = 30 px; overall, per class and per tumour-size tercile.
            Output: revision_vjcs/box_vs_mask_targets.csv
  stats     Non-inferiority bounds at both one-sided 95 % and 97.5 %, at delta = 2 and 1 pp, for every NI
            comparison in the paper; equivalence (TOST, margin +-2 pp of Pointing Game, declared post hoc) for the
            ablation variants (run level, 15 pairs, paired t 90 % CI) and for boxes vs masks / partial budgets
            (patient-cluster bootstrap 90 % CI from stats_cluster.py).
            Output: revision_vjcs/noninferiority_sensitivity.csv, revision_vjcs/equivalence_tost.csv
  external  Leakage-free Nickparvar images (373) and box images (159): recall per class, confusion matrices and an
            image-level analysis (per image, correctness averaged over the 15 runs of each arm; image bootstrap
            10,000x and sign-flip permutation) for MA-CAM vs Baseline; overlap of the two leakage-free sets and the
            exclusion flow of the audit. Output: revision_vjcs/external_*.csv
Usage:  python -u scripts/experiments/revision_vjcs_analyses.py [refs boxmask stats external]   (default: all)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.h2.align_loss import dilate, to_grid  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.xai.metrics.localization import slice_metrics  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "revision_vjcs"
PROC = ROOT / "data" / "processed"
CLASSES = ("Meningioma", "Glioma", "Pituitary")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MB, EB = "mobilenetv3_large", "efficientnet_b0"
NB = 10000


def load_figshare():
    z = np.load(PROC / "h2_256.npz")
    sp = pd.read_csv(PROC / "inner_splits.csv").set_index("slice_id").loc[z["slice_id"]]
    return z, sp


def up(grid, size=256):
    return F.interpolate(grid.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False).squeeze(1)


def metrics_of(maps, tumor):
    """maps [N,H,W] >= 0 (torch), tumor bool [N,H,W] -> dict of numpy [N]."""
    out = {k: [] for k in ("iou", "pg", "ebpg")}
    for s in range(0, len(maps), 64):
        m = slice_metrics(maps[s:s + 64].to(DEV), tumor[s:s + 64].unsqueeze(1).to(DEV))
        for k in out:
            out[k].append(m[k])
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------ refs
def refs():
    z, sp = load_figshare()
    tumor = torch.as_tensor(z["tumor"])
    head = torch.as_tensor(z["head"])
    y = z["label"].astype(int)
    fold = sp["fold"].values
    N = len(y)
    rows, per = [], {}

    # analytic chance: a random head pixel
    tf, hf = tumor.float().unsqueeze(1), head.float()
    near = dilate(tf.to(DEV), 8).squeeze(1).cpu()
    H = hf.sum((1, 2)).clamp_min(1)
    pg_c = (near * hf).sum((1, 2)) / H
    eb_c = (tumor.float() * hf).sum((1, 2)) / H
    k = tumor.float().sum((1, 2))
    inter = k * eb_c                                     # expected overlap of k random head pixels
    iou_c = inter / (2 * k - inter).clamp_min(1)
    per["Chance (random head pixel, analytic)"] = {"iou": iou_c.numpy(), "pg": pg_c.numpy(), "ebpg": eb_c.numpy()}

    todo = ["random8", "centre", "prior", "prior8", "oracle8", "oracle16", "oracle8_d30", "oracle_box"]
    bar = Progress(total=len(todo), unit="map")

    rng = np.random.default_rng(20261126)
    acc = None
    for d in range(10):
        g = torch.as_tensor(rng.random((N, 8, 8)), dtype=torch.float32)
        m = metrics_of(up(g), tumor)
        acc = m if acc is None else {kk: acc[kk] + m[kk] for kk in acc}
    per["Random 8x8 map (10 draws)"] = {kk: v / 10 for kk, v in acc.items()}
    bar.step("random 8x8")

    yy, xx = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
    g = torch.exp(-((yy - 127.5) ** 2 + (xx - 127.5) ** 2) / (2 * 32.0 ** 2))
    per["Centre map (Gaussian, sigma 32 px)"] = metrics_of(g.expand(N, -1, -1).contiguous(), tumor)
    bar.step("centre")

    prior = torch.zeros(N, 256, 256)
    for f in range(1, 6):
        te, tr = fold == f, fold != f
        for c in range(3):
            pc = tumor[torch.as_tensor(tr & (y == c))].float().mean(0)
            prior[torch.as_tensor(te & (y == c))] = pc
    per["Class-location prior (256 px)"] = metrics_of(prior, tumor)
    bar.step("prior")
    per["Class-location prior (8x8 grid)"] = metrics_of(up(to_grid(prior.unsqueeze(1), (8, 8))), tumor)
    bar.step("prior 8x8")
    per["Oracle: true mask on 8x8 grid"] = metrics_of(up(to_grid(tf, (8, 8))), tumor)
    bar.step("oracle 8x8")
    per["Oracle: true mask on 16x16 grid"] = metrics_of(up(to_grid(tf, (16, 16))), tumor)
    bar.step("oracle 16x16")
    d30 = torch.cat([dilate(tf[s:s + 256].to(DEV), 30).cpu() for s in range(0, N, 256)])
    per["Oracle: 30-px dilated mask on 8x8 grid (training target)"] = metrics_of(up(to_grid(d30, (8, 8))), tumor)
    bar.step("oracle 8x8 d30")
    bx = boxes_of(tumor).float().unsqueeze(1)
    per["Oracle: bounding box on 8x8 grid"] = metrics_of(up(to_grid(bx, (8, 8))), tumor)
    b30 = torch.cat([dilate(bx[s:s + 256].to(DEV), 30).cpu() for s in range(0, N, 256)])
    per["Oracle: 30-px dilated box on 8x8 grid (box training target)"] = metrics_of(up(to_grid(b30, (8, 8))), tumor)
    bar.step("oracle box 8x8")

    # trained models (RTX 4090, seeds 0-2): per-slice CAM metrics from the XAI logs
    sid_order = pd.Series(np.arange(N), index=z["slice_id"])
    for lab, grp, bb in (("Baseline (MobileNetV3-L)", "baselines_4090", MB), ("MA-CAM (MobileNetV3-L)", "h2", MB),
                         ("RRR (MobileNetV3-L)", "rrr", MB), ("Baseline (EfficientNet-B0)", "baselines_4090", EB),
                         ("MA-CAM (EfficientNet-B0)", "h2", EB)):
        acc = {kk: np.zeros(N) for kk in ("iou", "pg", "ebpg")}
        for s in range(3):
            for f in range(1, 6):
                x = np.load(LOGS / "xai" / grp / bb / f"main_f{f}_s{s}" / "xai.npz")
                ii = sid_order.loc[x["slice_id"]].values
                for kk in acc:
                    acc[kk][ii] += x[f"cam_{kk}"] / 3
        per[lab] = acc

    for name, m in per.items():
        for cls, sel in [("All", np.ones(N, bool))] + [(c, y == i) for i, c in enumerate(CLASSES)]:
            rows.append({"map": name, "class": cls, "n_slices": int(sel.sum()),
                         **{f"{kk}_pct": 100 * float(np.mean(m[kk][sel])) for kk in ("iou", "pg", "ebpg")}})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "localization_references.csv", index=False)
    print(R[R["class"] == "All"].round(1).to_string(index=False))
    print(R.pivot(index="map", columns="class", values="pg_pct").round(1).to_string())


# ------------------------------------------------------------------ boxmask
def boxes_of(t):
    out = torch.zeros_like(t)
    for i in range(t.shape[0]):
        ys, xs = torch.nonzero(t[i], as_tuple=True)
        if len(ys):
            out[i, ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return out


def boxmask():
    z, _ = load_figshare()
    tumor = torch.as_tensor(z["tumor"])
    y = z["label"].astype(int)
    box = boxes_of(tumor)
    area = tumor.float().sum((1, 2)).numpy()
    ratio = box.float().sum((1, 2)).numpy() / np.maximum(area, 1)
    terc = pd.qcut(area, 3, labels=["small", "medium", "large"]).astype(str)
    cols = {"box_to_mask_area": ratio}
    for r in (0, 30):
        dm, db = [], []
        for s in range(0, len(y), 256):
            dm.append(dilate(tumor[s:s + 256].unsqueeze(1).to(DEV), r).cpu())
            db.append(dilate(box[s:s + 256].unsqueeze(1).to(DEV), r).cpu())
        dm, db = torch.cat(dm), torch.cat(db)
        inter, union = (dm * db).sum((1, 2, 3)), ((dm + db) > 0).float().sum((1, 2, 3))
        cols[f"pixel_iou_r{r}"] = (inter / union.clamp_min(1)).numpy()
        # (the soft IoU of the area-pooled targets equals the pixel IoU because D_r(M) is inside D_r(B))
        for h in (8, 16):
            gm, gb = to_grid(dm, (h, h)), to_grid(db, (h, h))
            # a CAM whose positive energy is spread as the box target, scored by the mask-target loss (and vice versa)
            cols[f"grid{h}_loss_boxmap_on_mask_r{r}"] = (1 - (gb * gm).sum((1, 2)) / gb.sum((1, 2)).clamp_min(1e-9)).numpy()
            cols[f"grid{h}_loss_maskmap_on_mask_r{r}"] = (1 - (gm * gm).sum((1, 2)) / gm.sum((1, 2)).clamp_min(1e-9)).numpy()
    D = pd.DataFrame(cols)
    D["class"] = [CLASSES[i] for i in y]
    D["size"] = terc
    rows = []
    for key, sel in ([("All", np.ones(len(D), bool))] + [(c, (D["class"] == c).values) for c in CLASSES]
                     + [(f"{t} tumours", (D["size"] == t).values) for t in ("small", "medium", "large")]):
        d = D[sel]
        row = {"subset": key, "n_slices": int(sel.sum()), "median_tumour_area_px": float(np.median(area[sel]))}
        for c in cols:
            row[f"{c}_mean"] = float(d[c].mean())
            row[f"{c}_median"] = float(d[c].median())
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "box_vs_mask_targets.csv", index=False)
    show = ["subset", "n_slices", "box_to_mask_area_mean", "pixel_iou_r0_mean", "pixel_iou_r30_mean",
            "grid8_loss_boxmap_on_mask_r0_mean", "grid8_loss_maskmap_on_mask_r0_mean",
            "grid8_loss_boxmap_on_mask_r30_mean", "grid8_loss_maskmap_on_mask_r30_mean"]
    print(R[show].round(3).to_string(index=False))


# ------------------------------------------------------------------ stats
def preds_df(group, bb, tag):
    """Pooled test predictions of the five folds -> DataFrame indexed by slice_id (pid, y, pred)."""
    parts = []
    for f in range(1, 6):
        zz = np.load(LOGS / group / bb / tag.format(k=f) / "preds.npz", allow_pickle=True)
        parts.append(pd.DataFrame({"slice_id": zz["test_slice_id"], "pid": zz["test_pid"], "y": zz["test_y"].astype(int),
                                   "pred": zz["test_logits"].argmax(1)}))
    return pd.concat(parts).set_index("slice_id").sort_index()


def f1_boot(a, b, seed=20261126):
    """Patient-cluster bootstrap of slice Macro-F1(a) - Macro-F1(b) for ONE seed -> (effect, boot array)."""
    codes, uniq = pd.factorize(a.pid.values)
    P = len(uniq)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(P, np.full(P, 1 / P), size=NB).astype(float)

    def conf(df):
        c = np.zeros((P, 9))
        np.add.at(c, (codes, df.y.values * 3 + df.pred.values), 1.0)
        return c

    def f1(C):
        C = C.reshape(*C.shape[:-1], 3, 3)
        tp = np.diagonal(C, axis1=-2, axis2=-1)
        pr, rc = tp / np.maximum(C.sum(-2), 1e-12), tp / np.maximum(C.sum(-1), 1e-12)
        return np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-12), axis=-1)

    ca, cb = conf(a), conf(b)
    return float(f1(ca.sum(0)) - f1(cb.sum(0))), f1(W @ ca) - f1(W @ cb)


def stats():
    rows = []

    def add(fam, name, method, eff, lb95, lb975, declared):
        rows.append({"family": fam, "comparison": name, "method": method, "effect_pp": eff,
                     "lower_95_pp": lb95, "lower_975_pp": lb975, "declared_level": declared,
                     **{f"NI_d{d}_at_{lv}": bool(v > -d) for d in (2, 1) for lv, v in (("95", lb95), ("975", lb975))}})

    # RTX 4090 per-seed patient bootstrap (paper Table 7), recomputed with 10,000 resamples
    specs = [("MNv3-L, cvind folds", ("h2", MB, "main_f{k}_s%d"), ("baselines_4090", MB, "main_f{k}_s%d")),
             ("MNv3-L, PID-root folds", ("phase3_rootpid", MB, "root_f{k}_s%d_A3_root"),
              ("phase3_rootpid", MB, "root_f{k}_s%d_A1_root")),
             ("EffB0, cvind folds", ("h2", EB, "main_f{k}_s%d"), ("baselines_4090", EB, "main_f{k}_s%d"))]
    for name, A, B in specs:
        for s in range(3):
            a = preds_df(A[0], A[1], A[2] % s)
            b = preds_df(B[0], B[1], B[2] % s)
            assert a.index.equals(b.index)
            e, boot = f1_boot(a, b)
            add("RTX 4090 per seed (Table 7)", f"{name}, seed {s}", "patient bootstrap 10,000x",
                100 * e, 100 * np.percentile(boot, 5), 100 * np.percentile(boot, 2.5), "97.5 % (post hoc margin)")

    # RTX 5090 E1 / E4 / E9: one-sided t bound over seed means (declared in amendments 02c / 02e)
    X = pd.read_csv(LOGS / "x5090" / "x5090_runs.csv")
    for name, ca, cb, seeds in (("E1: MA-CAM vs Baseline (MNv3-L)", "MA-CAM (MobileNetV3-L)", "Baseline (MobileNetV3-L)", range(10)),
                                ("E4: MA-CAM vs Baseline (ResNet-50)", "MA-CAM (ResNet-50)", "Baseline (ResNet-50)", range(5)),
                                ("E9: MA-CAM vs Baseline (MNv3-L, 512 px)", "MA-CAM (MobileNetV3-L), 512 px", "Baseline (MobileNetV3-L), 512 px", range(3)),
                                ("E9: MA-CAM vs Baseline (ResNet-50, 512 px)", "MA-CAM (ResNet-50), 512 px", "Baseline (ResNet-50), 512 px", range(3)),
                                ("E6: boxes 100% vs Baseline (MNv3-L)", "MA-CAM, box masks (100 %)", "Baseline (MobileNetV3-L)", range(5))):
        da = X[X.config == ca].groupby("seed").slice_macro_f1.mean()
        db = X[X.config == cb].groupby("seed").slice_macro_f1.mean()
        d = 100 * (da - db).loc[list(seeds)].values
        assert len(d) == len(list(seeds)), (name, len(d))
        m, se, n = d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)
        add("RTX 5090 run level", name, f"one-sided t over {n} seed means", m,
            m - st.t.ppf(0.95, n - 1) * se, m - st.t.ppf(0.975, n - 1) * se, "95 % (pre-declared)")

    # patient-cluster analysis (Table 15): needs the 2.5 % column written by stats_cluster.py
    C = pd.read_csv(LOGS / "stats_cluster" / "cluster_tests.csv")
    for _, r in C[C.metric == "slice Macro-F1"].iterrows():
        add(f"{r.family} patient cluster", r.comparison, "patient-cluster bootstrap 10,000x", r.effect_pp,
            r.ni_lower_95, r.ci_low, "95 % (post hoc analysis)")   # ci_low = 2.5th percentile
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "noninferiority_sensitivity.csv", index=False)
    print(R.drop(columns=["method"]).round(2).to_string(index=False))

    # equivalence (TOST, +-2 pp PG): run level for the ablation variants
    A = pd.read_csv(LOGS / "phase3" / "ablation_runs.csv")
    piv = A.pivot_table(index=["fold", "seed"], columns="config_id", values="xai_pg")
    eq = []
    for a, b in (("A2", "A3"), ("A3_nowarmup", "A3"), ("A3_cam8", "A3")):
        d = 100 * (piv[a] - piv[b]).values
        m, se, n = d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)
        lo, hi = m - st.t.ppf(0.95, n - 1) * se, m + st.t.ppf(0.95, n - 1) * se
        p_tost = max(st.t.sf((m + 2) / se, n - 1), st.t.cdf((m - 2) / se, n - 1))
        eq.append({"comparison": f"{a} - {b} (CAM PG, RTX 4090)", "unit": f"{n} (fold, seed) pairs, paired t",
                   "effect_pp": m, "ci90_low": lo, "ci90_high": hi, "margin_pp": 2.0, "p_tost": p_tost,
                   "equivalent": bool(lo > -2 and hi < 2)})
    for _, r in C[C.metric == "CAM Pointing Game"].iterrows():
        if not any(s in r.comparison for s in ("vs all masks", "boxes 100% vs masks", "boxes 25% vs masks")):
            continue
        lo, hi = r.get("ci90_low", np.nan), r.get("ci90_high", np.nan)
        eq.append({"comparison": f"{r.comparison} (CAM PG, RTX 5090)", "unit": "233 patients, cluster bootstrap",
                   "effect_pp": r.effect_pp, "ci90_low": lo, "ci90_high": hi, "margin_pp": 2.0, "p_tost": np.nan,
                   "equivalent": bool(lo > -2 and hi < 2)})
    E = pd.DataFrame(eq)
    E.to_csv(OUT / "equivalence_tost.csv", index=False)
    print(E.round(3).to_string(index=False))


# ------------------------------------------------------------------ external
def external():
    z = np.load(PROC / "external" / "ext_256.npz", allow_pickle=True)
    A = pd.read_csv(PROC / "external" / "ext_strict.csv")
    assert (A.rel_path.values == z["rel_path"]).all()
    sub, y = z["subset"], z["label"].astype(int)
    ns = (sub == "nick_tumour") & A.eligible_strict.values
    bs_all = (sub == "bbox_tumour") & A.eligible_strict.values

    # overlap of the two leakage-free sets and the exclusion flow
    N = pd.read_csv(PROC / "external" / "nickparvar_index.csv")
    B = pd.read_csv(PROC / "external" / "sorour_bbox_index.csv")
    md5n = N.set_index("rel_path").md5
    md5b = B.set_index("rel_path").md5
    sn, sb = set(md5n.loc[A.rel_path[ns]]), set(md5b.loc[A.rel_path[bs_all]])
    flow = []
    for nm, D in (("Nickparvar", N), ("Bounding-box set", B)):
        rep = D.duplicated("md5", keep="first")        # rule of audit_external_datasets.py / run_phase3b_external.py:
        for tum in (True, False):                     # tumour images keep the first copy of a within-set duplicate,
            d = D[(D.label >= 0) == tum]              # no-tumour images drop every duplicated file
            within = (rep[d.index] if tum else d.dup_md5_within) & ~d.dup_figshare
            flow.append({"set": nm, "images": "tumour" if tum else "no tumour", "total": len(d),
                         "pHash Figshare duplicate (Hamming <= 6)": int(d.dup_figshare.sum()),
                         "MD5 duplicate within set (not counted above)": int(within.sum()),
                         "pass pHash audit": int(len(d) - d.dup_figshare.sum() - within.sum())})
    F_ = pd.DataFrame(flow)
    S = A.groupby("subset").agg(passed=("eligible_strict", "size"), ncc_or_aug_copy=("leak", "sum"),
                                leakage_free=("eligible_strict", "sum")).reset_index()
    F_.to_csv(OUT / "external_flow.csv", index=False)
    S.to_csv(OUT / "external_flow_strict.csv", index=False)
    ov = pd.DataFrame([{"leakage_free_nickparvar": len(sn), "leakage_free_box": len(sb),
                        "box_images_md5_identical_to_leakage_free_nickparvar": len(sn & sb),
                        "box_images_dup_of_nickparvar_any": int(B.set_index("rel_path").loc[A.rel_path[bs_all]].dup_nickparvar.sum())}])
    ov.to_csv(OUT / "external_overlap.csv", index=False)
    print(F_.to_string(index=False)); print(S.to_string(index=False)); print(ov.to_string(index=False))

    # per run: correctness on the 373 images and box PG on the 159 images
    arms = {"Baseline (MNv3-L)": ("baselines_4090", MB), "MA-CAM (MNv3-L)": ("h2", MB), "RRR (MNv3-L)": ("rrr", MB),
            "Baseline (EffB0)": ("baselines_4090", EB), "MA-CAM (EffB0)": ("h2", EB)}
    ok, conf, boxpg = {}, [], {}
    idx_n = np.flatnonzero(ns)
    for lab, (g, bb) in arms.items():
        O, P = [], []
        for f in range(1, 6):
            for s in range(3):
                e = np.load(LOGS / "phase3b" / g / bb / f"main_f{f}_s{s}" / "ext.npz")
                pred = e["probs_T"].argmax(1)
                O.append(pred[idx_n] == y[idx_n])
                cm = np.zeros((3, 3), int)
                np.add.at(cm, (y[idx_n], pred[idx_n]), 1)
                conf.append({"model": lab, "fold": f, "seed": s, **{f"true_{CLASSES[i]}_pred_{CLASSES[j]}": cm[i, j]
                                                                       for i in range(3) for j in range(3)}})
                bsel = A.eligible_strict.values[e["box_idx"]]
                P.append(e["box_cam_pg"][bsel])
        ok[lab], boxpg[lab] = np.mean(O, 0), np.mean(P, 0)
    C = pd.DataFrame(conf)
    C.to_csv(OUT / "external_confusion_runs.csv", index=False)
    rec = []
    for lab in arms:
        c = C[C.model == lab]
        for i, cn in enumerate(CLASSES):
            row = c[[f"true_{cn}_pred_{CLASSES[j]}" for j in range(3)]].sum()
            rec.append({"model": lab, "true_class": cn, "n_images": int(row.sum() / len(c)),
                        **{f"pred_{CLASSES[j]}_pct": 100 * row.iloc[j] / row.sum() for j in range(3)}})
    Rc = pd.DataFrame(rec)
    Rc.to_csv(OUT / "external_recall_per_class.csv", index=False)
    print(Rc.round(1).to_string(index=False))

    rng = np.random.default_rng(20261126)
    tests = []
    for a, b in (("MA-CAM (MNv3-L)", "Baseline (MNv3-L)"), ("MA-CAM (EffB0)", "Baseline (EffB0)"),
                 ("RRR (MNv3-L)", "Baseline (MNv3-L)")):
        for metric, D, n in (("accuracy, 373 Nickparvar images", ok, ns.sum()), ("CAM box PG, 159 box images", boxpg, bs_all.sum())):
            d = 100 * (D[a] - D[b])
            Wb = rng.integers(0, len(d), size=(NB, len(d)))
            boot = d[Wb].mean(1)
            perm = (rng.choice([-1.0, 1.0], size=(NB, len(d))) * d).mean(1)
            p = (1 + np.sum(np.abs(perm) >= abs(d.mean()) - 1e-12)) / (NB + 1)
            tests.append({"comparison": f"{a} vs {b}", "metric": metric, "n_images": int(n), "effect_pp": d.mean(),
                          "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5), "p_perm": p})
    T = pd.DataFrame(tests)
    order = np.argsort(T.p_perm.values)
    m = len(T)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * T.p_perm.values[order]))
    T["p_holm"] = np.nan
    T.loc[T.index[order], "p_holm"] = adj
    T.to_csv(OUT / "external_image_level_tests.csv", index=False)
    print(T.round(4).to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["refs", "boxmask", "stats", "external"]
    for t in todo:
        print(f"===== {t}", flush=True)
        {"refs": refs, "boxmask": boxmask, "stats": stats, "external": external}[t]()
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

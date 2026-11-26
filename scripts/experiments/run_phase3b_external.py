#!/usr/bin/env python3
"""
run_phase3b_external.py - Phase 3b (amendment 02b section 5.4): external test, INFERENCE ONLY, on the two Kaggle
sets. Nothing is trained, tuned or refitted on external images: temperature T, conformal quantile q, the risk
models (fitted on the Figshare CALIBRATION slices of each run, exactly as Phase 2C) and the abstention
threshold tau of every run are those of Figshare.

  --prepare  (laptop, CPU; data/raw stays on the laptop)
             eligible_external_test images of both sets (tumour classes, no Figshare near-duplicate) and the
             non-duplicate "no tumour" images of Nickparvar (out-of-distribution test only), preprocessed
             exactly like Figshare (src/datasets/preprocess_h2.process_slice: per-image intensity normalisation,
             image-only head mask, head crop, pad to square, 256 x 256). YOLO boxes of the bounding-box set are
             rasterised in the original image and carried through the same crop / resize.
             -> data/processed/external/ext_256.npz
  --infer    (GPU; the RTX 4090) for the 75 Phase-2 main runs (RUNS of run_phase2b_xai.py) and the deep
             ensemble (Baseline MobileNetV3-Large seeds 0-4 per fold):
               logits of every external image; T-scaled probabilities; conformal sets with the Figshare q;
               MSP, LR(confidence) and LR(confidence + explanation) scores and their Figshare tau;
               localisation against the boxes (true-class main-head CAM and Grad-CAM at stride 16):
               box Pointing Game (hottest pixel inside the box), energy inside the box, IoU of the box with the
               hottest region of the same area.
             -> outputs/logs/phase3b/<group>/<bb>/main_f<k>_s<s>/{ext.npz, summary.json} (resumable)
Usage:  python -u scripts/experiments/run_phase3b_external.py --prepare
        python -u scripts/experiments/run_phase3b_external.py --infer
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EXT = ROOT / "data" / "processed" / "external"
NPZ = EXT / "ext_256.npz"
OUT = ROOT / "outputs" / "logs" / "phase3b"
LOGS = ROOT / "outputs" / "logs"
ALPHAS = (0.05, 0.10)


# ------------------------------------------------------------------ prepare (CPU)
def _prep_one(args):
    from PIL import Image

    from src.datasets.preprocess_h2 import process_slice
    rel, boxes = args
    img = np.asarray(Image.open(ROOT / rel).convert("L"), dtype=np.float32)
    h, w = img.shape
    box = np.zeros((h, w), bool)
    for b in boxes:
        _, cx, cy, bw, bh = b
        x0, x1 = int(np.floor((cx - bw / 2) * w)), int(np.ceil((cx + bw / 2) * w))
        y0, y1 = int(np.floor((cy - bh / 2) * h)), int(np.ceil((cy + bh / 2) * h))
        box[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
    p = process_slice(img, box)
    return p["image"], p["head"], p["tumor"], p["lost_px"], int(box.sum())


def prepare():
    import pandas as pd

    from src.utils.progress import Progress
    nk = pd.read_csv(EXT / "nickparvar_index.csv")
    sb = pd.read_csv(EXT / "sorour_bbox_index.csv")
    nk_t = nk[nk.eligible_external_test].assign(subset="nick_tumour", boxes="[]")
    nk_n = nk[(nk.class_name == "notumor") & ~nk.dup_figshare & ~nk.dup_md5_within].assign(subset="nick_notumour",
                                                                                           label=-1, boxes="[]")
    sb_t = sb[sb.eligible_external_test].assign(subset="bbox_tumour", boxes=lambda d: d.boxes_yolo)
    df = pd.concat([nk_t, nk_n, sb_t], ignore_index=True)[["rel_path", "subset", "split", "class_name", "label",
                                                           "boxes"]]
    jobs = [(r.rel_path, json.loads(r.boxes)) for r in df.itertuples()]
    n = len(jobs)
    image = np.zeros((n, 256, 256), np.uint8)
    head = np.zeros((n, 256, 256), bool)
    box = np.zeros((n, 256, 256), bool)
    lost, box_px = np.zeros(n, np.int64), np.zeros(n, np.int64)
    pr = Progress(n, unit="image")
    with Pool(8) as pool:
        for i, r in enumerate(pool.imap(_prep_one, jobs, chunksize=32)):
            image[i], head[i], box[i], lost[i], box_px[i] = r
            if (i + 1) % 500 == 0 or i + 1 == n:
                pr.step(f"preprocessing {i + 1}/{n}", n=500 if (i + 1) % 500 == 0 else (i + 1) % 500)
    np.savez_compressed(NPZ, image=image, head=head, box=box, label=df.label.values.astype(np.int8),
                        subset=df.subset.values.astype(str), split=df.split.values.astype(str),
                        rel_path=df.rel_path.values.astype(str), box_px_lost=lost)
    has = df.subset.values == "bbox_tumour"
    audit = {"n_images": int(n), "per_subset": df.subset.value_counts().to_dict(),
             "per_subset_class": {f"{a}/{b}": int(c) for (a, b), c in df.groupby(["subset", "class_name"]).size().items()},
             "box_px_lost_by_crop": int(lost[has].sum()), "images_with_box_px_lost": int((lost[has] > 0).sum()),
             "empty_boxes_after_resize": int((box[has].reshape(has.sum(), -1).sum(1) == 0).sum()),
             "box_area_frac_median": float(np.median(box[has].reshape(has.sum(), -1).mean(1))),
             "npz_mb": round(NPZ.stat().st_size / 2 ** 20, 1)}
    (LOGS / "eda" / "external_preprocess_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(json.dumps(audit, indent=1), flush=True)


# ------------------------------------------------------------------ inference (GPU)
def box_metrics(cam, box):
    """cam [B,H,W] >= 0, box bool [B,H,W] -> pg (hottest pixel inside the box), energy in box, IoU@k (k = box area)."""
    import torch
    b = cam.shape[0]
    c, t = cam.reshape(b, -1), box.reshape(b, -1).float()
    order = torch.argsort(c, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(c.shape[1], device=c.device).expand(b, -1))
    k = t.sum(1).long().clamp_min(1)
    hot = (rank < k[:, None]).float() * (c > 0).float()
    inter = (hot * t).sum(1)
    pos = c.max(1).values > 0
    return {"pg": (t.gather(1, order[:, :1]).squeeze(1) * pos.float()).cpu().numpy(),
            "energy": ((c * t).sum(1) / c.sum(1).clamp_min(1e-12)).cpu().numpy(),
            "iou": (inter / (hot.sum(1) + t.sum(1) - inter).clamp_min(1)).cpu().numpy()}


class Ext:
    def __init__(self, dev):
        import torch
        z = np.load(NPZ)
        self.subset, self.label = z["subset"], z["label"].astype(int)
        self.image = torch.from_numpy(z["image"]).to(dev)
        self.head = torch.from_numpy(z["head"]).to(dev)
        self.box = torch.from_numpy(z["box"]).to(dev)
        self.dev = dev

    def batch(self, idx):
        import torch
        i = torch.as_tensor(np.asarray(idx), device=self.dev)
        return self.image[i].unsqueeze(1).float().div_(255.0), self.head[i].unsqueeze(1), self.box[i]


def logits_of(model, X, n, bs=128):
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, n, bs):
            x = X(np.arange(s, min(s + bs, n)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(model(x.contiguous(memory_format=torch.channels_last)).float().cpu().numpy())
    return np.concatenate(out)


def ext_features(model, ext, yhat, dev, bs=64):
    import torch

    from src.uncertainty.risk_features import FEATURES, explanation_features
    rows, n = [], len(ext.label)
    for s in range(0, n, bs):
        x, h, _ = ext.batch(np.arange(s, min(s + bs, n)))
        f = explanation_features(model, x, h, torch.as_tensor(yhat[s:s + bs], device=dev))
        rows.append(np.stack([f[k].float().cpu().numpy() for k in FEATURES], 1))
    return np.concatenate(rows)


def localisation(model, ext, dev, bs=32):
    import torch

    from src.xai.methods.attributions import cam, gradcam
    idx = np.flatnonzero(ext.subset == "bbox_tumour")
    res = {f"{m}_{q}": [] for m in ("cam", "gradcam") for q in ("pg", "energy", "iou")}
    for s in range(0, len(idx), bs):
        bi = idx[s:s + bs]
        x, _, b = ext.batch(bi)
        y = torch.as_tensor(ext.label[bi], device=dev)
        for nm, fn in (("cam", cam), ("gradcam", gradcam)):
            for q, v in box_metrics(fn(model, x, y), b).items():
                res[f"{nm}_{q}"].append(v)
    return idx, {k: np.concatenate(v) for k, v in res.items()}


def class_metrics(p, y):
    from sklearn.metrics import confusion_matrix, f1_score
    pr = p.argmax(1)
    return {"acc": float((pr == y).mean()), "macro_f1": float(f1_score(y, pr, average="macro", labels=[0, 1, 2])),
            "confusion": confusion_matrix(y, pr, labels=[0, 1, 2]).tolist()}


def score_block(name, conf, ok, tau):
    from src.uncertainty.selective import aurc, failure_auroc
    keep = conf >= tau
    return {f"{name}_aurc": aurc(conf, ok), f"{name}_failure_auroc": failure_auroc(conf, ok),
            f"tau_{name}_ext_coverage": float(keep.mean()),
            f"tau_{name}_ext_risk": float((~ok[keep]).mean()) if keep.any() else float("nan")}


def eval_external(pt_raw, pt, y, tumour, qs, scores, taus):
    """Metrics on the tumour images (labels 0..2) of one subset."""
    from src.uncertainty.calibration import brier, ece, nll
    from src.uncertainty.conformal import prediction_sets, set_metrics
    p, praw, yy = pt[tumour], pt_raw[tumour], y[tumour]
    out = {"n": int(tumour.sum()), **class_metrics(p, yy)}
    for tag, q in (("before", praw), ("after", p)):
        out.update({f"ece_{tag}": ece(q, yy), f"nll_{tag}": nll(q, yy), f"brier_{tag}": brier(q, yy)})
    for a, q in qs.items():
        m = set_metrics(prediction_sets(p, q), yy)
        out.update({f"cp{int(a * 100):02d}_{k}": v for k, v in m.items()})
    ok = p.argmax(1) == yy
    for nm, sc in scores.items():
        out.update(score_block(nm, sc[tumour], ok, taus[nm]))
    return out


def ood_auroc(msp, tumour_mask, notumour_mask):
    from sklearn.metrics import roc_auc_score
    s = np.concatenate([msp[tumour_mask], msp[notumour_mask]])
    lab = np.r_[np.ones(tumour_mask.sum()), np.zeros(notumour_mask.sum())]
    return float(roc_auc_score(lab, s))


def run_one(data, ext, group, bb, k, s, dev):
    import torch

    from scripts.experiments.run_phase2b_xai import load
    from scripts.experiments.run_phase2c_uncertainty import (calib_block, choose_tau, conf_feats, features,
                                                             risk_model)
    from src.uncertainty.conformal import conformal_quantile
    from src.utils.metrics import softmax
    out = OUT / group / bb / f"main_f{k}_s{s}"
    if (out / "summary.json").exists():
        return None
    t0 = time.time()
    z = np.load(LOGS / group / bb / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
    idx_c = data.indices(k, "cal")
    assert (data.slice_id[idx_c] == z["cal_slice_id"]).all()
    yc = z["cal_y"].astype(int)
    T, pc, _, _ = calib_block(z["cal_logits"], yc, z["test_logits"], z["test_y"].astype(int), z["test_pid"].astype(str))
    ref = json.loads((LOGS / "uncertainty" / group / bb / f"main_f{k}_s{s}" / "summary.json").read_text())
    assert abs(T - ref["temperature"]) < 1e-9, "temperature differs from Phase 2C"
    qs = {a: conformal_quantile(pc, yc, a) for a in ALPHAS}
    model = load(group, bb, k, s, dev).to(memory_format=torch.channels_last)
    n = len(ext.label)
    lg = logits_of(model, lambda i: ext.batch(i)[0], n)
    pt_raw, pt = softmax(lg), softmax(lg / T)
    fc = features(model, data, idx_c, pc.argmax(1), dev)
    fe = ext_features(model, ext, pt.argmax(1), dev)
    err_c = pc.argmax(1) != yc
    cc, ce = conf_feats(pc), conf_feats(pt)
    if err_c.sum() >= 2:
        r_conf, o_conf, _ = risk_model(cc, err_c, ce)
        r_xai, o_xai, _ = risk_model(np.hstack([cc, fc]), err_c, np.hstack([ce, fe]))
    else:
        r_conf = r_xai = 1 - ce[:, 0]
        o_conf = o_xai = 1 - cc[:, 0]
    ok_c = ~err_c
    taus = {"msp": choose_tau(cc[:, 0], ok_c), "lr_conf": choose_tau(-o_conf, ok_c), "lr_xai": choose_tau(-o_xai, ok_c)}
    assert abs(taus["msp"] - ref["tau_msp"]) < 1e-6, "MSP tau differs from Phase 2C"
    scores = {"msp": ce[:, 0], "lr_conf": -r_conf, "lr_xai": -r_xai}
    bidx, loc = localisation(model, ext, dev)
    summ = {"run_id": f"{group}/{bb}/main_f{k}_s{s}", "group": group, "backbone": bb, "fold": k, "seed": s,
            "temperature": T, **{f"cp{int(a * 100):02d}_q": q for a, q in qs.items()},
            **{f"tau_{nm}": v for nm, v in taus.items()},
            "tau_lr_conf_phase2c": ref["tau_lr_conf"], "tau_lr_xai_phase2c": ref["tau_lr_xai"]}
    for sub in ("nick_tumour", "bbox_tumour"):
        m = eval_external(pt_raw, pt, ext.label, ext.subset == sub, qs, scores, taus)
        summ.update({f"{sub}_{kk}": v for kk, v in m.items()})
    summ["ood_auroc_msp"] = ood_auroc(ce[:, 0], ext.subset == "nick_tumour", ext.subset == "nick_notumour")
    summ.update({f"box_{kk}": float(v.mean()) for kk, v in loc.items()})
    summ["minutes"] = (time.time() - t0) / 60
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ext.npz", logits=lg.astype(np.float32), probs_T=pt.astype(np.float32),
                        msp=scores["msp"], conf_lr=scores["lr_conf"], conf_xai=scores["lr_xai"],
                        feats=fe.astype(np.float32), box_idx=bidx, **{f"box_{kk}": v for kk, v in loc.items()})
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def run_ensemble(data, ext, k, dev):
    from scripts.experiments.run_phase2b_xai import load
    from scripts.experiments.run_phase2c_uncertainty import calib_block, choose_tau
    from src.uncertainty.conformal import conformal_quantile
    from src.utils.metrics import softmax
    import torch
    out = OUT / "ensemble" / "mobilenetv3_large" / f"main_f{k}"
    if (out / "summary.json").exists():
        return None
    bb = "mobilenetv3_large"
    zs = [np.load(LOGS / "baselines_4090" / bb / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True) for s in range(5)]
    lgc = np.log(np.clip(np.mean([softmax(z["cal_logits"]) for z in zs], 0), 1e-12, 1))
    lgt = np.log(np.clip(np.mean([softmax(z["test_logits"]) for z in zs], 0), 1e-12, 1))
    yc = zs[0]["cal_y"].astype(int)
    T, pc, _, _ = calib_block(lgc, yc, lgt, zs[0]["test_y"].astype(int), zs[0]["test_pid"].astype(str))
    members = []
    for s in range(5):
        p = OUT / "baselines_4090" / bb / f"main_f{k}_s{s}" / "ext.npz"
        if p.exists():
            members.append(softmax(np.load(p)["logits"]))
        else:
            m = load("baselines_4090", bb, k, s, dev).to(memory_format=torch.channels_last)
            members.append(softmax(logits_of(m, lambda i: ext.batch(i)[0], len(ext.label))))
    lge = np.log(np.clip(np.mean(members, 0), 1e-12, 1))
    pt_raw, pt = softmax(lge), softmax(lge / T)
    qs = {a: conformal_quantile(pc, yc, a) for a in ALPHAS}
    taus = {"msp": choose_tau(pc.max(1), pc.argmax(1) == yc)}
    summ = {"run_id": f"ensemble/{bb}/main_f{k}", "group": "ensemble", "backbone": bb, "fold": k, "seed": -1,
            "temperature": T, "tau_msp": taus["msp"]}
    for sub in ("nick_tumour", "bbox_tumour"):
        m = eval_external(pt_raw, pt, ext.label, ext.subset == sub, qs, {"msp": pt.max(1)}, taus)
        summ.update({f"{sub}_{kk}": v for kk, v in m.items()})
    summ["ood_auroc_msp"] = ood_auroc(pt.max(1), ext.subset == "nick_tumour", ext.subset == "nick_notumour")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ext.npz", probs_T=pt.astype(np.float32), msp=pt.max(1))
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def infer():
    import torch

    from scripts.experiments.run_phase2b_xai import RUNS
    from src.datasets.h2_data import H2Data
    from src.utils.progress import Progress
    dev = torch.device("cuda")
    print(f"torch {torch.__version__}, cuDNN {torch.backends.cudnn.version()}, {torch.cuda.get_device_name(0)}",
          flush=True)
    data, ext = H2Data("main"), Ext(dev)
    print(f"external images: {len(ext.label)} ({dict(zip(*np.unique(ext.subset, return_counts=True)))})", flush=True)
    todo = [(g, bb, k, s) for g, bb in RUNS for k in range(1, 6) for s in range(3)]
    done = sum((OUT / g / bb / f"main_f{k}_s{s}" / "summary.json").exists() for g, bb, k, s in todo)
    done += sum((OUT / "ensemble" / "mobilenetv3_large" / f"main_f{k}" / "summary.json").exists() for k in range(1, 6))
    pr = Progress(len(todo) + 5, already_done=done)
    import gc
    for g, bb, k, s in todo:
        r = run_one(data, ext, g, bb, k, s, dev)
        gc.collect()                    # H2 hooks keep a model <-> tensor cycle: free GPU memory every run
        torch.cuda.empty_cache()
        if r:
            print(f"   {r['run_id']}: Nick acc {r['nick_tumour_acc']:.3f} F1 {r['nick_tumour_macro_f1']:.3f}  "
                  f"box PG {r['box_cam_pg']:.3f}  ECE {r['nick_tumour_ece_after']:.3f}", flush=True)
            pr.step(r["run_id"])
    for k in range(1, 6):
        r = run_ensemble(data, ext, k, dev)
        if r:
            print(f"   {r['run_id']}: Nick acc {r['nick_tumour_acc']:.3f}", flush=True)
            pr.step(r["run_id"])
    print("==== done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--infer", action="store_true")
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.infer:
        infer()

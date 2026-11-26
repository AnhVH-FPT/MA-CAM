#!/usr/bin/env python3
"""
run_phase3_inference.py - inference-only part of Phase 3 (amendment 02b section 5.1 + report 05 section 18), on
the RTX 4090 checkpoints of the 75 Phase-2 main runs (RUNS of run_phase2b_xai.py), TEST slices only.

  1. Peri-tumoural rim deletion (harmonic inpainting, src/xai/metrics/faithfulness.py):
       rim        dilate(tumour, 30 px) minus dilate(tumour, 8 px), inside the head
       tumour+rim dilate(tumour, 30 px), inside the head
     each with a control region of the SAME shape and area inside the head, away from the deleted region
     (background_region, seeded by slice_id). Tumour-only deletion is read from Phase 2B (outputs/logs/xai).
  2. Sanity-check residual (why H2 keeps rho ~ 0.2 after full randomisation): on the same 64 slices as 2B,
     Spearman of the trained CAM and of the fully randomised CAM with the head mask, and Spearman between them
     computed on all pixels and on head pixels only.
  3. A9 MC dropout: 20 stochastic passes of the dropout layer of the classification head (the only dropout of
     these models) on the cal and test slices; mean-probability MSP, predictive entropy, mutual information.
tumorMask is used only to build the interventions (evaluation), never as model input.
Output: outputs/logs/phase3_inference/<group>/<bb>/main_f<k>_s<s>/{p3.npz, summary.json}; resumable.
Usage:  python -u scripts/experiments/run_phase3_inference.py [--only h2] [--mc 20]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.run_phase2b_xai import RUNS, load  # noqa: E402
from src.datasets.h2_data import H2Data  # noqa: E402
from src.models.h2.align_loss import dilate  # noqa: E402
from src.utils.progress import Progress  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402
from src.xai.methods.attributions import core  # noqa: E402
from src.xai.metrics.faithfulness import background_region, harmonic_inpaint, p_true, randomize_top, spearman  # noqa: E402
from src.xai.metrics.localization import cam_maps  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "phase3_inference"
BS = 64
R_IN, R_OUT = 8, 30
REGIONS = OUT / "regions_r8_30.npz"     # cache: rim / tumour+rim / their controls for every slice (model-free)


def _slice_regions(args):
    """CPU worker: one slice -> packed rim, tumour+rim and their same-shape controls."""
    sid, tumor, head = args
    t = torch.from_numpy(tumor)[None, None]
    d_out, d_in = dilate(t, R_OUT)[0, 0].numpy() > 0.5, dilate(t, R_IN)[0, 0].numpy() > 0.5
    rim, tr = d_out & ~d_in & head, d_out & head
    rng = np.random.default_rng(int(sid) + 7919)
    return [np.packbits(a) for a in (rim, tr, background_region(rim, head, rng), background_region(tr, head, rng))]


def build_regions():
    """Compute the intervention regions of all 3,064 slices once (multiprocessing), cached in REGIONS."""
    if REGIONS.exists():
        return
    from multiprocessing import Pool
    z = np.load(ROOT / "data" / "processed" / "h2_256.npz")
    sid, tumor, head = z["slice_id"], z["tumor"], z["head"]
    n = len(sid)
    bar = Progress(n, unit="lát")
    out = []
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, r in enumerate(pool.imap(_slice_regions, ((sid[j], tumor[j], head[j]) for j in range(n)), chunksize=8), 1):
            out.append(r)
            if i % 300 == 0 or i == n:
                bar.done, bar.n_new = i - 1, max(i - 1, 1)
                bar.step("intervention regions")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REGIONS, slice_id=sid, **{k: np.stack([r[i] for r in out]) for i, k in
                                                  enumerate(("rim", "tr", "rim_ctrl", "tr_ctrl"))})


class Regions:
    def __init__(self, data):
        z = np.load(REGIONS)
        pos = {int(s): i for i, s in enumerate(z["slice_id"])}
        self.rows = np.array([pos[int(s)] for s in data.slice_id])
        self.z = {k: z[k] for k in ("rim", "tr", "rim_ctrl", "tr_ctrl")}

    def get(self, idx, key, dev):
        a = np.unpackbits(self.z[key][self.rows[idx]], axis=1)[:, :256 * 256].reshape(len(idx), 1, 256, 256)
        return torch.from_numpy(a.astype(bool)).to(dev)


@torch.no_grad()
def mc_dropout(model, data, idx, n_mc, dev):
    c = core(model)
    drop = c.head.dropout
    out = []
    for s in range(0, len(idx), BS):
        x, *_ = data.batch(idx[s:s + BS])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, f = c(x, return_features=True)
        g = f.float().mean(dim=(2, 3))
        drop.train()
        probs = torch.stack([F.softmax(c.head.fc(drop(g)), 1) for _ in range(n_mc)])     # [T,B,K]
        drop.eval()
        pm = probs.mean(0)
        ent = -(pm * pm.clamp_min(1e-12).log()).sum(1)
        exp_ent = -(probs * probs.clamp_min(1e-12).log()).sum(2).mean(0)
        out.append(torch.stack([pm.max(1).values, ent, ent - exp_ent, pm.argmax(1).float()], 1).cpu())
    return torch.cat(out).numpy()


def run_one(data, group, bb, k, s, n_mc, dev):
    out = OUT / group / bb / f"main_f{k}_s{s}"
    if (out / "summary.json").exists():
        return None
    set_seed(0, deterministic=False)
    t0 = time.time()
    model = load(group, bb, k, s, dev)
    idx = data.indices(k, "test")
    res = {q: [] for q in ("p_orig", "p_rim", "p_rim_ctrl", "p_tr", "p_tr_ctrl", "area_rim", "area_tr")}
    for b0 in range(0, len(idx), BS):
        bi = idx[b0:b0 + BS]
        x, y, _, _ = data.batch(bi)
        rim, tr, rim_c, tr_c = (REG.get(bi, key, x.device) for key in ("rim", "tr", "rim_ctrl", "tr_ctrl"))
        res["p_orig"].append(p_true(model, x, y).cpu().numpy())
        for name, reg in (("p_rim", rim), ("p_rim_ctrl", rim_c), ("p_tr", tr), ("p_tr_ctrl", tr_c)):
            res[name].append(p_true(model, harmonic_inpaint(x, reg), y).cpu().numpy())
        res["area_rim"].append(rim.flatten(1).sum(1).cpu().numpy())
        res["area_tr"].append(tr.flatten(1).sum(1).cpu().numpy())
    arr = {q: np.concatenate(v).astype(np.float32) for q, v in res.items()}
    arr["slice_id"] = data.slice_id[idx].astype(np.int32)
    arr["y"] = data.labels_np[idx].astype(np.int8)

    # sanity residual on the 2B subset (same 64 slices)
    sub = idx[np.linspace(0, len(idx) - 1, 64).astype(int)]
    x, y, _, h = data.batch(sub)
    hm = (h[:, 0] > 0.5).float()
    ref = cam_maps(model, x, y)
    rnd = cam_maps(randomize_top(model, "all"), x, y)
    inside = []
    for i in range(len(sub)):
        m = hm[i].bool()
        inside.append(spearman(ref[i][m][None, None], rnd[i][m][None, None]).item() if m.sum() > 10 else np.nan)
    arr["san_rho_all"] = spearman(ref, rnd).cpu().numpy()
    arr["san_rho_inside_head"] = np.array(inside, dtype=np.float32)
    arr["san_rho_trained_head"] = spearman(ref, hm).cpu().numpy()
    arr["san_rho_random_head"] = spearman(rnd, hm).cpu().numpy()

    # A9 MC dropout on cal and test
    for role in ("cal", "test"):
        mc = mc_dropout(model, data, data.indices(k, role), n_mc, dev)
        arr[f"mc_{role}_msp"], arr[f"mc_{role}_entropy"], arr[f"mc_{role}_mi"], arr[f"mc_{role}_pred"] = mc.T
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "p3.npz", **arr)
    d = lambda a, b: float(np.mean(arr[a] - arr[b]))    # noqa: E731
    summ = {"run_id": f"{group}/{bb}/main_f{k}_s{s}", "group": group, "backbone": bb, "fold": k, "seed": s,
            "n_test": int(len(idx)), "n_mc": n_mc, "seconds": round(time.time() - t0, 1),
            "dp_rim": d("p_orig", "p_rim"), "dp_rim_ctrl": d("p_orig", "p_rim_ctrl"),
            "dp_tr": d("p_orig", "p_tr"), "dp_tr_ctrl": d("p_orig", "p_tr_ctrl"),
            **{q: float(np.nanmean(arr[q])) for q in ("san_rho_all", "san_rho_inside_head", "san_rho_trained_head",
                                                       "san_rho_random_head")}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def run_a8(data, dev):
    """A8: risk model of 2C (LR on MSP, entropy, margin + explanation features) WITHOUT the CAM-stability feature,
    fitted on the calibration slices only (same T as 2C), applied once to the test slices."""
    from scripts.experiments.run_phase2c_uncertainty import conf_feats, features, risk_model
    from src.uncertainty.risk_features import FEATURES
    from src.utils.metrics import softmax
    keep = [i for i, f in enumerate(FEATURES) if f != "stability"]
    todo = [(g, bb, k, s) for g, bb in RUNS if g != "rrr" for k in range(1, 6) for s in range(3)]
    done = sum((OUT / g / bb / f"main_f{k}_s{s}" / "a8.npz").exists() for g, bb, k, s in todo)
    bar = Progress(len(todo), already_done=done)
    print(f"==== A8 (no stability feature): {len(todo)} runs ({done} done)", flush=True)
    for g, bb, k, s in todo:
        out = OUT / g / bb / f"main_f{k}_s{s}"
        if (out / "a8.npz").exists():
            continue
        z = np.load(LOGS / g / bb / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
        t = json.loads((LOGS / "uncertainty" / g / bb / f"main_f{k}_s{s}" / "summary.json").read_text())["temperature"]
        pc, pt = softmax(z["cal_logits"] / t), softmax(z["test_logits"] / t)
        model = load(g, bb, k, s, dev)
        fc = features(model, data, data.indices(k, "cal"), pc.argmax(1), dev)[:, keep]
        ft = features(model, data, data.indices(k, "test"), pt.argmax(1), dev)[:, keep]
        err_c = pc.argmax(1) != z["cal_y"].astype(int)
        cc, ct = conf_feats(pc), conf_feats(pt)
        r, _, w = (risk_model(np.hstack([cc, fc]), err_c, np.hstack([ct, ft])) if err_c.sum() >= 2
                   else (1 - ct[:, 0], None, np.zeros(3 + len(keep))))
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "a8.npz", conf_a8=-r, slice_id=z["test_slice_id"], w=np.asarray(w))
        bar.step(f"A8 {g}/{bb}/main_f{k}_s{s}")
    print("==== A8 done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="restrict to groups, e.g. h2 baselines_4090")
    ap.add_argument("--mc", type=int, default=20)
    ap.add_argument("--a8", action="store_true", help="run only the A8 risk model (no stability feature)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    data = H2Data("main")
    if a.a8:
        return run_a8(data, dev)
    build_regions()
    global REG
    REG = Regions(data)
    todo = [(g, bb, k, s) for g, bb in RUNS for k in range(1, 6) for s in range(3) if not a.only or g in a.only]
    done = sum((OUT / g / bb / f"main_f{k}_s{s}" / "summary.json").exists() for g, bb, k, s in todo)
    bar = Progress(len(todo), already_done=done)
    print(f"==== Phase 3 inference: {len(todo)} runs ({done} done)", flush=True)
    for g, bb, k, s in todo:
        r = run_one(data, g, bb, k, s, a.mc, dev)
        if r:
            print(f"   {r['run_id']}: dP rim {100 * r['dp_rim']:+.1f} (ctrl {100 * r['dp_rim_ctrl']:+.1f})  "
                  f"dP tumour+rim {100 * r['dp_tr']:+.1f} (ctrl {100 * r['dp_tr_ctrl']:+.1f})  "
                  f"rho all {r['san_rho_all']:.2f} / inside head {r['san_rho_inside_head']:.2f}", flush=True)
            bar.step(r["run_id"])
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

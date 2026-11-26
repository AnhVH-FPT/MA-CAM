#!/usr/bin/env python3
"""
run_phase4.py - Phase 4 (plan 02 section 6.4, RQ4): ONNX export, FP32 / FP16 / INT8, fidelity after conversion and
CPU latency of the whole pipeline (preprocessing -> network -> CAM -> temperature-scaled MSP abstention).

Models (seed 0, all five folds, so every one of the 3,064 slices is a test slice once):
  baseline_<bb>  baselines_4090/<bb>/main_f<k>_s0   for the five Phase-1 backbones
  h2_mobilenetv3_large  h2/mobilenetv3_large/main_f<k>_s0   (published H2 configuration = A3)

Stages (each one resumes: finished files are skipped)
  --prepare-raw  (laptop only, needs data/raw/mat_files) 64 raw 512 x 512 int16 test slices of fold 1
                 -> data/processed/deploy/raw_sample.npz (input of the end-to-end latency benchmark)
  --export       ONNX opset 17, outputs (logits, fmap); FP32 checked against PyTorch FP32 on CPU;
                 FP16 = onnxconverter_common float16 (keep_io_types); INT8 = static QDQ, per-channel weights,
                 reduce_range (no saturation on AVX2 CPUs without VNNI), MinMax calibration on 200 calibration-role
                 slices of the same fold (seed 0)  -> outputs/checkpoints/phase4/<bb>/<group>_main_f<k>_s0/
  --fidelity     ONNX Runtime CPU on the calibration and test slices of every fold and precision: Macro-F1, accuracy,
                 ECE (T of FP32 and T refitted), top-1 agreement and |logit diff| vs FP32, CAM correlation vs FP32,
                 true-class CAM IoU@k / Pointing Game / EBPG, coverage and risk of the FP32 MSP threshold
                 (target risk 2 %, Phase 2C rule)  -> outputs/logs/phase4/fidelity.csv (+ per-run npz)
  --latency      fold-1 models, batch 1, 1 and 4 intra-op threads, 50 warm-up + 500 timed end-to-end runs on raw
                 slices, each configuration in a fresh process (peak RAM)  -> outputs/logs/phase4/latency/*.json
  --summarize    (laptop) outputs/logs/phase4/summary_phase4.csv and sheet CPU_Deployment of the workbook
  --all          export, fidelity, latency

Usage:  python -u scripts/deployment/run_phase4.py --all
        python scripts/deployment/run_phase4.py --summarize
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
RAW_SAMPLE = PROC / "deploy" / "raw_sample.npz"
CKPT_SRC = ROOT / "outputs" / "checkpoints"
CKPT = CKPT_SRC / "phase4"
LOGS = ROOT / "outputs" / "logs" / "phase4"
MODELS = [("baselines_4090", "resnet50"), ("baselines_4090", "convnext_tiny"), ("baselines_4090", "efficientnet_b0"),
          ("baselines_4090", "mobilenetv3_large"), ("baselines_4090", "shufflenet_v2_x1_0"),
          ("h2", "mobilenetv3_large")]
PRECISIONS = ("fp32", "fp16", "int8")
# post-hoc sensitivity (21/11/2026): the selected ConvNeXt-Tiny INT8 recipe quantizes only its Conv layers, i.e. 1.8 of
# 27.8 M weights (its pointwise layers are MatMul), so "int8" is almost FP32 for that model. "int8full" = the same
# model quantized with the all-operator MinMax recipe (fold-1 validation agreement 99.0 %), reported separately.
EXTRA_INT8 = {"baseline_convnext_tiny": "minmax_all"}


def precs(g, b):
    return PRECISIONS + (("int8full",) if name(g, b) in EXTRA_INT8 else ())
FOLDS, SEED = (1, 2, 3, 4, 5), 0
THREADS = (1, 4)
N_WARM, N_TIMED, N_CALIB = 50, 500, 200
TARGET_RISK = 0.02
EVAL_THREADS = int(os.environ.get("PHASE4_EVAL_THREADS", "16"))


def name(group, bb):
    return f"{'h2' if group == 'h2' else 'baseline'}_{bb}"


def run_dir(group, bb, k):
    return CKPT / bb / f"{group}_main_f{k}_s{SEED}"


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------------------------- data
def load_data():
    import pandas as pd
    z = np.load(PROC / "h2_256.npz")
    meta = pd.read_csv(PROC / "inner_splits.csv", dtype={"pid": str, "pid_root": str})
    assert (z["slice_id"] == meta.slice_id.values).all()
    return z["image"], z["tumor"], meta


def x_of(images, idx):
    return (images[idx].astype(np.float32) / 255.0)[:, None]


# ----------------------------------------------------------------------------------------------- export
def load_core(group, bb, k):
    import torch
    from src.models.baselines.backbones import build_model
    from src.models.h2.h2_model import H2Model
    m = H2Model(bb, pretrained=False) if group == "h2" else build_model(bb, pretrained=False)
    sd = torch.load(CKPT_SRC / group / bb / f"main_f{k}_s{SEED}" / "best_model.pt", map_location="cpu",
                    weights_only=False)["model_state"]
    m.load_state_dict(sd)
    core = m.base if group == "h2" else m                     # H2 inference = main logits + 8 x 8 CAM only
    return core.eval()


def model_info(core):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    params = sum(p.numel() for p in core.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        core(torch.zeros(1, 1, 256, 256), return_features=True)
    return {"params_m": params / 1e6, "gmacs": fc.get_total_flops() / 2e9}


def export_fp32(core, path):
    import torch

    class Wrap(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

        def forward(self, x):
            return self.c(x, return_features=True)

    x = torch.rand(2, 1, 256, 256)
    kw = dict(input_names=["image"], output_names=["logits", "fmap"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "fmap": {0: "batch"}})
    # the wrapper must be in eval mode: the exporter restores the wrapper's mode recursively afterwards, so a
    # wrapper left in training mode would switch the model's BatchNorm layers to batch statistics
    wrap = Wrap(core).eval()
    try:
        torch.onnx.export(wrap, (x,), str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(wrap, (x,), str(path), **kw)
    core.eval()


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_run(sess, x, bs=32):
    lg, fm = [], []
    for s in range(0, len(x), bs):
        a, b = sess.run(["logits", "fmap"], {"image": x[s:s + bs]})
        lg.append(a.astype(np.float32))
        fm.append(b.astype(np.float32))
    return np.concatenate(lg), np.concatenate(fm)


class _Reader:
    def __init__(self, x):
        self.items = iter([{"image": x[i:i + 1]} for i in range(len(x))])

    def get_next(self):
        return next(self.items, None)

    def rewind(self):
        pass


# INT8 recipes, all static QDQ with per-channel weights and 200 calibration-role slices. Pre-declared candidate set;
# one recipe per backbone is chosen by top-1 agreement with FP32 on the fold-1 VALIDATION slices (never test), ties ->
# earlier recipe, and then used for all five folds. A recipe that cannot run (out of memory) is recorded as
# infeasible and skipped. MobileNetV3 loses ~25 points with plain MinMax (smoke test 20/11/2026).
RECIPES = {
    "minmax_all": dict(calibrate_method="MinMax"),
    "percentile_all": dict(calibrate_method="Percentile"),
    "percentile_conv_noends": dict(calibrate_method="Percentile", op_types_to_quantize=["Conv"], exclude_ends=True),
    "percentile_conv_noends_u8u8": dict(calibrate_method="Percentile", op_types_to_quantize=["Conv"], exclude_ends=True,
                                        reduce_range=False, weight_type="QUInt8"),
}


def calib_idx(meta, k):
    cal = np.flatnonzero(meta[f"role_f{k}"].values == "cal")
    return np.sort(np.random.default_rng(SEED).choice(cal, size=min(N_CALIB, len(cal)), replace=False))


def quantize(prep, dst, xc, recipe):
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    r = dict(RECIPES[recipe])
    kw = dict(quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=r.pop("reduce_range", True),
              activation_type=QuantType.QUInt8, weight_type=getattr(QuantType, r.pop("weight_type", "QInt8")),
              calibrate_method=getattr(CalibrationMethod, r.pop("calibrate_method")))
    if r.pop("exclude_ends", False):                                      # first and last convolution stay FP32
        convs = [n.name for n in onnx.load(str(prep)).graph.node if n.op_type == "Conv"]
        kw["nodes_to_exclude"] = [convs[0], convs[-1]]
    kw.update(r)
    # histogram calibrators keep every intermediate tensor of every calibration image in RAM (ConvNeXt-Tiny ran
    # out of memory on the 32 GB laptop): reduce and release them every 7 images (N_CALIB must not be a multiple: ORT
    # raises "No data is collected" on an empty last chunk)
    kw["extra_options"] = {**kw.get("extra_options", {}), "CalibMaxIntermediateOutputs": 7}
    quantize_static(str(prep), str(dst), _Reader(xc), **kw)
    for f in Path(dst).parent.glob("*.data"):
        f.unlink()


def to_fp16(src, dst):
    """FP16 weights and activations; the head (ReduceMean + Gemm) stays FP32 because the converter mistypes a tensor
    that is both a graph output (fmap) and the input of another node."""
    import onnx
    from onnxconverter_common import float16
    m = onnx.load(str(src))
    blk = [n.name for n in m.graph.node if n.op_type in ("ReduceMean", "Gemm")]
    onnx.save(float16.convert_float_to_float16(m, keep_io_types=True, node_block_list=blk), str(dst))


def stage_select_int8():
    import logging
    import warnings
    import torch
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from src.utils.progress import Progress
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    torch.set_num_threads(EVAL_THREADS)
    out = LOGS / "int8_recipe.json"
    sel = json.loads(out.read_text()) if out.exists() else {}
    images, _, meta = load_data()
    va = np.flatnonzero(meta["role_f1"].values == "val")
    xv, yv = x_of(images, va), meta.label.values[va]
    xc = x_of(images, calib_idx(meta, 1))
    tmp = LOGS / "_int8_select"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(g, b) for g, b in MODELS if name(g, b) not in sel]
    bar = Progress(len(MODELS) * len(RECIPES), already_done=(len(MODELS) - len(todo)) * len(RECIPES), unit="recipe")
    for g, b in todo:
        f32 = tmp / "fp32.onnx"
        export_fp32(load_core(g, b, 1), f32)
        quant_pre_process(str(f32), str(tmp / "prep.onnx"), skip_symbolic_shape=True)
        ref = ort_run(ort_session(f32, EVAL_THREADS), xv)[0].argmax(1)
        res = {}
        for rc in RECIPES:
            try:
                quantize(tmp / "prep.onnx", tmp / "q.onnx", xc, rc)
                pr = ort_run(ort_session(tmp / "q.onnx", EVAL_THREADS), xv)[0].argmax(1)
            except Exception as e:                       # noqa: BLE001  histogram calibration of ConvNeXt-Tiny
                res[rc] = {"val_agree_fp32": -1.0, "error": f"infeasible: {e}"[:300]}   # exhausts 32 GB RAM
                bar.step(f"{name(g, b)} {rc}: FAILED (out of memory)")
                continue
            res[rc] = {"val_agree_fp32": float((pr == ref).mean()), "val_acc": float((pr == yv).mean())}
            bar.step(f"{name(g, b)} {rc}: FP32 agreement {100 * res[rc]['val_agree_fp32']:.1f}%")
        best = max(RECIPES, key=lambda rc: res[rc]["val_agree_fp32"])     # max keeps the first of ties
        sel[name(g, b)] = {"recipe": best, "fp32_val_acc": float((ref == yv).mean()), "candidates": res}
        out.write_text(json.dumps(sel, indent=1))
    for f in tmp.glob("*"):
        f.unlink()
    tmp.rmdir()


def stage_export():
    import torch
    import onnx
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from src.utils.progress import Progress

    import logging
    import warnings
    warnings.filterwarnings("ignore")                  # thousands of fp16 truncation warnings per model
    logging.getLogger().setLevel(logging.ERROR)        # per-channel axis warnings of the quantizer
    torch.set_num_threads(EVAL_THREADS)
    images, _, meta = load_data()
    recipes = {m: v["recipe"] for m, v in json.loads((LOGS / "int8_recipe.json").read_text()).items()}
    info_path = LOGS / "model_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    todo = [(g, b, k) for g, b in MODELS for k in FOLDS]
    done = sum(all((run_dir(g, b, k) / f"{p}.onnx").exists() for p in PRECISIONS) for g, b, k in todo)
    bar = Progress(len(todo), already_done=done)
    for g, b, k in todo:
        d = run_dir(g, b, k)
        if all((d / f"{p}.onnx").exists() for p in PRECISIONS):
            continue
        d.mkdir(parents=True, exist_ok=True)
        core = load_core(g, b, k)
        if name(g, b) not in info:
            info[name(g, b)] = model_info(core)
            info_path.parent.mkdir(parents=True, exist_ok=True)
            info_path.write_text(json.dumps(info, indent=1))
        w = core.head.fc.weight.detach().numpy().astype(np.float32)
        np.savez(d / "head.npz", weight=w, bias=core.head.fc.bias.detach().numpy().astype(np.float32))
        export_fp32(core, d / "fp32.onnx")
        onnx.checker.check_model(str(d / "fp32.onnx"))
        # FP32 ONNX vs PyTorch FP32 on CPU (8 test slices)
        idx = np.flatnonzero(meta[f"role_f{k}"].values == "test")[:8]
        x = x_of(images, idx)
        with torch.no_grad():
            ref = core(torch.from_numpy(x), return_features=True)
        lg, fm = ort_run(ort_session(d / "fp32.onnx", EVAL_THREADS), x)
        chk = {"max_abs_logit_diff": float(np.abs(lg - ref[0].numpy()).max()),
               "max_abs_fmap_diff": float(np.abs(fm - ref[1].numpy()).max())}
        to_fp16(d / "fp32.onnx", d / "fp16.onnx")
        cal = calib_idx(meta, k)
        prep = d / "_prep.onnx"
        quant_pre_process(str(d / "fp32.onnx"), str(prep), skip_symbolic_shape=True)
        quantize(prep, d / "int8.onnx", x_of(images, cal), recipes[name(g, b)])
        prep.unlink(missing_ok=True)
        chk.update({f"size_mb_{p}": (d / f"{p}.onnx").stat().st_size / 2 ** 20 for p in PRECISIONS})
        chk["int8_recipe"] = recipes[name(g, b)]
        chk["calib_slice_ids"] = meta.slice_id.values[cal].tolist()
        (d / "export_check.json").write_text(json.dumps(chk, indent=1))
        bar.step(f"{name(g, b)}_f{k} (|Δlogit| {chk['max_abs_logit_diff']:.1e})")


# ----------------------------------------------------------------------------------------------- fidelity
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cams_true(fmap, w, y):
    return np.einsum("bc,bchw->bhw", w[y], fmap)


def pearson_rows(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def localization(cam8, tumor):
    import torch
    import torch.nn.functional as F
    from src.xai.metrics.localization import slice_metrics
    out = {"iou": [], "pg": [], "ebpg": []}
    for s in range(0, len(cam8), 128):
        c = F.relu(torch.from_numpy(cam8[s:s + 128])).unsqueeze(1)
        c = F.interpolate(c, size=(256, 256), mode="bilinear", align_corners=False).squeeze(1)
        m = slice_metrics(c, torch.from_numpy(tumor[s:s + 128]).unsqueeze(1))
        for key in out:
            out[key].append(m[key])
    return {key: np.concatenate(v) for key, v in out.items()}



def stage_export_extra():
    """int8full ONNX files of the post-hoc sensitivity models (EXTRA_INT8), same calibration slices as int8."""
    import logging
    import warnings
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from src.utils.progress import Progress
    warnings.filterwarnings("ignore")
    logging.getLogger().setLevel(logging.ERROR)
    images, _, meta = load_data()
    todo = [(g, b, k) for g, b in MODELS if name(g, b) in EXTRA_INT8 for k in FOLDS]
    bar = Progress(len(todo), already_done=sum((run_dir(g, b, k) / "int8full.onnx").exists() for g, b, k in todo))
    for g, b, k in todo:
        d = run_dir(g, b, k)
        if (d / "int8full.onnx").exists():
            continue
        prep = d / "_prep.onnx"
        quant_pre_process(str(d / "fp32.onnx"), str(prep), skip_symbolic_shape=True)
        quantize(prep, d / "int8full.onnx", x_of(images, calib_idx(meta, k)), EXTRA_INT8[name(g, b)])
        prep.unlink(missing_ok=True)
        bar.step(f"{name(g, b)}_f{k} int8full")


def stage_fidelity():
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score
    from src.uncertainty.calibration import ece, fit_temperature
    from src.utils.progress import Progress

    torch.set_num_threads(EVAL_THREADS)
    images, tumor, meta = load_data()
    out_csv = LOGS / "fidelity.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    have = {(r["model"], r["precision"], r["fold"]) for r in rows}
    todo = [(g, b, k, p) for g, b in MODELS for k in FOLDS for p in precs(g, b)]
    bar = Progress(len(todo), already_done=sum((name(g, b), p, k) in have for g, b, k, p in todo))
    (LOGS / "fidelity").mkdir(parents=True, exist_ok=True)
    for g, b in MODELS:
        for k in FOLDS:
            d = run_dir(g, b, k)
            w = np.load(d / "head.npz")["weight"]
            te = np.flatnonzero(meta[f"role_f{k}"].values == "test")
            ca = np.flatnonzero(meta[f"role_f{k}"].values == "cal")
            y_te, y_ca = meta.label.values[te], meta.label.values[ca]
            ref = np.load(ROOT / "outputs" / "logs" / g / b / f"main_f{k}_s{SEED}" / "preds.npz")
            assert np.array_equal(ref["test_slice_id"], meta.slice_id.values[te])
            fp32 = None
            for p in precs(g, b):
                npz = LOGS / "fidelity" / f"{name(g, b)}_f{k}_{p}.npz"
                if (name(g, b), p, k) in have and npz.exists() and p != "fp32":
                    continue
                t0 = time.time()
                if npz.exists():
                    r = np.load(npz)
                    lg_te, lg_ca, cam = r["test_logits"], r["cal_logits"], r["cam_true"]
                else:
                    try:
                        sess = ort_session(d / f"{p}.onnx", EVAL_THREADS)
                    except Exception as e:                       # noqa: BLE001 (record unsupported precisions)
                        rows.append({"model": name(g, b), "precision": p, "fold": k, "status": f"error: {e}"[:300]})
                        bar.step(f"{name(g, b)}_f{k}_{p} ERROR")
                        continue
                    lg_te, fm_te = ort_run(sess, x_of(images, te))
                    lg_ca, _ = ort_run(sess, x_of(images, ca))
                    cam = cams_true(fm_te, w, y_te).astype(np.float32)
                    np.savez_compressed(npz, test_logits=lg_te, cal_logits=lg_ca, cam_true=cam,
                                        test_slice_id=meta.slice_id.values[te])
                if p == "fp32":
                    t32 = fit_temperature(lg_ca, y_ca)
                    msp_ca = softmax(lg_ca / t32).max(1)
                    order = np.argsort(-msp_ca, kind="stable")
                    risk = np.cumsum(softmax(lg_ca / t32).argmax(1)[order] != y_ca[order]) / np.arange(1, len(ca) + 1)
                    good = np.flatnonzero(risk <= TARGET_RISK)
                    tau = float(msp_ca[order][good.max()]) if len(good) else float(msp_ca.max()) + 1e-9
                    fp32 = {"logits": lg_te, "cam": cam, "T": t32, "tau": tau}
                    np.savez(d / "head.npz", weight=w, bias=np.load(d / "head.npz")["bias"], T=t32, tau=tau)
                    if (name(g, b), p, k) in have:
                        continue
                pt = softmax(lg_te / fp32["T"])
                pred = pt.argmax(1)
                keep = pt.max(1) >= fp32["tau"]
                loc = localization(cam, tumor[te])
                rows.append({
                    "model": name(g, b), "precision": p, "fold": k, "status": "ok", "n_test": len(te),
                    "macro_f1": f1_score(y_te, pred, average="macro"), "acc": float((pred == y_te).mean()),
                    "ece_T32": ece(pt, y_te), "ece_refit": ece(softmax(lg_te / fit_temperature(lg_ca, y_ca)), y_te),
                    "ece_raw": ece(softmax(lg_te), y_te), "T32": fp32["T"], "tau32": fp32["tau"],
                    "agree_fp32": float((pred == fp32["logits"].argmax(1)).mean()),
                    "max_abs_logit_diff": float(np.abs(lg_te - fp32["logits"]).max()),
                    "agree_gpu_ref": float((pred == ref["test_logits"].argmax(1)).mean()),
                    "macro_f1_gpu_ref": f1_score(y_te, ref["test_logits"].argmax(1), average="macro"),
                    "cam_corr_fp32": float(np.median(pearson_rows(cam, fp32["cam"]))),
                    "iou": float(loc["iou"].mean()), "pg": float(loc["pg"].mean()), "ebpg": float(loc["ebpg"].mean()),
                    "coverage_tau": float(keep.mean()),
                    "risk_tau": float((pred[keep] != y_te[keep]).mean()) if keep.any() else np.nan,
                    "eval_s": time.time() - t0})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                bar.step(f"{name(g, b)}_f{k}_{p} F1 {100 * rows[-1]['macro_f1']:.2f}")


# ----------------------------------------------------------------------------------------------- latency
def peak_rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024           # Linux: KiB
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2 ** 20                     # Windows


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 20


def bench(onnx_path, head_path, threads, out_json):
    """One configuration in a fresh process: raw int16 slice -> preprocessing -> ONNX -> CAM -> MSP decision."""
    from PIL import Image
    from src.datasets.preprocess_h2 import MARGIN, head_mask, normalise, pad_square_resize
    import onnxruntime as ort

    affinity = None
    if host_tag() == "i9_14900hx":                       # hybrid CPU: pin to physical P-cores (logical 0,2,4,6)
        import psutil
        affinity = [0, 2, 4, 6]
        psutil.Process().cpu_affinity(affinity)
    raw = np.load(RAW_SAMPLE)["raw"]
    h = np.load(head_path)
    w, t, tau = h["weight"], float(h["T"]), float(h["tau"])
    ram0 = rss_mb()
    sess = ort_session(onnx_path, threads)
    ram_sess = rss_mb()

    def preprocess(img):
        norm = normalise(img.astype(np.float32))
        hm = head_mask(norm)
        ys, xs = np.nonzero(hm)
        y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + 1 + MARGIN, img.shape[0])
        x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + 1 + MARGIN, img.shape[1])
        im = pad_square_resize(norm[y0:y1, x0:x1], Image.BILINEAR)
        u8 = np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8)          # same quantisation as h2_256.npz
        return (u8.astype(np.float32) / 255.0)[None, None]

    def post(logits, fmap):
        z = logits[0] / t
        p = np.exp(z - z.max())
        p /= p.sum()
        c = int(p.argmax())
        cam = np.maximum(np.tensordot(w[c], fmap[0].astype(np.float32), axes=1), 0).astype(np.float32)
        cam = np.asarray(Image.fromarray(cam).resize((256, 256), Image.BILINEAR))
        return c, float(p[c]), bool(p[c] >= tau), cam

    times = []
    for i in range(N_WARM + N_TIMED):
        img = raw[i % len(raw)]
        t0 = time.perf_counter()
        x = preprocess(img)
        t1 = time.perf_counter()
        lg, fm = sess.run(["logits", "fmap"], {"image": x})
        t2 = time.perf_counter()
        post(lg, fm)
        t3 = time.perf_counter()
        if i >= N_WARM:
            times.append((t1 - t0, t2 - t1, t3 - t2, t3 - t0))
    a = np.array(times) * 1000
    res = {"onnx": Path(onnx_path).as_posix(), "threads": threads, "n_warm": N_WARM, "n_timed": N_TIMED}
    for j, key in enumerate(("pre", "net", "post", "total")):
        res[f"{key}_p50_ms"], res[f"{key}_p95_ms"] = float(np.percentile(a[:, j], 50)), float(np.percentile(a[:, j], 95))
        res[f"{key}_mean_ms"] = float(a[:, j].mean())
    res.update({"cpu_affinity": affinity, "peak_ram_mb": peak_rss_mb(), "ram_before_session_mb": ram0, "ram_after_session_mb": ram_sess,
                "onnxruntime": ort.__version__, "cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                "platform": platform.platform(), "python": platform.python_version(),
                "loadavg": os.getloadavg() if hasattr(os, "getloadavg") else None,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    Path(out_json).write_text(json.dumps(res, indent=1))


def cpu_name():
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "win32":
        try:
            return subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:                                                       # noqa: BLE001
            pass
    return platform.processor()


def host_tag():
    c = cpu_name().lower()
    return "epyc7302" if "epyc 7302" in c else ("i9_14900hx" if "14900hx" in c else
                                                 "".join(ch for ch in c if ch.isalnum())[:20])


def stage_latency():
    from src.utils.progress import Progress
    if not RAW_SAMPLE.exists():
        raise SystemExit(f"missing {RAW_SAMPLE.relative_to(ROOT)}: run --prepare-raw on the laptop and upload it")
    out = LOGS / "latency" / host_tag()
    out.mkdir(parents=True, exist_ok=True)
    todo = [(g, b, p, n) for g, b in MODELS for p in precs(g, b) for n in THREADS]
    path = lambda g, b, p, n: out / f"{name(g, b)}_{p}_t{n}.json"                  # noqa: E731
    bar = Progress(len(todo), already_done=sum(path(*c).exists() for c in todo), unit="config")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1"}
    for g, b, p, n in todo:
        if path(g, b, p, n).exists():
            continue
        d = run_dir(g, b, 1)
        r = subprocess.run([sys.executable, "-u", __file__, "--bench", str(d / f"{p}.onnx"), str(d / "head.npz"),
                            str(n), str(path(g, b, p, n))], env=env, capture_output=True, text=True)
        if r.returncode:
            path(g, b, p, n).write_text(json.dumps({"error": r.stderr[-1500:], "threads": n}))
            bar.step(f"{name(g, b)} {p} t{n} ERROR")
            continue
        res = json.loads(path(g, b, p, n).read_text())
        bar.step(f"{name(g, b)} {p} t{n}: p50 {res['total_p50_ms']:.1f} ms (network {res['net_p50_ms']:.1f})")


# ----------------------------------------------------------------------------------------------- raw sample
def stage_prepare_raw():
    import h5py
    import pandas as pd
    df = pd.read_csv(PROC / "folds_5cv.csv", dtype={"pid": str})
    cand = df[df.fold == 1]
    rng = np.random.default_rng(SEED)
    raws, ids = [], []
    for i in rng.permutation(len(cand)):
        r = cand.iloc[i]
        with h5py.File(ROOT / r.file_path, "r") as f:
            img = np.array(f["cjdata"]["image"]).T
        if img.shape == (512, 512):
            raws.append(img.astype(np.int16))
            ids.append(int(r.slice_id))
        if len(raws) == 64:
            break
    RAW_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW_SAMPLE, raw=np.stack(raws), slice_id=np.array(ids, np.int32))
    log(f"wrote {RAW_SAMPLE.relative_to(ROOT)}: {len(raws)} raw 512x512 int16 slices of fold-1 test patients")


# ----------------------------------------------------------------------------------------------- summary
def stage_summarize():
    import pandas as pd
    from src.utils.excel_logger import MasterExcelLogger
    info = json.loads((LOGS / "model_info.json").read_text())
    fid = pd.read_csv(LOGS / "fidelity.csv")
    fid = fid[fid.status == "ok"]
    agg = fid.groupby(["model", "precision"]).agg(
        macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), acc=("acc", "mean"), ece=("ece_T32", "mean"),
        ece_refit=("ece_refit", "mean"), agree_fp32=("agree_fp32", "mean"), cam_corr_fp32=("cam_corr_fp32", "mean"),
        iou=("iou", "mean"), pg=("pg", "mean"), ebpg=("ebpg", "mean"), coverage_tau=("coverage_tau", "mean"),
        risk_tau=("risk_tau", "mean"), max_abs_logit_diff=("max_abs_logit_diff", "max"),
        agree_gpu_ref=("agree_gpu_ref", "mean"), macro_f1_gpu_ref=("macro_f1_gpu_ref", "mean")).reset_index()
    base = fid[fid.precision == "fp32"].set_index(["model", "fold"]).macro_f1
    fid = fid.assign(d_f1=fid.macro_f1.values - base.reindex(list(zip(fid.model, fid.fold))).values)
    d = fid.groupby(["model", "precision"]).d_f1.agg(d_f1_mean="mean", d_f1_maxabs=lambda s: s.abs().max())
    agg = agg.merge(d.reset_index(), on=["model", "precision"])
    rows, xl = [], []
    for host in sorted((LOGS / "latency").glob("*")):
        for f in sorted(host.glob("*.json")):
            r = json.loads(f.read_text())
            mdl, prec, thr = f.stem.rsplit("_", 2)
            a = agg[(agg.model == mdl) & (agg.precision == prec)]
            size = (CKPT / mdl.split("_", 1)[1] / f"{'h2' if mdl.startswith('h2') else 'baselines_4090'}_main_f1_s0"
                    / f"{prec}.onnx")
            row = {"host": host.name, "model": mdl, "precision": prec, "threads": int(thr[1:]),
                   **info.get(mdl, {}), "size_mb": size.stat().st_size / 2 ** 20 if size.exists() else np.nan,
                   **{k: r.get(k) for k in ("total_p50_ms", "total_p95_ms", "net_p50_ms", "net_p95_ms", "pre_p50_ms",
                                            "post_p50_ms", "peak_ram_mb", "cpu", "onnxruntime", "error")},
                   **(a.drop(columns=["model", "precision"]).iloc[0].to_dict() if len(a) else {})}
            rows.append(row)
            xl.append({"model": mdl, "precision": prec, "threads": row["threads"], "cpu": row["cpu"],
                       "params_m": row.get("params_m"), "gflops": 2 * row.get("gmacs", np.nan),
                       "size_mb": row["size_mb"], "latency_p50_ms": row["total_p50_ms"],
                       "latency_p95_ms": row["total_p95_ms"], "net_p50_ms": row["net_p50_ms"],
                       "net_p95_ms": row["net_p95_ms"], "peak_ram_mb": row["peak_ram_mb"],
                       "macro_f1": row.get("macro_f1"), "d_f1_vs_fp32": row.get("d_f1_mean"),
                       "agree_fp32": row.get("agree_fp32"), "ece": row.get("ece"), "pg": row.get("pg"),
                       "iou": row.get("iou"), "coverage_tau": row.get("coverage_tau"), "risk_tau": row.get("risk_tau"),
                       "onnxruntime": row["onnxruntime"]})
    pd.DataFrame(rows).to_csv(LOGS / "summary_phase4.csv", index=False)
    agg.to_csv(LOGS / "fidelity_summary.csv", index=False)
    MasterExcelLogger().upsert("CPU_Deployment", xl)
    log(f"wrote {len(rows)} rows -> outputs/logs/phase4/summary_phase4.csv and sheet CPU_Deployment")


def main():
    ap = argparse.ArgumentParser()
    for s in ("prepare-raw", "select-int8", "export", "export-extra", "fidelity", "latency", "summarize", "all"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("--bench", nargs=4, metavar=("ONNX", "HEAD", "THREADS", "OUT"))
    a = ap.parse_args()
    if a.bench:
        return bench(a.bench[0], a.bench[1], int(a.bench[2]), a.bench[3])
    LOGS.mkdir(parents=True, exist_ok=True)
    if a.prepare_raw:
        stage_prepare_raw()
    if a.select_int8 or a.all:
        log("==== Phase 4 step 0/3: choose the INT8 recipe on fold-1 validation (agreement with FP32)")
        stage_select_int8()
    if a.export or a.all:
        log("==== Phase 4 step 1/3: export ONNX FP32 / FP16 / INT8")
        stage_export()
    if a.export_extra or a.all:
        stage_export_extra()
    if a.fidelity or a.all:
        log("==== Phase 4 step 2/3: fidelity after conversion (5 folds, ONNX Runtime CPU)")
        stage_fidelity()
    if a.latency or a.all:
        log(f"==== Phase 4 step 3/3: end-to-end CPU latency ({cpu_name()})")
        stage_latency()
    if a.summarize:
        stage_summarize()
    if a.all:
        (LOGS / "PHASE4_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        log("==== Phase 4 done")


if __name__ == "__main__":
    main()

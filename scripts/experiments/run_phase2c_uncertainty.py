#!/usr/bin/env python3
"""
run_phase2c_uncertainty.py - Phase 2C (RQ3): calibration, split conformal prediction and explanation-aware
selective prediction for every main run (5 folds x seeds 0-2) of Baseline / H2 MobileNetV3-Large,
Baseline / H2 EfficientNet-B0 and RRR MobileNetV3-Large, plus the 5-member deep ensemble of MobileNetV3-Large.

Leakage rule: every fitted quantity (temperature T, conformal quantile q, risk-model weights and scaler) is
fitted on the CALIBRATION slices of the run only, then applied ONCE to its test slices. tumorMask is not used.

Logits are the ones saved by the RTX 4090 runs (outputs/logs/<group>/<bb>/main_f<k>_s<s>/preds.npz). The
explanation features (src/uncertainty/risk_features.py) are computed here with the same checkpoints.
Scores per test slice (higher = more confident):
  msp        max softmax probability after temperature scaling (confidence only)
  lr_conf    logistic regression of P(error) on [MSP, entropy, margin]                 (plan ablation A7)
  lr_xai     logistic regression on [MSP, entropy, margin] + 5 mask-free explanation features  (A6, H2-EA)
Abstention threshold tau (plan 4.4): for each score, the lowest confidence threshold whose selective risk on the
CALIBRATION slices is <= 2 % (largest coverage); the logistic-regression scores use 5-fold out-of-fold predictions
on the calibration set for this choice (the final model is refitted on the whole calibration set), so tau is not
tuned on in-sample scores. tau is then applied once to the test slices (coverage and risk at tau).
Output: outputs/logs/uncertainty/<group>/<bb>/main_f<k>_s<s>/unc.npz + summary.json, and
        outputs/logs/uncertainty/ensemble/mobilenetv3_large/main_f<k>/unc.npz (+ summary.json).
Usage:  python scripts/experiments/run_phase2c_uncertainty.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments.run_phase2b_xai import RUNS, load  # noqa: E402
from src.datasets.h2_data import H2Data  # noqa: E402
from src.uncertainty.calibration import brier, ece, fit_temperature, nll  # noqa: E402
from src.uncertainty.conformal import conformal_quantile, prediction_sets, set_metrics  # noqa: E402
from src.uncertainty.risk_features import FEATURES, explanation_features  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "uncertainty"
ALPHAS = (0.05, 0.10)


def conf_feats(p):
    s = np.sort(p, 1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return np.stack([s[:, -1], ent, s[:, -1] - s[:, -2]], 1)


def calib_block(lg_cal, y_cal, lg_test, y_test, pid_test):
    t = fit_temperature(lg_cal, y_cal)
    pc, pt_raw, pt = softmax(lg_cal / t), softmax(lg_test), softmax(lg_test / t)
    out = {"temperature": t}
    for tag, p in (("before", pt_raw), ("after", pt)):
        out.update({f"ece_{tag}": ece(p, y_test), f"nll_{tag}": nll(p, y_test), f"brier_{tag}": brier(p, y_test)})
    for a in ALPHAS:
        q = conformal_quantile(pc, y_cal, a)
        m = set_metrics(prediction_sets(pt, q), y_test, pid_test)
        out.update({f"cp{int(a * 100):02d}_q": q, **{f"cp{int(a * 100):02d}_{k}": v for k, v in m.items()}})
    return t, pc, pt, out


@torch.no_grad()
def features(model, data, idx, yhat, dev):
    rows = []
    for s in range(0, len(idx), 64):
        bi = idx[s:s + 64]
        x, _, _, h = data.batch(bi)
        f = explanation_features(model, x, h, torch.as_tensor(yhat[s:s + 64], device=dev))
        rows.append(np.stack([f[k].float().cpu().numpy() for k in FEATURES], 1))
    return np.concatenate(rows)


TARGET_RISK = 0.02


def _lr():
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def risk_model(x_cal, err_cal, x_test):
    """-> (risk on test, out-of-fold risk on cal, standardized coefficients)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    m = _lr().fit(x_cal, err_cal)
    n_splits = int(min(5, err_cal.sum()))
    oof = cross_val_predict(_lr(), x_cal, err_cal, cv=StratifiedKFold(n_splits, shuffle=True, random_state=0),
                            method="predict_proba")[:, 1] if n_splits >= 2 else m.predict_proba(x_cal)[:, 1]
    return m.predict_proba(x_test)[:, 1], oof, m[-1].coef_[0]


def choose_tau(conf_cal, ok_cal, target=TARGET_RISK):
    """Lowest threshold whose calibration selective risk is <= target (largest coverage)."""
    order = np.argsort(-conf_cal, kind="stable")
    risk = np.cumsum(~ok_cal[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(risk <= target)
    return float(conf_cal[order][good.max()]) if len(good) else float(conf_cal.max()) + 1e-9


def tau_block(name, conf_cal, ok_cal, conf_test, ok_test):
    tau = choose_tau(conf_cal, ok_cal)
    keep = conf_test >= tau
    return {f"tau_{name}": tau, f"tau_{name}_cal_coverage": float((conf_cal >= tau).mean()),
            f"tau_{name}_test_coverage": float(keep.mean()),
            f"tau_{name}_test_risk": float((~ok_test[keep]).mean()) if keep.any() else np.nan}


def run_one(data, group, bb, k, s, dev):
    out = OUT / group / bb / f"main_f{k}_s{s}"
    if (out / "summary.json").exists():
        return None
    z = np.load(LOGS / group / bb / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
    idx_c, idx_t = data.indices(k, "cal"), data.indices(k, "test")
    assert (data.slice_id[idx_c] == z["cal_slice_id"]).all() and (data.slice_id[idx_t] == z["test_slice_id"]).all()
    yc, yt, pid_t = z["cal_y"].astype(int), z["test_y"].astype(int), z["test_pid"].astype(str)
    t, pc, pt, summ = calib_block(z["cal_logits"], yc, z["test_logits"], yt, pid_t)
    model = load(group, bb, k, s, dev)
    fc = features(model, data, idx_c, pc.argmax(1), dev)
    ft = features(model, data, idx_t, pt.argmax(1), dev)
    err_c = pc.argmax(1) != yc
    cc, ct = conf_feats(pc), conf_feats(pt)
    if err_c.sum() >= 2:
        r_conf, o_conf, w_conf = risk_model(cc, err_c, ct)
        r_xai, o_xai, w_xai = risk_model(np.hstack([cc, fc]), err_c, np.hstack([ct, ft]))
    else:                                                     # too few calibration errors: fall back to MSP
        r_conf = r_xai = 1 - ct[:, 0]
        o_conf = o_xai = 1 - cc[:, 0]
        w_conf, w_xai = np.zeros(3), np.zeros(3 + len(FEATURES))
    ok_c, ok_t = ~err_c, pt.argmax(1) == yt
    for nm, cal_s, test_s in (("msp", cc[:, 0], ct[:, 0]), ("lr_conf", -o_conf, -r_conf), ("lr_xai", -o_xai, -r_xai)):
        summ.update(tau_block(nm, cal_s, ok_c, test_s, ok_t))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "unc.npz", probs_T=pt.astype(np.float32),
                        y=yt.astype(np.int8), pid=pid_t, slice_id=z["test_slice_id"], msp=ct[:, 0],
                        conf_lr=-r_conf, conf_xai=-r_xai, feats=ft.astype(np.float32))
    summ.update({"run_id": f"{group}/{bb}/main_f{k}_s{s}", "group": group, "backbone": bb, "fold": k, "seed": s,
                 "n_cal": int(len(yc)), "n_cal_errors": int(err_c.sum()), "n_test": int(len(yt)),
                 "w_conf": w_conf.tolist(), "w_xai": w_xai.tolist(), "features": ["msp", "entropy", "margin"] + FEATURES})
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def run_ensemble(k):
    out = OUT / "ensemble" / "mobilenetv3_large" / f"main_f{k}"
    if (out / "summary.json").exists():
        return None
    zs = [np.load(LOGS / "baselines_4090" / "mobilenetv3_large" / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
          for s in range(5)]
    for r in ("cal", "test"):
        assert all((z[f"{r}_slice_id"] == zs[0][f"{r}_slice_id"]).all() for z in zs)
    # ensemble log-probabilities = log of the mean member softmax; T is fitted on them (cal only)
    lg = {r: np.log(np.clip(np.mean([softmax(z[f"{r}_logits"]) for z in zs], 0), 1e-12, 1)) for r in ("cal", "test")}
    z0 = zs[0]
    yc, yt, pid_t = z0["cal_y"].astype(int), z0["test_y"].astype(int), z0["test_pid"].astype(str)
    t, pc, pt, summ = calib_block(lg["cal"], yc, lg["test"], yt, pid_t)
    summ.update(tau_block("msp", pc.max(1), pc.argmax(1) == yc, pt.max(1), pt.argmax(1) == yt))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "unc.npz", probs_T=pt.astype(np.float32), y=yt.astype(np.int8), pid=pid_t,
                        slice_id=z0["test_slice_id"], msp=pt.max(1), conf_lr=pt.max(1), conf_xai=pt.max(1))
    summ.update({"run_id": f"ensemble/mobilenetv3_large/main_f{k}", "group": "ensemble",
                 "backbone": "mobilenetv3_large", "fold": k, "seed": -1, "n_test": int(len(yt))})
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return summ


def main():
    dev = torch.device("cuda")
    data = H2Data("main")
    for k in range(1, 6):
        r = run_ensemble(k)
        print(f"ensemble f{k}: {'skipped' if r is None else 'T = %.3f' % r['temperature']}", flush=True)
    todo = [(g, bb, k, s) for g, bb in RUNS for k in range(1, 6) for s in range(3)]
    for n, (g, bb, k, s) in enumerate(todo, 1):
        r = run_one(data, g, bb, k, s, dev)
        if r:
            print(f"[{n}/{len(todo)}] {r['run_id']}  T {r['temperature']:.2f}  ECE {r['ece_before']:.3f}->"
                  f"{r['ece_after']:.3f}  CP90 cov {r['cp10_coverage']:.3f} size {r['cp10_avg_set_size']:.2f}  "
                  f"cal errors {r['n_cal_errors']}", flush=True)
    print("==== done", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_risk_control.py - post-hoc analysis (declared after Phase 3, 21/11/2026): abstention threshold with a
finite-sample guarantee on the selective risk, replacing the plug-in threshold of Phase 2C.

Why: the plug-in tau (lowest MSP threshold whose CALIBRATION selective risk is <= 2 %) gives 2.9-3.5 % risk on the
test slices (tau_bootstrap.csv), i.e. the 2 % target is missed systematically because the calibration estimate is
optimistic at the selected threshold (winner's curse).

Method: Learn-then-Test (Angelopoulos et al., 2021) with fixed-sequence testing. For thresholds lambda scanned from
the highest MSP downwards, H0(lambda): selective risk > alpha. Given the n_lambda accepted calibration slices, the
number of errors among them is Binomial(n_lambda, risk) under exchangeability, so p(lambda) = BinomCDF(e_lambda;
n_lambda, alpha). The scan stops at the first non-rejection at level delta; tau = the last rejected lambda. Then
P(selective risk(tau) <= alpha) >= 1 - delta. Everything is fitted on the calibration slices of each run (same T as
Phase 2C, refitted here from the same logits) and applied once to its test slices. tumorMask is not used.

Input: outputs/logs/<group>/<bb>/main_f<k>_s<s>/preds.npz (RTX 4090 logits) for the 5 model groups x 5 folds x 3
seeds, and the 5-member deep ensemble.
Output: outputs/logs/uncertainty/risk_control_runs.csv, risk_control_summary.csv
Usage:  python scripts/experiments/run_risk_control.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.uncertainty.calibration import fit_temperature  # noqa: E402
from src.utils.metrics import softmax  # noqa: E402

LOGS = ROOT / "outputs" / "logs"
OUT = LOGS / "uncertainty"
RUNS = [("baselines_4090", "mobilenetv3_large"), ("h2", "mobilenetv3_large"), ("rrr", "mobilenetv3_large"),
        ("baselines_4090", "efficientnet_b0"), ("h2", "efficientnet_b0")]
NAME = {("baselines_4090", "mobilenetv3_large"): "Baseline MobileNetV3-Large",
        ("h2", "mobilenetv3_large"): "H2 MobileNetV3-Large", ("rrr", "mobilenetv3_large"): "RRR MobileNetV3-Large",
        ("baselines_4090", "efficientnet_b0"): "Baseline EfficientNet-B0",
        ("h2", "efficientnet_b0"): "H2 EfficientNet-B0", ("ensemble", "mobilenetv3_large"): "Deep Ensemble MobileNetV3-Large"}
ALPHA = 0.02
DELTAS = (0.10, 0.05)


def plug_in(conf, ok, alpha=ALPHA):
    order = np.argsort(-conf, kind="stable")
    risk = np.cumsum(~ok[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(risk <= alpha)
    return conf[order][good[-1]] if len(good) else np.inf


def ltt(conf, ok, alpha=ALPHA, delta=0.10):
    """Learn-then-Test, fixed sequence over thresholds from high to low; -> tau (inf if nothing certified)."""
    order = np.argsort(-conf, kind="stable")
    c, err = conf[order], np.cumsum(~ok[order])
    tau = np.inf
    for i in range(len(c)):
        if i + 1 < len(c) and c[i + 1] == c[i]:        # a threshold accepts every tie
            continue
        if binom.cdf(err[i], i + 1, alpha) <= delta:
            tau = c[i]
        else:
            break
    return tau


def apply(tau, conf, ok):
    keep = conf >= tau
    return float(keep.mean()), (float((~ok[keep]).mean()) if keep.any() else 0.0), int(keep.sum()), int((~ok[keep]).sum())


def probs(group, bb, k, s):
    if group == "ensemble":
        zs = [np.load(LOGS / "baselines_4090" / bb / f"main_f{k}_s{m}" / "preds.npz", allow_pickle=True) for m in range(5)]
        lg = {r: np.log(np.clip(np.mean([softmax(z[f"{r}_logits"]) for z in zs], 0), 1e-12, 1)) for r in ("cal", "test")}
        z = zs[0]
    else:
        z = np.load(LOGS / group / bb / f"main_f{k}_s{s}" / "preds.npz", allow_pickle=True)
        lg = {r: z[f"{r}_logits"] for r in ("cal", "test")}
    yc, yt = z["cal_y"].astype(int), z["test_y"].astype(int)
    t = fit_temperature(lg["cal"], yc)
    pc, pt = softmax(lg["cal"] / t), softmax(lg["test"] / t)
    return pc.max(1), pc.argmax(1) == yc, pt.max(1), pt.argmax(1) == yt


def main():
    rows = []
    todo = [(g, bb, k, s) for g, bb in RUNS for k in range(1, 6) for s in range(3)]
    todo += [("ensemble", "mobilenetv3_large", k, -1) for k in range(1, 6)]
    for g, bb, k, s in todo:
        cc, okc, ct, okt = probs(g, bb, k, s)
        r = {"model": NAME[(g, bb)], "group": g, "backbone": bb, "fold": k, "seed": s, "n_cal": len(cc),
             "n_cal_errors": int((~okc).sum()), "n_test": len(ct)}
        for meth, tau in [("plugin", plug_in(cc, okc))] + [(f"ltt_d{int(d * 100):02d}", ltt(cc, okc, delta=d))
                                                          for d in DELTAS]:
            cov, risk, n_acc, n_err = apply(tau, ct, okt)
            r.update({f"{meth}_tau": tau, f"{meth}_cal_cov": float((cc >= tau).mean()), f"{meth}_test_cov": cov,
                      f"{meth}_test_risk": risk, f"{meth}_test_accepted": n_acc, f"{meth}_test_errors": n_err,
                      f"{meth}_violation": risk > ALPHA})
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "risk_control_runs.csv", index=False)
    summ = []
    for m, d in R.groupby("model", sort=False):
        for meth in ["plugin"] + [f"ltt_d{int(x * 100):02d}" for x in DELTAS]:
            acc, err = d[f"{meth}_test_accepted"].sum(), d[f"{meth}_test_errors"].sum()
            summ.append({"model": m, "method": meth, "n_runs": len(d),
                         "test_cov_mean": d[f"{meth}_test_cov"].mean(), "test_cov_std": d[f"{meth}_test_cov"].std(),
                         "test_risk_mean": d[f"{meth}_test_risk"].mean(), "test_risk_std": d[f"{meth}_test_risk"].std(),
                         "pooled_test_risk": err / max(acc, 1), "violation_rate": d[f"{meth}_violation"].mean(),
                         "alpha": ALPHA})
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "risk_control_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

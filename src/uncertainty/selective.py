"""
selective.py - selective prediction metrics [REF-39] (plan section 8.3).

A score is a CONFIDENCE (higher = keep first). For a risk estimate pass -risk.
  rc_curve(conf, correct)              coverage, selective risk (keep most confident first)
  aurc / eaurc                         area under the risk-coverage curve and its excess over the oracle
  f1_at_coverage(conf, y, pred, c)     Macro-F1 of the kept fraction c
  failure_auroc(conf, correct)         AUROC of -conf for detecting errors
  delong(y_err, s1, s2)                DeLong test for two correlated AUROCs on the same cases
                                       (fast algorithm of Sun & Xu 2014)
"""
import numpy as np
from scipy.stats import norm
from sklearn.metrics import f1_score, roc_auc_score


def rc_curve(conf: np.ndarray, correct: np.ndarray):
    order = np.argsort(-conf, kind="stable")
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), np.cumsum(1.0 - correct[order].astype(float)) / k


def aurc(conf, correct) -> float:
    return float(rc_curve(conf, correct)[1].mean())


def eaurc(conf, correct) -> float:
    """AURC minus the AURC of an oracle that rejects all errors first."""
    r = 1.0 - correct.mean()
    n = len(correct)
    k = np.arange(1, n + 1)
    oracle = np.maximum(0.0, k - (n - round(r * n))) / k
    return aurc(conf, correct) - float(oracle.mean())


def f1_at_coverage(conf, y, pred, c: float) -> float:
    keep = np.argsort(-conf, kind="stable")[: max(1, int(round(c * len(conf))))]
    return float(f1_score(y[keep], pred[keep], average="macro", labels=[0, 1, 2], zero_division=0))


def acc_at_coverage(conf, correct, c: float) -> float:
    keep = np.argsort(-conf, kind="stable")[: max(1, int(round(c * len(conf))))]
    return float(correct[keep].mean())


def failure_auroc(conf, correct) -> float:
    err = ~correct.astype(bool)
    return float(roc_auc_score(err, -conf)) if 0 < err.sum() < len(err) else np.nan


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y_pos: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """y_pos bool (positive class = error), s1, s2 higher = more likely positive. Returns AUCs and p value."""
    pos, neg = s1[y_pos], s1[~y_pos]
    m, n = y_pos.sum(), (~y_pos).sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        p, q = s[y_pos], s[~y_pos]
        tx, ty, tz = _midrank(p), _midrank(q), _midrank(np.concatenate([p, q]))
        auc = tz[:m].sum() / (m * n) - (m + 1) / (2 * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    del pos, neg
    sx, sy = np.cov(np.array(v10)), np.cov(np.array(v01))
    cov = sx / m + sy / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "z": float(z), "p_value": float(2 * norm.sf(abs(z)))}

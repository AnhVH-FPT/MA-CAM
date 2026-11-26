"""
calibration.py - confidence metrics (plan section 8.3).

ece(probs, y, bins=15)      top-label Expected Calibration Error with equal-width bins
brier(probs, y)             multi-class Brier score: mean_i sum_c (p_ic - 1[y_i = c])^2
risk_coverage(score, ok)    coverage and selective risk when keeping the most confident cases first
aurc(probs, y, score=None)  area under the risk-coverage curve (default ranking: max softmax probability)
"""
import numpy as np


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    return float(((probs - np.eye(probs.shape[1])[y]) ** 2).sum(1).mean())


def risk_coverage(score: np.ndarray, correct: np.ndarray):
    order = np.argsort(-score, kind="stable")
    k = np.arange(1, len(score) + 1)
    return k / len(score), np.cumsum(1.0 - correct[order].astype(float)) / k


def aurc(probs: np.ndarray, y: np.ndarray, score: np.ndarray | None = None) -> float:
    score = probs.max(1) if score is None else score
    _, risk = risk_coverage(score, probs.argmax(1) == y)
    return float(risk.mean())


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling [REF-36]: T > 0 minimising the NLL of softmax(logits / T) on the CALIBRATION set
    (1-D bounded search on log T, deterministic)."""
    from scipy.optimize import minimize_scalar

    def f(logt):
        z = logits / np.exp(logt)
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())
    return float(np.exp(minimize_scalar(f, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


def reliability(probs: np.ndarray, y: np.ndarray, bins: int = 15):
    """(bin centre, mean confidence, accuracy, count) per equal-width bin, for reliability diagrams."""
    conf, ok = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append(((lo + hi) / 2, conf[m].mean() if m.any() else np.nan, ok[m].mean() if m.any() else np.nan,
                    int(m.sum())))
    return np.array(out)

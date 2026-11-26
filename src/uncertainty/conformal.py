"""
conformal.py - split conformal prediction sets [REF-46] (plan section 4.4).

Score s(x, y) = 1 - p_y(x) (LAC / "least ambiguous set-valued classifier"), computed with the temperature-
scaled probabilities. On the CALIBRATION slices: q = the ceil((n + 1)(1 - alpha)) / n empirical quantile of
the scores; on the test slices: C(x) = {c : 1 - p_c(x) <= q}. Under exchangeability of calibration and test
data, P(y in C(x)) >= 1 - alpha. Slices of one patient are correlated, so the calibration set is split by
PID root (src/datasets/splits_h2.py) and coverage is also reported per patient (all slices covered).
"""
import numpy as np


def conformal_quantile(cal_probs: np.ndarray, cal_y: np.ndarray, alpha: float) -> float:
    s = 1.0 - cal_probs[np.arange(len(cal_y)), cal_y]
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def prediction_sets(probs: np.ndarray, q: float) -> np.ndarray:
    """bool [N, C]: class c is in the set when 1 - p_c <= q (the top class is always kept)."""
    sets = (1.0 - probs) <= q
    sets[np.arange(len(probs)), probs.argmax(1)] = True
    return sets


def set_metrics(sets: np.ndarray, y: np.ndarray, pid: np.ndarray | None = None) -> dict:
    cov = sets[np.arange(len(y)), y]
    out = {"coverage": float(cov.mean()), "avg_set_size": float(sets.sum(1).mean()),
           "singleton_rate": float((sets.sum(1) == 1).mean())}
    if pid is not None:
        import pandas as pd
        out["patient_coverage_all_slices"] = float(pd.Series(cov).groupby(pid).all().mean())
    return out

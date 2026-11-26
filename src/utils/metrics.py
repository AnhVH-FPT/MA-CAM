"""
metrics.py - classification metrics at slice and patient level (plan section 8.1).

Slice and patient level: Accuracy, Macro-F1, Balanced Accuracy, per-class sensitivity (recall), macro
AUC-ROC (one-vs-rest); slice level adds ECE, Brier and AURC. Patient level: the slice probabilities of
one PID are averaged into one prediction.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

from src.uncertainty.calibration import aurc, brier, ece


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


CLASS_KEYS = ("meningioma", "glioma", "pituitary")


def classification(probs: np.ndarray, y: np.ndarray, full: bool = True) -> dict:
    pred = probs.argmax(1)
    sens = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    out = {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
           "bal_acc": balanced_accuracy_score(y, pred),
           **{f"sens_{c}": s for c, s in zip(CLASS_KEYS, sens)},
           "auc": roc_auc_score(y, probs, multi_class="ovr", average="macro")}
    if full:
        out.update(ece=ece(probs, y), brier=brier(probs, y), aurc=aurc(probs, y))
    return out


def patient_level(probs: np.ndarray, y: np.ndarray, pid: np.ndarray):
    df = pd.DataFrame(probs, columns=[f"p{c}" for c in range(probs.shape[1])])
    df["y"], df["pid"] = y, pid
    g = df.groupby("pid", sort=True).mean(numeric_only=True)
    return g[[c for c in g.columns if c.startswith("p")]].values, g.y.values.astype(int)


def evaluate(logits: np.ndarray, y: np.ndarray, pid: np.ndarray) -> dict:
    probs = softmax(logits)
    out = {f"slice_{k}": v for k, v in classification(probs, y).items()}
    pp, py = patient_level(probs, y, pid)
    out.update({f"patient_{k}": v for k, v in classification(pp, py, full=False).items()})
    return {k: float(v) for k, v in out.items()}

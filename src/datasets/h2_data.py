"""
h2_data.py - in-memory data access and class/patient-balanced sampling for H2 experiments.

H2Data loads data/processed/h2_256.npz (images, tumour and head masks) once and keeps it on the GPU
(~3,064 x 256 x 256 uint8 ~ 200 MB + masks), so batches are taken by tensor indexing and augmented
on the GPU (src/datasets/augment.py). No DataLoader worker processes are needed, which also keeps
the random stream fully reproducible for checkpoint/resume.

Protocols
  "main"  data/processed/inner_splits.csv   outer folds = cvind.mat (folds_5cv.csv)
  "root"  data/processed/root_pid_5cv.csv   outer folds grouped by PID root (sensitivity analysis)

BalancedSampler: each class gets the same total probability, every patient inside a class the same
share, every slice inside a patient the same share; an epoch draws len(train) slices with
replacement. Its numpy Generator state is saved in the checkpoint.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
NPZ = ROOT / "data" / "processed" / f"h2_{int(__import__('os').environ.get('H2_SIZE', '256'))}.npz"  # H2_SIZE=512: E9 (02e)
SPLIT_FILES = {"main": ROOT / "data" / "processed" / "inner_splits.csv",
               "root": ROOT / "data" / "processed" / "root_pid_5cv.csv"}
CLASSES = ("meningioma", "glioma", "pituitary")


class H2Data:
    def __init__(self, protocol: str = "main", device: str = "cuda", load_masks: bool = True):
        if not NPZ.exists() or not SPLIT_FILES[protocol].exists():
            raise FileNotFoundError("run `python -m src.datasets.preprocess_h2` and "
                                    "`python -m src.datasets.splits_h2` first")
        z = np.load(NPZ)
        self.protocol = protocol
        self.meta = pd.read_csv(SPLIT_FILES[protocol], dtype={"pid": str, "pid_root": str})
        assert (z["slice_id"] == self.meta.slice_id.values).all(), "cache / split row order differ"
        assert (z["label"] == self.meta.label.values).all(), "cache / split labels differ"
        self.device = torch.device(device)
        self.image = torch.from_numpy(z["image"]).to(self.device)
        self.label = torch.from_numpy(self.meta.label.values).long().to(self.device)
        self.tumor = torch.from_numpy(z["tumor"]).to(self.device) if load_masks else None
        self.head = torch.from_numpy(z["head"]).to(self.device) if load_masks else None
        self.labels_np = self.meta.label.values
        self.slice_id = self.meta.slice_id.values
        self.pid = self.meta.pid.values

    def __len__(self):
        return len(self.meta)

    def indices(self, fold: int, role: str) -> np.ndarray:
        return np.flatnonzero(self.meta[f"role_f{fold}"].values == role)

    def batch(self, idx):
        """x float [B,1,256,256] in [0,1]; y long [B]; tumour / head masks bool [B,1,256,256] or None."""
        i = torch.as_tensor(np.asarray(idx), device=self.device)
        x = self.image[i].unsqueeze(1).float().div_(255.0)
        t = self.tumor[i].unsqueeze(1) if self.tumor is not None else None
        h = self.head[i].unsqueeze(1) if self.head is not None else None
        return x, self.label[i], t, h


def balanced_weights(labels: np.ndarray, pids: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"y": labels, "pid": pids})
    w = 1.0 / (df.y.nunique() * df.groupby("y").pid.transform("nunique") * df.groupby("pid").pid.transform("size"))
    return (w / w.sum()).values


class BalancedSampler:
    def __init__(self, idx: np.ndarray, labels: np.ndarray, pids: np.ndarray, seed: int, balanced: bool = True):
        self.idx = np.asarray(idx)
        self.p = balanced_weights(labels[self.idx], pids[self.idx]) if balanced else None
        self.rng = np.random.default_rng(seed)

    def epoch(self, batch_size: int):
        n = len(self.idx)
        order = self.rng.choice(self.idx, size=n, replace=self.p is not None, p=self.p)
        for s in range(0, n - batch_size + 1, batch_size):      # drop the last incomplete batch
            yield order[s:s + batch_size]

    def steps_per_epoch(self, batch_size: int) -> int:
        return len(self.idx) // batch_size

    def state_dict(self) -> dict:
        return self.rng.bit_generator.state

    def load_state_dict(self, state: dict):
        self.rng.bit_generator.state = state

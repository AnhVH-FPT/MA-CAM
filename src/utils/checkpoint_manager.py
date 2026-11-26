"""
checkpoint_manager.py - crash-safe training state for long experiment grids.

RunRegistry  (outputs/logs/run_registry.csv)
    one row per run_id with status PENDING / RUNNING / COMPLETED, last finished epoch, best epoch,
    best validation Macro-F1 and timestamps. A restarted grid skips COMPLETED runs and resumes
    RUNNING ones from their last checkpoint.

CheckpointManager  (outputs/checkpoints/<group>/<backbone>/<protocol>_f<k>_s<seed>/)
    last_checkpoint.pt  written after EVERY epoch: epoch, model_state, optimizer_state,
                        scheduler_state, scaler_state, sampler_state, best_metric,
                        patience_counter, history and the python / numpy / torch / CUDA RNG states
    best_model.pt       written whenever validation Macro-F1 improves

Every file is written atomically (temporary file in the same folder, then os.replace), so a
power cut during a write leaves the previous version intact.
"""
import os
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PENDING, RUNNING, COMPLETED = "PENDING", "RUNNING", "COMPLETED"
REGISTRY_COLUMNS = ["run_id", "group", "backbone", "protocol", "fold", "seed", "status", "epoch", "best_epoch",
                    "best_val_macro_f1", "created_at", "started_at", "updated_at", "finished_at", "run_dir"]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _replace_with_retry(tmp: Path, dst: Path, tries: int = 20, wait: float = 0.5):
    """os.replace with retries: on Windows the target may be briefly locked (antivirus, Excel)."""
    for i in range(tries):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def atomic_torch_save(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    _replace_with_retry(tmp, path)


def atomic_write_text(text: str, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace_with_retry(tmp, path)


def atomic_savez(path: Path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    _replace_with_retry(tmp, path)


@contextmanager
def file_lock(target: Path, timeout: float = 120.0, stale: float = 300.0):
    """Inter-process lock (<target>.lock created with O_EXCL), so two training processes on one GPU can
    share the registry CSV and the Excel workbook. A lock older than `stale` seconds is treated as left
    over from a killed process and removed."""
    lock = Path(str(target) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > timeout:
                raise TimeoutError(f"could not acquire {lock}")
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def capture_rng() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class RunRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=REGISTRY_COLUMNS)
        return pd.read_csv(self.path, dtype=str, keep_default_na=False)

    def _write(self, df: pd.DataFrame):
        atomic_write_text(df[REGISTRY_COLUMNS].to_csv(index=False), self.path)

    def register(self, run_id: str, **meta):
        with file_lock(self.path):
            df = self._read()
            if (df.run_id == run_id).any():
                return
            row = {c: "" for c in REGISTRY_COLUMNS}
            row.update({k: str(v) for k, v in meta.items() if k in REGISTRY_COLUMNS})
            row.update(run_id=run_id, status=PENDING, epoch="0", created_at=now(), updated_at=now())
            self._write(pd.concat([df, pd.DataFrame([row])], ignore_index=True))

    def status(self, run_id: str) -> str | None:
        df = self._read()
        m = df.run_id == run_id
        return df.loc[m, "status"].iloc[0] if m.any() else None

    def update(self, run_id: str, **fields):
        with file_lock(self.path):
            df = self._read()
            m = df.run_id == run_id
            if not m.any():
                raise KeyError(f"{run_id} is not registered")
            for k, v in fields.items():
                df.loc[m, k] = "" if v is None else str(v)
            df.loc[m, "updated_at"] = now()
            self._write(df)

    def table(self) -> pd.DataFrame:
        return self._read()


class CheckpointManager:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.last_path = self.run_dir / "last_checkpoint.pt"
        self.best_path = self.run_dir / "best_model.pt"

    def save_last(self, state: dict):
        atomic_torch_save(state, self.last_path)

    def load_last(self) -> dict | None:
        if not self.last_path.exists():
            return None
        return torch.load(self.last_path, map_location="cpu", weights_only=False)

    def save_best(self, model_state: dict, meta: dict):
        atomic_torch_save({"model_state": model_state, **meta}, self.best_path)

    def load_best(self) -> dict:
        return torch.load(self.best_path, map_location="cpu", weights_only=False)

    def remove_last(self):
        if self.last_path.exists():
            self.last_path.unlink()

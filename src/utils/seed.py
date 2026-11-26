"""seed.py - reproducibility switches.

deterministic=True additionally forces deterministic cuDNN / CUDA kernels (slower). It requires the
environment variable CUBLAS_WORKSPACE_CONFIG=:4096:8 to be set before CUDA is initialised; the
resume sanity check sets it at import time.
"""
import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)

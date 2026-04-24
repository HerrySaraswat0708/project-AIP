from __future__ import annotations
import math, random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed:int=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def entropy_np(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=-1)


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def l2norm(x: torch.Tensor, dim=-1, eps=1e-12):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def rolling_mean(x, window=50):
    x = np.asarray(x, dtype=float)
    if len(x) == 0: return x
    out = np.empty_like(x)
    c = np.cumsum(np.insert(x, 0, 0.0))
    for i in range(len(x)):
        lo = max(0, i-window+1)
        out[i] = (c[i+1] - c[lo]) / (i-lo+1)
    return out

"""Input checks shared by the public functions. Each returns a validated NumPy array or raises ``ValueError``."""
from __future__ import annotations

import numpy as np


def finite(name: str, values, ndim: int) -> np.ndarray:
    """``values`` as a float64 array with ``ndim`` dimensions and no NaN or infinity."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite, found NaN or infinity")
    return a


def scores(name: str, values) -> np.ndarray:
    """A non-empty 1-D array of finite scores."""
    a = finite(name, values, 1)
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    return a


def labels(y, n: int, n_classes: int | None = None) -> np.ndarray:
    """``n`` integer labels, non-negative and below ``n_classes`` when it is given."""
    a = np.asarray(y)
    if a.shape != (n,) or n == 0:
        raise ValueError(f"labels must be a non-empty 1-D array with one entry per sample ({n}), got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"labels must be integers, got dtype {a.dtype}")
    if a.min() < 0 or (n_classes is not None and a.max() >= n_classes):
        raise ValueError(f"labels must be in 0..{'K-1' if n_classes is None else n_classes - 1}, got {a.min()}..{a.max()}")
    return a


def probabilities(probs, y) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities (rows sum to 1 within 1e-3) and matching labels."""
    p = finite("probs", probs, 2)
    y = labels(y, *p.shape)
    if p.min() < 0 or p.max() > 1 + np.finfo(np.float32).eps or np.abs(p.sum(axis=1) - 1).max() > 1e-3:
        raise ValueError("probs must be non-negative and each row must sum to 1")
    # Tolerate one float32 rounding step above one, without modifying caller data.
    return np.minimum(p, 1.0), y


def temperature(value) -> float:
    """A positive finite temperature."""
    t = float(value)
    if not (np.isfinite(t) and t > 0):
        raise ValueError(f"temperature must be positive and finite, got {t}")
    return t

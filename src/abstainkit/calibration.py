"""Temperature scaling and calibration metrics (NumPy only)."""
from __future__ import annotations

import operator
import warnings

import numpy as np

from . import _checks

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


def _shifted(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Shift before scaling, except where subtracting opposite extremes overflowed."""
    with np.errstate(over="ignore"):
        top = logits.max(axis=1, keepdims=True)
        delta = logits - top
        scaled = delta / temperature
        if temperature > 1 and np.isneginf(delta).any():
            rows, cols = np.where(np.isneginf(delta))
            scaled[rows, cols] = logits[rows, cols] / temperature - top[rows, 0] / temperature
        return scaled


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of ``logits / temperature``."""
    p = np.exp(_shifted(_checks.finite("logits", logits, 2), _checks.temperature(temperature)))
    return p / p.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean of ``-ln p`` of the true labels, with no lower clipping. Zero probability gives infinity."""
    p, y = _checks.probabilities(probs, y)
    with np.errstate(divide="ignore"):
        return float(-np.log(p[np.arange(len(y)), y]).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: sum over classes, mean over samples, so the range is 0 to 2."""
    p, y = _checks.probabilities(probs, y)
    residual = p.copy()
    residual[np.arange(len(y)), y] -= 1.0
    return float((residual ** 2).sum(axis=1).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top class with equal-width confidence bins ``(lo, hi]``.

    Sampling variability can yield positive ECE even for a perfectly calibrated model.
    """
    bins = reliability_bins(probs, y, n_bins)
    return sum(b["n"] * abs(b["acc"] - b["conf"]) for b in bins if b["n"]) / sum(b["n"] for b in bins)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Per-bin accuracy and mean confidence, for plotting reliability diagrams."""
    p, y = _checks.probabilities(probs, y)
    try:
        n_bins = operator.index(n_bins)
    except TypeError:
        raise ValueError(f"n_bins must be an integer, got {n_bins!r}") from None
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}")
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        out.append({
            "lo": float(lo), "hi": float(hi), "n": int(in_bin.sum()),
            "acc": float((pred[in_bin] == y[in_bin]).mean()) if in_bin.any() else None,
            "conf": float(conf[in_bin].mean()) if in_bin.any() else None,
        })
    return out


def fit_temperature(logits: np.ndarray, y: np.ndarray, log_range: tuple[float, float] = (-4.0, 4.0),
                    tol: float = 1e-6) -> float:
    """Fit a single temperature ``T`` that minimises the NLL of ``softmax(logits / T)``.

    Fit on held-out validation logits only. The NLL is unimodal in ``log T``, so a bounded
    golden-section search is enough and needs no SciPy or PyTorch. Temperatures more than ``exp(20)`` times the
    largest logit difference are not searched, because the NLL is constant there up to rounding.

    A ``RuntimeWarning`` is issued when the result is not a minimiser of the NLL:

    - Every row has constant logits. The NLL is flat and the temperature nearest to 1 within the range is returned.
    - Every label is predicted correctly (``T`` tends to 0), or the true logit is on average no larger than the row
      mean (``T`` tends to infinity). The NLL has no finite minimiser.
    - The search ends at a limit of ``log_range`` (by default ``T`` from 0.018 to 54.6). A wider range may fit better.
    """
    logits = _checks.finite("logits", logits, 2)
    y = _checks.labels(y, *logits.shape)
    if not (np.isfinite(log_range).all() and log_range[0] < log_range[1] and np.isfinite(tol) and tol > 0):
        raise ValueError(f"log_range must be finite and increasing and tol positive, got {log_range}, {tol}")
    with np.errstate(over="ignore", under="ignore"):
        limits = np.exp(np.asarray(log_range, dtype=np.float64))
    if not (limits[0] > 0 and np.isfinite(limits[1])):
        raise ValueError(f"log_range must give positive finite temperatures, got {log_range}")

    if np.all(logits == logits[:, :1]):
        warnings.warn("constant logits within rows leave temperature unidentified", RuntimeWarning, stacklevel=2)
        return float(np.exp(np.clip(0.0, *log_range)))

    def loss(log_t: float) -> float:
        z = _shifted(logits, np.exp(log_t))
        log_norm = np.log(np.exp(z).sum(axis=1))
        with np.errstate(over="ignore"):
            return float((log_norm - z[np.arange(len(y)), y]).mean())

    a, b = log_range
    with np.errstate(over="ignore"):
        spread = (logits.max(axis=1) - logits.min(axis=1)).max()
    # Far above the spread of the logits the NLL is constant up to rounding, and the search would lose its direction.
    if np.isfinite(spread) and a < np.log(spread) + 20.0 < b:
        b = np.log(spread) + 20.0
    upper = b
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = loss(c), loss(d)
    while abs(b - a) > tol and a < c < d < b:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = loss(d)
    # Only the sign of the mean matters below, and sums of logits near the float64 limit would overflow.
    unit = np.ldexp(logits, -np.frexp(np.abs(logits).max())[1])
    true = np.arange(len(y)), y
    if (logits[true] == logits.max(axis=1)).all() or (unit[true][:, None] - unit).mean() <= 0:
        warnings.warn("these validation labels do not determine a temperature: the NLL has no finite minimiser",
                      RuntimeWarning, stacklevel=2)
    elif a == log_range[0] or b == upper:
        warnings.warn(f"the temperature search ended at a limit of log_range {tuple(log_range)}: widen the range",
                      RuntimeWarning, stacklevel=2)
    return float(np.exp((a + b) / 2.0))

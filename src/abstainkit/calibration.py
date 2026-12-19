"""Temperature scaling and calibration metrics (NumPy only)."""
from __future__ import annotations

import numpy as np

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of ``logits / temperature``."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true labels."""
    y = np.asarray(y)
    return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score (sum over classes, mean over samples)."""
    one_hot = np.eye(probs.shape[1])[np.asarray(y)]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    y = np.asarray(y)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs((pred[in_bin] == y[in_bin]).mean() - conf[in_bin].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Per-bin accuracy and mean confidence, for plotting reliability diagrams."""
    y = np.asarray(y)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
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
    golden-section search is enough and needs no SciPy or PyTorch.
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)

    def loss(log_t: float) -> float:
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(z).sum(axis=1))
        return float((log_norm - z[np.arange(len(y)), y]).mean())

    a, b = log_range
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = loss(c), loss(d)
    while abs(b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = loss(d)
    return float(np.exp((a + b) / 2.0))

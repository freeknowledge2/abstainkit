"""Mahalanobis out-of-distribution score on penultimate-layer features (NumPy only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class MahalanobisAbstainer:
    """Class means plus one tied covariance, estimated on training features.

    The score is ``-min_c (f - mu_c)^T P (f - mu_c)`` where ``P`` is the pseudo-inverse of the
    tied covariance. Higher means more in-distribution. Following Lee et al. (NeurIPS 2018), but
    without input pre-processing or feature ensembles.
    """

    def __init__(self, mu: np.ndarray | None = None, precision: np.ndarray | None = None,
                 threshold: float | None = None):
        self.mu = mu
        self.P = precision
        self.threshold = threshold

    def fit(self, features: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> "MahalanobisAbstainer":
        """Estimate class means and the tied precision matrix from **training** features."""
        features = np.asarray(features, dtype=np.float64)
        y = np.asarray(y)
        classes = np.unique(y)
        if not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("labels must be the integers 0..K-1, each present at least once")
        self.mu = np.stack([features[y == c].mean(axis=0) for c in classes])
        centred = features - self.mu[y]
        cov = centred.T @ centred / len(features)
        self.P = np.linalg.pinv(cov + eps * np.eye(cov.shape[0]))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """In-distribution score per sample (higher is more in-distribution)."""
        self._check_fitted()
        features = np.asarray(features, dtype=np.float64)
        dist = np.stack([np.einsum("ij,jk,ik->i", features - m, self.P, features - m) for m in self.mu], axis=1)
        return -dist.min(axis=1)

    def set_threshold(self, scores_in: np.ndarray, coverage: float = 0.95) -> float:
        """Choose the threshold on **validation** in-distribution scores so that ``coverage`` of them is kept."""
        self.threshold = float(np.quantile(np.asarray(scores_in, dtype=np.float64), 1.0 - coverage))
        return self.threshold

    def abstain(self, features: np.ndarray) -> np.ndarray:
        """Boolean mask: True where the sample should be treated as unknown."""
        if self.threshold is None:
            raise RuntimeError("threshold is not set: call set_threshold() or pass one to the constructor")
        return self.score(features) < self.threshold

    def save(self, path: str | Path) -> None:
        """Save ``mu`` and ``P`` (and the threshold if set) to an ``.npz`` file."""
        self._check_fitted()
        arrays = {"mu": self.mu, "P": self.P}
        if self.threshold is not None:
            arrays["threshold"] = np.asarray(self.threshold)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, threshold: float | None = None) -> "MahalanobisAbstainer":
        """Load an ``.npz`` with keys ``mu`` and ``P``. The file layout matches the Object-Recognition releases."""
        with np.load(path) as data:
            mu, precision = data["mu"].astype(np.float64), data["P"].astype(np.float64)
            stored = float(data["threshold"]) if "threshold" in data.files else None
        return cls(mu, precision, threshold if threshold is not None else stored)

    def _check_fitted(self) -> None:
        if self.mu is None or self.P is None:
            raise RuntimeError("not fitted: call fit() or load()")

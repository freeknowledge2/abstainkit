"""Mahalanobis out-of-distribution score on penultimate-layer features (NumPy only)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from . import _checks
from .metrics import threshold_for_coverage


_PINV_RCOND = 1e-15                               # NumPy's default: smaller relative singular values are set to zero


def _check_precision(p: np.ndarray) -> None:
    """A precision matrix is symmetric and has no negative eigenvalue, up to rounding; else distances can be negative."""
    size = np.abs(p).max(initial=0.0)
    if np.abs(p - p.T).max(initial=0.0) > 1e-6 * size:
        raise ValueError("precision must be symmetric")
    # A fixed 1e-6 relative tolerance can reverse the distance for large features.
    symmetric = 0.5 * p + 0.5 * p.T
    eigenvalues = np.linalg.eigvalsh(symmetric)
    tolerance = 10 * len(p) * np.finfo(np.float64).eps * np.abs(eigenvalues).max()
    if eigenvalues[0] < -tolerance:
        raise ValueError("precision must not have negative eigenvalues")


class MahalanobisAbstainer:
    """Class means plus one tied covariance, estimated on training features.

    The score is ``-min_c (f - mu_c)^T P (f - mu_c)`` where ``P`` is the pseudo-inverse of the
    tied covariance. Higher means more in-distribution. Following Lee et al. (NeurIPS 2018), but
    without input pre-processing or feature ensembles.
    """

    def __init__(self, mu: np.ndarray | None = None, precision: np.ndarray | None = None,
                 threshold: float | None = None):
        if (mu is None) != (precision is None):
            raise ValueError("mu and precision must be given together")
        if mu is not None:
            mu, precision = _checks.finite("mu", mu, 2), _checks.finite("precision", precision, 2)
            if 0 in mu.shape:
                raise ValueError("mu must have at least one class and one feature")
            if precision.shape != (mu.shape[1],) * 2:
                raise ValueError(f"precision must be {mu.shape[1]} x {mu.shape[1]} to match mu, got {precision.shape}")
            _check_precision(precision)
            mu, precision = mu.copy(), precision.copy()       # later changes to the given arrays must not reach the score
        if threshold is not None and not np.isfinite(threshold):
            raise ValueError(f"threshold must be finite, got {threshold}")
        self.mu = mu
        self.P = precision
        self.threshold = threshold

    def fit(self, features: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> "MahalanobisAbstainer":
        """Estimate class means and the tied precision matrix from **training** features.

        A threshold belongs to the statistics it was chosen with, so fitting again resets it to ``None``.

        ``eps`` is added to the diagonal of the covariance. It must not be tiny relative to the largest variance:
        otherwise the pseudo-inverse can drop the directions without training variation, outliers along them can go
        unnoticed, and a ``RuntimeWarning`` is issued.
        """
        features = _checks.finite("features", features, 2)
        if features.shape[1] == 0:
            raise ValueError("training requires at least one feature")
        y = _checks.labels(y, len(features))
        if not np.isfinite(eps) or eps < 0:
            raise ValueError("eps must be finite and nonnegative")
        classes = np.unique(y)
        if not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("labels must be the integers 0..K-1, each present at least once")
        mu = np.stack([features[y == c].mean(axis=0) for c in classes])
        centred = features - mu[y]
        with np.errstate(over="ignore", invalid="ignore"):
            cov = centred.T @ centred / len(features) + eps * np.eye(features.shape[1])
        cov = _checks.finite("covariance", cov, 2)
        variances = np.linalg.eigvalsh(cov)
        # Eigenvalues carry a rounding error of about d * eps, so a smaller ratio cannot be told from zero.
        cutoff = max(_PINV_RCOND, len(cov) * np.finfo(np.float64).eps)
        if variances[0] <= cutoff * variances[-1]:
            warnings.warn("the covariance is numerically singular: some directions may not affect the score; "
                          "rescale the features or increase eps", RuntimeWarning, stacklevel=2)
        self.__init__(mu, np.linalg.pinv(cov, rcond=_PINV_RCOND))
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """In-distribution score per sample (higher is more in-distribution)."""
        self._check_fitted()
        features = _checks.finite("features", features, 2)
        if features.shape[1] != self.mu.shape[1]:
            raise ValueError(f"features have {features.shape[1]} columns, the fitted statistics have {self.mu.shape[1]}")
        with np.errstate(over="ignore", invalid="ignore"):
            # a matrix product runs in BLAS; the three-operand einsum used in 0.2.0 does not, and is far slower
            dist = np.stack([(((features - m) @ self.P) * (features - m)).sum(axis=1) for m in self.mu], axis=1)
        scores = _checks.finite("score", -dist.min(axis=1), 1)
        if np.any(scores > 0):
            raise ValueError("negative squared distance: check precision and feature scaling")
        return scores

    def set_threshold(self, scores_in: np.ndarray, coverage: float = 0.95) -> float:
        """Set the threshold with :func:`abstainkit.threshold_for_coverage` on **validation** in-distribution scores."""
        self.threshold = threshold_for_coverage(scores_in, coverage)
        return self.threshold

    def abstain(self, features: np.ndarray) -> np.ndarray:
        """Boolean mask: True where the sample should be treated as unknown."""
        return self.below_threshold(self.score(features))

    def below_threshold(self, scores: np.ndarray) -> np.ndarray:
        """Decision rule on scores from :meth:`score`: True (abstain) where the score is strictly below the threshold."""
        if self.threshold is None or not np.isfinite(self.threshold):
            raise RuntimeError("threshold is not set: call set_threshold() or pass a finite one to the constructor")
        scores = np.asarray(scores, dtype=np.float64)
        return _checks.finite("scores", scores, scores.ndim) < self.threshold

    def save(self, path: str | Path) -> None:
        """Save ``mu`` and ``P`` (and the threshold if set) to an ``.npz`` file. NumPy adds a missing ``.npz`` suffix."""
        self._check_fitted()
        arrays = {"mu": self.mu, "P": self.P}
        if self.threshold is not None:
            arrays["threshold"] = np.asarray(self.threshold)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, threshold: float | None = None) -> "MahalanobisAbstainer":
        """Load an ``.npz`` with keys ``mu`` and ``P``. The file layout matches the Object-Recognition releases.

        If ``path`` does not exist, ``path`` with ``.npz`` added is tried, because :meth:`save` adds a missing suffix.
        """
        if isinstance(path, (str, Path)) and not Path(path).is_file() and Path(f"{path}.npz").is_file():
            path = f"{path}.npz"
        with np.load(path) as data:
            missing = [k for k in ("mu", "P") if k not in data.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            mu, precision = data["mu"].astype(np.float64), data["P"].astype(np.float64)
            stored = float(data["threshold"]) if "threshold" in data.files else None
        return cls(mu, precision, threshold if threshold is not None else stored)

    def _check_fitted(self) -> None:
        if self.mu is None or self.P is None:
            raise RuntimeError("not fitted: call fit() or load()")

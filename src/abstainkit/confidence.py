"""Abstention on the maximum softmax probability (MSP), from logits only (NumPy only)."""
from __future__ import annotations

import numpy as np

from . import _checks
from .calibration import softmax
from .metrics import threshold_for_coverage


def _confidences(name: str, values, ndim: int) -> np.ndarray:
    """Finite values between 0 and 1. One float32 rounding step above 1 is mapped to 1, as in the probability metrics."""
    a = _checks.finite(name, values, ndim)
    if a.size and (a.min() < 0 or a.max() > 1 + np.finfo(np.float32).eps):
        raise ValueError(f"{name} must be probabilities between 0 and 1, got {a.min()}..{a.max()}")
    return np.minimum(a, 1.0)


class ConfidenceAbstainer:
    """Abstain when the maximum softmax probability of ``logits / temperature`` is below a threshold.

    This catches inputs the classifier itself is unsure about, such as those between two classes. It does **not** detect
    unfamiliar inputs in general: a network can be fully confident far away from its training data, and such inputs are
    accepted. Use :class:`abstainkit.MahalanobisAbstainer` in addition if it helps on your own unknown examples.

    ``temperature`` is read-only, because a threshold is only valid for the temperature it was chosen with.
    ``threshold`` must be between 0 and 1, also when it is assigned later; ``None`` means that it is not set.
    """

    def __init__(self, temperature: float = 1.0, threshold: float | None = None):
        self._temperature = _checks.temperature(temperature)
        self.threshold = threshold

    @property
    def temperature(self) -> float:
        """Temperature that divides the logits. Create a new object to use another one."""
        return self._temperature

    @property
    def threshold(self) -> float | None:
        """Scores below it abstain. An invalid value raises ``ValueError`` and keeps the previous one."""
        return self._threshold

    @threshold.setter
    def threshold(self, value: float | None) -> None:
        self._threshold = None if value is None else float(_confidences("threshold", value, 0))

    def score(self, logits: np.ndarray) -> np.ndarray:
        """Maximum softmax probability per row, between ``1 / n_classes`` and 1. Higher is more confident."""
        logits = _checks.finite("logits", logits, 2)
        if logits.shape[1] < 2:
            raise ValueError(f"logits must have at least two columns, got shape {logits.shape}; "
                             "for a single binary logit z, pass the columns 0 and z")
        return softmax(logits, self._temperature).max(axis=1)

    def set_threshold(self, scores_in: np.ndarray, coverage: float = 0.95) -> float:
        """Set the threshold with :func:`abstainkit.threshold_for_coverage` on **validation** scores from :meth:`score`."""
        self.threshold = threshold_for_coverage(_confidences("scores_in", scores_in, 1), coverage)
        return self.threshold

    def abstain(self, logits: np.ndarray) -> np.ndarray:
        """Boolean mask: True where the classifier is not confident enough."""
        return self.below_threshold(self.score(logits))

    def below_threshold(self, scores: np.ndarray) -> np.ndarray:
        """Decision rule on scores from :meth:`score`: True (abstain) where the score is strictly below the threshold."""
        if self.threshold is None:
            raise RuntimeError("threshold is not set: call set_threshold() or pass one to the constructor")
        return _confidences("scores", scores, np.ndim(scores)) < self.threshold

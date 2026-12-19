"""Combine temperature scaling and Mahalanobis abstention into one prediction step."""
from __future__ import annotations

import numpy as np

from .calibration import softmax
from .mahalanobis import MahalanobisAbstainer


class CalibratedAbstainer:
    """Calibrated probabilities plus an ``abstain`` flag from logits and penultimate features."""

    def __init__(self, abstainer: MahalanobisAbstainer, temperature: float = 1.0,
                 class_names: list[str] | None = None):
        self.abstainer = abstainer
        self.temperature = float(temperature)
        self.class_names = class_names

    def __call__(self, logits: np.ndarray, features: np.ndarray) -> list[dict]:
        probs = softmax(logits, self.temperature)
        scores = self.abstainer.score(features)
        flags = scores < self.abstainer.threshold if self.abstainer.threshold is not None else np.zeros(len(scores), bool)
        out = []
        for p, s, a in zip(probs, scores, flags):
            k = int(p.argmax())
            out.append({
                "class": self.class_names[k] if self.class_names else k,
                "probability": float(p.max()),
                "ood_score": float(s),
                "abstain": bool(a),
                "probs": p,
            })
        return out

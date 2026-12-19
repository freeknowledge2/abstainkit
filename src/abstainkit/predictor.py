"""Combine temperature scaling and Mahalanobis abstention into one prediction step."""
from __future__ import annotations

import numpy as np

from . import _checks
from .calibration import softmax
from .mahalanobis import MahalanobisAbstainer


class CalibratedAbstainer:
    """Temperature-scaled probabilities plus an ``abstain`` flag from logits and penultimate features.

    Calling it needs a threshold on the abstainer; without one it raises ``RuntimeError``.
    """

    def __init__(self, abstainer: MahalanobisAbstainer, temperature: float = 1.0,
                 class_names: list[str] | None = None):
        self.abstainer = abstainer
        self.temperature = _checks.temperature(temperature)
        self.class_names = class_names

    def __call__(self, logits: np.ndarray, features: np.ndarray) -> list[dict]:
        probs = softmax(logits, self.temperature)
        if self.class_names is not None and len(self.class_names) != probs.shape[1]:
            raise ValueError(f"class_names has {len(self.class_names)} names for {probs.shape[1]} logit columns")
        scores = self.abstainer.score(features)
        if len(scores) != len(probs):
            raise ValueError(f"logits have {len(probs)} rows, features have {len(scores)}")
        flags = self.abstainer.below_threshold(scores)
        out = []
        for p, s, a in zip(probs, scores, flags):
            k = int(p.argmax())
            out.append({
                "class": self.class_names[k] if self.class_names is not None else k,
                "probability": float(p.max()),
                "ood_score": float(s),
                "abstain": bool(a),
                "probs": p,
            })
        return out

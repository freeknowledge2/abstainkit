"""An error budget instead of a threshold: a certified rule for when to answer (NumPy and the standard library only).

Status: experimental. The interface may change.

The threshold is chosen with the Learn-then-Test method (Angelopoulos et al., 2021) and exact binomial p-values: the
candidate thresholds and the order in which they are tested come from a tuning set, and a separate certification set
decides how far down that order the promise still holds.

The promise: with probability at least ``confidence`` over the draw of the certification set, the share of wrong answers
among the answered inputs, for inputs drawn like that set, is at most ``max_error``. It says nothing about inputs that
differ from the certification data, and nothing about individual classes.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from . import _checks
from .calibration import fit_temperature, softmax
from .mahalanobis import MahalanobisAbstainer

_LEVELS = 20                      # candidate thresholds: answering 5%, 10%, ..., 100% of the tuning samples


def binomial_cdf(k: int, n: int, p: float) -> float:
    """``P(X <= k)`` for ``X ~ Binomial(n, p)`` with ``0 < p < 1``."""
    if k >= n:
        return 1.0
    i = np.arange(1, k + 1)
    log_choose = np.concatenate([[0.0], np.cumsum(np.log(n - i + 1) - np.log(i))])
    terms = log_choose + np.arange(k + 1) * math.log(p) + (n - np.arange(k + 1)) * math.log1p(-p)
    top = terms.max()
    return float(min(1.0, math.exp(top) * np.exp(terms - top).sum()))


def samples_needed(max_error: float, confidence: float = 0.95) -> int:
    """Fewest answered certification samples that can support the promise, reached only if none of them is wrong."""
    _check_levels(max_error, confidence)
    return math.ceil(math.log1p(-confidence) / math.log1p(-max_error))


def certify_threshold(tune_confidence, tune_correct, cert_confidence, cert_correct, max_error: float,
                      confidence: float = 0.95) -> float | None:
    """Lowest certified threshold ``t`` for "answer when confidence >= t", or ``None`` if nothing can be certified.

    The tuning arrays only decide which thresholds are tested and in which order. Use independent certification samples.
    """
    _check_levels(max_error, confidence)
    tune_conf, tune_ok = _scored("tune", tune_confidence, tune_correct)
    cert_conf, cert_ok = _scored("cert", cert_confidence, cert_correct)
    if len(tune_conf) == 0 or len(cert_conf) == 0:
        return None
    ordered = np.sort(tune_conf)[::-1]
    ranks = np.ceil(np.arange(1, _LEVELS + 1) / _LEVELS * len(ordered)).astype(int)
    candidates = np.unique(ordered[ranks - 1])[::-1]                     # strictest first
    share = np.array([(tune_conf >= t).mean() for t in candidates])
    risk = np.array([1.0 - tune_ok[tune_conf >= t].mean() for t in candidates])
    enough = share * len(cert_conf) >= samples_needed(max_error, confidence)
    if not enough.any():
        return None
    safe = np.flatnonzero(enough & (risk <= max_error / 2))
    start = int(safe[-1]) if safe.size else int(np.flatnonzero(enough)[0])

    certified = None
    for t in candidates[start:]:                                         # stop at the first failure
        answered = cert_conf >= t
        wrong = int((~cert_ok[answered]).sum())
        if binomial_cdf(wrong, int(answered.sum()), max_error) > 1.0 - confidence:
            break
        certified = float(t)
    return certified


def _check_levels(max_error: float, confidence: float) -> None:
    if 1.0 - float(confidence) == 1.0:
        raise ValueError("confidence is too small to represent the test level")
    if not (0.0 < max_error < 1.0 and 0.0 < confidence < 1.0):
        raise ValueError(f"max_error and confidence must be between 0 and 1, got {max_error} and {confidence}")


def _scored(name: str, confidence, correct) -> tuple[np.ndarray, np.ndarray]:
    c = _checks.finite(f"{name}_confidence", confidence, 1)
    ok = np.asarray(correct)
    if ok.shape != c.shape or not np.isin(ok, (0, 1)).all():
        raise ValueError(f"{name}_correct must hold one boolean or 0/1 value per confidence")
    return c, ok.astype(bool)


@dataclass(frozen=True)
class Certificate:
    """Outcome of :meth:`Guard.certify`. ``threshold`` is ``None`` when the promise could not be certified."""

    granted: bool
    max_error: float
    confidence: float
    threshold: float | None
    samples: int                  # familiar certification samples
    answered: int                 # of those, at or above the threshold
    wrong: int                    # wrong answers among the answered
    needed: int                   # answered samples needed even with no error at all

    def __str__(self) -> str:
        if self.granted:
            return (f"CERTIFIED: at most {self.max_error:.1%} wrong answers ({self.confidence:.0%} confidence, inputs like "
                    f"the certification data). On that data it answered {self.answered} of {self.samples} familiar "
                    f"samples, {self.wrong} of them wrong.")
        if self.samples < self.needed:
            return (f"REFUSED: cannot certify at most {self.max_error:.1%} wrong answers from {self.samples} familiar "
                    f"samples. At least {self.needed} answered samples without a single error are needed.")
        return (f"REFUSED: the {self.samples} familiar samples do not show that the error among answers is at most "
                f"{self.max_error:.1%}. Use a better model, a larger budget, or more fresh samples.")


@dataclass(frozen=True)
class Answer:
    """One decision of :class:`Guard`: ``kind`` is ``"answer"``, ``"unsure"`` or ``"unknown"``."""

    kind: str
    label: object                 # most probable class; None when unknown
    second: object                # runner-up, only when unsure
    probability: float            # temperature-scaled probability of ``label``

    def __str__(self) -> str:
        if self.kind == "unknown":
            return "unknown"
        if self.kind == "unsure":
            return f"unsure: {self.label} or {self.second}"
        return str(self.label)


class Guard:
    """Answer, say "unsure between two classes", or say "unknown", within a certified error budget.

    Experimental. "unknown" flags inputs far from the training data; its effectiveness was measured only on the sets
    listed in the README.

    Use three separate data sets: ``fit`` takes training features (class statistics) and tuning outputs (temperature,
    novelty threshold, candidate thresholds); ``certify`` takes fresh outputs that were used for neither. Predictions
    before ``certify`` raise ``RuntimeError``. After a refusal every familiar input is reported as unsure.

    ``novelty_rate`` is the share of familiar inputs that may be reported as unknown (a conformal threshold: on average
    at most this share, for inputs exchangeable with the tuning data). It gives no promise about detecting unknown ones.
    ``normalize=True`` scales every feature vector to length 1 before the Mahalanobis score (Mahalanobis++).
    """

    def __init__(self, max_error: float = 0.05, confidence: float = 0.95, novelty_rate: float = 0.05,
                 normalize: bool = True, class_names=None):
        _check_levels(max_error, confidence)
        if not 0.0 <= novelty_rate < 1.0:
            raise ValueError(f"novelty_rate must be in [0, 1), got {novelty_rate}")
        self.max_error, self.confidence, self.novelty_rate = max_error, confidence, novelty_rate
        self.normalize, self.class_names = normalize, class_names
        self.certificate: Certificate | None = None
        self.novelty: MahalanobisAbstainer | None = None

    def fit(self, train_features, train_labels, tune_logits, tune_features, tune_labels) -> "Guard":
        train = self._prepare(train_features)
        variance = float(train.var(axis=0).max())
        if variance <= 0:
            raise ValueError("training features do not vary")
        novelty = MahalanobisAbstainer().fit(train, train_labels, eps=1e-6 * variance)
        n_classes = len(novelty.mu)
        if self.class_names is not None and len(self.class_names) != n_classes:
            raise ValueError(f"class_names has {len(self.class_names)} names for {n_classes} classes")
        logits, scores, labels = self._outputs(novelty, tune_logits, tune_features, tune_labels)
        rank = int(math.floor(self.novelty_rate * (len(scores) + 1) + 1e-9))
        if rank == 0 and self.novelty_rate > 0:
            warnings.warn(f"{len(scores)} tuning samples are too few for novelty_rate={self.novelty_rate}: "
                          "no input will be reported as unknown", RuntimeWarning, stacklevel=2)
        novelty.threshold = float(np.sort(scores)[rank - 1]) if rank else -np.finfo(np.float64).max
        self.temperature = fit_temperature(logits, labels)
        familiar = scores >= novelty.threshold
        probs = softmax(logits, self.temperature)
        self._tune = probs.max(axis=1)[familiar], (probs.argmax(axis=1) == labels)[familiar]
        self.novelty, self.certificate = novelty, None
        return self

    def certify(self, logits, features, labels) -> Certificate:
        """Certify the error budget on fresh samples. Allowed once per ``fit``: trying again would void the promise."""
        self._check_fitted()
        if self.certificate is not None:
            raise RuntimeError("certification data are used once: fit a new Guard and certify it on fresh data")
        logits, scores, labels = self._outputs(self.novelty, logits, features, labels)
        probs = softmax(logits, self.temperature)
        familiar = scores >= self.novelty.threshold
        conf, ok = probs.max(axis=1)[familiar], (probs.argmax(axis=1) == labels)[familiar]
        threshold = certify_threshold(*self._tune, conf, ok, self.max_error, self.confidence)
        answered = conf >= threshold if threshold is not None else np.zeros(len(conf), bool)
        self.certificate = Certificate(threshold is not None, self.max_error, self.confidence, threshold, len(conf),
                                       int(answered.sum()), int((~ok[answered]).sum()),
                                       samples_needed(self.max_error, self.confidence))
        return self.certificate

    def __call__(self, logits, features) -> list[Answer]:
        kinds, first, second, probability = self.decide(logits, features)
        name = (lambda i: self.class_names[i]) if self.class_names is not None else int
        return [Answer("unknown", None, None, float(p)) if k == 2 else
                Answer("unsure", name(a), name(b), float(p)) if k == 1 else Answer("answer", name(a), None, float(p))
                for k, a, b, p in zip(kinds, first, second, probability)]

    def decide(self, logits, features):
        """Arrays for batch use: kind (0 answer, 1 unsure, 2 unknown), best class, second class, probability."""
        if self.certificate is None:
            raise RuntimeError("call certify() before making predictions")
        logits = _checks.finite("logits", logits, 2)
        scores = self.novelty.score(self._prepare(features))
        if len(scores) != len(logits) or logits.shape[1] != len(self.novelty.mu):
            raise ValueError(f"logits {logits.shape} do not match {len(scores)} samples and {len(self.novelty.mu)} classes")
        probs = softmax(logits, self.temperature)
        order = np.argsort(-probs, axis=1, kind="stable")
        best = probs.max(axis=1)
        sure = best >= self.certificate.threshold if self.certificate.granted else np.zeros(len(best), bool)
        kind = np.where(scores < self.novelty.threshold, 2, np.where(sure, 0, 1))
        return kind, order[:, 0], order[:, min(1, order.shape[1] - 1)], best

    def _prepare(self, features) -> np.ndarray:
        x = _checks.finite("features", features, 2)
        if not self.normalize:
            return x
        # Scale before squaring to avoid overflow and underflow.
        scale = np.max(np.abs(x), axis=1, keepdims=True, initial=0.0)
        x = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
        length = np.linalg.norm(x, axis=1, keepdims=True)
        return np.divide(x, length, out=np.zeros_like(x), where=length > 0)

    def _outputs(self, novelty, logits, features, labels):
        logits = _checks.finite("logits", logits, 2)
        if logits.shape[1] != len(novelty.mu) or logits.shape[1] < 2:
            raise ValueError(f"logits must have one column per class ({len(novelty.mu)}, at least 2), got {logits.shape}")
        labels = _checks.labels(labels, *logits.shape)
        scores = novelty.score(self._prepare(features))
        if len(scores) != len(logits):
            raise ValueError(f"logits have {len(logits)} rows, features have {len(scores)}")
        return logits, scores, labels

    def _check_fitted(self) -> None:
        if self.novelty is None:
            raise RuntimeError("not fitted: call fit() first")

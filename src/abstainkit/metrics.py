"""Out-of-distribution and abstention metrics. Scores: higher means more in-distribution."""
from __future__ import annotations

import numpy as np

from . import _checks


def auroc(scores_in: np.ndarray, scores_out: np.ndarray) -> float:
    """AUROC for separating in-distribution (positive) from out-of-distribution scores.

    Rank-based (Mann-Whitney U) with average ranks for ties, so it needs no SciPy or scikit-learn.
    """
    scores_in, scores_out = _checks.scores("scores_in", scores_in), _checks.scores("scores_out", scores_out)
    s = np.concatenate([scores_in, scores_out])
    n_in, n_out = len(scores_in), len(scores_out)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[:n_in].sum() - n_in * (n_in + 1) / 2.0
    return float(u / (n_in * n_out))


def threshold_for_coverage(scores_in: np.ndarray, coverage: float = 0.95) -> float:
    """Largest score ``t`` such that at least ``coverage`` of ``scores_in`` satisfies ``score >= t``.

    The result is one of the given scores, and ties at ``t`` are all kept. The minimum holds for this sample only. For
    ``n`` new scores of the same continuous distribution the expected coverage is ``ceil(coverage * n) / (n + 1)``,
    under independent sampling. It may fall on either side of the target.
    """
    s = np.sort(_checks.scores("scores_in", scores_in))
    coverage = float(coverage)                    # a NumPy half or single would round the comparison below
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    # Compare attainable fractions directly. Subtracting a tolerance can round a real request down.
    keep = int(coverage * len(s))
    if keep / len(s) < coverage:
        keep += 1
    return float(s[len(s) - keep])


def fpr_at_coverage(scores_in: np.ndarray, scores_out: np.ndarray, coverage: float = 0.95) -> tuple[float, float]:
    """Fraction of OOD samples accepted at :func:`threshold_for_coverage` of ``scores_in``, and that threshold."""
    thr = threshold_for_coverage(scores_in, coverage)
    return float((_checks.scores("scores_out", scores_out) >= thr).mean()), thr


def abstention_report(scores_in: np.ndarray, correct_in: np.ndarray, scores_out: np.ndarray, threshold: float) -> dict:
    """Coverage, selective accuracy (accuracy among accepted samples) and OOD acceptance at a given threshold."""
    scores_in, scores_out = _checks.scores("scores_in", scores_in), _checks.scores("scores_out", scores_out)
    correct_in = np.asarray(correct_in)
    if correct_in.dtype.kind not in "biuf" or not np.isin(correct_in, (0, 1)).all():
        raise ValueError("correct_in must contain only booleans or 0/1 indicators")
    if correct_in.shape != scores_in.shape:
        raise ValueError(f"correct_in must have one entry per score in scores_in ({len(scores_in)}), got shape {correct_in.shape}")
    if threshold is None or not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    keep = scores_in >= threshold
    return {
        "threshold": float(threshold),
        "id_coverage": float(keep.mean()),
        "id_selective_acc": float(correct_in[keep].mean()) if keep.any() else None,
        "ood_accepted_rate": float((scores_out >= threshold).mean()),
    }

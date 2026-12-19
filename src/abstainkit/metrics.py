"""Out-of-distribution and abstention metrics. Scores: higher means more in-distribution."""
from __future__ import annotations

import numpy as np


def auroc(scores_in: np.ndarray, scores_out: np.ndarray) -> float:
    """AUROC for separating in-distribution (positive) from out-of-distribution scores.

    Rank-based (Mann-Whitney U) with average ranks for ties, so it needs no SciPy or scikit-learn.
    """
    s = np.concatenate([np.asarray(scores_in, dtype=np.float64), np.asarray(scores_out, dtype=np.float64)])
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
    """Threshold that keeps ``coverage`` of the in-distribution validation scores."""
    return float(np.quantile(np.asarray(scores_in, dtype=np.float64), 1.0 - coverage))


def fpr_at_coverage(scores_in: np.ndarray, scores_out: np.ndarray, coverage: float = 0.95) -> tuple[float, float]:
    """Fraction of OOD samples accepted when ``coverage`` of in-distribution samples is kept, and the threshold."""
    thr = threshold_for_coverage(scores_in, coverage)
    return float((np.asarray(scores_out) >= thr).mean()), thr


def abstention_report(scores_in: np.ndarray, correct_in: np.ndarray, scores_out: np.ndarray, threshold: float) -> dict:
    """Coverage, selective accuracy and OOD acceptance at a given threshold."""
    scores_in, correct_in, scores_out = np.asarray(scores_in), np.asarray(correct_in), np.asarray(scores_out)
    keep = scores_in >= threshold
    return {
        "threshold": float(threshold),
        "id_coverage": float(keep.mean()),
        "id_selective_acc": float(correct_in[keep].mean()) if keep.any() else None,
        "ood_accepted_rate": float((scores_out >= threshold).mean()),
    }

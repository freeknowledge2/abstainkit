"""Regression tests for the defects fixed in 0.2.2. Each one fails on 0.2.1."""
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import abstainkit
from abstainkit import MahalanobisAbstainer, fit_temperature

ROOT = Path(__file__).parents[1]


# ---- 1. the warning about a numerically singular covariance
def test_singular_warning_allows_for_rounding_in_the_eigenvalues():
    d = 64
    x = np.concatenate([np.eye(d), -np.eye(d)]) * np.sqrt(d * 2e8)       # diagonal covariance, variance 2e8
    x[:, -1] = 0.0                                                       # one constant feature: only eps is left
    ratio = 1e-6 / 2e8
    assert 1e-15 < ratio < d * np.finfo(np.float64).eps
    with pytest.warns(RuntimeWarning, match="may not affect"):
        MahalanobisAbstainer().fit(x, np.zeros(len(x), dtype=int))


def test_outlier_is_not_silently_accepted_for_any_rotation():
    d, scale, silent = 8, 3e4, []
    for seed in range(40):
        rng = np.random.default_rng([seed, d])
        q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        z = rng.normal(size=(84, d)) * scale
        z[:, -1] = 0.0                                                   # no training variation along q[:, -1]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = MahalanobisAbstainer().fit(z @ q.T, np.arange(84) % 3)
        try:
            score = m.score(m.mu[:1] + 100 * scale * q[:, -1])[0]
        except ValueError:                                               # a negative distance is reported, not silent
            continue
        if not caught and score > -100.0:                                # the exact value is about -1e19
            silent.append(seed)
    assert silent == []

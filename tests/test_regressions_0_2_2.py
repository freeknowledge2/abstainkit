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


# ---- 2. fit_temperature with a very wide log_range
@pytest.fixture
def sampled():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, 4)) * 3
    return z, (z / 2 + rng.gumbel(size=z.shape)).argmax(1)               # the best temperature is about 2


@pytest.mark.parametrize("log_range", [(-4, 200), (-4, 700)])
def test_wide_log_range_finds_the_same_temperature(sampled, log_range):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fit_temperature(*sampled, log_range=log_range) == pytest.approx(fit_temperature(*sampled), rel=1e-5)


@pytest.mark.parametrize("log_range", [(-1000, 1000), (-4, 710), (-800, 4)])
def test_log_range_must_give_positive_finite_temperatures(sampled, log_range):
    with pytest.raises(ValueError, match="log_range"):
        fit_temperature(*sampled, log_range=log_range)


# ---- 3. statistics given to the constructor
def test_detector_keeps_its_own_copy_of_the_statistics():
    mu, precision, x = np.zeros((2, 3)), np.eye(3), np.ones((1, 3))
    m = MahalanobisAbstainer(mu, precision)
    mu += 5.0
    precision *= -1.0                                                    # would not pass the constructor check
    assert m.score(x) == [-3.0]

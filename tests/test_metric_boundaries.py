"""Numerical and input boundaries for public metrics."""
from itertools import product
import numpy as np
import pytest

from abstainkit import (MahalanobisAbstainer, abstention_report, brier, fit_temperature,
                        nll, threshold_for_coverage)


@pytest.mark.parametrize("target", [0.5000000001, np.nextafter(0.5, 1)])
def test_fraction_immediately_above_half(target):
    assert threshold_for_coverage([1, 2], target) == 1


def test_threshold_matches_direct_search_at_steps():
    for n in range(1, 7):
        for scores in product(range(2), repeat=n):
            for k in range(n):
                for coverage in [np.nextafter(k / n, 1), (k + 1) / n]:
                    expected = max(t for t in set(scores) if sum(s >= t for s in scores) / n >= coverage)
                    assert threshold_for_coverage(scores, coverage) == expected
    assert threshold_for_coverage(range(100), 0.07) == 93


@pytest.mark.parametrize("bad", [[-1, 4], [1, np.nan], [1, 0.5], ["yes", "no"], [0, np.inf]])
def test_accuracy_requires_correctness_indicators(bad):
    with pytest.raises(ValueError, match="correct_in"):
        abstention_report([1, 2], bad, [0.2], 0.5)


@pytest.mark.parametrize("metric", [brier, nll])
def test_probability_exceeds_unit_interval(metric):
    with pytest.raises(ValueError):
        metric([[1.0005, 0]], [0])
    assert metric([[1 + 1e-7, 0]], [0]) == 0


@pytest.mark.parametrize("eps", [-1, np.inf, np.nan])
def test_regularization_must_be_finite_nonnegative(eps):
    with pytest.raises(ValueError, match="eps"):
        MahalanobisAbstainer().fit([[0], [1]], [0, 0], eps=eps)


def test_constant_logits_have_no_unique_temperature():
    with pytest.warns(RuntimeWarning, match="constant"):
        assert fit_temperature([[3, 3], [0, 0]], [0, 1]) == 1.0


def test_nonfinite_tolerance():
    with pytest.raises(ValueError):
        fit_temperature([[3, 2], [2, 1]], [0, 1], tol=np.inf)

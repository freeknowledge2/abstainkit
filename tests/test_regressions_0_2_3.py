"""Regression tests for the defects fixed in 0.2.3. Each one fails on 0.2.2."""
import warnings

import numpy as np
import pytest

from abstainkit import abstention_report, ece, fit_temperature, reliability_bins


def test_report_without_a_threshold_is_a_value_error():
    with pytest.raises(ValueError, match="threshold must be finite, got None"):
        abstention_report([1.0, 2.0], [1, 0], [0.0], threshold=None)


@pytest.mark.parametrize("metric", [reliability_bins, ece])
@pytest.mark.parametrize("n_bins", [10.0, 10.5, np.float64(10), None, "10"])
def test_bin_count_must_be_an_integer(metric, n_bins):
    with pytest.raises(ValueError, match="n_bins must be an integer"):
        metric([[0.7, 0.3], [0.4, 0.6]], [0, 1], n_bins)


@pytest.fixture
def sampled():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, 3)) * 3
    return z, (z / 2 + rng.gumbel(size=z.shape)).argmax(1)


@pytest.mark.parametrize("value", [1e308, -1e308])
def test_constant_rows_near_the_float_limit_do_not_warn(sampled, value):
    z, y = sampled
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_temperature(np.vstack([z, np.full((5, 3), value)]), np.append(y, [0] * 5))
    assert t == pytest.approx(fit_temperature(z, y), rel=1e-5)


def test_logits_scaled_to_the_float_limit_do_not_warn(sampled):
    z, y = sampled
    scale = 1e308 / np.abs(z).max()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = fit_temperature(z * scale, y, log_range=(690, 709))
    assert t / scale == pytest.approx(fit_temperature(z, y), rel=1e-5)


@pytest.mark.parametrize("wrong, message", [(False, "limit of log_range"), (True, "no finite minimiser")])
def test_justified_warnings_remain_near_the_float_limit(sampled, wrong, message):
    z, y = sampled
    with pytest.warns(RuntimeWarning) as caught:
        fit_temperature(z * (1e308 / np.abs(z).max()), z.argmin(1) if wrong else y)
    assert len(caught) == 1 and message in str(caught[0].message)

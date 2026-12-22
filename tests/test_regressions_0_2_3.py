"""Regression tests for the defects fixed in 0.2.3. Each one fails on 0.2.2."""
import numpy as np
import pytest

from abstainkit import abstention_report, ece, reliability_bins


def test_report_without_a_threshold_is_a_value_error():
    with pytest.raises(ValueError, match="threshold must be finite, got None"):
        abstention_report([1.0, 2.0], [1, 0], [0.0], threshold=None)


@pytest.mark.parametrize("metric", [reliability_bins, ece])
@pytest.mark.parametrize("n_bins", [10.0, 10.5, np.float64(10), None, "10"])
def test_bin_count_must_be_an_integer(metric, n_bins):
    with pytest.raises(ValueError, match="n_bins must be an integer"):
        metric([[0.7, 0.3], [0.4, 0.6]], [0, 1], n_bins)

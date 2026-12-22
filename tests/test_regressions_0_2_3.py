"""Regression tests for the defects fixed in 0.2.3. Each one fails on 0.2.2."""
import pytest

from abstainkit import abstention_report


def test_report_without_a_threshold_is_a_value_error():
    with pytest.raises(ValueError, match="threshold must be finite, got None"):
        abstention_report([1.0, 2.0], [1, 0], [0.0], threshold=None)

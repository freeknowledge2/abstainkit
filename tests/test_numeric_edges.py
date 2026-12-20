"""Regression cases for extreme scaling and degenerate feature statistics."""
import numpy as np
import pytest

from abstainkit import MahalanobisAbstainer, brier, softmax


def test_brier_leaves_probabilities_intact():
    p = np.array([[0.75, 0.25], [0.5, 0.5]])
    p.setflags(write=False)
    assert brier(p, [0, 1]) == pytest.approx(0.3125)
    np.testing.assert_array_equal(p, [[0.75, 0.25], [0.5, 0.5]])


def test_extreme_temperature_preserves_nonzero_probability():
    logits = [[1e308, -1e308], [0, 0]]
    np.testing.assert_allclose(softmax(logits, 1e308), softmax([[1, -1], [0, 0]]))


def test_indefinite_precision_rejected():
    with pytest.raises(ValueError, match="negative"):
        MahalanobisAbstainer([[0., 0.]], np.diag([1., -5e-7]), threshold=-1.)


def test_negative_distance_cannot_be_used_as_evidence_of_membership():
    model = MahalanobisAbstainer([[0., 0.]], np.diag([1., -1e-16]), threshold=-1.)
    with pytest.raises(ValueError, match="negative squared distance"):
        model.score([[0., 1e10]])


def test_no_training_features():
    with pytest.raises(ValueError, match="one feature"):
        MahalanobisAbstainer().fit(np.empty((2, 0)), [0, 1])


def test_no_fitted_features():
    with pytest.raises(ValueError, match="one feature"):
        MahalanobisAbstainer([[]], np.empty((0, 0)))

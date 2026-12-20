"""Results that were wrong without an error or a warning before 0.2.0."""
import numpy as np
import pytest

from abstainkit import MahalanobisAbstainer, fit_temperature, softmax, threshold_for_coverage


@pytest.fixture
def logits():
    """Logits whose labels are drawn from their own softmax, so the best temperature of ``c * z`` is about ``c``."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(2000, 5))
    return z, np.array([rng.choice(5, p=p) for p in softmax(z)])


@pytest.mark.parametrize("scale", [100.0, 0.01])
def test_temperature_outside_the_search_range_warns(logits, scale):
    z, y = logits
    with pytest.warns(RuntimeWarning, match="log_range"):
        fit_temperature(z * scale, y)
    assert fit_temperature(z * scale, y, log_range=(-8, 8)) == pytest.approx(scale * fit_temperature(z, y), rel=1e-4)


def test_large_logits_do_not_overflow(logits):
    z, y = logits
    np.testing.assert_array_equal(softmax([[1e300, 0.0]], 1e-10), [[1.0, 0.0]])
    np.testing.assert_array_equal(softmax([[1.7e308, -1.7e308]]), [[1.0, 0.0]])
    np.testing.assert_allclose(softmax(z * 1e307, 1e307), softmax(z), rtol=1e-12)


def test_coverage_given_in_half_precision():
    target = np.float16(0.95)
    scores = np.arange(10000.0)
    assert (scores >= threshold_for_coverage(scores, target)).mean() >= float(target)


@pytest.mark.parametrize("precision, message", [
    ([[-1.0, 0.0], [0.0, -1.0]], "negative"), ([[1.0, 2.0], [2.0, 1.0]], "negative"), ([[1.0, 5.0], [-5.0, 1.0]], "symmetric")])
def test_precision_must_be_a_possible_inverse_covariance(precision, message):
    with pytest.raises(ValueError, match=message):
        MahalanobisAbstainer([[0.0, 0.0]], precision)


def test_singular_precision_from_a_pseudo_inverse_is_accepted():
    assert MahalanobisAbstainer([[0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]]).score([[2.0, 9.0]]) == [-4.0]


def test_nan_score_is_an_error_not_acceptance():
    m = MahalanobisAbstainer([[0.0]], [[1.0]], threshold=-5.0)
    with pytest.raises(ValueError, match="finite"):
        m.below_threshold([np.nan, -1.0])
    assert m.below_threshold(-6.0)


def _outlier_score(scale, eps):
    """Score of a far outlier along a feature that is constant in training."""
    x = np.zeros((20, 3))
    x[:, 0] = np.random.default_rng(0).normal(size=20) * scale
    return MahalanobisAbstainer().fit(x, np.repeat([0, 1], 10), eps=eps).score([[0.0, 0.0, 100.0 * scale]])[0]


@pytest.mark.parametrize("scale, eps", [(1e5, 1e-6), (1.0, 0.0)])
def test_regularisation_too_small_for_the_feature_scale_warns(scale, eps):
    assert _outlier_score(1.0, 1e-6) < -1e9
    with pytest.warns(RuntimeWarning, match="singular"):
        assert _outlier_score(scale, eps) > -10


def test_covariance_overflow_is_a_value_error():
    with pytest.raises(ValueError, match="covariance"):
        MahalanobisAbstainer().fit([[1e200], [-1e200]], [0, 0])

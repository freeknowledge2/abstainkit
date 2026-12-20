"""The matrix-product score must give the numbers of the 0.2.0 ``einsum`` formula on well-conditioned covariance.

On a numerically near-singular covariance both formulas lose digits and can differ by more; see the pull request.
"""
import numpy as np
import pytest

from abstainkit import MahalanobisAbstainer


def einsum_score(model, x):
    """The 0.2.0 formula."""
    return -np.stack([np.einsum("ij,jk,ik->i", x - m, model.P, x - m) for m in model.mu], axis=1).min(axis=1)


@pytest.mark.parametrize("dim", [1, 8, 64, 256])
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_score_matches_the_previous_formula(dim, scale):
    rng = np.random.default_rng(dim)
    y = np.arange(2000) % 5
    train = (rng.normal(size=(len(y), dim)) + 2 * rng.normal(size=(5, dim))[y]) * scale
    model = MahalanobisAbstainer().fit(train, y, eps=1e-6 * scale**2)
    near, far = train[:200], train[:200] + 10 * scale * rng.normal(size=(200, dim))
    for x in (near, far):
        np.testing.assert_allclose(model.score(x), einsum_score(model, x), rtol=1e-12, atol=0)

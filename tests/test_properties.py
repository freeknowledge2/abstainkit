"""Cross-check public metrics and distances against direct calculations."""
import numpy as np
import pytest
import abstainkit as ak


@pytest.mark.parametrize("seed", range(10))
def test_coverage_by_direct_search(seed):
    rng = np.random.default_rng(seed)
    for n in (1, 2, 7, 19, 20, 100):
        x = rng.integers(-10, 11, n)
        for c in (.07, .5, np.nextafter(.5, 1.), .95, 1.):
            expected = max(t for t in set(x) if (x >= t).mean() >= c)
            assert ak.threshold_for_coverage(x, c) == expected


@pytest.mark.parametrize("seed", range(10))
def test_auroc_with_ties(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(-2, 3, 11), rng.integers(-2, 3, 17)
    d = a[:, None]-b
    expected = ((d > 0) + .5*(d == 0)).mean()
    assert ak.auroc(a, b) == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(10))
def test_metrics(seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(4), size=31)
    y = rng.integers(0, 4, len(p))
    expected = np.mean([1 - 2*row[k] + row @ row for row, k in zip(p, y)])
    assert ak.brier(p, y) == pytest.approx(expected)
    assert ak.nll(p, y) == pytest.approx(-np.mean([np.log(r[k]) for r, k in zip(p, y)]))
    assert ak.ece(p, y, 1) == pytest.approx(abs(np.mean(p.argmax(1) == y)-p.max(1).mean()))


@pytest.mark.parametrize("seed", range(10))
def test_softmax_shift_and_scale(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, 4))
    a = rng.uniform(.1, 5)
    np.testing.assert_allclose(ak.softmax(x*a+rng.normal(size=(40, 1)), a), ak.softmax(x))


@pytest.mark.parametrize("seed", range(10))
def test_distance_vs_linear_solve(seed):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(50, 4)), np.repeat([0, 1], 25)
    model = ak.MahalanobisAbstainer().fit(x, y, eps=.01)
    means = np.array([x[y == c].mean(0) for c in [0, 1]])
    cov = np.cov((x-means[y]).T, bias=True)+.01*np.eye(4)
    expected = [-min((r-m) @ np.linalg.solve(cov, r-m) for m in means) for r in x]
    np.testing.assert_allclose(model.score(x), expected)

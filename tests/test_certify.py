"""Certified error budget: exact arithmetic, the certification rule and the three kinds of answers."""
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

from abstainkit import Answer, Guard, certify_threshold, samples_needed
from abstainkit.certify import binomial_cdf


@pytest.mark.parametrize("k, n, p", [(0, 59, 0.05), (3, 100, 0.05), (20, 40, 0.5), (39, 40, 0.9), (7, 1000, 0.002)])
def test_binomial_cdf_matches_direct_sum(k, n, p):
    assert binomial_cdf(k, n, p) == pytest.approx(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1)))


def test_binomial_cdf_edges():
    assert binomial_cdf(5, 5, 0.3) == 1.0 and binomial_cdf(0, 0, 0.3) == 1.0


@pytest.mark.parametrize("alpha, expected", [(0.05, 59), (0.02, 149), (0.01, 299), (0.001, 2995)])
def test_samples_needed(alpha, expected):
    n = samples_needed(alpha)
    assert n == expected
    assert binomial_cdf(0, n, alpha) <= 0.05 < binomial_cdf(0, n - 1, alpha)


def test_perfect_data_certify_everything_and_too_few_certify_nothing():
    conf, ok = np.linspace(0.5, 1, 200), np.ones(200, bool)
    assert certify_threshold(conf, ok, conf, ok, 0.05) == conf.min()
    assert certify_threshold(conf, ok, conf[:58], ok[:58], 0.05) is None
    assert certify_threshold(conf, ok, [], [], 0.05) is None


def test_bad_certification_data_refuse_even_if_tuning_data_look_good():
    conf, good = np.linspace(0.5, 1, 500), np.ones(500, bool)
    bad = np.arange(500) % 2 == 0
    assert certify_threshold(conf, good, conf, bad, 0.05) is None


def test_certified_threshold_keeps_errors_out():
    rng = np.random.default_rng(3)
    conf = rng.random(20000)
    ok = (conf > 0.4) | (rng.random(20000) < 0.3)                 # every mistake has confidence at most 0.4
    t = certify_threshold(conf[:10000], ok[:10000], conf[10000:], ok[10000:], 0.02)
    assert t is not None and (~ok[conf >= t]).mean() <= 0.02


@pytest.mark.parametrize("bad", [dict(max_error=0), dict(max_error=1), dict(confidence=1.0), dict(novelty_rate=1.0)])
def test_settings_are_checked(bad):
    with pytest.raises(ValueError):
        Guard(**bad)


def test_certify_threshold_inputs_are_checked():
    with pytest.raises(ValueError):
        certify_threshold([0.5], [2], [0.5], [1], 0.05)
    with pytest.raises(ValueError):
        certify_threshold([0.5, np.nan], [1, 1], [0.5], [1], 0.05)


CENTRES = 4.0 * np.eye(3, 8)


def _sample(rng, n):
    y = rng.integers(0, 3, n)
    x = CENTRES[y] + rng.normal(size=(n, 8))
    return -((x[:, None] - CENTRES[None]) ** 2).sum(-1) / 2, x, y


def _guard(**kwargs):
    rng = np.random.default_rng(0)
    _, train_x, train_y = _sample(rng, 600)
    guard = Guard(normalize=False, **kwargs).fit(train_x, train_y, *_sample(rng, 600))
    return guard, rng


def test_three_kinds_of_answers():
    guard, rng = _guard(max_error=0.02, class_names=["a", "b", "c"])
    certificate = guard.certify(*_sample(rng, 2000))
    assert certificate.granted and certificate.wrong <= 0.02 * certificate.answered and "CERTIFIED" in str(certificate)
    x = np.array([CENTRES[1], (CENTRES[0] + CENTRES[2]) / 2, np.r_[np.zeros(5), 30.0, 30.0, 30.0]])
    answers = guard(-((x[:, None] - CENTRES[None]) ** 2).sum(-1) / 2, x)
    assert [a.kind for a in answers] == ["answer", "unsure", "unknown"]
    assert str(answers[0]) == "b" and str(answers[2]) == "unknown"
    assert str(answers[1]) in ("unsure: a or c", "unsure: c or a")
    assert isinstance(answers[0], Answer) and answers[2].label is None


def test_refusal_reports_the_missing_samples_and_answers_nothing():
    guard, rng = _guard(max_error=0.01)
    certificate = guard.certify(*_sample(rng, 100))
    assert not certificate.granted and certificate.threshold is None and certificate.needed == 299
    assert "At least 299" in str(certificate)
    assert {a.kind for a in guard(*_sample(rng, 50)[:2])} <= {"unsure", "unknown"}


def test_order_of_calls_is_enforced():
    with pytest.raises(RuntimeError):
        Guard().certify(np.zeros((1, 2)), np.zeros((1, 2)), [0])
    guard, rng = _guard()
    with pytest.raises(RuntimeError, match="certify"):
        guard(*_sample(rng, 1)[:2])
    guard.certify(*_sample(rng, 500))
    with pytest.raises(RuntimeError, match="once"):
        guard.certify(*_sample(rng, 500))


def test_shapes_and_names_are_checked_and_inputs_are_not_modified():
    guard, rng = _guard()
    logits, x, y = _sample(rng, 300)
    before = logits.copy(), x.copy(), y.copy()
    guard.certify(logits, x, y)
    for a, b in zip(before, (logits, x, y)):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        guard(logits[:, :2], x)
    with pytest.raises(ValueError):
        guard(logits[:2], x[:3])
    with pytest.raises(ValueError, match="class_names"):
        _guard(class_names=["only one"])


def test_normalised_features_ignore_their_length():
    rng = np.random.default_rng(1)
    _, x, y = _sample(rng, 600)
    guard = Guard().fit(x, y, *_sample(rng, 600))
    guard.certify(*_sample(rng, 600))
    logits, features, _ = _sample(rng, 50)
    np.testing.assert_array_equal(guard.decide(logits, features)[0], guard.decide(logits, 7.5 * features)[0])


def test_novelty_rate_bounds_false_unknowns():
    guard, rng = _guard(novelty_rate=0.1)
    guard.certify(*_sample(rng, 500))
    assert (guard.decide(*_sample(rng, 20000)[:2])[0] == 2).mean() < 0.13


def test_demo_runs_and_keeps_its_promise(capsys):
    runpy.run_path(str(Path(__file__).parents[1] / "examples" / "certified_demo.py"))
    out = capsys.readouterr().out
    assert "CERTIFIED" in out and "REFUSED" in out and "unknown" in out and "unsure:" in out

def test_no_certificate_when_confidence_rounds_away():
    for correct in (0, 1):
        with pytest.raises(ValueError, match="confidence"):
            certify_threshold([0.9], [1], [0.9], [correct], 0.05, 1e-20)


def test_unit_vectors_at_extreme_scales():
    x = np.array([[1e200, 1e200], [1e-200, 1e-200], [0., 0.]])
    expected = np.array([[1., 1.], [1., 1.], [0., 0.]]) / np.sqrt(2)
    np.testing.assert_allclose(Guard()._prepare(x), expected)

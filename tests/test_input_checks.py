"""Inputs that used to be accepted silently, and the threshold rule shared by metrics.py and mahalanobis.py."""
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

from abstainkit import (CalibratedAbstainer, MahalanobisAbstainer, abstention_report, auroc, brier, ece, fit_temperature,
                        fpr_at_coverage, nll, reliability_bins, softmax, threshold_for_coverage)

BAD = [np.nan, np.inf, -np.inf]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 40)
    return rng.normal(size=(120, 5)) + 4 * y[:, None], y


@pytest.fixture
def ready(data):
    x, y = data
    m = MahalanobisAbstainer().fit(x, y)
    m.set_threshold(m.score(x))
    return m


# ---- prediction step
def test_two_logit_rows_with_one_feature_row_are_rejected(ready, data):
    with pytest.raises(ValueError, match="2 rows.*1"):
        CalibratedAbstainer(ready)(np.zeros((2, 3)), data[0][:1])


def test_missing_threshold_is_an_error_not_acceptance(data):
    x, y = data
    with pytest.raises(RuntimeError, match="threshold"):
        CalibratedAbstainer(MahalanobisAbstainer().fit(x, y))(np.zeros((1, 3)), np.full((1, 5), 1e3))


def test_both_classes_take_the_same_decision(ready, data):
    x = np.concatenate([data[0][:20], data[0][:20] + 30])
    flags = [r["abstain"] for r in CalibratedAbstainer(ready)(np.zeros((40, 3)), x)]
    assert flags == ready.abstain(x).tolist() and 0 < sum(flags) < 40


def test_score_equal_to_the_threshold_is_accepted(ready, data):
    x = data[0][:1]
    s = ready.score(x)[0]
    for threshold, abstains in ((s, False), (np.nextafter(s, np.inf), True), (np.nextafter(s, -np.inf), False)):
        ready.threshold = threshold
        assert ready.abstain(x)[0] == abstains
        assert CalibratedAbstainer(ready)(np.zeros((1, 3)), x)[0]["abstain"] is bool(abstains)


@pytest.mark.parametrize("names", [["a", "b"], ["a", "b", "c", "d"], []])
def test_class_names_must_match_the_logits(ready, data, names):
    with pytest.raises(ValueError, match="class_names"):
        CalibratedAbstainer(ready, class_names=names)(np.zeros((1, 3)), data[0][:1])


@pytest.mark.parametrize("bad", BAD)
def test_non_finite_inputs_are_rejected(ready, data, bad):
    x, y = data
    broken, logits = x.copy(), np.zeros((120, 3))
    broken[3, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        ready.score(broken)
    with pytest.raises(ValueError, match="finite"):
        MahalanobisAbstainer().fit(broken, y)
    logits[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        CalibratedAbstainer(ready)(logits, x)
    with pytest.raises(ValueError, match="finite"):
        fit_temperature(logits, y)
    for scores in (lambda s: threshold_for_coverage(s), lambda s: auroc(s, [0.0]), lambda s: ready.set_threshold(s)):
        with pytest.raises(ValueError, match="finite"):
            scores(np.array([0.0, bad]))


def test_overflowing_score_is_an_error(ready):
    with pytest.raises(ValueError, match="finite"):
        ready.abstain(np.full((1, 5), 1e200))


@pytest.mark.parametrize("t", [0.0, -1.0, *BAD])
def test_temperature_must_be_positive_and_finite(ready, t):
    with pytest.raises(ValueError, match="temperature"):
        softmax(np.zeros((1, 3)), t)
    with pytest.raises(ValueError, match="temperature"):
        CalibratedAbstainer(ready, temperature=t)


def test_empty_batch_gives_no_predictions(ready):
    assert CalibratedAbstainer(ready)(np.zeros((0, 3)), np.zeros((0, 5))) == []


# ---- Mahalanobis state
def test_refit_drops_the_old_threshold(ready, data):
    x, y = data
    ready.fit(x * 10, y)
    assert ready.threshold is None
    with pytest.raises(RuntimeError, match="threshold"):
        ready.abstain(x)


def test_failed_refit_keeps_the_previous_state(ready, data):
    before = ready.threshold, ready.score(data[0])
    with pytest.raises(ValueError):
        ready.fit(data[0] + 1, data[1][:-1])
    assert ready.threshold == before[0]
    np.testing.assert_array_equal(ready.score(data[0]), before[1])


@pytest.mark.parametrize("shape", [(4, 6), (5,), (1, 4, 5)])
def test_feature_shape_must_match(ready, shape):
    with pytest.raises(ValueError, match="features"):
        ready.score(np.zeros(shape))


@pytest.mark.parametrize("y", [[0, 1], [0, 1, -1, 2], [0.0, 1.0, 2.0, 0.0], [[0], [1], [2], [0]]])
def test_bad_labels_are_rejected(y):
    with pytest.raises(ValueError, match="labels"):
        MahalanobisAbstainer().fit(np.zeros((4, 2)), np.array(y))


@pytest.mark.parametrize("args", [(np.zeros((2, 3)), None), (np.zeros((2, 3)), np.eye(2)), (np.zeros(3), np.eye(3)),
                                  (np.full((2, 3), np.nan), np.eye(3)), (np.zeros((2, 3)), np.eye(3), np.nan)])
def test_constructor_checks_the_statistics(args):
    with pytest.raises(ValueError):
        MahalanobisAbstainer(*args)


def test_save_and_load_without_and_with_threshold(tmp_path, data):
    x, y = data
    m = MahalanobisAbstainer().fit(x, y)
    m.save(tmp_path / "a.npz")
    assert MahalanobisAbstainer.load(tmp_path / "a.npz").threshold is None
    m.set_threshold(m.score(x), 0.9)
    m.save(tmp_path / "b.npz")
    loaded = MahalanobisAbstainer.load(tmp_path / "b.npz")
    assert loaded.threshold == m.threshold
    np.testing.assert_array_equal(loaded.abstain(x), m.abstain(x))
    assert MahalanobisAbstainer.load(tmp_path / "b.npz", threshold=-1.0).threshold == -1.0


def test_load_names_the_missing_key(tmp_path):
    np.savez(tmp_path / "x.npz", mu=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="P"):
        MahalanobisAbstainer.load(tmp_path / "x.npz")


# ---- threshold rule: at least ceil(coverage * n) of the given scores are kept
def test_ten_scores_at_95_percent_keep_all_ten():
    s = np.arange(10.0)
    assert threshold_for_coverage(s, 0.95) == 0.0
    assert threshold_for_coverage(s, 0.9) == 1.0


@pytest.mark.parametrize("n", [1, 2, 7, 10, 19, 20, 33, 100])
@pytest.mark.parametrize("coverage", [1e-6, 0.07, 0.5, 0.9, 0.95, 1.0])
@pytest.mark.parametrize("decimals", [0, 12])
def test_threshold_is_the_largest_score_with_enough_kept(n, coverage, decimals):
    s = np.round(np.random.default_rng(n).normal(size=n), decimals)      # decimals=0 gives many ties
    thr = threshold_for_coverage(s, coverage)
    need = min(k for k in range(1, n + 1) if k / n >= coverage - 1e-9)
    assert thr in s and (s >= thr).sum() >= need
    assert all((s >= higher).sum() < need for higher in s[s > thr])


def test_mahalanobis_uses_the_same_rule():
    s = np.random.default_rng(1).normal(size=37)
    assert MahalanobisAbstainer().set_threshold(s, 0.93) == threshold_for_coverage(s, 0.93) == fpr_at_coverage(s, s, 0.93)[1]


@pytest.mark.parametrize("coverage", [0.0, -0.1, 1.01, 95, *BAD])
def test_coverage_outside_its_range_is_rejected(coverage):
    with pytest.raises(ValueError, match="coverage"):
        threshold_for_coverage(np.arange(5.0), coverage)


# ---- metrics
def test_nll_follows_its_definition():
    y = np.array([0])
    assert nll(np.array([[1e-30, 1 - 1e-30]]), y) == pytest.approx(30 * math.log(10), rel=1e-14)
    assert nll(np.array([[0.0, 1.0]]), y) == math.inf
    assert nll(np.array([[1.0, 0.0]]), y) == 0.0


def test_auroc_counts_pairs_with_ties_as_half():
    rng = np.random.default_rng(0)
    for n_in, n_out in ((1, 1), (3, 8), (40, 25)):
        a, b = rng.integers(0, 4, n_in).astype(float), rng.integers(0, 4, n_out).astype(float)
        pairs = np.sign(a[:, None] - b[None])
        assert auroc(a, b) == pytest.approx(((pairs + 1) / 2).mean(), abs=1e-12)


@pytest.mark.parametrize("metric", [nll, brier, ece, reliability_bins])
def test_probability_metrics_check_their_input(metric):
    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    metric(p, np.array([1, 0]))
    for probs, y in ((p, [1]), (p, [1, 2]), (p, [1, -1]), (p * 3, [1, 0]), (p[0], [1]), (np.array([[np.nan, 1.0], [0.5, 0.5]]), [0, 1])):
        with pytest.raises(ValueError):
            metric(np.asarray(probs), np.array(y))


def test_ece_counts_confidences_rounded_above_one():
    p = np.array([[1.0 + 1e-7, 0.0]])
    assert ece(p, np.array([1])) == pytest.approx(1.0)


def test_empty_and_mismatched_scores_are_rejected():
    with pytest.raises(ValueError):
        auroc([], [1.0])
    with pytest.raises(ValueError):
        threshold_for_coverage([])
    with pytest.raises(ValueError, match="correct_in"):
        abstention_report([1.0, 2.0], [True], [0.0], 0.5)


@pytest.mark.parametrize("y", [[0, 1, 2, 0], [1, 2, 0, 1]])      # all correct: T -> 0; all wrong: T -> infinity
def test_fit_temperature_warns_without_a_finite_minimum(y):
    with pytest.warns(RuntimeWarning, match="no finite"):
        fit_temperature(np.eye(3)[[0, 1, 2, 0]] * 4.0, np.array(y))


def test_fit_temperature_minimises_the_exact_nll():
    rng = np.random.default_rng(4)
    logits = rng.normal(0, 3, (300, 4))
    y = (logits / 2 + rng.gumbel(size=logits.shape)).argmax(1)
    t = fit_temperature(logits, y)
    best = nll(softmax(logits, t), y)
    assert all(nll(softmax(logits, t * f), y) > best for f in (0.99, 1.01))


def test_demo_recovers_its_overconfidence_factor(capsys):
    demo = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "synthetic_demo.py"))
    assert demo["T"] == pytest.approx(demo["OVERCONFIDENCE"], rel=0.2)
    assert 0.5 < demo["correct"].mean() < 0.95

"""ConfidenceAbstainer: the MSP score, its threshold and the inputs it must reject."""
import re
from pathlib import Path

import numpy as np
import pytest

from abstainkit import ConfidenceAbstainer, MahalanobisAbstainer, fit_temperature, softmax, threshold_for_coverage

BAD = [np.nan, np.inf, -np.inf]


@pytest.fixture
def logits():
    return np.random.default_rng(0).normal(size=(200, 4)) * 3


@pytest.fixture
def ready(logits):
    ab = ConfidenceAbstainer(temperature=1.7)
    ab.set_threshold(ab.score(logits))
    return ab


# ---- same result as the manual recipe
@pytest.mark.parametrize("temperature", [0.3, 1.0, 1.7, 50.0])
@pytest.mark.parametrize("coverage", [0.5, 0.95, 1.0])
def test_matches_the_manual_recipe(logits, temperature, coverage):
    val, test = logits[:100], logits[100:]
    val_msp, test_msp = softmax(val, temperature).max(axis=1), softmax(test, temperature).max(axis=1)
    threshold = threshold_for_coverage(val_msp, coverage)
    ab = ConfidenceAbstainer(temperature)
    np.testing.assert_array_equal(ab.score(val), val_msp)
    assert ab.set_threshold(ab.score(val), coverage) == threshold == ab.threshold
    np.testing.assert_array_equal(ab.abstain(test), test_msp < threshold)


def test_temperature_from_fit_temperature_is_accepted(logits):
    y = np.random.default_rng(1).integers(0, 4, size=200)
    y[:150] = logits[:150].argmax(axis=1)
    T = fit_temperature(logits, y)
    assert ConfidenceAbstainer(T).temperature == T


def test_float32_logits_give_the_same_scores_as_their_float64_copy(ready, logits):
    single = logits.astype(np.float32)
    np.testing.assert_array_equal(ready.score(single), ready.score(single.astype(np.float64)))


def test_inputs_are_not_modified(ready, logits):
    before = logits.copy()
    scores = ready.score(logits)
    copy = scores.copy()
    ready.set_threshold(scores)
    ready.abstain(logits)
    np.testing.assert_array_equal(logits, before)
    np.testing.assert_array_equal(scores, copy)


# ---- ties and boundaries
def test_score_equal_to_the_threshold_is_accepted(logits):
    ab = ConfidenceAbstainer()
    s = ab.score(logits[:1])[0]
    for threshold, abstains in ((s, False), (np.nextafter(s, 1), True), (np.nextafter(s, 0), False)):
        ab.threshold = threshold
        assert ab.abstain(logits[:1]).tolist() == [abstains]


def test_ties_at_the_threshold_are_all_kept():
    ab = ConfidenceAbstainer()
    scores = np.array([0.4, 0.6, 0.6, 0.6, 0.9])
    assert ab.set_threshold(scores, coverage=0.4) == 0.6              # two of five requested, four kept
    assert ab.below_threshold(scores).tolist() == [True, False, False, False, False]


def test_equal_logits_score_one_over_the_number_of_classes():
    ab = ConfidenceAbstainer(temperature=0.5)
    np.testing.assert_allclose(ab.score(np.full((3, 5), 7.0)), 0.2, rtol=1e-15)


def test_constant_scores_accept_everything():
    ab = ConfidenceAbstainer()
    zeros = np.zeros((10, 4))
    ab.set_threshold(ab.score(zeros), coverage=0.5)
    assert ab.threshold == 0.25 and not ab.abstain(zeros).any()


def test_saturated_scores_tie_at_one():
    ab = ConfidenceAbstainer()
    saturated = np.array([[1e308, -1e308], [800.0, 0.0], [40.0, 0.0]])
    assert ab.score(saturated).tolist() == [1.0, 1.0, 1.0]
    assert ab.set_threshold(ab.score(saturated)) == 1.0
    assert ab.abstain([[800.0, 0.0], [5.0, 0.0]]).tolist() == [False, True]


# ---- coverage
@pytest.mark.parametrize("n", [1, 2, 19, 20, 21, 200])
@pytest.mark.parametrize("coverage", [1e-9, 0.05, 0.5, 0.9, 0.95, np.nextafter(1, 0), 1.0])
def test_requested_coverage_is_kept_on_the_validation_sample(logits, n, coverage):
    ab = ConfidenceAbstainer()
    ab.set_threshold(ab.score(logits[:n]), coverage)
    kept = (~ab.abstain(logits[:n])).sum()
    assert kept / n >= coverage and (kept - 1) / n < coverage         # enough, and no more than needed without ties


def test_default_coverage_is_95_percent(logits):
    ab = ConfidenceAbstainer()
    assert ab.set_threshold(ab.score(logits)) == threshold_for_coverage(ab.score(logits), 0.95)


@pytest.mark.parametrize("coverage", [0.0, -0.1, np.nextafter(1, 2), 95, *BAD])
def test_invalid_coverage_is_rejected_and_keeps_the_old_threshold(ready, logits, coverage):
    before = ready.threshold
    with pytest.raises(ValueError, match="coverage"):
        ready.set_threshold(ready.score(logits), coverage)
    assert ready.threshold == before


# ---- NaN, infinity and shapes
@pytest.mark.parametrize("bad", BAD)
def test_non_finite_inputs_are_rejected(ready, logits, bad):
    broken = logits.copy()
    broken[3, 1] = bad
    for call in (ready.score, ready.abstain):
        with pytest.raises(ValueError, match="finite"):
            call(broken)
    for call in (ready.set_threshold, ready.below_threshold):
        with pytest.raises(ValueError, match="finite"):
            call([0.5, bad])


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((2, 3, 4)), 1.0])
def test_logits_must_be_two_dimensional(ready, bad):
    with pytest.raises(ValueError, match="dimension"):
        ready.abstain(bad)


@pytest.mark.parametrize("columns", [0, 1])
def test_fewer_than_two_classes_are_rejected(ready, columns):
    """The softmax of one column is always 1, so every input would be accepted."""
    with pytest.raises(ValueError, match="two columns"):
        ready.abstain(np.full((2, columns), -9.0))


def test_empty_validation_scores_are_rejected_but_an_empty_batch_is_fine(ready):
    with pytest.raises(ValueError, match="empty"):
        ready.set_threshold([])
    assert ready.abstain(np.zeros((0, 4))).shape == (0,)


# ---- temperature
@pytest.mark.parametrize("bad", [0.0, -1.0, *BAD])
def test_invalid_temperature_is_rejected(bad):
    with pytest.raises(ValueError, match="temperature"):
        ConfidenceAbstainer(temperature=bad)


def test_temperature_cannot_change_under_an_existing_threshold(ready):
    with pytest.raises(AttributeError):
        ready.temperature = 2.0


# ---- threshold
def test_missing_threshold_is_an_error_not_acceptance(logits):
    ab = ConfidenceAbstainer()
    for call, argument in ((ab.abstain, logits), (ab.below_threshold, [0.5])):
        with pytest.raises(RuntimeError, match="threshold"):
            call(argument)


INVALID_THRESHOLDS = [-46.4, -1e-9, 1.01, 95, *BAD, [0.5], np.array([0.5, 0.9])]


@pytest.mark.parametrize("bad", INVALID_THRESHOLDS)
def test_threshold_must_be_a_probability(bad):
    with pytest.raises(ValueError, match="threshold"):
        ConfidenceAbstainer(threshold=bad)


@pytest.mark.parametrize("bad", INVALID_THRESHOLDS)
def test_assigning_an_invalid_threshold_is_rejected_and_keeps_the_old_one(ready, logits, bad):
    """With a Mahalanobis threshold such as -46.4, every input would be accepted without an error."""
    before, flags = ready.threshold, ready.abstain(logits)
    assert flags.any()
    with pytest.raises(ValueError, match="threshold"):
        ready.threshold = bad
    assert ready.threshold == before
    np.testing.assert_array_equal(ready.abstain(logits), flags)


def test_assigned_threshold_is_copied_and_none_unsets_it(ready, logits):
    value = np.array(0.6)
    ready.threshold = value
    value[...] = -46.4
    assert ready.threshold == 0.6
    ready.threshold = None
    with pytest.raises(RuntimeError, match="threshold"):
        ready.abstain(logits)


@pytest.mark.parametrize("threshold", [0, 0.0, 0.9, 1, np.float32(0.5)])
def test_stored_threshold_can_be_passed_to_the_constructor(threshold):
    assert ConfidenceAbstainer(threshold=threshold).threshold == threshold


@pytest.mark.parametrize("scores", [[-46.4, -3.0], [0.5, 1.01], [12.0]])
def test_scores_of_another_kind_are_rejected(ready, scores):
    """Mahalanobis scores and raw logits are not probabilities."""
    for call in (ready.set_threshold, ready.below_threshold):
        with pytest.raises(ValueError, match="between 0 and 1"):
            call(scores)


def test_float32_rounding_above_one_counts_as_one():
    ab = ConfidenceAbstainer()
    assert ab.set_threshold([np.float32(1 + 1e-7)]) == 1.0
    assert not ab.below_threshold(1.0)


# ---- documented limitation
def test_confident_far_away_input_is_accepted_and_needs_the_distance():
    """MSP is not an out-of-distribution detector: with linear logits, confidence grows with the distance."""
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [4, 0], [0, 4]])
    y = np.repeat([0, 1, 2], 200)
    train, val = (centres[y] + rng.normal(size=(600, 2)) for _ in range(2))

    def head(x):
        return x @ centres.T - (centres ** 2).sum(axis=1) / 2

    confidence = ConfidenceAbstainer()
    confidence.set_threshold(confidence.score(head(val)))
    distance = MahalanobisAbstainer().fit(train, y)
    distance.set_threshold(distance.score(val))
    new = np.array([[0.2, -0.1], [2.0, 0.0], [40.0, 0.0]])             # typical, between two classes, far away
    assert confidence.abstain(head(new)).tolist() == [False, True, False]
    assert distance.abstain(new).tolist() == [False, False, True]
    assert confidence.score(head(new))[2] == 1.0


def test_readme_quickstart_prints_what_it_says(capsys):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf8")
    quickstart = readme.split("## Quickstart")[1].split("\n## ")[0]
    blocks = re.findall(r"```python\n(.*?)```", quickstart, re.S)
    names = {}
    for code in blocks:
        exec(code, names)
    expected = re.findall(r"^print\(.*# (\[.*\])$", quickstart, re.M)
    assert len(blocks) == 2 and len(expected) == 3
    assert capsys.readouterr().out.splitlines() == expected

import numpy as np
import pytest

from abstainkit import (CalibratedAbstainer, MahalanobisAbstainer, abstention_report, auroc, brier, ece,
                        fit_temperature, fpr_at_coverage, nll, softmax, threshold_for_coverage)


def make_logits(n=4000, k=5, scale=3.0, true_t=2.0, seed=0):
    """Logits whose true calibrated softmax uses temperature ``true_t``; labels are sampled from it."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, scale, size=(n, k))
    probs = softmax(base, 1.0)
    y = np.array([rng.choice(k, p=p) for p in probs])
    return base * true_t, y  # over-confident by factor true_t


def test_fit_temperature_recovers_scale():
    logits, y = make_logits(true_t=2.0)
    t = fit_temperature(logits, y)
    assert t == pytest.approx(2.0, rel=0.1)


def test_temperature_scaling_improves_nll_and_ece():
    logits, y = make_logits(true_t=2.5, seed=1)
    t = fit_temperature(logits, y)
    before, after = softmax(logits, 1.0), softmax(logits, t)
    assert nll(after, y) < nll(before, y)
    assert ece(after, y) < ece(before, y)
    assert brier(after, y) <= brier(before, y)


def test_softmax_rows_sum_to_one_and_stable():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert p.sum() == pytest.approx(1.0)
    assert np.isfinite(p).all()


def test_ece_zero_for_perfect_confidence_and_accuracy():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert ece(probs, np.array([0, 1, 2, 0])) == pytest.approx(0.0)


def test_auroc_matches_known_values():
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5  # all ties
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    assert auroc(a, b) == pytest.approx(0.5, abs=0.06)


def make_features(n_per=300, k=4, d=16, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 4, size=(k, d))
    x = np.concatenate([centres[c] + rng.normal(0, 1, size=(n_per, d)) for c in range(k)])
    y = np.repeat(np.arange(k), n_per)
    return x, y, centres


def test_mahalanobis_matches_reference_formula():
    x, y, _ = make_features()
    m = MahalanobisAbstainer().fit(x, y)
    probe = np.random.default_rng(1).normal(0, 3, size=(50, x.shape[1]))
    ref = -np.min([[(f - mu) @ m.P @ (f - mu) for mu in m.mu] for f in probe], axis=1)
    np.testing.assert_allclose(m.score(probe), ref, rtol=1e-9)


def test_ood_is_separated_and_threshold_gives_requested_coverage():
    x, y, centres = make_features(seed=2)
    m = MahalanobisAbstainer().fit(x[::2], y[::2])
    val_in, val_y = x[1::2], y[1::2]
    s_in = m.score(val_in)
    thr = m.set_threshold(s_in, coverage=0.95)
    assert (s_in >= thr).mean() == pytest.approx(0.95, abs=0.01)
    ood = np.random.default_rng(3).normal(0, 9, size=(400, x.shape[1]))
    s_out = m.score(ood)
    assert auroc(s_in, s_out) > 0.99
    assert m.abstain(ood).mean() > 0.95
    fpr, thr2 = fpr_at_coverage(s_in, s_out, 0.95)
    assert thr2 == pytest.approx(thr) and fpr < 0.05
    assert threshold_for_coverage(s_in, 0.95) == pytest.approx(thr)
    rep = abstention_report(s_in, np.ones(len(s_in), bool), s_out, thr)
    assert rep["id_coverage"] == pytest.approx(0.95, abs=0.01)


def test_save_and_load_roundtrip(tmp_path):
    x, y, _ = make_features()
    m = MahalanobisAbstainer().fit(x, y)
    m.set_threshold(m.score(x), 0.9)
    path = tmp_path / "stats.npz"
    m.save(path)
    loaded = MahalanobisAbstainer.load(path)
    np.testing.assert_allclose(loaded.mu, m.mu)
    np.testing.assert_allclose(loaded.P, m.P)
    assert loaded.threshold == pytest.approx(m.threshold)


def test_load_accepts_mu_and_P_only_files(tmp_path):
    """Layout used by the Object-Recognition releases: keys 'mu' and 'P', threshold kept in a config file."""
    x, y, _ = make_features()
    m = MahalanobisAbstainer().fit(x, y)
    np.savez(tmp_path / "ood_stats.npz", mu=m.mu.astype(np.float32), P=m.P.astype(np.float32))
    loaded = MahalanobisAbstainer.load(tmp_path / "ood_stats.npz", threshold=-123.0)
    assert loaded.threshold == -123.0
    assert loaded.score(x[:5]).shape == (5,)


def test_fit_rejects_bad_labels():
    with pytest.raises(ValueError):
        MahalanobisAbstainer().fit(np.zeros((4, 2)), np.array([0, 2, 2, 0]))


def test_abstain_requires_threshold_and_fit():
    with pytest.raises(RuntimeError):
        MahalanobisAbstainer().score(np.zeros((1, 2)))
    x, y, _ = make_features()
    with pytest.raises(RuntimeError):
        MahalanobisAbstainer().fit(x, y).abstain(x[:2])


def test_calibrated_abstainer_output():
    x, y, centres = make_features()
    m = MahalanobisAbstainer().fit(x, y)
    m.set_threshold(m.score(x), 0.95)
    logits = np.eye(4)[y[:6]] * 5.0
    out = CalibratedAbstainer(m, temperature=1.0, class_names=list("abcd"))(logits, x[:6])
    assert out[0]["class"] == "a" and out[0]["abstain"] in (True, False)
    far = CalibratedAbstainer(m)(logits[:1], np.full((1, x.shape[1]), 100.0))
    assert far[0]["abstain"] is True

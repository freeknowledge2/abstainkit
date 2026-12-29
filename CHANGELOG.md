# Changelog

## 0.3.0 (2026-12-29)

### Added

- `ConfidenceAbstainer`: abstains when the maximum softmax probability (MSP) is below a threshold chosen on validation
  data. It needs only logits and has the same methods as `MahalanobisAbstainer` (`score`, `set_threshold`, `abstain`,
  `below_threshold`). Results match the recipe with `softmax` and `threshold_for_coverage` from the 0.2.4 README.

### Documentation

- The quickstart starts with MSP, shows an unfamiliar input that MSP accepts and adds the Mahalanobis score for it.
- A new section explains why MSP does not detect unfamiliar inputs in general.
- A notebook shows abstainkit with a PyTorch model. Results whose scripts are not published were removed.

Existing functions and classes are unchanged.

## 0.2.4 (2026-12-22)

Documentation only. The library code is the same as in 0.2.3.

- The README states that the `abstain` flag of `CalibratedAbstainer` depends only on the Mahalanobis distance, and shows
  how to abstain on low confidence with `threshold_for_coverage`.
- The README compares the Mahalanobis score with the maximum softmax probability (MSP), including the cases where MSP is
  better, and reports how often temperature scaling lowered the NLL.
- `examples/digits_msp_vs_mahalanobis.py` reproduces the digit results. It needs scikit-learn.

## 0.2.3 (2026-12-22)

The code, tests and documentation changes in this release were prepared with AI assistance.

### Fixed

- `abstention_report` raises `ValueError` instead of `TypeError` when the threshold is `None`.
- `reliability_bins` and `ece` raise `ValueError` instead of `TypeError` when `n_bins` is not an integer, such as `10.0`.
- `fit_temperature` no longer issues false warnings when logits are near the floating-point limit (about 1e308). A single
  row of such logits was enough. Fitted temperatures are unchanged. When the true logit equals the row mean on average,
  the warning can change from the one about `log_range` to the correct one about a missing minimiser.

## 0.2.2 (2026-12-21)

### Fixed

- `MahalanobisAbstainer.fit` warns reliably when `eps` is too small for the scale of the features. The limit was below
  the rounding error of the eigenvalues, so the warning could be missing while far outliers were accepted. It now also
  appears in borderline cases whose scores are still usable. Scores and the precision matrix are unchanged.
- `fit_temperature` no longer returns a huge or infinite temperature for a very wide `log_range`, such as `(-4, 200)`.
  A range whose limits are not positive finite temperatures raises `ValueError`. Results for the default range are
  unchanged.
- `MahalanobisAbstainer(mu, precision)` copies both arrays. Changing them afterwards used to change the scores and
  bypass the check of the precision matrix.
- `MahalanobisAbstainer.load` accepts the path given to `save` when it has no `.npz` suffix. NumPy adds the suffix on
  saving, so `load("stats")` did not find `stats.npz`. A file with the exact name still comes first.
- The README example no longer replaces the saved threshold with the one of another model, and its links point to the
  current version.

## 0.2.1 (2026-12-20)

### Changed

- `MahalanobisAbstainer.score` uses BLAS for long feature vectors (matrix product instead of a three-operand
  `einsum`). In tests with well-conditioned covariance, scores matched 0.2.0 within a relative tolerance of 1e-12.
  Speed depends on the feature count and BLAS implementation. Short vectors can be slower.

## 0.2.0 (2026-12-20)

### Incompatible changes

- `CalibratedAbstainer` raises `RuntimeError` when the abstainer has no threshold. 0.1.0 accepted every sample.
- `MahalanobisAbstainer.fit` resets `threshold` to `None`. Call `set_threshold` again after refitting.
- `threshold_for_coverage` and `set_threshold` return one of the given scores and keep at least the requested share of
  them. 0.1.0 used an interpolated quantile, which kept 9 of 10 scores at 95%. Thresholds stored in `.npz` files still load.
- `nll` no longer adds `1e-12` to the probabilities. It is infinite when a true label has probability 0.
- Invalid input raises `ValueError`. 0.1.0 dropped extra logit or feature rows and accepted NaN scores.
- `abstention_report` takes Boolean or 0/1 correctness indicators only.
- A precision matrix must be symmetric without negative eigenvalues.

### Added

- `MahalanobisAbstainer.below_threshold(scores)`: the decision rule on scores that are already computed.
- `RuntimeWarning` from `fit_temperature` when the labels do not determine a temperature or the search stops at a limit of
  `log_range`, and from `MahalanobisAbstainer.fit` when `eps` is too small for the scale of the features.

### Fixed

- Logits near the floating-point limit no longer overflow in `softmax` and `fit_temperature`.
- `softmax` recovers the scaled difference when subtracting opposite extremes overflows.
- The Mahalanobis scorer rejects empty feature spaces, checks negative eigenvalues against floating-point precision and reports negative squared distances.
- `brier` no longer allocates a square identity matrix for the class labels.
- The example fits a temperature to a validation set with errors. The old one had none, so no temperature was optimal.

The statistics and scores for the two Object-Recognition releases are unchanged.

## 0.1.0 (2026-12-19)

First release: temperature scaling, calibration metrics, Mahalanobis abstention and out-of-distribution metrics.

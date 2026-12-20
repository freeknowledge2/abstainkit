# abstainkit

[![PyPI version](https://img.shields.io/pypi/v/abstainkit.svg?label=PyPI)](https://pypi.org/project/abstainkit/)
[![tests](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml/badge.svg)](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**abstainkit** is a NumPy library for calibrating classifier probabilities and flagging unfamiliar inputs. It works with logits and feature vectors from a trained model.

## Install

```bash
python -m pip install abstainkit
```

[View on PyPI](https://pypi.org/project/abstainkit/) · Python 3.10+ · NumPy 1.22+

## Give your classifier an error budget (experimental)

**Status: experimental.** The interface may change.

Instead of picking a threshold, say how many wrong answers you accept. `Guard` either certifies that budget on your data or
refuses and tells you why. Every input then gets one of three replies: a class, "unsure between two classes", or "unknown".
(Not in the 0.2.0 release on PyPI.)

```python
from abstainkit import Guard

guard = Guard(max_error=0.05, confidence=0.95)
guard.fit(train_features, train_labels, tune_logits, tune_features, tune_labels)
print(guard.certify(logits, features, labels))        # fresh data: CERTIFIED or REFUSED
for answer in guard(new_logits, new_features):
    print(answer)                                     # "3", "unsure: 3 or 7", "unknown"
```

Use three separate data sets: training (class statistics), tuning (temperature, novelty threshold, candidate thresholds)
and certification. A complete example on synthetic data is in [`examples/certified_demo.py`](examples/certified_demo.py).

**What the certificate says.** With the given confidence over the draw of the certification set, the share of wrong answers
among the answered inputs, for inputs drawn like that set, is at most `max_error`. The threshold is chosen with the
Learn-then-Test method ([Angelopoulos et al.](https://arxiv.org/abs/2110.01052)) and exact binomial p-values. Even with no
error at all, a 5% budget needs 59 answered certification samples, 1% needs 299 and 0.1% needs 2,995.

**What it does not say.**
- Nothing about data that differ from the certification data. After a change of camera, population or preprocessing,
  certify again on fresh labelled data.
- Nothing about single classes or groups. The error is an average, and some classes can be much worse.
- "unknown" flags inputs far from training data; effectiveness measured on listed sets (below). It can miss unfamiliar
  inputs that resemble the training classes, and it is not certified to detect anything.
- One certificate per certification set. Retrying on the same data until it passes would void the promise.

**Listed sets.** One nine-class ConvNeXt-Tiny on CIFAR-10 images, 200 random splits, nominal false-flag rate 5%:

| Set | Images | Flagged |
|---|---|---|
| CIFAR-10 frogs (class absent from the model) | 1,000 | 94.8% |
| Caltech-101, 19 categories absent from the model | 1,400 | 99.8% |
| Caltech-101, categories the model knows (should not be flagged) | 1,528 | 8.4% |

The methods are established; MAPIE offers risk-controlled abstention too. `Guard` differs in giving a reason for each
refusal to answer and in needing only NumPy.

## What it does

- **Temperature scaling** (`fit_temperature`): one scalar that minimises the NLL on validation logits. This usually reduces over- or under-confidence; it does not guarantee calibrated probabilities. Includes `ece`, `nll`, `brier` and `reliability_bins`.
- **Mahalanobis abstention** (`MahalanobisAbstainer`): class means and a tied covariance on penultimate-layer features. Samples whose score is below the threshold are flagged as unknown. The threshold keeps at least a chosen share (for example 95%) of the **validation** samples.

It is extracted from the deployed pipeline of [Object-Recognition](https://github.com/freeknowledge2/Object-Recognition) (ConvNeXt-Tiny on STL-10). It does not depend on PyTorch, TensorFlow or SciPy.

[Live demo of the original pipeline](https://huggingface.co/spaces/jd73ydjia/stl10-object-recognition)

## Use

```python
import numpy as np
from abstainkit import MahalanobisAbstainer, CalibratedAbstainer, fit_temperature, auroc

# 1. Temperature, fitted on VALIDATION logits (n_val x n_classes) and labels
T = fit_temperature(val_logits, val_labels)

# 2. Mahalanobis statistics on TRAIN features (n_train x d), labels 0..K-1
ab = MahalanobisAbstainer().fit(train_features, train_labels)

# 3. Threshold on VALIDATION in-distribution scores: keep at least 95% of them
ab.set_threshold(ab.score(val_features), coverage=0.95)

# 4. Predict. From 0.2.0 on, this raises RuntimeError if step 3 was skipped
predict = CalibratedAbstainer(ab, temperature=T, class_names=class_names)
for r in predict(test_logits, test_features):
    print(r["class"], r["probability"], r["ood_score"], r["abstain"])

# Optional: save and reload the statistics
ab.save("ood_stats.npz")                       # keys: mu, P (and threshold)
ab = MahalanobisAbstainer.load("ood_stats.npz", threshold=-3800.27)
```

With PyTorch, take the features from the layer before the final linear head and convert with `.detach().cpu().numpy()`.

A complete runnable example on synthetic data is in [`examples/synthetic_demo.py`](https://github.com/freeknowledge2/abstainkit/blob/v0.2.0/examples/synthetic_demo.py).

## API

| Function / class | Purpose |
|---|---|
| `softmax(logits, T)` | Stable softmax of `logits / T` |
| `fit_temperature(logits, y)` | Temperature that minimises NLL (golden-section search on `log T`) |
| `ece`, `nll`, `brier`, `reliability_bins` | Calibration metrics. `nll` is `inf` for a true label with probability 0. Probability metrics tolerate one float32 rounding step above 1 and map that overshoot to 1. `brier` sums over classes (0 to 2). `ece` uses bins `(lo, hi]` |
| `MahalanobisAbstainer` | `fit`, `score`, `set_threshold`, `abstain`, `below_threshold`, `save`, `load` |
| `CalibratedAbstainer` | Returns `class`, `probability`, `ood_score`, `abstain`, `probs` per sample |
| `auroc`, `threshold_for_coverage`, `fpr_at_coverage`, `abstention_report` | Out-of-distribution and selective-prediction metrics |

The score is `-min_c (f - mu_c)^T P (f - mu_c)`, the negative squared Mahalanobis distance to the nearest class mean: higher means more in-distribution. A sample is flagged when `score < threshold`; a score equal to the threshold is accepted. `P` is the pseudo-inverse of the tied covariance, regularised with `eps * I` (`1e-6` by default). The `.npz` layout (`mu`, `P`) is the same one used by the Object-Recognition releases, so those statistics can be loaded directly.

`threshold_for_coverage(scores, c)` returns the largest of the given scores that at least a share `c` of them reaches. That holds for the sample you pass in. For independent validation and future scores from the same continuous distribution, with `n` validation samples, the expected coverage is `ceil(c*n)/(n+1)`: 90.5% for `c = 0.95` and `n = 20`, 94.1% for `n = 100`. Single validation sets scatter around that value. Ties can change the expectation. For example, constant scores give 100% coverage.

Invalid input raises `ValueError`: NaN or infinity, mismatched batch sizes or feature dimensions, wrong label or class-name counts, non-positive temperatures, and a precision matrix that is not symmetric or has negative eigenvalues.

Two functions issue a `RuntimeWarning` when a result should not be used as it is:

- `fit_temperature`: the labels do not determine a temperature, or the search stopped at a limit of `log_range`.
- `MahalanobisAbstainer.fit`: `eps` is too small for the scale of the features. The score then ignores directions without training variation, and outliers along them are accepted.

**Upgrading from 0.1.0?** Set the threshold after every fit. Calling the predictor without a threshold now raises `RuntimeError`. See the [changelog](https://github.com/freeknowledge2/abstainkit/blob/v0.2.0/CHANGELOG.md) for all incompatible changes.

## Reference results

In [Object-Recognition v2](https://github.com/freeknowledge2/Object-Recognition/blob/6910280fdf85b1e7cd343073bfc45c72d0d31f6a/reports/final_test_v2_convnext_t160_oi_v2_s42.json), the Mahalanobis score achieved an AUROC of 0.99936 on 8,000 STL-10 test images and 1,400 images from unrelated Caltech-101 categories. AUROC measures ranking across thresholds. The deployed classifier chose a single operating threshold with the older interpolated quantile. Check coverage and OOD acceptance on your own held-out data with `abstention_report`.

## Limits

- Fit statistics on **training** features and choose the temperature and threshold on **validation** data. Reusing the same data makes the results look better than they are.
- A single temperature can reduce overall overconfidence. Errors can still vary by class or input, and estimates from small validation sets can make calibration worse.
- Mahalanobis scoring assumes roughly class-conditional Gaussian features and a good feature extractor. It can fail on near-OOD data that shares features with the training classes.
- No input pre-processing or multi-layer ensembling (as in Lee et al., 2018) is included.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## References

- C. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- K. Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*, NeurIPS 2018.

## License

MIT. Model weights of Object-Recognition are licensed separately (CC BY-NC 4.0).

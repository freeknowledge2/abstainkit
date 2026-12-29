# abstainkit

[![PyPI version](https://img.shields.io/badge/PyPI-v0.3.0-orange.svg)](https://pypi.org/project/abstainkit/)
[![tests](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml/badge.svg)](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Let your classifier say "I don't know", with NumPy as the only dependency.**

abstainkit calibrates classifier probabilities and flags inputs the classifier is unsure about or has not seen before. It works with the logits and feature vectors of a model you have already trained, in any framework.

- **Small:** temperature scaling, abstention by confidence or by distance, and the metrics to check them. No PyTorch, TensorFlow or SciPy.
- **Explicit:** the threshold comes from your validation data, and invalid input raises an error.
- **Measured:** [where the maximum softmax probability does better](#msp-or-mahalanobis) is shown too.

If you work in PyTorch and want many detectors, losses and benchmark datasets, look at [pytorch-ood](https://github.com/kkirchheim/pytorch-ood).

## Install

```bash
python -m pip install abstainkit
```

[View on PyPI](https://pypi.org/project/abstainkit/) · Python 3.10+ · NumPy 1.22+

## Quickstart

Copy, paste, run. The data is synthetic, so nothing is downloaded.

```python
import numpy as np
from abstainkit import ConfidenceAbstainer, fit_temperature

rng = np.random.default_rng(0)
centres = np.array([[0, 0], [4, 0], [0, 4]])  # three classes in a 2-D feature space
labels = np.repeat([0, 1, 2], 200)
val = centres[labels] + rng.normal(size=(600, 2))

def head(x):  # stands in for the last layer of your model
    return x @ centres.T - (centres ** 2).sum(axis=1) / 2

confidence = ConfidenceAbstainer(temperature=fit_temperature(head(val), labels))
confidence.set_threshold(confidence.score(head(val)), coverage=0.95)

new = np.array([[0.2, -0.1], [2.0, 0.0], [40.0, 0.0]])  # typical, between two classes, far away
print(confidence.abstain(head(new)))  # [False  True False]
```

The last input is far from all training data, yet the classifier is certain about it, so it is accepted. **Confidence alone does not detect unfamiliar inputs** ([why](#what-confidence-cannot-detect)). Here the distance to the training features catches it:

```python
from abstainkit import MahalanobisAbstainer

train = centres[labels] + rng.normal(size=(600, 2))
distance = MahalanobisAbstainer().fit(train, labels)
distance.set_threshold(distance.score(val), coverage=0.95)

print(distance.abstain(new))                                      # [False False  True]
print(confidence.abstain(head(new)) | distance.abstain(new))      # [False  True  True]
```

With a PyTorch model: [notebook](https://github.com/freeknowledge2/abstainkit/blob/main/examples/pytorch_digits.ipynb) · [open in Colab](https://colab.research.google.com/github/freeknowledge2/abstainkit/blob/main/examples/pytorch_digits.ipynb)

## What it does

- **Temperature scaling** (`fit_temperature`): one scalar that minimises the NLL on validation logits. This can reduce over- or under-confidence; it does not guarantee calibrated probabilities. Includes `ece`, `nll`, `brier` and `reliability_bins`.
- **Confidence abstention** (`ConfidenceAbstainer`): flags samples whose maximum softmax probability (MSP) is below the threshold. It needs only logits.
- **Mahalanobis abstention** (`MahalanobisAbstainer`): class means and a tied covariance on penultimate-layer features. Samples whose score is below the threshold are flagged as unknown. Either threshold keeps at least a chosen share (for example 95%) of the **validation** samples.

It is extracted from the deployed pipeline of [Object-Recognition](https://github.com/freeknowledge2/Object-Recognition) (ConvNeXt-Tiny on STL-10). It does not depend on PyTorch, TensorFlow or SciPy.

[Live demo of the original pipeline](https://huggingface.co/spaces/jd73ydjia/stl10-object-recognition)

## Use

The arrays (`train_features`, `val_logits` and so on) come from your own model.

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
ab = MahalanobisAbstainer.load("ood_stats.npz")
```

`load(path, threshold=...)` replaces the stored threshold. Use it for files without one, such as the Object-Recognition statistics. A threshold is only valid for the statistics and validation scores it was chosen with.

With PyTorch, take the features from the layer before the final linear head and convert with `.detach().cpu().numpy()`.

A complete runnable example on synthetic data is in [`examples/synthetic_demo.py`](https://github.com/freeknowledge2/abstainkit/blob/v0.3.0/examples/synthetic_demo.py).

### Abstaining on low confidence

**The `abstain` flag of `CalibratedAbstainer` depends only on the Mahalanobis distance, not on the probability.** An input halfway between two classes, with probability 0.5, can still be accepted. To abstain on likely errors, use `ConfidenceAbstainer`, alone or combined with the distance:

```python
from abstainkit import ConfidenceAbstainer

confidence = ConfidenceAbstainer(temperature=T)
confidence.set_threshold(confidence.score(val_logits), coverage=0.95)

abstain = confidence.abstain(test_logits)               # confidence only
abstain = abstain | ab.abstain(test_features)           # optional: also flag distant inputs
```

To reuse it later, store the two numbers and pass them back: `ConfidenceAbstainer(temperature, threshold)`. A threshold is only valid for the temperature it was chosen with, so `temperature` cannot be changed afterwards.

Each threshold keeps at least 95% of the validation samples. Together they can keep fewer, but at least 90%.

## API

| Function / class | Purpose |
|---|---|
| `softmax(logits, T)` | Stable softmax of `logits / T` |
| `fit_temperature(logits, y)` | Temperature that minimises NLL (golden-section search on `log T`) |
| `ece`, `nll`, `brier`, `reliability_bins` | Calibration metrics. `nll` is `inf` for a true label with probability 0. Probability metrics tolerate one float32 rounding step above 1 and map that overshoot to 1. `brier` sums over classes (0 to 2). `ece` uses bins `(lo, hi]` |
| `ConfidenceAbstainer(T, threshold)` | MSP score from logits: `score`, `set_threshold`, `abstain`, `below_threshold` |
| `MahalanobisAbstainer` | `fit`, `score`, `set_threshold`, `abstain`, `below_threshold`, `save`, `load` |
| `CalibratedAbstainer` | Returns `class`, `probability`, `ood_score`, `abstain`, `probs` per sample. `abstain` depends on `ood_score` only |
| `auroc`, `threshold_for_coverage`, `fpr_at_coverage`, `abstention_report` | Out-of-distribution and selective-prediction metrics |

The Mahalanobis score is `-min_c (f - mu_c)^T P (f - mu_c)`, the negative squared Mahalanobis distance to the nearest class mean: higher means more in-distribution. With both abstainers, a sample is flagged when `score < threshold`; a score equal to the threshold is accepted. `P` is the pseudo-inverse of the tied covariance, regularised with `eps * I` (`1e-6` by default). The `.npz` layout (`mu`, `P`) is the same one used by the Object-Recognition releases, so those statistics can be loaded directly.

`threshold_for_coverage(scores, c)` returns the largest of the given scores that at least a share `c` of them reaches. That holds for the sample you pass in. For independent validation and future scores from the same continuous distribution, with `n` validation samples, the expected coverage is `ceil(c*n)/(n+1)`: 90.5% for `c = 0.95` and `n = 20`, 94.1% for `n = 100`. Single validation sets scatter around that value. Ties can change the expectation. For example, constant scores give 100% coverage.

Invalid input raises `ValueError`: NaN or infinity, mismatched batch sizes or feature dimensions, wrong label or class-name counts, non-positive temperatures, confidence scores or thresholds outside 0 to 1, logits with a single column in `ConfidenceAbstainer`, and a precision matrix that is not symmetric or has negative eigenvalues.

Two functions issue a `RuntimeWarning` when a result should not be used as it is:

- `fit_temperature`: the labels do not determine a temperature, or the search stopped at a limit of `log_range`.
- `MahalanobisAbstainer.fit`: `eps` is too small for the scale of the features. The score may then ignore directions without training variation, and outliers along them can be accepted.

**Upgrading from 0.1.0?** Set the threshold after every fit. Calling the predictor without a threshold now raises `RuntimeError`. See the [changelog](https://github.com/freeknowledge2/abstainkit/blob/v0.3.0/CHANGELOG.md) for all incompatible changes.

## Reference results

In [Object-Recognition v2](https://github.com/freeknowledge2/Object-Recognition/blob/6910280fdf85b1e7cd343073bfc45c72d0d31f6a/reports/final_test_v2_convnext_t160_oi_v2_s42.json), the Mahalanobis score achieved an AUROC of 0.99936 on 8,000 STL-10 test images and 1,400 images from unrelated Caltech-101 categories. MSP reached 0.983 on the same images. On 300 synthetic images (noise and plain colours) the order was reversed: 0.984 for Mahalanobis and 0.9995 for MSP. AUROC measures ranking across thresholds. The deployed classifier chose a single operating threshold with the older interpolated quantile. Check coverage and OOD acceptance on your own held-out data with `abstention_report`.

### MSP or Mahalanobis

Which score is better depends on what you want to catch. Lower is better in every row:

| Measure | Data | MSP | Mahalanobis |
|---|---|---:|---:|
| Errors among the 90% accepted | Optdigits and Pendigits, 6 models | **0.3–7.0%** | 2.4–9.3% |
| Unknown images accepted at 95% coverage | Caltech-101, unrelated categories | 4.3% | **0.07%** |

- **Digits:** MSP gave fewer errors in all 30 comparisons (2 datasets, 3 classifiers, 5 splits). They share test sets, so they are not 30 independent results. The distance used raw input features, not network features. Script: [`examples/digits_msp_vs_mahalanobis.py`](https://github.com/freeknowledge2/abstainkit/blob/v0.3.0/examples/digits_msp_vs_mahalanobis.py).
- **Caltech-101:** from the report linked above, 60 and 1 of 1,400 images. MSP is taken after temperature scaling.

Jaeger et al. (2023) also found MSP hard to beat at detecting errors, except when new classes appear. Start with MSP alone. Add the Mahalanobis score only if it helps on your own examples of unknown inputs.

A case where the distance fails: in the [PyTorch notebook](https://github.com/freeknowledge2/abstainkit/blob/main/examples/pytorch_digits.ipynb) a small network is trained on the digits 0-6 and then shown 7-9. At its validation threshold the Mahalanobis score accepted 95.9% of the unseen digits, MSP 38.8%. This is one model and one seed.

![Errors and accepted unknown digits for MSP and Mahalanobis](https://raw.githubusercontent.com/freeknowledge2/abstainkit/main/docs/img/digits_msp_vs_mahalanobis.png)

### What confidence cannot detect

The maximum softmax probability only says how clearly one known class beats the others. It does not say whether the input belongs to any of them.

- **Far away can mean certain.** Softmax has no "none of these" option. ReLU networks almost always give high confidence far away from the training data (Hein et al., 2019). The quickstart shows the same effect with a linear head.
- **Temperature scaling does not fix this.** It is fitted on validation data from known classes, so it says nothing about unknown ones.
- **`coverage` is not a detection rate.** It sets how many *known* samples are kept. The share of unknown inputs that gets through can be anything: 4.3% on unrelated Caltech-101 images and 38.8% on the unseen digits above.
- **Saturated scores tie.** With very large logits many scores are exactly 1.0. They cannot be ranked, and such an input is accepted at any threshold.

Measure it: collect examples of inputs your model should refuse and look at `ood_accepted_rate` in `abstention_report`. Without such examples, do not assume that unknown inputs are caught. The Mahalanobis score is not a guarantee either; it did worse on the unseen digits.

## Limits

- Fit statistics on **training** features and choose the temperature and threshold on **validation** data. Reusing the same data makes the results look better than they are.
- A single temperature can reduce overall overconfidence. Errors can still vary by class or input, and estimates from small validation sets can make calibration worse. In the digit comparisons above, it lowered the test NLL in only 14 of 30 fits (log-probabilities served as logits).
- Mahalanobis scoring assumes roughly class-conditional Gaussian features and a good feature extractor. It can fail on near-OOD data that shares features with the training classes.
- No input pre-processing or multi-layer ensembling (as in Lee et al., 2018) is included.
- abstainkit does not monitor the error rate of a deployed model, which needs labelled samples (see Podkopaev and Ramdas, 2022).

## Development

```bash
pip install -e ".[dev]"
pytest
```

## References

- C. Guo et al., [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599), ICML 2017.
- K. Lee et al., [*A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*](https://arxiv.org/abs/1807.03888), NeurIPS 2018.
- M. Hein et al., [*Why ReLU Networks Yield High-Confidence Predictions Far Away From the Training Data and How to Mitigate the Problem*](https://arxiv.org/abs/1812.05720), CVPR 2019.
- P. F. Jaeger et al., [*A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification*](https://arxiv.org/abs/2211.15259), ICLR 2023.
- A. Podkopaev and A. Ramdas, [*Tracking the risk of a deployed model and detecting harmful distribution shifts*](https://arxiv.org/abs/2110.06177), ICLR 2022.

## License

MIT. Model weights of Object-Recognition are licensed separately (CC BY-NC 4.0).

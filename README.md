# abstainkit

[![tests](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml/badge.svg)](https://github.com/freeknowledge2/abstainkit/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Calibrated probabilities and an "I don't know" option for any classifier. Two small, well-tested pieces, NumPy only:

- **Temperature scaling** (`fit_temperature`): one scalar fitted on validation logits so that confidences match accuracy. Includes `ece`, `nll`, `brier` and `reliability_bins`.
- **Mahalanobis abstention** (`MahalanobisAbstainer`): class means and a tied covariance on penultimate-layer features. Samples far from every class are flagged as unknown. The threshold is chosen on validation data to keep a target coverage (for example 95%).

It is extracted from the deployed pipeline of [Object-Recognition](https://github.com/freeknowledge2/Object-Recognition) (ConvNeXt-Tiny on STL-10) and works with any model that gives you logits and a feature vector. It does not depend on PyTorch, TensorFlow or SciPy.

[Live demo of the original pipeline](https://huggingface.co/spaces/jd73ydjia/stl10-object-recognition)

## Install

```bash
pip install git+https://github.com/freeknowledge2/abstainkit
```

## Use

```python
import numpy as np
from abstainkit import MahalanobisAbstainer, CalibratedAbstainer, fit_temperature, auroc

# 1. Temperature, fitted on VALIDATION logits (n_val x n_classes) and labels
T = fit_temperature(val_logits, val_labels)

# 2. Mahalanobis statistics on TRAIN features (n_train x d), labels 0..K-1
ab = MahalanobisAbstainer().fit(train_features, train_labels)

# 3. Threshold on VALIDATION in-distribution scores: keep 95% of them
ab.set_threshold(ab.score(val_features), coverage=0.95)

# 4. Predict
predict = CalibratedAbstainer(ab, temperature=T, class_names=class_names)
for r in predict(test_logits, test_features):
    print(r["class"], r["probability"], r["ood_score"], r["abstain"])

# Optional: save and reload the statistics
ab.save("ood_stats.npz")                       # keys: mu, P (and threshold)
ab = MahalanobisAbstainer.load("ood_stats.npz", threshold=-3800.27)
```

With PyTorch, take the features from the layer before the final linear head and convert with `.detach().cpu().numpy()`.

A complete runnable example on synthetic data is in [`examples/synthetic_demo.py`](examples/synthetic_demo.py).

## API

| Function / class | Purpose |
|---|---|
| `softmax(logits, T)` | Stable softmax of `logits / T` |
| `fit_temperature(logits, y)` | Temperature that minimises NLL (golden-section search on `log T`) |
| `ece`, `nll`, `brier`, `reliability_bins` | Calibration metrics |
| `MahalanobisAbstainer` | `fit`, `score`, `set_threshold`, `abstain`, `save`, `load` |
| `CalibratedAbstainer` | Returns `class`, `probability`, `ood_score`, `abstain`, `probs` per sample |
| `auroc`, `threshold_for_coverage`, `fpr_at_coverage`, `abstention_report` | Out-of-distribution and selective-prediction metrics |

The score is `-min_c (f - mu_c)^T P (f - mu_c)`: higher means more in-distribution. `P` is the pseudo-inverse of the tied covariance, regularised with `1e-6 * I`. The `.npz` layout (`mu`, `P`) is the same one used by the Object-Recognition releases, so those statistics can be loaded directly.

## Reference results

In the Object-Recognition deployment (STL-10 classifier, 10 classes), this recipe gives an out-of-distribution AUROC of 0.999 and a threshold chosen to keep 95% of validation images. Those numbers describe that model and data, not a guarantee for yours. Always check coverage and OOD acceptance on your own held-out data with `abstention_report`.

## Limits

- Fit statistics on **training** features and choose the temperature and threshold on **validation** data. Reusing the same data inflates every number.
- A single global temperature fixes overall over-confidence. It does not fix class-specific miscalibration.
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

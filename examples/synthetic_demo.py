"""End-to-end demo on synthetic data: fit T, fit Mahalanobis stats, pick a threshold, abstain.

Run:  python examples/synthetic_demo.py
With a real network, replace `features` / `logits` with the penultimate-layer output and the
head output of your own model (see README).
"""
import numpy as np

from abstainkit import (CalibratedAbstainer, MahalanobisAbstainer, abstention_report, auroc, ece,
                        fit_temperature, softmax)

rng = np.random.default_rng(0)
K, D, NOISE, OVERCONFIDENCE = 5, 32, 1.2, 3.0
centres = rng.normal(0, 0.45, size=(K, D))          # overlapping classes: the head makes some errors


def sample(n_per):
    x = np.concatenate([centres[c] + rng.normal(0, NOISE, size=(n_per, D)) for c in range(K)])
    return x, np.repeat(np.arange(K), n_per)


x_train, y_train = sample(400)
x_val, y_val = sample(200)
x_test, y_test = sample(200)
x_ood = rng.normal(0, 6, size=(500, D))

# Stand-in "head": the exact class log-posterior (up to a constant) times 3, so the best temperature is 3.
def head(x):
    d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
    return -OVERCONFIDENCE * d / (2 * NOISE ** 2)


T = fit_temperature(head(x_val), y_val)
print(f"temperature T = {T:.3f}")
print(f"ECE before = {ece(softmax(head(x_test)), y_test):.4f}  after = {ece(softmax(head(x_test), T), y_test):.4f}")

ab = MahalanobisAbstainer().fit(x_train, y_train)
ab.set_threshold(ab.score(x_val), coverage=0.95)
s_in, s_out = ab.score(x_test), ab.score(x_ood)
print(f"OOD AUROC = {auroc(s_in, s_out):.4f}")
correct = head(x_test).argmax(1) == y_test
print(abstention_report(s_in, correct, s_out, ab.threshold))

predict = CalibratedAbstainer(ab, T, class_names=[f"class_{i}" for i in range(K)])
for r in predict(head(x_test[:2]), x_test[:2]) + predict(head(x_ood[:2]), x_ood[:2]):
    print(r["class"], f"p={r['probability']:.2f}", "ABSTAIN" if r["abstain"] else "ok")

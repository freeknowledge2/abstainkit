"""An error budget instead of a threshold, on synthetic data: certificate, refusal and three kinds of answers."""
import numpy as np

from abstainkit import Guard

rng = np.random.default_rng(0)
NAMES = ["circle", "square", "triangle", "star"]
centres = 2.2 * np.eye(4, 16)                          # overlapping classes, so the model makes mistakes


def sample(n):
    y = rng.integers(0, 4, n)
    features = centres[y] + rng.normal(size=(n, 16))
    logits = -((features[:, None] - centres[None]) ** 2).sum(-1) / 2
    return logits, features, y


train_logits, train_features, train_labels = sample(2000)
tune = sample(1000)
x_logits, x_features, x_labels = sample(20000)         # fresh data to check the certificate against

guard = Guard(max_error=0.05, class_names=NAMES, normalize=False).fit(train_features, train_labels, *tune)
print(guard.certify(*sample(2000)))

kind, best, _, _ = guard.decide(x_logits, x_features)
answered = kind == 0
print(f"on fresh data: answered {answered.mean():.0%}, wrong among answers {(best != x_labels)[answered].mean():.1%} "
      f"(plain model: {(x_logits.argmax(1) != x_labels).mean():.1%} wrong)")

torn = (centres[0] + centres[1]) / 2                   # half way between two classes
strange = np.r_[np.zeros(12), 9.0, 9.0, 9.0, 9.0]      # unlike anything seen in training
for features in (centres[2], torn, strange):
    logits = -((features - centres) ** 2).sum(-1) / 2
    print(guard(logits[None], features[None])[0])

print("\nWith only 100 certification samples:")
print(Guard(max_error=0.01, normalize=False).fit(train_features, train_labels, *tune).certify(*sample(100)))

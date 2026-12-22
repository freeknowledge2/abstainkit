"""Errors after abstaining with MSP or with the Mahalanobis score, on two sets of handwritten digits.

Reproduces the digit row of the table in the README and the temperature result under "Limits".

Run:  python -m pip install abstainkit scikit-learn
      python examples/digits_msp_vs_mahalanobis.py [data folder, default: digits_data]

The first run downloads two archives (2.3 MB, CC BY 4.0) from the UCI repository and checks their SHA-256. To download
them yourself, save the files behind the two URLs below as opt.zip and pen.zip in the data folder.

    Optdigits: E. Alpaydin, C. Kaynak, https://doi.org/10.24432/C50P49
    Pendigits: E. Alpaydin, F. Alimoglu, https://doi.org/10.24432/C5MG6K

Each comparison accepts the 90% of the test samples with the highest score and counts the errors among them. The test
sets are the official ones, by other writers. The distance uses the raw input features. The classifiers give
probabilities, so their logarithms serve as logits.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from abstainkit import MahalanobisAbstainer, fit_temperature, nll, softmax

UCI = "https://archive.ics.uci.edu/static/public/"
DATA = {                                            # archive address, SHA-256, largest feature value
    "opt": (UCI + "80/optical+recognition+of+handwritten+digits.zip",
            "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0", 16),
    "pen": (UCI + "81/pen+based+recognition+of+handwritten+digits.zip",
            "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64", 100),
}
SEEDS = (17, 29, 43, 61, 89)
ACCEPTED = 0.9


def load(name, folder):
    url, digest, largest = DATA[name]
    path = folder / f"{name}.zip"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{path} is not the expected file (SHA-256 differs)")
    with zipfile.ZipFile(path) as archive:
        train, test = (np.loadtxt(archive.open(f"{name}digits.{part}"), delimiter=",") for part in ("tra", "tes"))
    return train[:, :-1] / largest, train[:, -1].astype(int), test[:, :-1] / largest, test[:, -1].astype(int)


def models(seed):
    return {
        "logistic regression": LogisticRegression(max_iter=1500),
        "MLP": MLPClassifier((64,), random_state=seed, max_iter=1500, tol=0.0005),
        "extra trees": ExtraTreesClassifier(n_estimators=100, random_state=seed),
    }


def error_among_accepted(score, wrong, tie_break):
    order = np.lexsort((tie_break, -score))
    return wrong[order[:int(np.ceil(ACCEPTED * len(wrong)))]].mean()


def compare(name, folder):
    """One row per seed and model: model name, errors without abstention, with MSP, with Mahalanobis, NLL change."""
    x, y, x_test, y_test = load(name, folder)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # The last 20% is unused. It belonged to a third part of the original experiment and keeps the splits identical.
        train, val, _ = np.split(rng.permutation(len(x)), [int(0.6 * len(x)), int(0.8 * len(x))])
        tie_break = rng.random(len(y_test))
        distance = MahalanobisAbstainer().fit(x[train], y[train]).score(x_test)
        for label, model in models(seed).items():
            model.fit(x[train], y[train])
            val_logits, logits = (np.log(np.clip(model.predict_proba(part), 1e-15, 1)) for part in (x[val], x_test))
            temperature = fit_temperature(val_logits, y[val])
            probs = softmax(logits)
            wrong = (logits.argmax(axis=1) != y_test).astype(float)
            yield (label, wrong.mean(), error_among_accepted(probs.max(axis=1), wrong, tie_break),
                   error_among_accepted(distance, wrong, tie_break),
                   nll(softmax(logits, temperature), y_test) - nll(probs, y_test))


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "digits_data")
    print(f"{'data':5}{'model':21}{'all accepted':>13}{'MSP':>8}{'Mahalanobis':>13}   lower NLL with temperature")
    rows = []
    for name in DATA:
        part = list(compare(name, folder))
        for label in models(0):
            values = np.array([row[1:] for row in part if row[0] == label])
            errors = 100 * values[:, :3].mean(axis=0)
            print(f"{name:5}{label:21}{errors[0]:12.2f}%{errors[1]:7.2f}%{errors[2]:12.2f}%"
                  f"   {(values[:, 3] < 0).sum()} of {len(values)}")
        rows += part
    print(f"MSP gave fewer errors than Mahalanobis in {sum(r[2] < r[3] for r in rows)} of {len(rows)} comparisons")
    print(f"Temperature scaling lowered the test NLL in {sum(r[4] < 0 for r in rows)} of {len(rows)} fits")


if __name__ == "__main__":
    main()

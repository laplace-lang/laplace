"""Write the benchmark data sets to data/ (fixed seeds, so every run sees
the same data)."""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data"


def write(name, d):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(d))


def main():
    rng = np.random.default_rng(20261209)
    # A Gaussian process: 100 noisy points of a smooth function.
    n = 100
    x = np.sort(rng.uniform(0, 10, n))
    y = np.sin(x) + 0.5 * np.cos(2.3 * x) + rng.normal(0, 0.3, n)
    write("gp", {"N": n, "x": x.tolist(), "y": y.tolist()})
    # Logistic regression: 5000 observations, 25 predictors.
    n, d = 5000, 25
    X = rng.normal(0, 1, (n, d))
    beta = rng.normal(0, 0.5, d)
    p = 1 / (1 + np.exp(-(0.3 + X @ beta)))
    y = (rng.uniform(size=n) < p).astype(int)
    write("logistic", {"N": n, "D": d, "X": X.tolist(), "y": y.tolist()})
    # A larger logistic regression: 50,000 observations, 50 predictors.
    n, d = 50000, 50
    X = rng.normal(0, 1, (n, d))
    beta = rng.normal(0, 0.3, d)
    p = 1 / (1 + np.exp(-(0.3 + X @ beta)))
    y = (rng.uniform(size=n) < p).astype(int)
    write("logistic_big", {"N": n, "D": d, "X": np.round(X, 6).tolist(), "y": y.tolist()})
    # Eight schools.
    write(
        "schools",
        {
            "J": 8,
            "y": [28, 8, -3, 7, -1, 1, 18, 12],
            "sigma": [15, 10, 16, 11, 9, 11, 10, 18],
        },
    )


if __name__ == "__main__":
    main()

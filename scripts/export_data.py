# Fixora: Dataset Export to 8 Bit Sensor Codes

from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def dump(name, X, y):
    X = X.astype(np.float64)
    lo, hi = X.min(0), X.max(0)
    span = np.where(hi > lo, hi - lo, 1)
    Q = np.clip(np.round((X - lo) / span * 127), 0, 127).astype(int)
    with open(DATA / f"{name}.csv", "w") as f:
        f.write(f"{len(y)} {X.shape[1]} {len(set(y))}\n")
        for q, t in zip(Q, y):
            f.write(str(int(t)) + "," + ",".join(map(str, q)) + "\n")
    print(f"{name:7s} samples={len(y):5d} features={X.shape[1]:3d} classes={len(set(y))}")


def main():
    DATA.mkdir(exist_ok=True)
    for name, loader in [("digits", load_digits), ("cancer", load_breast_cancer), ("wine", load_wine)]:
        d = loader()
        dump(name, d.data, d.target)


if __name__ == "__main__":
    main()

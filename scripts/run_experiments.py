# Fixora: Learning Rate Sweep and Training Curve Experiments

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "fixora"
TABLES = ROOT / "results" / "tables"
DATASETS = ["digits", "cancer", "wine"]
METHODS = ["float", "ptq", "rtn", "sr", "fixora"]
SHIFTS = range(1, 13)


def build():
    BIN.parent.mkdir(exist_ok=True)
    subprocess.run(["g++", "-O2", "-std=c++17", str(ROOT / "src" / "fixora.cpp"), "-o", str(BIN)], check=True)


def run(*args):
    out = subprocess.run([str(BIN), *map(str, args)], capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()


def parse_result(line):
    fields = dict(tok.split("=") for tok in line.split()[1:])
    return int(fields["err"]), int(fields["n"]), int(fields["train_ms"])


def sweep():
    rows = []
    for ds in DATASETS:
        for L in SHIFTS:
            for m in METHODS:
                err, n, ms = parse_result(run(ROOT / "data" / f"{ds}.csv", m, "-s", 5, "-L", L)[-1])
                rows.append(dict(dataset=ds, method=m, L=L, errors=err, test_samples=n, train_ms=ms))
        print(f"{ds} done")
    df = pd.DataFrame(rows)
    df["accuracy"] = (100 * (1 - df.errors / df.test_samples)).round(2)
    df.to_csv(TABLES / "sweep_raw.csv", index=False)
    return df


def curves(L=11):
    rows = []
    for m in ["float", "rtn", "sr", "fixora"]:
        for line in run(ROOT / "data" / "digits.csv", m, "-s", 1, "-L", L, "-curve", 1):
            if not line.startswith("curve"):
                continue
            p = list(map(int, line.split()[1:]))
            rows.append(dict(method=m, epoch=p[0] + 1, correct=p[1],
                             occupancy_permille=p[2] if len(p) > 2 else None,
                             offset_layer1=p[3] if len(p) > 3 else None,
                             offset_layer2=p[4] if len(p) > 4 else None))
    df = pd.DataFrame(rows)
    df["accuracy"] = (100 * df.correct / 355).round(2)
    df.to_csv(TABLES / f"curves_digits_L{L}.csv", index=False)
    return df


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    build()
    sweep()
    curves()


if __name__ == "__main__":
    main()

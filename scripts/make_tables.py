# Fixora: Result Tables

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
NAMES = {"float": "Float32 SGD", "ptq": "Float32 + PTQ int8", "rtn": "Int8 RTN", "sr": "Int8 SR", "fixora": "Fixora"}
BITS = {"float": "32 bit", "ptq": "8 bit (inference only)", "rtn": "8 bit", "sr": "8 bit", "fixora": "8 bit"}
DATASETS = ["digits", "cancer", "wine"]
DEFAULT_L = 6


def table1(raw):
    rows = []
    for m in ["float", "ptq", "rtn", "sr", "fixora"]:
        row = {"Method": NAMES[m], "Weights": BITS[m]}
        for ds in DATASETS:
            d = raw[(raw.dataset == ds) & (raw.method == m)].set_index("L")
            f = raw[(raw.dataset == ds) & (raw.method == "float")]
            row[f"{ds.title()} Tuned"] = int(d.errors.min())
            row[f"{ds.title()} Default"] = int(d.errors[DEFAULT_L])
            row[f"{ds.title()} Usable"] = int((d.accuracy >= f.accuracy.max() - 2).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy_grid(raw, ds):
    g = raw[raw.dataset == ds].pivot(index="L", columns="method", values="accuracy")
    return g[["float", "ptq", "rtn", "sr", "fixora"]].rename(columns=NAMES)


def memory(h=32):
    rows = []
    for ds, d, c in [("Digits", 64, 10), ("Cancer", 30, 2), ("Wine", 13, 3)]:
        params = d * h + h + h * c + c
        rows.append({"Dataset": ds, "Parameters": params, "Float32 bytes": 4 * params, "Fixora int8 bytes": params})
    return pd.DataFrame(rows)


def main():
    raw = pd.read_csv(TABLES / "sweep_raw.csv")
    t1 = table1(raw)
    t1.to_csv(TABLES / "table1_test_errors.csv", index=False)
    print(t1.to_string(index=False))
    for ds in DATASETS:
        accuracy_grid(raw, ds).to_csv(TABLES / f"table2_accuracy_sweep_{ds}.csv")
    memory().to_csv(TABLES / "table3_model_memory.csv", index=False)


if __name__ == "__main__":
    main()

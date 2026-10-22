"""T07: download CIFAR-10, load ciFAIR's duplicate lists, and count everything.

Run from the project root:  python code/scripts/t07_cifar10.py
Needs the ciFAIR repo cloned to data/external/cifair
(git clone --depth 1 https://github.com/cvjena/cifair data/external/cifair).
Writes results/tables/t07_cifar10_counts.csv.
"""
from pathlib import Path

import pandas as pd
import torchvision

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/cifar10"
META = ROOT / "data/external/cifair/meta"
OUT = ROOT / "results/tables/t07_cifar10_counts.csv"

train = torchvision.datasets.CIFAR10(RAW, train=True, download=True)
test = torchvision.datasets.CIFAR10(RAW, train=False, download=True)

pairs = pd.read_csv(META / "duplicates_cifar10.csv")        # test -> train
within = pd.read_csv(META / "duplicates_cifar10_test.csv")  # test -> test
assert pairs.TestID.between(0, len(test) - 1).all()
assert pairs.TrainID.between(0, len(train) - 1).all()

# Judgment: 0 exact, 1 near-duplicate, 2 very similar (meta/README.md).
by_judgment = pairs.Judgment.value_counts().sort_index()
flagged_union = set(pairs.TestID) | set(within.TestID)
rows = [
    ("train images", len(train)),
    ("test images", len(test)),
    ("test->train pairs (duplicates_cifar10.csv)", len(pairs)),
    ("unique test images in those pairs", pairs.TestID.nunique()),
    ("unique train images in those pairs", pairs.TrainID.nunique()),
    *[(f"test->train pairs with Judgment {j}", n) for j, n in by_judgment.items()],
    ("test->test pairs (duplicates_cifar10_test.csv)", len(within)),
    ("ciFAIR count: 286 + 39 (paper Sec. 3.3, 3.25%)", len(pairs) + len(within)),
    ("distinct test images flagged in either list", len(flagged_union)),
]
df = pd.DataFrame(rows, columns=["quantity", "count"])
df.to_csv(OUT, index=False)
print(df.to_string(index=False))

"""T12: does the twin search find transformed copies? Writes a recall table.

Run from the project root:  .venv/bin/python code/scripts/t12_twin_check.py
For 500 images each from CIFAR-10's test set and brain-MRI version 2's test
set, it makes one copy per transform (code/src/leakage/transforms.py) and asks,
at each threshold, whether the copy's NCC with its original reaches it
(recall), and how many copies reach it with some other original that is not
itself a twin of the copy's original (false alarms). The brain-MRI test set
holds many twins of its own, so a copy matching its original's twin is a hit,
not a false alarm.
Writes results/tables/t12_twin_recall.csv.
Expected: JPEG, resize and noise copies are found; flips and crops are known misses.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, transforms, twins  # noqa: E402

N = 500
OUT = ROOT / "results/tables/t12_twin_recall.csv"

rows = []
for name, df in [("cifar10", data.load_cifar10()), ("brain_mri_v2", data.load_brain_mri(2))]:
    test = df[df.split == "test"]
    sample = test.sample(N, random_state=0)
    images = [data.read_image(p) for p in sample.path]
    orig = np.stack([twins.thumbnail(im) for im in images])
    orig_sim = orig @ orig.T
    np.fill_diagonal(orig_sim, np.inf)  # an original is never "unrelated" to itself
    print(f"{name}: {(np.triu(orig_sim, 1) >= 0.98).sum()} twin pairs (NCC >= 0.98) among the {N} originals")
    for t, fn in transforms.TRANSFORMS.items():
        rng = np.random.default_rng(12)
        copies = np.stack([twins.thumbnail(fn(im, rng)) for im in images])
        sim = copies @ orig.T
        own = np.diag(sim).copy()
        for th in twins.THRESHOLDS:
            unrelated = orig_sim < th  # other originals that are not twins of the source
            other = np.where(unrelated, sim, -np.inf).max(axis=1)
            rows.append({"dataset": name, "transform": t, "threshold": th, "copies": N,
                         "recall": float((own >= th).mean()),
                         "false_alarms": int((other >= th).sum()),
                         "median_ncc": float(np.median(own))})
out = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)
print(out.pivot_table(index=["dataset", "transform"], columns="threshold", values="recall").round(3).to_string())
print("\nfalse alarms (copies matching another original):")
print(out.pivot_table(index=["dataset", "transform"], columns="threshold", values="false_alarms").to_string())
print("\nmedian NCC with own original:")
print(out[out.threshold == 0.95].set_index(["dataset", "transform"]).median_ncc.round(4).to_string())

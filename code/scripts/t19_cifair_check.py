"""T19: score the twin search against ciFAIR's human-labelled CIFAR-10 duplicates.

Run from the project root:  .venv/bin/python code/scripts/t19_cifair_check.py
ciFAIR (Barz and Denzler) lists 286 CIFAR-10 test images with a duplicate in
the training set, one pair per test image: 249 Judgment 1 (same camera shot,
different post-processing) and 37 Judgment 2 (different content, very similar).
A test image is flagged when its best training match has NCC >= threshold, the
same rule as the anchor's leak rate (T18).

    recall (primary)    flagged share of the 249 Judgment-1 test images
    recall (all 286)    the same for every ciFAIR test image (secondary)
    pair recall         share whose NCC with ciFAIR's own partner reaches the threshold
    precision (LB)      share of flagged test images that ciFAIR lists. A lower
                        bound: ciFAIR stopped annotating after 20 non-duplicates
                        in a row, so true twins can be missing from its list.

Writes results/tables/t19_cifair_check.csv and t19_unlisted_flags.csv (the
flagged test images ciFAIR does not list, highest NCC first, for a visual check).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, twins  # noqa: E402

THRESHOLDS = (0.90, 0.95, 0.98, 0.99, 0.995)
OUT = ROOT / "results/tables"

cif = pd.read_csv(data.resolve_root() / "external/cifair/meta/duplicates_cifar10.csv")
thumbs = {s: np.stack([twins.thumbnail(im) for im in data.read_cifar10_images(s)])
          for s in ("train", "test")}
idx, best = twins.best_match(thumbs["test"], thumbs["train"])
partner = np.einsum("ij,ij->i", thumbs["test"][cif.TestID], thumbs["train"][cif.TrainID])
j1 = (cif.Judgment == 1).values
listed = np.zeros(len(best), bool)
listed[cif.TestID] = True
listed_j1 = np.zeros(len(best), bool)
listed_j1[cif.TestID[j1]] = True

rows = []
for th in THRESHOLDS:
    flag = best >= th
    rows.append({"threshold": th, "flagged": int(flag.sum()),
                 "recall_j1": flag[cif.TestID[j1]].mean(), "recall_all": flag[cif.TestID].mean(),
                 "pair_recall_j1": (partner[j1] >= th).mean(), "pair_recall_all": (partner >= th).mean(),
                 "precision_lb_any": listed[flag].mean() if flag.any() else np.nan,
                 "precision_lb_j1": listed_j1[flag].mean() if flag.any() else np.nan,
                 "flagged_unlisted": int((flag & ~listed).sum())})
out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "t19_cifair_check.csv", index=False)
print(out.round(3).to_string(index=False))

print("\nNCC of ciFAIR pairs with their own partner (quartiles):")
for j in (1, 2):
    print(f"  Judgment {j}: " + "  ".join(f"{q:.3f}" for q in np.quantile(partner[cif.Judgment == j], [0, .25, .5, .75, 1])))

un = pd.DataFrame({"test_index": np.arange(len(best)), "train_index": idx, "ncc": best})
un = un[(best >= min(THRESHOLDS)) & ~listed].sort_values("ncc", ascending=False)
un.to_csv(OUT / "t19_unlisted_flags.csv", index=False)

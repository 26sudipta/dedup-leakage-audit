"""T20: does the twin search find planted copies, and does it raise false alarms?

Run from the project root:  .venv/bin/python code/scripts/t20_planted_check.py
For CIFAR-10 and brain-MRI version 2, and for each of the five copy transforms
(code/src/leakage/transforms.py), 1,000 test images are drawn at random and one
transformed copy of each is made, as a planted leak would put it in training.

    recall        share of copies whose NCC with their own source reaches the threshold,
                  i.e. the source test image would be flagged as leaked
    false alarms  copies whose NCC reaches the threshold with some other test
                  image that is neither the source nor one of the source's own
                  twins in the test set; such a copy would flag a clean image
    falsely_flagged  how many distinct test images those false alarms flag

A source's twins include its mirror-image twins (NCC with the flipped image),
because brain-MRI v2's test set holds many mirrored pairs (T12): a flipped copy
that matches its source's mirror twin has found a real relative, not a stranger.
Each count is made with the pipeline's bilinear thumbnails and, for comparison,
with Lanczos ones (the filter that reproduces the anchor, T18).

Done when recall is at least 0.95 for JPEG, resize and noise copies. Flips and
crops are known misses (T12); T21 adds the flip-aware variant.
Writes results/tables/t20_planted_check.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, transforms, twins  # noqa: E402

N = 1000
THRESHOLDS = (0.95, 0.98, 0.995)
OUT = ROOT / "results/tables/t20_planted_check.csv"

FILTERS = {"bilinear": Image.BILINEAR, "lanczos": Image.LANCZOS}

rows = []
for name, df in [("cifar10", data.load_cifar10()), ("brain_mri_v2", data.load_brain_mri(2))]:
    test = df[df.split == "test"]
    images = [data.read_image(p) for p in test.path]
    for fname, resample in FILTERS.items():
        orig = np.stack([twins.thumbnail(im, resample) for im in images])
        mirror = np.stack([twins.thumbnail(im.transpose(Image.FLIP_LEFT_RIGHT), resample) for im in images])
        test_sim = np.maximum(orig @ orig.T, orig @ mirror.T)
        for k, (t, fn) in enumerate(transforms.TRANSFORMS.items()):
            rng = np.random.default_rng(2000 + k)  # same sources and copies for both filters
            src = rng.choice(len(test), N, replace=False)
            copies = np.stack([twins.thumbnail(fn(images[s], rng), resample) for s in src])
            sim = copies @ orig.T  # each copy against every test image
            own = sim[np.arange(N), src]
            for th in THRESHOLDS:
                related = test_sim[src] >= th  # the source itself and its (mirror) twins in test
                related[np.arange(N), src] = True
                false = (sim >= th) & ~related
                rows.append({"dataset": name, "filter": fname, "transform": t, "threshold": th,
                             "copies": N, "recall": float((own >= th).mean()),
                             "false_alarms": int(false.any(axis=1).sum()),
                             "falsely_flagged": int(false.any(axis=0).sum()),
                             "median_ncc": float(np.median(own))})

out = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)
print(out.pivot_table(index=["dataset", "transform"], columns=["filter", "threshold"],
                      values="recall").round(3).to_string())
print("\nfalse alarms (copies that match an unrelated test image):")
print(out.pivot_table(index=["dataset", "transform"], columns=["filter", "threshold"],
                      values="false_alarms").to_string())

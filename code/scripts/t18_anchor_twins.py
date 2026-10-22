"""T18: reproduce the anchor's twin rate on brain-MRI version 2's official split.

Run from the project root:  .venv/bin/python code/scripts/t18_anchor_twins.py
The anchor (Vangala et al. 2026, Table I and Section II-A) flags a test image
when some training image has NCC >= 0.98 with it: 460 of 1,600 (28.75%) at
0.98 and 432 at 0.995, none byte-identical (MD5), and a median best-match NCC
of 0.919 over all test images. It does not say which resizing filter makes the
64 x 64 thumbnails, so this script counts with every common filter:

    PIL nearest, box, bilinear, hamming, bicubic, lanczos (PIL antialiases all
    but nearest when shrinking), and bilinear without antialiasing, which is
    what OpenCV's cv2.resize(INTER_LINEAR) and torch's antialias=False do.

Result (18 Oct 2026): PIL Lanczos gives 460, 432 and 0.919, all three exactly,
so the anchor most likely used it. Our pipeline keeps PIL bilinear (T12), which
flags 479 at 0.98: the same 460 plus 19 with Lanczos NCC 0.970-0.98. Writes
    results/tables/t18_anchor_twins.csv     flagged counts per filter and threshold
    results/tables/t18_flagged_test.csv     each test image's best training match, NCC
                                            under bilinear (ours) and Lanczos (anchor)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import data, twins  # noqa: E402

THRESHOLDS = (0.90, 0.95, 0.98, 0.99, 0.995)  # the anchor's sweep
ANCHOR = {0.98: 460, 0.995: 432}
ANCHOR_MEDIAN = 0.919
OUT = ROOT / "results/tables"


def bilinear_no_antialias(gray):
    """64 x 64 bilinear sample of a 2-D array with no prefilter, like cv2 INTER_LINEAR."""
    h, w = gray.shape
    def coords(n):  # pixel-centre alignment, as OpenCV uses
        x = (np.arange(twins.THUMB) + 0.5) * n / twins.THUMB - 0.5
        x = np.clip(x, 0, n - 1)
        lo = np.floor(x).astype(int)
        return lo, np.minimum(lo + 1, n - 1), x - lo
    y0, y1, fy = coords(h)
    x0, x1, fx = coords(w)
    g = gray.astype(np.float32)
    top = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
    bot = g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


def unit(v):
    v = v.ravel().astype(np.float32)
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


FILTERS = {
    "pil_bilinear": lambda im: twins.thumbnail(im, Image.BILINEAR),  # ours (T12)
    "pil_lanczos": lambda im: twins.thumbnail(im, Image.LANCZOS),  # matches the anchor
    "pil_nearest": lambda im: twins.thumbnail(im, Image.NEAREST),
    "pil_box": lambda im: twins.thumbnail(im, Image.BOX),
    "pil_hamming": lambda im: twins.thumbnail(im, Image.HAMMING),
    "pil_bicubic": lambda im: twins.thumbnail(im, Image.BICUBIC),
    "bilinear_no_antialias": lambda im: unit(bilinear_no_antialias(np.asarray(im.convert("L")))),
}

df = data.load_brain_mri(2)
train, test = df[df.split == "train"], df[df.split == "test"]
print(f"brain_mri_v2: {len(train)} train, {len(test)} test")
images = [data.read_image(p) for p in df.path]
is_test = (df.split == "test").values

# Exact copies across the boundary: MD5 of the file bytes.
md5 = np.array(twins.exact_hashes(df))
exact = int(np.isin(md5[is_test], md5[~is_test]).sum())
print(f"test images byte-identical to a training image: {exact} (anchor: 0)")

rows = []
for name, fn in FILTERS.items():
    thumbs = np.stack([fn(im) for im in images])
    idx, score = twins.best_match(thumbs[is_test], thumbs[~is_test])
    for th in THRESHOLDS:
        n = int((score >= th).sum())
        rows.append({"filter": name, "threshold": th, "n_test": int(is_test.sum()), "flagged": n,
                     "rate": n / is_test.sum(), "anchor_flagged": ANCHOR.get(th),
                     "diff_pp": 100 * (n - ANCHOR[th]) / is_test.sum() if th in ANCHOR else None,
                     "median_best_ncc": float(np.median(score)), "exact_md5": exact})
    if name == "pil_bilinear":
        flagged = pd.DataFrame({"test_path": test.path.values, "class": test["class"].values,
                                "best_train_path": train.path.values[idx],
                                "best_train_class": train["class"].values[idx], "ncc": score})
    if name == "pil_lanczos":
        flagged["ncc_lanczos"] = score
    print(f"{name:22s} " + "  ".join(f"{th}: {r['flagged']}" for th, r in zip(THRESHOLDS, rows[-5:]))
          + f"  median best NCC {np.median(score):.3f}")

out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "t18_anchor_twins.csv", index=False)
flagged.sort_values("ncc", ascending=False).to_csv(OUT / "t18_flagged_test.csv", index=False)

f = flagged[flagged.ncc >= 0.98]
print(f"\nPIL bilinear at 0.98: {len(f)} flagged; {(f['class'] != f.best_train_class).sum()} "
      "of them match a training image of another class")
print(f"flagged by bilinear but not Lanczos: {(f.ncc_lanczos < 0.98).sum()}, Lanczos NCC "
      f"{f.ncc_lanczos[f.ncc_lanczos < 0.98].min():.3f}-{f.ncc_lanczos[f.ncc_lanczos < 0.98].max():.3f}")
print(f"anchor: 460 at 0.98, 432 at 0.995, median best NCC {ANCHOR_MEDIAN}")

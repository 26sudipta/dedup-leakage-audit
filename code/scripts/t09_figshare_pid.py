"""T09: map every figshare brain-tumour image to its patient ID.

Run from the project root:  python code/scripts/t09_figshare_pid.py
Needs the four brainTumorDataPublic_*.zip files in data/raw/figshare_brain_tumor
(https://figshare.com/articles/dataset/brain_tumor_dataset/1512427, CC BY 4.0).
Writes data/processed/figshare_pid_map.csv and results/tables/t09_figshare_counts.csv.

The .mat files are MATLAB v7.3 (HDF5). MATLAB stores arrays column-major, so h5py
returns every 2-D array transposed; PID is a uint16 character array that must be
decoded, not read as a number. Both are handled below.
"""
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/figshare_brain_tumor"
EXTRACTED = RAW / "extracted"
OUT_MAP = ROOT / "data/processed/figshare_pid_map.csv"
OUT_COUNTS = ROOT / "results/tables/t09_figshare_counts.csv"
LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}

zips = sorted(RAW.glob("brainTumorDataPublic_*.zip"))
assert len(zips) == 4, f"expected 4 zips, found {len(zips)}"
if not EXTRACTED.exists():
    for z in zips:
        zipfile.ZipFile(z).extractall(EXTRACTED)

rows = []
for path in sorted(EXTRACTED.rglob("*.mat"), key=lambda p: int(p.stem)):
    with h5py.File(path, "r") as f:
        cj = f["cjdata"]
        pid = "".join(chr(c) for c in np.asarray(cj["PID"]).ravel())
        label = int(np.asarray(cj["label"]).ravel()[0])
        image = np.asarray(cj["image"]).T  # undo column-major storage
        rows.append({
            "file": path.name,
            "index": int(path.stem),
            "label": label,
            "class": LABELS[label],
            "pid": pid,
            "height": image.shape[0],
            "width": image.shape[1],
        })

df = pd.DataFrame(rows)
OUT_MAP.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_MAP, index=False)

counts = [("images", len(df)), ("patients", df.pid.nunique())]
counts += [(f"images {c}", n) for c, n in df["class"].value_counts().sort_index().items()]
counts += [(f"patients {c}", n) for c, n in df.groupby("class").pid.nunique().items()]
counts.append(("patients with more than one class", int((df.groupby("pid").label.nunique() > 1).sum())))
counts += [(f"images of size {s}", n) for s, n in
           (df.height.astype(str) + "x" + df.width.astype(str)).value_counts().items()]
out = pd.DataFrame(counts, columns=["quantity", "count"])
out.to_csv(OUT_COUNTS, index=False)
print(out.to_string(index=False))

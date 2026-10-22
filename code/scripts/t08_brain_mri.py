"""T08: count Nickparvar's Brain Tumor MRI Dataset per version, split and class.

Run from the project root:  python code/scripts/t08_brain_mri.py
Expects each Kaggle version unzipped to data/raw/brain_mri_kaggle/v<N>/ with
Training/<class>/ and Testing/<class>/ inside, e.g.
  kaggle datasets download masoudnickparvar/brain-tumor-mri-dataset -v 1 -p data/raw/brain_mri_kaggle/v1 --unzip
Writes results/tables/t08_brain_mri_counts.csv and t08_brain_mri_exact_dups.csv.
Exact copies are byte-identical files (MD5); near-duplicates are T12's job.
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/brain_mri_kaggle"
TABLES = ROOT / "results/tables"
EXTS = {".jpg", ".jpeg", ".png"}

rows = []
for vdir in sorted(RAW.glob("v*")):
    for path in sorted(vdir.rglob("*")):
        if path.suffix.lower() not in EXTS:
            continue
        rel = path.relative_to(vdir).parts
        split = next(p for p in rel if p.lower() in {"training", "testing"}).lower()
        rows.append({
            "version": vdir.name,
            "split": split,
            "class": path.parent.name,
            "file": str(path.relative_to(vdir)),
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
        })
df = pd.DataFrame(rows)
assert len(df), f"no images under {RAW}"

counts = df.pivot_table(index=["version", "class"], columns="split", values="file",
                        aggfunc="count", fill_value=0)
totals = df.groupby(["version", "split"]).size().unstack(fill_value=0)
totals.index = pd.MultiIndex.from_tuples([(v, "ALL") for v in totals.index])
counts = pd.concat([counts, totals]).sort_index()
counts["total"] = counts.sum(axis=1)
counts.to_csv(TABLES / "t08_brain_mri_counts.csv")
print(counts.to_string(), "\n")

dups = []
for v, g in df.groupby("version"):
    tr = set(g.md5[g.split == "training"])
    te = g[g.split == "testing"]
    dups.append({
        "version": v,
        "files": len(g),
        "distinct md5": g.md5.nunique(),
        "test files whose bytes also occur in training": int(te.md5.isin(tr).sum()),
        "files in a byte-identical group within the same split": int(
            g.duplicated(["split", "md5"], keep=False).sum()),
    })
dups = pd.DataFrame(dups)
dups.to_csv(TABLES / "t08_brain_mri_exact_dups.csv", index=False)
print(dups.to_string(index=False))
